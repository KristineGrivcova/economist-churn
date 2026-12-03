"""Data loader: builds the snapshot table, checks it strictly, and splits it by time.

    ChurnDataLoader(config).build()   generator tables -> snapshot rows, labels and features
                                      -> checked -> data/snapshots/snapshots.parquet
    ChurnDataLoader(config).load()    snapshots.parquet -> checked -> ChurnDataset
    dataset["train"]                  a DataSplit: rows, inputs(feature_set), y, keys, segments

The loader validates; it never imputes. Missing values are handled inside each model, fitted
on training rows only (decision log: "Phase 6b restructure added before Phase 7").
Run `python -m churn.data.loader` to build the table (`make snapshots`).
"""

import argparse
from dataclasses import dataclass

import pandas as pd

from churn.config import PipelineConfig, add_config_arguments, config_from_args
from churn.data.features import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    FeatureSet,
    build_feature_table,
)
from churn.data.snapshots import AUDIT_COLUMNS, build_snapshots
from churn.data.splits import PERIODS, TimeSplit

KEY_COLUMNS = ["subscriber_id", "snapshot_date"]
# Copied next to predictions for evaluation and fairness reports only; never model inputs
# (country and age_band are audit columns).
SEGMENT_COLUMNS = ["plan", "acquisition_channel", "auto_renew_at_snapshot", *AUDIT_COLUMNS]

# Features that may legitimately be blank (decision log: "Phase 6b loader checks"):
# shares and app share when nothing was read in 90 days, the trend with under 56 days of
# history, promo and offer recency when there was no promo or offer.
SHARE_FEATURES = [c for c in FEATURE_COLUMNS if c.startswith("share_")] + ["app_share_90d"]
MAY_BE_BLANK = [*SHARE_FEATURES, "active_days_trend_28d", "days_since_promo_end",
                "days_since_last_offer"]
# Features that may be negative: the trend (fewer active days than before) and days since
# promo end (negative while a promo is still running).
MAY_BE_NEGATIVE = ["active_days_trend_28d", "days_since_promo_end", "next_price_change_pct"]


class DataCheckError(ValueError):
    """The snapshot table failed a check; the message lists every failure."""


def table_problems(table: pd.DataFrame) -> list:
    """Every way `table` breaks the loader checks (an empty list means it passes)."""
    problems = []
    required = [*KEY_COLUMNS, LABEL_COLUMN, *FEATURE_COLUMNS, *AUDIT_COLUMNS]
    missing = [column for column in required if column not in table.columns]
    if missing:
        return [f"missing columns: {missing}"]   # the other checks need these columns

    if not pd.api.types.is_datetime64_any_dtype(table["snapshot_date"]):
        problems.append("snapshot_date is not a date column")
    numeric = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
    not_numeric = [c for c in numeric if not pd.api.types.is_numeric_dtype(table[c])]
    if not_numeric:
        problems.append(f"features that should be numbers but are not: {not_numeric}")

    duplicates = int(table.duplicated(KEY_COLUMNS).sum())
    if duplicates:
        problems.append(f"{duplicates} duplicate (subscriber_id, snapshot_date) rows")

    labels = set(table[LABEL_COLUMN].dropna().unique())
    if table[LABEL_COLUMN].isna().any() or not labels <= {0, 1}:
        problems.append(f"label must be 0 or 1 with no blanks; found {sorted(labels)}")

    blank = [c for c in FEATURE_COLUMNS if c not in MAY_BE_BLANK and table[c].isna().any()]
    if blank:
        problems.append(f"blank values in features that may never be blank: {blank}")

    checkable = [c for c in numeric if c not in not_numeric]
    negative = [c for c in checkable if c not in MAY_BE_NEGATIVE and (table[c] < 0).any()]
    if negative:
        problems.append(f"negative values in count-like features: {negative}")

    outside = [c for c in SHARE_FEATURES if ((table[c] < 0) | (table[c] > 1)).any()]
    if outside:
        problems.append(f"shares outside 0-1: {outside}")
    return problems


def check_table(table: pd.DataFrame) -> pd.DataFrame:
    """Raise DataCheckError listing every problem; return the table unchanged if it passes."""
    problems = table_problems(table)
    if problems:
        raise DataCheckError("Snapshot table failed the loader checks:\n- " + "\n- ".join(problems))
    return table


@dataclass(frozen=True)
class DataSplit:
    """One period's rows, with the pieces a model and an evaluation need."""

    name: str
    rows: pd.DataFrame

    def inputs(self, features: FeatureSet = BASE_FEATURES) -> pd.DataFrame:
        """Model inputs: exactly the feature set's columns, in order."""
        return features.select(self.rows)

    @property
    def y(self) -> pd.Series:
        return self.rows[LABEL_COLUMN].copy()

    @property
    def keys(self) -> pd.DataFrame:
        return self.rows[KEY_COLUMNS].copy()

    @property
    def groups(self) -> pd.Series:
        """Subscriber IDs, so bootstrap ranges can resample whole subscribers."""
        return self.rows["subscriber_id"].copy()

    @property
    def segments(self) -> pd.DataFrame:
        return self.rows[SEGMENT_COLUMNS].copy()


class ChurnDataset:
    """The checked snapshot table and its time split into train, validation and test."""

    def __init__(self, table: pd.DataFrame, time_split: TimeSplit):
        self.table = table
        self.time_split = time_split
        self.splits = {name: DataSplit(name, rows) for name, rows in time_split.split(table).items()}

    def __getitem__(self, name: str) -> DataSplit:
        return self.splits[name]

    def rows(self) -> dict:
        """{"train": DataFrame, ...}: each period's rows."""
        return {name: self.splits[name].rows for name in PERIODS}


class ChurnDataLoader:
    """Builds and loads the snapshot table for one PipelineConfig."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.time_split = TimeSplit(self.config.split_dates)

    def build(self) -> pd.DataFrame:
        """Snapshot rows, labels and features from the generator tables; checked and saved."""
        snapshots, counts = build_snapshots(self.config.processed_dir)
        table = check_table(build_feature_table(snapshots, self.config.processed_dir))
        self.config.snapshots_dir.mkdir(parents=True, exist_ok=True)
        table.to_parquet(self.config.snapshots_file, index=False)
        print(counts.to_string(index=False))
        print(f"Wrote {len(table):,} rows, {len(FEATURE_COLUMNS)} features, "
              f"to {self.config.snapshots_file}")
        return table

    def load(self, steps=()) -> ChurnDataset:
        """The saved snapshot table, checked, extended by any fitted feature steps, split by time.

        Each step has fit(train_rows) and transform(table). The loader checks the gaps, gives
        fit only the training rows, then transforms every row, so a step can never learn from
        later rows (e.g. ContentFeatures, opt-in for the Phase 6 comparison).
        """
        table = check_table(pd.read_parquet(self.config.snapshots_file))
        if steps:
            self.time_split.gaps()
            in_train = self.time_split.is_period(table["snapshot_date"], "train")
            for step in steps:
                step.fit(table[in_train])
                table = step.transform(table)
        return ChurnDataset(table, self.time_split)


def main():
    """`make snapshots`: build the snapshot table with labels and features."""
    parser = add_config_arguments(argparse.ArgumentParser(description="Build the snapshot table."))
    ChurnDataLoader(config_from_args(parser.parse_args())).build()


if __name__ == "__main__":
    main()
