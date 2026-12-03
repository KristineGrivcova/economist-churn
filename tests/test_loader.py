"""Tests for the pipeline config and the data loader's strict checks and splits."""

import argparse
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_snapshot_table

from churn.config import PipelineConfig, add_config_arguments, config_from_args
from churn.data.features import (
    BASE_FEATURES,
    FEATURE_COLUMNS,
    FeatureSet,
)
from churn.data.loader import (
    SEGMENT_COLUMNS,
    ChurnDataLoader,
    ChurnDataset,
    DataCheckError,
    check_table,
    table_problems,
)
from churn.data.splits import TimeSplit


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_config_defaults_then_environment_then_flags():
    assert PipelineConfig().model_dir == Path("artifacts/model")
    env = {"SM_MODEL_DIR": "/opt/ml/model", "SM_CHANNEL_TRAINING": "/opt/ml/input"}
    from_env = PipelineConfig.from_env(env)
    assert from_env.model_dir == Path("/opt/ml/model")
    assert from_env.snapshots_file == Path("/opt/ml/input/snapshots.parquet")

    parser = add_config_arguments(argparse.ArgumentParser())
    args = parser.parse_args(["--model-dir", "elsewhere", "--seed", "7"])
    from_flags = config_from_args(args, env)
    assert from_flags.model_dir == Path("elsewhere")          # flag beats environment
    assert from_flags.snapshots_dir == Path("/opt/ml/input")  # environment beats default
    assert from_flags.seed == 7


# ---------------------------------------------------------------------------
# Strict checks
# ---------------------------------------------------------------------------
def _table():
    """12 rows over the 6 split months that pass every check (see conftest.py)."""
    return make_snapshot_table(rows_per_month=2)


def test_good_table_passes():
    assert table_problems(_table()) == []
    assert check_table(_table()) is not None


@pytest.mark.parametrize("change, message", [
    (lambda t: t.drop(columns=["articles_28d"]), "missing columns"),
    (lambda t: pd.concat([t, t.iloc[:1]]), "duplicate"),
    (lambda t: t.assign(label=2), "label must be 0 or 1"),
    (lambda t: t.assign(articles_28d=float("nan")), "may never be blank"),
    (lambda t: t.assign(articles_28d=-1.0), "negative values"),
    (lambda t: t.assign(share_sport_90d=1.5), "shares outside 0-1"),
    (lambda t: t.assign(snapshot_date="2025-04-01"), "not a date"),
])
def test_bad_tables_are_stopped(change, message):
    with pytest.raises(DataCheckError, match=message):
        check_table(change(_table()))


def test_allowed_blanks_and_negatives_pass():
    table = _table().assign(active_days_trend_28d=-3.0, days_since_promo_end=float("nan"),
                            days_since_last_offer=float("nan"), share_sport_90d=float("nan"))
    assert table_problems(table) == []


# ---------------------------------------------------------------------------
# Dataset and splits
# ---------------------------------------------------------------------------
def test_dataset_splits_and_model_inputs():
    dataset = ChurnDataset(_table(), TimeSplit())
    train = dataset["train"]
    assert len(train.rows) == 6 and len(dataset["validation"].rows) == 2
    X = train.inputs()
    assert list(X.columns) == FEATURE_COLUMNS            # never label, keys or audit columns
    assert "country" not in X.columns and "label" not in X.columns
    assert list(train.segments.columns) == SEGMENT_COLUMNS
    assert train.y.tolist() == [0, 1, 0, 1, 0, 1]
    assert train.groups.tolist() == ["S0", "S1"] * 3


def test_feature_set_refuses_missing_columns():
    with pytest.raises(KeyError, match="extra"):
        FeatureSet("extra", (*BASE_FEATURES.columns, "content_pc_01")).select(_table())


def test_loader_load_checks_the_saved_table(tmp_path):
    config = PipelineConfig(snapshots_dir=tmp_path)
    _table().assign(label=2).to_parquet(config.snapshots_file)
    with pytest.raises(DataCheckError):
        ChurnDataLoader(config).load()
    _table().to_parquet(config.snapshots_file)
    assert set(ChurnDataLoader(config).load().splits) == {"train", "validation", "test"}


class _RecordingStep:
    """A fake feature step that records which rows it was fitted on."""

    def fit(self, train_rows):
        self.fitted_months = set(train_rows["snapshot_date"].dt.month)
        return self

    def transform(self, table):
        return table.assign(extra=1.0)


def test_loader_fits_feature_steps_on_training_rows_only(tmp_path):
    config = PipelineConfig(snapshots_dir=tmp_path)
    _table().to_parquet(config.snapshots_file)
    step = _RecordingStep()
    dataset = ChurnDataLoader(config).load(steps=[step])
    assert step.fitted_months == {4, 5, 6}                       # never Aug, Oct or Nov
    assert "extra" in dataset["test"].rows.columns               # but every row is transformed


def test_split_gap_can_never_go_below_60_days():
    with pytest.raises(ValueError, match="at least 60 days"):
        TimeSplit(min_gap_days=0)
    assert TimeSplit(min_gap_days=90).min_gap_days == 90         # longer is fine


def test_split_dates_are_copied_so_later_changes_do_not_move_the_split():
    dates = dict(PipelineConfig().split_dates)
    split = TimeSplit(dates)
    dates["test"] = pd.to_datetime(["2025-11-01"])
    assert len(split.dates["test"]) == 2


@pytest.mark.parametrize("column", ["label", "subscriber_id", "term_end", "country", "latent_risk"])
def test_feature_sets_refuse_columns_that_may_never_be_inputs(column):
    with pytest.raises(ValueError, match="may never be model inputs"):
        FeatureSet("oops", (*BASE_FEATURES.columns, column))
