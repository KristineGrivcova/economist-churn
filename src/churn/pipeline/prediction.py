"""Batch prediction (`make predict`): the ranked risk list a retention team would get.

    load snapshot rows for one date -> load the saved LightGBM and its calibrator (no refit)
    -> score and rank -> flag the top 5% -> top 3 reasons for the flagged rows -> write a CSV

The list uses LightGBM (decision log: "make predict uses LightGBM"). On test it tied with the
logistic regression, which the pre-set rule picked as the simpler model; LightGBM is used
here for practical reasons (text and missing inputs handled directly, curved effects).

Reasons are interventional SHAP pushes (the Phase 5 method), added up within groups of
related inputs so that look-alike inputs count as one reason. Only groups that push risk
UP are shown. The "reading mix" group (coarse section shares, app use) is never shown as a
person's reason, and the list has no label, country or age band. Reasons are associations
the model learned, not causes, and SHAP estimates them from a sample of training rows.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from churn.analysis.explain import (
    SHAP_BACKGROUND_ROWS,
    group_pushes,
    lightgbm_contributions,
    sample_rows,
)
from churn.config import PipelineConfig, add_config_arguments, config_from_args
from churn.data.loader import ChurnDataLoader, DataSplit
from churn.evaluation.metrics import HEADLINE_K
from churn.models.lightgbm_model import LightGBMModel
from churn.pipeline.training import FROZEN_FILE

REASONS_PER_ROW = 3
HIDDEN_REASON_GROUPS = ["reading mix (coarse sections, app use)"]   # privacy: never a reason
OUTPUT_COLUMNS = ["subscriber_id", "snapshot_date", "term_end", "risk", "rank", "top_5pct",
                  "reason_1", "reason_2", "reason_3"]


def snapshot_rows(table: pd.DataFrame, snapshot_date=None) -> pd.DataFrame:
    """The rows of one snapshot date (the latest one if no date is given)."""
    if snapshot_date is None:
        snapshot_date = table["snapshot_date"].max()
    snapshot_date = pd.Timestamp(snapshot_date)
    rows = table[table["snapshot_date"] == snapshot_date]
    if rows.empty:
        dates = sorted(table["snapshot_date"].dt.strftime("%Y-%m-%d").unique())
        raise ValueError(f"No snapshot rows for {snapshot_date:%Y-%m-%d}; available: {dates}")
    return rows


def rank_by_score(score) -> np.ndarray:
    """Rank 1 = highest score. Ties keep their row order, so the ranks are unique."""
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def top_share_flag(ranks, k_share=HEADLINE_K) -> np.ndarray:
    """True for the top k_share of rows by rank (the team's capacity, e.g. 5%)."""
    n_flagged = math.ceil(k_share * len(ranks))
    return np.asarray(ranks) <= n_flagged


def risk_reasons(pushes: pd.DataFrame, n=REASONS_PER_ROW) -> pd.DataFrame:
    """Each row's n groups of related inputs that push its risk up the most.

    pushes: SHAP pushes per input (one column per feature). Groups that lower risk, and the
    hidden groups, are never listed; a row with fewer than n such groups gets empty strings.
    """
    by_group = group_pushes(pushes).drop(columns=HIDDEN_REASON_GROUPS, errors="ignore")
    reasons = []
    for _, row in by_group.iterrows():
        raising = row[row > 0].sort_values(ascending=False).index[:n].tolist()
        reasons.append(raising + [""] * (n - len(raising)))
    columns = [f"reason_{i}" for i in range(1, n + 1)]
    return pd.DataFrame(reasons, columns=columns, index=pushes.index)


def build_risk_list(rows: pd.DataFrame, score, risk, reasons: pd.DataFrame,
                    k_share=HEADLINE_K) -> pd.DataFrame:
    """The output table, highest risk first. Reasons are filled for flagged rows only."""
    table = rows[["subscriber_id", "snapshot_date", "term_end"]].copy()
    table["risk"] = np.round(np.asarray(risk, dtype=float), 4)
    table["rank"] = rank_by_score(score)
    table["top_5pct"] = top_share_flag(table["rank"], k_share)
    table = table.join(reasons).fillna({c: "" for c in reasons.columns})
    return table.sort_values("rank")[OUTPUT_COLUMNS].reset_index(drop=True)


def share_above_frozen_cutoff(score, model_dir: Path, model_name="lightgbm"):
    """Share of rows above the frozen validation top-5% cutoff (a drift check), or None."""
    path = Path(model_dir) / FROZEN_FILE
    if not path.exists():
        return None
    cutoff = json.loads(path.read_text())["cutoffs"][model_name]
    return float(np.mean(np.asarray(score, dtype=float) >= cutoff))


def predict(config: PipelineConfig | None = None, snapshot_date=None) -> pd.DataFrame:
    """Score one snapshot date with the saved LightGBM and write the ranked risk list."""
    config = config or PipelineConfig()
    model = LightGBMModel.load(config.model_dir)
    dataset = ChurnDataLoader(config).load()
    rows = snapshot_rows(dataset.table, snapshot_date)
    X = DataSplit("predict", rows).inputs(model.features)

    score = model.score(X)
    risk = model.predict_proba(X)
    flagged = top_share_flag(rank_by_score(score))

    background = sample_rows(dataset["train"].inputs(model.features), SHAP_BACKGROUND_ROWS,
                             seed=config.seed)
    pushes, _ = lightgbm_contributions(model, background, X[flagged], seed=config.seed)
    risk_list = build_risk_list(rows, score, risk, risk_reasons(pushes))

    date = rows["snapshot_date"].iloc[0]
    config.predictions_dir.mkdir(parents=True, exist_ok=True)
    path = config.predictions_dir / f"risk_list_{date:%Y-%m-%d}.csv"
    risk_list.to_csv(path, index=False)

    drift = share_above_frozen_cutoff(score, config.model_dir)
    print(f"Scored {len(rows):,} renewal-due subscribers for {date:%Y-%m-%d} with LightGBM; "
          f"{int(flagged.sum()):,} flagged (top {HEADLINE_K:.0%}), average risk {np.mean(risk):.1%}")
    if drift is not None:
        print(f"Drift check: {drift:.1%} are above the frozen validation top-5% cutoff "
              f"(far from 5% is a warning that the scores have shifted)")
    print(f"Wrote {path}")
    return risk_list


def main(argv=None) -> None:
    """`make predict`: the ranked risk list for one snapshot date (default: the latest)."""
    parser = argparse.ArgumentParser(description="Score renewal-due subscribers with the saved model.")
    add_config_arguments(parser)
    parser.add_argument("--snapshot-date", default=None,
                        help="snapshot date to score, e.g. 2025-10-01 (default: the latest)")
    args = parser.parse_args(argv)
    predict(config_from_args(args), args.snapshot_date)


if __name__ == "__main__":
    main()
