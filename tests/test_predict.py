"""Tests for batch prediction (make predict): row choice, ranking, the top-5% flag, reasons
and the output columns. The model-loading and SHAP steps are the Phase 5 code (tested in
test_explain.py); here the pieces around them are tested with small tables."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_snapshot_table

from churn.analysis.explain import INPUT_GROUPS
from churn.data.features import FEATURE_COLUMNS
from churn.pipeline.prediction import (
    HIDDEN_REASON_GROUPS,
    OUTPUT_COLUMNS,
    build_risk_list,
    rank_by_score,
    risk_reasons,
    share_above_frozen_cutoff,
    snapshot_rows,
    top_share_flag,
)
from churn.pipeline.training import FROZEN_FILE


def test_snapshot_rows_default_to_the_latest_date_and_accept_another():
    table = make_snapshot_table()
    assert snapshot_rows(table)["snapshot_date"].unique() == [pd.Timestamp("2025-11-01")]
    assert snapshot_rows(table, "2025-10-01")["snapshot_date"].unique() == [pd.Timestamp("2025-10-01")]


def test_snapshot_rows_refuse_a_date_with_no_rows():
    with pytest.raises(ValueError, match="No snapshot rows for 2025-07-01"):
        snapshot_rows(make_snapshot_table(), "2025-07-01")


def test_rank_one_is_the_highest_score_and_ranks_are_unique():
    ranks = rank_by_score([0.1, 0.9, 0.5, 0.5])
    assert list(ranks) == [4, 1, 2, 3]          # tie keeps row order


def test_top_share_flag_marks_the_capacity_rounded_up():
    flags = top_share_flag(np.arange(1, 101), k_share=0.05)
    assert flags.sum() == 5 and flags[:5].all()
    assert top_share_flag(np.arange(1, 22), k_share=0.05).sum() == 2   # 1.05 rounds up to 2


def _pushes(values_by_group):
    """One row of SHAP pushes, putting each group's push on its first input."""
    row = pd.Series(0.0, index=FEATURE_COLUMNS)
    for group, value in values_by_group.items():
        row[INPUT_GROUPS[group][0]] = value
    return row.to_frame().T


def test_reasons_are_groups_that_raise_risk_largest_first():
    pushes = _pushes({"auto-renew": 0.4, "reading activity": 0.9, "plan": -1.0, "offers": 0.1})
    reasons = risk_reasons(pushes)
    assert list(reasons.iloc[0]) == ["reading activity", "auto-renew", "offers"]


def test_reasons_never_show_the_reading_mix_and_pad_when_few_raise_risk():
    pushes = _pushes({HIDDEN_REASON_GROUPS[0]: 5.0, "auto-renew": 0.2, "plan": -0.3})
    reasons = risk_reasons(pushes)
    assert list(reasons.iloc[0]) == ["auto-renew", "", ""]


def test_risk_list_has_only_the_agreed_columns_sorted_by_rank():
    rows = make_snapshot_table().head(4).assign(term_end=pd.Timestamp("2025-11-20"))
    reasons = pd.DataFrame({"reason_1": ["auto-renew"], "reason_2": [""], "reason_3": [""]},
                           index=rows.index[[1]])
    table = build_risk_list(rows, score=[0.1, 0.9, 0.3, 0.2], risk=[0.01, 0.4, 0.05, 0.02],
                            reasons=reasons, k_share=0.25)
    assert list(table.columns) == OUTPUT_COLUMNS
    assert not {"label", "country", "age_band"} & set(table.columns)
    assert not any(c.startswith("share_") for c in table.columns)
    assert list(table["rank"]) == [1, 2, 3, 4]
    assert list(table["top_5pct"]) == [True, False, False, False]
    assert table.loc[0, "reason_1"] == "auto-renew" and table.loc[1, "reason_1"] == ""


def test_drift_check_reads_the_frozen_cutoff(tmp_path):
    assert share_above_frozen_cutoff([0.1, 0.2], tmp_path) is None     # nothing frozen yet
    (tmp_path / FROZEN_FILE).write_text(json.dumps({"cutoffs": {"lightgbm": 0.5}}))
    assert share_above_frozen_cutoff([0.1, 0.6, 0.7, 0.2], tmp_path) == 0.5
