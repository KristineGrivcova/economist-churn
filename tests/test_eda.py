"""Tests for the Phase 3 EDA tables."""

import pandas as pd

from churn.eda import definition_table, eda_rows, engaged_gap_by_plan, section_mix


def _toy_table():
    # Two months; in each, two engaged rows (8+ days) and two not engaged (< 8 days).
    return pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2025-08-01"] * 4 + ["2025-09-01"] * 4),
        "active_days_28d": [10, 20, 2, 3, 9, 12, 1, 0],
        "label": [0, 0, 1, 0, 1, 0, 1, 1],
    })


def test_eda_rows_drop_test_months():
    table = pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2025-04-01", "2025-09-01", "2025-10-01", "2025-11-01"]),
    })
    kept = eda_rows(table)["snapshot_date"].dt.month.tolist()
    assert kept == [4, 9]


def test_definition_table_rates_and_shares():
    result = definition_table(_toy_table(), thresholds=(8,)).iloc[0]
    assert result["share_engaged"] == 0.5
    assert result["share_lowest_month"] == 0.5
    assert result["share_highest_month"] == 0.5
    assert result["lapse_engaged"] == 0.25
    assert result["lapse_not_engaged"] == 0.75
    assert result["times_higher_if_not_engaged"] == 3.0


def test_section_mix_names_and_difference():
    table = pd.DataFrame({
        "label": [0, 0, 1, 1],
        "share_business_90d": [0.2, 0.4, 0.5, 0.5],
        "share_sport_90d": [0.1, 0.1, 0.0, 0.2],
    })
    mix = section_mix(table)
    assert mix.index.tolist() == ["business", "sport"]
    assert abs(mix.loc["business", "lapsers_minus_renewers"] - 0.2) < 1e-12
    assert abs(mix.loc["sport", "lapsers_minus_renewers"] - 0.0) < 1e-12


def test_engaged_gap_by_plan_splits_plans():
    table = _toy_table()
    table["plan"] = ["monthly", "monthly", "monthly", "monthly", "annual", "annual", "annual", "annual"]
    result = engaged_gap_by_plan(table)
    assert result["plan"].tolist() == ["annual", "annual", "monthly", "monthly"]
    monthly = result[result["plan"] == "monthly"].set_index("engaged")
    assert monthly.loc[True, "rate"] == 0.0
    assert monthly.loc[False, "rate"] == 0.5
