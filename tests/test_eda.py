"""Tests for the EDA tables (churn/analysis/eda.py)."""

import pandas as pd

from churn.analysis.eda import (
    ENGAGEMENT_FEATURES,
    definition_table,
    eda_rows,
    engaged_gap_by_plan,
    feature_gaps,
    lapse_by_all_features,
    lapse_by_feature,
    monthly_plan_check,
    section_mix,
    value_groups,
    zero_share_check,
)
from churn.data.features import FEATURE_COLUMNS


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


# ---------------------------------------------------------------------------
# Phase 3b: lapse rate by every engagement feature
# ---------------------------------------------------------------------------
def test_engagement_features_are_all_model_features_once():
    assert len(ENGAGEMENT_FEATURES) == 23
    assert len(set(ENGAGEMENT_FEATURES)) == 23
    assert set(ENGAGEMENT_FEATURES) <= set(FEATURE_COLUMNS)


def test_value_groups_one_group_per_value_when_few_values():
    values = pd.Series([0, 1, 2, 2, 3, 3, 3, 1] * 25, name="x")
    groups = value_groups(values, n_groups=8, min_share=0.0)
    assert list(groups.cat.categories) == ["0", "1", "2", "3"]
    assert groups.iloc[0] == "0"


def test_value_groups_common_value_gets_its_own_group():
    # Half the rows are zero; the other 100 values are split into equal-size groups.
    values = pd.Series([0] * 100 + list(range(1, 101)), name="x")
    groups = value_groups(values, n_groups=5, min_share=0.0)
    assert list(groups.cat.categories) == ["0", "1-25", "26-50", "51-75", "76-100"]
    assert (groups[:100] == "0").all()


def test_value_groups_small_group_joins_smaller_neighbour():
    # Value 3 has 1 row of 61: under 5%, so it joins value 2 (smaller than value 4).
    values = pd.Series([1] * 20 + [2] * 10 + [3] + [4] * 30, name="x")
    groups = value_groups(values, n_groups=8, min_share=0.05)
    assert list(groups.cat.categories) == ["1", "2-3", "4"]
    assert groups.iloc[30] == "2-3"


def test_value_groups_leave_missing_values_out():
    values = pd.Series([0.1, None, 0.3, 0.3], name="x")
    groups = value_groups(values, n_groups=8, min_share=0.0)
    assert groups.isna().tolist() == [False, True, False, False]
    assert list(groups.cat.categories) == ["0.10", "0.30"]


def _feature_table():
    # 'x' is 0 or 1; lapse is 50% at x = 0 and 0% at x = 1 for monthly rows.
    return pd.DataFrame({
        "x": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1],
        "label": [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
        "plan": ["monthly"] * 8 + ["annual"] * 2,
    })


def test_lapse_by_feature_rates_per_group():
    result = lapse_by_feature(_feature_table(), "x").set_index("group")
    assert result.loc["0", "rows"] == 5
    assert result.loc["0", "rate"] == 0.6
    assert result.loc["1", "rate"] == 0.2
    assert result["share_of_rows"].sum() == 1.0


def test_feature_gaps_sorted_largest_first():
    table = _feature_table()
    table["y"] = [0, 0, 1, 1, 0, 1, 0, 1, 0, 1]   # 40% lapse whatever y is
    gaps = feature_gaps(lapse_by_all_features(table, features=["y", "x"]))
    assert gaps.index.tolist() == ["x", "y"]
    assert abs(gaps.loc["x", "gap"] - 0.4) < 1e-12


def test_monthly_plan_check_uses_monthly_rows_only():
    check = monthly_plan_check(_feature_table(), ["x"]).iloc[0]
    assert abs(check["gap_all_rows"] - 0.4) < 1e-12
    assert check["gap_monthly_only"] == 0.5
    assert check["highest_monthly_only"] == 0.5


def test_zero_share_check_separates_volume_from_section():
    # Lapse depends only on volume: light readers (5 articles) lapse 50%, heavy (50) 0%.
    # Light readers mostly have a zero sport share, so zero looks worse overall,
    # but within each volume band zero and non-zero lapse at the same rate.
    table = pd.DataFrame({
        "articles_90d": [5] * 8 + [50] * 8,
        "share_sport_90d": [0, 0, 0, 0, 0, 0, 0.1, 0.1] + [0, 0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
        "label": [1, 0, 1, 0, 1, 0, 1, 0] + [0] * 8,
    })
    result = zero_share_check(table, sections=["share_sport_90d"], n_bands=2).iloc[0]
    assert result["section"] == "sport"
    assert result["difference_overall"] > 0.2
    assert abs(result["difference_within_volume"]) < 1e-12
    assert result["median_articles_if_zero"] == 5.0


def test_value_groups_labels_near_zero_and_negative():
    shares = pd.Series([0.0] * 40 + [0.001] * 20 + [0.02] * 20 + [0.5] * 20, name="share")
    labels = list(value_groups(shares, n_groups=3, min_share=0.0).cat.categories)
    assert labels == ["0", ">0-0.02", "0.50"]
    trend = pd.Series([-16, -10, -4, 3, 5, 8], name="trend")
    labels = list(value_groups(trend, n_groups=2, min_share=0.0).cat.categories)
    assert labels == ["-16 to -4", "3-8"]
