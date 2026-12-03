"""Tests for the driver explanations in churn/analysis/explain.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.analysis.explain import (
    INPUT_GROUPS,
    TRUTH_COLUMNS,
    adjusted_effect,
    compare_drivers,
    driver_curve,
    example_explanations,
    group_pushes,
    grouped_inputs,
    lightgbm_contributions,
    logistic_base_score,
    logistic_contributions,
    logistic_drivers,
    logistic_input_name,
    naive_effect,
    offer_demo_rows,
    offer_lookahead_counts,
    permutation_importance,
    pick_examples,
    planted_effect,
    single_inputs,
    top_n_overlap,
    top_reasons,
)
from churn.data.features import FEATURE_COLUMNS
from churn.models.lightgbm_model import LightGBMModel, as_lightgbm_input, fit_lightgbm
from churn.models.logistic import LOGISTIC_INPUTS, LogisticModel, logistic_pipeline


def _toy_logistic(n=2000, seed=1):
    """A LogisticModel fitted on random rows; the trend has gaps, so it gets a missing flag."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({column: rng.random(n) for column in FEATURE_COLUMNS})
    X["plan"] = rng.choice(["monthly", "annual"], n, p=[0.9, 0.1])
    X["acquisition_channel"] = "organic"
    X.loc[X.index[:200], "active_days_trend_28d"] = np.nan
    risk = 0.05 + 0.3 * (X["plan"] == "annual") + 0.2 * (X["active_days_28d"] < 0.2)
    y = pd.Series((rng.random(n) < risk).astype(int))
    model = LogisticModel()
    model.pipeline = logistic_pipeline(1.0).fit(X, y)
    return model, X


def test_input_names_map_back_to_the_original_inputs():
    assert logistic_input_name("log__tenure_days") == "tenure_days"
    assert logistic_input_name("text__plan_monthly") == "plan"
    assert logistic_input_name("plain__missingindicator_active_days_trend_28d") == "active_days_trend_28d"
    assert logistic_input_name("plain__active_days_28d") == "active_days_28d"
    with pytest.raises(ValueError):
        logistic_input_name("plain__country")


def test_pushes_add_up_to_the_model_score():
    fitted, X = _toy_logistic()
    pushes = logistic_contributions(fitted, X, X)
    score = fitted.pipeline.decision_function(X)   # the model's log-odds
    rebuilt = logistic_base_score(fitted, X) + pushes.sum(axis=1)
    assert np.allclose(rebuilt, score)


def test_one_column_per_input_and_missing_flag_folded_in():
    fitted, X = _toy_logistic()
    pushes = logistic_contributions(fitted, X, X)
    assert list(pushes.columns) == LOGISTIC_INPUTS   # no extra "was missing" column


def test_pushes_average_to_zero_on_the_training_rows():
    fitted, X = _toy_logistic()
    pushes = logistic_contributions(fitted, X, X)
    assert np.allclose(pushes.mean(), 0)


def test_drivers_ranked_by_average_push_and_keep_the_weights():
    fitted, X = _toy_logistic()
    table = logistic_drivers(fitted, X, X)
    assert list(table["input"].sort_values()) == sorted(LOGISTIC_INPUTS)
    assert table["average_push"].is_monotonic_decreasing
    assert table["rank"].tolist() == list(range(1, len(LOGISTIC_INPUTS) + 1))
    trend = table.set_index("input").loc["active_days_trend_28d"]
    assert not np.isnan(trend["missing_weight"])


def test_top_reasons_picks_the_largest_pushes():
    row = pd.Series({"plan": 1.5, "active_days_28d": -0.4, "tenure_days": 0.1, "auto_renew_at_snapshot": -0.9})
    reasons = top_reasons(row, n=2)
    assert reasons["input"].tolist() == ["plan", "auto_renew_at_snapshot"]
    assert reasons["effect"].tolist() == ["raises risk", "lowers risk"]


def test_reasons_never_show_section_shares_or_audit_columns():
    row = pd.Series({"share_society_90d": 5.0, "country": 4.0, "age_band": 3.0,
                     "plan": 0.5, "auto_renew_at_snapshot": -0.2})
    reasons = top_reasons(row, n=3)
    assert reasons["input"].tolist() == ["plan", "auto_renew_at_snapshot"]


def test_every_feature_is_in_exactly_one_group():
    members = [name for group in INPUT_GROUPS.values() for name in group]
    assert sorted(members) == sorted(FEATURE_COLUMNS)


def _toy_lightgbm():
    """A small LightGBMModel fitted on random rows with every feature column."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({column: rng.random(600) for column in FEATURE_COLUMNS})
    X["plan"] = rng.choice(["monthly", "annual"], 600)
    X["acquisition_channel"] = rng.choice(["organic", "search"], 600)
    y = pd.Series((rng.random(600) < 0.1 + 0.3 * (X["plan"] == "annual")).astype(int))
    one_setting = {"num_leaves": [7], "min_child_samples": [50], "learning_rate": [0.1]}
    fitted, _ = fit_lightgbm(X.iloc[:400], y.iloc[:400], X.iloc[400:], y.iloc[400:],
                             grid=one_setting)
    model = LightGBMModel()
    model.classifier, model.levels = fitted["model"], fitted["levels"]
    model.booster = model.classifier.booster_
    return model, X


def test_lightgbm_pushes_add_up_to_the_model_score():
    model, X = _toy_lightgbm()
    rows = X.iloc[:10]
    pushes, base = lightgbm_contributions(model, X.iloc[:20], rows)
    assert list(pushes.columns) == FEATURE_COLUMNS
    score = model.booster.predict(as_lightgbm_input(rows, model.levels), raw_score=True)
    assert np.allclose(base + pushes.sum(axis=1), score)


def test_group_pushes_keep_the_row_total():
    pushes = pd.DataFrame({"articles_28d": [0.2, -0.1], "active_days_28d": [0.3, 0.0],
                           "plan": [1.0, -0.5]})
    grouped = group_pushes(pushes)
    assert np.allclose(grouped.sum(axis=1), pushes.sum(axis=1))
    assert np.allclose(grouped["reading activity"], [0.5, -0.1])


def test_compare_drivers_lines_up_both_models():
    logistic = pd.DataFrame({"plan": [1.0, -1.0], "active_days_28d": [0.1, -0.1]})
    lightgbm = pd.DataFrame({"plan": [0.2, -0.2], "active_days_28d": [0.5, -0.5],
                             "share_sport_90d": [0.05, -0.05]})
    by_input, by_group = compare_drivers(logistic, lightgbm)
    assert np.isnan(by_input.loc["share_sport_90d", "average_push_logistic"])
    assert by_input.loc["plan", "rank_logistic"] == 1
    assert by_input.loc["active_days_28d", "rank_lightgbm"] == 1
    assert top_n_overlap(by_input, n=1) == 0
    assert top_n_overlap(by_input, n=2) == 2
    assert "reading mix (coarse sections, app use)" in by_group.index


def test_permutation_finds_the_input_the_score_uses():
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"active_days_28d": rng.random(3000), "tenure_days": rng.random(3000),
                      "plan": rng.choice(["monthly", "annual"], 3000)})
    y = pd.Series((X["active_days_28d"] < 0.1).astype(int))

    def score(rows):
        return -rows["active_days_28d"].to_numpy()   # uses active days only

    table = permutation_importance(score, X, y, single_inputs(X.columns), repeats=3)
    assert table.index[0] == "active_days_28d"
    assert table.loc["active_days_28d", "pr_auc_drop"] > 0.5
    assert table.loc["tenure_days", "pr_auc_drop"] == 0
    assert X["plan"].isin(["monthly", "annual"]).all()   # the input table is not changed


def test_grouped_inputs_keeps_only_used_columns():
    sets = grouped_inputs(["active_days_28d", "days_since_last_active", "plan"])
    assert sets == {"reading activity": ["active_days_28d", "days_since_last_active"],
                    "plan": ["plan"]}


def test_pick_examples_by_rank():
    risk = pd.Series(np.arange(101) / 100, index=range(200, 301))[::-1]   # any order, any index
    examples = pick_examples(risk, {"high": 0.99, "medium": 0.50, "low": 0.05})
    assert examples == {"high": 299, "medium": 250, "low": 205}


def test_driver_curve_two_ways_and_missing_rows_left_out():
    X = pd.DataFrame({"auto_renew_at_snapshot": [0, 0, 1, 1, 1, 1],
                      "active_days_trend_28d": [1.0, np.nan, 2.0, 3.0, np.nan, 4.0]})
    y = pd.Series([1, 1, 0, 0, 1, 0])

    def probability(rows):   # risk 0.5 when auto-renew is off, 0.1 when on
        return np.where(rows["auto_renew_at_snapshot"] == 1, 0.1, 0.5)

    curve = driver_curve(probability, X, y, "auto_renew_at_snapshot")
    assert curve["actual_rate"].tolist() == [1.0, 0.25]
    assert np.allclose(curve["model_risk"], [0.5, 0.1])
    trend = driver_curve(probability, X, y, "active_days_trend_28d", bins=2)
    assert trend["rows"].sum() == 4   # the two missing trend rows are left out


def test_example_explanations_show_values_and_no_private_columns():
    X = pd.DataFrame({"plan": ["annual", "monthly"], "share_society_90d": [0.9, 0.1],
                      "country": ["UK", "US"]})
    pushes = pd.DataFrame({"plan": [1.7, -0.1], "share_society_90d": [3.0, 3.0],
                           "country": [2.0, 2.0]})
    table = example_explanations(pushes, pd.Series([0.3, 0.02]), X, {"high": 0, "low": 1}, n=3)
    assert set(table["input"]) == {"plan"}
    assert table.loc[table["example"] == "high", "value"].item() == "annual"


def _offer_rows(spec):
    """Rows from (risk group, offered, number of rows, number of lapses) tuples."""
    label, offered, group = [], [], []
    for risk_group, got_offer, n, lapses in spec:
        label += [1] * lapses + [0] * (n - lapses)
        offered += [got_offer] * n
        group += [risk_group] * n
    return np.array(label, dtype=float), np.array(offered), np.array(group)


def test_offer_with_no_effect_looks_harmful_naively_but_not_after_adjusting():
    # Same lapse rate with and without an offer inside each group (25% and 75%), but most
    # offers go to the risky group 2.
    label, offered, group = _offer_rows([(1, False, 8, 2), (1, True, 4, 1),
                                         (2, False, 4, 3), (2, True, 8, 6)])
    assert np.isclose(naive_effect(label, offered), (7 / 12) / (5 / 12) - 1)   # +40%
    assert np.isclose(adjusted_effect(label, offered, group), 0)


def test_adjusted_effect_finds_an_offer_that_halves_lapse():
    # Inside each group the offer halves lapse (50% -> 25%, 100% -> 50%).
    label, offered, group = _offer_rows([(1, False, 8, 4), (1, True, 4, 1),
                                         (2, False, 4, 4), (2, True, 8, 4)])
    assert np.isclose(adjusted_effect(label, offered, group), -0.5)


def test_planted_effect_uses_only_offered_rows():
    p_lapse = np.array([0.08, 0.16, 0.5])
    p_no_offer = np.array([0.10, 0.20, 0.5])
    offered = np.array([True, True, False])
    assert np.isclose(planted_effect(p_lapse, p_no_offer, offered), -0.2)


def _demo_inputs():
    keys = {"subscriber_id": ["S1", "S2"], "snapshot_date": pd.to_datetime(["2025-10-01"] * 2)}
    test_rows = pd.DataFrame({**keys, "term_number": [3, 1], "label": [1, 0],
                              "auto_renew_at_snapshot": [1, 0]})
    predictions = pd.DataFrame({**keys, "score_logistic": [0.3, 0.1]})
    truth = pd.DataFrame({"subscriber_id": ["S1", "S2"], "term_number": [3, 1],
                          "offered": [True, False],
                          "offer_date": pd.to_datetime(["2025-09-25", None]),
                          "p_lapse": [0.2, 0.05], "p_lapse_no_offer": [0.25, 0.05],
                          "auto_renew_at_expiry_truth": [0, 0]})
    return test_rows, predictions, truth


def test_offer_demo_rows_join_and_lookahead_counts():
    rows = offer_demo_rows(*_demo_inputs())
    assert rows["offered"].tolist() == [True, False]
    counts = offer_lookahead_counts(rows)
    assert counts == {"rows": 2, "auto_renew_changed_after_snapshot": 1,
                      "changed_and_offered": 1, "changed_and_offered_before_snapshot": 1}


def test_offer_demo_rows_refuses_unmatched_renewals():
    test_rows, predictions, truth = _demo_inputs()
    with pytest.raises(ValueError):
        offer_demo_rows(test_rows, predictions, truth.iloc[:1])


def test_ground_truth_never_reaches_model_inputs():
    truth_names = set(TRUTH_COLUMNS) | {"auto_renew_at_expiry_truth", "p_lapse", "lapsed"}
    assert not truth_names & set(FEATURE_COLUMNS)
    # Model-side code never reads the ground-truth folder; only the generator writes it,
    # snapshots.py names it to refuse it, and explain.py reads it for the offer demo.
    src = Path(__file__).resolve().parents[1] / "src"
    readers = {path.name for path in src.rglob("*.py") if "ground_truth" in path.read_text()}
    assert readers == {"generate.py", "snapshots.py", "explain.py"}
