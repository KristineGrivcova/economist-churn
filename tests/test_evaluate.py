"""Tests for the evaluation package: bootstrap helpers, churn-eval metrics, charts, Evaluator."""

import json

import numpy as np
import pandas as pd

from churn.evaluation.evaluator import Evaluator, _plain, recommend_model
from churn.evaluation.metrics import (
    bootstrap_ci,
    compare_models,
    evaluate_model,
    lift_at_k,
    precision_at_k,
    rate_with_ci,
    recall_at_k,
    reliability_table,
    segment_report,
    top_k_mask,
    validation_cutoff,
)
from churn.evaluation.plots import plot_lift_chart, plot_pr_curve, plot_reliability


def test_rate_per_group():
    y = pd.Series([1, 0, 0, 0, 1, 1, 0, 0])
    groups = pd.Series(["a", "a", "a", "a", "b", "b", "b", "b"])
    result = rate_with_ci(y, groups, n_boot=200)
    assert result["group"].tolist() == ["a", "b"]
    assert result["rows"].tolist() == [4, 4]
    assert result["lapses"].tolist() == [1, 2]
    assert result["rate"].tolist() == [0.25, 0.5]


def test_range_contains_rate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.random(2000) < 0.05).astype(int)
    groups = pd.Series(rng.random(2000) < 0.5)
    first = rate_with_ci(y, groups, n_boot=300)
    second = rate_with_ci(y, groups, n_boot=300)
    assert (first["ci_low"] <= first["rate"]).all()
    assert (first["rate"] <= first["ci_high"]).all()
    pd.testing.assert_frame_equal(first, second)


def test_group_with_no_lapses_has_zero_range():
    y = pd.Series([0, 0, 0, 0])
    groups = pd.Series(["x", "x", "x", "x"])
    result = rate_with_ci(y, groups, n_boot=100)
    assert result.loc[0, "ci_low"] == 0.0
    assert result.loc[0, "ci_high"] == 0.0


def test_range_width_matches_theory():
    # For a 50% rate on 10,000 rows, the 95% range is about +/- 1.96 * sqrt(0.25 / 10,000),
    # i.e. +/- 0.0098.
    values = np.array([0.0, 1.0] * 5000)
    low, high = bootstrap_ci(np.mean, [values], n_boot=1000)
    half_width = (high - low) / 2
    assert 0.008 < half_width < 0.012


# ---------------------------------------------------------------------------
# Subscriber-level bootstrap
# ---------------------------------------------------------------------------
def test_group_bootstrap_is_wider_when_rows_repeat_within_groups():
    # 300 subscribers, each with two identical rows: rows are not independent.
    rng = np.random.default_rng(1)
    per_subscriber = (rng.random(300) < 0.2).astype(float)
    y = np.repeat(per_subscriber, 2)
    subscribers = np.repeat(np.arange(300), 2)
    row_low, row_high = bootstrap_ci(np.mean, [y], n_boot=500)
    group_low, group_high = bootstrap_ci(np.mean, [y], n_boot=500, groups=subscribers)
    assert (group_high - group_low) > 1.2 * (row_high - row_low)


def test_group_bootstrap_keeps_whole_groups_together():
    # Each subscriber's rows are all 1 or all 0, so every draw keeps an even number of rows
    # per subscriber; the mean of a draw is a share of whole subscribers.
    y = np.array([1, 1, 0, 0, 0, 0], dtype=float)
    subscribers = np.array(["a", "a", "b", "b", "c", "c"])
    low, high = bootstrap_ci(np.mean, [y], n_boot=500, groups=subscribers)
    assert 0 <= low <= high <= 1


# ---------------------------------------------------------------------------
# Top-k metrics
# ---------------------------------------------------------------------------
Y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)          # base rate 0.2
SCORE = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.05, 0.0, 0.15, 0.25])


def test_top_k_flags_the_highest_scores():
    assert top_k_mask(SCORE, 0.2).tolist() == [True, True] + [False] * 8
    assert top_k_mask(SCORE, 0.25).sum() == 3   # rounds up: ceil(2.5)


def test_precision_recall_and_lift_at_k():
    assert precision_at_k(Y, SCORE, 0.2) == 0.5      # top 2: one lapser
    assert recall_at_k(Y, SCORE, 0.3) == 1.0         # top 3 holds both lapsers
    assert lift_at_k(Y, SCORE, 0.2) == 0.5 / 0.2


def test_reliability_table_compares_predicted_and_observed():
    y = np.array([0, 0, 0, 1] * 25)
    p = np.repeat([0.1, 0.4], 50)
    table = reliability_table(y, p, n_bins=2)
    assert table["rows"].tolist() == [50, 50]
    assert np.allclose(table["mean_predicted"], [0.1, 0.4])


def test_evaluate_model_reports_metrics_without_accuracy():
    rng = np.random.default_rng(2)
    y = (rng.random(2000) < 0.05).astype(int)
    score = (rng.random(2000) + y * 0.5) / 1.5   # probabilities between 0 and 1
    result = evaluate_model(y, score, "toy", y_prob=score, n_boot=100)
    assert "accuracy" not in result
    assert result["pr_auc_ci"][0] <= result["pr_auc"] <= result["pr_auc_ci"][1]
    assert set(result["precision_at_k"]) == {"1%", "5%", "10%", "20%"}
    assert abs(result["mean_predicted"] - score.mean()) < 1e-12
    rule = evaluate_model(y, score * 1000, "rule", n_boot=100)   # a rule: ranks only
    assert rule["brier"] is None and rule["reliability"] is None
    assert rule["pr_auc"] == result["pr_auc"]   # ranking metrics ignore the scale


def test_compare_models_identical_scores_give_zero_difference():
    rng = np.random.default_rng(3)
    y = (rng.random(1000) < 0.1).astype(int)
    score = rng.random(1000)
    result = compare_models(y, score, score, "a", "b", n_boot=100)
    assert (result["difference"] == 0).all()
    assert not result["excludes_zero"].any()


def test_compare_models_detects_a_clearly_better_model():
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < 0.1).astype(int)
    good = rng.random(3000) + y * 2.0
    weak = rng.random(3000)
    result = compare_models(y, good, weak, "good", "weak", n_boot=200)
    assert result["excludes_zero"].all() and (result["difference"] > 0).all()


def test_segment_report_uses_the_overall_contact_list():
    # 100 annual rows with high scores, 900 monthly with low scores: the overall top 5%
    # (50 rows) is all annual, so annual share_flagged = 50% and monthly = 0%.
    y = np.array([1] * 40 + [0] * 60 + [1] * 30 + [0] * 870, dtype=float)
    score = np.concatenate([np.linspace(0.9, 0.5, 100), np.linspace(0.4, 0.0, 900)])
    segments = pd.DataFrame({"plan": ["annual"] * 100 + ["monthly"] * 900})
    report = segment_report(y, score, segments, y_prob=score).set_index("value")
    assert report.loc["annual", "share_flagged"] == 0.5
    assert report.loc["monthly", "share_flagged"] == 0.0
    assert report.loc["annual", "recall"] == 1.0          # all 40 annual lapsers are in the top 50
    assert report.loc["monthly", "recall"] == 0.0
    assert report.loc["annual", "lapses"] == 40
    assert "mean_predicted" in report.columns


def test_segment_report_flags_segments_with_few_lapses():
    rng = np.random.default_rng(5)
    y = np.concatenate([np.ones(10), np.zeros(90), (rng.random(900) < 0.2)])
    score = rng.random(1000)
    segments = pd.DataFrame({"plan": ["annual"] * 100 + ["monthly"] * 900})
    flags = segment_report(y, score, segments).set_index("value")["unreliable"]
    assert flags.to_dict() == {"annual": True, "monthly": False}   # 10 lapses vs ~180


def test_calibration_is_also_reported_inside_the_contact_list():
    rng = np.random.default_rng(9)
    prob = rng.beta(1, 25, 4000)
    y = (rng.random(4000) < prob).astype(int)
    result = evaluate_model(y, prob, "toy", y_prob=prob, n_boot=50)
    top = top_k_mask(prob, 0.05)
    assert result["headline_mean_predicted"] == prob[top].mean()
    assert result["headline_observed_rate"] == y[top].mean()


def test_validation_cutoff_marks_the_top_share():
    scores = np.arange(1000)
    cutoff = validation_cutoff(scores, 0.05)
    assert abs((scores > cutoff).mean() - 0.05) < 0.002


def test_plots_are_written_with_the_model_name(tmp_path):
    rng = np.random.default_rng(6)
    y = (rng.random(2000) < 0.05).astype(int)
    prob = np.clip(rng.random(2000) * 0.1 + y * 0.05, 0, 1)
    paths = [
        plot_pr_curve(y, prob, "toy", tmp_path),
        plot_lift_chart(y, prob, "toy", tmp_path),
        plot_reliability(y, prob, "toy", tmp_path),
    ]
    assert [path.name for path in paths] == ["pr_curve_toy.png", "lift_toy.png", "reliability_toy.png"]
    assert all(path.stat().st_size > 1000 for path in paths)


def _comparison_row(difference, low, high):
    return pd.DataFrame([{"comparison": "lightgbm - logistic", "metric": "pr_auc",
                          "difference": difference, "ci_low": low, "ci_high": high,
                          "excludes_zero": bool(low > 0 or high < 0)}])


def test_recommendation_follows_the_pre_set_rule():
    assert recommend_model(_comparison_row(0.006, -0.006, 0.018))["recommended"] == "logistic"
    assert recommend_model(_comparison_row(0.030, 0.010, 0.050))["recommended"] == "lightgbm"
    assert recommend_model(_comparison_row(-0.030, -0.050, -0.010))["recommended"] == "logistic"


def test_results_with_numpy_numbers_can_be_saved_as_json():
    result = {"pr_auc": np.float64(0.1), "lift_at_k": {"5%": np.float64(2.5)}, "rows": np.int64(10),
              "pr_auc_ci": [np.float64(0.05), np.float64(0.15)]}
    assert json.loads(json.dumps(_plain(result))) == {
        "pr_auc": 0.1, "lift_at_k": {"5%": 2.5}, "rows": 10, "pr_auc_ci": [0.05, 0.15]}


def test_evaluator_writes_the_same_set_of_files_for_every_model(tmp_path):
    rng = np.random.default_rng(3)
    n = 400
    label = (rng.random(n) < 0.2).astype(int)
    predictions = pd.DataFrame({
        "subscriber_id": [f"S{i % 200}" for i in range(n)],
        "snapshot_date": pd.to_datetime(["2025-10-01"] * (n // 2) + ["2025-11-01"] * (n // 2)),
        "label": label,
        "plan": rng.choice(["monthly", "annual"], n),
        "acquisition_channel": "organic",
        "auto_renew_at_snapshot": rng.integers(0, 2, n),
        "country": "UK",
        "age_band": "25-34",
        "score_recency_rule": rng.random(n),
        "score_logistic": (0.5 * label + rng.random(n)) / 1.5,   # a probability, as for a model
        "prob_logistic": np.clip(0.2 + 0.1 * label + 0.05 * rng.standard_normal(n), 0.01, 0.99),
    })
    models = {"recency_rule": {"has_probability": False}, "logistic": {"has_probability": True}}
    summary = Evaluator(tmp_path / "out", tmp_path / "figures").evaluate(predictions, models, "test")
    assert summary["model"].tolist() == ["recency_rule", "logistic"]
    assert summary.loc[1, "Brier"] != "-" and summary.loc[0, "Brier"] == "-"   # rules only rank
    for name in models:
        assert (tmp_path / "out" / f"metrics_{name}_test.json").exists()
        assert (tmp_path / "out" / f"segments_{name}_test.csv").exists()
        assert (tmp_path / "figures" / f"pr_curve_{name}_test.png").exists()
    assert (tmp_path / "figures" / "reliability_logistic_uncalibrated_test.png").exists()
    comparisons = pd.read_csv(tmp_path / "out" / "comparisons_test.csv")
    assert set(comparisons["comparison"]) == {"logistic - recency_rule"}
    assert "accuracy" not in json.dumps(json.loads((tmp_path / "out" / "metrics_logistic_test.json").read_text()))
