"""Tests for the models in src/churn/model.py."""

import numpy as np
import pandas as pd

from churn.features import FEATURE_COLUMNS
from churn.model import (
    CALIBRATORS,
    apply_calibrator,
    as_lightgbm_input,
    category_levels,
    choose_calibrator,
    fit_lightgbm,
    fit_logistic,
    grid_settings,
    lightgbm_scores,
    logistic_coefficients,
    plan_rule_scores,
    recency_rule_scores,
)


def test_recency_rule_ranks_longer_since_last_read_as_riskier():
    X = pd.DataFrame({"days_since_last_active": [1, 10, 91], "active_days_28d": [20, 20, 0]})
    scores = recency_rule_scores(X)
    assert scores[0] < scores[1] < scores[2]


def test_recency_rule_breaks_ties_by_fewer_active_days():
    X = pd.DataFrame({"days_since_last_active": [3, 3], "active_days_28d": [20, 5]})
    scores = recency_rule_scores(X)
    assert scores[1] > scores[0]   # same days since last read, fewer active days = riskier


def test_tie_break_never_outweighs_one_extra_day():
    # Most active possible at 4 days vs least active possible at 3 days.
    X = pd.DataFrame({"days_since_last_active": [4, 3], "active_days_28d": [28, 0]})
    scores = recency_rule_scores(X)
    assert scores[0] > scores[1]


def _toy_model_data(n, seed, channels=("organic", "search")):
    """Random rows with every feature column; lapse depends on active days and plan."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({column: rng.random(n) for column in FEATURE_COLUMNS})
    X["plan"] = rng.choice(["monthly", "annual"], n)
    X["acquisition_channel"] = rng.choice(list(channels), n)
    risk = 0.05 + 0.3 * (X["plan"] == "annual") + 0.2 * (X["active_days_28d"] < 0.2)
    y = pd.Series((rng.random(n) < risk).astype(int))
    return X, y


def test_lightgbm_uses_exactly_the_feature_columns():
    X_train, y_train = _toy_model_data(2000, seed=1)
    X_val, y_val = _toy_model_data(1000, seed=2)
    one_setting = {"num_leaves": [7], "min_child_samples": [50], "learning_rate": [0.1]}
    fitted, tuning = fit_lightgbm(X_train, y_train, X_val, y_val, grid=one_setting)
    assert list(fitted["model"].feature_name_) == FEATURE_COLUMNS
    assert len(tuning) == 1
    scores = lightgbm_scores(fitted, X_val)
    assert ((scores > 0) & (scores < 1)).all()


def test_text_levels_come_from_training_rows_only():
    X_train, _ = _toy_model_data(100, seed=3)
    X_later, _ = _toy_model_data(100, seed=4, channels=("organic", "brand_new_channel"))
    levels = category_levels(X_train)
    assert levels["acquisition_channel"] == ["organic", "search"]
    ready = as_lightgbm_input(X_later, levels)
    unseen = X_later["acquisition_channel"] == "brand_new_channel"
    assert ready.loc[unseen, "acquisition_channel"].isna().all()   # unseen value -> missing


def test_grid_has_the_twelve_agreed_settings():
    assert len(grid_settings()) == 12


def test_logistic_uses_eight_inputs_and_learns_preprocessing_from_training_only():
    X_train, y_train = _toy_model_data(2000, seed=5)
    X_val, y_val = _toy_model_data(1000, seed=6)
    X_val["tenure_days"] = X_val["tenure_days"] + 1000   # later data looks very different
    fitted, tuning = fit_logistic(X_train, y_train, X_val, y_val, c_values=[1.0])
    assert list(fitted.feature_names_in_) == FEATURE_COLUMNS   # fitted on get_xy's columns
    assert len(tuning) == 1
    scaler = fitted[0].named_transformers_["log"][-1]
    assert np.allclose(scaler.mean_[0], np.log1p(X_train["days_since_last_active"]).mean())
    used = set(fitted[0].get_feature_names_out())
    assert not any("share_" in name for name in used)          # only the 8 agreed inputs
    assert set(logistic_coefficients(fitted)["input"]) == used


def _over_predicted_toy(n, seed):
    """True risk p; the 'model' predicts twice the true risk (over-predicts, like ours)."""
    rng = np.random.default_rng(seed)
    p_true = rng.beta(1, 25, n)
    y = (rng.random(n) < p_true).astype(int)
    return np.clip(2 * p_true, 0, 0.99), y


def test_calibrators_keep_the_order_of_subscribers():
    p, y = _over_predicted_toy(5000, seed=7)
    order = np.argsort(p)
    for name in ("platt", "isotonic"):
        fit, apply = CALIBRATORS[name]
        calibrated = apply(fit(p, y), p)
        assert ((calibrated >= 0) & (calibrated <= 1)).all()
        assert (np.diff(calibrated[order]) >= -1e-12).all()   # never reverses the ranking


def test_calibration_fixes_over_prediction_and_picks_the_lower_brier():
    p, y = _over_predicted_toy(20000, seed=8)
    groups = np.arange(len(p))
    calibrator, brier, held_out = choose_calibrator(p, y, groups)
    assert brier[calibrator["method"]] == min(brier["platt"], brier["isotonic"])
    assert abs(held_out.mean() - y.mean()) < abs(p.mean() - y.mean()) / 4
    assert abs(apply_calibrator(calibrator, p).mean() - y.mean()) < 0.005


def test_plan_rule_orders_annual_then_auto_renew_off_then_recency():
    X = pd.DataFrame({
        "plan": ["monthly", "monthly", "monthly", "annual"],
        "auto_renew_at_snapshot": [1, 1, 0, 1],
        "days_since_last_active": [91, 2, 1, 1],
        "active_days_28d": [0, 20, 28, 28],
    })
    order = np.argsort(-plan_rule_scores(X))
    # annual first; then auto-renew off; then the longest since last read; most recent last
    assert order.tolist() == [3, 2, 0, 1]
