"""Models: the simple-rule baseline, logistic regression and LightGBM.

Every model takes X from features.get_xy, so it can only see FEATURE_COLUMNS.
"""

from itertools import product

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# The rule's tie-break term (28 - active days) is at most 28, so multiplying days since
# last read by 100 keeps the days the main ordering; the tie-break only splits equal days.
TIE_BREAK_SCALE = 100


def recency_rule_scores(X):
    """Risk scores for the "no model" baseline (decision log: "Simple-rule baseline").

    Rank by days since the subscriber last read anything (longer = riskier); among equal
    days, fewer active days in the last 28 ranks as riskier. Higher score = riskier.
    The scores only order subscribers; they are not probabilities.
    """
    days_since_read = X["days_since_last_active"].to_numpy(dtype=float)
    inactive_days = 28 - X["active_days_28d"].to_numpy(dtype=float)
    return days_since_read * TIE_BREAK_SCALE + inactive_days


# The recency score is below 10,000 (at most 91 x 100 + 28), so these weights keep the
# order: annual before monthly, then auto-renew off before on, then the recency score.
ANNUAL_WEIGHT = 1_000_000
AUTO_RENEW_OFF_WEIGHT = 100_000


def plan_rule_scores(X):
    """Second "no model" baseline (decision log: "Second rule baseline (plan-aware)").

    Annual subscribers due for renewal first, then those with auto-renew off, then by the
    recency rule. Uses only contract fields a team already has, plus days since last read.
    Note: shaped after looking at validation, using plan and auto-renew effects from the EDA.
    Higher score = riskier; the scores only order subscribers.
    """
    annual = (X["plan"] == "annual").to_numpy(dtype=float)
    auto_renew_off = 1 - X["auto_renew_at_snapshot"].to_numpy(dtype=float)
    return (annual * ANNUAL_WEIGHT + auto_renew_off * AUTO_RENEW_OFF_WEIGHT
            + recency_rule_scores(X))


# ---------------------------------------------------------------------------
# LightGBM (decision log: "LightGBM tuning")
# ---------------------------------------------------------------------------
SEED = 42
CATEGORICAL_COLUMNS = ["plan", "acquisition_channel"]

# 12 settings: tree size x minimum rows per leaf x learning rate.
LGBM_GRID = {
    "num_leaves": [7, 15, 31],
    "min_child_samples": [50, 200],
    "learning_rate": [0.05, 0.1],
}
# The same for every setting. No imbalance flags (they distort probabilities, D10/D13).
LGBM_FIXED = {
    "objective": "binary",
    "metric": "average_precision",  # PR-AUC: the only metric, so early stopping follows it
    "n_estimators": 2000,          # an upper limit; early stopping picks the real number
    "random_state": SEED,
    "deterministic": True,         # same trees on every run
    "force_row_wise": True,
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 100       # stop when validation PR-AUC has not improved for 100 trees


def category_levels(X_train):
    """The values each text column takes in the training rows (learned from training only)."""
    return {column: sorted(X_train[column].dropna().unique()) for column in CATEGORICAL_COLUMNS}


def as_lightgbm_input(X, levels):
    """Turn the text columns into categories with the training levels.

    A value never seen in training becomes missing, so nothing is learned from later data.
    """
    X = X.copy()
    for column, values in levels.items():
        known = X[column].where(X[column].isin(values))   # unseen values -> missing
        X[column] = pd.Categorical(known, categories=values)
    return X


def grid_settings(grid=LGBM_GRID):
    """Every combination of the grid values, as a list of dicts."""
    names = list(grid)
    return [dict(zip(names, values)) for values in product(*grid.values())]


def fit_lightgbm(X_train, y_train, X_val, y_val, grid=LGBM_GRID):
    """Fit one LightGBM per grid setting and keep the best on validation PR-AUC.

    Each fit stops early when validation PR-AUC stops improving. Validation is used both
    for early stopping and for choosing the setting, so its scores are a little flattering;
    only test results are reported as the honest estimate.
    Returns (fitted, tuning): fitted = {"model": LGBMClassifier, "levels": category levels};
    tuning = one row per setting with its best number of trees and validation PR-AUC.
    """
    levels = category_levels(X_train)
    X_train_ready = as_lightgbm_input(X_train, levels)
    X_val_ready = as_lightgbm_input(X_val, levels)

    tuning, best_model, best_score = [], None, -np.inf
    for settings in grid_settings(grid):
        model = LGBMClassifier(**LGBM_FIXED, **settings)
        model.fit(
            X_train_ready, y_train,
            eval_X=X_val_ready,
            eval_y=y_val,
            callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        score = model.best_score_["valid_0"]["average_precision"]
        tuning.append({**settings, "trees": model.best_iteration_, "validation_pr_auc": score})
        if score > best_score:
            best_model, best_score = model, score

    return {"model": best_model, "levels": levels}, pd.DataFrame(tuning)


def lightgbm_scores(fitted, X):
    """Predicted lapse probability (uncalibrated) from a fitted LightGBM."""
    X_ready = as_lightgbm_input(X, fitted["levels"])
    return fitted["model"].predict_proba(X_ready)[:, 1]


# ---------------------------------------------------------------------------
# Logistic regression (decision log: "Logistic regression baseline")
# ---------------------------------------------------------------------------
# Skewed counts get log(1 + x), so a straight-line model fits them better.
LOGISTIC_LOG_INPUTS = ["days_since_last_active", "newsletter_opens_28d", "tenure_days"]
# Used as they are: active days is bounded (0-28), the trend can be negative,
# the price change takes only a few values, auto-renew is 0/1.
LOGISTIC_PLAIN_INPUTS = ["active_days_28d", "active_days_trend_28d", "next_price_change_pct",
                         "auto_renew_at_snapshot"]
LOGISTIC_TEXT_INPUTS = ["plan"]
LOGISTIC_INPUTS = LOGISTIC_LOG_INPUTS + LOGISTIC_PLAIN_INPUTS + LOGISTIC_TEXT_INPUTS
LOGISTIC_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]   # smaller C = stronger L2 penalty


def logistic_pipeline(c_value):
    """Preprocessing and model in one pipeline, so every step is fitted on training rows only.

    The 8 inputs are picked inside the pipeline, which drops the other feature columns.
    Missing values (e.g. the trend for short history) get the training median plus a
    0/1 "was missing" column; numbers are standardised; plan is one-hot encoded.
    """
    log_steps = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    plain_steps = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                StandardScaler())
    text_steps = OneHotEncoder(handle_unknown="ignore", drop="if_binary")
    inputs = ColumnTransformer(
        [("log", log_steps, LOGISTIC_LOG_INPUTS),
         ("plain", plain_steps, LOGISTIC_PLAIN_INPUTS),
         ("text", text_steps, LOGISTIC_TEXT_INPUTS)],
        remainder="drop",
    )
    model = LogisticRegression(C=c_value, max_iter=2000, random_state=SEED)
    return make_pipeline(inputs, model)


def fit_logistic(X_train, y_train, X_val, y_val, c_values=LOGISTIC_C_VALUES):
    """Fit the logistic regression for each penalty strength; keep the best on validation PR-AUC.

    Returns (fitted pipeline, tuning table with one row per C value).
    """
    tuning, best_model, best_score = [], None, -np.inf
    for c_value in c_values:
        model = logistic_pipeline(c_value).fit(X_train, y_train)
        score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        tuning.append({"C": c_value, "validation_pr_auc": score})
        if score > best_score:
            best_model, best_score = model, score
    return best_model, pd.DataFrame(tuning)


def logistic_scores(fitted, X):
    """Predicted lapse probability from the fitted logistic pipeline."""
    return fitted.predict_proba(X)[:, 1]


def logistic_coefficients(fitted):
    """The model's weights per (transformed) input, largest effect first.

    Inputs are standardised, so weights are comparable: + means associated with higher
    lapse risk, - with lower. These are associations, not causes.
    """
    names = fitted[0].get_feature_names_out()
    weights = fitted[-1].coef_[0]
    table = pd.DataFrame({"input": names, "weight": weights})
    return table.reindex(table["weight"].abs().sort_values(ascending=False).index)


# ---------------------------------------------------------------------------
# Calibration (decision log: "Calibration method")
# ---------------------------------------------------------------------------
# Calibration makes a predicted 10% risk mean that about 10% really lapse. Two corrections
# are compared on validation; both keep the order of subscribers (isotonic can create ties).
CALIBRATION_FOLDS = 5


def _log_odds(p):
    """log(p / (1 - p)), with p kept away from exactly 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y):
    """Platt scaling: a 2-number S-shaped correction, fitted on the model's log-odds."""
    model = LogisticRegression(C=1e6, max_iter=1000)   # C this large = effectively no penalty
    return model.fit(_log_odds(p).reshape(-1, 1), y)


def apply_platt(model, p):
    return model.predict_proba(_log_odds(p).reshape(-1, 1))[:, 1]


def fit_isotonic(p, y):
    """Isotonic regression: a flexible step-shaped correction that only ever goes up."""
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)


def apply_isotonic(model, p):
    return model.predict(np.asarray(p, dtype=float))


CALIBRATORS = {"platt": (fit_platt, apply_platt), "isotonic": (fit_isotonic, apply_isotonic)}


def cross_fitted_calibration(p, y, groups, folds=CALIBRATION_FOLDS, seed=SEED):
    """Compare Platt and isotonic fairly: fit on 4/5 of subscribers, predict the other 1/5.

    Returns (brier, held_out): brier = Brier score (average squared error of the
    probabilities, lower is better) for "uncalibrated", "platt" and "isotonic";
    held_out = each method's predictions, every row predicted by a calibrator that did
    not see it.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    held_out = {name: np.empty(len(p)) for name in CALIBRATORS}
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_rows, predict_rows in splitter.split(p, y, groups):
        for name, (fit, apply) in CALIBRATORS.items():
            calibrator = fit(p[fit_rows], y[fit_rows])
            held_out[name][predict_rows] = apply(calibrator, p[predict_rows])

    brier = {"uncalibrated": brier_score_loss(y, p)}
    brier.update({name: brier_score_loss(y, held_out[name]) for name in CALIBRATORS})
    return brier, held_out


def choose_calibrator(p, y, groups):
    """Pick the method with the lower cross-fitted Brier score, then refit it on all rows.

    Returns (calibrator, brier, held_out_predictions_of_the_winner), where
    calibrator = {"method": name, "model": fitted correction}.
    """
    brier, held_out = cross_fitted_calibration(p, y, groups)
    method = min(CALIBRATORS, key=lambda name: brier[name])
    fit, _ = CALIBRATORS[method]
    calibrator = {"method": method, "model": fit(np.asarray(p, dtype=float), np.asarray(y))}
    return calibrator, brier, held_out[method]


def apply_calibrator(calibrator, p):
    """Calibrated probabilities from raw model probabilities."""
    _, apply = CALIBRATORS[calibrator["method"]]
    return apply(calibrator["model"], p)
