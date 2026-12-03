"""Logistic regression: 8 fixed inputs, preprocessing fitted on training rows only.

decision log: "Logistic regression baseline". Missing values are imputed inside the
pipeline with training medians (plus a "was missing" flag), never by the data loader.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn.config import SEED
from churn.models.base import ChurnModel

# Skewed counts get log(1 + x), so a straight-line model fits them better.
LOGISTIC_LOG_INPUTS = ["days_since_last_active", "newsletter_opens_28d", "tenure_days"]
# Used as they are: active days is bounded (0-28), the trend can be negative,
# the price change takes only a few values, auto-renew is 0/1.
LOGISTIC_PLAIN_INPUTS = ["active_days_28d", "active_days_trend_28d", "next_price_change_pct",
                         "auto_renew_at_snapshot"]
LOGISTIC_TEXT_INPUTS = ["plan"]
LOGISTIC_INPUTS = LOGISTIC_LOG_INPUTS + LOGISTIC_PLAIN_INPUTS + LOGISTIC_TEXT_INPUTS
LOGISTIC_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]   # smaller C = stronger L2 penalty


def logistic_pipeline(c_value, seed=SEED):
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
    model = LogisticRegression(C=c_value, max_iter=2000, random_state=seed)
    return make_pipeline(inputs, model)


def fit_logistic(X_train, y_train, X_val, y_val, c_values=LOGISTIC_C_VALUES, seed=SEED):
    """Fit the logistic regression for each penalty strength; keep the best on validation PR-AUC.

    Returns (fitted pipeline, tuning table with one row per C value).
    """
    tuning, best_model, best_score = [], None, -np.inf
    for c_value in c_values:
        model = logistic_pipeline(c_value, seed).fit(X_train, y_train)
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


class LogisticModel(ChurnModel):
    """Logistic regression with 5 penalty strengths, the best chosen on validation PR-AUC."""

    name = "logistic"

    def _fit(self, X_train, y_train, X_val, y_val) -> None:
        self.pipeline, self.tuning = fit_logistic(X_train, y_train, X_val, y_val, seed=self.seed)

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated lapse probability (used for ranking)."""
        return logistic_scores(self.pipeline, X)

    def coefficients(self) -> pd.DataFrame:
        """Weights per (standardised) input, largest first; associations, not causes."""
        return logistic_coefficients(self.pipeline)

    def best_setting(self) -> pd.Series:
        return self.tuning.loc[self.tuning["validation_pr_auc"].idxmax()]

    def _save(self, model_dir: Path) -> None:
        joblib.dump(self.pipeline, model_dir / f"{self.name}.joblib")

    def _load(self, model_dir: Path) -> None:
        self.pipeline = joblib.load(model_dir / f"{self.name}.joblib")
