"""LightGBM: 12 fixed settings, each with early stopping on validation PR-AUC.

decision log: "LightGBM tuning". (Named lightgbm_model.py so it is not confused with the
lightgbm package it imports.)
"""

from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping

from churn.config import SEED
from churn.models.base import ChurnModel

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


def fit_lightgbm(X_train, y_train, X_val, y_val, grid=LGBM_GRID, seed=SEED):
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
        model = LGBMClassifier(**LGBM_FIXED, random_state=seed, **settings)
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


class LightGBMModel(ChurnModel):
    """LightGBM with its 12-setting search. Phase 6's content model is this same class with
    a bigger FeatureSet and the name "lightgbm_content"."""

    name = "lightgbm"

    def _fit(self, X_train, y_train, X_val, y_val) -> None:
        fitted, self.tuning = fit_lightgbm(X_train, y_train, X_val, y_val, seed=self.seed)
        self.classifier = fitted["model"]
        self.levels = fitted["levels"]
        self.booster = self.classifier.booster_

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated lapse probability (used for ranking)."""
        X_ready = as_lightgbm_input(X, self.levels)
        if getattr(self, "classifier", None) is not None:
            return self.classifier.predict_proba(X_ready)[:, 1]
        return self.booster.predict(X_ready)   # a model loaded from its saved file

    def best_setting(self) -> pd.Series:
        """The tuning row with the highest validation PR-AUC."""
        return self.tuning.loc[self.tuning["validation_pr_auc"].idxmax()]

    def _save(self, model_dir: Path) -> None:
        self.booster.save_model(str(model_dir / f"{self.name}.txt"))

    def _load(self, model_dir: Path) -> None:
        self.classifier = None
        self.booster = lgb.Booster(model_file=str(model_dir / f"{self.name}.txt"))
        # The saved file keeps the category levels learned from training, one list per text
        # column in the order the columns appear; match them to the columns by name.
        text_columns = [c for c in self.booster.feature_name() if c in CATEGORICAL_COLUMNS]
        self.levels = dict(zip(text_columns, self.booster.pandas_categorical))
