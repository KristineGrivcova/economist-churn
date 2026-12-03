"""The base class every churn model extends (decision log: "Phase 6b restructure").

A new model writes only two methods:
    _fit(X_train, y_train, X_val, y_val)   fit (and tune on validation, if it needs to)
    _score(X) -> scores                    higher = riskier; used for ranking
and, if it has a saved file, _save(model_dir) / _load(model_dir).

Everything else is shared: the input check (a model only ever sees exactly its FeatureSet,
so the label, keys and audit columns can never reach it), calibration, calibrated
probabilities, and saving or loading the model with its calibrator.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from churn.config import SEED
from churn.data.features import BASE_FEATURES, FeatureSet
from churn.data.loader import DataSplit
from churn.models.calibration import Calibrator


class ChurnModel(ABC):
    """A churn model: fit on train (tuning on validation), score, calibrate, save, load."""

    name: str = "model"              # file names and prediction columns use this
    has_probability: bool = True     # False for the rules: they only rank

    def __init__(self, features: FeatureSet = BASE_FEATURES, seed: int = SEED,
                 name: str | None = None):
        self.features = features
        self.seed = seed
        self.name = name or type(self).name
        self.calibrator: Calibrator | None = None
        self.tuning: pd.DataFrame | None = None

    # -- what each model writes ------------------------------------------------------------
    @abstractmethod
    def _fit(self, X_train: pd.DataFrame, y_train: pd.Series,
             X_val: pd.DataFrame, y_val: pd.Series) -> None:
        """Fit on the training rows; validation may be used only for tuning or early stopping."""

    @abstractmethod
    def _score(self, X: pd.DataFrame) -> np.ndarray:
        """Raw scores, higher = riskier."""

    def _save(self, model_dir: Path) -> None:
        """Write the fitted model to model_dir (nothing to save for the rules)."""

    def _load(self, model_dir: Path) -> None:
        """Read the fitted model back from model_dir."""

    # -- shared behaviour --------------------------------------------------------------------
    def check_inputs(self, X: pd.DataFrame) -> None:
        """Refuse anything other than exactly this model's feature columns, in order."""
        if list(X.columns) != list(self.features.columns):
            raise ValueError(f"{self.name}: inputs are not exactly the '{self.features.name}' "
                             "feature set")

    def fit(self, train: DataSplit, validation: DataSplit) -> "ChurnModel":
        """Fit on the train split; validation is passed for tuning and early stopping only."""
        X_train, X_val = train.inputs(self.features), validation.inputs(self.features)
        self.check_inputs(X_train)
        self._fit(X_train, train.y, X_val, validation.y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Raw scores for model inputs X (used for ranking: who goes on the list)."""
        self.check_inputs(X)
        return np.asarray(self._score(X), dtype=float)

    def score_split(self, split: DataSplit) -> np.ndarray:
        """Raw scores for every row of a split."""
        return self.score(split.inputs(self.features))

    def calibrate(self, validation: DataSplit) -> tuple:
        """Choose and fit the calibrator on validation (Platt vs isotonic, cross-fitted).

        Returns (brier, held_out): Brier scores per method, and held-out calibrated
        probabilities for the validation rows (each from a calibrator that did not see it).
        """
        if not self.has_probability:
            raise ValueError(f"{self.name} only ranks; it has no probabilities to calibrate")
        self.calibrator, brier, held_out = Calibrator.choose(
            self.score_split(validation), validation.y, validation.groups.to_numpy(), seed=self.seed)
        return brier, held_out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated lapse probabilities (used for probability checks, never for ranking)."""
        if self.calibrator is None:
            raise ValueError(f"{self.name} has no calibrator: call calibrate() first")
        return self.calibrator.apply(self.score(X))

    def save(self, model_dir: Path) -> None:
        """Save the model (and its calibrator, if any) in the formats used since Phase 4."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        self._save(model_dir)
        if self.calibrator is not None:
            self.calibrator.save(model_dir / f"calibrator_{self.name}.joblib")

    @classmethod
    def load(cls, model_dir: Path, features: FeatureSet = BASE_FEATURES,
             name: str | None = None) -> "ChurnModel":
        """A fitted model read back from model_dir, with its calibrator if one was saved."""
        model = cls(features=features, name=name)
        model_dir = Path(model_dir)
        model._load(model_dir)
        calibrator_path = model_dir / f"calibrator_{model.name}.joblib"
        if calibrator_path.exists():
            model.calibrator = Calibrator.load(calibrator_path)
        return model
