"""Calibration (decision log: "Calibration method").

Calibration makes a predicted 10% risk mean that about 10% really lapse. Ranking always uses
the raw scores; the correction never changes the order.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold

from churn.config import SEED

# Two corrections are compared on validation; both keep the order of subscribers
# (isotonic can create ties).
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


def choose_calibrator(p, y, groups, seed=SEED):
    """Pick the method with the lower cross-fitted Brier score, then refit it on all rows.

    Returns (calibrator, brier, held_out_predictions_of_the_winner), where
    calibrator = {"method": name, "model": fitted correction}.
    """
    brier, held_out = cross_fitted_calibration(p, y, groups, seed=seed)
    method = min(CALIBRATORS, key=lambda name: brier[name])
    fit, _ = CALIBRATORS[method]
    calibrator = {"method": method, "model": fit(np.asarray(p, dtype=float), np.asarray(y))}
    return calibrator, brier, held_out[method]


def apply_calibrator(calibrator, p):
    """Calibrated probabilities from raw model probabilities."""
    _, apply = CALIBRATORS[calibrator["method"]]
    return apply(calibrator["model"], p)


class Calibrator:
    """A fitted correction (Platt or isotonic) from raw scores to probabilities.

    Saved as the same {"method", "model"} dict as before, so the file format is unchanged.
    """

    def __init__(self, method: str, model):
        self.method = method
        self.model = model

    @classmethod
    def choose(cls, p, y, groups, seed: int = SEED):
        """Cross-fitted choice of method, refitted on all rows.

        Returns (calibrator, brier, held_out): held_out = the winner's predictions for each
        row from a calibrator that did not see it.
        """
        chosen, brier, held_out = choose_calibrator(p, y, groups, seed=seed)
        return cls(chosen["method"], chosen["model"]), brier, held_out

    def apply(self, p) -> np.ndarray:
        """Calibrated probabilities from raw scores."""
        return apply_calibrator({"method": self.method, "model": self.model}, p)

    def report(self, brier: dict) -> dict:
        """One row for calibration.csv: method, Brier scores and (Platt) slope and intercept."""
        row = {"chosen": self.method, **{f"brier_{name}": value for name, value in brier.items()}}
        if self.method == "platt":   # slope 1, intercept 0 = no change
            row["platt_slope"] = self.model.coef_[0][0]
            row["platt_intercept"] = self.model.intercept_[0]
        return row

    def save(self, path: Path) -> None:
        joblib.dump({"method": self.method, "model": self.model}, path)

    @classmethod
    def load(cls, path: Path) -> "Calibrator":
        saved = joblib.load(path)
        return cls(saved["method"], saved["model"])
