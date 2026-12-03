"""The training pipeline: one defined sequence of steps, run in one of two modes.

    load data -> fit models -> calibrate -> predict validation
              -> validate:   freeze the validation fingerprint, the run settings and the
                             top-5% cutoffs; then save the models
              -> score-test: check the freeze; only then save the models and score test
              -> describe the run (model_info.json)

`make train` runs `validate`, then `score-test` (decision log: "Phase 6b test guard: two
separate runs"). What the guard proves (leakage review S3):
- score-test refits every model from scratch and scores test only if the validation
  predictions reproduce the freeze exactly AND the run settings (split dates, gap, seed,
  models and their feature sets) are the frozen ones;
- once test has been scored, the freeze is committed as docs/checks/frozen_validation.json.
  From then on validate refuses to freeze a different model, and score-test refuses unless
  it matches the committed freeze, so a changed model cannot quietly get a second look at
  test. Overriding this needs force_refreeze (`--force-refreeze`), to be stated in the
  write-up.
A refused run saves nothing, so the saved models always match the freeze (S4).
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from churn.config import PipelineConfig
from churn.data.features import FEATURE_COLUMNS, LABEL_COLUMN
from churn.data.loader import (
    KEY_COLUMNS,
    SEGMENT_COLUMNS,
    ChurnDataLoader,
    ChurnDataset,
    DataSplit,
)
from churn.evaluation.metrics import validation_cutoff
from churn.models.logistic import LogisticModel
from churn.models.registry import MODELS, build_models

MODES = ("validate", "score-test")
# Columns copied into the predictions files, for evaluation and segment reports only.
# country and age_band are audit columns (fairness checks), never model inputs.
KEEP_COLUMNS = [*KEY_COLUMNS, LABEL_COLUMN, *SEGMENT_COLUMNS]
FROZEN_FILE = "frozen_validation.json"   # in model_dir, and the committed copy in checks_dir


# ---------------------------------------------------------------------------
# Small helpers (used by the pipeline; tested on their own)
# ---------------------------------------------------------------------------
def predictions_table(split: DataSplit, models: dict, held_out: dict | None = None) -> pd.DataFrame:
    """The kept columns of one split, plus per model:

    score_<model>: raw scores, used for ranking (who goes on the list);
    prob_<model>:  calibrated probabilities (models only), used for probability checks.
    On validation, pass `held_out` so prob_<model> holds the held-out calibrated values.
    """
    table = split.rows[KEEP_COLUMNS].copy()
    for name, model in models.items():
        X = split.inputs(model.features)
        table[f"score_{name}"] = model.score(X)
        if model.has_probability:
            table[f"prob_{name}"] = held_out[name] if held_out is not None else model.predict_proba(X)
    return table


def predictions_checksum(predictions: pd.DataFrame) -> str:
    """A fingerprint of the predictions' content: it changes if any row or score changes."""
    row_hashes = pd.util.hash_pandas_object(predictions, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def run_settings(models: dict, time_split, seed: int) -> dict:
    """The settings a frozen run depends on; score-test must use exactly the same ones."""
    return {
        "split_dates": {period: [str(d.date()) for d in dates] for period, dates in time_split.dates.items()},
        "min_gap_days": time_split.min_gap_days,
        "seed": seed,
        "models": {name: model.features.name for name, model in models.items()},
    }


def freeze_validation(predictions: pd.DataFrame, model_names, model_dir: Path,
                      settings: dict | None = None) -> dict:
    """Save the validation fingerprint, the run settings and top-5% cutoffs before test is scored.

    The cutoff is the raw score marking each model's validation top 5%. On test, the share
    above it shows drift. The rules have ties, so their own validation share above the
    cutoff can be a little under 5%; it is saved for comparison.
    """
    cutoffs = {name: validation_cutoff(predictions[f"score_{name}"]) for name in model_names}
    frozen = {
        "checksum": predictions_checksum(predictions),
        "rows": len(predictions),
        "cutoffs": cutoffs,
        "validation_share_above_cutoff": {
            name: float((predictions[f"score_{name}"] > cutoff).mean())
            for name, cutoff in cutoffs.items()
        },
        "settings": settings,
    }
    (Path(model_dir) / FROZEN_FILE).write_text(json.dumps(frozen, indent=2))
    return frozen


def check_frozen(predictions: pd.DataFrame, model_dir: Path, settings: dict | None = None,
                 committed: Path | None = None) -> dict:
    """Refuse to score test unless this run reproduces the frozen validation run.

    The checksum must match the local freeze, the run settings must be the frozen ones,
    and, if a committed freeze exists, the checksum must match that too.
    """
    path = Path(model_dir) / FROZEN_FILE
    if not path.exists():
        raise ValueError("No frozen validation run: run the pipeline in 'validate' mode first")
    frozen = json.loads(path.read_text())
    checksum = predictions_checksum(predictions)
    if checksum != frozen["checksum"]:
        raise ValueError("Validation predictions differ from the frozen run, so the model to be "
                         "tested is not the reviewed one; test was not scored")
    if frozen.get("settings") != settings:
        raise ValueError(f"Run settings differ from the frozen run (frozen: {frozen.get('settings')}, "
                         f"now: {settings}); test was not scored")
    check_committed(checksum, committed)
    return frozen


def check_committed(checksum: str, committed: Path | None) -> None:
    """Refuse a model that differs from the committed freeze (test was scored with that one)."""
    if committed is None or not Path(committed).exists():
        return
    if json.loads(Path(committed).read_text())["checksum"] != checksum:
        raise ValueError(f"Validation predictions differ from the committed freeze ({committed}): "
                         "test was already scored with a different model. Use force_refreeze "
                         "(--force-refreeze) only on purpose, and say so in the write-up")


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------
class TrainingPipeline:
    """Fit, calibrate, save and score every registered model for one PipelineConfig."""

    def __init__(self, config: PipelineConfig | None = None, model_names=tuple(MODELS)):
        self.config = config or PipelineConfig()
        self.model_names = model_names
        self.dataset: ChurnDataset | None = None
        self.models: dict = {}
        self.held_out: dict = {}

    def run(self, mode: str = "validate", force_refreeze: bool = False) -> dict:
        """Run every step in order. Returns the run description (also saved as model_info.json).

        force_refreeze lets `validate` freeze a model that differs from the committed freeze
        (a deliberate second look at test, to be disclosed).
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        self.load_data()
        self.fit_models()
        self.calibrate_models()
        validation = predictions_table(self.dataset["validation"], self.models, self.held_out)
        settings = run_settings(self.models, self.dataset.time_split, self.config.seed)
        committed = self.config.checks_dir / FROZEN_FILE
        if mode == "score-test":
            frozen = check_frozen(validation, self.config.model_dir, settings, committed)
            print(f"Validation predictions and settings match the frozen run ({frozen['checksum'][:12]}...)")
        else:
            if not force_refreeze:
                check_committed(predictions_checksum(validation), committed)
            frozen = freeze_validation(validation, self.models, self.config.model_dir, settings)
            print(f"Froze validation run: checksum {frozen['checksum'][:12]}..., top-5% cutoffs saved")
        self.save_models()   # only after the freeze check passed (leakage review S4)
        self.write_predictions(validation, "validation")

        if mode == "score-test":   # once, after the frozen run has been reproduced
            self.write_predictions(predictions_table(self.dataset["test"], self.models), "test")
        return self.describe(test_scored=mode == "score-test", checksum=frozen["checksum"])

    # -- steps -------------------------------------------------------------------------------
    def load_data(self) -> None:
        """Read the checked snapshot table and split it by time."""
        self.dataset = ChurnDataLoader(self.config).load()

    def fit_models(self) -> None:
        """Fit every model on train (tuning on validation where needed); save tuning tables.

        The two rules need no fitting. The logistic regression tries 5 penalty strengths and
        LightGBM 12 settings (with early stopping), each chosen on validation PR-AUC.
        """
        self.models = build_models(self.model_names, seed=self.config.seed)
        for name, model in self.models.items():
            model.fit(self.dataset["train"], self.dataset["validation"])
            if model.tuning is not None:
                model.tuning.to_csv(self.config.output_dir / f"{name}_tuning.csv", index=False)
                best = model.best_setting()
                print(f"{name}: best of {len(model.tuning)} settings, "
                      f"validation PR-AUC {best['validation_pr_auc']:.3f}")
            if isinstance(model, LogisticModel):
                model.coefficients().to_csv(self.config.output_dir / "logistic_coefficients.csv",
                                            index=False)

    def calibrate_models(self) -> None:
        """Calibrate each model that gives probabilities, on validation (cross-fitted).

        Ranking always uses the raw scores: the chosen correction never changes the order.
        On validation the calibrated values are the held-out ones, so the calibrator never
        scores rows it was fitted on; validation results remain optimistic because
        validation also chose the model settings.
        """
        report = []
        for name, model in self.models.items():
            if not model.has_probability:
                continue
            brier, self.held_out[name] = model.calibrate(self.dataset["validation"])
            report.append({"model": name, **model.calibrator.report(brier)})
            print(f"Calibration {name}: {model.calibrator.method} "
                  f"(cross-fitted Brier {brier[model.calibrator.method]:.5f}, "
                  f"uncalibrated {brier['uncalibrated']:.5f})")
        if report:
            pd.DataFrame(report).to_csv(self.config.output_dir / "calibration.csv", index=False)

    def save_models(self) -> None:
        """Save every fitted model and its calibrator (same file formats as Phase 4)."""
        for model in self.models.values():
            model.save(self.config.model_dir)

    def write_predictions(self, predictions: pd.DataFrame, split: str) -> None:
        path = self.config.output_dir / f"predictions_{split}.parquet"
        predictions.to_parquet(path, index=False)
        print(f"Wrote {len(predictions):,} {split} predictions for {len(self.models)} model(s)")

    def describe(self, test_scored: bool, checksum: str) -> dict:
        """A small description of the run, saved as model_info.json next to the models."""
        info = {
            "models": {name: {"has_probability": model.has_probability}
                       for name, model in self.models.items()},
            "feature_columns": FEATURE_COLUMNS,
            "split_dates": {period: [str(d.date()) for d in dates]
                            for period, dates in self.dataset.time_split.dates.items()},
            "min_gap_days": self.dataset.time_split.min_gap_days,
            "seed": self.config.seed,
            "gaps_days": self.dataset.time_split.gaps(),
            "rows": {period: len(rows) for period, rows in self.dataset.rows().items()},
            "test_scored": test_scored,
            "validation_checksum": checksum,
        }
        path = self.config.model_dir / "model_info.json"
        path.write_text(json.dumps(info, indent=2))
        print(f"Model description: {path}")
        return info
