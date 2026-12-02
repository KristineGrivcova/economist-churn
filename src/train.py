"""Train the churn models and write their predictions (SageMaker-compatible entry point).

Runs locally by default. On SageMaker the same script reads its paths from the standard
environment variables (SM_CHANNEL_TRAINING, SM_MODEL_DIR, SM_OUTPUT_DATA_DIR).

Steps:
  1. read the snapshot table and split it by time (train Apr-Jun | val Aug | test Oct-Nov);
  2. take model inputs only through get_xy, and check they are exactly FEATURE_COLUMNS;
  3. score every model on validation (and on test only with --score-test, once all models
     and the calibration are frozen: "score test once");
  4. write one predictions file per split, plus a small description of the models.

Usage: PYTHONPATH=src python src/train.py [--score-test]
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import pandas as pd

from churn.evaluate import validation_cutoff
from churn.features import FEATURE_COLUMNS, get_xy
from churn.model import (
    apply_calibrator,
    choose_calibrator,
    fit_lightgbm,
    fit_logistic,
    lightgbm_scores,
    logistic_coefficients,
    logistic_scores,
    plan_rule_scores,
    recency_rule_scores,
)
from churn.split import SPLIT_DATES, check_gaps, time_split

# Columns copied into the predictions files, for evaluation and segment reports only.
# country and age_band are audit columns (fairness checks), never model inputs.
KEEP_COLUMNS = ["subscriber_id", "snapshot_date", "label", "plan", "acquisition_channel",
                "auto_renew_at_snapshot", "country", "age_band"]


def parse_args():
    """Paths default to SageMaker's environment variables, then to local folders."""
    parser = argparse.ArgumentParser(description="Train churn models and write predictions.")
    parser.add_argument("--data-dir", default=os.environ.get("SM_CHANNEL_TRAINING", "data/snapshots"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "artifacts/model"))
    parser.add_argument("--output-dir",
                        default=os.environ.get("SM_OUTPUT_DATA_DIR", "artifacts/output"))
    parser.add_argument("--score-test", action="store_true",
                        help="also score the test months (do this once, at the end)")
    return parser.parse_args()


def model_inputs(part):
    """X and y for one split, refusing anything other than exactly FEATURE_COLUMNS."""
    X, y = get_xy(part)
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError("Model inputs are not exactly FEATURE_COLUMNS")
    return X, y


def train_models(parts, model_dir, output_dir):
    """Fit every model on the training rows (and tune on validation where needed).

    Returns {name: model}, where model["score"] is a function X -> scores used for ranking
    (raw model probabilities, or rule scores) and, for the two models only,
    model["probability"] gives calibrated probabilities (see add_calibration).
    The two rules need no fitting. The logistic regression tries 5 penalty strengths and
    LightGBM 12 settings (with early stopping), each chosen on validation PR-AUC. The tuning
    tables, the chosen models and the logistic weights are saved.
    """
    X_train, y_train = model_inputs(parts["train"])
    X_val, y_val = model_inputs(parts["validation"])

    lightgbm, tuning = fit_lightgbm(X_train, y_train, X_val, y_val)
    tuning.to_csv(Path(output_dir) / "lightgbm_tuning.csv", index=False)
    lightgbm["model"].booster_.save_model(str(Path(model_dir) / "lightgbm.txt"))
    best = tuning.loc[tuning["validation_pr_auc"].idxmax()]
    print(f"LightGBM: best of {len(tuning)} settings has {int(best['trees'])} trees, "
          f"validation PR-AUC {best['validation_pr_auc']:.3f}")

    logistic, logistic_tuning = fit_logistic(X_train, y_train, X_val, y_val)
    logistic_tuning.to_csv(Path(output_dir) / "logistic_tuning.csv", index=False)
    logistic_coefficients(logistic).to_csv(Path(output_dir) / "logistic_coefficients.csv", index=False)
    joblib.dump(logistic, Path(model_dir) / "logistic.joblib")
    best = logistic_tuning.loc[logistic_tuning["validation_pr_auc"].idxmax()]
    print(f"Logistic: best penalty C={best['C']:g}, validation PR-AUC {best['validation_pr_auc']:.3f}")

    models = {
        "recency_rule": {"score": recency_rule_scores},
        "plan_rule": {"score": plan_rule_scores},
        "logistic": {"score": lambda X: logistic_scores(logistic, X)},
        "lightgbm": {"score": lambda X: lightgbm_scores(lightgbm, X)},
    }
    add_calibration(models, ["logistic", "lightgbm"], parts["validation"], X_val, y_val,
                    model_dir, output_dir)
    return models


def add_calibration(models, names, validation, X_val, y_val, model_dir, output_dir):
    """Give each named model calibrated probabilities, used only for probability checks.

    Ranking always uses the raw scores: the chosen correction never changes the order.
    The method (Platt or isotonic) is chosen per model by cross-fitting within the
    validation month, then refitted on all of it. On validation the calibrated values are
    the held-out ones, so the calibrator never scores rows it was fitted on; validation
    results remain optimistic because validation also chose the model settings.
    """
    groups = validation["subscriber_id"].to_numpy()
    report = []
    for name in names:
        raw_score = models[name]["score"]
        raw_val = raw_score(X_val)
        calibrator, brier, held_out = choose_calibrator(raw_val, y_val, groups)
        joblib.dump(calibrator, Path(model_dir) / f"calibrator_{name}.joblib")
        row = {"model": name, "chosen": calibrator["method"],
               **{f"brier_{method}": value for method, value in brier.items()}}
        if calibrator["method"] == "platt":   # slope 1, intercept 0 = no change
            row["platt_slope"] = calibrator["model"].coef_[0][0]
            row["platt_intercept"] = calibrator["model"].intercept_[0]
        report.append(row)
        print(f"Calibration {name}: {calibrator['method']} "
              f"(cross-fitted Brier {brier[calibrator['method']]:.5f}, uncalibrated {brier['uncalibrated']:.5f})")

        models[name]["probability"] = (
            lambda X, raw_score=raw_score, calibrator=calibrator:
                apply_calibrator(calibrator, raw_score(X))
        )
        models[name]["validation_probability"] = held_out
    pd.DataFrame(report).to_csv(Path(output_dir) / "calibration.csv", index=False)


def predictions_table(part, models, split):
    """The kept columns of one split, plus per model:

    score_<model>: raw scores, used for ranking (who goes on the list);
    prob_<model>:  calibrated probabilities (models only), used for probability checks.
    On validation, prob_<model> holds the held-out calibrated values (see add_calibration).
    """
    X, _ = model_inputs(part)
    table = part[KEEP_COLUMNS].copy()
    for name, model in models.items():
        table[f"score_{name}"] = model["score"](X)
        if "probability" in model:
            if split == "validation":
                table[f"prob_{name}"] = model["validation_probability"]
            else:
                table[f"prob_{name}"] = model["probability"](X)
    return table


FROZEN_FILE = "frozen_validation.json"


def predictions_checksum(predictions):
    """A fingerprint of the predictions' content: it changes if any row or score changes."""
    row_hashes = pd.util.hash_pandas_object(predictions, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def freeze_validation(predictions, models, model_dir):
    """Save the validation fingerprint and top-5% cutoffs before test is ever scored.

    The cutoff is the raw score marking each model's validation top 5%. On test, the share
    above it shows drift. The rules have ties, so their own validation share above the
    cutoff can be a little under 5%; it is saved for comparison.
    """
    cutoffs = {name: validation_cutoff(predictions[f"score_{name}"]) for name in models}
    frozen = {
        "checksum": predictions_checksum(predictions),
        "rows": len(predictions),
        "cutoffs": cutoffs,
        "validation_share_above_cutoff": {
            name: float((predictions[f"score_{name}"] > cutoff).mean())
            for name, cutoff in cutoffs.items()
        },
    }
    (Path(model_dir) / FROZEN_FILE).write_text(json.dumps(frozen, indent=2))
    return frozen


def check_frozen(predictions, model_dir):
    """Refuse to score test unless the retrained model reproduces the frozen validation run."""
    path = Path(model_dir) / FROZEN_FILE
    if not path.exists():
        raise ValueError("No frozen validation run: run src/train.py without --score-test first")
    frozen = json.loads(path.read_text())
    if predictions_checksum(predictions) != frozen["checksum"]:
        raise ValueError("Validation predictions differ from the frozen run, so the model to be "
                         "tested is not the reviewed one; test was not scored")
    return frozen


def main():
    args = parse_args()
    table = pd.read_parquet(Path(args.data_dir) / "snapshots.parquet")
    parts = time_split(table)

    output_dir, model_dir = Path(args.output_dir), Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    models = train_models(parts, model_dir, output_dir)

    validation = predictions_table(parts["validation"], models, "validation")
    if args.score_test:
        frozen = check_frozen(validation, model_dir)
        print(f"Validation predictions match the frozen run ({frozen['checksum'][:12]}...)")
    else:
        frozen = freeze_validation(validation, models, model_dir)
        print(f"Froze validation run: checksum {frozen['checksum'][:12]}..., top-5% cutoffs saved")
    validation.to_parquet(output_dir / "predictions_validation.parquet", index=False)
    print(f"Wrote {len(validation):,} validation predictions for {len(models)} model(s)")

    if args.score_test:   # once, after the frozen run has been reproduced
        test = predictions_table(parts["test"], models, "test")
        test.to_parquet(output_dir / "predictions_test.parquet", index=False)
        print(f"Wrote {len(test):,} test predictions for {len(models)} model(s)")

    info = {
        "models": {name: {"has_probability": "probability" in model} for name, model in models.items()},
        "feature_columns": FEATURE_COLUMNS,
        "split_dates": {period: [str(d.date()) for d in dates] for period, dates in SPLIT_DATES.items()},
        "gaps_days": check_gaps(),
        "rows": {period: len(part) for period, part in parts.items()},
        "test_scored": args.score_test,
        "validation_checksum": frozen["checksum"],
    }
    (model_dir / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Model description: {model_dir / 'model_info.json'}")


if __name__ == "__main__":
    main()
