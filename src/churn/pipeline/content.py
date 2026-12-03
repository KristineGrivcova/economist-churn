"""Phase 6 content comparison: LightGBM with section shares vs the same with headline embeddings.

Offline comparison only (decision log: "Phase 6 privacy"). The Phase 4 models are frozen and
untouched: this pipeline refits nothing in artifacts/model/ and writes only to
artifacts/content/ and the two docs/checks/content_*.json files. The content model is the
same LightGBMModel class with the same 12 settings, early stopping and seed; the only
difference is its FeatureSet (16 extra content columns; decision log: "Phase 6 settings").

Two runs, as in training: `validate` writes the adoption rule and the validation fingerprint
before test exists; `score-test` refits, refuses unless both match, then scores test once.
Guards (leakage review S3, S4): the committed rule file is never rewritten for a different
model unless forced; the model is saved only after the rule check; and the Phase 4
predictions compared against must match the committed Phase 4 freeze.
Run with `make content` (needs requirements-content.txt and the News Category file).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from churn.config import PipelineConfig, add_config_arguments, config_from_args
from churn.data.content import CONTENT_FEATURES, ContentFeatures
from churn.data.features import LABEL_COLUMN
from churn.data.loader import KEY_COLUMNS, ChurnDataLoader, ChurnDataset, DataSplit
from churn.evaluation.metrics import compare_models, evaluate_model
from churn.models.lightgbm_model import LightGBMModel
from churn.pipeline.training import FROZEN_FILE, predictions_checksum

MODES = ("validate", "score-test")
CONTENT_MODEL = "lightgbm_content"
PHASE4_MODEL = "lightgbm"
RULE_FILE = "content_rule.json"       # in config.checks_dir (committed)
RESULT_FILE = "content_result.json"   # in config.checks_dir (committed)

# Written to docs/checks/content_rule.json before test is scored (decision log:
# "Phase 6 rows: test decides, rule fixed before scoring").
ADOPTION_RULE = {
    "comparison": f"{CONTENT_MODEL} - {PHASE4_MODEL}",
    "metric": "pr_auc",
    "min_gain": 0.01,
    "range": "paired 95% bootstrap range (1,000 draws, seed 42, whole subscribers) must exclude zero",
    "decided_on": "test (Oct-Nov 2025); validation (Aug) reported too",
    "privacy_review_passes": False,
    "privacy_reason": ("Offline comparison only (decision log: 'Phase 6 privacy'): headline "
                       "embeddings are a finer reading profile than coarse sections, so production "
                       "use would fail the CLAUDE.md coarse-section rule."),
}


def content_predictions(split: DataSplit, model: LightGBMModel) -> pd.DataFrame:
    """Keys, label and the content model's raw score (used for ranking) for one split."""
    predictions = split.rows[[*KEY_COLUMNS, LABEL_COLUMN]].copy()
    predictions[f"score_{CONTENT_MODEL}"] = model.score_split(split)
    return predictions


def write_rule(validation_predictions: pd.DataFrame, path: Path, force: bool = False) -> None:
    """Write the adoption rule and the validation fingerprint, before test is scored.

    If the file already holds the same rule and fingerprint, it is left as it is, so its
    "written_at" keeps showing when the rule was first fixed. If it holds a different rule
    or model, it is not rewritten unless forced: test was already scored under it.
    """
    fingerprint = predictions_checksum(validation_predictions)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["rule"] == ADOPTION_RULE and saved["validation_fingerprint"] == fingerprint:
            return
        if not force:
            raise SystemExit(f"{path} holds a different rule or model, and test was already scored "
                             "under it; not rewriting it. Use --force-refreeze only on purpose, "
                             "and say so in the write-up.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "rule": ADOPTION_RULE,
        "validation_fingerprint": fingerprint,
        "written_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2) + "\n")


def check_rule(validation_predictions: pd.DataFrame, path: Path) -> dict:
    """Refuse to score test unless the rule file exists and the model is unchanged.

    The refitted model must give exactly the validation scores recorded with the rule, and
    the rule in the file must be the rule in this code.
    """
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the validation pass first (writes the rule).")
    saved = json.loads(path.read_text())
    if saved["rule"] != ADOPTION_RULE:
        raise SystemExit("The adoption rule in the code differs from the rule written before test.")
    if saved["validation_fingerprint"] != predictions_checksum(validation_predictions):
        raise SystemExit("The content model changed since the rule was written; not scoring test.")
    return saved


def paired_comparison(content_preds: pd.DataFrame, phase4_preds: pd.DataFrame) -> tuple:
    """churn-eval metrics for both models and their paired difference, on the same rows.

    `phase4_preds` are the saved Phase 4 predictions (artifacts/output/), so the frozen
    LightGBM is used as it is. Ranking metrics only: the content model has no calibrator.
    Returns (metrics, comparison): one dict per model, and compare_models' table.
    """
    rows = content_preds.merge(
        phase4_preds[["subscriber_id", "snapshot_date", LABEL_COLUMN, f"score_{PHASE4_MODEL}"]],
        on=["subscriber_id", "snapshot_date"], how="inner", validate="one_to_one",
        suffixes=("", "_phase4"))
    if len(rows) != len(content_preds) or len(rows) != len(phase4_preds):
        raise ValueError("The content and Phase 4 predictions cover different rows")
    if not (rows[LABEL_COLUMN] == rows[f"{LABEL_COLUMN}_phase4"]).all():
        raise ValueError("Labels differ between the content and Phase 4 predictions")

    y, groups = rows[LABEL_COLUMN], rows["subscriber_id"]
    metrics = [evaluate_model(y, rows[f"score_{name}"], name, groups=groups)
               for name in (CONTENT_MODEL, PHASE4_MODEL)]
    comparison = compare_models(y, rows[f"score_{CONTENT_MODEL}"], rows[f"score_{PHASE4_MODEL}"],
                                CONTENT_MODEL, PHASE4_MODEL, groups=groups)
    return metrics, comparison


def apply_rule(comparison: pd.DataFrame, rule: dict = ADOPTION_RULE) -> dict:
    """Apply the adoption rule as written: every condition must hold."""
    row = comparison[comparison["metric"] == rule["metric"]].iloc[0]
    checks = {
        "gain": float(row["difference"]),
        "gain_at_least_min": bool(row["difference"] >= rule["min_gain"]),
        "range": [float(row["ci_low"]), float(row["ci_high"])],
        "range_excludes_zero_and_positive": bool(row["ci_low"] > 0),
        "privacy_review_passes": rule["privacy_review_passes"],
    }
    checks["adopt"] = (checks["gain_at_least_min"] and checks["range_excludes_zero_and_positive"]
                       and checks["privacy_review_passes"])
    return checks


def print_summary(split, metrics, comparison):
    """Compact churn-eval table and the paired differences."""
    print(f"\n{split}: model | base rate | PR-AUC [range] | P@5% [range] | lift@5%")
    for m in metrics:
        print(f"  {m['model']:17s} | {m['base_rate']:.3f} | {m['pr_auc']:.3f} "
              f"[{m['pr_auc_ci'][0]:.3f}-{m['pr_auc_ci'][1]:.3f}] | "
              f"{m['precision_at_k']['5%']:.3f} [{m['precision_at_headline_ci'][0]:.3f}-"
              f"{m['precision_at_headline_ci'][1]:.3f}] | {m['lift_at_k']['5%']:.1f}")
    for row in comparison.itertuples():
        print(f"  {row.comparison} {row.metric}: {row.difference:+.4f} "
              f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}] excludes zero: {row.excludes_zero}")


class ContentComparison:
    """Fit the content model, compare it with the frozen Phase 4 LightGBM, apply the rule."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.dataset: ChurnDataset | None = None
        self.model: LightGBMModel | None = None

    @property
    def rule_path(self) -> Path:
        return self.config.checks_dir / RULE_FILE

    def run(self, mode: str = "validate", force_refreeze: bool = False) -> dict | None:
        """Run every step; in `score-test` mode, return the rule as applied on test."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.config.content_dir.mkdir(parents=True, exist_ok=True)
        self.check_phase4_predictions()
        content = ContentFeatures(self.config)
        self.dataset = ChurnDataLoader(self.config).load(steps=[content])
        print(f"Content features: {content.n_components} PCA components keep "
              f"{content.pca.explained_variance_ratio_.sum():.0%} of the variation (fitted on training rows)")
        self.fit_model()

        validation = content_predictions(self.dataset["validation"], self.model)
        validation.to_parquet(self.config.content_dir / "predictions_validation.parquet")
        self.compare(validation, "validation",
                     "Validation (flattering: used for early stopping and choosing settings)")

        if mode == "validate":
            write_rule(validation, self.rule_path, force=force_refreeze)
            self.model.save(self.config.content_dir)   # only after the rule check (S4)
            print(f"\nAdoption rule and validation fingerprint written to {self.rule_path}; "
                  "test not scored.")
            return None

        saved = check_rule(validation, self.rule_path)
        self.model.save(self.config.content_dir)       # only after the rule check (S4)
        print(f"\nRule file checked (written {saved['written_at']}); scoring test once.")
        test = content_predictions(self.dataset["test"], self.model)
        test.to_parquet(self.config.content_dir / "predictions_test.parquet")
        checks = self.compare(test, "test", "Test")
        print(f"Rule applied: {checks}")
        return checks

    def fit_model(self) -> None:
        """The content model: same class, settings, early stopping and seed as Phase 4."""
        self.model = LightGBMModel(features=CONTENT_FEATURES, seed=self.config.seed, name=CONTENT_MODEL)
        self.model.fit(self.dataset["train"], self.dataset["validation"])
        self.model.tuning.to_csv(self.config.content_dir / f"{CONTENT_MODEL}_tuning.csv", index=False)
        best = self.model.best_setting()
        print(f"LightGBM + content: best of {len(self.model.tuning)} settings has "
              f"{int(best['trees'])} trees, validation PR-AUC {best['validation_pr_auc']:.3f}")

    def check_phase4_predictions(self) -> None:
        """The Phase 4 predictions compared against must come from the frozen Phase 4 model:
        their validation fingerprint must match the committed freeze (when there is one)."""
        committed = self.config.checks_dir / FROZEN_FILE
        if not committed.exists():
            return
        phase4 = pd.read_parquet(self.config.output_dir / "predictions_validation.parquet")
        if predictions_checksum(phase4) != json.loads(committed.read_text())["checksum"]:
            raise SystemExit("The Phase 4 predictions in the output folder do not match the "
                             f"committed freeze ({committed}); run `make train` first.")

    def compare(self, predictions: pd.DataFrame, split: str, title: str) -> dict | None:
        """Paired comparison with the saved Phase 4 predictions; on test, apply the rule.

        Saves metrics and the paired table in artifacts/content/; on test, the result with
        the rule applied goes to docs/checks/content_result.json.
        """
        phase4 = pd.read_parquet(self.config.output_dir / f"predictions_{split}.parquet")
        metrics, comparison = paired_comparison(predictions, phase4)
        comparison.to_csv(self.config.content_dir / f"comparison_{split}.csv", index=False)
        (self.config.content_dir / f"metrics_{split}.json").write_text(
            json.dumps(metrics, indent=2, default=float) + "\n")
        print_summary(title, metrics, comparison)
        if split != "test":
            return None
        checks = apply_rule(comparison)
        result = {"split": split, "metrics": metrics,
                  "comparison": comparison.to_dict("records"), "rule_applied": checks}
        (self.config.checks_dir / RESULT_FILE).write_text(json.dumps(result, indent=2, default=float) + "\n")
        return checks


def main():
    """`make content`: the validation run, then (with --score-test) the single test run."""
    parser = argparse.ArgumentParser(description="Phase 6 content comparison (offline only).")
    add_config_arguments(parser)
    parser.add_argument("--score-test", action="store_true",
                        help="refit, check the rule file, then score test (once)")
    parser.add_argument("--force-refreeze", action="store_true",
                        help="rewrite the rule file for a different model (a deliberate second look "
                             "at test; disclose it)")
    args = parser.parse_args()
    mode = "score-test" if args.score_test else "validate"
    ContentComparison(config_from_args(args)).run(mode, force_refreeze=args.force_refreeze)


if __name__ == "__main__":
    main()
