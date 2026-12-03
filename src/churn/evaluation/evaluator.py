"""The Evaluator: churn-eval for every model in a predictions table, judged the same way.

For each model: PR-AUC, ROC-AUC, precision/recall/lift at the top 1/5/10/20%, 95% ranges
that resample whole subscribers, calibration (models only), a segment and fairness report,
and the three charts. Then paired comparisons and the recommended-model rule fixed before
test. Never reports accuracy. Run `python -m churn.evaluation.evaluator --split test`
(`make evaluate`).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from churn.config import add_config_arguments, config_from_args
from churn.evaluation.metrics import (
    HEADLINE_K,
    _k_label,
    compare_models,
    evaluate_model,
    segment_report,
)
from churn.evaluation.plots import plot_lift_chart, plot_pr_curve, plot_reliability

BASELINE = "recency_rule"   # every other model is compared against it
# Paired comparisons (A minus B). LightGBM vs logistic decides whether the complex model
# earns its place: if the range includes zero, recommend the simpler model (D9).
COMPARISONS = [
    ("logistic", "recency_rule"), ("logistic", "plan_rule"),
    ("lightgbm", "recency_rule"), ("lightgbm", "plan_rule"),
    ("lightgbm", "logistic"),
]
# snapshot_month shows Oct vs Nov on test (drift over time); country and age_band are
# audit columns, used here only for the fairness check.
REPORT_SEGMENTS = ["snapshot_month", "plan", "acquisition_channel", "auto_renew_at_snapshot",
                   "country", "age_band"]


def _plain(value):
    """Turn NumPy numbers (and containers of them) into plain Python, so JSON can save them."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def summary_row(result):
    """One line of the compact table: model | base rate | PR-AUC [range] | P@5% [range] | lift | Brier."""
    headline = _k_label(HEADLINE_K)
    pr_low, pr_high = result["pr_auc_ci"]
    p_low, p_high = result["precision_at_headline_ci"]
    brier = result["brier"]
    return {
        "model": result["model"],
        "base rate": f"{result['base_rate']:.1%}",
        "PR-AUC [95% range]": f"{result['pr_auc']:.3f} [{pr_low:.3f}-{pr_high:.3f}]",
        f"P@{headline} [95% range]": f"{result['precision_at_k'][headline]:.1%} [{p_low:.1%}-{p_high:.1%}]",
        f"lift@{headline}": f"{result['lift_at_k'][headline]:.2f}x",
        "Brier": "-" if brier is None else f"{brier:.4f}",
        "avg predicted": "-" if brier is None else f"{result['mean_predicted']:.1%}",
    }


def recommend_model(comparisons):
    """Apply the rule fixed before test (decision log: "Recommended-model rule").

    Recommend LightGBM only if its paired PR-AUC advantage over the logistic regression has
    a 95% range that excludes zero (and is positive); otherwise the simpler logistic model.
    """
    row = comparisons[(comparisons["comparison"] == "lightgbm - logistic")
                      & (comparisons["metric"] == "pr_auc")].iloc[0]
    lightgbm_clearly_better = bool(row["excludes_zero"] and row["difference"] > 0)
    return {
        "recommended": "lightgbm" if lightgbm_clearly_better else "logistic",
        "rule": "LightGBM only if its PR-AUC advantage over logistic excludes zero",
        "lightgbm_minus_logistic_pr_auc": row["difference"],
        "range": [row["ci_low"], row["ci_high"]],
    }


class Evaluator:
    """churn-eval for every model in one predictions table; writes metrics, segments,
    comparisons, the recommendation and the charts."""

    def __init__(self, out_dir: Path, figures_dir: Path, comparisons=COMPARISONS):
        self.out_dir = Path(out_dir)
        self.figures_dir = Path(figures_dir)
        self.comparisons = comparisons

    def evaluate(self, predictions: pd.DataFrame, models: dict, split: str,
                 frozen: dict | None = None) -> pd.DataFrame:
        """Evaluate every model's scores in one predictions table and save the results.

        `models` maps model name -> {"has_probability": bool}. Ranking uses score_<model>;
        models with calibrated probabilities (prob_<model>) also get Brier, reliability and
        average predicted risk, with a before/after reliability chart. `frozen` (test only)
        holds the validation top-5% cutoffs saved before test was scored, to check drift.
        Returns the compact summary table.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        summary = [self.evaluate_one(predictions, name, info["has_probability"], split, frozen)
                   for name, info in models.items()]
        self.compare(predictions, models, split)
        return pd.DataFrame(summary)

    def evaluate_one(self, predictions: pd.DataFrame, name: str, has_probability: bool,
                     split: str, frozen: dict | None = None) -> dict:
        """Metrics, segment report and charts for one model; returns its summary row."""
        y = predictions["label"].to_numpy(dtype=float)
        groups = predictions["subscriber_id"].to_numpy()
        score = predictions[f"score_{name}"].to_numpy(dtype=float)
        prob = predictions[f"prob_{name}"].to_numpy(dtype=float) if has_probability else None
        result = evaluate_model(y, score, name, groups=groups, y_prob=prob)
        result["split"] = split
        if prob is not None:   # raw model probabilities, before calibration
            result["brier_uncalibrated"] = brier_score_loss(y, score)
            result["mean_predicted_uncalibrated"] = score.mean()
        if frozen is not None:
            result["share_above_validation_cutoff"] = float((score > frozen["cutoffs"][name]).mean())
            result["validation_share_above_cutoff"] = frozen["validation_share_above_cutoff"][name]
        (self.out_dir / f"metrics_{name}_{split}.json").write_text(json.dumps(_plain(result), indent=2))

        segment_columns = predictions.assign(
            snapshot_month=predictions["snapshot_date"].dt.strftime("%Y-%m"))[REPORT_SEGMENTS]
        segments = segment_report(y, score, segment_columns, y_prob=prob)
        segments.to_csv(self.out_dir / f"segments_{name}_{split}.csv", index=False)

        label = f"{name}_{split}"
        plot_pr_curve(y, score, label, self.figures_dir)
        plot_lift_chart(y, score, label, self.figures_dir)
        if prob is not None:
            plot_reliability(y, score, f"{name}_uncalibrated_{split}", self.figures_dir)
            plot_reliability(y, prob, label, self.figures_dir)
        return summary_row(result)

    def compare(self, predictions: pd.DataFrame, models: dict, split: str) -> pd.DataFrame | None:
        """Paired comparisons (same resampled subscribers for both models), and the
        recommended-model rule when both logistic and LightGBM are present."""
        y = predictions["label"].to_numpy(dtype=float)
        groups = predictions["subscriber_id"].to_numpy()
        comparisons = [
            compare_models(y, predictions[f"score_{a}"], predictions[f"score_{b}"], a, b, groups=groups)
            for a, b in self.comparisons if a in models and b in models
        ]
        if not comparisons:
            return None
        comparisons = pd.concat(comparisons)
        comparisons.to_csv(self.out_dir / f"comparisons_{split}.csv", index=False)
        if {"lightgbm", "logistic"} <= set(models):
            recommendation = recommend_model(comparisons)
            (self.out_dir / f"recommendation_{split}.json").write_text(
                json.dumps(_plain(recommendation), indent=2))
        return comparisons


def main():
    """`make evaluate`: evaluate the predictions written by the training pipeline for one split."""
    parser = argparse.ArgumentParser(description="Evaluate saved churn predictions.")
    add_config_arguments(parser)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    args = parser.parse_args()
    config = config_from_args(args)

    # Test charts are committed (docs/figures); validation charts stay in artifacts/figures.
    figures_dir = config.figures_dir if args.split == "test" else config.validation_figures_dir
    models = json.loads((config.model_dir / "model_info.json").read_text())["models"]
    predictions = pd.read_parquet(config.output_dir / f"predictions_{args.split}.parquet")
    frozen = None
    if args.split == "test":   # cutoffs frozen during the validation run, before test existed
        frozen = json.loads((config.model_dir / "frozen_validation.json").read_text())

    summary = Evaluator(config.output_dir, figures_dir).evaluate(predictions, models, args.split, frozen)
    print(f"{args.split.upper()}: {len(predictions):,} rows")
    print(summary.to_string(index=False))
    comparisons_path = config.output_dir / f"comparisons_{args.split}.csv"
    if comparisons_path.exists():
        print(pd.read_csv(comparisons_path).round(4).to_string(index=False))
    recommendation_path = config.output_dir / f"recommendation_{args.split}.json"
    if recommendation_path.exists():
        recommendation = json.loads(recommendation_path.read_text())
        print(f"Recommended model (pre-set rule): {recommendation['recommended']}")


if __name__ == "__main__":
    main()
