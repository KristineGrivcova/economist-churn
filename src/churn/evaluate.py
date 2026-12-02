"""Evaluation helpers: rates and likely ranges (confidence intervals) by bootstrap.

Bootstrap, in plain terms: draw a new sample of the same size from our rows, with
replacement, and recompute the number. Repeat 1,000 times. The middle 95% of those
1,000 numbers is the likely range (95% confidence interval).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

N_BOOT = 1000   # number of bootstrap resamples
SEED = 42       # fixed seed, so the ranges are the same on every run


def _group_index(groups):
    """Where each group's rows are, so whole groups can be resampled.

    Returns (order, starts, sizes): `order` lists row numbers sorted by group, and group g's
    rows are order[starts[g] : starts[g] + sizes[g]].
    """
    codes, _ = pd.factorize(pd.Series(groups))
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.cumsum(sizes) - sizes
    return order, starts, sizes


def _resample_rows(rng, n_rows, group_index):
    """Row numbers for one bootstrap draw.

    Without groups: draw n_rows rows with replacement. With groups (e.g. subscribers):
    draw as many groups as there are, with replacement, and take all rows of each.
    """
    if group_index is None:
        return rng.integers(0, n_rows, size=n_rows)
    order, starts, sizes = group_index
    chosen = rng.integers(0, len(sizes), size=len(sizes))
    chosen_sizes = sizes[chosen]
    # For each picked row: its group's start, plus its position inside the group (0, 1, ...).
    first_position = np.repeat(np.cumsum(chosen_sizes) - chosen_sizes, chosen_sizes)
    position_in_group = np.arange(chosen_sizes.sum()) - first_position
    return order[np.repeat(starts[chosen], chosen_sizes) + position_in_group]


def bootstrap_ci(statistic, arrays, n_boot=N_BOOT, seed=SEED, level=0.95, groups=None):
    """Likely range for statistic(*arrays), by resampling with replacement.

    `arrays` is a list of 1-D NumPy arrays of the same length. They are resampled with
    the same rows, so pairs stay together (e.g. y_true and y_score).
    With `groups` (e.g. subscriber IDs), whole groups are resampled with all their rows,
    because rows from the same subscriber are not independent (decision log:
    "Confidence intervals for Phase 4"). Without it, single rows are resampled (Phase 3).
    Returns (low, high): the percentiles that hold the middle `level` share of estimates.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(arrays[0])
    group_index = None if groups is None else _group_index(groups)
    estimates = np.empty(n_boot)
    for i in range(n_boot):
        rows = _resample_rows(rng, n_rows, group_index)
        resampled = [array[rows] for array in arrays]
        estimates[i] = statistic(*resampled)

    tail = (1 - level) / 2 * 100          # 2.5 for a 95% range
    low, high = np.percentile(estimates, [tail, 100 - tail])
    return low, high


def rate_with_ci(y, groups, n_boot=N_BOOT, seed=SEED, level=0.95):
    """Lapse rate per group, with a bootstrap likely range for each.

    `y` is the 0/1 label and `groups` the group of each row (same length and index).
    Returns one row per group: rows, lapses, rate, ci_low, ci_high.
    """
    y = pd.Series(y)
    groups = pd.Series(groups, index=y.index)

    results = []
    for value, group_y in y.groupby(groups, observed=True, sort=True):
        values = group_y.to_numpy(dtype=float)
        low, high = bootstrap_ci(np.mean, [values], n_boot=n_boot, seed=seed, level=level)
        results.append({
            "group": value,
            "rows": len(values),
            "lapses": int(values.sum()),
            "rate": values.mean(),
            "ci_low": low,
            "ci_high": high,
        })
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Model evaluation (churn-eval skill)
# ---------------------------------------------------------------------------
K_SHARES = (0.01, 0.05, 0.10, 0.20)   # shares of the list the team could contact
HEADLINE_K = 0.05                     # decision log: "Capacity k"
MIN_SEGMENT_LAPSES = 30              # segments with fewer lapses are flagged as unreliable
RELIABILITY_BINS = 10


def _k_label(k_share):
    """0.05 -> "5%"."""
    return f"{k_share * 100:g}%"


def top_k_mask(y_score, k_share):
    """True for the top k_share of rows by score (the people the team would contact).

    Ties are broken by row order, so the result is the same on every run.
    """
    n_flagged = int(np.ceil(k_share * len(y_score)))
    riskiest_first = np.argsort(-np.asarray(y_score, dtype=float), kind="stable")
    mask = np.zeros(len(y_score), dtype=bool)
    mask[riskiest_first[:n_flagged]] = True
    return mask


def precision_at_k(y_true, y_score, k_share):
    """Of the flagged top k_share, the share who really lapsed."""
    return np.asarray(y_true)[top_k_mask(y_score, k_share)].mean()


def recall_at_k(y_true, y_score, k_share):
    """Of all who lapsed, the share caught in the flagged top k_share."""
    y_true = np.asarray(y_true)
    return y_true[top_k_mask(y_score, k_share)].sum() / y_true.sum()


def lift_at_k(y_true, y_score, k_share):
    """How many times better than contacting people at random: precision@k / base rate."""
    return precision_at_k(y_true, y_score, k_share) / np.asarray(y_true).mean()


def reliability_table(y_true, y_prob, n_bins=RELIABILITY_BINS):
    """Calibration check: predicted vs actual lapse rate in groups of similar predictions.

    Rows are put into n_bins groups of equal size by predicted probability. For well
    calibrated probabilities, mean_predicted is close to observed_rate in every group.
    """
    table = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob, dtype=float)})
    table["bin"] = pd.qcut(table["p"], n_bins, labels=False, duplicates="drop")
    summary = table.groupby("bin").agg(
        mean_predicted=("p", "mean"), observed_rate=("y", "mean"), rows=("y", "size")
    )
    return summary.reset_index(drop=True)


def evaluate_model(y_true, y_score, name, groups=None, y_prob=None,
                   n_boot=N_BOOT, seed=SEED):
    """All churn-eval metrics for one model on one set of rows.

    Ranking metrics (PR-AUC, ROC-AUC, top-k) use `y_score`. Probability checks (Brier,
    reliability, average predicted risk) use `y_prob`, the calibrated probabilities; they
    are left out when y_prob is None (the rules only rank). decision log: "Ranking vs
    calibrated scores in reporting". `groups` (subscriber IDs) makes the likely ranges
    resample whole subscribers. Never reports accuracy.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    base_rate = y_true.mean()

    def precision_at_headline(y, s):
        return precision_at_k(y, s, HEADLINE_K)

    pr_auc_ci = bootstrap_ci(average_precision_score, [y_true, y_score],
                             n_boot=n_boot, seed=seed, groups=groups)
    precision_ci = bootstrap_ci(precision_at_headline, [y_true, y_score],
                                n_boot=n_boot, seed=seed, groups=groups)

    result = {
        "model": name,
        "rows": len(y_true),
        "lapses": int(y_true.sum()),
        "base_rate": base_rate,
        "pr_auc": average_precision_score(y_true, y_score),
        "pr_auc_ci": list(pr_auc_ci),
        "roc_auc": roc_auc_score(y_true, y_score),
        "precision_at_k": {_k_label(k): precision_at_k(y_true, y_score, k) for k in K_SHARES},
        "recall_at_k": {_k_label(k): recall_at_k(y_true, y_score, k) for k in K_SHARES},
        "lift_at_k": {_k_label(k): lift_at_k(y_true, y_score, k) for k in K_SHARES},
        "precision_at_headline_ci": list(precision_ci),
        "brier": None,
        "mean_predicted": None,
        "reliability": None,
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        result["brier"] = brier_score_loss(y_true, y_prob)
        result["mean_predicted"] = y_prob.mean()
        result["reliability"] = reliability_table(y_true, y_prob).to_dict("records")
        # Calibration inside the list the team would contact (top k by score).
        contacted = top_k_mask(y_score, HEADLINE_K)
        result["headline_mean_predicted"] = y_prob[contacted].mean()
        result["headline_observed_rate"] = y_true[contacted].mean()
    return result


def compare_models(y_true, score_a, score_b, name_a, name_b, groups=None,
                   n_boot=N_BOOT, seed=SEED):
    """Paired comparison of model A minus model B on the same rows.

    Each bootstrap draw uses the same resampled subscribers for both models, so the
    difference is measured fairly. A range that includes zero means the data do not show
    a difference; it is not evidence that the models are equal.
    """
    y_true = np.asarray(y_true, dtype=float)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)

    def pr_auc_difference(y, a, b):
        return average_precision_score(y, a) - average_precision_score(y, b)

    def precision_difference(y, a, b):
        return precision_at_k(y, a, HEADLINE_K) - precision_at_k(y, b, HEADLINE_K)

    results = []
    for metric, statistic in [("pr_auc", pr_auc_difference),
                              (f"precision_at_{_k_label(HEADLINE_K)}", precision_difference)]:
        low, high = bootstrap_ci(statistic, [y_true, score_a, score_b],
                                 n_boot=n_boot, seed=seed, groups=groups)
        results.append({
            "comparison": f"{name_a} - {name_b}",
            "metric": metric,
            "difference": statistic(y_true, score_a, score_b),
            "ci_low": low,
            "ci_high": high,
            "excludes_zero": bool(low > 0 or high < 0),
        })
    return pd.DataFrame(results)


def segment_report(y_true, y_score, segments, y_prob=None, k_share=HEADLINE_K):
    """Who gets contacted, per segment (fairness and drift check; decision log:
    "Pre-test evaluation extras").

    The team contacts the overall top k_share by score, so each segment value shows:
    share_flagged = share of the segment on that list; recall = share of the segment's
    lapsers caught by it; pr_auc_over_base = PR-AUC within the segment divided by its own
    lapse rate (1 = no better than random within the segment). With calibrated `y_prob`,
    also the average predicted risk next to the actual lapse rate.
    Segments with fewer than MIN_SEGMENT_LAPSES lapses are flagged as unreliable.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    flagged = top_k_mask(y_score, k_share)
    results = []
    for column in segments.columns:
        values = segments[column].to_numpy()
        for value in pd.unique(values):
            in_segment = values == value
            y_seg = y_true[in_segment]
            lapses = int(y_seg.sum())
            has_both_classes = 0 < lapses < len(y_seg)
            pr_auc = average_precision_score(y_seg, y_score[in_segment]) if has_both_classes else np.nan
            row = {
                "segment": column,
                "value": value,
                "rows": int(in_segment.sum()),
                "lapses": lapses,
                "base_rate": y_seg.mean(),
                "share_flagged": flagged[in_segment].mean(),
                "recall": (flagged[in_segment] & (y_seg == 1)).sum() / lapses if lapses else np.nan,
                "pr_auc": pr_auc,
                "pr_auc_over_base": pr_auc / y_seg.mean() if has_both_classes else np.nan,
                "unreliable": bool(lapses < MIN_SEGMENT_LAPSES),
            }
            if y_prob is not None:
                row["mean_predicted"] = np.asarray(y_prob, dtype=float)[in_segment].mean()
            results.append(row)
    return pd.DataFrame(results).sort_values(["segment", "value"]).reset_index(drop=True)


def validation_cutoff(y_score_validation, k_share=HEADLINE_K):
    """The score that marks the top k_share on validation, frozen before test is scored.

    On test, the share of rows above this cutoff shows whether risk scores have drifted:
    it should be close to k_share if nothing has changed.
    """
    return float(np.quantile(np.asarray(y_score_validation, dtype=float), 1 - k_share))


# ---------------------------------------------------------------------------
# Plots (one file per model, saved to docs/figures/)
# ---------------------------------------------------------------------------
# Same look as the Phase 3 figures: one blue series, grey ink, light horizontal gridlines.
# Each chart shows one measure plus a grey dashed reference line, so no legend is needed.
BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
LIFT_SHARES = np.arange(1, 51) / 100   # contact the top 1%, 2%, ..., 50%


def _new_axes(width=6, height=4):
    """A figure with the shared house style. Uses Figure directly, so no display is needed."""
    figure = Figure(figsize=(width, height))
    ax = figure.add_subplot()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return figure, ax


def _save(figure, ax, title, xlabel, ylabel, path):
    """Label the chart in grey ink and save it at 150 dpi."""
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    return path


def plot_pr_curve(y_true, y_score, name, out_dir):
    """Precision-recall curve, with the base rate as the 'random list' reference line."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    base_rate = np.asarray(y_true).mean()
    # The first few flagged people can make precision jump to 100% at almost zero recall;
    # scale the y-axis to the curve from 1% recall on, so the useful part stays readable.
    useful_top = precision[recall >= 0.01].max() * 100
    figure, ax = _new_axes()
    ax.plot(recall * 100, precision * 100, color=BLUE, linewidth=2)
    ax.axhline(base_rate * 100, color=INK_2, linestyle="--", linewidth=1)
    ax.text(100, base_rate * 100, f"random list ({base_rate:.1%})", color=INK_2,
            ha="right", va="top")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, useful_top * 1.25)
    pr_auc = average_precision_score(y_true, y_score)
    return _save(figure, ax, f"{name}\nprecision vs recall (PR-AUC {pr_auc:.3f})",
                 "Share of all lapsers caught (recall, %)",
                 "Share of flagged who lapse (precision, %)",
                 Path(out_dir) / f"pr_curve_{name}.png")


def plot_lift_chart(y_true, y_score, name, out_dir):
    """Lift for contacting the top 1-50%, with the headline 5% marked and lift = 1 as reference."""
    lifts = [lift_at_k(y_true, y_score, k) for k in LIFT_SHARES]
    headline = lift_at_k(y_true, y_score, HEADLINE_K)
    figure, ax = _new_axes()
    ax.plot(LIFT_SHARES * 100, lifts, color=BLUE, linewidth=2)
    ax.plot([HEADLINE_K * 100], [headline], marker="o", markersize=8, color=BLUE)
    ax.annotate(f"top {_k_label(HEADLINE_K)}: {headline:.1f}x", xy=(HEADLINE_K * 100, headline),
                xytext=(8, 6), textcoords="offset points", color=INK)
    ax.axhline(1, color=INK_2, linestyle="--", linewidth=1)
    ax.text(50, 1, "random list (1x)", color=INK_2, ha="right", va="bottom")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, None)
    return _save(figure, ax, f"{name}\nlift by share of subscribers contacted",
                 "Share of renewal-due subscribers contacted, riskiest first (%)",
                 "Lift (times better than random)",
                 Path(out_dir) / f"lift_{name}.png")


def plot_reliability(y_true, y_prob, name, out_dir):
    """Predicted vs actual lapse rate in 10 equal-size groups; the diagonal is perfect calibration."""
    table = reliability_table(y_true, y_prob)
    top = max(table["mean_predicted"].max(), table["observed_rate"].max()) * 100 * 1.1
    figure, ax = _new_axes(width=5, height=5)
    ax.plot([0, top], [0, top], color=INK_2, linestyle="--", linewidth=1)
    ax.text(0.03, 0.97, "dashed line: perfect calibration", transform=ax.transAxes,
            color=INK_2, ha="left", va="top")
    ax.plot(table["mean_predicted"] * 100, table["observed_rate"] * 100, color=BLUE,
            linewidth=2, marker="o", markersize=8)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    brier = brier_score_loss(y_true, y_prob)
    return _save(figure, ax, f"{name}\npredicted vs actual (Brier {brier:.4f})",
                 "Predicted lapse risk (%)", "Actual lapse rate (%)",
                 Path(out_dir) / f"reliability_{name}.png")


# ---------------------------------------------------------------------------
# Command line: evaluate saved predictions (`make evaluate`)
# ---------------------------------------------------------------------------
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
SEGMENT_COLUMNS = ["snapshot_month", "plan", "acquisition_channel", "auto_renew_at_snapshot",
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


def evaluate_predictions(predictions, models, split, out_dir, figures_dir, frozen=None):
    """Evaluate every model's scores in one predictions table and save the results.

    `models` maps model name -> {"has_probability": bool}. Ranking uses score_<model>;
    models with calibrated probabilities (prob_<model>) also get Brier, reliability and
    average predicted risk, with a before/after reliability chart. `frozen` (test only)
    holds the validation top-5% cutoffs saved before test was scored, to check drift.
    Returns the compact summary table.
    """
    out_dir, figures_dir = Path(out_dir), Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    y = predictions["label"].to_numpy(dtype=float)
    groups = predictions["subscriber_id"].to_numpy()

    summary = []
    for name, info in models.items():
        score = predictions[f"score_{name}"].to_numpy(dtype=float)
        prob = predictions[f"prob_{name}"].to_numpy(dtype=float) if info["has_probability"] else None
        result = evaluate_model(y, score, name, groups=groups, y_prob=prob)
        result["split"] = split
        if prob is not None:   # raw model probabilities, before calibration
            result["brier_uncalibrated"] = brier_score_loss(y, score)
            result["mean_predicted_uncalibrated"] = score.mean()
        if frozen is not None:
            result["share_above_validation_cutoff"] = float((score > frozen["cutoffs"][name]).mean())
            result["validation_share_above_cutoff"] = frozen["validation_share_above_cutoff"][name]
        (out_dir / f"metrics_{name}_{split}.json").write_text(json.dumps(_plain(result), indent=2))

        segment_columns = predictions.assign(
            snapshot_month=predictions["snapshot_date"].dt.strftime("%Y-%m"))[SEGMENT_COLUMNS]
        segments = segment_report(y, score, segment_columns, y_prob=prob)
        segments.to_csv(out_dir / f"segments_{name}_{split}.csv", index=False)

        label = f"{name}_{split}"
        plot_pr_curve(y, score, label, figures_dir)
        plot_lift_chart(y, score, label, figures_dir)
        if prob is not None:
            plot_reliability(y, score, f"{name}_uncalibrated_{split}", figures_dir)
            plot_reliability(y, prob, label, figures_dir)
        summary.append(summary_row(result))

    comparisons = [
        compare_models(y, predictions[f"score_{a}"], predictions[f"score_{b}"], a, b, groups=groups)
        for a, b in COMPARISONS if a in models and b in models
    ]
    if comparisons:
        comparisons = pd.concat(comparisons)
        comparisons.to_csv(out_dir / f"comparisons_{split}.csv", index=False)
        if {"lightgbm", "logistic"} <= set(models):
            recommendation = recommend_model(comparisons)
            (out_dir / f"recommendation_{split}.json").write_text(
                json.dumps(_plain(recommendation), indent=2))
    return pd.DataFrame(summary)


def main():
    """Evaluate the predictions written by src/train.py for one split."""
    parser = argparse.ArgumentParser(description="Evaluate saved churn predictions.")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--output-dir", default="artifacts/output")
    parser.add_argument("--model-dir", default="artifacts/model")
    parser.add_argument("--figures-dir", default=None,
                        help="default: docs/figures for test, artifacts/figures for validation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = args.figures_dir or ("docs/figures" if args.split == "test" else "artifacts/figures")
    models = json.loads((Path(args.model_dir) / "model_info.json").read_text())["models"]
    predictions = pd.read_parquet(output_dir / f"predictions_{args.split}.parquet")

    frozen = None
    if args.split == "test":   # cutoffs frozen during the validation run, before test existed
        frozen = json.loads((Path(args.model_dir) / "frozen_validation.json").read_text())

    summary = evaluate_predictions(predictions, models, args.split, output_dir, figures_dir, frozen)
    print(f"{args.split.upper()}: {len(predictions):,} rows")
    print(summary.to_string(index=False))
    comparisons_path = output_dir / f"comparisons_{args.split}.csv"
    if comparisons_path.exists():
        print(pd.read_csv(comparisons_path).round(4).to_string(index=False))
    recommendation_path = output_dir / f"recommendation_{args.split}.json"
    if recommendation_path.exists():
        recommendation = json.loads(recommendation_path.read_text())
        print(f"Recommended model (pre-set rule): {recommendation['recommended']}")


if __name__ == "__main__":
    main()
