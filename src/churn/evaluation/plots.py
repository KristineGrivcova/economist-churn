"""churn-eval charts: PR curve, lift and reliability, one file per model (docs/figures/)."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
)

from churn.evaluation.metrics import HEADLINE_K, _k_label, lift_at_k, reliability_table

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
