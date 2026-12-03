"""churn-eval metrics: rates and likely ranges by bootstrap, top-k, PR-AUC, calibration,
paired comparisons and segment checks. Pure calculations, no files.

Bootstrap, in plain terms: draw a new sample of the same size from our rows, with
replacement, and recompute the number. Repeat 1,000 times. The middle 95% of those
1,000 numbers is the likely range (95% confidence interval).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from churn.config import SEED  # fixed seed, so the ranges are the same on every run

N_BOOT = 1000   # number of bootstrap resamples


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
