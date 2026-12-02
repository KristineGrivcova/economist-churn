"""Evaluation helpers: rates and likely ranges (confidence intervals) by bootstrap.

Bootstrap, in plain terms: draw a new sample of the same size from our rows, with
replacement, and recompute the number. Repeat 1,000 times. The middle 95% of those
1,000 numbers is the likely range (95% confidence interval).
"""

import numpy as np
import pandas as pd

N_BOOT = 1000   # number of bootstrap resamples
SEED = 42       # fixed seed, so the ranges are the same on every run


def bootstrap_ci(statistic, arrays, n_boot=N_BOOT, seed=SEED, level=0.95):
    """Likely range for statistic(*arrays), by resampling rows with replacement.

    `arrays` is a list of 1-D NumPy arrays of the same length. They are resampled with
    the same rows, so pairs stay together (e.g. y_true and y_score in Phase 4).
    Returns (low, high): the percentiles that hold the middle `level` share of estimates.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(arrays[0])
    estimates = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(0, n_rows, size=n_rows)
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
