"""Tests for the bootstrap helpers in churn.evaluate."""

import numpy as np
import pandas as pd

from churn.evaluate import bootstrap_ci, rate_with_ci


def test_rate_per_group():
    y = pd.Series([1, 0, 0, 0, 1, 1, 0, 0])
    groups = pd.Series(["a", "a", "a", "a", "b", "b", "b", "b"])
    result = rate_with_ci(y, groups, n_boot=200)
    assert result["group"].tolist() == ["a", "b"]
    assert result["rows"].tolist() == [4, 4]
    assert result["lapses"].tolist() == [1, 2]
    assert result["rate"].tolist() == [0.25, 0.5]


def test_range_contains_rate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.random(2000) < 0.05).astype(int)
    groups = pd.Series(rng.random(2000) < 0.5)
    first = rate_with_ci(y, groups, n_boot=300)
    second = rate_with_ci(y, groups, n_boot=300)
    assert (first["ci_low"] <= first["rate"]).all()
    assert (first["rate"] <= first["ci_high"]).all()
    pd.testing.assert_frame_equal(first, second)


def test_group_with_no_lapses_has_zero_range():
    y = pd.Series([0, 0, 0, 0])
    groups = pd.Series(["x", "x", "x", "x"])
    result = rate_with_ci(y, groups, n_boot=100)
    assert result.loc[0, "ci_low"] == 0.0
    assert result.loc[0, "ci_high"] == 0.0


def test_range_width_matches_theory():
    # For a 50% rate on 10,000 rows, the 95% range is about +/- 1.96 * sqrt(0.25 / 10,000),
    # i.e. +/- 0.0098.
    values = np.array([0.0, 1.0] * 5000)
    low, high = bootstrap_ci(np.mean, [values], n_boot=1000)
    half_width = (high - low) / 2
    assert 0.008 < half_width < 0.012
