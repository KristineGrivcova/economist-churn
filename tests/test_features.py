"""Tests for the engaged-subscriber definition (D7)."""

import pandas as pd

from churn.data.features import ENGAGED_MIN_ACTIVE_DAYS, FEATURE_COLUMNS, engaged_flag


def test_engaged_flag_uses_8_of_28_days():
    table = pd.DataFrame({"active_days_28d": [0, 7, 8, 28]})
    assert ENGAGED_MIN_ACTIVE_DAYS == 8
    assert engaged_flag(table).tolist() == [False, False, True, True]


def test_engaged_flag_other_threshold():
    table = pd.DataFrame({"active_days_28d": [3, 4, 11, 12]})
    assert engaged_flag(table, min_days=4).tolist() == [False, True, True, True]
    assert engaged_flag(table, min_days=12).tolist() == [False, False, False, True]


def test_engaged_is_not_a_model_input():
    assert "engaged" not in FEATURE_COLUMNS
