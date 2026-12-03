"""Tests for the time-based split: gaps are measured in days and enforced."""

import pandas as pd
import pytest

from churn.config import SPLIT_DATES
from churn.data.splits import TimeSplit


def _dates(*values):
    return pd.to_datetime(list(values))


def test_agreed_split_has_two_61_day_gaps():
    assert TimeSplit().gaps() == {"train -> validation": 61, "validation -> test": 61}


def test_short_train_to_validation_gap_raises():
    split = TimeSplit(dict(SPLIT_DATES, validation=_dates("2025-07-01")))   # Jun 1 -> Jul 1 = 30 days
    with pytest.raises(ValueError, match="train -> validation"):
        split.gaps()


def test_short_validation_to_test_gap_raises():
    split = TimeSplit(dict(SPLIT_DATES, test=_dates("2025-09-01", "2025-10-01")))   # Aug 1 -> Sep 1
    with pytest.raises(ValueError, match="validation -> test"):
        split.gaps()


def test_gap_is_measured_in_days_not_months():
    # Two calendar months, but only 59 days: Jan 1 -> Mar 1 must fail.
    split = TimeSplit({
        "train": _dates("2025-01-01"),
        "validation": _dates("2025-03-01"),
        "test": _dates("2025-05-01"),
    })
    with pytest.raises(ValueError, match="59 days"):
        split.gaps()


def _toy_table():
    """Two rows for every snapshot month, April to November."""
    months = pd.date_range("2025-04-01", "2025-11-01", freq="MS")
    rows = [{"subscriber_id": f"S{i}", "snapshot_date": month} for month in months for i in range(2)]
    return pd.DataFrame(rows)


def test_split_assigns_months_and_drops_gap_months():
    parts = TimeSplit().split(_toy_table())
    months = {period: set(part["snapshot_date"].dt.month) for period, part in parts.items()}
    assert months == {"train": {4, 5, 6}, "validation": {8}, "test": {10, 11}}
    used = set().union(*months.values())
    assert 7 not in used and 9 not in used   # gap months belong to no period


def test_split_raises_when_a_period_is_empty():
    table = _toy_table()
    table = table[table["snapshot_date"].dt.month != 8]   # no validation rows
    with pytest.raises(ValueError, match="validation"):
        TimeSplit().split(table)


def test_split_checks_gaps_before_splitting():
    split = TimeSplit(dict(SPLIT_DATES, validation=_dates("2025-07-01")))
    with pytest.raises(ValueError, match="train -> validation"):
        split.split(_toy_table())


def test_is_period_marks_training_rows():
    table = _toy_table()
    in_train = TimeSplit().is_period(table["snapshot_date"], "train")
    assert set(table.loc[in_train, "snapshot_date"].dt.month) == {4, 5, 6}
