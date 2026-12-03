"""Time-based split of the snapshot table into train, validation and test.

Labels take up to 60 days to be known (expiry within 30 days, then 30 days to renew), so each
period must start at least 60 days after the previous period's last snapshot. Otherwise the
model would learn from answers that were not yet known when the next period begins.

Agreed split (decision log, "Phase 4 split"): train Apr–Jun | gap Jul | validate Aug |
gap Sep | test Oct–Nov. Snapshots in the gap months belong to no period.
"""

from dataclasses import dataclass, field
from itertools import pairwise

import pandas as pd

from churn.config import MIN_GAP_DAYS, SPLIT_DATES

PERIODS = ["train", "validation", "test"]   # in time order


def check_gaps(split_dates: dict, min_days: int) -> dict:
    """Check the gap between consecutive periods, in days.

    The gap runs from the last snapshot of one period to the first snapshot of the next.
    It is measured in days, not months: two months can be as short as 59 days.
    Returns a dict such as {"train -> validation": 61, "validation -> test": 61}.
    Raises ValueError if a gap is shorter than min_days.
    """
    gaps = {}
    for earlier, later in pairwise(PERIODS):   # (train, validation), (validation, test)
        last_earlier = max(split_dates[earlier])
        first_later = min(split_dates[later])
        days = (first_later - last_earlier).days
        if days < min_days:
            raise ValueError(
                f"Gap {earlier} -> {later} is {days} days "
                f"({last_earlier.date()} to {first_later.date()}); need at least {min_days}"
            )
        gaps[f"{earlier} -> {later}"] = days
    return gaps


def rows_by_period(table: pd.DataFrame, split_dates: dict) -> dict:
    """{"train": ..., "validation": ..., "test": ...}: each period's rows, index reset.

    Rows from snapshot dates outside every period (the gap months) are left out.
    Raises ValueError if a period has no rows.
    """
    parts = {}
    for period in PERIODS:
        in_period = table["snapshot_date"].isin(split_dates[period])
        if not in_period.any():
            raise ValueError(f"No rows for the {period} period")
        parts[period] = table[in_period].reset_index(drop=True)
    return parts


@dataclass(frozen=True)
class TimeSplit:
    """The split definition: which snapshot dates belong to each period, and the gap rule.

    The gap can be made longer but never shorter than MIN_GAP_DAYS (leakage review S5).
    The dates are copied, so changing the dict passed in later does not move the split.
    """

    dates: dict = field(default_factory=lambda: dict(SPLIT_DATES))
    min_gap_days: int = MIN_GAP_DAYS

    def __post_init__(self):
        if self.min_gap_days < MIN_GAP_DAYS:
            raise ValueError(f"The gap between periods must be at least {MIN_GAP_DAYS} days "
                             f"(labels take that long to be known), not {self.min_gap_days}")
        object.__setattr__(self, "dates", {period: pd.DatetimeIndex(dates)
                                           for period, dates in self.dates.items()})

    def gaps(self) -> dict:
        """Gap in days between consecutive periods; raises if any is too short."""
        return check_gaps(self.dates, self.min_gap_days)

    def split(self, table: pd.DataFrame) -> dict:
        """Check the gaps, then return each period's rows."""
        self.gaps()
        return rows_by_period(table, self.dates)

    def is_period(self, snapshot_dates: pd.Series, period: str) -> pd.Series:
        """True for rows whose snapshot date belongs to `period` (e.g. "train")."""
        return snapshot_dates.isin(self.dates[period])
