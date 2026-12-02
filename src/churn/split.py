"""Time-based split of the snapshot table into train, validation and test.

Labels take up to 60 days to be known (expiry within 30 days, then 30 days to renew), so each
period must start at least 60 days after the previous period's last snapshot. Otherwise the
model would learn from answers that were not yet known when the next period begins.

Agreed split (decision log, "Phase 4 split"): train Apr–Jun | gap Jul | validate Aug |
gap Sep | test Oct–Nov. Snapshots in the gap months belong to no period.
"""

from itertools import pairwise

import pandas as pd

MIN_GAP_DAYS = 60
PERIODS = ["train", "validation", "test"]   # in time order

SPLIT_DATES = {
    "train": pd.to_datetime(["2025-04-01", "2025-05-01", "2025-06-01"]),
    "validation": pd.to_datetime(["2025-08-01"]),
    "test": pd.to_datetime(["2025-10-01", "2025-11-01"]),
}


def check_gaps(split_dates=SPLIT_DATES, min_days=MIN_GAP_DAYS):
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


def time_split(table, split_dates=SPLIT_DATES, min_days=MIN_GAP_DAYS):
    """Split the snapshot table into {"train": ..., "validation": ..., "test": ...}.

    Checks the gaps first. Rows from snapshot dates outside every period (the gap months)
    are left out. Raises ValueError if a period has no rows.
    """
    check_gaps(split_dates, min_days)
    parts = {}
    for period in PERIODS:
        in_period = table["snapshot_date"].isin(split_dates[period])
        if not in_period.any():
            raise ValueError(f"No rows for the {period} period")
        parts[period] = table[in_period].reset_index(drop=True)
    return parts
