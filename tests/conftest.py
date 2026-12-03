"""Shared test helpers."""

import pandas as pd

from churn.data.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS

SPLIT_MONTHS = pd.to_datetime(["2025-04-01", "2025-05-01", "2025-06-01",
                               "2025-08-01", "2025-10-01", "2025-11-01"])


def make_snapshot_table(rows_per_month: int = 2) -> pd.DataFrame:
    """A small snapshot table that passes every loader check, over the 6 split months.

    Every feature is 0.5 (text features "monthly"), except days since last read, which
    varies so the rules give different scores; labels alternate 0, 1.
    """
    n = rows_per_month * len(SPLIT_MONTHS)
    table = pd.DataFrame({
        "subscriber_id": [f"S{i % rows_per_month}" for i in range(n)],
        "snapshot_date": [SPLIT_MONTHS[i // rows_per_month] for i in range(n)],
        "label": [i % 2 for i in range(n)],
        "country": "UK",
        "age_band": "25-34",
    })
    for column in FEATURE_COLUMNS:
        table[column] = "monthly" if column in CATEGORICAL_FEATURES else 0.5
    table["days_since_last_active"] = [float(i % 7 + 1) for i in range(n)]
    return table
