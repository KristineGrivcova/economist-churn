"""Engagement EDA tables for the "engaged subscriber" definition (Phase 3).

The notebook calls these functions and only plots. Everything here uses snapshots
up to September 2025: the test months (October-November) stay unseen until the
final model test. Differences between groups are associations, not causes.
"""

import pandas as pd

from churn.evaluate import rate_with_ci
from churn.features import LABEL_COLUMN, engaged_flag

EDA_LAST_SNAPSHOT = pd.Timestamp("2025-09-01")   # Oct-Nov are the test months

# Engagement measures compared between renewers and lapsers (all point-in-time features).
SUMMARY_COLUMNS = [
    "active_days_28d",
    "days_since_last_active",
    "active_days_trend_28d",
    "articles_28d",
    "sections_read_90d",
    "newsletter_opens_28d",
    "podcast_listens_28d",
    "app_share_90d",
]

# Bands of active days in the last 28 days, for the lapse-by-active-days chart.
# A band starts at 8, so the engaged threshold falls exactly between two bands.
ACTIVE_DAY_BINS = [-1, 0, 1, 3, 5, 7, 9, 11, 13, 16, 20, 28]
ACTIVE_DAY_LABELS = ["0", "1", "2-3", "4-5", "6-7", "8-9", "10-11", "12-13",
                     "14-16", "17-20", "21-28"]


def eda_rows(table):
    """Keep only the snapshots the EDA may look at (up to EDA_LAST_SNAPSHOT)."""
    keep = table["snapshot_date"] <= EDA_LAST_SNAPSHOT
    return table[keep].copy()


def renewers_vs_lapsers(table, columns=SUMMARY_COLUMNS):
    """Average of each engagement measure for renewers (label 0) and lapsers (label 1)."""
    means = table.groupby(LABEL_COLUMN)[columns].mean().T
    means = means.rename(columns={0: "renewers", 1: "lapsers"})
    means["lapsers_minus_renewers"] = means["lapsers"] - means["renewers"]
    return means


def section_mix(table):
    """Average share of reading per section (last 90 days) for renewers and lapsers.

    Coarse sections only, as a habit measure; never read as a person's views.
    """
    columns = [c for c in table.columns if c.startswith("share_") and c.endswith("_90d")]
    mix = table.groupby(LABEL_COLUMN)[columns].mean().T
    mix = mix.rename(columns={0: "renewers", 1: "lapsers"})
    mix.index = [c.removeprefix("share_").removesuffix("_90d") for c in mix.index]
    mix["lapsers_minus_renewers"] = mix["lapsers"] - mix["renewers"]
    return mix


def engaged_gap_by_plan(table, min_days=8):
    """Lapse rate (with likely range) for engaged and not engaged, within each plan.

    Checks that the engaged gap is not just a difference between monthly and annual plans.
    """
    parts = []
    for plan, plan_rows in table.groupby("plan", sort=True):
        engaged = engaged_flag(plan_rows, min_days=min_days)
        rates = rate_with_ci(plan_rows[LABEL_COLUMN], engaged)
        rates = rates.rename(columns={"group": "engaged"})
        rates.insert(0, "plan", plan)
        rates["share_of_plan"] = rates["rows"] / rates["rows"].sum()
        parts.append(rates)
    return pd.concat(parts, ignore_index=True)


def lapse_by_active_days(table):
    """Lapse rate (with likely range) for each band of active days in the last 28 days."""
    bands = pd.cut(table["active_days_28d"], bins=ACTIVE_DAY_BINS, labels=ACTIVE_DAY_LABELS)
    result = rate_with_ci(table[LABEL_COLUMN], bands)
    result["share_of_rows"] = result["rows"] / result["rows"].sum()
    return result


def lapse_by_month(table):
    """Lapse rate (with likely range) for each snapshot month."""
    return rate_with_ci(table[LABEL_COLUMN], table["snapshot_date"])


def definition_table(table, thresholds=(4, 8, 12)):
    """Compare engaged definitions "active on at least N of the last 28 days".

    For each N: share of rows engaged (overall, and lowest/highest month), lapse rate
    with likely range for engaged and not engaged, and how many times higher the
    not-engaged lapse rate is.
    """
    rows = []
    for min_days in thresholds:
        engaged = engaged_flag(table, min_days=min_days)
        rates = rate_with_ci(table[LABEL_COLUMN], engaged).set_index("group")
        monthly_share = engaged.groupby(table["snapshot_date"]).mean()
        rows.append({
            "min_active_days": min_days,
            "share_engaged": engaged.mean(),
            "share_lowest_month": monthly_share.min(),
            "share_highest_month": monthly_share.max(),
            "lapse_engaged": rates.loc[True, "rate"],
            "engaged_ci_low": rates.loc[True, "ci_low"],
            "engaged_ci_high": rates.loc[True, "ci_high"],
            "lapse_not_engaged": rates.loc[False, "rate"],
            "not_engaged_ci_low": rates.loc[False, "ci_low"],
            "not_engaged_ci_high": rates.loc[False, "ci_high"],
            "times_higher_if_not_engaged": rates.loc[False, "rate"] / rates.loc[True, "rate"],
        })
    return pd.DataFrame(rows)
