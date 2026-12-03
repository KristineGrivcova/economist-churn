"""Engagement EDA tables for the "engaged subscriber" definition (Phase 3).

The notebook calls these functions and only plots. Everything here uses snapshots
up to September 2025: the test months (October-November) stay unseen until the
final model test. Differences between groups are associations, not causes.
"""

import pandas as pd

from churn.data.features import LABEL_COLUMN, engaged_flag
from churn.evaluation.metrics import rate_with_ci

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

# Phase 3b (full EDA): every engagement feature, in the four themes used for the figures.
ENGAGEMENT_THEMES = {
    "Reading volume": [
        "active_days_7d", "active_days_28d", "active_days_90d",
        "articles_7d", "articles_28d", "articles_90d",
    ],
    "Newsletter and podcast": [
        "newsletter_opens_7d", "newsletter_opens_28d", "newsletter_opens_90d",
        "podcast_listens_7d", "podcast_listens_28d", "podcast_listens_90d",
    ],
    "Recency, trend, breadth and app use": [
        "days_since_last_active", "active_days_trend_28d", "sections_read_90d", "app_share_90d",
    ],
    # Coarse sections, as a reading habit only; never read as a person's views.
    "Section shares": [
        "share_world_politics_90d", "share_business_90d", "share_science_tech_90d",
        "share_culture_90d", "share_lifestyle_90d", "share_society_90d", "share_sport_90d",
    ],
}
ENGAGEMENT_FEATURES = [name for names in ENGAGEMENT_THEMES.values() for name in names]
VALUE_GROUPS = 8          # decision log: "Phase 3b grouping: equal-size groups"
MIN_GROUP_SHARE = 0.01    # smaller groups join a neighbour (about 760 rows, ~30 lapses)
PLAN_CHECK_FEATURES = 5   # decision log: "Phase 3b plan mix"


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


# ---------------------------------------------------------------------------
# Phase 3b: lapse rate by every engagement feature
# ---------------------------------------------------------------------------
def _format_value(value):
    """Show whole numbers without decimals and shares with two decimals."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def _range_label(low, high):
    """Label for a group of values, e.g. "0", "3-5", "0.12-0.25", ">0-0.02" or "-16 to -4".

    A group starting just above zero is shown as ">0" so it doesn't look like it holds
    zero; ranges with a negative end use "to" instead of a dash.
    """
    if low == high:
        return _format_value(low)
    low_text = _format_value(low)
    if low > 0 and float(low_text) == 0:
        low_text = ">0"
    joiner = " to " if low < 0 or high < 0 else "-"
    return f"{low_text}{joiner}{_format_value(high)}"


def _first_groups(present, n_groups):
    """Group number for each row before small groups are merged (see `value_groups`)."""
    group_number = pd.Series(index=present.index, dtype=float)
    if present.nunique() <= n_groups:
        group_number[:] = present.rank(method="dense")
        return group_number

    shares = present.value_counts(normalize=True)
    own_values = shares.index[shares >= 1 / n_groups]
    has_own = present.isin(own_values)
    rest = present[~has_own]
    n_rest = max(n_groups - len(own_values), 1)
    # Own-group values get numbers 0..k-1; the others continue from k.
    own_number = {value: i for i, value in enumerate(sorted(own_values))}
    group_number[has_own] = present[has_own].map(own_number)
    group_number[~has_own] = pd.qcut(rest, q=n_rest, labels=False, duplicates="drop") + len(own_values)
    return group_number


def _merge_small(sizes, min_rows):
    """Merge groups with fewer than `min_rows` rows into a neighbour.

    `sizes` lists the row count of each group, in value order. The smallest group is
    merged first, into whichever neighbour is smaller, until every group is big enough.
    Returns a list of blocks; each block lists the positions of the groups it holds.
    """
    blocks = [[position] for position in range(len(sizes))]
    sizes = list(sizes)
    while len(blocks) > 1 and min(sizes) < min_rows:
        i = sizes.index(min(sizes))
        # First group: merge right. Last group, or left neighbour smaller: merge left.
        if i == 0:
            j = 1
        elif i == len(blocks) - 1 or sizes[i - 1] <= sizes[i + 1]:
            j = i - 1
        else:
            j = i + 1
        keep, drop = min(i, j), max(i, j)
        blocks[keep] = blocks[keep] + blocks[drop]
        sizes[keep] = sizes[keep] + sizes[drop]
        del blocks[drop]
        del sizes[drop]
    return blocks


def value_groups(values, n_groups=VALUE_GROUPS, min_share=MIN_GROUP_SHARE):
    """Put each row in one of up to `n_groups` ordered groups of its feature's values.

    - A feature with at most `n_groups` different values: each value is its own group.
    - Otherwise, a value held by at least 1 in `n_groups` rows (often zero) is its own
      group, and the remaining values are split into equal-size groups.
    - Any group with fewer than `min_share` of the rows joins a neighbour.
    - Missing values get no group (NaN).

    Returns an ordered categorical with labels such as "0", "3-5" or "0.12-0.25".
    Raises ValueError if two groups' value ranges overlap.
    """
    present = values.dropna()
    group_number = _first_groups(present, n_groups)

    # Groups in value order, then small ones merged into a neighbour.
    first = present.groupby(group_number).agg(["min", "max", "size"]).sort_values("min")
    if (first["min"].iloc[1:].to_numpy() <= first["max"].iloc[:-1].to_numpy()).any():
        raise ValueError(f"Value groups overlap for {values.name}: {first.to_dict('index')}")
    blocks = _merge_small(first["size"].tolist(), min_share * len(present))

    # Label each merged group by its smallest and largest value.
    labels = {}
    ordered = []
    for block in blocks:
        members = first.iloc[block]
        label = _range_label(members["min"].min(), members["max"].max())
        ordered.append(label)
        for number in members.index:
            labels[number] = label

    grouped = pd.Series(pd.NA, index=values.index, dtype=object)
    grouped[present.index] = group_number.map(labels)
    return pd.Series(pd.Categorical(grouped, categories=ordered, ordered=True), index=values.index)


def lapse_by_feature(table, feature, n_groups=VALUE_GROUPS, groups=None):
    """Lapse rate (with likely range) for each group of one feature's values.

    Rows with a missing value are left out. `groups` can pass in groups already made
    (used to compare the same groups on a subset of rows). Returns one row per group:
    feature, group, rows, lapses, rate, ci_low, ci_high, share_of_rows.
    """
    if groups is None:
        groups = value_groups(table[feature], n_groups)
    keep = groups.notna()
    result = rate_with_ci(table.loc[keep, LABEL_COLUMN], groups[keep])
    result.insert(0, "feature", feature)
    result["share_of_rows"] = result["rows"] / result["rows"].sum()
    return result


def lapse_by_all_features(table, features=ENGAGEMENT_FEATURES):
    """`lapse_by_feature` for every feature, stacked into one table."""
    parts = [lapse_by_feature(table, feature) for feature in features]
    return pd.concat(parts, ignore_index=True)


def feature_gaps(by_feature):
    """For each feature: lowest and highest group lapse rate, and the gap between them.

    `by_feature` is the output of `lapse_by_all_features`. Sorted by gap, largest first.
    With 8 groups the gap is pushed up a little by chance, so it only ranks features.
    """
    summary = by_feature.groupby("feature", sort=False)["rate"].agg(["min", "max"])
    summary = summary.rename(columns={"min": "lowest_rate", "max": "highest_rate"})
    summary["gap"] = summary["highest_rate"] - summary["lowest_rate"]
    return summary.sort_values("gap", ascending=False)


def monthly_plan_check(table, features, plan="monthly"):
    """Does each feature's gap also hold among one plan's subscribers alone?

    Uses the same value groups as the all-rows chart, so the two gaps compare like for
    like. Returns one row per feature: gap and the group rates on all rows, and the same
    for the plan's rows only.
    """
    on_plan = table["plan"] == plan
    rows = []
    for feature in features:
        groups = value_groups(table[feature])
        everyone = lapse_by_feature(table, feature, groups=groups).set_index("group")["rate"]
        plan_rows = lapse_by_feature(table[on_plan], feature, groups=groups[on_plan])
        plan_rate = plan_rows.set_index("group")["rate"]
        rows.append({
            "feature": feature,
            "gap_all_rows": everyone.max() - everyone.min(),
            "lowest_all_rows": everyone.min(),
            "highest_all_rows": everyone.max(),
            f"gap_{plan}_only": plan_rate.max() - plan_rate.min(),
            f"lowest_{plan}_only": plan_rate.min(),
            f"highest_{plan}_only": plan_rate.max(),
        })
    return pd.DataFrame(rows)


def zero_share_check(table, sections=ENGAGEMENT_THEMES["Section shares"],
                     volume="articles_90d", n_bands=4):
    """Is a zero section share about the section, or about reading little overall?

    For each section: share of rows with a zero share, median articles read in 90 days
    with and without a zero share, and the lapse-rate difference (zero minus non-zero)
    overall and within quarters of reading volume (averaged, weighted by rows).
    A difference that shrinks to about zero within volume quarters means the gap comes
    from how much people read, not what they read. Aggregate only; never a person's views.
    """
    bands = pd.qcut(table[volume], q=n_bands, labels=False, duplicates="drop")
    rows = []
    for section in sections:
        present = table[section].notna()
        zero = table[section] == 0
        lapse_zero = table.loc[zero, LABEL_COLUMN].mean()
        lapse_nonzero = table.loc[present & ~zero, LABEL_COLUMN].mean()

        differences = []
        weights = []
        for band in sorted(bands[present].unique()):
            in_band = present & (bands == band)
            band_zero = table.loc[in_band & zero, LABEL_COLUMN]
            band_nonzero = table.loc[in_band & ~zero, LABEL_COLUMN]
            if len(band_zero) == 0 or len(band_nonzero) == 0:
                continue
            differences.append(band_zero.mean() - band_nonzero.mean())
            weights.append(in_band.sum())

        rows.append({
            "section": section.removeprefix("share_").removesuffix("_90d"),
            "share_of_rows_zero": zero.mean(),
            "median_articles_if_zero": table.loc[zero, volume].median(),
            "median_articles_if_not_zero": table.loc[present & ~zero, volume].median(),
            "lapse_if_zero": lapse_zero,
            "lapse_if_not_zero": lapse_nonzero,
            "difference_overall": lapse_zero - lapse_nonzero,
            "difference_within_volume": sum(d * w for d, w in zip(differences, weights)) / sum(weights),
        })
    return pd.DataFrame(rows)
