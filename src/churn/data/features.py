"""Point-in-time features for each (subscriber_id, snapshot_date) row.

Every feature uses only data dated strictly before snapshot_date. Reads only the observable
tables (via snapshots.load_tables). Reading behaviour is used at coarse section level only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn.config import LOOKBACK_DAYS
from churn.data.catalogue import SECTIONS
from churn.data.snapshots import AUDIT_COLUMNS, DATA_START, load_tables

WINDOWS = [7, 28, LOOKBACK_DAYS]   # look-back windows in days (the longest is LOOKBACK_DAYS)
TREND_DAYS = 28            # trend = last 28 days minus days 29-56
NO_ACTIVITY_RECENCY = LOOKBACK_DAYS + 1   # recency when there is no activity in the look-back

# Published price schedule: known to the business before every snapshot (the rise was
# announced on 2025-03-15). Used to compute the price at the next renewal without
# reading the next term, which only exists for subscribers who renewed.
PRICE_RISE_PCT = 0.12
PRICE_RISE_EFFECTIVE = pd.Timestamp("2025-05-01")   # applies to terms starting on/after

COUNT_COLUMNS = {           # feature name -> column in engagement_daily
    "active_days": None,    # number of rows (one row per active day)
    "articles": "articles_total",
    "newsletter_opens": "newsletter_opens",
    "podcast_listens": "podcast_listens",
}


def history_days(subscribers, keys, t):
    """Days of observable history before t, capped at LOOKBACK_DAYS.

    History starts at the later of the subscriber's start date and DATA_START.
    """
    start = keys["subscriber_id"].map(subscribers.set_index("subscriber_id")["start_date"])
    observed_from = start.clip(lower=DATA_START)
    days = (t - observed_from).dt.days
    return days.clip(lower=0, upper=LOOKBACK_DAYS).to_numpy()


def _counts_between(daily, keys, start, end, suffix):
    """Active days, articles, newsletter opens and podcast listens dated in [start, end).

    Column names get `suffix` appended (e.g. "_28d"). One row per row of `keys`.
    """
    in_window = daily[(daily["date"] >= start) & (daily["date"] < end)]
    grouped = in_window.groupby("subscriber_id")
    counts = pd.DataFrame(index=keys["subscriber_id"])
    for name, column in COUNT_COLUMNS.items():
        if column is None:
            values = grouped.size()
        else:
            values = grouped[column].sum()
        counts[name + suffix] = values.reindex(counts.index).fillna(0).astype(int).to_numpy()
    return counts.reset_index(drop=True)


def _section_features(daily, keys):
    """Section shares of articles and number of sections read, over the whole look-back."""
    section_columns = [f"articles_{section}" for section in SECTIONS]
    totals = daily.groupby("subscriber_id")[section_columns].sum()
    totals = totals.reindex(keys["subscriber_id"]).fillna(0)

    all_articles = totals.sum(axis=1)
    shares = totals.div(all_articles.replace(0, np.nan), axis=0)   # NaN if no articles
    shares.columns = [f"share_{section}_90d" for section in SECTIONS]
    shares["sections_read_90d"] = (totals > 0).sum(axis=1)
    return shares.reset_index(drop=True)


def _app_share(daily, keys):
    """Share of active days in the look-back that were on the app (NaN if no activity)."""
    on_app = (daily["device"] == "app").groupby(daily["subscriber_id"]).mean()
    return keys["subscriber_id"].map(on_app).to_numpy()


def _recency(daily, keys, t):
    """Days since the last active day before t; NO_ACTIVITY_RECENCY if none in the look-back."""
    last_active = daily.groupby("subscriber_id")["date"].max()
    last_active = keys["subscriber_id"].map(last_active)
    days = (t - last_active).dt.days
    return days.fillna(NO_ACTIVITY_RECENCY).astype(int).to_numpy()


def engagement_features(engagement_daily, subscribers, keys, t):
    """Engagement features at snapshot t for the subscribers in `keys`.

    Uses only engagement_daily rows dated in [t - LOOKBACK_DAYS, t). Counts are raw (not
    divided by history); history_days says how much history was observable. The trend is
    NaN when history_days < 2 * TREND_DAYS, because its comparison window is incomplete.
    Returns one row per row of `keys`, in the same order.
    """
    keys = keys.reset_index(drop=True)
    look_back_start = t - pd.Timedelta(days=LOOKBACK_DAYS)
    daily = engagement_daily[
        (engagement_daily["date"] >= look_back_start)
        & (engagement_daily["date"] < t)
        & engagement_daily["subscriber_id"].isin(keys["subscriber_id"])
    ]

    features = keys[["subscriber_id", "snapshot_date"]].copy()
    features["history_days"] = history_days(subscribers, keys, t)
    for window in WINDOWS:
        start = t - pd.Timedelta(days=window)
        counts = _counts_between(daily, keys, start, t, suffix=f"_{window}d")
        features = pd.concat([features, counts], axis=1)
    features["days_since_last_active"] = _recency(daily, keys, t)
    features = pd.concat([features, _section_features(daily, keys)], axis=1)
    features[f"app_share_{LOOKBACK_DAYS}d"] = _app_share(daily, keys)

    # Trend: active days in the last 28 days minus active days in days 29-56 before t.
    prior_end = t - pd.Timedelta(days=TREND_DAYS)
    prior_start = t - pd.Timedelta(days=2 * TREND_DAYS)
    prior = _counts_between(daily, keys, prior_start, prior_end, suffix="_prior")
    trend = features[f"active_days_{TREND_DAYS}d"] - prior["active_days_prior"]
    enough_history = features["history_days"] >= 2 * TREND_DAYS
    features[f"active_days_trend_{TREND_DAYS}d"] = trend.where(enough_history)
    return features


def scheduled_price(list_price, promo_discount, promo_end_date, term_start):
    """Price for a term starting on `term_start`, from the published price schedule.

    List price, +PRICE_RISE_PCT for terms starting on/after PRICE_RISE_EFFECTIVE, and the
    promo discount while the promo is still running at term start. Inputs are aligned Series.
    """
    price = list_price.to_numpy(dtype=float).copy()
    after_rise = (term_start >= PRICE_RISE_EFFECTIVE).to_numpy()
    price = np.where(after_rise, price * (1 + PRICE_RISE_PCT), price)
    in_promo = (term_start < promo_end_date).to_numpy()   # False when there is no promo
    price = np.where(in_promo, price * (1 - promo_discount.to_numpy()), price)
    return np.round(price, 2)


def auto_renew_as_of(subscribers, events, keys, t):
    """Auto-renew setting (1/0) as it stood before t.

    The last auto_renew_on/off event dated before t wins; with no such event, the
    setting is auto_renew_at_start.
    """
    is_toggle = events["event_type"].isin(["auto_renew_on", "auto_renew_off"])
    toggles = events[is_toggle & (events["event_date"] < t)]
    toggles = toggles.sort_values("event_date", kind="stable")
    last_toggle = toggles.groupby("subscriber_id")["event_type"].last()

    from_events = keys["subscriber_id"].map(last_toggle == "auto_renew_on")
    at_start = keys["subscriber_id"].map(subscribers.set_index("subscriber_id")["auto_renew_at_start"])
    setting = np.where(from_events.notna(), from_events, at_start)
    return setting.astype(int)


def _offer_features(offers, keys, t):
    """Offers in [t - LOOKBACK_DAYS, t): their count and days since the latest (NaN if none)."""
    look_back_start = t - pd.Timedelta(days=LOOKBACK_DAYS)
    recent = offers[(offers["offer_date"] >= look_back_start) & (offers["offer_date"] < t)]
    by_subscriber = recent.groupby("subscriber_id")["offer_date"]

    counts = keys["subscriber_id"].map(by_subscriber.size()).fillna(0).astype(int)
    latest = keys["subscriber_id"].map(by_subscriber.max())
    days_since = (t - latest).dt.days
    return counts.to_numpy(), days_since.to_numpy()


def contract_features(subscribers, terms, events, offers, keys, t):
    """Contract features at snapshot t for the rows in `keys`.

    `keys` comes from the snapshot table (subscriber_id, snapshot_date, term_number,
    term_end, plan). The current term is known at t (the snapshot cohort guarantees it).
    plan and acquisition_channel stay as strings; they are encoded in the model step,
    fitted on training data only. Returns one row per row of `keys`, in the same order.
    """
    keys = keys.reset_index(drop=True)
    subs = keys[["subscriber_id"]].merge(subscribers, on="subscriber_id", how="left")
    current = keys[["subscriber_id", "term_number"]].merge(
        terms[["subscriber_id", "term_number", "price_paid"]],
        on=["subscriber_id", "term_number"],
        how="left",
    )

    features = keys[["subscriber_id", "snapshot_date", "plan"]].copy()
    features["acquisition_channel"] = subs["acquisition_channel"].to_numpy()
    features["tenure_days"] = (t - subs["start_date"]).dt.days.to_numpy()
    features["price_paid"] = current["price_paid"].to_numpy()

    # The next term starts on the current term's expiry.
    next_price = scheduled_price(
        subs["list_price"], subs["promo_discount"], subs["promo_end_date"], keys["term_end"]
    )
    features["next_price_change_pct"] = next_price / features["price_paid"] - 1

    features["joined_on_promo"] = subs["joined_on_promo"].astype(int).to_numpy()
    features["days_since_promo_end"] = (t - subs["promo_end_date"]).dt.days.to_numpy()
    features["auto_renew_at_snapshot"] = auto_renew_as_of(subscribers, events, keys, t)

    offer_counts, days_since_offer = _offer_features(offers, keys, t)
    features[f"offers_{LOOKBACK_DAYS}d"] = offer_counts
    features["days_since_last_offer"] = days_since_offer
    return features


# ---------------------------------------------------------------------------
# The feature table
# ---------------------------------------------------------------------------
LABEL_COLUMN = "label"
CATEGORICAL_FEATURES = ["plan", "acquisition_channel"]   # encoded in the model step

# The only columns a model may use. Keys, term dates, the label and the audit columns
# (country, age_band) are in the table but never in this list.
FEATURE_COLUMNS = [
    # engagement (engagement_daily, [t - 90, t))
    "history_days",
    "active_days_7d", "articles_7d", "newsletter_opens_7d", "podcast_listens_7d",
    "active_days_28d", "articles_28d", "newsletter_opens_28d", "podcast_listens_28d",
    "active_days_90d", "articles_90d", "newsletter_opens_90d", "podcast_listens_90d",
    "days_since_last_active",
    "share_world_politics_90d", "share_business_90d", "share_science_tech_90d",
    "share_culture_90d", "share_lifestyle_90d", "share_society_90d", "share_sport_90d",
    "sections_read_90d",
    "app_share_90d",
    "active_days_trend_28d",
    # contract (subscribers, terms, events, offers, as of t)
    "plan", "acquisition_channel",
    "tenure_days", "price_paid", "next_price_change_pct",
    "joined_on_promo", "days_since_promo_end",
    "auto_renew_at_snapshot",
    "offers_90d", "days_since_last_offer",
]


def check_price_schedule(table, subscribers):
    """Raise if the published schedule does not reproduce the current term's price_paid.

    Guards next_price_change_pct: if the price rules change, the schedule constants here
    must change too.
    """
    subs = table[["subscriber_id"]].merge(subscribers, on="subscriber_id", how="left")
    expected = scheduled_price(
        subs["list_price"], subs["promo_discount"], subs["promo_end_date"], table["term_start"]
    )
    mismatches = int((np.abs(expected - table["price_paid"].to_numpy()) > 0.01).sum())
    if mismatches > 0:
        raise ValueError(f"Price schedule does not match price_paid for {mismatches} rows")


def build_feature_table(snapshots, data_dir):
    """Add engagement and contract features to the snapshot rows.

    Returns one table: the snapshot columns (keys, term, label, audit) plus FEATURE_COLUMNS.
    """
    names = ["subscribers", "terms", "events", "offers", "engagement_daily"]
    tables = load_tables(data_dir, names)
    subscribers = tables["subscribers"]

    parts = []
    for t, keys in snapshots.groupby("snapshot_date", sort=True):
        keys = keys.reset_index(drop=True)
        engagement = engagement_features(tables["engagement_daily"], subscribers, keys, t)
        contract = contract_features(
            subscribers, tables["terms"], tables["events"], tables["offers"], keys, t
        )
        ids = keys["subscriber_id"]
        same_rows = ids.equals(engagement["subscriber_id"]) and ids.equals(contract["subscriber_id"])
        if not same_rows:
            raise ValueError(f"Feature rows are out of line with snapshot rows at {t.date()}")

        engagement = engagement.drop(columns=["subscriber_id", "snapshot_date"])
        contract = contract.drop(columns=["subscriber_id", "snapshot_date", "plan"])
        parts.append(pd.concat([keys, engagement, contract], axis=1))

    table = pd.concat(parts, ignore_index=True)
    check_price_schedule(table, subscribers)

    missing = [column for column in FEATURE_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"Feature columns missing from the table: {missing}")
    return table


# Columns that may never be a model input, whatever the feature set (leakage review S1):
# keys, the label, term dates (the term end reveals the renewal timing), audit columns, and
# the generator's hidden "latent_" values.
NEVER_INPUTS = ["subscriber_id", "snapshot_date", LABEL_COLUMN, "term_number", "term_start",
                "term_end", *AUDIT_COLUMNS]
NEVER_INPUT_PREFIX = "latent_"


@dataclass(frozen=True)
class FeatureSet:
    """A named, ordered list of model input columns.

    A model is defined with one FeatureSet and only ever sees exactly these columns, in this
    order. A feature set refuses keys, the label, term dates, audit columns (country,
    age_band) and hidden generator values, so they can never reach a model.
    Phase 6 adds a second set with the content columns.
    """

    name: str
    columns: tuple

    def __post_init__(self):
        forbidden = [c for c in self.columns
                     if c in NEVER_INPUTS or c.startswith(NEVER_INPUT_PREFIX)]
        if forbidden:
            raise ValueError(f"Feature set '{self.name}' includes columns that may never be "
                             f"model inputs: {forbidden}")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"Feature set '{self.name}' lists a column twice")

    def select(self, table: pd.DataFrame) -> pd.DataFrame:
        """Exactly these columns from `table`, in order; raises KeyError if any is missing."""
        missing = [column for column in self.columns if column not in table.columns]
        if missing:
            raise KeyError(f"Feature set '{self.name}' columns missing from the table: {missing}")
        return table[list(self.columns)].copy()


BASE_FEATURES = FeatureSet("base", tuple(FEATURE_COLUMNS))


# ---------------------------------------------------------------------------
# Engaged subscriber (product definition, D7)
# ---------------------------------------------------------------------------
ENGAGED_MIN_ACTIVE_DAYS = 8   # engaged = active on at least 8 of the last 28 days


def engaged_flag(table, min_days=ENGAGED_MIN_ACTIVE_DAYS):
    """Mark each row as engaged (True) or not (False).

    Engaged = active on at least `min_days` of the 28 days before the snapshot. It reads
    active_days_28d, which already counts only days strictly before snapshot_date.
    This is a definition for the product team, not a model input, so it is not in
    FEATURE_COLUMNS. `min_days` can be changed to compare other thresholds in the EDA.
    """
    engaged = table["active_days_28d"] >= min_days
    return engaged.rename("engaged")
