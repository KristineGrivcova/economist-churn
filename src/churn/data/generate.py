"""Synthetic subscriber data generator.

Everything here is synthetic. Rates are calibrated to published news-subscription
statistics (see docs/data_dictionary.md and docs/research/decisions/D6.md).

Convention: columns that start with "latent_" are the generator's hidden truth
(engagement propensity, frailty, newsletter/podcast habits). They are written only to
ground_truth.parquet and must never be read by feature code.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn.data.catalogue import SECTIONS, get_catalogue

# ---------------------------------------------------------------------------
# Calendar: strict 12-month window
# ---------------------------------------------------------------------------
WINDOW_START = pd.Timestamp("2025-01-01")
WINDOW_END = pd.Timestamp("2025-12-31")
N_MONTHS = 12

# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------
N_INITIAL = 20_000          # subscribers active on WINDOW_START
NEW_PER_MONTH = 600         # steady inflow, roughly replacing ~3% monthly churn
MEAN_TENURE_DAYS = 700      # tenure of the initial base (exponential)
MAX_TENURE_DAYS = 3650

PLAN_SHARES = {"monthly": 0.70, "annual": 0.30}
LIST_PRICE = {"monthly": 22.0, "annual": 220.0}   # before the price rise

CHANNEL_SHARES = {"organic": 0.40, "search": 0.25, "paid_social": 0.20, "partner": 0.15}
COUNTRY_SHARES = {"UK": 0.35, "US": 0.30, "Europe": 0.20, "Rest of world": 0.15}
AGE_BAND_SHARES = {"18-24": 0.08, "25-34": 0.20, "35-44": 0.22,
                   "45-54": 0.20, "55-64": 0.17, "65+": 0.13}

AUTO_RENEW_SHARE = 0.80
PROMO_SHARE = 0.50          # share of subscribers who joined on an introductory discount
PROMO_DISCOUNT = 0.50
PROMO_MONTHS = {"monthly": 3, "annual": 12}

NEWSLETTER_BASE_SHARE = 0.55
PODCAST_BASE_SHARE = 0.25

# ---------------------------------------------------------------------------
# Price rise (built-in drift)
# ---------------------------------------------------------------------------
PRICE_RISE_PCT = 0.12
PRICE_RISE_ANNOUNCED = pd.Timestamp("2025-03-15")   # known before the 1 Apr snapshot
PRICE_RISE_EFFECTIVE = pd.Timestamp("2025-05-01")   # applies to renewals on/after this date

# ---------------------------------------------------------------------------
# Latent engagement (monthly path per subscriber)
# ---------------------------------------------------------------------------
CHANNEL_ENGAGEMENT_SHIFT = {"organic": 0.3, "search": 0.0, "paid_social": -0.4, "partner": -0.2}
ENG_PERSISTENCE = 0.7       # how much of last month's deviation carries over
ENG_SHOCK_SD = 0.5          # month-to-month noise
ENG_DROP_PROB = 0.08        # chance per month of a lasting drop in engagement
ENG_RECOVERY_PROB = 0.08    # chance per month of a lasting rise (keeps the average stable)
ENG_STEP_SIZE = 1.0         # size of each lasting drop or rise

# ---------------------------------------------------------------------------
# Latent risk equation: log-odds of lapsing at a renewal (before any offer)
# ---------------------------------------------------------------------------
RISK = {
    "intercept_monthly": -4.0,       # calibrated: ~3% monthly churn across the base
    "intercept_annual": -2.1,        # calibrated: ~23% lapse at annual renewal
    "engagement_level": -0.3,        # per unit of latent engagement last month
    "engagement_change": -1.2,       # last month minus three months earlier (recent decline)
    "auto_renew_off": 1.0,
    "promo_just_ended": 0.9,         # first renewal at full price after a promo
    "price_rise_first_renewal": 0.6, # first renewal at the higher price
    "newsletter_user": -0.3,
    "podcast_user": -0.4,
    "log_tenure_years": -0.2,
}
CHANNEL_RISK = {"organic": -0.2, "search": 0.0, "paid_social": 0.3, "partner": 0.4}
FRAILTY_SD = 0.6             # unobserved, stable per subscriber
RISK_NOISE_SD = 0.8          # unobserved, fresh at every renewal

# ---------------------------------------------------------------------------
# Terms, auto-renew changes and cancellation requests
# ---------------------------------------------------------------------------
TERM_MONTHS = {"monthly": 1, "annual": 12}
AUTO_RENEW_OFF_BASE = 0.015         # monthly chance of switching auto-renew off (average engagement)
AUTO_RENEW_OFF_ENGAGEMENT = -0.5    # less engaged subscribers switch off more often
AUTO_RENEW_ON_PROB = 0.03           # monthly chance of switching it back on
CANCEL_DAYS_BEFORE_MEAN = 7         # cancellation requests come shortly before expiry
MANUAL_RENEWAL_MAX_DELAY = 20       # manual renewers may renew up to 20 days after expiry

# ---------------------------------------------------------------------------
# Historical retention offer (confounded: given to subscribers who look at risk)
# ---------------------------------------------------------------------------
OFFER_EFFECT = 0.20                 # true relative cut in lapse probability
OFFER_INTERCEPT = -3.5
OFFER_PROXY_NOISE_SD = 1.0          # the business only sees a noisy view of risk
OFFER_AUTO_RENEW_OFF_WEIGHT = 1.0
OFFER_DAYS_BEFORE = (7, 21)         # offer sent 7-21 days before expiry

# ---------------------------------------------------------------------------
# Daily engagement and reads
# ---------------------------------------------------------------------------
ACTIVE_INTERCEPT = -1.1     # log-odds of a day being active at average engagement (~8 days/month)
ACTIVE_SLOPE = 0.8          # more engaged subscribers are active on more days
ARTICLES_EXTRA_MEAN = 1.5   # articles per active day = 1 + Poisson(this, scaled by engagement)
ARTICLES_SLOPE = 0.25
NEWSLETTER_OPEN_PROB = {"user": 0.50, "other": 0.02}   # per active day
PODCAST_USER_MEAN = 0.7     # podcast listens per active day for podcast users
PODCAST_OTHER_PROB = 0.01
# Average section preferences (Economist-like; AI judgement, not sourced). Varied per
# subscriber with a Dirichlet draw. Preferences are independent of lapse risk.
SECTION_MIX = {
    "world_politics": 0.35,
    "business": 0.20,
    "science_tech": 0.12,
    "society": 0.10,
    "culture": 0.10,
    "lifestyle": 0.08,
    "sport": 0.05,
}
SECTION_CONCENTRATION = 5.0  # lower = subscribers' mixes differ more from the average


def _sigmoid(x):
    """Logistic function: turns log-odds into a probability."""
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    """Inverse of the logistic function: turns a probability into log-odds."""
    return np.log(p / (1.0 - p))


def _draw_attributes(n, rng):
    """Draw the attributes every subscriber has, apart from start date and promo."""
    subs = pd.DataFrame(
        {
            "plan": rng.choice(list(PLAN_SHARES), size=n, p=list(PLAN_SHARES.values())),
            "acquisition_channel": rng.choice(
                list(CHANNEL_SHARES), size=n, p=list(CHANNEL_SHARES.values())
            ),
            "country": rng.choice(list(COUNTRY_SHARES), size=n, p=list(COUNTRY_SHARES.values())),
            "age_band": rng.choice(
                list(AGE_BAND_SHARES), size=n, p=list(AGE_BAND_SHARES.values())
            ),
            "auto_renew_at_start": rng.random(n) < AUTO_RENEW_SHARE,
        }
    )

    # Latent engagement level: varies by person, lower for paid-social and partner sign-ups.
    channel_shift = subs["acquisition_channel"].map(CHANNEL_ENGAGEMENT_SHIFT).to_numpy()
    subs["latent_engagement_mean"] = rng.normal(0.0, 1.0, n) + channel_shift

    # Newsletter and podcast habits: more likely for more engaged subscribers.
    engagement = subs["latent_engagement_mean"].to_numpy()
    p_newsletter = _sigmoid(_logit(NEWSLETTER_BASE_SHARE) + 0.5 * engagement)
    p_podcast = _sigmoid(_logit(PODCAST_BASE_SHARE) + 0.5 * engagement)
    subs["latent_newsletter_user"] = rng.random(n) < p_newsletter
    subs["latent_podcast_user"] = rng.random(n) < p_podcast

    # Frailty: stable, unobserved reasons to leave (budget, life changes).
    subs["latent_frailty"] = rng.normal(0.0, FRAILTY_SD, n)
    return subs


def add_months(dates, months):
    """Add a whole number of months to each date (day clipped to the end of the month).

    Term ends are always computed from the start date with this function, so a promo
    ending after 3 months lands exactly on the 3rd monthly term end.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    months = np.asarray(months)
    total = dates.dt.year * 12 + (dates.dt.month - 1) + months
    first_of_month = pd.to_datetime({"year": total // 12, "month": total % 12 + 1, "day": 1})
    day = np.minimum(dates.dt.day, first_of_month.dt.days_in_month)
    return first_of_month + pd.to_timedelta(day - 1, unit="D")


def _add_promo(subs, rng):
    """Mark who joined on an introductory discount and when that discount ends."""
    n = len(subs)
    has_promo = rng.random(n) < PROMO_SHARE
    promo_end = add_months(subs["start_date"], subs["plan"].map(PROMO_MONTHS).to_numpy())

    subs["joined_on_promo"] = has_promo
    subs["promo_discount"] = np.where(has_promo, PROMO_DISCOUNT, 0.0)
    subs["promo_end_date"] = promo_end.where(has_promo, pd.NaT).to_numpy()
    return subs


def make_subscribers(rng, n_initial=N_INITIAL, new_per_month=NEW_PER_MONTH):
    """Create the subscriber table: an initial base plus a steady monthly inflow.

    The initial base was already subscribed on WINDOW_START, with exponential tenure.
    New subscribers join on random days in each month of the window (Poisson count).
    Subscriber IDs are random, so they carry no information about join order.
    """
    initial = _draw_attributes(n_initial, rng)
    tenure_days = rng.exponential(MEAN_TENURE_DAYS, n_initial).clip(1, MAX_TENURE_DAYS)
    initial["start_date"] = WINDOW_START - pd.to_timedelta(tenure_days.astype(int), unit="D")

    joiners = []
    for month in range(N_MONTHS):
        n_new = rng.poisson(new_per_month)
        new = _draw_attributes(n_new, rng)
        month_start = WINDOW_START + pd.DateOffset(months=month)
        days_in_month = (month_start + pd.DateOffset(months=1) - month_start).days
        offsets = rng.integers(0, days_in_month, n_new)
        new["start_date"] = month_start + pd.to_timedelta(offsets, unit="D")
        joiners.append(new)

    subs = pd.concat([initial] + joiners, ignore_index=True)
    subs = _add_promo(subs, rng)
    subs["list_price"] = subs["plan"].map(LIST_PRICE)
    subs.insert(0, "subscriber_id", [f"S{i:06d}" for i in rng.permutation(len(subs))])
    return subs


def month_index(dates):
    """Month number within the window: January = 0 ... December = 11 (earlier dates give < 0)."""
    dates = pd.to_datetime(pd.Series(dates))
    return ((dates.dt.year - WINDOW_START.year) * 12 + dates.dt.month - 1).to_numpy()


def latent_engagement_paths(subs, rng):
    """Simulate each subscriber's latent engagement for every month of the window.

    Each month, engagement is pulled back towards the subscriber's own level
    (ENG_PERSISTENCE) plus fresh noise. Each month a few subscribers get a lasting
    drop (ENG_DROP_PROB) and, at the same rate, a few get a lasting rise
    (ENG_RECOVERY_PROB), so average engagement stays stable over the year. Lapse risk is
    driven by this path, so engagement declines before a lapse arise naturally; the path
    never looks at whether the subscriber actually lapses.

    Returns a DataFrame indexed by subscriber_id with one column per month (0-11).
    Months before a subscriber joined are NaN.
    """
    n = len(subs)
    level = subs["latent_engagement_mean"].to_numpy().copy()
    join_month = month_index(subs["start_date"])
    current = level + rng.normal(0.0, ENG_SHOCK_SD, n)

    paths = np.full((n, N_MONTHS), np.nan)
    for month in range(N_MONTHS):
        step = rng.random(n)
        drops = step < ENG_DROP_PROB
        rises = (step >= ENG_DROP_PROB) & (step < ENG_DROP_PROB + ENG_RECOVERY_PROB)
        level = np.where(drops, level - ENG_STEP_SIZE, level)
        level = np.where(rises, level + ENG_STEP_SIZE, level)
        shock = rng.normal(0.0, ENG_SHOCK_SD, n)
        current = level + ENG_PERSISTENCE * (current - level) + shock
        has_joined = join_month <= month
        paths[has_joined, month] = current[has_joined]

    return pd.DataFrame(paths, index=subs["subscriber_id"], columns=range(N_MONTHS))


def latent_risk(renewals, rng):
    """Probability of lapsing at each renewal, before any retention offer.

    One log-odds equation combines every built-in effect, then adds unobserved frailty
    and fresh noise so no single input determines the outcome.

    `renewals` needs these columns: plan, acquisition_channel, engagement_level,
    engagement_change, auto_renew, promo_just_ended, price_rise_first_renewal,
    latent_newsletter_user, latent_podcast_user, tenure_years, latent_frailty.
    """
    is_annual = (renewals["plan"] == "annual").to_numpy()
    log_odds = np.where(is_annual, RISK["intercept_annual"], RISK["intercept_monthly"])

    log_odds = log_odds + RISK["engagement_level"] * renewals["engagement_level"].to_numpy()
    log_odds = log_odds + RISK["engagement_change"] * renewals["engagement_change"].to_numpy()
    log_odds = log_odds + RISK["auto_renew_off"] * (~renewals["auto_renew"].to_numpy())
    log_odds = log_odds + RISK["promo_just_ended"] * renewals["promo_just_ended"].to_numpy()
    log_odds = log_odds + (
        RISK["price_rise_first_renewal"] * renewals["price_rise_first_renewal"].to_numpy()
    )
    log_odds = log_odds + RISK["newsletter_user"] * renewals["latent_newsletter_user"].to_numpy()
    log_odds = log_odds + RISK["podcast_user"] * renewals["latent_podcast_user"].to_numpy()
    log_odds = log_odds + RISK["log_tenure_years"] * np.log1p(renewals["tenure_years"].to_numpy())
    log_odds = log_odds + renewals["acquisition_channel"].map(CHANNEL_RISK).to_numpy()

    log_odds = log_odds + renewals["latent_frailty"].to_numpy()
    log_odds = log_odds + rng.normal(0.0, RISK_NOISE_SD, len(renewals))
    return _sigmoid(log_odds)


def simulate_auto_renew_events(subs, paths, rng):
    """Dated auto-renew settings: each subscriber's starting setting, then monthly switches.

    Less engaged subscribers are more likely to switch auto-renew off. Each switch is
    dated on a random day of the month and only happens after the subscriber joined.
    Switches after a subscriber has left are removed in simulate_terms.
    """
    ids = subs["subscriber_id"].to_numpy()
    start_dates = subs["start_date"].to_numpy()
    engagement = paths.loc[ids].to_numpy()
    state = subs["auto_renew_at_start"].to_numpy().copy()

    initial = pd.DataFrame(
        {"subscriber_id": ids, "event_date": start_dates, "auto_renew": state.copy()}
    )
    switches = []
    for month in range(N_MONTHS):
        month_start = WINDOW_START + pd.DateOffset(months=month)
        event_dates = (month_start + pd.to_timedelta(rng.integers(0, 28, len(ids)), unit="D"))
        event_dates = event_dates.to_numpy()

        engagement_now = np.nan_to_num(engagement[:, month])
        p_off = _sigmoid(_logit(AUTO_RENEW_OFF_BASE) + AUTO_RENEW_OFF_ENGAGEMENT * engagement_now)
        p_switch = np.where(state, p_off, AUTO_RENEW_ON_PROB)
        switch = (rng.random(len(ids)) < p_switch) & (start_dates < event_dates)

        state = np.where(switch, ~state, state)
        switches.append(
            pd.DataFrame(
                {
                    "subscriber_id": ids[switch],
                    "event_date": event_dates[switch],
                    "auto_renew": state[switch],
                }
            )
        )

    events = pd.concat([initial] + switches, ignore_index=True)
    return events.sort_values(["event_date", "subscriber_id"]).reset_index(drop=True)


def auto_renew_as_of(rows, auto_events, date_column):
    """Auto-renew setting for each row as it stood strictly before the date in date_column.

    `rows` must have a default RangeIndex and a subscriber_id column.
    """
    left = rows[["subscriber_id", date_column]].reset_index().sort_values(date_column)
    right = auto_events.sort_values("event_date")
    merged = pd.merge_asof(
        left,
        right,
        left_on=date_column,
        right_on="event_date",
        by="subscriber_id",
        allow_exact_matches=False,
    )
    if merged["auto_renew"].isna().any():
        raise ValueError("Some rows have no auto-renew setting before their date.")
    return merged.set_index("index")["auto_renew"].reindex(rows.index).astype(bool)


def assign_retention_offers(renewals, rng):
    """Decide which renewals get a retention offer, and when it is sent.

    The business targets subscribers who look at risk but only sees a noisy view of
    risk: low recent engagement and auto-renew switched off, plus noise. So the offer is
    confounded with risk, which Phase 5 uses to show why a naive comparison misleads.

    Returns (offered, offer_date) as arrays aligned with `renewals`.
    """
    n = len(renewals)
    proxy = (
        -renewals["engagement_level"].to_numpy()
        + OFFER_AUTO_RENEW_OFF_WEIGHT * (~renewals["auto_renew"].to_numpy())
        + rng.normal(0.0, OFFER_PROXY_NOISE_SD, n)
    )
    offered = rng.random(n) < _sigmoid(OFFER_INTERCEPT + proxy)
    days_before = rng.integers(OFFER_DAYS_BEFORE[0], OFFER_DAYS_BEFORE[1] + 1, n)
    offer_date = renewals["expiry"] - pd.to_timedelta(days_before, unit="D")
    return offered, offer_date.to_numpy()


def _first_term_number(subs):
    """Number of the term running on WINDOW_START (1 = first term).

    Term k ends on start_date + k * term length. For the initial base this is the first
    term ending on or after WINDOW_START; for subscribers who join later it is 1.
    """
    term_months = subs["plan"].map(TERM_MONTHS).to_numpy()
    start = subs["start_date"]
    months_elapsed = (
        (WINDOW_START.year - start.dt.year) * 12 + (WINDOW_START.month - start.dt.month)
    ).to_numpy()
    term_number = np.maximum(np.ceil(np.maximum(months_elapsed, 0) / term_months), 1).astype(int)

    term_end = add_months(start, term_number * term_months).to_numpy()
    return np.where(term_end < np.datetime64(WINDOW_START), term_number + 1, term_number)


def _renewal_inputs(due, subs, paths, auto_events):
    """Build the inputs of latent_risk for every subscriber whose term is ending."""
    renewals = subs.loc[due.index].reset_index(drop=True)
    term_number = due["term_number"].to_numpy()
    term_months = renewals["plan"].map(TERM_MONTHS).to_numpy()
    renewals["term_number"] = term_number
    renewals["term_start"] = add_months(renewals["start_date"], (term_number - 1) * term_months)
    renewals["expiry"] = add_months(renewals["start_date"], term_number * term_months)

    # Engagement in the month before expiry, and its change over the two months before that.
    month = month_index(renewals["expiry"])
    path_values = paths.loc[renewals["subscriber_id"]].to_numpy()
    rows = np.arange(len(renewals))
    level = path_values[rows, np.clip(month - 1, 0, N_MONTHS - 1)]
    earlier = path_values[rows, np.clip(month - 3, 0, N_MONTHS - 1)]
    level = np.where(np.isnan(level), renewals["latent_engagement_mean"], level)
    renewals["engagement_level"] = level
    renewals["engagement_change"] = np.nan_to_num(level - earlier)

    renewals["auto_renew"] = auto_renew_as_of(renewals, auto_events, "expiry").to_numpy()
    renewals["promo_just_ended"] = renewals["joined_on_promo"] & (
        renewals["expiry"] == renewals["promo_end_date"]
    )
    renewals["price_rise_first_renewal"] = (renewals["term_start"] < PRICE_RISE_EFFECTIVE) & (
        renewals["expiry"] >= PRICE_RISE_EFFECTIVE
    )
    renewals["tenure_years"] = (renewals["expiry"] - renewals["start_date"]).dt.days / 365.25
    return renewals


def _term_price(terms):
    """Price paid for each term: list price, raised for terms starting after the price
    rise, and discounted while an introductory promo is running."""
    price = terms["list_price"].to_numpy().copy()
    after_rise = (terms["term_start"] >= PRICE_RISE_EFFECTIVE).to_numpy()
    price = np.where(after_rise, price * (1 + PRICE_RISE_PCT), price)
    in_promo = (terms["term_start"] < terms["promo_end_date"]).to_numpy()
    price = np.where(in_promo, price * (1 - terms["promo_discount"].to_numpy()), price)
    return np.round(price, 2)


def simulate_terms(subs, paths, rng):
    """Simulate renewals, lapses, cancellation requests, auto-renew changes and offers.

    Works in rounds: each round takes every active subscriber whose current term ends
    within the window, decides whether they renew, and moves renewers on to their next
    term. A lapse with auto-renew on comes with a cancellation request shortly before
    expiry (the notice period runs from the request to expiry). A lapse with auto-renew
    off happens passively at expiry.

    Returns a dict of tables:
      terms            one row per subscription term                     (observable)
      events           renewals, cancellation requests, auto-renew changes (observable)
      offers           retention offers sent                             (observable)
      renewals_truth   one row per renewal with true probabilities        (ground truth)
    """
    subs = subs.reset_index(drop=True)
    auto_events = simulate_auto_renew_events(subs, paths, rng)
    term_months = subs["plan"].map(TERM_MONTHS).to_numpy()
    state = pd.DataFrame({"term_number": _first_term_number(subs), "active": True})

    rounds = []
    while True:
        term_end = add_months(subs["start_date"], state["term_number"].to_numpy() * term_months)
        due = state[state["active"].to_numpy() & (term_end <= WINDOW_END).to_numpy()]
        if due.empty:
            break

        renewals = _renewal_inputs(due, subs, paths, auto_events)
        p_no_offer = latent_risk(renewals, rng)
        offered, offer_date = assign_retention_offers(renewals, rng)
        p_lapse = np.where(offered, p_no_offer * (1 - OFFER_EFFECT), p_no_offer)
        lapsed = rng.random(len(renewals)) < p_lapse

        renewals["p_lapse_no_offer"] = p_no_offer
        renewals["offered"] = offered
        renewals["offer_date"] = np.where(offered, offer_date, np.datetime64("NaT", "ns"))
        renewals["p_lapse"] = p_lapse
        renewals["lapsed"] = lapsed
        rounds.append(renewals)

        state.loc[due.index[lapsed], "active"] = False
        state.loc[due.index[~lapsed], "term_number"] += 1

    truth = pd.concat(rounds, ignore_index=True)
    renewed = truth[~truth["lapsed"]]
    lapsed = truth[truth["lapsed"]]

    # Renewal dates: automatic renewals happen on expiry, manual ones up to 20 days later.
    delay = np.where(
        renewed["auto_renew"], 0, rng.integers(0, MANUAL_RENEWAL_MAX_DELAY + 1, len(renewed))
    )
    renewal_events = pd.DataFrame(
        {
            "subscriber_id": renewed["subscriber_id"].to_numpy(),
            "event_date": renewed["expiry"].to_numpy() + pd.to_timedelta(delay, unit="D"),
            "event_type": "renewal",
        }
    )

    # Cancellation requests: only lapsers who still had auto-renew on need to cancel.
    cancellers = lapsed[lapsed["auto_renew"]]
    term_days = (cancellers["expiry"] - cancellers["term_start"]).dt.days.to_numpy()
    days_before = 1 + np.floor(rng.exponential(CANCEL_DAYS_BEFORE_MEAN, len(cancellers)))
    days_before = np.minimum(days_before, term_days - 1)
    cancel_events = pd.DataFrame(
        {
            "subscriber_id": cancellers["subscriber_id"].to_numpy(),
            "event_date": cancellers["expiry"].to_numpy()
            - pd.to_timedelta(days_before, unit="D"),
            "event_type": "cancellation_request",
        }
    )

    # Auto-renew switches during the window, dropped once a subscriber has left.
    end_date = lapsed.set_index("subscriber_id")["expiry"]
    switches = auto_events[auto_events["event_date"] >= WINDOW_START].copy()
    switches["end_date"] = switches["subscriber_id"].map(end_date)
    switches = switches[~(switches["event_date"] > switches["end_date"])]
    switch_events = pd.DataFrame(
        {
            "subscriber_id": switches["subscriber_id"].to_numpy(),
            "event_date": switches["event_date"].to_numpy(),
            "event_type": np.where(switches["auto_renew"], "auto_renew_on", "auto_renew_off"),
        }
    )

    events = pd.concat([renewal_events, cancel_events, switch_events], ignore_index=True)
    events = events[events["event_date"].between(WINDOW_START, WINDOW_END)]
    events = events.sort_values(["event_date", "subscriber_id"]).reset_index(drop=True)

    offers = truth.loc[truth["offered"], ["subscriber_id", "offer_date"]]
    offers = offers[offers["offer_date"] >= WINDOW_START]
    offers = offers.sort_values(["offer_date", "subscriber_id"]).reset_index(drop=True)

    # Terms: every term that ended in the window, plus each active subscriber's current term.
    ended_terms = truth[["subscriber_id", "term_number", "term_start", "expiry"]]
    running = subs.loc[state["active"].to_numpy(), ["subscriber_id", "start_date", "plan"]]
    running_number = state.loc[state["active"], "term_number"].to_numpy()
    running_months = running["plan"].map(TERM_MONTHS).to_numpy()
    running_terms = pd.DataFrame(
        {
            "subscriber_id": running["subscriber_id"].to_numpy(),
            "term_number": running_number,
            "term_start": add_months(running["start_date"], (running_number - 1) * running_months),
            "expiry": add_months(running["start_date"], running_number * running_months),
        }
    )
    terms = pd.concat([ended_terms, running_terms], ignore_index=True)
    terms = terms.rename(columns={"expiry": "term_end"})
    terms = terms.merge(
        subs[["subscriber_id", "plan", "list_price", "promo_discount", "promo_end_date"]],
        on="subscriber_id",
    )
    terms["price_paid"] = _term_price(terms)
    terms = terms[["subscriber_id", "term_number", "plan", "term_start", "term_end", "price_paid"]]
    terms = terms.sort_values(["subscriber_id", "term_number"]).reset_index(drop=True)

    return {"terms": terms, "events": events, "offers": offers, "renewals_truth": truth}


def _access_spans(subs, renewals_truth):
    """First and last day index (0 = WINDOW_START) on which each subscriber has access.

    Access starts on the later of the start date and WINDOW_START, and ends the day
    before the expiry of a lapsed term (or on WINDOW_END for everyone still subscribed).
    """
    lapse_expiry = renewals_truth.loc[renewals_truth["lapsed"]].set_index("subscriber_id")["expiry"]
    access_from = subs["start_date"].clip(lower=WINDOW_START)
    access_to = subs["subscriber_id"].map(lapse_expiry) - pd.Timedelta(days=1)
    access_to = access_to.fillna(WINDOW_END)
    first_day = (access_from - WINDOW_START).dt.days.to_numpy()
    last_day = (access_to - WINDOW_START).dt.days.to_numpy()
    return first_day, last_day


def _pick_sections(preferences, read_subscriber, rng):
    """Pick a section for each read, using the reader's own section preferences."""
    cumulative = np.cumsum(preferences, axis=1)
    u = rng.random(len(read_subscriber))
    section_index = np.zeros(len(read_subscriber), dtype=int)
    for j in range(len(SECTIONS) - 1):
        section_index += u > cumulative[read_subscriber, j]
    return section_index


def _pick_articles(section_index, catalogue, rng):
    """Pick a random catalogue article from the chosen section for each read."""
    article_id = np.empty(len(section_index), dtype=np.int64)
    for j, section in enumerate(SECTIONS):
        in_section = section_index == j
        candidates = catalogue.loc[catalogue["section"] == section, "article_id"].to_numpy()
        article_id[in_section] = candidates[rng.integers(0, len(candidates), in_section.sum())]
    return article_id


def simulate_engagement(subs, paths, renewals_truth, catalogue, rng, content_rng):
    """Simulate daily engagement and article-level reads while each subscriber has access.

    Each day is active with a probability driven by that month's latent engagement, so
    engagement falls when the latent path falls (which also raises lapse risk). It never
    looks at whether the subscriber lapses. Every active day has at least one article;
    newsletter opens and podcast listens depend on the subscriber's latent habits.

    Reads are dated on the day they happen, so catalogue headlines are re-stamped into
    the window; their original publication date is not used. Articles are picked with
    their own random stream (content_rng), so every other table is identical whichever
    catalogue is used.

    Returns a dict of tables:
      daily                one row per active subscriber-day                  (observable)
      reads                one row per article read                           (observable)
      section_preferences  each subscriber's true section mix                 (ground truth)
    """
    subs = subs.reset_index(drop=True)
    ids = subs["subscriber_id"].to_numpy()
    n = len(subs)
    days = pd.date_range(WINDOW_START, WINDOW_END, freq="D")
    day_month = (days.month - 1).to_numpy()

    # One row per subscriber-day with access.
    first_day, last_day = _access_spans(subs, renewals_truth)
    lengths = np.clip(last_day - first_day + 1, 0, None)
    row_sub = np.repeat(np.arange(n), lengths)
    row_offset = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    row_day = first_day[row_sub] + row_offset

    # Which of those days are active.
    engagement = np.nan_to_num(paths.loc[ids].to_numpy()[row_sub, day_month[row_day]])
    active = rng.random(len(row_sub)) < _sigmoid(ACTIVE_INTERCEPT + ACTIVE_SLOPE * engagement)
    row_sub, row_day, engagement = row_sub[active], row_day[active], engagement[active]
    k = len(row_sub)

    # What happens on an active day.
    articles = 1 + rng.poisson(ARTICLES_EXTRA_MEAN * np.exp(ARTICLES_SLOPE * engagement))
    newsletter_user = subs["latent_newsletter_user"].to_numpy()[row_sub]
    podcast_user = subs["latent_podcast_user"].to_numpy()[row_sub]
    open_prob = np.where(
        newsletter_user, NEWSLETTER_OPEN_PROB["user"], NEWSLETTER_OPEN_PROB["other"]
    )
    newsletter_opens = (rng.random(k) < open_prob).astype(int)
    podcast_listens = np.where(
        podcast_user,
        rng.poisson(PODCAST_USER_MEAN, k),
        (rng.random(k) < PODCAST_OTHER_PROB).astype(int),
    )
    app_share = rng.beta(2.0, 2.0, n)
    device = np.where(rng.random(k) < app_share[row_sub], "app", "web")

    # Article-level reads: section from the reader's preferences, then an article.
    alpha = SECTION_CONCENTRATION * np.array([SECTION_MIX[s] for s in SECTIONS])
    preferences = rng.dirichlet(alpha, n)
    read_row = np.repeat(np.arange(k), articles)
    section_index = _pick_sections(preferences, row_sub[read_row], rng)
    article_id = _pick_articles(section_index, catalogue, content_rng)

    section_counts = np.bincount(
        read_row * len(SECTIONS) + section_index, minlength=k * len(SECTIONS)
    ).reshape(k, len(SECTIONS))

    daily = pd.DataFrame(
        {
            "subscriber_id": ids[row_sub],
            "date": days[row_day],
            "articles_total": articles,
        }
    )
    for j, section in enumerate(SECTIONS):
        daily[f"articles_{section}"] = section_counts[:, j]
    daily["newsletter_opens"] = newsletter_opens
    daily["podcast_listens"] = podcast_listens
    daily["device"] = device
    daily = daily.sort_values(["subscriber_id", "date"]).reset_index(drop=True)

    reads = pd.DataFrame(
        {
            "subscriber_id": ids[row_sub[read_row]],
            "date": days[row_day[read_row]],
            "article_id": article_id,
        }
    )
    reads = reads.sort_values(["subscriber_id", "date"]).reset_index(drop=True)

    section_preferences = pd.DataFrame(preferences, columns=[f"latent_pref_{s}" for s in SECTIONS])
    section_preferences.insert(0, "subscriber_id", ids)
    return {"daily": daily, "reads": reads, "section_preferences": section_preferences}


def monthly_churn(subs, renewals_truth):
    """Share of subscribers active at the start of each month whose term lapsed that month.

    Used to check the generator against the ~3% monthly churn target.
    """
    end_date = renewals_truth.loc[renewals_truth["lapsed"]].set_index("subscriber_id")["expiry"]
    ends = subs["subscriber_id"].map(end_date)
    rates = {}
    for month in range(N_MONTHS):
        month_start = WINDOW_START + pd.DateOffset(months=month)
        next_start = month_start + pd.DateOffset(months=1)
        active = (subs["start_date"] < month_start) & ~(ends < month_start)
        lapsed = active & (ends >= month_start) & (ends < next_start)
        rates[month_start.strftime("%Y-%m")] = lapsed.sum() / active.sum()
    return pd.Series(rates)


TRUTH_RENEWAL_COLUMNS = [
    "subscriber_id", "term_number", "plan", "term_start", "expiry",
    "engagement_level", "engagement_change", "auto_renew", "promo_just_ended",
    "price_rise_first_renewal", "tenure_years",
    "p_lapse_no_offer", "offered", "offer_date", "p_lapse", "lapsed",
]


def generate_tables(seed, news_dir=None, n_initial=N_INITIAL, new_per_month=NEW_PER_MONTH):
    """Run the whole generator and return its tables, split into observable and truth.

    Observable tables are what a real publisher would hold; feature code may read only
    these. Ground-truth tables hold latent values and true probabilities, for checks and
    the Phase 5 confounding demo only.

    Returns (observable, truth, catalogue_source), where observable and truth are dicts
    of DataFrames.
    """
    # Two independent random streams from one seed: one for subscribers and behaviour,
    # one for content. Subscriber data is then identical with or without the news file.
    subscriber_seed, content_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(subscriber_seed)
    content_rng = np.random.default_rng(content_seed)

    catalogue, catalogue_source = get_catalogue(news_dir, content_rng)
    subs = make_subscribers(rng, n_initial=n_initial, new_per_month=new_per_month)
    paths = latent_engagement_paths(subs, rng)
    terms = simulate_terms(subs, paths, rng)
    engagement = simulate_engagement(
        subs, paths, terms["renewals_truth"], catalogue, rng, content_rng
    )

    latent_columns = [c for c in subs.columns if c.startswith("latent_")]
    observable = {
        "subscribers": subs.drop(columns=latent_columns),
        "terms": terms["terms"],
        "events": terms["events"],
        "offers": terms["offers"],
        "engagement_daily": engagement["daily"],
        "reads": engagement["reads"],
        "articles": catalogue,
    }

    engagement_paths = paths.reset_index().melt(
        id_vars="subscriber_id", var_name="month", value_name="latent_engagement"
    )
    truth = {
        "subscribers_latent": subs[["subscriber_id"] + latent_columns],
        "renewals": terms["renewals_truth"][TRUTH_RENEWAL_COLUMNS],
        "engagement_paths": engagement_paths.dropna(),
        "section_preferences": engagement["section_preferences"],
    }
    return observable, truth, catalogue_source


def save_tables(observable, truth, out_dir):
    """Write observable tables to out_dir and ground truth to out_dir/ground_truth."""
    out_dir = Path(out_dir)
    truth_dir = out_dir / "ground_truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    for name, table in observable.items():
        table.to_parquet(out_dir / f"{name}.parquet", index=False)
    for name, table in truth.items():
        table.to_parquet(truth_dir / f"{name}.parquet", index=False)


def main():
    """Command-line entry point used by `make data`."""
    from churn.data.generator_checks import generator_checks, write_checks_report

    parser = argparse.ArgumentParser(description="Generate the synthetic subscriber dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--news", default="data/raw/news", help="folder with the news file")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--checks-out", default="docs/checks/generator_checks.md")
    args = parser.parse_args()

    observable, truth, catalogue_source = generate_tables(args.seed, args.news)
    save_tables(observable, truth, args.out)
    for name, table in observable.items():
        print(f"  {name}: {len(table):,} rows")

    checks, aucs = generator_checks(observable, truth)
    write_checks_report(
        checks, args.checks_out, seed=args.seed, catalogue_source=catalogue_source, aucs=aucs
    )
    passed = checks[checks["status"] == "pass"]
    failed = checks[checks["status"] == "fail"]
    print(f"Generator checks: {len(passed)} pass, {len(failed)} fail, "
          f"{len(checks) - len(passed) - len(failed)} informational (report: {args.checks_out})")
    for _, row in failed.iterrows():
        print(f"  FAIL {row['check']}: {row['value']} (target {row['target']})")


if __name__ == "__main__":
    main()
