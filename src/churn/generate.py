"""Synthetic subscriber data generator.

Everything here is synthetic. Rates are calibrated to published news-subscription
statistics (see docs/data_dictionary.md and docs/research/decisions/D6.md).

Convention: columns that start with "latent_" are the generator's hidden truth
(engagement propensity, frailty, newsletter/podcast habits). They are written only to
ground_truth.parquet and must never be read by feature code.
"""

import numpy as np
import pandas as pd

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
ENG_DROP_PROB = 0.03        # chance per month of a lasting drop in engagement
ENG_RECOVERY_PROB = 0.03    # chance per month of a lasting rise (keeps the average stable)
ENG_STEP_SIZE = 1.0         # size of each lasting drop or rise

# ---------------------------------------------------------------------------
# Latent risk equation: log-odds of lapsing at a renewal (before any offer)
# ---------------------------------------------------------------------------
RISK = {
    "intercept_monthly": -3.6,
    "intercept_annual": -1.6,
    "engagement_level": -0.6,        # per unit of latent engagement last month
    "engagement_change": -0.5,       # last month minus three months earlier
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


def _add_promo(subs, rng):
    """Mark who joined on an introductory discount and when that discount ends."""
    n = len(subs)
    has_promo = rng.random(n) < PROMO_SHARE
    promo_months = subs["plan"].map(PROMO_MONTHS)

    promo_end = [
        start + pd.DateOffset(months=int(months)) if promo else pd.NaT
        for start, months, promo in zip(subs["start_date"], promo_months, has_promo)
    ]
    subs["joined_on_promo"] = has_promo
    subs["promo_discount"] = np.where(has_promo, PROMO_DISCOUNT, 0.0)
    subs["promo_end_date"] = pd.to_datetime(promo_end)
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
