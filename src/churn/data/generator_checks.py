"""Checks that the synthetic data behaves as designed.

`make data` runs these after generating the data and writes the results to
docs/checks/generator_checks.md, so the evidence is regenerated on every run and
never goes stale. Each check has a value, a target and a status (pass / fail / info).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn.data.catalogue import SECTIONS
from churn.data.generate import (
    N_MONTHS,
    OFFER_EFFECT,
    PRICE_RISE_EFFECTIVE,
    SECTION_MIX,
    WINDOW_START,
    monthly_churn,
)

PII_COLUMNS = {"name", "email", "authors", "link", "short_description", "address", "phone"}
MAX_SINGLE_INPUT_AUC = 0.70
AUC_SAMPLE_SIZE = 20_000


def _check(name, value, target, passed=None):
    """One row of the checks table. passed=None means the check is informational."""
    if passed is None:
        status = "info"
    else:
        status = "pass" if passed else "fail"
    return {"check": name, "value": value, "target": target, "status": status}


def _churn_checks(observable, truth):
    subs, renewals = observable["subscribers"], truth["renewals"]
    churn = monthly_churn(subs, renewals)
    may = churn["2025-05"]
    other = churn.drop("2025-05").mean()
    by_plan = renewals.groupby("plan")["lapsed"].mean()
    return [
        _check("Monthly churn, mean of 12 months", f"{churn.mean():.1%}", "2.5%-3.5%",
               0.025 <= churn.mean() <= 0.035),
        _check("Monthly churn by month", ", ".join(f"{m}: {v:.1%}" for m, v in churn.items()),
               "stable apart from the price rise", None),
        _check("Price-rise month (May) vs other months", f"{may:.1%} vs {other:.1%}",
               "May higher", may > other),
        _check("Lapse rate per renewal, monthly plans", f"{by_plan['monthly']:.1%}", "~3-4%", None),
        _check("Lapse rate per renewal, annual plans", f"{by_plan['annual']:.1%}", "~20-25%", None),
    ]


def _offer_checks(truth):
    renewals = truth["renewals"]
    offered = renewals[renewals["offered"]]
    lapse_by_offer = renewals.groupby("offered")["lapsed"].mean()
    true_effect = 1 - (offered["p_lapse"] / offered["p_lapse_no_offer"]).mean()
    return [
        _check("Share of renewals offered a retention offer", f"{renewals['offered'].mean():.1%}",
               "minority, targeted", None),
        _check("Naive lapse rate: offered vs not offered",
               f"{lapse_by_offer[True]:.1%} vs {lapse_by_offer[False]:.1%}",
               "offered higher (confounding visible)", lapse_by_offer[True] > lapse_by_offer[False]),
        _check("True relative effect of the offer (ground truth)", f"{true_effect:.0%}",
               f"{OFFER_EFFECT:.0%} reduction", abs(true_effect - OFFER_EFFECT) < 0.005),
    ]


def _timeline_checks(observable, truth):
    events, daily = observable["events"], observable["engagement_daily"]
    renewals = truth["renewals"]
    lapsed = renewals[renewals["lapsed"]]
    end_date = lapsed.set_index("subscriber_id")["expiry"]

    cancels = events[events["event_type"] == "cancellation_request"].merge(
        lapsed[["subscriber_id", "term_start", "expiry"]], on="subscriber_id"
    )
    inside_term = (cancels["event_date"] > cancels["term_start"]) & (
        cancels["event_date"] < cancels["expiry"]
    )
    days_before = (cancels["expiry"] - cancels["event_date"]).dt.days

    events_after = (events["event_date"] > events["subscriber_id"].map(end_date)).sum()
    activity_after = (daily["date"] >= daily["subscriber_id"].map(end_date)).sum()
    return [
        _check("Cancellation requests inside the expiring term", f"{inside_term.mean():.0%}",
               "100%", bool(inside_term.all())),
        _check("Days from cancellation request to expiry (median)", f"{days_before.median():.0f}",
               "a few days", None),
        _check("Events after a subscriber lapsed", f"{events_after}", "0", events_after == 0),
        _check("Reading activity on or after lapse", f"{activity_after}", "0", activity_after == 0),
    ]


def _privacy_checks(observable):
    observable_columns = {c for table in observable.values() for c in table.columns}
    latent = sorted(c for c in observable_columns if c.startswith("latent_"))
    pii = sorted(observable_columns & PII_COLUMNS)
    return [
        _check("Latent columns in observable tables", ", ".join(latent) or "none", "none",
               not latent),
        _check("Personal or byline columns in observable tables", ", ".join(pii) or "none", "none",
               not pii),
    ]


def _engagement_checks(observable, truth):
    daily = observable["engagement_daily"]
    per_month = daily.groupby(["subscriber_id", daily["date"].dt.month]).size()
    section_columns = [f"articles_{s}" for s in SECTIONS]
    shares = daily[section_columns].sum() / daily["articles_total"].sum()
    max_gap = max(abs(shares[f"articles_{s}"] - SECTION_MIX[s]) for s in SECTIONS)
    paths = truth["engagement_paths"]
    path_means = paths.groupby("month")["latent_engagement"].mean()
    drift = path_means.iloc[-1] - path_means.iloc[0]
    return [
        _check("Active days per subscriber-month (when active)", f"{per_month.mean():.1f}",
               "5.7-10.5 (Medill SEI, S64)", 5.7 <= per_month.mean() <= 10.5),
        _check("Section shares vs agreed mix (largest gap)", f"{max_gap:.3f}", "< 0.02",
               max_gap < 0.02),
        _check("Latent engagement drift, month 12 minus month 1", f"{drift:+.2f}", "about 0",
               abs(drift) < 0.1),
    ]


def _renewal_inputs(observable, truth, rng_seed=0):
    """Simple observable inputs for a sample of renewals with expiry from April on.

    Engagement is counted in the 28 days before expiry and in days 57-84 before expiry.
    This is closer to expiry than Phase 2 features will be (they stop at the snapshot),
    so these AUCs are an upper bound.
    """
    renewals = truth["renewals"]
    renewals = renewals[renewals["expiry"] >= WINDOW_START + pd.DateOffset(months=3)]
    sample = renewals.sample(min(AUC_SAMPLE_SIZE, len(renewals)), random_state=rng_seed)
    sample = sample.reset_index(drop=True)
    sample["row"] = np.arange(len(sample))

    daily = observable["engagement_daily"]
    joined = sample[["row", "subscriber_id", "expiry"]].merge(daily, on="subscriber_id")
    days_before = (joined["expiry"] - joined["date"]).dt.days
    last28 = joined[(days_before >= 1) & (days_before <= 28)]
    prior28 = joined[(days_before >= 57) & (days_before <= 84)]
    last84 = joined[(days_before >= 1) & (days_before <= 84)]

    def per_row(frame, column=None):
        counts = frame.groupby("row").size() if column is None else frame.groupby("row")[column].sum()
        return counts.reindex(sample["row"], fill_value=0).to_numpy()

    inputs = pd.DataFrame({"lapsed": sample["lapsed"].to_numpy()})
    inputs["active days, last 28"] = per_row(last28)
    inputs["active-day trend (last 28 minus days 57-84)"] = per_row(last28) - per_row(prior28)
    inputs["articles, last 28"] = per_row(last28, "articles_total")
    inputs["newsletter opens, last 28"] = per_row(last28, "newsletter_opens")
    inputs["podcast listens, last 28"] = per_row(last28, "podcast_listens")
    articles_84 = np.maximum(per_row(last84, "articles_total"), 1)
    for section in SECTIONS:
        inputs[f"share {section}, last 84"] = per_row(last84, f"articles_{section}") / articles_84
    inputs["auto-renew off"] = ~sample["auto_renew"].to_numpy()
    inputs["promo just ended"] = sample["promo_just_ended"].to_numpy()
    inputs["first renewal after price rise"] = sample["price_rise_first_renewal"].to_numpy()
    inputs["annual plan"] = (sample["plan"] == "annual").to_numpy()
    inputs["tenure (years)"] = sample["tenure_years"].to_numpy()

    channel = sample["subscriber_id"].map(
        observable["subscribers"].set_index("subscriber_id")["acquisition_channel"]
    )
    inputs["acquisition channel (lapse rate)"] = channel.map(
        inputs.groupby(channel.to_numpy())["lapsed"].mean()
    ).to_numpy()
    return inputs


def single_input_aucs(inputs):
    """ROC-AUC of each simple input on its own (direction-free: max(auc, 1 - auc))."""
    rows = []
    for column in inputs.columns.drop("lapsed"):
        auc = roc_auc_score(inputs["lapsed"], inputs[column].astype(float))
        rows.append({"input": column, "auc": max(auc, 1 - auc)})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def _signal_checks(inputs, aucs):
    lapsers = inputs[inputs["lapsed"]]
    trend = lapsers["active-day trend (last 28 minus days 57-84)"].mean()
    top = aucs.iloc[0]
    section_max = aucs[aucs["input"].str.startswith("share ")]["auc"].max()
    return [
        _check("Lapsers' active-day change before expiry (mean)", f"{trend:+.2f} days",
               "negative (decline before lapse)", trend < 0),
        _check("Strongest single input (ROC-AUC)", f"{top['input']}: {top['auc']:.3f}",
               f"<= {MAX_SINGLE_INPUT_AUC}", top["auc"] <= MAX_SINGLE_INPUT_AUC),
        _check("Strongest section-share input (ROC-AUC)", f"{section_max:.3f}",
               "about 0.5 (no planted link)", section_max < 0.55),
    ]


def _price_checks(observable):
    terms = observable["terms"]
    full_price = terms.merge(observable["subscribers"][["subscriber_id", "promo_end_date"]],
                             on="subscriber_id")
    full_price = full_price[~(full_price["term_start"] < full_price["promo_end_date"])]
    before = full_price[full_price["term_start"] < PRICE_RISE_EFFECTIVE]
    after = full_price[full_price["term_start"] >= PRICE_RISE_EFFECTIVE]
    rise = (after.groupby("plan")["price_paid"].mean() / before.groupby("plan")["price_paid"].mean()) - 1
    return [
        _check("Full-price rise after 1 May (monthly / annual)",
               f"{rise['monthly']:.0%} / {rise['annual']:.0%}", "12%",
               bool(np.allclose(rise, 0.12, atol=0.005))),
    ]


def generator_checks(observable, truth):
    """Run every check.

    Returns (checks, aucs): the checks table (check, value, target, status) and the
    single-input ROC-AUC table used by the signal checks.
    """
    inputs = _renewal_inputs(observable, truth)
    aucs = single_input_aucs(inputs)
    rows = (
        _churn_checks(observable, truth)
        + _offer_checks(truth)
        + _timeline_checks(observable, truth)
        + _engagement_checks(observable, truth)
        + _signal_checks(inputs, aucs)
        + _price_checks(observable)
        + _privacy_checks(observable)
    )
    return pd.DataFrame(rows), aucs


def write_checks_report(checks, path, seed, catalogue_source, aucs=None):
    """Write the checks table (and optionally the single-input AUCs) as Markdown."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_pass = (checks["status"] == "pass").sum()
    n_fail = (checks["status"] == "fail").sum()
    lines = [
        "# Generator checks",
        "",
        "Written by `make data` (`src/churn/generator_checks.py`); do not edit by hand.",
        (
            f"Seed {seed}; content catalogue: {catalogue_source}; "
            f"window {N_MONTHS} months from {WINDOW_START.date()}."
        ),
        "",
        f"**{n_pass} pass, {n_fail} fail**, {len(checks) - n_pass - n_fail} informational.",
        "",
        "| Check | Value | Target | Status |",
        "|---|---|---|---|",
    ]
    for _, row in checks.iterrows():
        lines.append(f"| {row['check']} | {row['value']} | {row['target']} | {row['status']} |")
    if aucs is not None:
        lines += [
            "",
            "## Single-input ROC-AUC (upper bound)",
            "",
            "Each input on its own against lapse, for a sample of renewals from April on.",
            "Engagement is counted up to the day before expiry, closer than Phase 2 features",
            "will be, so these are upper bounds. Direction-free: max(AUC, 1 - AUC).",
            "",
            "| Input | ROC-AUC |",
            "|---|---|",
        ]
        for _, row in aucs.iterrows():
            lines.append(f"| {row['input']} | {row['auc']:.3f} |")
    path.write_text("\n".join(lines) + "\n")
