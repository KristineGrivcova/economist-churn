"""Monthly snapshots of renewal-due subscribers, with the lapse-at-renewal label.

One row per (subscriber_id, snapshot_date). A subscriber is in the snapshot at date t if
  * their current term is running at t and expires in (t, t + 30 days],
  * that term already existed at t (it is not waiting on a renewal dated on/after t), and
  * they have not filed a cancellation request for that term before t (notice period).
Subscribers who already lapsed have no running term, so they never appear.

Label = 1 if there is no `renewal` event within 30 days after the term's expiry, else 0.
It is fully known at t + 60 days.

Reads only the observable tables. Never data/processed/ground_truth/ and never
reads.parquet (finer than section level).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_SNAPSHOT = pd.Timestamp("2025-04-01")  # after 90 days of history
LAST_SNAPSHOT = pd.Timestamp("2025-11-01")   # its labels are known by DATA_END
DATA_START = pd.Timestamp("2025-01-01")      # first day of observed data
DATA_END = pd.Timestamp("2025-12-31")        # last day of observed data
HORIZON_DAYS = 30          # the term must expire in (t, t + 30 days]
RENEWAL_WINDOW_DAYS = 30   # lapse = no renewal within 30 days after expiry

# The only tables snapshot and feature code may read.
OBSERVABLE_TABLES = {"subscribers", "terms", "events", "offers", "engagement_daily"}

# Columns kept for fairness audits only; never model features.
AUDIT_COLUMNS = ["country", "age_band"]


def snapshot_dates(first=FIRST_SNAPSHOT, last=LAST_SNAPSHOT):
    """Return the 1st of each month from `first` to `last`, inclusive.

    Raises if any snapshot's label would not be fully known by DATA_END.
    """
    dates = pd.date_range(first, last, freq="MS")
    label_known = dates + pd.Timedelta(days=HORIZON_DAYS + RENEWAL_WINDOW_DAYS)
    if (label_known > DATA_END).any():
        raise ValueError(f"Labels for some snapshots are not known by {DATA_END.date()}")
    return list(dates)


def load_tables(data_dir, names):
    """Read the named observable tables from data_dir into a dict of DataFrames."""
    tables = {}
    for name in names:
        if name not in OBSERVABLE_TABLES:
            raise ValueError(f"'{name}' is not an observable table; snapshot code may not read it")
        tables[name] = pd.read_parquet(Path(data_dir) / f"{name}.parquet")
    return tables


def due_terms(terms, t):
    """Terms running at t whose expiry falls in (t, t + HORIZON_DAYS]."""
    horizon_end = t + pd.Timedelta(days=HORIZON_DAYS)
    is_due = (
        (terms["term_start"] < t)
        & (terms["term_end"] > t)
        & (terms["term_end"] <= horizon_end)
    )
    return terms[is_due].reset_index(drop=True)


def _has_event_in_term_before(due, events, event_type, t):
    """For each due term: is there an `event_type` event dated in [term_start, t)?"""
    of_type = events.loc[events["event_type"] == event_type, ["subscriber_id", "event_date"]]
    rows = due[["subscriber_id", "term_start"]].copy()
    rows["row"] = np.arange(len(due))
    pairs = rows.merge(of_type, on="subscriber_id")
    inside = (pairs["event_date"] >= pairs["term_start"]) & (pairs["event_date"] < t)
    rows_with_event = pairs.loc[inside, "row"].unique()
    return np.isin(np.arange(len(due)), rows_with_event)


def flag_pending_renewal(due, terms, events, t):
    """True where the term did not yet exist at t (subscriber still in grace period).

    A term existed at t if it is the subscriber's first listed term (term 1, or the term
    running on 1 Jan 2025 for the initial base), or if a renewal dated in [term_start, t)
    started it. Otherwise the previous term has expired, the manual renewal is still
    pending at t, and the term is only in our data because they renewed later.
    Keeping such rows would make the cohort depend on the future.
    """
    first_term = terms.groupby("subscriber_id")["term_number"].min()
    is_first_term = due["term_number"].to_numpy() == due["subscriber_id"].map(first_term).to_numpy()
    renewed_before_t = _has_event_in_term_before(due, events, "renewal", t)
    return ~(is_first_term | renewed_before_t)


def flag_notice_period(due, events, t):
    """True where a cancellation request for the current term is dated before t."""
    return _has_event_in_term_before(due, events, "cancellation_request", t)


def label_lapse(cohort, terms, events):
    """Return 1 if no renewal event falls in [term_end, term_end + 30 days], else 0.

    Cross-check: a renewal must coincide with the next term being listed in `terms`.
    Raises if the two disagree for any row.
    """
    renewals = events.loc[events["event_type"] == "renewal", ["subscriber_id", "event_date"]]
    rows = cohort[["subscriber_id", "term_number", "term_end"]].copy()
    rows["row"] = np.arange(len(cohort))
    pairs = rows.merge(renewals, on="subscriber_id")
    window_end = pairs["term_end"] + pd.Timedelta(days=RENEWAL_WINDOW_DAYS)
    inside = (pairs["event_date"] >= pairs["term_end"]) & (pairs["event_date"] <= window_end)
    renewed = np.isin(rows["row"], pairs.loc[inside, "row"].unique())

    next_terms = terms[["subscriber_id", "term_number"]].copy()
    next_terms["term_number"] = next_terms["term_number"] - 1
    checked = rows.merge(next_terms, on=["subscriber_id", "term_number"], how="left", indicator=True)
    has_next_term = (checked["_merge"] == "both").to_numpy()
    mismatches = int((renewed != has_next_term).sum())
    if mismatches > 0:
        raise ValueError(f"Renewal events and next terms disagree for {mismatches} rows")

    return (~renewed).astype(int)


def snapshot_rows(terms, events, t):
    """Build the cohort and labels for one snapshot date.

    Returns (rows, counts): rows has one row per eligible subscriber, counts is a dict
    with the number of due terms, exclusions, rows and lapse rate for this date.
    """
    due = due_terms(terms, t)
    pending = flag_pending_renewal(due, terms, events, t)
    notice = flag_notice_period(due, events, t)

    cohort = due[~pending & ~notice].reset_index(drop=True)
    cohort["label"] = label_lapse(cohort, terms, events)
    cohort.insert(1, "snapshot_date", t)

    counts = {
        "snapshot_date": t.date(),
        "due": len(due),
        "excluded_pending_renewal": int(pending.sum()),
        "excluded_notice_period": int((notice & ~pending).sum()),
        "rows": len(cohort),
        "lapse_rate": round(cohort["label"].mean(), 4),
    }
    return cohort, counts


def build_snapshots(data_dir):
    """Build all snapshot rows with labels and audit columns.

    Returns (snapshots, counts): snapshots has one row per (subscriber_id, snapshot_date);
    counts has one row per snapshot date.
    """
    tables = load_tables(data_dir, ["subscribers", "terms", "events"])
    terms, events = tables["terms"], tables["events"]

    all_rows, all_counts = [], []
    for t in snapshot_dates():
        rows, counts = snapshot_rows(terms, events, t)
        all_rows.append(rows)
        all_counts.append(counts)

    snapshots = pd.concat(all_rows, ignore_index=True)
    snapshots = snapshots.drop(columns=["price_paid"])  # price features are built in features.py
    audit = tables["subscribers"][["subscriber_id"] + AUDIT_COLUMNS]
    snapshots = snapshots.merge(audit, on="subscriber_id", how="left")

    if snapshots.duplicated(["subscriber_id", "snapshot_date"]).any():
        raise ValueError("Duplicate (subscriber_id, snapshot_date) rows")
    return snapshots, pd.DataFrame(all_counts)


def main():
    """Command-line entry point used by `make snapshots`: snapshot rows plus features."""
    from churn.features import FEATURE_COLUMNS, build_feature_table

    parser = argparse.ArgumentParser(description="Build monthly snapshots with features.")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="data/snapshots")
    args = parser.parse_args()

    snapshots, counts = build_snapshots(args.data)
    table = build_feature_table(snapshots, args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "snapshots.parquet", index=False)

    print(counts.to_string(index=False))
    print(f"Wrote {len(table):,} rows, {len(FEATURE_COLUMNS)} features, "
          f"to {out_dir / 'snapshots.parquet'}")


if __name__ == "__main__":
    main()
