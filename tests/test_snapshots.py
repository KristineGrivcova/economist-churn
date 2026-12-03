"""Tests for the snapshot cohort and the lapse label, on a hand-built toy dataset.

Snapshot t = 2025-06-01, so the expiry window is (2025-06-01, 2025-07-01].
One subscriber per case:
  A  renewed into the current term before t, renews on expiry       -> row, label 0
  B  term expires on t itself                                        -> not due
  C  expires on t + 30, first listed term, never renews              -> row, label 1
  D  expires on t + 31                                               -> not due
  E  current term only exists because of a renewal dated after t     -> excluded (grace)
  F  cancellation request before t                                   -> excluded (notice)
  G  cancellation request on t itself (not before t)                 -> row, label 1
  H  renews late, exactly 30 days after expiry                       -> row, label 0
"""

import pandas as pd
import pytest

from churn.data.snapshots import (
    flag_notice_period,
    flag_pending_renewal,
    label_lapse,
    load_tables,
    snapshot_dates,
    snapshot_rows,
)

T = pd.Timestamp("2025-06-01")


def _terms(rows):
    """Build a terms table from (subscriber_id, term_number, term_start, term_end) tuples."""
    terms = pd.DataFrame(rows, columns=["subscriber_id", "term_number", "term_start", "term_end"])
    terms["term_start"] = pd.to_datetime(terms["term_start"])
    terms["term_end"] = pd.to_datetime(terms["term_end"])
    terms["plan"] = "monthly"
    terms["price_paid"] = 22.0
    return terms


def _events(rows):
    """Build an events table from (subscriber_id, event_date, event_type) tuples."""
    events = pd.DataFrame(rows, columns=["subscriber_id", "event_date", "event_type"])
    events["event_date"] = pd.to_datetime(events["event_date"])
    return events


@pytest.fixture
def toy():
    terms = _terms([
        ("A", 4, "2025-04-10", "2025-05-10"),
        ("A", 5, "2025-05-10", "2025-06-10"),
        ("A", 6, "2025-06-10", "2025-07-10"),
        ("B", 1, "2025-05-01", "2025-06-01"),
        ("C", 1, "2025-04-01", "2025-07-01"),
        ("D", 1, "2025-05-02", "2025-07-02"),
        ("E", 2, "2025-04-20", "2025-05-20"),
        ("E", 3, "2025-05-20", "2025-06-20"),
        ("F", 1, "2025-05-15", "2025-06-15"),
        ("G", 1, "2025-05-15", "2025-06-15"),
        ("H", 1, "2025-05-15", "2025-06-15"),
        ("H", 2, "2025-06-15", "2025-07-15"),
    ])
    events = _events([
        ("A", "2025-05-10", "renewal"),
        ("A", "2025-06-10", "renewal"),
        ("E", "2025-06-03", "renewal"),            # renewal into term 3, after t
        ("F", "2025-05-30", "cancellation_request"),
        ("G", "2025-06-01", "cancellation_request"),
        ("H", "2025-07-15", "renewal"),            # expiry + 30 days
    ])
    return terms, events


def test_snapshot_dates_are_first_of_month_april_to_november():
    dates = snapshot_dates()
    assert dates[0] == pd.Timestamp("2025-04-01")
    assert dates[-1] == pd.Timestamp("2025-11-01")
    assert len(dates) == 8
    assert all(date.day == 1 for date in dates)


def test_snapshot_dates_refuse_labels_not_yet_known():
    with pytest.raises(ValueError):
        snapshot_dates(last=pd.Timestamp("2025-12-01"))


def test_expiry_window_is_open_at_t_and_closed_at_t_plus_30(toy):
    terms, events = toy
    rows, counts = snapshot_rows(terms, events, T)
    assert "B" not in set(rows["subscriber_id"])   # expires on t
    assert "C" in set(rows["subscriber_id"])       # expires on t + 30
    assert "D" not in set(rows["subscriber_id"])   # expires on t + 31
    assert counts["due"] == 6                      # A, C, E, F, G, H


def test_grace_period_term_is_excluded(toy):
    terms, events = toy
    due = terms[terms["subscriber_id"].isin(["A", "E"]) & (terms["term_end"] > T)]
    due = due[due["term_end"] <= T + pd.Timedelta(days=30)].reset_index(drop=True)
    pending = dict(zip(due["subscriber_id"], flag_pending_renewal(due, terms, events, T)))
    assert pending == {"A": False, "E": True}


def test_notice_period_needs_cancellation_strictly_before_t(toy):
    terms, events = toy
    due = terms[terms["subscriber_id"].isin(["F", "G"])].reset_index(drop=True)
    notice = dict(zip(due["subscriber_id"], flag_notice_period(due, events, T)))
    assert notice == {"F": True, "G": False}


def test_cohort_and_labels(toy):
    terms, events = toy
    rows, counts = snapshot_rows(terms, events, T)
    labels = dict(zip(rows["subscriber_id"], rows["label"]))
    assert labels == {"A": 0, "C": 1, "G": 1, "H": 0}
    assert counts["excluded_pending_renewal"] == 1
    assert counts["excluded_notice_period"] == 1
    assert (rows["snapshot_date"] == T).all()


def test_renewal_after_the_30_day_window_counts_as_lapse():
    terms = _terms([("X", 1, "2025-05-15", "2025-06-15")])
    events = _events([("X", "2025-07-16", "renewal")])   # expiry + 31 days, no next term
    assert list(label_lapse(terms, terms, events)) == [1]


def test_label_raises_when_events_and_terms_disagree():
    terms = _terms([("X", 1, "2025-05-15", "2025-06-15")])
    events = _events([("X", "2025-06-15", "renewal")])   # renewal but no next term listed
    with pytest.raises(ValueError):
        label_lapse(terms, terms, events)


@pytest.mark.parametrize("name", ["reads", "ground_truth/renewals", "articles"])
def test_load_tables_refuses_non_observable_tables(tmp_path, name):
    with pytest.raises(ValueError):
        load_tables(tmp_path, [name])
