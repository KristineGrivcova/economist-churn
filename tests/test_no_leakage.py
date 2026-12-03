"""Leakage tests: the snapshot cohort and every feature at snapshot t may depend only on
data dated strictly before t.

Uses a small generated dataset (about 2,000 subscribers). Checks:
  1. truncation: cutting every table to what was known before t changes nothing
     (including terms that only exist because of a renewal dated on/after t);
  2. future injection: adding activity, events, offers and terms dated on/after t
     (including on t itself, and a grace-period renewal) changes nothing;
  3. no label, key, term, audit or ground-truth column is in any feature set, and
     DataSplit.inputs (the only way the pipeline picks inputs) hands a model exactly its
     feature set;
  4. no single feature separates the label too well (AUC > 0.9 suggests a leak).
"""

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from churn.data.content import CONTENT_FEATURES
from churn.data.features import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    build_feature_table,
    contract_features,
    engagement_features,
)
from churn.data.generate import generate_tables, save_tables
from churn.data.loader import DataSplit
from churn.data.snapshots import (
    AUDIT_COLUMNS,
    build_snapshots,
    due_terms,
    flag_notice_period,
    flag_pending_renewal,
)

MAX_SINGLE_FEATURE_AUC = 0.9

SMALL = {"n_initial": 2000, "new_per_month": 60}
CHECK_DATES = [pd.Timestamp("2025-06-01"), pd.Timestamp("2025-09-01")]
FEATURE_TABLES = ["subscribers", "terms", "events", "offers", "engagement_daily"]


@pytest.fixture(scope="module")
def generated():
    """One small dataset shared by all tests: (observable, truth)."""
    observable, truth, _ = generate_tables(seed=3, news_dir=None, **SMALL)
    return observable, truth


@pytest.fixture(scope="module")
def tables(generated):
    """The observable tables that snapshot and feature code read."""
    observable, _ = generated
    return {name: observable[name] for name in FEATURE_TABLES}


@pytest.fixture(scope="module")
def pipeline_table(generated, tmp_path_factory):
    """The full snapshot table, built end to end from the small dataset saved to disk."""
    observable, truth = generated
    data_dir = tmp_path_factory.mktemp("processed")
    save_tables(observable, truth, data_dir)
    snapshots, _ = build_snapshots(data_dir)
    return build_feature_table(snapshots, data_dir)


def _cohort(tables, t):
    """The snapshot rows at t (without the label, which is meant to use the future)."""
    due = due_terms(tables["terms"], t)
    pending = flag_pending_renewal(due, tables["terms"], tables["events"], t)
    notice = flag_notice_period(due, tables["events"], t)
    cohort = due[~pending & ~notice].reset_index(drop=True)
    cohort.insert(1, "snapshot_date", t)
    return cohort


def _features(tables, keys, t):
    """subscriber_id plus FEATURE_COLUMNS for the rows in `keys`."""
    engagement = engagement_features(tables["engagement_daily"], tables["subscribers"], keys, t)
    contract = contract_features(
        tables["subscribers"], tables["terms"], tables["events"], tables["offers"], keys, t
    )
    contract = contract.drop(columns=["subscriber_id", "snapshot_date"])
    combined = pd.concat([engagement, contract], axis=1)
    return combined[["subscriber_id"] + FEATURE_COLUMNS]


def _terms_known_before(terms, events, t):
    """Terms that already existed before t, defined independently of snapshots.py.

    Every renewal moves a subscriber on by one term, so a subscriber with n renewals dated
    before t can be at most n terms past their first listed term. Later terms (including
    ones that start before t but were only renewed on/after t) did not exist yet.
    """
    is_renewal = (events["event_type"] == "renewal") & (events["event_date"] < t)
    renewals_before_t = events[is_renewal].groupby("subscriber_id").size()
    first_term = terms.groupby("subscriber_id")["term_number"].transform("min")
    n_renewals = terms["subscriber_id"].map(renewals_before_t).fillna(0)
    existed = (terms["term_number"] <= first_term + n_renewals) & (terms["term_start"] < t)
    return terms[existed]


def _truncate(tables, t):
    """Keep only what was known before t (subscriber attributes are static)."""
    return {
        "subscribers": tables["subscribers"],
        "terms": _terms_known_before(tables["terms"], tables["events"], t),
        "events": tables["events"][tables["events"]["event_date"] < t],
        "offers": tables["offers"][tables["offers"]["offer_date"] < t],
        "engagement_daily": tables["engagement_daily"][tables["engagement_daily"]["date"] < t],
    }


def _inject_future(tables, t):
    """Add heavy activity, every event type, offers and new terms dated on/after t."""
    offsets = [pd.Timedelta(days=0), pd.Timedelta(days=3)]   # on t itself, and later
    ids = tables["subscribers"]["subscriber_id"]

    template = tables["engagement_daily"].drop_duplicates("subscriber_id")
    extra_days = []
    for offset in offsets:
        rows = template.copy()
        rows["date"] = t + offset
        rows["articles_total"] = rows["articles_total"] + 99
        rows["articles_sport"] = rows["articles_sport"] + 99
        rows["newsletter_opens"] = 1
        rows["podcast_listens"] = 9
        rows["device"] = "app"
        extra_days.append(rows)

    event_types = ["renewal", "cancellation_request", "auto_renew_off", "auto_renew_on"]
    extra_events = [
        pd.DataFrame({"subscriber_id": ids, "event_date": t + offset, "event_type": event_type})
        for offset in offsets
        for event_type in event_types
    ]
    extra_offers = [pd.DataFrame({"subscriber_id": ids, "offer_date": t + offset}) for offset in offsets]

    last_terms = tables["terms"].drop_duplicates("subscriber_id", keep="last").copy()
    last_terms["term_number"] = last_terms["term_number"] + 100
    last_terms["term_start"] = t
    last_terms["term_end"] = t + pd.Timedelta(days=10)   # would be "due" if it counted
    last_terms["price_paid"] = 999.0

    # Grace-period case: subscribers whose last term expired in the 30 days before t get a
    # next term that starts before t (on the old expiry) and is due in (t, t + 30], but
    # whose renewal is dated after t. At t that term did not exist yet.
    terms = tables["terms"]
    latest = terms.drop_duplicates("subscriber_id", keep="last")
    recently_expired = latest[
        (latest["term_end"] < t) & (latest["term_end"] >= t - pd.Timedelta(days=30))
    ].copy()
    grace_terms = recently_expired.copy()
    grace_terms["term_number"] = grace_terms["term_number"] + 1
    grace_terms["term_start"] = recently_expired["term_end"]
    grace_terms["term_end"] = t + pd.Timedelta(days=15)
    grace_renewals = pd.DataFrame({
        "subscriber_id": grace_terms["subscriber_id"],
        "event_date": t + pd.Timedelta(days=5),
        "event_type": "renewal",
    })

    return {
        "subscribers": tables["subscribers"],
        "terms": pd.concat([terms, last_terms, grace_terms], ignore_index=True),
        "events": pd.concat(
            [tables["events"]] + extra_events + [grace_renewals], ignore_index=True
        ),
        "offers": pd.concat([tables["offers"]] + extra_offers, ignore_index=True),
        "engagement_daily": pd.concat([tables["engagement_daily"]] + extra_days, ignore_index=True),
    }


@pytest.mark.parametrize("t", CHECK_DATES)
def test_cohort_and_features_unchanged_when_data_from_t_onwards_is_dropped(tables, t):
    full_cohort = _cohort(tables, t)
    truncated = _truncate(tables, t)
    truncated_cohort = _cohort(truncated, t)
    assert len(full_cohort) > 500
    pd.testing.assert_frame_equal(full_cohort, truncated_cohort)

    full_features = _features(tables, full_cohort, t)
    truncated_features = _features(truncated, full_cohort, t)
    pd.testing.assert_frame_equal(full_features, truncated_features)


@pytest.mark.parametrize("t", CHECK_DATES)
def test_cohort_and_features_unchanged_when_future_data_is_injected(tables, t):
    original_cohort = _cohort(tables, t)
    injected = _inject_future(tables, t)
    pd.testing.assert_frame_equal(original_cohort, _cohort(injected, t))

    original_features = _features(tables, original_cohort, t)
    injected_features = _features(injected, original_cohort, t)
    pd.testing.assert_frame_equal(original_features, injected_features)


def test_feature_columns_exclude_label_keys_audit_and_ground_truth(generated):
    observable, truth = generated
    observable_columns = set()
    for table in observable.values():
        observable_columns |= set(table.columns)
    truth_only_columns = set()
    for table in truth.values():
        truth_only_columns |= set(table.columns) - observable_columns

    not_features = {"label", "subscriber_id", "snapshot_date", "term_number", "term_start", "term_end"}
    forbidden = not_features | set(AUDIT_COLUMNS) | truth_only_columns
    for feature_set in (BASE_FEATURES, CONTENT_FEATURES):   # every feature set in the project
        assert set(feature_set.columns).isdisjoint(forbidden), feature_set.name
        assert not any(column.startswith("latent_") for column in feature_set.columns)
        assert len(feature_set.columns) == len(set(feature_set.columns))


def test_model_inputs_are_exactly_the_feature_set_and_label(pipeline_table):
    split = DataSplit("all", pipeline_table)
    X, y = split.inputs(BASE_FEATURES), split.y
    assert list(X.columns) == FEATURE_COLUMNS
    assert y.name == LABEL_COLUMN
    assert len(X) == len(y) == len(pipeline_table)
    left_out = set(pipeline_table.columns) - set(FEATURE_COLUMNS)
    assert {LABEL_COLUMN, "term_number", "snapshot_date", *AUDIT_COLUMNS} <= left_out


def _single_feature_auc(values, labels):
    """Direction-free ROC-AUC of one feature against the label, ignoring missing values."""
    usable = values.notna()
    auc = roc_auc_score(labels[usable], values[usable])
    return max(auc, 1 - auc)


def test_no_single_feature_separates_the_label_too_well(pipeline_table):
    """A feature with AUC > 0.9 on its own is more likely a leak than a signal."""
    split = DataSplit("all", pipeline_table)
    X, y = split.inputs(BASE_FEATURES), split.y
    assert y.sum() > 100   # enough lapses for a meaningful AUC
    too_good = {}
    for column in FEATURE_COLUMNS:
        values = X[column]
        if column in CATEGORICAL_FEATURES:
            values = values.map(y.groupby(values).mean())   # score each category by its lapse rate
        auc = _single_feature_auc(values, y)
        if auc > MAX_SINGLE_FEATURE_AUC:
            too_good[column] = round(auc, 3)
    assert too_good == {}
