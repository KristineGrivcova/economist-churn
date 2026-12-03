"""Tests for the Phase 6 headline embeddings (no torch needed: the model is replaced)."""

import numpy as np
import pandas as pd
import pytest

from churn import content
from churn.content_compare import (
    ADOPTION_RULE,
    CONTENT_INPUTS,
    apply_rule,
    check_rule,
    content_inputs,
    explained_by_shares,
    paired_comparison,
    write_rule,
)
from churn.content_features import (
    CONTENT_COLUMNS,
    content_components,
    fit_content_pca,
    reading_profiles,
)
from churn.features import FEATURE_COLUMNS


def _articles(categories=("POLITICS", "SPORTS", "TECH")):
    return pd.DataFrame({
        "article_id": [0, 1, 2],
        "headline": ["Vote count begins", "Team wins final", None],
        "category": list(categories),
    })


def _fake_embed(headlines):
    """Stand-in for the model: 2 numbers per headline, from its length."""
    return np.array([[len(h), 1.0] for h in headlines], dtype=np.float32)


def test_placeholder_catalogue_stops_with_message():
    articles = _articles(categories=("SYNTHETIC_SPORT", "SYNTHETIC_BUSINESS", "SYNTHETIC_SPORT"))
    with pytest.raises(SystemExit, match="News Category Dataset"):
        content.check_real_catalogue(articles)


def test_fingerprint_changes_with_headlines():
    first = content.headlines_fingerprint(["a", "b"])
    assert first == content.headlines_fingerprint(["a", "b"])
    assert first != content.headlines_fingerprint(["a", "c"])
    assert first != content.headlines_fingerprint(["ab"])


def test_article_embeddings_computes_once_then_uses_cache(tmp_path, monkeypatch):
    calls = []

    def counting_embed(headlines):
        calls.append(len(headlines))
        return _fake_embed(headlines)

    monkeypatch.setattr(content, "embed_headlines", counting_embed)
    ids, vectors = content.article_embeddings(_articles(), tmp_path)
    assert ids.tolist() == [0, 1, 2]
    assert vectors.shape == (3, 2)
    assert vectors[2, 0] == 0.0   # a missing headline is embedded as empty text

    _, vectors_again = content.article_embeddings(_articles(), tmp_path)
    assert calls == [3]           # second call read the cache
    assert (vectors_again == vectors).all()


def test_article_embeddings_recompute_when_headlines_change(tmp_path, monkeypatch):
    calls = []

    def counting_embed(headlines):
        calls.append(len(headlines))
        return _fake_embed(headlines)

    monkeypatch.setattr(content, "embed_headlines", counting_embed)
    content.article_embeddings(_articles(), tmp_path)
    changed = _articles()
    changed.loc[0, "headline"] = "A different headline"
    content.article_embeddings(changed, tmp_path)
    assert calls == [3, 3]


# ---------------------------------------------------------------------------
# Reading profiles and PCA (content_features.py)
# ---------------------------------------------------------------------------
T = pd.Timestamp("2025-06-01")
ARTICLE_IDS = np.array([10, 20, 30])
VECTORS = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]], dtype=np.float32)


def _reads(rows):
    return pd.DataFrame(rows, columns=["subscriber_id", "date", "article_id"]).assign(
        date=lambda d: pd.to_datetime(d["date"]))


def test_profile_uses_only_reads_strictly_before_snapshot_within_90_days():
    reads = _reads([
        ("A", T - pd.Timedelta(days=1), 10),    # inside
        ("A", T - pd.Timedelta(days=90), 20),   # first day of the window: inside
        ("A", T, 30),                           # on the snapshot date: excluded
        ("A", T - pd.Timedelta(days=91), 30),   # before the window: excluded
        ("A", T + pd.Timedelta(days=5), 30),    # after the snapshot: excluded
    ])
    keys = pd.DataFrame({"subscriber_id": ["A"], "snapshot_date": [T]})
    profiles, n_reads = reading_profiles(reads, ARTICLE_IDS, VECTORS, keys)
    assert n_reads.tolist() == [2]
    assert profiles[0].tolist() == [0.5, 0.5]   # average of articles 10 and 20 only


def test_profile_keeps_subscribers_and_snapshots_apart():
    t2 = T + pd.Timedelta(days=30)
    reads = _reads([
        ("A", T - pd.Timedelta(days=1), 10),
        ("B", T - pd.Timedelta(days=1), 30),
        ("A", t2 - pd.Timedelta(days=1), 20),
    ])
    keys = pd.DataFrame({"subscriber_id": ["A", "B", "A", "C"], "snapshot_date": [T, T, t2, T]})
    profiles, n_reads = reading_profiles(reads, ARTICLE_IDS, VECTORS, keys)
    assert n_reads.tolist() == [1, 1, 2, 0]
    assert profiles[0].tolist() == [1.0, 0.0]
    assert profiles[1].tolist() == [5.0, 5.0]
    assert profiles[2].tolist() == [0.5, 0.5]    # A at t2 also sees the read before T
    assert np.isnan(profiles[3]).all()           # C read nothing: missing, not zero


def test_pca_is_fitted_on_training_rows_only_and_keeps_missing_rows():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(50, 4)).astype(np.float32)
    train[0] = np.nan                            # a training row without reads is skipped
    pca = fit_content_pca(train, n_components=2)
    other = rng.normal(size=(5, 4)).astype(np.float32)
    other[1] = np.nan
    components = content_components(pca, other)
    assert components.shape == (5, 2)
    assert list(components.columns) == ["content_pc_01", "content_pc_02"]
    assert components.iloc[1].isna().all()
    assert components.drop(index=1).notna().all().all()
    # Refitting on the same training rows gives the same components (fixed seed).
    again = content_components(fit_content_pca(train, n_components=2), other)
    assert np.allclose(components.fillna(0), again.fillna(0))


def test_content_columns_never_join_the_main_features():
    assert len(CONTENT_COLUMNS) == 16
    assert not set(CONTENT_COLUMNS) & set(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# Content model inputs (content_compare.py)
# ---------------------------------------------------------------------------
def test_content_inputs_are_main_features_plus_content_columns_only():
    columns = ["label", "country", "age_band", *CONTENT_COLUMNS, *reversed(FEATURE_COLUMNS)]
    part = pd.DataFrame([[0] * len(columns)], columns=columns)
    X, y = content_inputs(part)
    assert list(X.columns) == FEATURE_COLUMNS + CONTENT_COLUMNS == CONTENT_INPUTS
    assert "country" not in X.columns and "label" not in X.columns
    assert y.tolist() == [0]


def test_content_inputs_refuse_missing_content_columns():
    part = pd.DataFrame([[0] * (len(FEATURE_COLUMNS) + 1)], columns=[*FEATURE_COLUMNS, "label"])
    with pytest.raises(KeyError):
        content_inputs(part)


# ---------------------------------------------------------------------------
# Adoption rule and paired comparison (content_compare.py)
# ---------------------------------------------------------------------------
def _comparison(difference, low, high):
    return pd.DataFrame([{"comparison": "lightgbm_content - lightgbm", "metric": "pr_auc",
                          "difference": difference, "ci_low": low, "ci_high": high}])


def test_rule_needs_gain_range_and_privacy():
    passes_numbers = apply_rule(_comparison(0.02, 0.005, 0.03))
    assert passes_numbers["gain_at_least_min"] and passes_numbers["range_excludes_zero_and_positive"]
    assert passes_numbers["adopt"] is False          # privacy review fails by decision
    with_privacy = apply_rule(_comparison(0.02, 0.005, 0.03), {**ADOPTION_RULE, "privacy_review_passes": True})
    assert with_privacy["adopt"] is True
    assert apply_rule(_comparison(0.005, 0.001, 0.01), {**ADOPTION_RULE, "privacy_review_passes": True})["adopt"] is False
    assert apply_rule(_comparison(0.02, -0.001, 0.04), {**ADOPTION_RULE, "privacy_review_passes": True})["adopt"] is False


def _predictions(scores, labels=(0, 1, 0, 1), column="score_lightgbm_content", copies=10):
    """The 4-row pattern repeated for `copies` x 4 subscribers (enough lapses per bootstrap draw)."""
    n = 4 * copies
    return pd.DataFrame({
        "subscriber_id": [f"S{i:03d}" for i in range(n)],
        "snapshot_date": pd.to_datetime(["2025-10-01"] * n),
        "label": list(labels) * copies,
        column: [score + i * 1e-6 for i in range(copies) for score in scores],
    })


def test_check_rule_refuses_missing_file_and_changed_model(tmp_path):
    path = tmp_path / "rule.json"
    validation = _predictions([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(SystemExit, match="missing"):
        check_rule(validation, path)
    write_rule(validation, path)
    assert check_rule(validation, path)["rule"] == ADOPTION_RULE
    first_written = path.read_text()
    write_rule(validation, path)                  # same rule and model: file left as it is
    assert path.read_text() == first_written
    with pytest.raises(SystemExit, match="changed"):
        check_rule(_predictions([0.1, 0.9, 0.2, 0.7]), path)


def test_paired_comparison_uses_the_same_rows_and_refuses_mismatches():
    content_preds = _predictions([0.1, 0.9, 0.2, 0.8])
    phase4 = _predictions([0.9, 0.1, 0.8, 0.2], column="score_lightgbm")
    metrics, comparison = paired_comparison(content_preds, phase4)
    assert [m["model"] for m in metrics] == ["lightgbm_content", "lightgbm"]
    pr_auc = comparison.set_index("metric").loc["pr_auc", "difference"]
    assert abs(pr_auc - (metrics[0]["pr_auc"] - metrics[1]["pr_auc"])) < 1e-12
    with pytest.raises(ValueError, match="different rows"):
        paired_comparison(content_preds, phase4.iloc[:-1])
    with pytest.raises(ValueError, match="Labels differ"):
        paired_comparison(content_preds, _predictions([0.9, 0.1, 0.8, 0.2], labels=(1, 1, 0, 1),
                                                      column="score_lightgbm"))


def test_explained_by_shares_separates_repeated_and_new_information():
    rng = np.random.default_rng(1)
    shares = pd.DataFrame(rng.uniform(size=(200, 2)), columns=["share_a_90d", "share_b_90d"])
    table = shares.assign(
        content_pc_01=2 * shares["share_a_90d"] - shares["share_b_90d"],   # only repeats shares
        content_pc_02=rng.normal(size=200),                                # unrelated to shares
    )
    result = explained_by_shares(table, components=["content_pc_01", "content_pc_02"],
                                 shares=["share_a_90d", "share_b_90d"]).set_index("component")
    assert result.loc["content_pc_01", "r2_from_shares"] > 0.999
    assert result.loc["content_pc_02", "r2_from_shares"] < 0.05
