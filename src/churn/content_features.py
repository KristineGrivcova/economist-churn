"""Phase 6 content features: each subscriber's reading profile from headline embeddings.

Offline comparison only (decision log: "Phase 6 privacy"): these columns are never part of
FEATURE_COLUMNS, never used by the recommended model and never shown as an individual's
reasons. Like every other feature, they use only reads dated strictly before snapshot_date.

Steps:
1. For each (subscriber, snapshot) row, average the headline vectors of the articles read
   in [snapshot_date - 90 days, snapshot_date). No reads in the window -> missing values.
2. Compress the 384 averaged numbers to 16 with PCA fitted on training rows only.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

from churn.features import LOOKBACK_DAYS
from churn.model import SEED

CONTENT_COMPONENTS = 16   # decision log: "Phase 6 PCA size: 16"


def content_column_names(n_components=CONTENT_COMPONENTS):
    """Column names content_pc_01, content_pc_02, ... for the PCA components."""
    return [f"content_pc_{i:02d}" for i in range(1, n_components + 1)]


CONTENT_COLUMNS = content_column_names()


def _positions(article_ids, wanted):
    """Row position in the embedding matrix of each wanted article id (-1 if unknown)."""
    lookup = pd.Series(np.arange(len(article_ids)), index=article_ids)
    return lookup.reindex(wanted).fillna(-1).astype(int).to_numpy()


def reading_profiles(reads, article_ids, vectors, keys, lookback_days=LOOKBACK_DAYS):
    """Average headline vector of each row's reads in [t - lookback_days, t).

    `reads` has subscriber_id, date, article_id; `keys` has subscriber_id, snapshot_date
    (one row per snapshot row). Returns (profiles, n_reads): a float array with one row per
    key (NaN where there were no reads) and the number of reads behind each row.
    """
    profiles = np.full((len(keys), vectors.shape[1]), np.nan, dtype=np.float32)
    n_reads = np.zeros(len(keys), dtype=int)

    for t in keys["snapshot_date"].unique():
        rows = np.flatnonzero(keys["snapshot_date"].to_numpy() == t)
        start = t - pd.Timedelta(days=lookback_days)
        in_window = reads[(reads["date"] >= start) & (reads["date"] < t)]

        # Which snapshot row (within this date) each read belongs to; drop other subscribers.
        row_of_subscriber = pd.Series(np.arange(len(rows)), index=keys["subscriber_id"].to_numpy()[rows])
        read_row = row_of_subscriber.reindex(in_window["subscriber_id"]).to_numpy()
        read_article = _positions(article_ids, in_window["article_id"].to_numpy())
        keep = ~np.isnan(read_row) & (read_article >= 0)
        read_row = read_row[keep].astype(int)
        read_article = read_article[keep]

        # Count matrix (rows x articles) times the vectors = sum of vectors per row.
        counts = sparse.csr_matrix(
            (np.ones(len(read_row), dtype=np.float32), (read_row, read_article)),
            shape=(len(rows), len(article_ids)),
        )
        totals = np.asarray(counts @ vectors)
        row_reads = np.asarray(counts.sum(axis=1)).ravel().astype(int)

        has_reads = row_reads > 0
        profiles[rows[has_reads]] = totals[has_reads] / row_reads[has_reads, None]
        n_reads[rows] = row_reads

    return profiles, n_reads


def fit_content_pca(train_profiles, n_components=CONTENT_COMPONENTS, seed=SEED):
    """PCA fitted on training rows only (rows without reads are left out of the fit)."""
    has_reads = ~np.isnan(train_profiles).any(axis=1)
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(train_profiles[has_reads])
    return pca


def content_components(pca, profiles, index=None):
    """The PCA components (16 by default) for each row; rows without reads stay missing."""
    components = np.full((len(profiles), pca.n_components_), np.nan)
    has_reads = ~np.isnan(profiles).any(axis=1)
    components[has_reads] = pca.transform(profiles[has_reads])
    return pd.DataFrame(components, columns=content_column_names(pca.n_components_), index=index)
