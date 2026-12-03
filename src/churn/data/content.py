"""Phase 6 content features: each subscriber's reading profile from headline embeddings.

Offline comparison only (decision log: "Phase 6 privacy"): these columns are never part of
FEATURE_COLUMNS, never used by the recommended model and never shown as an individual's
reasons. Like every other feature, they use only reads dated strictly before snapshot_date.

Steps (ContentFeatures):
1. For each (subscriber, snapshot) row, average the headline vectors of the articles read
   in [snapshot_date - 90 days, snapshot_date). No reads in the window -> missing values.
2. Compress the 384 averaged numbers to 16 with PCA: `fit` sees only the training rows,
   `transform` applies the fitted PCA to any rows.

Opt-in: only ChurnDataLoader.load(steps=[ContentFeatures(config)]) adds these columns.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

from churn.config import LOOKBACK_DAYS, SEED, PipelineConfig
from churn.data.catalogue import article_embeddings
from churn.data.features import BASE_FEATURES, FeatureSet

CONTENT_COMPONENTS = 16   # decision log: "Phase 6 PCA size: 16"


def content_column_names(n_components=CONTENT_COMPONENTS):
    """Column names content_pc_01, content_pc_02, ... for the PCA components."""
    return [f"content_pc_{i:02d}" for i in range(1, n_components + 1)]


CONTENT_COLUMNS = content_column_names()
# The Phase 6 comparison model's inputs: the 34 base features, then the 16 content columns.
CONTENT_FEATURES = FeatureSet("base+content", (*BASE_FEATURES.columns, *CONTENT_COLUMNS))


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


class ContentFeatures:
    """A fitted feature step: reading profiles from headline embeddings, then PCA.

    The loader calls fit(train_rows) with the training rows only, then transform(table) on
    every row, so the PCA can never see later rows (leakage review S2). Needs the real News
    Category catalogue (stops otherwise).
    """

    def __init__(self, config: PipelineConfig | None = None, n_components: int = CONTENT_COMPONENTS):
        self.config = config or PipelineConfig()
        self.n_components = n_components
        self.pca: PCA | None = None
        self.n_reads: np.ndarray | None = None
        self._article_ids = self._vectors = self._reads = None

    def _profiles(self, rows: pd.DataFrame) -> tuple:
        """Reading profiles (and read counts) for the given (subscriber_id, snapshot_date) rows."""
        if self._vectors is None:   # load the catalogue vectors and the reads once
            articles = pd.read_parquet(self.config.processed_dir / "articles.parquet")
            self._article_ids, self._vectors = article_embeddings(articles, self.config.content_cache_dir)
            self._reads = pd.read_parquet(self.config.processed_dir / "reads.parquet")
        return reading_profiles(self._reads, self._article_ids, self._vectors,
                                rows[["subscriber_id", "snapshot_date"]])

    def fit(self, train_rows: pd.DataFrame) -> "ContentFeatures":
        """Fit the PCA on the training rows' reading profiles (rows without reads left out)."""
        if len(train_rows) == 0:
            raise ValueError("ContentFeatures.fit needs training rows; got none")
        profiles, _ = self._profiles(train_rows)
        self.pca = fit_content_pca(profiles, self.n_components, seed=self.config.seed)
        return self

    def transform(self, table: pd.DataFrame) -> pd.DataFrame:
        """The table plus the content columns (missing where there were no reads)."""
        if self.pca is None:
            raise ValueError("ContentFeatures.transform called before fit")
        profiles, self.n_reads = self._profiles(table)
        return pd.concat([table, content_components(self.pca, profiles, index=table.index)], axis=1)
