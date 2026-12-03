"""Content layer: the article catalogue that synthetic subscribers read from.

The catalogue comes from the News Category Dataset (CC BY 4.0, see docs/data_sources.md)
when the file is present in the news directory. Otherwise a small synthetic catalogue is
generated, so the pipeline always runs on a fresh clone.

Every article is mapped to one of a few coarse sections. Only these coarse sections are
meant to reach the model; individual headlines are kept for documentation only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from churn.config import add_config_arguments, config_from_args

NEWS_FILE_NAME = "News_Category_Dataset_v3.json"
SYNTHETIC_PREFIX = "SYNTHETIC_"   # category prefix of the placeholder catalogue

SECTIONS = [
    "world_politics",
    "business",
    "science_tech",
    "culture",
    "lifestyle",
    "society",
    "sport",
]

# Map every News Category label to one coarse section.
# Identity and religion categories are folded into the broad "society" section, so no
# section on its own points to a reader's religion, ethnicity or sexuality.
CATEGORY_TO_SECTION = {
    # world_politics
    "POLITICS": "world_politics",
    "WORLD NEWS": "world_politics",
    "THE WORLDPOST": "world_politics",
    "WORLDPOST": "world_politics",
    "U.S. NEWS": "world_politics",
    # business
    "BUSINESS": "business",
    "MONEY": "business",
    # science_tech
    "SCIENCE": "science_tech",
    "TECH": "science_tech",
    "GREEN": "science_tech",
    "ENVIRONMENT": "science_tech",
    # culture
    "ENTERTAINMENT": "culture",
    "COMEDY": "culture",
    "ARTS": "culture",
    "ARTS & CULTURE": "culture",
    "CULTURE & ARTS": "culture",
    "MEDIA": "culture",
    # lifestyle
    "WELLNESS": "lifestyle",
    "HEALTHY LIVING": "lifestyle",
    "TRAVEL": "lifestyle",
    "STYLE & BEAUTY": "lifestyle",
    "STYLE": "lifestyle",
    "FOOD & DRINK": "lifestyle",
    "TASTE": "lifestyle",
    "HOME & LIVING": "lifestyle",
    "PARENTING": "lifestyle",
    "PARENTS": "lifestyle",
    "WEDDINGS": "lifestyle",
    "DIVORCE": "lifestyle",
    "FIFTY": "lifestyle",
    # society (includes identity and religion categories)
    "QUEER VOICES": "society",
    "BLACK VOICES": "society",
    "LATINO VOICES": "society",
    "RELIGION": "society",
    "WOMEN": "society",
    "IMPACT": "society",
    "CRIME": "society",
    "WEIRD NEWS": "society",
    "GOOD NEWS": "society",
    "EDUCATION": "society",
    "COLLEGE": "society",
    # sport
    "SPORTS": "sport",
}

CATALOGUE_COLUMNS = ["article_id", "headline", "category", "section", "original_date"]


def load_news_catalogue(path):
    """Load the News Category Dataset and map each article to a coarse section.

    Keeps only headline, category and date. The authors, link and short_description
    fields are dropped straight after loading (authors are journalists' names).
    Raises ValueError if a category has no section mapping, so a new or misspelt
    category is never silently dropped.
    """
    raw = pd.read_json(path, lines=True)
    articles = raw[["headline", "category", "date"]].copy()
    del raw

    articles["section"] = articles["category"].map(CATEGORY_TO_SECTION)
    unmapped = articles.loc[articles["section"].isna(), "category"].unique()
    if len(unmapped) > 0:
        raise ValueError(f"Categories without a section mapping: {sorted(unmapped)}")

    articles = articles.rename(columns={"date": "original_date"})
    articles = articles.reset_index(drop=True)
    articles["article_id"] = articles.index
    return articles[CATALOGUE_COLUMNS]


def synthetic_catalogue(n, rng):
    """Generate a placeholder catalogue with the same columns as the real one.

    Sections are drawn with equal probability and headlines are plain placeholders.
    original_date is empty because these articles have no real publication date.
    """
    sections = rng.choice(SECTIONS, size=n)
    articles = pd.DataFrame(
        {
            "article_id": np.arange(n),
            "headline": [f"Synthetic {section} story {i}" for i, section in enumerate(sections)],
            "category": [f"{SYNTHETIC_PREFIX}{section.upper()}" for section in sections],
            "section": sections,
            "original_date": pd.NaT,
        }
    )
    return articles[CATALOGUE_COLUMNS]


def get_catalogue(news_dir, rng, n_synthetic=5000):
    """Return the real catalogue if the news file exists, otherwise a synthetic one.

    Prints which source was used, so every pipeline run says where its content came from.
    Returns (catalogue, source) where source is "news_category" or "synthetic".
    """
    news_path = Path(news_dir) / NEWS_FILE_NAME if news_dir else None
    if news_path is not None and news_path.exists():
        catalogue = load_news_catalogue(news_path)
        source = "news_category"
    else:
        catalogue = synthetic_catalogue(n_synthetic, rng)
        source = "synthetic"
    print(f"Content catalogue: {source} ({len(catalogue):,} articles)")
    return catalogue, source


# ---------------------------------------------------------------------------
# Phase 6: headline embeddings (offline comparison only; decision log: "Phase 6 privacy")
# ---------------------------------------------------------------------------
# Pinned model and revision, so the vectors can't change if the model is updated online.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # Apache-2.0
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_BATCH = 256
EMBEDDING_SEED = 42


def check_real_catalogue(articles):
    """Stop if the catalogue is the synthetic placeholder (decision log: "make content
    without the news file: stop"). Placeholder headlines give meaningless embeddings."""
    if articles["category"].str.startswith(SYNTHETIC_PREFIX).any():
        raise SystemExit(
            "The content comparison needs the real News Category Dataset: place "
            f"{NEWS_FILE_NAME} in data/raw/news/ (see docs/data_sources.md), then run make data."
        )


def headlines_fingerprint(headlines):
    """Short fingerprint of the headline list plus the model, to check a saved cache."""
    digest = hashlib.sha256()
    digest.update(f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}\n".encode())
    for headline in headlines:
        digest.update(headline.encode())
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def embed_headlines(headlines, batch_size=EMBEDDING_BATCH):
    """384 numbers per headline from all-MiniLM-L6-v2, each vector scaled to length 1.

    Runs on the CPU with a fixed seed. sentence-transformers is imported here, so the
    rest of the pipeline (make all) does not need it (requirements-content.txt).
    """
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(EMBEDDING_SEED)
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")
    vectors = model.encode(list(headlines), batch_size=batch_size, show_progress_bar=False,
                           convert_to_numpy=True)
    return vectors.astype(np.float32)


def article_embeddings(articles, cache_dir):
    """Embedding for every catalogue article, computed once and cached in `cache_dir`.

    Headlines are the only text embedded (descriptions and authors were never loaded).
    The cache is reused only if its fingerprint matches these headlines and this model.
    Returns (article_ids, vectors) with vectors[i] belonging to article_ids[i].
    """
    check_real_catalogue(articles)
    cache_dir = Path(cache_dir)
    vectors_path = cache_dir / "headline_embeddings.npy"
    ids_path = cache_dir / "headline_article_ids.npy"
    info_path = cache_dir / "headline_embeddings.json"
    headlines = articles["headline"].fillna("").astype(str).tolist()
    fingerprint = headlines_fingerprint(headlines)

    if info_path.exists() and json.loads(info_path.read_text()).get("fingerprint") == fingerprint:
        print(f"Headline embeddings: cached ({len(headlines):,} articles)")
        return np.load(ids_path), np.load(vectors_path)

    print(f"Headline embeddings: computing for {len(headlines):,} articles (a few minutes)")
    vectors = embed_headlines(headlines)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors)
    np.save(ids_path, articles["article_id"].to_numpy())
    info_path.write_text(json.dumps({
        "model": EMBEDDING_MODEL,
        "revision": EMBEDDING_REVISION,
        "articles": len(headlines),
        "dimensions": int(vectors.shape[1]),
        "fingerprint": fingerprint,
    }, indent=2))
    return articles["article_id"].to_numpy(), vectors


def main():
    """`make content`, first step: build the headline-embedding cache on its own.

    Runs in its own process so torch never shares a process with LightGBM: on macOS the
    two load different copies of the OpenMP threading library, and encoding then crashes.
    The comparison step afterwards only reads the cache.
    """
    parser = add_config_arguments(argparse.ArgumentParser(description="Embed the catalogue headlines."))
    config = config_from_args(parser.parse_args())
    articles = pd.read_parquet(config.processed_dir / "articles.parquet")
    article_embeddings(articles, config.content_cache_dir)


if __name__ == "__main__":
    main()
