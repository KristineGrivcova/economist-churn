"""Content layer: the article catalogue that synthetic subscribers read from.

The catalogue comes from the News Category Dataset (CC BY 4.0, see docs/data_sources.md)
when the file is present in the news directory. Otherwise a small synthetic catalogue is
generated, so the pipeline always runs on a fresh clone.

Every article is mapped to one of a few coarse sections. Only these coarse sections are
meant to reach the model; individual headlines are kept for documentation only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

NEWS_FILE_NAME = "News_Category_Dataset_v3.json"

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
            "category": [f"SYNTHETIC_{section.upper()}" for section in sections],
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
