"""Tests for the synthetic data generator and the content layer.

They use a small population (about 3,000 subscribers) so they run in seconds.
"""

import json

import numpy as np
import pandas as pd
import pytest

from churn.data.catalogue import (
    CATALOGUE_COLUMNS,
    CATEGORY_TO_SECTION,
    SECTIONS,
    get_catalogue,
    load_news_catalogue,
)
from churn.data.generate import add_months, generate_tables, monthly_churn, save_tables
from churn.data.generator_checks import generator_checks

SMALL = {"n_initial": 3000, "new_per_month": 90}


@pytest.fixture(scope="module")
def small_data():
    """Generate one small dataset (synthetic catalogue) shared by several tests."""
    return generate_tables(seed=1, news_dir=None, **SMALL)


# ---------------------------------------------------------------------------
# Content layer
# ---------------------------------------------------------------------------
def test_every_category_maps_to_a_known_section():
    assert set(CATEGORY_TO_SECTION.values()) == set(SECTIONS)


def test_fallback_catalogue_when_news_file_missing(tmp_path):
    catalogue, source = get_catalogue(tmp_path, np.random.default_rng(0), n_synthetic=500)
    assert source == "synthetic"
    assert list(catalogue.columns) == CATALOGUE_COLUMNS
    assert set(catalogue["section"]) == set(SECTIONS)


def _write_news_file(path, records):
    """Write records as JSON lines, the format of the News Category Dataset."""
    lines = [json.dumps(record) for record in records]
    path.write_text("\n".join(lines) + "\n")


def test_news_loader_drops_bylines_and_maps_sections(tmp_path):
    record = {
        "link": "https://example.com/a",
        "headline": "A headline",
        "category": "RELIGION",
        "short_description": "Some text",
        "authors": "A Journalist",
        "date": "2020-01-01",
    }
    path = tmp_path / "news.json"
    _write_news_file(path, [record, {**record, "category": "BUSINESS"}])
    catalogue = load_news_catalogue(path)
    assert list(catalogue.columns) == CATALOGUE_COLUMNS
    assert "authors" not in catalogue.columns
    assert list(catalogue["section"]) == ["society", "business"]


def test_news_loader_rejects_unknown_category(tmp_path):
    record = {"headline": "x", "category": "NOT A CATEGORY", "date": "2020-01-01",
              "authors": "", "link": "", "short_description": ""}
    path = tmp_path / "news.json"
    _write_news_file(path, [record])
    with pytest.raises(ValueError, match="without a section mapping"):
        load_news_catalogue(path)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
def test_add_months_clips_to_end_of_month():
    start = pd.Series(pd.to_datetime(["2025-01-31", "2025-01-31", "2024-02-29"]))
    result = add_months(start, np.array([1, 3, 12]))
    assert list(result) == list(pd.to_datetime(["2025-02-28", "2025-04-30", "2025-02-28"]))


def test_same_seed_gives_identical_tables():
    first, _, _ = generate_tables(seed=7, news_dir=None, n_initial=800, new_per_month=20)
    second, _, _ = generate_tables(seed=7, news_dir=None, n_initial=800, new_per_month=20)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_different_seed_gives_different_tables():
    first, _, _ = generate_tables(seed=7, news_dir=None, n_initial=800, new_per_month=20)
    second, _, _ = generate_tables(seed=8, news_dir=None, n_initial=800, new_per_month=20)
    assert not first["terms"].equals(second["terms"])


def test_subscriber_data_does_not_depend_on_the_catalogue(tmp_path):
    """With or without the news file, only article IDs may differ (separate random streams)."""
    one_category_per_section = ["POLITICS", "BUSINESS", "TECH", "COMEDY", "TRAVEL", "CRIME", "SPORTS"]
    records = [
        {"headline": f"h{i}", "category": category, "date": "2020-01-01",
         "authors": "", "link": "", "short_description": ""}
        for i, category in enumerate(one_category_per_section * 3)
    ]
    _write_news_file(tmp_path / "News_Category_Dataset_v3.json", records)

    with_news, _, source = generate_tables(seed=3, news_dir=tmp_path, n_initial=800, new_per_month=20)
    without_news, _, _ = generate_tables(seed=3, news_dir=None, n_initial=800, new_per_month=20)
    assert source == "news_category"
    for name in ["subscribers", "terms", "events", "offers", "engagement_daily"]:
        pd.testing.assert_frame_equal(with_news[name], without_news[name])
    pd.testing.assert_frame_equal(
        with_news["reads"].drop(columns="article_id"),
        without_news["reads"].drop(columns="article_id"),
    )


def test_monthly_churn_in_target_range(small_data):
    observable, truth, _ = small_data
    churn = monthly_churn(observable["subscribers"], truth["renewals"])
    # Wider than the 2.5-3.5% target because the test population is small.
    assert 0.02 <= churn.mean() <= 0.045


def test_latent_values_only_in_ground_truth(small_data):
    observable, truth, _ = small_data
    for table in observable.values():
        assert not [c for c in table.columns if c.startswith("latent_")]
    assert any(c.startswith("latent_") for c in truth["subscribers_latent"].columns)


def test_structural_checks_pass(small_data):
    """Checks that must hold at any population size (timeline, privacy, offer effect)."""
    observable, truth, _ = small_data
    checks, _ = generator_checks(observable, truth)
    must_pass = [
        "Cancellation requests inside the expiring term",
        "Events after a subscriber lapsed",
        "Reading activity on or after lapse",
        "Latent columns in observable tables",
        "Personal or byline columns in observable tables",
        "True relative effect of the offer (ground truth)",
        "Full-price rise after 1 May (monthly / annual)",
    ]
    status = checks.set_index("check")["status"]
    for name in must_pass:
        assert status[name] == "pass", name


def test_save_tables_keeps_ground_truth_in_its_own_folder(small_data, tmp_path):
    observable, truth, _ = small_data
    save_tables(observable, truth, tmp_path)
    assert (tmp_path / "subscribers.parquet").exists()
    assert (tmp_path / "ground_truth" / "renewals.parquet").exists()
    assert not (tmp_path / "renewals.parquet").exists()
