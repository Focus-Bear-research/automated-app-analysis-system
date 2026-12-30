"""Where the dashboard's data lives, and cached loaders for it.

Pages never compute from raw reviews: `etl/build_dashboard_tables.py` turns the
~930k-review corpus into the small tables read here, so the dashboard starts
instantly and works from a clone without Git LFS.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
DASHBOARD_DIR = PROJECT_ROOT / "data" / "dashboard"
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"

APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
COMPETITOR_APPS_CSV = CURATED_DIR / "competitor_apps.csv"
APP_TAXONOMY_CSV = CURATED_DIR / "app_taxonomy.csv"
COMPLAINTS_BY_APP_CSV = CURATED_DIR / "competitor_complaints_summary.csv"
COMPLAINTS_MARKET_CSV = CURATED_DIR / "competitor_complaints_market.csv"
SURVIVORSHIP_CSV = CURATED_DIR / "survivorship_results.csv"
LYNGS_2018_SNAPSHOT_CSV = CURATED_DIR / "lyngs_2018_store_snapshot.csv"

CORPUS_SUMMARY_JSON = DASHBOARD_DIR / "corpus_summary.json"
APP_REVIEW_STATS_CSV = DASHBOARD_DIR / "app_review_stats.csv"
RATING_DISTRIBUTION_CSV = DASHBOARD_DIR / "rating_distribution.csv"
MONTHLY_RATINGS_CSV = DASHBOARD_DIR / "monthly_ratings.csv"
ND_REVIEWS_CSV = DASHBOARD_DIR / "nd_reviews.csv.gz"
ND_RATING_COMPARISON_CSV = DASHBOARD_DIR / "nd_rating_comparison.csv"
ND_DISTINCTIVE_TERMS_CSV = DASHBOARD_DIR / "nd_distinctive_terms.csv"
ND_COMPLAINT_THEMES_CSV = DASHBOARD_DIR / "nd_complaint_themes.csv"
PRAISED_FEATURES_CSV = DASHBOARD_DIR / "praised_features.csv"

REBUILD_COMMAND = "python -m etl.build_dashboard_tables"


@st.cache_data(show_spinner=False)
def _read_csv(path: Path, modified_at: float) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def _read_json(path: Path, modified_at: float) -> dict:
    return json.loads(path.read_text())


def load_csv(path: Path) -> pd.DataFrame:
    # The file's modification time is part of the cache key, so a rebuilt
    # table shows up without restarting the dashboard.
    return _read_csv(path, path.stat().st_mtime)


def load_json(path: Path) -> dict:
    return _read_json(path, path.stat().st_mtime)


def require(path: Path, how_to_create: str = REBUILD_COMMAND) -> None:
    """Stop the page with a plain instruction when its input has not been built yet."""
    if path.exists():
        return
    st.warning(f"`{path.relative_to(PROJECT_ROOT)}` hasn't been built yet. Run `{how_to_create}`.")
    st.stop()


STATUS_CHECKED_AT_COLUMN = "status_checked_at"
DATE_LENGTH = len("2026-01-01")
STORE_DISPLAY_NAMES = {"playstore": "Google Play", "appstore": "App Store", "chromews": "Chrome Web Store"}


def reviews_as_of(summary: dict) -> str:
    """Newest review per store: one overall date hid Google Play stopping two months before the App Store."""
    by_store = summary.get("last_review_date_by_store")
    if not by_store:
        return f"Reviews up to {summary['last_review_date']}"
    dates = ", ".join(f"{STORE_DISPLAY_NAMES.get(store.lower(), store)} {date}"
                      for store, date in sorted(by_store.items()))
    return f"Reviews up to {dates}"


def data_as_of() -> str:
    """When the data behind the dashboard was last gathered, for the sidebar."""
    parts = []
    if CORPUS_SUMMARY_JSON.exists():
        parts.append(reviews_as_of(load_json(CORPUS_SUMMARY_JSON)))
    if SURVIVORSHIP_CSV.exists():
        checked = load_csv(SURVIVORSHIP_CSV).get(STATUS_CHECKED_AT_COLUMN)
        if checked is not None and checked.notna().any():
            parts.append(f"store listings checked {str(checked.dropna().max())[:DATE_LENGTH]}")
    return "Data as of: " + "; ".join(parts) if parts else "Data not built yet"
