"""Replace the wrong Google Play categories in the committed app lists.

The Play listing scraper used to read the first category link on the page,
which is the site navigation's "Kids", so nearly every Play app was recorded
as a Kids app. This asks Google Play for each app's real genre and rewrites
the category column in place. One request per Play app.

    .venv/bin/python scripts/repair_play_categories.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from google_play_scraper import app as fetch_play_app
from google_play_scraper.exceptions import GooglePlayScraperException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
APP_LIST_CSVS = [CURATED_DIR / "apps_all_clean.csv"]

PLAY_STORE = "playstore"
PLAY_APP_KEY_PREFIX = "play:"
LISTING_LANGUAGE = "en"
LISTING_COUNTRY = "us"
PAUSE_BETWEEN_APPS_SECONDS = 0.2
PROGRESS_EVERY = 50


def play_packages(app_lists: list[pd.DataFrame]) -> list[str]:
    app_keys: set[str] = set()
    for apps in app_lists:
        is_play = apps["store"].str.lower() == PLAY_STORE
        app_keys.update(apps.loc[is_play, "app_key"].dropna())
    return sorted(key.removeprefix(PLAY_APP_KEY_PREFIX) for key in app_keys)


def fetch_genres(packages: list[str]) -> dict[str, str]:
    """app_key -> genre for every package Google Play still lists."""
    genres: dict[str, str] = {}
    for position, package in enumerate(packages, start=1):
        try:
            listing = fetch_play_app(package, lang=LISTING_LANGUAGE, country=LISTING_COUNTRY)
        except GooglePlayScraperException:
            # A delisted app keeps whatever category it had; nothing better is available.
            continue
        if listing.get("genre"):
            genres[PLAY_APP_KEY_PREFIX + package] = listing["genre"]
        if position % PROGRESS_EVERY == 0:
            print(f"  looked up {position}/{len(packages)}", flush=True)
        time.sleep(PAUSE_BETWEEN_APPS_SECONDS)
    return genres


def apply_genres(apps: pd.DataFrame, genres: dict[str, str]) -> int:
    """Overwrite `category` where a genre was found; returns how many rows changed."""
    new_category = apps["app_key"].map(genres)
    is_changed = new_category.notna() & (new_category != apps["category"])
    apps.loc[is_changed, "category"] = new_category[is_changed]
    return int(is_changed.sum())


def main() -> None:
    app_lists = [pd.read_csv(path) for path in APP_LIST_CSVS]
    genres = fetch_genres(play_packages(app_lists))
    for path, apps in zip(APP_LIST_CSVS, app_lists, strict=True):
        changed = apply_genres(apps, genres)
        apps.to_csv(path, index=False)
        print(f"{path.name}: {changed} categories corrected")


if __name__ == "__main__":
    main()
