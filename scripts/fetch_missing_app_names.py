"""Look up store names for reviewed apps that the app lists don't cover.

Reviews were scraped for more apps than ended up in apps_all_clean.csv, so
their rows only carry a package id. This asks each store for the title and
saves them to data/curated/app_names_extra.csv. One request per app.

    .venv/bin/python scripts/fetch_missing_app_names.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
import pandas as pd
from google_play_scraper import app as fetch_play_app
from google_play_scraper.exceptions import GooglePlayScraperException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from etl.app_names import APP_NAME_CSVS, EXTRA_APP_NAMES_CSV, load_app_names  # noqa: E402

APP_REVIEW_STATS_CSV = PROJECT_ROOT / "data" / "dashboard" / "app_review_stats.csv"

PLAY_APP_KEY_PREFIX = "play:"
IOS_APP_KEY_PREFIX = "ios:id"
ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"
LISTING_LANGUAGE = "en"
LISTING_COUNTRY = "us"
REQUEST_TIMEOUT_SECONDS = 15.0
PAUSE_BETWEEN_APPS_SECONDS = 0.2


def play_title(package: str) -> str | None:
    try:
        return fetch_play_app(package, lang=LISTING_LANGUAGE, country=LISTING_COUNTRY).get("title")
    except GooglePlayScraperException:
        return None


def ios_title(client: httpx.Client, app_id: str) -> str | None:
    response = client.get(ITUNES_LOOKUP_URL, params={"id": app_id, "country": LISTING_COUNTRY})
    results = response.json().get("results", []) if response.is_success else []
    return results[0].get("trackName") if results else None


def fetch_title(client: httpx.Client, app_key: str) -> str | None:
    if app_key.startswith(PLAY_APP_KEY_PREFIX):
        return play_title(app_key.removeprefix(PLAY_APP_KEY_PREFIX))
    if app_key.startswith(IOS_APP_KEY_PREFIX):
        return ios_title(client, app_key.removeprefix(IOS_APP_KEY_PREFIX))
    return None


def main() -> None:
    known_names = load_app_names(APP_NAME_CSVS)
    reviewed_app_keys = pd.read_csv(APP_REVIEW_STATS_CSV, usecols=["app_key"])["app_key"]
    unnamed = sorted(set(reviewed_app_keys) - set(known_names))
    print(f"{len(unnamed)} reviewed apps have no name yet.")

    rows = []
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        for app_key in unnamed:
            title = fetch_title(client, app_key)
            if title:
                rows.append({"app_key": app_key, "title": title})
            time.sleep(PAUSE_BETWEEN_APPS_SECONDS)

    found = pd.DataFrame(rows, columns=["app_key", "title"])
    if EXTRA_APP_NAMES_CSV.exists():
        found = pd.concat([pd.read_csv(EXTRA_APP_NAMES_CSV), found]).drop_duplicates("app_key", keep="last")
    found.sort_values("app_key").to_csv(EXTRA_APP_NAMES_CSV, index=False)
    print(f"Found {len(rows)} names (delisted apps have none). Saved: {EXTRA_APP_NAMES_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
