"""Fetch Focus Bear's own store listings so it can be labelled like the competitors.

Focus Bear is kept in its own file, not in apps_all_clean.csv: every market
share in the analysis is "share of competitors", and our own app is the thing
being compared with them.

    python scripts/build_own_app_listings.py

Writes data/curated/own_apps.csv with the columns the labelling steps read.
"""
from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
from google_play_scraper import app as fetch_play_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OWN_APPS_CSV = PROJECT_ROOT / "data" / "curated" / "own_apps.csv"

PLAY_PACKAGE_ID = "com.focusbear"
APP_STORE_ID = "1673296334"
WEBSITE_URL = "https://www.focusbear.io"
STORE_COUNTRY = "au"
ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"
REQUEST_TIMEOUT_SECONDS = 30.0
OWN_APP_COLUMNS = ["app_key", "store", "title", "developer", "category", "rating_avg", "rating_count", "description",
                   "website_url", "store_url"]


def play_listing() -> dict[str, object]:
    listing = fetch_play_app(PLAY_PACKAGE_ID, lang="en", country=STORE_COUNTRY)
    return {"app_key": f"play:{PLAY_PACKAGE_ID}", "store": "playstore", "title": listing["title"],
            "developer": listing["developer"], "category": listing["genre"], "rating_avg": listing["score"],
            "rating_count": listing["ratings"], "description": f"{listing['summary']} {listing['description']}",
            "website_url": WEBSITE_URL, "store_url": listing["url"]}


def app_store_listing() -> dict[str, object]:
    response = httpx.get(ITUNES_LOOKUP_URL, params={"id": APP_STORE_ID, "country": STORE_COUNTRY}, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    listing = response.json()["results"][0]
    return {"app_key": f"ios:id{APP_STORE_ID}", "store": "appstore", "title": listing["trackName"],
            "developer": listing["artistName"], "category": listing["primaryGenreName"],
            "rating_avg": listing.get("averageUserRating"), "rating_count": listing.get("userRatingCount"),
            "description": listing["description"], "website_url": WEBSITE_URL, "store_url": listing["trackViewUrl"]}


def main() -> None:
    own_apps = pd.DataFrame([play_listing(), app_store_listing()], columns=OWN_APP_COLUMNS)
    OWN_APPS_CSV.parent.mkdir(parents=True, exist_ok=True)
    own_apps.to_csv(OWN_APPS_CSV, index=False)
    print(f"[own-apps] {len(own_apps)} listings -> {OWN_APPS_CSV}")


if __name__ == "__main__":
    main()
