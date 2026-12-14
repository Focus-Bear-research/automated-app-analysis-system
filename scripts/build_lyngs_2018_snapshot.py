"""Recover what each Lyngs et al. (2019) app looked like in its store in August 2018.

The study's authors published their raw store scrapes on OSF (osf.io/zyj4h).
This script downloads them, matches each of the 380 coded apps by store id,
and saves one row per app with its 2018 rating, rating count, user count and
description. That gives the survivorship analysis a "before" measurement and
gives feature validation the listing text the study's coders actually saw.

    .venv/bin/python scripts/build_lyngs_2018_snapshot.py
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_APPS_CSV = PROJECT_ROOT / "data" / "curated" / "historical_apps.csv"
SNAPSHOT_CSV = PROJECT_ROOT / "data" / "curated" / "lyngs_2018_store_snapshot.csv"
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "cache" / "lyngs_osf"

OSF_DOWNLOAD_URL = "https://osf.io/download/{file_id}/"
DOWNLOAD_TIMEOUT_SECONDS = 120.0

STORE_GOOGLE_PLAY = "Google Play"
STORE_APP_STORE = "Apple App Store"
STORE_CHROME_WEB_STORE = "Chrome Web Store"

# OSF file ids of the raw scrapes, US storefront first: where an app appears in
# both, the first file listed wins.
OSF_SCRAPES: dict[str, dict[str, str]] = {
    STORE_GOOGLE_PLAY: {"google_play_us.json": "94yhp", "google_play_uk.json": "5c332d118047080018f6c30f"},
    STORE_APP_STORE: {"app_store_us.json": "t2rb4", "app_store_uk.json": "m2zhr"},
    STORE_CHROME_WEB_STORE: {"chrome_us.json": "5c332d06e8da0e001851a520", "chrome_uk.json": "5c332d037cf3f50018b2f784"},
}

STORE_ID_PATTERNS: dict[str, re.Pattern[str]] = {
    STORE_GOOGLE_PLAY: re.compile(r"[?&]id=([\w.]+)"),
    STORE_APP_STORE: re.compile(r"/id(\d+)"),
    STORE_CHROME_WEB_STORE: re.compile(r"/([a-p]{32})(?:[/?]|$)"),
}

NON_DIGITS = re.compile(r"[^\d]")
MILLISECONDS_PER_SECOND = 1000
DATE_FORMAT = "%Y-%m-%d"
PLAY_RELEASED_FORMAT = "%b %d, %Y"
CHROME_UPDATED_FORMAT = "%B %d, %Y"

SNAPSHOT_COLUMNS = ["url", "store", "store_id", "developer_2018", "rating_2018", "rating_count_2018", "users_2018", "is_free_2018",
                    "released", "last_updated_2018", "description_2018"]


def to_number(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def to_count(value: object) -> int | None:
    digits = NON_DIGITS.sub("", str(value)) if value is not None else ""
    return int(digits) if digits else None


def reformat_date(value: object, source_format: str) -> str | None:
    try:
        return datetime.strptime(str(value), source_format).strftime(DATE_FORMAT)
    except ValueError:
        return None


def play_rows(scrape: list[dict]) -> Iterator[dict[str, object]]:
    for search in scrape:
        for app in search["results"]:
            updated_ms = to_number(app.get("updated"))
            yield {
                "store_id": app["appId"],
                "developer_2018": app.get("developer"),
                "rating_2018": to_number(app.get("score")),
                "rating_count_2018": to_count(app.get("ratings")),
                "users_2018": to_count(app.get("minInstalls")),
                "is_free_2018": app.get("free"),
                "released": reformat_date(app.get("released"), PLAY_RELEASED_FORMAT),
                "last_updated_2018": (datetime.fromtimestamp(updated_ms / MILLISECONDS_PER_SECOND, UTC)
                                      .strftime(DATE_FORMAT) if updated_ms else None),
                "description_2018": " ".join(filter(None, [app.get("summary"), app.get("description")])),
            }


def app_store_rows(scrape: list[dict]) -> Iterator[dict[str, object]]:
    """The App Store never published user counts, so `users_2018` stays empty."""
    for search in scrape:
        for app in search["results"]:
            yield {
                "store_id": str(app["id"]),
                "developer_2018": app.get("developer"),
                "rating_2018": to_number(app.get("score")),
                "rating_count_2018": to_count(app.get("reviews")),
                "users_2018": None,
                "is_free_2018": app.get("free"),
                "released": str(app.get("released") or "")[:len("2018-01-01")] or None,
                "last_updated_2018": str(app.get("updated") or "")[:len("2018-01-01")] or None,
                "description_2018": app.get("description"),
            }


def chrome_rows(scrape: list[dict]) -> Iterator[dict[str, object]]:
    for extension in scrape:
        store_id = STORE_ID_PATTERNS[STORE_CHROME_WEB_STORE].search(extension["searchData"].get("storeURL", ""))
        if store_id is None:
            continue
        header, overview = extension["scrapedData"]["header"], extension["scrapedData"]["overview"]
        yield {
            "store_id": store_id.group(1),
            "developer_2018": extension["searchData"].get("author"),
            "rating_2018": to_number(header.get("rating")),
            "rating_count_2018": to_count(header.get("ratingCount")),
            "users_2018": to_count(header.get("userCount")),
            "is_free_2018": None,
            "released": None,
            "last_updated_2018": reformat_date(overview.get("lastUpdatedDate"), CHROME_UPDATED_FORMAT),
            "description_2018": " ".join(filter(None, [overview.get("summary"), overview.get("description")])),
        }


STORE_PARSERS: dict[str, Callable[[list[dict]], Iterator[dict[str, object]]]] = {
    STORE_GOOGLE_PLAY: play_rows,
    STORE_APP_STORE: app_store_rows,
    STORE_CHROME_WEB_STORE: chrome_rows,
}


def download(file_name: str, file_id: str) -> Path:
    path = DOWNLOAD_DIR / file_name
    if not path.exists():
        DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        response = httpx.get(OSF_DOWNLOAD_URL.format(file_id=file_id), follow_redirects=True,
                             timeout=DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def scraped_apps() -> pd.DataFrame:
    """Every app in the 2018 scrapes, one row per store and store id."""
    rows = [
        {"store": store, **row}
        for store, files in OSF_SCRAPES.items()
        for file_name, file_id in files.items()
        for row in STORE_PARSERS[store](json.loads(download(file_name, file_id).read_text()))
    ]
    scraped = pd.DataFrame(rows).drop_duplicates(["store", "store_id"])
    # A zero rating with no ratings behind it means "not rated yet", not "rated zero".
    unrated = scraped["rating_count_2018"].fillna(0) == 0
    scraped.loc[unrated, "rating_2018"] = None
    return scraped


def store_id(store: str, url: object) -> str | None:
    pattern = STORE_ID_PATTERNS.get(store)
    match = pattern.search(url) if pattern is not None and isinstance(url, str) else None
    return match.group(1) if match else None


def build_snapshot(historical_apps: pd.DataFrame) -> pd.DataFrame:
    apps = historical_apps[["url", "store"]].copy()
    apps["store_id"] = [store_id(store, url) for store, url in zip(apps["store"], apps["url"], strict=True)]
    return apps.merge(scraped_apps(), on=["store", "store_id"], how="left")[SNAPSHOT_COLUMNS]


def main() -> None:
    snapshot = build_snapshot(pd.read_csv(HISTORICAL_APPS_CSV))
    snapshot.to_csv(SNAPSHOT_CSV, index=False)
    matched = snapshot.groupby("store")[["description_2018", "rating_2018", "users_2018"]].count()
    print(matched.assign(apps=snapshot.groupby("store").size()).to_string())
    print(f"Saved: {SNAPSHOT_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
