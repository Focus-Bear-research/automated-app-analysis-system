"""Check which apps from the Lyngs et al. (2019) study are still in their store.

Each store signals a removed listing differently, so one rule per store:

- Google Play answers 404 for a removed app.
- The App Store website redirects removed apps to a generic page, so we ask
  the iTunes lookup API instead; it returns zero results for a removed app.
- The Chrome Web Store answers 200 for every id, but redirects a removed
  extension to a placeholder page whose URL slug is "empty-title".

A request that fails for a transient reason (rate limit, server error, network)
is recorded as "Unknown", never as "Defunct".

    .venv/bin/python scripts/survivorship_scraper.py
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "data" / "curated" / "historical_apps.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "curated" / "survivorship_results.csv"

STATUS_OPERATIONAL = "Operational"
STATUS_DEFUNCT = "Defunct"
STATUS_UNKNOWN = "Unknown"

STORE_GOOGLE_PLAY = "Google Play"
STORE_APP_STORE = "Apple App Store"
STORE_CHROME_WEB_STORE = "Chrome Web Store"

COLUMN_STORE = "store"
COLUMN_URL = "url"
COLUMN_STATUS = "Status"
COLUMN_STATUS_REASON = "status_reason"
COLUMN_CHECKED_AT = "status_checked_at"

ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"
ITUNES_ID_PATTERN = re.compile(r"/id(\d+)")
ITUNES_COUNTRY_PATTERN = re.compile(r"itunes\.apple\.com/([a-z]{2})/")
DEFAULT_ITUNES_COUNTRY = "us"
CHROME_REMOVED_SLUG = "/detail/empty-title/"

HTTP_OK = 200
HTTP_NOT_FOUND = 404
REQUEST_TIMEOUT_SECONDS = 15.0
MAX_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 5.0
PAUSE_BETWEEN_APPS_SECONDS = 0.3
PROGRESS_EVERY = 25
BROWSER_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36"


@dataclass(frozen=True)
class SurvivalCheck:
    status: str
    reason: str


def unknown(reason: str) -> SurvivalCheck:
    return SurvivalCheck(STATUS_UNKNOWN, reason)


def check_google_play(client: httpx.Client, url: str) -> SurvivalCheck:
    response = client.get(url)
    if response.status_code == HTTP_OK:
        return SurvivalCheck(STATUS_OPERATIONAL, "listing page loads")
    if response.status_code == HTTP_NOT_FOUND:
        return SurvivalCheck(STATUS_DEFUNCT, "listing page is 404")
    return unknown(f"HTTP {response.status_code}")


def check_app_store(client: httpx.Client, url: str) -> SurvivalCheck:
    app_id = ITUNES_ID_PATTERN.search(url)
    if app_id is None:
        return unknown("no app id in URL")
    country = ITUNES_COUNTRY_PATTERN.search(url)
    response = client.get(ITUNES_LOOKUP_URL, params={
        "id": app_id.group(1),
        "country": country.group(1) if country else DEFAULT_ITUNES_COUNTRY,
    })
    if response.status_code != HTTP_OK:
        return unknown(f"lookup HTTP {response.status_code}")
    if response.json().get("resultCount", 0) > 0:
        return SurvivalCheck(STATUS_OPERATIONAL, "iTunes lookup finds the app")
    return SurvivalCheck(STATUS_DEFUNCT, "iTunes lookup returns no results")


def check_chrome_web_store(client: httpx.Client, url: str) -> SurvivalCheck:
    response = client.get(url)
    if response.status_code == HTTP_NOT_FOUND:
        return SurvivalCheck(STATUS_DEFUNCT, "listing page is 404")
    if response.status_code != HTTP_OK:
        return unknown(f"HTTP {response.status_code}")
    if CHROME_REMOVED_SLUG in str(response.url):
        return SurvivalCheck(STATUS_DEFUNCT, "redirects to the removed-item placeholder")
    return SurvivalCheck(STATUS_OPERATIONAL, "listing page loads")


STORE_CHECKERS: dict[str, Callable[[httpx.Client, str], SurvivalCheck]] = {
    STORE_GOOGLE_PLAY: check_google_play,
    STORE_APP_STORE: check_app_store,
    STORE_CHROME_WEB_STORE: check_chrome_web_store,
}


def check_app(client: httpx.Client, store: str, url: object,
              retry_wait_seconds: float = RETRY_WAIT_SECONDS) -> SurvivalCheck:
    if not isinstance(url, str) or not url.startswith("http"):
        return unknown("no URL")
    checker = STORE_CHECKERS.get(store)
    if checker is None:
        return unknown(f"no rule for store {store!r}")

    result = unknown("not attempted")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = checker(client, url)
        except httpx.HTTPError as error:
            result = unknown(type(error).__name__)
        if result.status != STATUS_UNKNOWN:
            return result
        if attempt < MAX_ATTEMPTS:
            time.sleep(retry_wait_seconds * attempt)
    return result


def run_survivorship_check() -> pd.DataFrame:
    apps = pd.read_csv(INPUT_CSV)
    checked_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    checks = []
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True,
                      headers={"User-Agent": BROWSER_USER_AGENT}) as client:
        for position, (store, url) in enumerate(zip(apps[COLUMN_STORE], apps[COLUMN_URL], strict=True), start=1):
            checks.append(check_app(client, store, url))
            if position % PROGRESS_EVERY == 0:
                print(f"  checked {position}/{len(apps)}", flush=True)
            time.sleep(PAUSE_BETWEEN_APPS_SECONDS)

    apps[COLUMN_STATUS] = [check.status for check in checks]
    apps[COLUMN_STATUS_REASON] = [check.reason for check in checks]
    apps[COLUMN_CHECKED_AT] = checked_at
    apps.to_csv(OUTPUT_CSV, index=False)
    return apps


def main() -> None:
    apps = run_survivorship_check()
    print(pd.crosstab(apps[COLUMN_STORE], apps[COLUMN_STATUS]))
    print(f"Saved: {OUTPUT_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
