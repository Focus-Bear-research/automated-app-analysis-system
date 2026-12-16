"""Download each app's store screenshots, so the labelling steps can look at them.

    python -m scrapers.screenshots

Listings describe an app in the developer's words; the screenshots show the
block page, the settings and the statistics themselves. The images are saved
small (the model reads text on them fine at this size) under
data/cache/screenshots/<app>/, and data/curated/screenshots.csv records how
many each app has. Apps already downloaded are skipped; pass --refresh to
fetch them again.
"""
from __future__ import annotations

import argparse
import io
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd
from google_play_scraper import app as fetch_play_app
from google_play_scraper.exceptions import GooglePlayScraperException
from PIL import Image, UnidentifiedImageError

from scrapers.pricing import (
    APP_STORE_ID_PREFIX,
    APPS_CSV,
    BROWSER_HEADERS,
    CURATED_DIR,
    OWN_APPS_CSV,
    PLAY_ID_PREFIX,
    REQUEST_TIMEOUT_SECONDS,
    STOREFRONT,
)

SCREENSHOT_DIR = Path("data/cache/screenshots")
SCREENSHOTS_CSV = CURATED_DIR / "screenshots.csv"
SCREENSHOT_COLUMNS = ["app_key", "screenshot_count", "error"]

CHROME_ID_PREFIX = "cws:"
APP_STORE_LOOKUP_URL = "https://itunes.apple.com/lookup"
CHROME_STORE_PAGE_URL = "https://chromewebstore.google.com/detail/{extension_id}?hl=en"
# The Chrome Web Store page carries each gallery image as a data attribute; the size suffix asks for a readable width.
CHROME_MEDIA_PATTERN = re.compile(r'data-media-url="(https://lh3\.googleusercontent\.com/[^"]+)"')
CHROME_SIZE_SUFFIX = "=s1280"

# The first screenshots carry the main features; more adds cost and little evidence.
MAX_SCREENSHOTS_PER_APP = 5
MAX_IMAGE_SIDE_PIXELS = 1000
JPEG_QUALITY = 80
IMAGE_SUFFIX = ".jpg"
NO_SCREENSHOTS_MARKER = "none"
MAX_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 3.0
MAX_WORKERS = 6
UNSAFE_PATH_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]")


def app_directory(app_key: str, screenshot_dir: Path = SCREENSHOT_DIR) -> Path:
    return screenshot_dir / UNSAFE_PATH_CHARACTERS.sub("_", app_key)


def saved_screenshots(app_key: str, screenshot_dir: Path = SCREENSHOT_DIR) -> list[Path]:
    """The app's downloaded screenshots in store order; empty when it has none or was never fetched."""
    return sorted(app_directory(app_key, screenshot_dir).glob(f"*{IMAGE_SUFFIX}"))


def play_screenshot_urls(package_id: str) -> list[str]:
    return list(fetch_play_app(package_id, lang="en", country=STOREFRONT).get("screenshots") or [])


def app_store_screenshot_urls(app_id: str) -> list[str]:
    response = httpx.get(APP_STORE_LOOKUP_URL, params={"id": app_id, "country": STOREFRONT}, headers=BROWSER_HEADERS,
                         timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        return []
    # iPad-only apps list their screenshots under the iPad key.
    return list(results[0].get("screenshotUrls") or results[0].get("ipadScreenshotUrls") or [])


def parse_chrome_store_page(html: str) -> list[str]:
    unique_urls = dict.fromkeys(CHROME_MEDIA_PATTERN.findall(html))
    return [f"{url}{CHROME_SIZE_SUFFIX}" for url in unique_urls]


def chrome_screenshot_urls(extension_id: str) -> list[str]:
    response = httpx.get(CHROME_STORE_PAGE_URL.format(extension_id=extension_id), headers=BROWSER_HEADERS,
                         follow_redirects=True, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return parse_chrome_store_page(response.text)


URL_FETCHER_BY_PREFIX: dict[str, Callable[[str], list[str]]] = {
    PLAY_ID_PREFIX: play_screenshot_urls,
    APP_STORE_ID_PREFIX: app_store_screenshot_urls,
    CHROME_ID_PREFIX: chrome_screenshot_urls,
}


def screenshot_urls(app_key: str) -> list[str]:
    """
    Raises:
        ValueError: the app key belongs to no known store.
    """
    for prefix, fetch in URL_FETCHER_BY_PREFIX.items():
        if app_key.startswith(prefix):
            return fetch(app_key.removeprefix(prefix))[:MAX_SCREENSHOTS_PER_APP]
    raise ValueError(f"no screenshot source for {app_key}")


def shrink_to_jpeg(image_bytes: bytes) -> bytes:
    """
    Raises:
        UnidentifiedImageError: the bytes are not an image (an error page, a video poster).
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE_PIXELS, MAX_IMAGE_SIDE_PIXELS))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def download_screenshots(app_key: str, screenshot_dir: Path) -> int:
    """Save the app's screenshots and return how many were saved."""
    directory = app_directory(app_key, screenshot_dir)
    directory.mkdir(parents=True, exist_ok=True)
    saved = 0
    for position, url in enumerate(screenshot_urls(app_key)):
        response = httpx.get(url, headers=BROWSER_HEADERS, follow_redirects=True, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        try:
            (directory / f"{position}{IMAGE_SUFFIX}").write_bytes(shrink_to_jpeg(response.content))
        except UnidentifiedImageError:
            continue
        saved += 1
    if saved == 0:
        (directory / NO_SCREENSHOTS_MARKER).touch()
    return saved


def is_already_fetched(app_key: str, screenshot_dir: Path) -> bool:
    return bool(saved_screenshots(app_key, screenshot_dir)) or (app_directory(app_key, screenshot_dir) / NO_SCREENSHOTS_MARKER).exists()


def screenshot_row(app_key: str, screenshot_dir: Path, refresh: bool) -> dict[str, object]:
    """One index row. A failed fetch keeps whatever an earlier run saved and records the error."""
    if is_already_fetched(app_key, screenshot_dir) and not refresh:
        return {"app_key": app_key, "screenshot_count": len(saved_screenshots(app_key, screenshot_dir)), "error": ""}
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return {"app_key": app_key, "screenshot_count": download_screenshots(app_key, screenshot_dir), "error": ""}
        except (httpx.HTTPError, GooglePlayScraperException, ValueError) as failure:
            error = f"{type(failure).__name__}: {failure}"[:200]
            time.sleep(RETRY_PAUSE_SECONDS * (attempt + 1))
    return {"app_key": app_key, "screenshot_count": len(saved_screenshots(app_key, screenshot_dir)), "error": error}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apps", type=Path, nargs="+", default=[APPS_CSV, OWN_APPS_CSV])
    parser.add_argument("--dir", type=Path, default=SCREENSHOT_DIR)
    parser.add_argument("--out", type=Path, default=SCREENSHOTS_CSV)
    parser.add_argument("--refresh", action="store_true", help="download again even when an app already has screenshots")
    args = parser.parse_args()
    app_keys = pd.concat([pd.read_csv(path, usecols=["app_key"]) for path in args.apps if path.exists()])["app_key"].drop_duplicates()
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        rows = list(pool.map(lambda app_key: screenshot_row(app_key, args.dir, args.refresh), app_keys))
    index = pd.DataFrame(rows, columns=SCREENSHOT_COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(args.out, index=False)
    with_screenshots = int((index["screenshot_count"] > 0).sum())
    failed = int((index["error"] != "").sum())
    print(f"[screenshots] {with_screenshots} of {len(index)} apps have screenshots -> {args.dir} ({failed} could not be fetched)")


if __name__ == "__main__":
    main()
