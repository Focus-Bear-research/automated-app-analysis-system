"""Names and helpers shared by every scraper and by the review corpus loader."""
from __future__ import annotations

import logging
import re
import sys
from typing import Final

STORE_PLAY: Final = "PlayStore"
STORE_IOS: Final = "AppStore"
STORE_CWS: Final = "ChromeWS"

APP_KEY_PREFIX_PLAY: Final = "play"
APP_KEY_PREFIX_IOS: Final = "ios"
APP_KEY_PREFIX_CWS: Final = "cws"
APP_KEY_SEPARATOR: Final = ":"
IOS_ID_PREFIX: Final = "id"

# The two sort orders of Apple's review feed, as they appear in its URL and in
# the `sort` column. Each has its own cap, so together they reach more reviews.
# The scraper writes the column and the corpus loader reads it, so both use this name.
COL_SORT: Final = "sort"
SORT_MOST_RECENT: Final = "mostrecent"
SORT_MOST_HELPFUL: Final = "mosthelpful"

STORE_BY_APP_KEY_PREFIX: Final[dict[str, str]] = {
    APP_KEY_PREFIX_PLAY: STORE_PLAY,
    APP_KEY_PREFIX_IOS: STORE_IOS,
    "appstore": STORE_IOS,
    APP_KEY_PREFIX_CWS: STORE_CWS,
    "chrome": STORE_CWS,
}

_DIGITS_RX = re.compile(r"(\d+)")


def setup_logger(name: str = "scraper") -> logging.Logger:
    logger = logging.getLogger(name)
    # Re-running in the same interpreter (notebooks, tests) must not stack handlers.
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def norm_ios_id(raw_id: str) -> str:
    """Return the numeric App Store id from 'id123', '123' or a store URL."""
    match = _DIGITS_RX.search(str(raw_id))
    return match.group(1) if match else str(raw_id)


def compute_app_key(store: str, platform_id: str) -> str:
    """Build the join key used across every curated CSV.

    Convention (matches apps_all_clean.csv and ios_reviews.csv.gz):
    'play:<package>', 'ios:id<digits>', 'cws:<extension id>'.
    """
    store_name = (store or "").strip().lower()
    platform_id = str(platform_id).strip()
    if store_name.startswith("play"):
        return f"{APP_KEY_PREFIX_PLAY}{APP_KEY_SEPARATOR}{platform_id}"
    if store_name.startswith(("appstore", "ios")):
        return f"{APP_KEY_PREFIX_IOS}{APP_KEY_SEPARATOR}{IOS_ID_PREFIX}{norm_ios_id(platform_id)}"
    if store_name.startswith("chrome"):
        return f"{APP_KEY_PREFIX_CWS}{APP_KEY_SEPARATOR}{platform_id}"
    return f"{store_name}{APP_KEY_SEPARATOR}{platform_id}"
