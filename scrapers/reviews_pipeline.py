"""Scrape Google Play and App Store reviews into one CSV.

    python -m scrapers.reviews_pipeline all --in data/curated/apps_clean.csv

Each review is written exactly once: a run appends only rows it has not
written before, and a re-run without --overwrite first reads the existing CSV
so it resumes instead of duplicating. Fetches that could not be completed are
listed in the skip report with the reason. A store that keeps failing is given
up on for the rest of the run, so a block costs minutes rather than days.

    python -m scrapers.reviews_pipeline all --stores play --only-new \
        --in data/curated/apps_all_clean.csv --out-csv data/curated/play_reviews.csv.gz

--only-new brings the saved Google Play reviews up to date: every Play app the
corpus already has reviews for (plus the apps in --in) is paged newest-first
only until it reaches the newest review already saved for it, and only reviews
newer than that are written. Nothing else ever re-scraped Play, which is why its
reviews stopped at the 21 Oct 2026 scrape for two months.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import pandas as pd
import requests

from etl.nd_detection import get_nd_categories, is_special_review
from etl.review_corpus import LATEST_REVIEWS_PATH, MAIN_REVIEWS_PATH, PLAY_REVIEWS_PATH
from etl.review_filters import load_excluded_app_keys
from scrapers.common import (
    APP_KEY_SEPARATOR,
    SORT_MOST_RECENT,
    STORE_BY_APP_KEY_PREFIX,
    STORE_CWS,
    STORE_IOS,
    STORE_PLAY,
    compute_app_key,
    norm_ios_id,
)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Iterable, **_kwargs: Any) -> Iterable:  # type: ignore[no-redef]
        return iterable

# Re-exported so existing `from scrapers.reviews_pipeline import ...` keeps working.
__all__ = [
    "CSV_COLS",
    "CircuitBreaker",
    "FetchOutcome",
    "PermanentFetchError",
    "ReviewDeduper",
    "RunReport",
    "TransientFetchError",
    "append_rows_to_csv",
    "compute_app_key",
    "fetch_ios_reviews",
    "fetch_play_reviews",
    "fetch_reviews_with_retry",
    "get_nd_categories",
    "is_special_review",
    "norm_ios_id",
    "parse_ios_feed_page",
    "print_summary",
    "retry_fetch",
    "run_reviews_to_csv",
    "write_skip_report",
]

Row = dict[str, Any]

CSV_COLS: Final[list[str]] = [
    "app_key", "store", "app_id", "country", "lang",
    "review_id", "user_name", "rating", "title", "body",
    "version", "at", "special_reviews",
]
SKIP_REPORT_COLS: Final[list[str]] = ["store", "app_id", "country", "lang", "status", "reason"]
ISO_TIMESTAMP_FORMAT: Final = "%Y-%m-%dT%H:%M:%SZ"

CLI_STORE_PLAY: Final = "play"
STORE_BY_CLI_NAME: Final[dict[str, str]] = {CLI_STORE_PLAY: STORE_PLAY, "ios": STORE_IOS, "cws": STORE_CWS}
# Only these stores have a review fetcher. The Chrome Web Store has no review
# API, so _fetch_once() can do nothing but raise for it. Deciding that here,
# once, keeps "there was never a fetcher for this store" out of the skip
# report, which is for fetches that genuinely failed and can be re-run.
STORES_WITH_REVIEW_FETCHER: Final[frozenset[str]] = frozenset({STORE_PLAY, STORE_IOS})

DEDUPE_SCOPE_GLOBAL: Final = "global"
DEDUPE_SCOPE_COUNTRY: Final = "country"
# scripts/refresh_all.py passes "per-app"; keys already include app_key, so it
# is the same thing as "global".
DEDUPE_SCOPE_PER_APP: Final = "per-app"
DEDUPE_SCOPES: Final[tuple[str, ...]] = (DEDUPE_SCOPE_GLOBAL, DEDUPE_SCOPE_COUNTRY, DEDUPE_SCOPE_PER_APP)

PLAY_PAGE_SIZE: Final = 200
# About one request a second, between apps too: an update asks for every saved app, and being
# blocked would cost that month's reviews.
PLAY_PAGE_PAUSE_SECONDS: Final = 1.0
IOS_REVIEWS_PER_PAGE: Final = 50
IOS_MAX_PAGES: Final = 10
IOS_PAGE_PAUSE_SECONDS: Final = 0.25
IOS_REQUEST_TIMEOUT_SECONDS: Final = 20
# The feed stops here however many reviews the app has; each sort order has its own cap.
IOS_FEED_MAX_REVIEWS: Final = IOS_MAX_PAGES * IOS_REVIEWS_PER_PAGE
# Apple occasionally serves an empty page in the middle of a feed, sometimes for
# more than a few seconds. Callers that ask for it re-request such a page, then
# look a little further before stopping.
IOS_EMPTY_PAGE_WAIT_SECONDS: Final = 2.0
IOS_MAX_EMPTY_PAGES_IN_A_ROW: Final = 3
IOS_END_OF_FEED_WAIT_SECONDS: Final = 30.0
# When Apple throttles it often answers HTTP 200 with a feed that has no reviews,
# exactly as it does for an app without any. Instagram and YouTube have reviews in
# every storefront, so if both of their feeds are blank too, the answer means
# nothing. Two apps, because one can be blank for good: WhatsApp is in Germany.
IOS_REFERENCE_APP_IDS: Final = ("389801252", "544007664")
IOS_RSS_URL: Final = (
    "https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby={sort}/json"
)
# Only real reviews carry a rating; the feed sometimes leads with an entry
# describing the app itself.
IOS_RATING_FIELD: Final = "im:rating"

HTTP_NOT_FOUND: Final = 404
# Statuses worth waiting out. Any other 4xx/5xx will fail the same way on retry.
TRANSIENT_HTTP_STATUSES: Final[frozenset[int]] = frozenset({408, 425, 429, 500, 502, 503, 504})

DEFAULT_RETRIES: Final = 4
DEFAULT_RETRY_WAIT_SECONDS: Final = 30.0
RETRY_BACKOFF_FACTOR: Final = 2
# Each give-up sleeps 3.5 minutes with the defaults above, so a store that is
# blocking us is noticed after about 35 minutes instead of being retried for days.
DEFAULT_MAX_CONSECUTIVE_FAILURES: Final = 10
# Play signals throttling by returning an empty list, so one cheap second look
# is worth it; fetch_ios_reviews already checks its own empties.
EMPTY_CONFIRMATION_RETRIES_BY_STORE: Final[dict[str, int]] = {STORE_PLAY: 1, STORE_IOS: 0}
EMPTY_CONFIRMATION_WAIT_SECONDS: Final = 5.0
# A handful of apps with no reviews is normal; a large share means Play was
# throttling the whole run and the "empty" apps need re-fetching.
SUSPICIOUS_EMPTY_SHARE: Final = 0.2

STATUS_FAILED: Final = "failed"
STATUS_EMPTY: Final = "empty"
STATUS_NOT_ATTEMPTED: Final = "not_attempted"
# --only-new reached --max-per-app before the newest saved review, so the reviews
# between the two are still missing. A limit we chose, not a failure.
STATUS_CAPPED: Final = "capped"


class FetchError(Exception):
    """A fetch that did not finish. Carries whatever was fetched before it stopped."""

    def __init__(self, message: str, partial_rows: list[Row] | None = None) -> None:
        super().__init__(message)
        self.partial_rows: list[Row] = partial_rows or []


class PermanentFetchError(FetchError):
    """The store gave an answer that retrying cannot change (404, bad id, ...)."""


class TransientFetchError(FetchError):
    """Throttling or a network blip."""


class NoFetchableStoresError(ValueError):
    """Every store the run asked for lacks a review fetcher, so there is nothing to do."""


@dataclass(frozen=True)
class FetchOutcome:
    """Result of fetching one app/country/language.

    `skip_reason` is None when `rows` is the store's full answer - including a
    confirmed "this app has no reviews". Otherwise `rows` holds whatever
    partial data was retrieved before the fetch was abandoned. `gave_up` is True
    when every retry failed, as opposed to a permanent error such as a 404.
    """

    rows: list[Row]
    skip_reason: str | None = None
    attempts: int = 1
    gave_up: bool = False

    @property
    def is_complete(self) -> bool:
        return self.skip_reason is None


# ------------------ input (apps) ------------------

def _read_jsonl(path: Path) -> Iterable[Row]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _candidates_from_jsonl(path: Path) -> list[Row]:
    items = []
    for record in _read_jsonl(path):
        store = record.get("store")
        app_id = record.get("id") or record.get("app_id") or record.get("package")
        if store and app_id:
            items.append({"store": store, "id": str(app_id), "title": record.get("title", "")})
    return items


def _candidates_from_csv(path: Path) -> list[Row]:
    apps = pd.read_csv(path, dtype=str).fillna("")
    titles = apps["title"] if "title" in apps.columns else pd.Series("", index=apps.index)
    if "app_key" in apps.columns:
        items = []
        for app_key, title in zip(apps["app_key"], titles, strict=True):
            prefix, separator, platform_id = app_key.partition(APP_KEY_SEPARATOR)
            if separator:
                store = STORE_BY_APP_KEY_PREFIX.get(prefix, prefix)
                items.append({"store": store, "id": platform_id, "title": title})
        return items
    if {"store", "id"}.issubset(apps.columns):
        return [
            {"store": store, "id": app_id, "title": title}
            for store, app_id, title in zip(apps["store"], apps["id"], titles, strict=True)
        ]
    return []


def load_candidates_from_dump(dump_path: Path) -> list[Row]:
    """Unique {store, id, title} apps to scrape, minus seeds.yml's exclude_app_keys."""
    if not dump_path.exists():
        raise FileNotFoundError(f"App list not found: {dump_path}")
    is_jsonl = dump_path.suffix.lower() == ".jsonl"
    items = _candidates_from_jsonl(dump_path) if is_jsonl else _candidates_from_csv(dump_path)

    excluded = load_excluded_app_keys()
    seen: set[tuple[str, str]] = set()
    unique: list[Row] = []
    skipped = 0
    for item in items:
        key = (item["store"], item["id"])
        if key in seen:
            continue
        seen.add(key)
        if compute_app_key(item["store"], item["id"]) in excluded:
            skipped += 1
            continue
        unique.append(item)
    if skipped:
        print(f"[reviews] skipped {skipped} excluded apps (exclude_app_keys in scrapers/seeds.yml)")
    return unique


# ------------------ CSV output ------------------

def append_rows_to_csv(csv_path: Path, rows: list[Row], header_if_new: bool = True,
                       columns: list[str] = CSV_COLS) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not csv_path.exists()
    # A .csv.gz path is compressed: each append adds a gzip member, which readers treat as one file.
    pd.DataFrame([{column: row.get(column) for column in columns} for row in rows], columns=columns).to_csv(
        csv_path,
        mode="a",
        index=False,
        header=header_if_new and is_new_file,
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )


# ------------------ de-duplication ------------------

_URL_RX = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PUNCTUATION_RX = re.compile(r"[^\w\s]")
_WHITESPACE_RX = re.compile(r"\s+")


def _normalise_review_text(title: str, body: str) -> str:
    text = f"{(title or '').strip()} {(body or '').strip()}".lower()
    text = _PUNCTUATION_RX.sub(" ", _URL_RX.sub(" ", text))
    return _WHITESPACE_RX.sub(" ", text).strip()


def _text_hash(app_key: str, title: str, body: str) -> str:
    return hashlib.md5(f"{app_key}|{_normalise_review_text(title, body)}".encode()).hexdigest()


class ReviewDeduper:
    """Remembers every review already written, by id and by normalised text.

    The first copy of a review wins. The output CSV is append-only, so a row
    that has been written can never be swapped for a "better" later copy -
    which is what the old snapshot-rewriting flush tried to do, and why it
    wrote every row once per flush.
    """

    def __init__(self, scope: str = DEDUPE_SCOPE_GLOBAL) -> None:
        if scope not in DEDUPE_SCOPES:
            raise ValueError(f"dedupe scope must be one of {DEDUPE_SCOPES}, got {scope!r}")
        self._is_per_country = scope == DEDUPE_SCOPE_COUNTRY
        self._seen_ids: set[tuple[str, ...]] = set()
        self._seen_texts: set[tuple[str, ...]] = set()

    def _keys(self, row: Row) -> tuple[tuple[str, ...] | None, tuple[str, ...]]:
        app_key = row.get("app_key") or compute_app_key(row.get("store") or "", row.get("app_id") or "")
        scope_prefix = (app_key, row.get("country") or "") if self._is_per_country else (app_key,)
        review_id = str(row.get("review_id") or "").strip()
        id_key = (*scope_prefix, review_id) if review_id else None
        text_key = (*scope_prefix, _text_hash(app_key, row.get("title") or "", row.get("body") or ""))
        return id_key, text_key

    def add(self, row: Row) -> bool:
        """Record `row`; return True only the first time this review is seen."""
        id_key, text_key = self._keys(row)
        if (id_key is not None and id_key in self._seen_ids) or text_key in self._seen_texts:
            return False
        if id_key is not None:
            self._seen_ids.add(id_key)
        self._seen_texts.add(text_key)
        return True

    def load_existing(self, csv_path: Path) -> int:
        """Register the rows of an earlier run so this one resumes. Returns rows read."""
        if not csv_path.exists():
            return 0
        existing = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
        for row in existing.to_dict("records"):
            self.add(row)
        return len(existing)


# ------------------ Play reviews ------------------

def _to_iso(value: datetime | str | None) -> str | None:
    if not value:
        return None
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.astimezone(UTC).strftime(ISO_TIMESTAMP_FORMAT)
    except (ValueError, TypeError):
        return None


def _parse_review_at(value: object) -> datetime | None:
    """A row's `at` as an aware datetime; None when it is missing or unreadable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _oldest_review_at(rows: Iterable[Row]) -> datetime | None:
    dates = [at for at in (_parse_review_at(row.get("at")) for row in rows) if at is not None]
    return min(dates) if dates else None


def _play_review_to_row(review: Row, app_id: str, country: str, lang: str) -> Row:
    body = review.get("content") or ""
    # Play reviews have no title. (This column used to be filled with the app
    # version, which then leaked into sentiment text and ND detection.)
    title = ""
    return {
        "store": STORE_PLAY,
        "app_id": app_id,
        "app_key": compute_app_key(STORE_PLAY, app_id),
        "country": country,
        "lang": lang,
        "review_id": review.get("reviewId"),
        "user_name": review.get("userName"),
        "rating": review.get("score"),
        "title": title,
        "body": body,
        "version": review.get("reviewCreatedVersion"),
        "at": _to_iso(review.get("at")),
        "special_reviews": is_special_review(title, body),
    }


def fetch_play_reviews(app_id: str, lang: str, country: str, max_per_app: int,
                       stop_at: datetime | None = None) -> list[Row]:
    """Newest-first Play reviews, at most `max_per_app`.

    With `stop_at`, paging ends at the first page that reaches back to it. That
    page is returned whole, so an app with nothing new still proves Play answered
    rather than looking like the empty list Play sends while it throttles.
    """
    try:
        from google_play_scraper import Sort, reviews
        from google_play_scraper.exceptions import NotFoundError
    except ImportError as error:
        raise PermanentFetchError("google-play-scraper not installed (pip install google-play-scraper)") from error

    rows: list[Row] = []
    token = None
    remaining = max_per_app
    while remaining > 0:
        try:
            page, token = reviews(
                app_id, lang=lang, country=country, sort=Sort.NEWEST,
                count=min(PLAY_PAGE_SIZE, remaining), continuation_token=token,
            )
        except NotFoundError as error:
            raise PermanentFetchError(f"Play app not found: {app_id}") from error
        except Exception as error:
            raise TransientFetchError(str(error), partial_rows=rows) from error
        if not page:
            break
        page_rows = [_play_review_to_row(review, app_id, country, lang) for review in page]
        rows.extend(page_rows)
        remaining -= len(page)
        # Also after an app's last page, so the next app's first request is paced too.
        time.sleep(PLAY_PAGE_PAUSE_SECONDS)
        if token is None or _reaches_back_to(page_rows, stop_at):
            break
    return rows


def _reaches_back_to(rows: list[Row], stop_at: datetime | None) -> bool:
    if stop_at is None:
        return False
    oldest = _oldest_review_at(rows)
    return oldest is not None and oldest <= stop_at


# ------------------ iOS reviews ------------------

def _label(entry: Row, *path: str) -> str:
    node: Any = entry
    for key in path:
        node = (node or {}).get(key)
    return ((node or {}).get("label") or "") if isinstance(node, dict) else ""


def parse_ios_feed_page(feed_json: Row) -> list[Row]:
    """The review entries of one RSS page (the app-metadata entry is dropped)."""
    entries = (feed_json.get("feed") or {}).get("entry") or []
    # A page holding a single review comes back as an object, not a list.
    if isinstance(entries, dict):
        entries = [entries]
    return [entry for entry in entries if IOS_RATING_FIELD in entry]


def _ios_entry_to_row(entry: Row, app_id: str, country: str, lang: str) -> Row:
    title = _label(entry, "title")
    body = _label(entry, "content")
    rating = _label(entry, IOS_RATING_FIELD)
    return {
        "store": STORE_IOS,
        "app_id": app_id,
        "app_key": compute_app_key(STORE_IOS, app_id),
        "country": country,
        "lang": lang,
        "review_id": _label(entry, "id"),
        "user_name": _label(entry, "author", "name"),
        "rating": int(rating) if rating.isdigit() else 0,
        "title": title,
        "body": body,
        "version": _label(entry, "im:version"),
        "at": _to_iso(_label(entry, "updated")),
        "special_reviews": is_special_review(title, body),
    }


def _get_ios_feed_page(app_id: str, country: str, lang: str, page: int, rows_so_far: list[Row],
                       sort: str = SORT_MOST_RECENT) -> Row | None:
    """One RSS page as JSON; None when the feed has ended (HTTP 404)."""
    url = IOS_RSS_URL.format(country=country, page=page, app_id=app_id, sort=sort)
    where = f"{app_id} ({country}/{lang}) page {page}"
    try:
        response = requests.get(url, params={"l": lang}, timeout=IOS_REQUEST_TIMEOUT_SECONDS)
    except requests.RequestException as error:
        raise TransientFetchError(str(error), partial_rows=rows_so_far) from error
    status = response.status_code
    # 404 = no review feed for this storefront, or we walked past the last page.
    if status == HTTP_NOT_FOUND:
        return None
    if status in TRANSIENT_HTTP_STATUSES:
        raise TransientFetchError(f"App Store HTTP {status} for {where}", partial_rows=rows_so_far)
    if status != requests.codes.ok:
        raise PermanentFetchError(f"App Store HTTP {status} for {where}", partial_rows=rows_so_far)
    try:
        return response.json()
    except ValueError as error:
        raise TransientFetchError(f"App Store sent invalid JSON for {where}", partial_rows=rows_so_far) from error


def _is_app_store_serving_reviews(country: str, lang: str) -> bool:
    return any(parse_ios_feed_page(_get_ios_feed_page(app_id, country, lang, 1, []) or {})
               for app_id in IOS_REFERENCE_APP_IDS)


def fetch_ios_reviews(app_id: str, country: str, lang: str, max_per_app: int,
                      sort: str = SORT_MOST_RECENT, empty_page_retries: int = 0) -> list[Row]:
    """One app's reviews from Apple's RSS feed, at most IOS_FEED_MAX_REVIEWS of them.

    By default the first empty page ends the feed. With `empty_page_retries`, an
    empty page that is not preceded by a short one is requested again that many
    times, and the pages after it are tried too. If the feed turns out to have a
    hole in it, TransientFetchError is raised so that the caller fetches it again
    later instead of taking it for the full answer. The same goes for a feed with
    no reviews at all while Apple is sending blank feeds for every app.
    """
    rows: list[Row] = []
    app_id_number = norm_ios_id(app_id)
    pages_needed = -(-max_per_app // IOS_REVIEWS_PER_PAGE)
    was_previous_page_full = True
    empty_pages: list[int] = []
    missing_pages: list[int] = []

    for page in range(1, min(IOS_MAX_PAGES, max(1, pages_needed)) + 1):
        feed_json = _get_ios_feed_page(app_id_number, country, lang, page, rows, sort)
        for retry in range(1, empty_page_retries + 1):
            if feed_json is None or parse_ios_feed_page(feed_json) or not was_previous_page_full:
                break
            time.sleep(IOS_EMPTY_PAGE_WAIT_SECONDS * retry)
            feed_json = _get_ios_feed_page(app_id_number, country, lang, page, rows, sort)
        if feed_json is None:
            break
        entries = parse_ios_feed_page(feed_json)
        if not entries:
            empty_pages.append(page)
            could_be_a_gap = empty_page_retries > 0 and page > 1 and was_previous_page_full
            if not could_be_a_gap or len(empty_pages) >= IOS_MAX_EMPTY_PAGES_IN_A_ROW:
                break
            continue
        missing_pages += empty_pages
        empty_pages = []
        was_previous_page_full = len(entries) >= IOS_REVIEWS_PER_PAGE
        rows.extend(_ios_entry_to_row(entry, app_id_number, country, lang) for entry in entries)
        if len(rows) >= max_per_app:
            rows = rows[:max_per_app]
            break
        time.sleep(IOS_PAGE_PAUSE_SECONDS)

    if not rows and empty_pages and not _is_app_store_serving_reviews(country, lang):
        raise TransientFetchError(f"App Store is sending blank feeds in {country}, also for apps that have reviews")
    if empty_page_retries and rows and empty_pages and was_previous_page_full:
        # A full page followed by nothing is either the exact end of the feed or a gap at its end.
        time.sleep(IOS_END_OF_FEED_WAIT_SECONDS)
        feed_json = _get_ios_feed_page(app_id_number, country, lang, empty_pages[0], rows, sort)
        if feed_json is not None and parse_ios_feed_page(feed_json):
            missing_pages.append(empty_pages[0])
    if missing_pages:
        pages = ", ".join(map(str, missing_pages))
        raise TransientFetchError(f"App Store left page {pages} of the feed empty for "
                                  f"{app_id_number} ({country}/{lang})", partial_rows=rows)
    return rows


# ------------------ fetching with retries ------------------

def _fetch_once(store: str, app_id: str, country: str, lang: str, max_per_app: int,
                stop_at: datetime | None = None) -> list[Row]:
    # Looked up at call time so tests can swap the fetchers for fakes.
    if store == STORE_PLAY:
        return fetch_play_reviews(app_id, lang, country, max_per_app, stop_at=stop_at)
    if store == STORE_IOS:
        return fetch_ios_reviews(app_id, country, lang, max_per_app)
    raise PermanentFetchError(f"store not supported: {store}")


def _is_transient(error: Exception) -> bool:
    if isinstance(error, PermanentFetchError):
        return False
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return error.response.status_code in TRANSIENT_HTTP_STATUSES
    # Unknown failures get the benefit of the doubt: a wasted retry is cheaper
    # than silently losing an app.
    return True


def _kept(partial_rows: list[Row]) -> str:
    return f"; kept {len(partial_rows)} partial rows" if partial_rows else ""


def fetch_reviews_with_retry(
    store: str,
    app_id: str,
    country: str,
    lang: str,
    max_per_app: int,
    retries: int = DEFAULT_RETRIES,
    base_wait: float = DEFAULT_RETRY_WAIT_SECONDS,
    sleep: Callable[[float], None] | None = None,
    stop_at: datetime | None = None,
) -> FetchOutcome:
    """Fetch one app's reviews from its store; see `retry_fetch` for what is retried.

    `stop_at` (Play only) is the newest review already saved; see fetch_play_reviews.
    """
    return retry_fetch(
        lambda: _fetch_once(store, app_id, country, lang, max_per_app, stop_at),
        label=f"{store} {app_id} ({country}/{lang})", retries=retries, base_wait=base_wait,
        empty_confirmations=EMPTY_CONFIRMATION_RETRIES_BY_STORE.get(store, 0), sleep=sleep,
    )


def retry_fetch(
    fetch: Callable[[], list[Row]],
    label: str,
    retries: int = DEFAULT_RETRIES,
    base_wait: float = DEFAULT_RETRY_WAIT_SECONDS,
    empty_confirmations: int = 0,
    sleep: Callable[[float], None] | None = None,
) -> FetchOutcome:
    """Call `fetch`, retrying only what a retry can fix.

    - rows returned                -> done.
    - empty but successful         -> confirmed `empty_confirmations` times
                                      (once on Play), then accepted as "no
                                      reviews" (not a skip).
    - permanent error (404, ...)   -> no retry; reported with the reason.
    - 429 / 5xx / network error    -> retried with exponential backoff; if it
                                      never succeeds, the largest partial
                                      result is kept and the fetch is reported.
    """
    sleep = sleep or time.sleep
    wait = base_wait
    empty_confirmations_left = empty_confirmations
    best_partial: list[Row] = []
    reason = "not attempted"

    for attempt in range(1, retries + 1):
        try:
            rows = fetch()
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            best_partial = max(best_partial, getattr(error, "partial_rows", []), key=len)
            if not _is_transient(error):
                return FetchOutcome(best_partial, skip_reason=f"permanent error: {reason}{_kept(best_partial)}",
                                    attempts=attempt)
            if attempt < retries:
                print(f"[RETRY] {label} attempt {attempt}/{retries}: {reason} - waiting {wait:.0f}s", file=sys.stderr)
                sleep(wait)
                wait *= RETRY_BACKOFF_FACTOR
            continue

        if rows or empty_confirmations_left == 0:
            return FetchOutcome(rows, attempts=attempt)
        empty_confirmations_left -= 1
        sleep(EMPTY_CONFIRMATION_WAIT_SECONDS)

    if reason == "not attempted":
        return FetchOutcome([], attempts=retries)
    return FetchOutcome(best_partial, skip_reason=f"gave up after {retries} attempts: {reason}{_kept(best_partial)}",
                        attempts=retries, gave_up=True)


# ------------------ runner ------------------

@dataclass
class CircuitBreaker:
    """Stops asking a store that has given up on too many fetches in a row.

    Only a fetch that returned reviews resets the count. An empty or not-found
    app neither adds to it nor resets it: it is no sign of a block, but Play
    also answers with empty lists while throttling, so it does not prove the
    store is answering normally either.
    """

    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES
    failures_in_a_row: dict[str, int] = field(default_factory=dict)
    stopped_stores: set[str] = field(default_factory=set)

    def record(self, store: str, outcome: FetchOutcome) -> None:
        if outcome.gave_up:
            self.failures_in_a_row[store] = self.failures_in_a_row.get(store, 0) + 1
            if self.failures_in_a_row[store] >= self.max_consecutive_failures:
                self.stopped_stores.add(store)
        elif outcome.rows:
            self.failures_in_a_row[store] = 0

    def stop_reason(self, store: str) -> str | None:
        if store not in self.stopped_stores:
            return None
        return f"{store} stopped after {self.max_consecutive_failures} consecutive failures"


@dataclass
class RunReport:
    """What happened to every app/country/language fetch in one run."""

    attempted: int = 0
    completed: int = 0
    rows_written: int = 0
    problems: list[Row] = field(default_factory=list)
    attempted_by_store: dict[str, int] = field(default_factory=dict)
    # Apps dropped before any fetch because their store has no review API,
    # counted per store so the summary can say it once instead of once per app.
    # Deliberately not part of is_complete: nothing failed, and no re-run helps.
    unfetchable_apps: dict[str, int] = field(default_factory=dict)
    # Off for scrapes where most app/country pairs legitimately have no reviews:
    # listing them would bury the fetches that need another look.
    lists_empty_fetches: bool = True
    empty_fetches: int = 0

    def record(self, store: str, app_id: str, country: str, lang: str, outcome: FetchOutcome) -> None:
        self.attempted += 1
        self.attempted_by_store[store] = self.attempted_by_store.get(store, 0) + 1
        target = {"store": store, "app_id": app_id, "country": country, "lang": lang}
        if not outcome.is_complete:
            self.problems.append({**target, "status": STATUS_FAILED, "reason": outcome.skip_reason})
            return
        self.completed += 1
        if outcome.rows:
            return
        self.empty_fetches += 1
        if self.lists_empty_fetches:
            self.problems.append({**target, "status": STATUS_EMPTY, "reason": "store returned no reviews"})

    def record_capped(self, store: str, app_id: str, country: str, lang: str, max_per_app: int) -> None:
        self.problems.append({"store": store, "app_id": app_id, "country": country, "lang": lang,
                              "status": STATUS_CAPPED,
                              "reason": f"more than {max_per_app} new reviews; older new ones not fetched"})

    def record_not_attempted(self, store: str, app_id: str, country: str, lang: str, stop_reason: str) -> None:
        self.problems.append({"store": store, "app_id": app_id, "country": country, "lang": lang,
                              "status": STATUS_NOT_ATTEMPTED, "reason": f"not attempted: {stop_reason}"})

    def _with_status(self, status: str) -> list[Row]:
        return [problem for problem in self.problems if problem["status"] == status]

    @property
    def failed(self) -> list[Row]:
        return self._with_status(STATUS_FAILED)

    @property
    def not_attempted(self) -> list[Row]:
        return self._with_status(STATUS_NOT_ATTEMPTED)

    @property
    def capped(self) -> list[Row]:
        return self._with_status(STATUS_CAPPED)

    @property
    def has_suspicious_empties(self) -> bool:
        play_empties = [row for row in self._with_status(STATUS_EMPTY) if row["store"] == STORE_PLAY]
        play_attempts = self.attempted_by_store.get(STORE_PLAY, 0)
        return bool(play_attempts) and len(play_empties) / play_attempts > SUSPICIOUS_EMPTY_SHARE

    @property
    def is_complete(self) -> bool:
        return not self.failed and not self.not_attempted and not self.has_suspicious_empties


def _is_within_cutoff(row: Row, cutoff: datetime | None) -> bool:
    if cutoff is None:
        return True
    if not row.get("at"):
        return False
    at = _parse_review_at(row["at"])
    return at is None or at >= cutoff


def _is_newer_than_saved(row: Row, newest_saved: Mapping[str, datetime]) -> bool:
    saved = newest_saved.get(row.get("app_key") or "")
    at = _parse_review_at(row.get("at"))
    # An undated row cannot be placed; the de-duplication still catches a copy.
    return saved is None or at is None or at > saved


def load_newest_saved_reviews(paths: Iterable[Path], store: str = STORE_PLAY) -> dict[str, datetime]:
    """app_key -> date of the newest review of that store already saved in any of `paths`."""
    newest: dict[str, datetime] = {}
    for path in paths:
        if not path.exists():
            continue
        saved = pd.read_csv(path, dtype=str, usecols=["app_key", "store", "app_id", "at"], low_memory=False)
        saved = saved[saved["store"].eq(store)]
        app_keys = saved["app_key"].fillna(saved["app_id"].map(lambda app_id: compute_app_key(store, app_id)))
        dates = pd.to_datetime(saved["at"], errors="coerce", utc=True)
        for app_key, timestamp in dates.groupby(app_keys).max().dropna().items():
            at = timestamp.to_pydatetime()
            newest[app_key] = max(newest.get(app_key, at), at)
    return newest


def _with_saved_apps(candidates: list[Row], newest_saved: Mapping[str, datetime], store: str) -> list[Row]:
    """`candidates` plus every app of `store` with saved reviews, so an app that left the list stays current."""
    excluded = load_excluded_app_keys()
    listed = {(app["store"], app["id"]) for app in candidates}
    saved_apps = []
    for app_key in sorted(newest_saved):
        prefix, _, platform_id = app_key.partition(APP_KEY_SEPARATOR)
        is_wanted = STORE_BY_APP_KEY_PREFIX.get(prefix) == store and app_key not in excluded
        if is_wanted and (store, platform_id) not in listed:
            saved_apps.append({"store": store, "id": platform_id, "title": ""})
    return [*candidates, *saved_apps]


def write_skip_report(report_path: Path, problems: list[Row]) -> None:
    # Written on every run, clean or not, so a stale report from an earlier
    # failed run cannot outlive a successful re-run.
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SKIP_REPORT_COLS)
        writer.writeheader()
        writer.writerows(problems)


def print_summary(report: RunReport, out: Path, skip_report: str | None) -> None:
    print(f"[DONE] appended {report.rows_written} new reviews -> {out}")
    print(f"[SUMMARY] {report.completed}/{report.attempted} app/country/language fetches completed")
    for store, count in sorted(report.unfetchable_apps.items()):
        print(f"[SUMMARY] {count} {store} apps were left out: no review API for this store")
    if report.empty_fetches and not report.lists_empty_fetches:
        print(f"[SUMMARY] {report.empty_fetches} of those found no reviews")
    if report.failed:
        print(f"[SUMMARY] {len(report.failed)} fetches failed - THIS SCRAPE IS INCOMPLETE")
    for reason, count in Counter(row["reason"] for row in report.not_attempted).items():
        print(f"[SUMMARY] {count} fetches were {reason} - THIS SCRAPE IS INCOMPLETE")
    if report.has_suspicious_empties:
        print(f"[SUMMARY] more than {SUSPICIOUS_EMPTY_SHARE:.0%} of Play fetches came back empty - "
              "Play was probably throttling; re-run the 'empty' apps - THIS SCRAPE IS INCOMPLETE")
    if report.capped:
        print(f"[SUMMARY] {len(report.capped)} apps had more new reviews than --max-per-app; "
              "the oldest of their new reviews were not fetched")
    if report.is_complete:
        print("[SUMMARY] no fetches were skipped")
    if skip_report:
        kinds = "failed, empty, capped and unattempted" if report.lists_empty_fetches else "failed and unattempted"
        print(f"[SUMMARY] {kinds} fetches are listed in {skip_report} ({len(report.problems)} rows)")


def split_requested_stores(stores: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split requested CLI store names into those we can fetch and those we cannot.

    Names that are not stores at all are ignored, as they always have been.
    """
    requested = [STORE_BY_CLI_NAME[name] for name in stores if name in STORE_BY_CLI_NAME]
    fetchable = [store for store in requested if store in STORES_WITH_REVIEW_FETCHER]
    unfetchable = [store for store in requested if store not in STORES_WITH_REVIEW_FETCHER]
    return fetchable, unfetchable


def run_reviews_to_csv(
    dump_path: str,
    out_csv: str,
    stores: list[str],
    countries: list[str],
    langs: list[str],
    max_per_app: int,
    since_days: int,
    flush_every: int,
    dedupe_scope: str = DEDUPE_SCOPE_GLOBAL,
    overwrite: bool = False,
    retries: int = DEFAULT_RETRIES,
    retry_wait: float = DEFAULT_RETRY_WAIT_SECONDS,
    skip_report: str | None = None,
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    only_newer_than_saved_in: Sequence[Path] = (),
) -> RunReport:
    """Fetch and append reviews; see the module docstring.

    `only_newer_than_saved_in` turns on --only-new (Play only): the files whose
    saved reviews mark, per app, where fetching stops and what counts as new.
    """
    # Checked before anything is deleted, so a refused --overwrite run keeps the old reviews.
    wanted_stores, unfetchable_stores = split_requested_stores(stores)
    if not wanted_stores:
        supported = ", ".join(sorted(
            name for name, store in STORE_BY_CLI_NAME.items() if store in STORES_WITH_REVIEW_FETCHER
        ))
        asked = ", ".join(unfetchable_stores)
        reason = f"no review fetcher for {asked}" if asked else "no known store was requested"
        raise NoFetchableStoresError(f"{reason}; reviews can only be fetched from: {supported}")

    if only_newer_than_saved_in and wanted_stores != [STORE_PLAY]:
        raise ValueError("--only-new works for Play only; App Store reviews come from scrapers.ios_reviews")

    out = Path(out_csv)
    if overwrite and out.exists():
        out.unlink()

    candidates = load_candidates_from_dump(Path(dump_path))
    newest_saved: dict[str, datetime] = {}
    if only_newer_than_saved_in:
        newest_saved = load_newest_saved_reviews(dict.fromkeys([*only_newer_than_saved_in, out]))
        candidates = _with_saved_apps(candidates, newest_saved, STORE_PLAY)
    apps = [app for app in candidates if app["store"] in wanted_stores]
    apps.sort(key=lambda app: wanted_stores.index(app["store"]))

    deduper = ReviewDeduper(dedupe_scope)
    deduper.load_existing(out)
    cutoff = datetime.now(UTC) - timedelta(days=since_days) if since_days and since_days > 0 else None
    report = RunReport()
    breaker = CircuitBreaker(max_consecutive_failures)
    for store in unfetchable_stores:
        left_out = sum(1 for app in candidates if app["store"] == store)
        if left_out:
            report.unfetchable_apps[store] = left_out
    batch: list[Row] = []

    def flush() -> None:
        new_rows = [row for row in batch
                    if _is_within_cutoff(row, cutoff) and _is_newer_than_saved(row, newest_saved) and deduper.add(row)]
        append_rows_to_csv(out, new_rows)
        report.rows_written += len(new_rows)
        batch.clear()

    for app in tqdm(apps, desc="Apps", unit="app"):
        for country in countries:
            for lang in langs:
                stop_reason = breaker.stop_reason(app["store"])
                if stop_reason:
                    report.record_not_attempted(app["store"], app["id"], country, lang, stop_reason)
                    continue
                saved_until = newest_saved.get(compute_app_key(app["store"], app["id"]))
                outcome = fetch_reviews_with_retry(
                    app["store"], app["id"], country, lang, max_per_app, retries=retries, base_wait=retry_wait,
                    stop_at=saved_until,
                )
                report.record(app["store"], app["id"], country, lang, outcome)
                if _stopped_short_of(outcome, saved_until, max_per_app):
                    report.record_capped(app["store"], app["id"], country, lang, max_per_app)
                breaker.record(app["store"], outcome)
                if not outcome.is_complete:
                    print(f"[WARN] {app['store']} {app['id']} ({country}/{lang}): {outcome.skip_reason}", file=sys.stderr)
                newly_stopped = breaker.stop_reason(app["store"])
                if newly_stopped:
                    print(f"[STOP] {newly_stopped}; skipping the rest of its apps", file=sys.stderr)
                batch.extend(outcome.rows)
                if len(batch) >= flush_every:
                    flush()
    flush()

    if skip_report:
        write_skip_report(Path(skip_report), report.problems)
    print_summary(report, out, skip_report)
    return report


def _stopped_short_of(outcome: FetchOutcome, saved_until: datetime | None, max_per_app: int) -> bool:
    if saved_until is None or len(outcome.rows) < max_per_app:
        return False
    oldest = _oldest_review_at(outcome.rows)
    return oldest is not None and oldest > saved_until


def _split_csv_arg(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {number}")
    return number


def saved_review_files() -> list[Path]:
    """The committed review files --only-new compares against (the iOS file holds no Play reviews)."""
    return [MAIN_REVIEWS_PATH, PLAY_REVIEWS_PATH, LATEST_REVIEWS_PATH]


def main() -> None:
    parser = argparse.ArgumentParser(description="Review scraper pipeline (each review written once)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_all = sub.add_parser("all", help="Fetch reviews (Play + iOS) and append new ones to a CSV")
    p_all.add_argument("--in", dest="inp", default="data/curated/apps_clean.csv",
                       help="apps_clean.csv or full_dump.jsonl")
    p_all.add_argument("--out-csv", default="data/curated/reviews.csv")
    p_all.add_argument("--stores", default="play,ios", help="comma list: play,ios (CWS has no review API)")
    p_all.add_argument("--countries", default="au,us,gb", help="comma list of country codes")
    p_all.add_argument("--langs", default="en", help="comma list of languages")
    p_all.add_argument("--max-per-app", type=int, default=2000)
    p_all.add_argument("--since-days", type=int, default=0,
                       help="drop reviews older than N days; 0 (default) keeps all of them")
    p_all.add_argument("--retries", type=int, default=DEFAULT_RETRIES,
                       help="attempts per app for throttling/network errors")
    p_all.add_argument("--retry-wait", type=float, default=DEFAULT_RETRY_WAIT_SECONDS,
                       help="seconds before the first retry, doubling each time")
    p_all.add_argument("--max-consecutive-failures", type=positive_int, default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
                       help="stop fetching a store after this many fetches in a row give up")
    p_all.add_argument("--skip-report", default="data/curated/skipped_fetches.csv",
                       help="where to list fetches that failed, came back empty or were never attempted")
    p_all.add_argument("--flush-every", type=int, default=200)
    p_all.add_argument("--dedupe-scope", choices=DEDUPE_SCOPES, default=DEDUPE_SCOPE_GLOBAL,
                       help="global/per-app (default) also removes cross-country duplicates")
    p_all.add_argument("--overwrite", action="store_true",
                       help="delete output CSV before writing (fresh run)")
    p_all.add_argument("--only-new", action="store_true",
                       help="Play only: fetch every app the corpus has reviews for, newest first, only back to its "
                            "newest saved review, and write only newer ones; exits 1 if the update is incomplete")

    args = parser.parse_args()
    if args.only_new and args.overwrite:
        sys.exit("[ERROR] --only-new adds to saved reviews; it cannot be combined with --overwrite")
    if args.only_new and _split_csv_arg(args.stores) != [CLI_STORE_PLAY]:
        sys.exit("[ERROR] --only-new works for --stores play only; App Store reviews come from scrapers.ios_reviews")
    try:
        report = run_reviews_to_csv(
            args.inp, args.out_csv, _split_csv_arg(args.stores), _split_csv_arg(args.countries),
            _split_csv_arg(args.langs), args.max_per_app, args.since_days, args.flush_every,
            dedupe_scope=args.dedupe_scope, overwrite=args.overwrite,
            retries=args.retries, retry_wait=args.retry_wait, skip_report=args.skip_report,
            max_consecutive_failures=args.max_consecutive_failures,
            only_newer_than_saved_in=saved_review_files() if args.only_new else (),
        )
    except NoFetchableStoresError as error:
        sys.exit(f"[ERROR] {error}")
    # A scheduled update that silently half-ran is how Play went two months stale.
    if args.only_new and not report.is_complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
