# scrapers/ios_reviews.py
"""
Scrape iOS App Store reviews for competitor apps.

Two methods:
  rss    - free. Apple's public customer reviews RSS feed. Apple caps this at
           500 reviews per app per country, so we loop over many countries to
           collect more. For an app that hits the cap we also read the "most
           helpful" feed, which has its own cap and reaches older reviews.
  apify  - paid ($0.10 per 1,000 reviews). Uses the Apify actor
           thewolves/appstore-reviews-scraper. Needs APIFY_TOKEN in .env.

Output uses the columns of reviews_pipeline.py plus `sort`, the feed each row
came from. The "most helpful" rows are not a random sample of an app's reviews,
so etl/review_corpus.py marks them and rating shares and trends leave them out.

Fetches that failed or came back partial are listed in the skip report, and the
run then ends with INCOMPLETE and exit code 1. Running the same command again
adds only the reviews that are still missing. An app that comes back empty in a
country we already have reviews for counts as failed: Apple sends blank feeds
when it throttles. If the app has left that store, the report will keep listing it.

Examples:
  python -m scrapers.ios_reviews --method rss --app-ids 1450486923 --countries us
  python -m scrapers.ios_reviews --method apify --app-ids 1450486923 --countries us --max-per-app 100
  python -m scrapers.ios_reviews --method rss --limit-apps 5
  python -m scrapers.ios_reviews --method rss --groups app_blocker,adhd,focus_timer,habit_routine
"""
import argparse
import dataclasses
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from etl.nd_detection import is_special_review
from scrapers.common import (
    COL_SORT,
    SORT_MOST_HELPFUL,
    SORT_MOST_RECENT,
    STORE_IOS,
    compute_app_key,
    norm_ios_id,
)
from scrapers.reviews_pipeline import (
    CSV_COLS,
    DEFAULT_MAX_CONSECUTIVE_FAILURES,
    DEFAULT_RETRIES,
    DEFAULT_RETRY_WAIT_SECONDS,
    IOS_FEED_MAX_REVIEWS,
    CircuitBreaker,
    FetchOutcome,
    RunReport,
    append_rows_to_csv,
    fetch_ios_reviews,
    positive_int,
    print_summary,
    retry_fetch,
    write_skip_report,
)

# The only Apify actor we use for App Store reviews
APIFY_ACTOR = "thewolves/appstore-reviews-scraper"
APIFY_PRICE_PER_REVIEW = 0.0001

# English speaking storefronts first, then other big markets
DEFAULT_COUNTRIES = "us,gb,ca,au,nz,ie,in,sg,za,de,fr,nl,se,es,it,br,mx,jp"

IOS_CSV_COLS = [*CSV_COLS, COL_SORT]

# Apple sometimes returns an empty page (HTTP 200, no entries) where there are reviews.
EMPTY_PAGE_RETRIES = 2

# (app_id, country, has_saved_reviews) -> one result per feed read.
FetchFeeds = Callable[[str, str, bool], Iterable[FetchOutcome]]


# ------------------ helpers ------------------

def load_env(path: str = ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ (no extra package needed)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def to_iso(value: Any) -> str | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def make_row(app_id: str, country: str, lang: str, review_id: str, user_name: str,
             rating: Any, title: str, body: str, version: str, at: str | None) -> dict[str, Any]:
    return {
        "app_key": compute_app_key(STORE_IOS, app_id),
        "store": STORE_IOS,
        "app_id": app_id,
        "country": country,
        "lang": lang,
        "review_id": review_id,
        "user_name": user_name,
        "rating": rating,
        "title": title,
        "body": body,
        "version": version,
        "at": at,
        "special_reviews": is_special_review(title, body),
    }


def load_app_ids(inp: str, app_ids_arg: str | None, limit_apps: int | None,
                 groups: str | None = None) -> list[str]:
    """App IDs from --app-ids, or every ios:idXXXX app_key in the input CSV.
    If the CSV has a 'group' column, --groups keeps only those groups."""
    if app_ids_arg:
        ids = [norm_ios_id(x) for x in app_ids_arg.split(",") if x.strip()]
    else:
        df = pd.read_csv(inp, dtype=str).fillna("")
        if groups and "group" in df.columns:
            df = df[df["group"].isin([g.strip() for g in groups.split(",")])]
        keys = df["app_key"][df["app_key"].str.startswith("ios:")]
        ids = [norm_ios_id(k) for k in keys.drop_duplicates()]
    return ids[:limit_apps] if limit_apps else ids


def read_saved(csv_path: Path) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """What is already saved: (app_id, review_id) pairs, so re-runs don't add duplicates,
    and (app_id, country) pairs, which should not come back empty."""
    if not csv_path.exists():
        return set(), set()
    columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if columns != IOS_CSV_COLS:
        raise SystemExit(f"[ERROR] {csv_path} does not have the columns this scraper writes ({', '.join(IOS_CSV_COLS)}); "
                         "appending to it would misalign the rows")
    df = pd.read_csv(csv_path, dtype=str, usecols=["app_id", "country", "review_id"]).fillna("")
    return (set(zip(df["app_id"], df["review_id"], strict=True)),
            set(zip(df["app_id"], df["country"], strict=True)))


# ------------------ method 1: free RSS feed ------------------

def fetch_rss(app_id: str, country: str, lang: str, max_per_app: int, sort: str = SORT_MOST_RECENT,
              retries: int = DEFAULT_RETRIES, retry_wait: float = DEFAULT_RETRY_WAIT_SECONDS,
              expects_reviews: bool = False) -> FetchOutcome:
    """One feed of one app in one country, through the fetch code both scrapers share.

    With `expects_reviews`, a feed that stays empty is reported as failed. It does
    not count as a give-up, so one app leaving the store cannot stop the run.
    """
    outcome = retry_fetch(
        lambda: fetch_ios_reviews(app_id, country, lang, max_per_app, sort=sort, empty_page_retries=EMPTY_PAGE_RETRIES),
        label=f"{STORE_IOS} {app_id} ({country}/{lang}) {sort}", retries=retries, base_wait=retry_wait,
        empty_confirmations=1 if expects_reviews else 0,
    )
    if expects_reviews and outcome.is_complete and not outcome.rows:
        outcome = dataclasses.replace(outcome, skip_reason="came back empty, but this app has reviews here")
    return dataclasses.replace(
        outcome,
        rows=[{**row, COL_SORT: sort} for row in outcome.rows],
        skip_reason=None if outcome.is_complete else f"{sort} feed: {outcome.skip_reason}",
    )


def fetch_rss_feeds(app_id: str, country: str, lang: str, max_per_app: int, retries: int,
                    retry_wait: float, has_saved_reviews: bool) -> Iterator[FetchOutcome]:
    """The most recent reviews, then the most helpful ones if the first feed hit Apple's cap."""
    recent = fetch_rss(app_id, country, lang, max_per_app, SORT_MOST_RECENT, retries, retry_wait, has_saved_reviews)
    yield recent
    if len(recent.rows) >= IOS_FEED_MAX_REVIEWS:
        yield fetch_rss(app_id, country, lang, max_per_app, SORT_MOST_HELPFUL, retries, retry_wait, True)


# ------------------ method 2: Apify actor ------------------

def fetch_apify(client, app_id: str, country: str, lang: str, max_per_app: int) -> FetchOutcome:
    # Price is $0.0001 per review, so cap the spend a little above the expected cost
    max_charge = Decimal(str(round(max_per_app * APIFY_PRICE_PER_REVIEW * 1.2 + 0.01, 4)))
    run = client.actor(APIFY_ACTOR).call(
        run_input={"appIds": [app_id], "country": country, "maxItems": max_per_app},
        max_total_charge_usd=max_charge,
    )
    if not run:
        return FetchOutcome([], skip_reason="the Apify run did not return")

    rows: list[dict[str, Any]] = []
    empty = 0
    for item in client.dataset(run.default_dataset_id).iterate_items():
        if item.get("noResults") or item.get("error"):
            empty += 1
            continue
        rows.append(make_row(
            app_id=app_id,
            country=item.get("country") or country,
            lang=lang,
            review_id=str(item.get("id", "")),
            user_name=item.get("userName", ""),
            rating=item.get("score"),
            title=item.get("title", ""),
            body=item.get("text", ""),
            version=item.get("version", ""),
            at=to_iso(item.get("date")),
        ))
    if empty and not rows:
        print(f"    [apify] {country}: actor returned only noResults rows "
              f"(status: {run.status_message})")
    return FetchOutcome(rows)


# ------------------ runner ------------------

def scrape(app_ids: list[str], countries: list[str], lang: str, fetch_feeds: FetchFeeds, out: Path,
           skip_report: Path, max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES) -> RunReport:
    """Fetch every app in every country, append the new reviews to `out` and report what is missing."""
    seen, saved_app_countries = read_saved(out)
    # Most apps have no reviews in some of the 18 countries, so those are not listed as problems.
    report = RunReport(lists_empty_fetches=False)
    breaker = CircuitBreaker(max_consecutive_failures)

    for i, app_id in enumerate(app_ids, 1):
        print(f"[{i}/{len(app_ids)}] app {app_id}")
        for country in countries:
            stop_reason = breaker.stop_reason(STORE_IOS)
            if stop_reason:
                report.record_not_attempted(STORE_IOS, app_id, country, lang, stop_reason)
                continue
            fetched, new_rows, problems = 0, [], []
            for outcome in fetch_feeds(app_id, country, (app_id, country) in saved_app_countries):
                report.record(STORE_IOS, app_id, country, lang, outcome)
                breaker.record(STORE_IOS, outcome)
                fetched += len(outcome.rows)
                if not outcome.is_complete:
                    problems.append(outcome.skip_reason)
                for row in outcome.rows:
                    key = (row["app_id"], row["review_id"])
                    if row["review_id"] and key not in seen:
                        seen.add(key)
                        new_rows.append(row)
            append_rows_to_csv(out, new_rows, columns=IOS_CSV_COLS)
            report.rows_written += len(new_rows)
            print(f"    {country}: {fetched} fetched, {len(new_rows)} new"
                  + "".join(f" - INCOMPLETE: {problem}" for problem in problems), flush=True)

    write_skip_report(skip_report, report.problems)
    print_summary(report, out, str(skip_report))
    return report


def make_apify_client() -> Any:
    load_env()
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        raise SystemExit("APIFY_TOKEN is missing. Add it to .env (never commit it).")
    from apify_client import ApifyClient
    return ApifyClient(token)


def main() -> None:
    ap = argparse.ArgumentParser(description="Scrape iOS App Store reviews (RSS or Apify)")
    ap.add_argument("--method", choices=["rss", "apify"], default="rss")
    ap.add_argument("--in", dest="inp", default="data/curated/competitor_apps.csv",
                    help="CSV with an app_key column (ios:idXXXX)")
    ap.add_argument("--app-ids", help="comma list of App Store IDs, overrides --in")
    ap.add_argument("--limit-apps", type=int, help="only scrape the first N apps (for testing)")
    ap.add_argument("--groups", help="comma list of groups from competitor_apps.csv, e.g. app_blocker,adhd")
    ap.add_argument("--countries", default=DEFAULT_COUNTRIES, help="comma list of country codes")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--max-per-app", type=int, default=IOS_FEED_MAX_REVIEWS,
                    help="max reviews per app per country (per feed, for rss)")
    ap.add_argument("--out-csv", default="data/curated/ios_reviews.csv.gz")
    ap.add_argument("--skip-report", default="data/curated/ios_skipped_fetches.csv",
                    help="where to list app/country pairs that failed or are only partly fetched")
    ap.add_argument("--retries", type=positive_int, default=DEFAULT_RETRIES,
                    help="attempts per feed for throttling/network errors")
    ap.add_argument("--retry-wait", type=float, default=DEFAULT_RETRY_WAIT_SECONDS,
                    help="seconds before the first retry, doubling each time")
    ap.add_argument("--max-consecutive-failures", type=positive_int, default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
                    help="stop the run after this many fetches in a row give up")
    args = ap.parse_args()

    app_ids = load_app_ids(args.inp, args.app_ids, args.limit_apps, args.groups)
    countries = [c.strip().lower() for c in args.countries.split(",") if c.strip()]
    print(f"Method: {args.method} | apps: {len(app_ids)} | countries: {','.join(countries)} "
          f"| max per app per country: {args.max_per_app}")

    if args.method == "rss":
        def fetch_feeds(app_id: str, country: str, has_saved_reviews: bool) -> Iterable[FetchOutcome]:
            return fetch_rss_feeds(app_id, country, args.lang, args.max_per_app, args.retries, args.retry_wait,
                                   has_saved_reviews)
    else:
        client = make_apify_client()

        def fetch_feeds(app_id: str, country: str, _has_saved_reviews: bool) -> Iterable[FetchOutcome]:
            return [fetch_apify(client, app_id, country, args.lang, args.max_per_app)]

    report = scrape(app_ids, countries, args.lang, fetch_feeds, Path(args.out_csv), Path(args.skip_report),
                    args.max_consecutive_failures)
    if not report.is_complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
