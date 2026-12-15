"""What each app costs: the download price and the in-app purchases its store page lists.

    python -m scrapers.pricing

Writes data/curated/app_pricing.csv for the competitor apps and Focus Bear.
The Chrome Web Store publishes no prices, so extensions are recorded as
unknown, not as free.

US storefront prices in US dollars for both stores, so they compare.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd
from google_play_scraper import app as fetch_play_app
from google_play_scraper.exceptions import GooglePlayScraperException

CURATED_DIR = Path("data/curated")
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
OWN_APPS_CSV = CURATED_DIR / "own_apps.csv"
PRICING_CSV = CURATED_DIR / "app_pricing.csv"

STORE_APP_STORE, STORE_PLAY, STORE_CHROME = "appstore", "playstore", "chromews"
STOREFRONT = "us"
APP_STORE_PAGE_URL = "https://apps.apple.com/{storefront}/app/id{app_id}"
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.8",
}
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 3.0
MAX_WORKERS = 4

# The App Store page embeds its data as JSON; the in-app purchases are a list of name and price pairs.
IAP_SECTION_PATTERN = re.compile(r'"title":"In-App Purchases","summary":"[^"]*","items":')
APP_STORE_PRICE_PATTERN = re.compile(r'"price":\s*"?(\d+(?:\.\d+)?)"?,\s*"priceCurrency":\s*"USD"')
PRICE_PATTERN = re.compile(r"\$(\d+(?:\.\d+)?)")
PLAY_ID_PREFIX, APP_STORE_ID_PREFIX = "play:", "ios:id"

MODEL_FREE = "free"
MODEL_FREE_WITH_PURCHASES = "free with in-app purchases"
MODEL_PAID = "paid download"
MODEL_PAID_WITH_PURCHASES = "paid download with in-app purchases"
MODEL_UNKNOWN = "unknown"

PRICING_COLUMNS = ["app_key", "store", "pricing_model", "download_price", "has_in_app_purchases", "purchase_count",
                   "lowest_purchase", "highest_purchase", "purchases", "error"]


def pricing_model(download_price: float | None, has_purchases: bool | None) -> str:
    if download_price is None or has_purchases is None:
        return MODEL_UNKNOWN
    if download_price > 0:
        return MODEL_PAID_WITH_PURCHASES if has_purchases else MODEL_PAID
    return MODEL_FREE_WITH_PURCHASES if has_purchases else MODEL_FREE


def parse_app_store_page(html: str) -> dict[str, object]:
    """Download price and listed in-app purchases from an App Store page.

    Raises:
        ValueError: the page has no price, so it is not an app page (removed app, block page).
    """
    price = APP_STORE_PRICE_PATTERN.search(html)
    if price is None:
        raise ValueError("no price on the page")
    section = IAP_SECTION_PATTERN.search(html)
    # raw_decode reads exactly one JSON value, so brackets inside item names cannot cut the list short.
    items = json.JSONDecoder().raw_decode(html, section.end())[0] if section else []
    purchases = [(item["leadingText"], float(PRICE_PATTERN.search(item["trailingText"]).group(1)))
                 for item in items if PRICE_PATTERN.search(item.get("trailingText", ""))]
    return summarise(float(price.group(1)), bool(purchases), [amount for _, amount in purchases],
                     "; ".join(f"{name} ${amount:.2f}" for name, amount in purchases), len(purchases))


def summarise(download_price: float, has_purchases: bool, amounts: list[float], purchases_text: str,
              purchase_count: int | None) -> dict[str, object]:
    return {"pricing_model": pricing_model(download_price, has_purchases), "download_price": download_price,
            "has_in_app_purchases": has_purchases, "purchase_count": purchase_count,
            "lowest_purchase": min(amounts) if amounts else None, "highest_purchase": max(amounts) if amounts else None,
            "purchases": purchases_text}


def app_store_pricing(app_id: str) -> dict[str, object]:
    response = httpx.get(APP_STORE_PAGE_URL.format(storefront=STOREFRONT, app_id=app_id), headers=BROWSER_HEADERS,
                         follow_redirects=True, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return parse_app_store_page(response.text)


def play_pricing(package_id: str) -> dict[str, object]:
    """Google Play publishes only the range of in-app prices, not each item."""
    listing = fetch_play_app(package_id, lang="en", country=STOREFRONT)
    price_range = listing.get("inAppProductPrice") or ""
    amounts = [float(amount) for amount in PRICE_PATTERN.findall(price_range)]
    return summarise(float(listing.get("price") or 0), bool(listing.get("offersIAP")), amounts, price_range, purchase_count=None)


def with_retries(fetch: Callable[[str], dict[str, object]], store_id: str) -> dict[str, object]:
    """The pricing, or a row with the error and an unknown model: a failed fetch is never recorded as free."""
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return {**fetch(store_id), "error": ""}
        except (httpx.HTTPError, GooglePlayScraperException, ValueError, KeyError) as failure:
            error = f"{type(failure).__name__}: {failure}"[:200]
            time.sleep(RETRY_PAUSE_SECONDS * (attempt + 1))
    return {"pricing_model": MODEL_UNKNOWN, "error": error}


def pricing_row(app_key: str, store: str) -> dict[str, object]:
    if app_key.startswith(PLAY_ID_PREFIX):
        pricing = with_retries(play_pricing, app_key.removeprefix(PLAY_ID_PREFIX))
    elif app_key.startswith(APP_STORE_ID_PREFIX):
        pricing = with_retries(app_store_pricing, app_key.removeprefix(APP_STORE_ID_PREFIX))
    else:
        pricing = {"pricing_model": MODEL_UNKNOWN, "error": ""}
    return {"app_key": app_key, "store": store, **pricing}


def keep_earlier_where_fetch_failed(fresh: pd.DataFrame, earlier: pd.DataFrame) -> pd.DataFrame:
    """Where this run could not fetch an app, keep what an earlier run found.

    Stores rate-limit and time out, so without this a known price would flip to
    unknown and back from one run to the next.
    """
    failed = fresh["error"].fillna("") != ""
    known_earlier = earlier[earlier["pricing_model"] != MODEL_UNKNOWN].set_index("app_key")
    carried = fresh[failed & fresh["app_key"].isin(known_earlier.index)]
    replacements = known_earlier.loc[carried["app_key"], [column for column in PRICING_COLUMNS if column != "app_key"]]
    result = fresh.astype(object)
    result.loc[carried.index, replacements.columns] = replacements.to_numpy()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apps", type=Path, nargs="+", default=[APPS_CSV, OWN_APPS_CSV])
    parser.add_argument("--out", type=Path, default=PRICING_CSV)
    args = parser.parse_args()
    apps = pd.concat([pd.read_csv(path, usecols=["app_key", "store"]) for path in args.apps if path.exists()]).drop_duplicates("app_key")
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        rows = list(pool.map(pricing_row, apps["app_key"], apps["store"]))
    pricing = pd.DataFrame(rows, columns=PRICING_COLUMNS)
    if args.out.exists():
        pricing = keep_earlier_where_fetch_failed(pricing, pd.read_csv(args.out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pricing.to_csv(args.out, index=False)
    failed = int((pricing["error"].fillna("") != "").sum())
    print(f"[pricing] {len(pricing)} apps -> {args.out} ({failed} could not be fetched)")
    print(pricing.groupby(["store", "pricing_model"]).size().to_string())


if __name__ == "__main__":
    main()
