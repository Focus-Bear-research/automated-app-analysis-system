"""Discover Play Store apps by keyword search and by "similar apps" carousels."""
import re

from scrapers.browser import chromium_page, run

SEARCH_URL = "https://play.google.com/store/search?q={kw}&c=apps&hl=en&gl=US"
DETAILS_URL = "https://play.google.com/store/apps/details?id={package_id}&hl=en&gl=US"
APP_LINK_SELECTOR = 'a[href*="/store/apps/details?id="]'
PACKAGE_ID_RX = re.compile(r"id=([a-zA-Z0-9._]+)")
PAGE_TIMEOUT_MS = 45_000
DEFAULT_PER_KEYWORD = 25
DEFAULT_SIMILAR_PER_APP = 12


async def _linked_package_ids(page) -> list[str]:
    """Package ids of every app link on the page, in page order."""
    hrefs = await page.eval_on_selector_all(APP_LINK_SELECTOR, "els => els.map(e => e.getAttribute('href'))")
    matches = (PACKAGE_ID_RX.search(href or "") for href in hrefs)
    return [match.group(1) for match in matches if match]


async def _search_play_async(keywords: list[str], per_kw: int) -> list[str]:
    # A dict de-duplicates while keeping first-seen (search rank) order; the
    # caller expands "similar apps" from the top of this list, so sorting it
    # alphabetically would seed that step with arbitrary apps.
    found: dict[str, None] = {}
    async with chromium_page(headless=True) as page:
        for keyword in keywords:
            await page.goto(SEARCH_URL.format(kw=keyword), wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            for package_id in (await _linked_package_ids(page))[:per_kw]:
                found.setdefault(package_id)
    return list(found)


async def _similar_from_details_async(package_ids: list[str], limit_each: int) -> list[str]:
    found: dict[str, None] = {}
    async with chromium_page(headless=True) as page:
        for package_id in package_ids:
            url = DETAILS_URL.format(package_id=package_id)
            await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            similar = [linked for linked in await _linked_package_ids(page) if linked != package_id]
            for linked in similar[:limit_each]:
                found.setdefault(linked)
    return list(found)


def discover_play_by_keywords(keywords: list[str], limit_per_kw: int = DEFAULT_PER_KEYWORD) -> list[str]:
    return run(_search_play_async(keywords, per_kw=limit_per_kw))


def discover_play_similar(seed_ids: list[str], similar_per_app: int = DEFAULT_SIMILAR_PER_APP) -> list[str]:
    if not seed_ids:
        return []
    return run(_similar_from_details_async(seed_ids, limit_each=similar_per_app))
