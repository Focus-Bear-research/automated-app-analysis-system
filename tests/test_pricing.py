import json

import pytest

from scrapers import pricing
from scrapers.pricing import (
    MODEL_FREE,
    MODEL_FREE_WITH_PURCHASES,
    MODEL_PAID,
    MODEL_PAID_WITH_PURCHASES,
    MODEL_UNKNOWN,
    parse_app_store_page,
    pricing_model,
    pricing_row,
)


def app_store_page(price: str, items: list[dict] | None) -> str:
    section = "" if items is None else f'"title":"In-App Purchases","summary":"Yes","items":{json.dumps(items, separators=(",", ":"))},"x":1'
    return f'<script>{{"price":{price},"priceCurrency":"USD"}}</script>{{{section}}}'


@pytest.mark.parametrize(("price", "has_purchases", "expected"), [
    (0, False, MODEL_FREE), (0, True, MODEL_FREE_WITH_PURCHASES), (3.99, False, MODEL_PAID),
    (3.99, True, MODEL_PAID_WITH_PURCHASES), (None, True, MODEL_UNKNOWN), (0, None, MODEL_UNKNOWN),
])
def test_pricing_model(price, has_purchases, expected):
    assert pricing_model(price, has_purchases) == expected


def test_app_store_page_lists_each_purchase_even_with_brackets_in_a_name():
    items = [{"$kind": "textPair", "leadingText": "Pro [Annual]", "trailingText": "$54.00"},
             {"$kind": "textPair", "leadingText": "Pro Monthly", "trailingText": "$7.00"}]
    parsed = parse_app_store_page(app_store_page("0", items))
    assert parsed["pricing_model"] == MODEL_FREE_WITH_PURCHASES
    assert (parsed["purchase_count"], parsed["lowest_purchase"], parsed["highest_purchase"]) == (2, 7.0, 54.0)
    assert parsed["purchases"] == "Pro [Annual] $54.00; Pro Monthly $7.00"


def test_a_paid_app_without_purchases():
    parsed = parse_app_store_page(app_store_page("3.99", None))
    assert parsed["pricing_model"] == MODEL_PAID
    assert parsed["download_price"] == 3.99


def test_a_page_without_a_price_is_an_error_not_a_free_app():
    with pytest.raises(ValueError):
        parse_app_store_page("<html>blocked</html>")


def test_a_failed_fetch_is_recorded_as_unknown_with_the_error(monkeypatch):
    def fail(app_id):
        raise ValueError("no price on the page")

    monkeypatch.setattr(pricing, "app_store_pricing", fail)
    monkeypatch.setattr(pricing.time, "sleep", lambda seconds: None)
    row = pricing_row("ios:id123", "appstore")
    assert row["pricing_model"] == MODEL_UNKNOWN
    assert "no price" in row["error"]


def test_chrome_extensions_are_unknown_not_free():
    assert pricing_row("cws:abc", "chromews")["pricing_model"] == MODEL_UNKNOWN


def test_a_failed_fetch_keeps_the_price_an_earlier_run_found():
    import pandas as pd

    from scrapers.pricing import PRICING_COLUMNS, keep_earlier_where_fetch_failed

    def row(app_key, model, error="", highest=None):
        return {**{column: None for column in PRICING_COLUMNS}, "app_key": app_key, "pricing_model": model, "error": error,
                "highest_purchase": highest}

    earlier = pd.DataFrame([row("known", MODEL_FREE_WITH_PURCHASES, highest=9.99), row("never", MODEL_UNKNOWN, "404")])
    fresh = pd.DataFrame([row("known", MODEL_UNKNOWN, "429"), row("never", MODEL_UNKNOWN, "404"), row("new", MODEL_FREE)])
    merged = keep_earlier_where_fetch_failed(fresh, earlier).set_index("app_key")
    assert merged.loc["known", "pricing_model"] == MODEL_FREE_WITH_PURCHASES
    assert merged.loc["known", "highest_purchase"] == 9.99
    assert merged.loc["never", "pricing_model"] == MODEL_UNKNOWN
    assert merged.loc["new", "pricing_model"] == MODEL_FREE
