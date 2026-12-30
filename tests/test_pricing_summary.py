import pandas as pd
import pytest

from etl.pricing_summary import billing_period, period_prices, pricing_apps, pricing_by_type


@pytest.mark.parametrize(("name", "period"), [
    ("Pro Monthly", "monthly"), ("Premium (12 months)", "yearly"), ("Annual Plan", "yearly"), ("Lifetime access", "lifetime"),
    ("Weekly", "weekly"), ("Pro", None), ("Bag of Crystals", None),
])
def test_billing_period_from_the_purchase_name(name, period):
    assert billing_period(name) == period


def test_period_prices_take_the_median_and_ignore_unnamed_or_missing_purchases():
    assert period_prices("Monthly $4.99; Student Monthly $2.99; Pro $9.99; Yearly $29.99") == {"monthly_price": 3.99, "yearly_price": 29.99}
    assert period_prices("$0.99 - $50.00 per item") == {}
    assert period_prices(float("nan")) == {}


def frames():
    pricing = pd.DataFrame({
        "app_key": ["a", "b", "c", "fb"], "store": "appstore", "error": "",
        "pricing_model": ["free with in-app purchases", "free", "unknown", "free with in-app purchases"],
        "download_price": [0, 0, None, 0], "highest_purchase": [50.0, None, None, 3.0],
        "purchases": ["Monthly $10.00; Lifetime $50.00", None, None, "Monthly Plan $3.00"],
    })
    apps = pd.DataFrame({"app_key": ["a", "b", "c", "fb"], "title": list("ABCF"), "rating_avg": [4.0, 5.0, 3.0, 4.8],
                         "rating_count": [100, 100, 100, 100], "is_focus_bear": [False, False, False, True]})
    taxonomy = pd.DataFrame({"app_key": ["a", "b", "c", "fb"], "app_type": ["habit_routine"] * 4, "in_scope": [1, 1, 1, 1]})
    complaints = pd.DataFrame({"app_key": ["a", "a"], "theme": ["pricing", "bugs_crashes"], "share": [0.4, 0.2]})
    return pricing, apps, taxonomy, complaints


def test_each_app_gets_its_period_prices_and_pricing_complaint_share():
    table = pricing_apps(*frames()).set_index("app_key")
    assert table.loc["a", "monthly_price"] == 10.0
    assert table.loc["a", "lifetime_price"] == 50.0
    assert table.loc["a", "pricing_complaint_share"] == 0.4
    assert pd.isna(table.loc["b", "pricing_complaint_share"])


def test_type_summary_leaves_out_focus_bear_and_apps_with_unknown_pricing(monkeypatch):
    monkeypatch.setattr("etl.pricing_summary.MIN_APPS_PER_TYPE", 1)
    summary = pricing_by_type(pricing_apps(*frames())).set_index("app_type").loc["habit_routine"]
    assert summary["apps"] == 2
    assert summary["share_fully_free"] == 0.5
    assert summary["median_monthly_price"] == 10.0
    assert summary["share_with_lifetime_option"] == 0.5


def test_apps_excluded_by_hand_are_left_out_even_when_the_taxonomy_keeps_them():
    table = pricing_apps(*frames(), excluded_app_keys={"b"})
    assert set(table["app_key"]) == {"a", "c", "fb"}
