"""Pricing across competitors, and where Focus Bear sits.

    python -m etl.pricing_summary

Reads data/curated/app_pricing.csv (scrapers/pricing.py) and writes two tables
for the dashboard: one row per app with its prices, and one row per app type.

Billing period comes from the name of each App Store purchase ("Pro Monthly"),
so it exists only for App Store apps that name their plans; Google Play
publishes a price range with no names.
"""
from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path

import pandas as pd

from etl.review_filters import load_excluded_app_keys
from llm.app_taxonomy import COL_APP_TYPE, COL_IN_SCOPE

CURATED_DIR = Path("data/curated")
DASHBOARD_DIR = Path("data/dashboard")
PRICING_CSV = CURATED_DIR / "app_pricing.csv"
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
OWN_APPS_CSV = CURATED_DIR / "own_apps.csv"
TAXONOMY_CSVS = (CURATED_DIR / "app_taxonomy.csv", CURATED_DIR / "own_app_taxonomy.csv")
COMPLAINTS_CSV = CURATED_DIR / "competitor_complaints_summary.csv"
PRICING_APPS_CSV = DASHBOARD_DIR / "pricing_apps.csv"
PRICING_BY_TYPE_CSV = DASHBOARD_DIR / "pricing_by_type.csv"

COL_APP_KEY = "app_key"
COL_IS_FOCUS_BEAR = "is_focus_bear"
MODEL_UNKNOWN = "unknown"
MODEL_FREE = "free"
PRICING_COMPLAINT_THEME = "pricing"
PURCHASE_SEPARATOR = "; "
PERIOD_MONTHLY, PERIOD_YEARLY, PERIOD_LIFETIME, PERIOD_WEEKLY = "monthly", "yearly", "lifetime", "weekly"
# Checked in this order: "12 months" is a yearly plan, not a monthly one.
PERIOD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (PERIOD_LIFETIME, re.compile(r"life ?time|forever|one[- ]time|permanent", re.I)),
    (PERIOD_YEARLY, re.compile(r"annual|year|12 ?months?|\byr\b", re.I)),
    (PERIOD_MONTHLY, re.compile(r"month", re.I)),
    (PERIOD_WEEKLY, re.compile(r"week", re.I)),
)
PERIODS = [period for period, _ in PERIOD_PATTERNS]
NAMED_PURCHASE = re.compile(r"^(?P<name>.*) \$(?P<amount>\d+(?:\.\d+)?)$")
MIN_RATINGS_FOR_STARS = 50
MIN_APPS_PER_TYPE = 10


def billing_period(purchase_name: str) -> str | None:
    return next((period for period, pattern in PERIOD_PATTERNS if pattern.search(purchase_name)), None)


def period_prices(purchases: object) -> dict[str, float]:
    """The typical (median) price of each billing period among an app's named purchases."""
    by_period: dict[str, list[float]] = {}
    for purchase in str(purchases).split(PURCHASE_SEPARATOR) if isinstance(purchases, str) else []:
        named = NAMED_PURCHASE.match(purchase)
        period = billing_period(named["name"]) if named else None
        if period:
            by_period.setdefault(period, []).append(float(named["amount"]))
    return {f"{period}_price": float(pd.Series(amounts).median()) for period, amounts in by_period.items()}


def pricing_apps(pricing: pd.DataFrame, apps: pd.DataFrame, taxonomy: pd.DataFrame, complaints: pd.DataFrame,
                 excluded_app_keys: Collection[str] = frozenset()) -> pd.DataFrame:
    """One row per relevant app: type, rating, pricing model, prices by period, share of bad reviews about pricing.

    `excluded_app_keys` (etl/review_filters.py) also drops apps excluded by hand, which the taxonomy can call in scope.
    """
    periods = pd.DataFrame([period_prices(purchases) for purchases in pricing["purchases"]], index=pricing.index)
    periods = periods.reindex(columns=[f"{period}_price" for period in PERIODS])
    pricing_complaints = complaints[complaints["theme"] == PRICING_COMPLAINT_THEME].set_index(COL_APP_KEY)["share"]
    table = (pd.concat([pricing.drop(columns=["store", "error"]), periods], axis=1)
             .merge(apps, on=COL_APP_KEY).merge(taxonomy[[COL_APP_KEY, COL_APP_TYPE, COL_IN_SCOPE]], on=COL_APP_KEY))
    table["pricing_complaint_share"] = table[COL_APP_KEY].map(pricing_complaints)
    is_relevant = (table[COL_IN_SCOPE] == 1) & ~table[COL_APP_KEY].isin(excluded_app_keys)
    return table[is_relevant].drop(columns=[COL_IN_SCOPE])


def pricing_by_type(table: pd.DataFrame) -> pd.DataFrame:
    """Per app type, over competitors with known pricing."""
    known = table[(table["pricing_model"] != MODEL_UNKNOWN) & ~table[COL_IS_FOCUS_BEAR]]
    rated = known[known["rating_count"] >= MIN_RATINGS_FOR_STARS]
    grouped = known.groupby(COL_APP_TYPE)
    summary = pd.DataFrame({
        "apps": grouped.size(),
        "share_fully_free": grouped["pricing_model"].apply(lambda models: (models == MODEL_FREE).mean()),
        "share_paid_download": grouped["download_price"].apply(lambda prices: (prices > 0).mean()),
        "median_highest_purchase": grouped["highest_purchase"].median(),
        "median_monthly_price": grouped["monthly_price"].median(),
        "apps_with_monthly_price": grouped["monthly_price"].count(),
        "median_yearly_price": grouped["yearly_price"].median(),
        "apps_with_yearly_price": grouped["yearly_price"].count(),
        "share_with_lifetime_option": grouped["lifetime_price"].apply(lambda prices: prices.notna().mean()),
        "median_pricing_complaint_share": grouped["pricing_complaint_share"].median(),
        "mean_stars": rated.groupby(COL_APP_TYPE)["rating_avg"].mean(),
    })
    return summary[summary["apps"] >= MIN_APPS_PER_TYPE].sort_values("apps", ascending=False).reset_index()


def main() -> None:
    listing_columns = [COL_APP_KEY, "store", "title", "rating_avg", "rating_count"]
    apps = pd.concat([pd.read_csv(APPS_CSV, usecols=listing_columns).assign(**{COL_IS_FOCUS_BEAR: False}),
                      pd.read_csv(OWN_APPS_CSV, usecols=listing_columns).assign(**{COL_IS_FOCUS_BEAR: True})])
    taxonomy = pd.concat([pd.read_csv(path) for path in TAXONOMY_CSVS])
    table = pricing_apps(pd.read_csv(PRICING_CSV), apps, taxonomy, pd.read_csv(COMPLAINTS_CSV), load_excluded_app_keys())
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(PRICING_APPS_CSV, index=False)
    pricing_by_type(table).round(4).to_csv(PRICING_BY_TYPE_CSV, index=False)
    print(f"[pricing-summary] {len(table)} apps -> {PRICING_APPS_CSV}, {PRICING_BY_TYPE_CSV}")


if __name__ == "__main__":
    main()
