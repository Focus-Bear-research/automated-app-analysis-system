"""Survival rates of the Lyngs et al. (2019) apps, with uncertainty.

Counts alone mislead here: the stores differ sharply in how many apps
survive, and most features are concentrated in one store. So every
comparison is a rate with a 95% interval, and feature comparisons are made
within a store.
"""

from __future__ import annotations

import pandas as pd

from etl.proportions import wilson_interval

COLUMN_STORE = "store"
COLUMN_STATUS = "Status"
STATUS_OPERATIONAL = "Operational"
STATUS_DEFUNCT = "Defunct"
VERIFIED_STATUSES = (STATUS_OPERATIONAL, STATUS_DEFUNCT)

ALL_STORES = "All stores"

# Feature columns hold 1 where the original study coded the feature as present.
FEATURE_PRESENT = 1

# Below this many apps a survival rate is too noisy to show.
MIN_APPS_PER_GROUP = 10

RATE_COLUMNS = ["group", "apps", "surviving", "survival_rate", "low", "high"]


def verified(apps: pd.DataFrame) -> pd.DataFrame:
    """Apps whose status could be checked; "Unknown" is neither alive nor dead."""
    return apps[apps[COLUMN_STATUS].isin(VERIFIED_STATUSES)]


def survival_rate(group: str, apps: pd.DataFrame) -> dict[str, object]:
    surviving = int((apps[COLUMN_STATUS] == STATUS_OPERATIONAL).sum())
    interval = wilson_interval(surviving, len(apps))
    return {"group": group, "apps": len(apps), "surviving": surviving,
            "survival_rate": interval.rate, "low": interval.low, "high": interval.high}


def survival_by_store(apps: pd.DataFrame) -> pd.DataFrame:
    checked = verified(apps)
    rows = [survival_rate(store, store_apps) for store, store_apps in checked.groupby(COLUMN_STORE)]
    rows.append(survival_rate(ALL_STORES, checked))
    return pd.DataFrame(rows, columns=RATE_COLUMNS)


def survival_by_feature(apps: pd.DataFrame, feature_columns: list[str], store: str) -> pd.DataFrame:
    """Within one store: survival of apps with each feature against apps without it."""
    store_apps = verified(apps)
    store_apps = store_apps[store_apps[COLUMN_STORE] == store]
    rows = []
    for feature in feature_columns:
        has_feature = pd.to_numeric(store_apps[feature], errors="coerce") == FEATURE_PRESENT
        with_feature, without_feature = store_apps[has_feature], store_apps[~has_feature]
        if min(len(with_feature), len(without_feature)) < MIN_APPS_PER_GROUP:
            continue
        with_rate = survival_rate(feature, with_feature)
        without_rate = survival_rate(feature, without_feature)
        rows.append({
            "feature": feature,
            "apps_with": with_rate["apps"],
            "survival_with": with_rate["survival_rate"],
            "with_low": with_rate["low"],
            "with_high": with_rate["high"],
            "apps_without": without_rate["apps"],
            "survival_without": without_rate["survival_rate"],
            "difference": with_rate["survival_rate"] - without_rate["survival_rate"],
            # Non-overlapping intervals are a conservative sign the gap is real.
            "intervals_overlap": bool(with_rate["low"] <= without_rate["high"]
                                      and with_rate["high"] >= without_rate["low"]),
        })
    return pd.DataFrame(rows).sort_values("difference", ascending=False, ignore_index=True) if rows else pd.DataFrame()


def store_adjusted_difference(apps: pd.DataFrame, has_feature: pd.Series) -> float | None:
    """Survival gap between apps with and without a feature, averaged within stores.

    Each store's gap is weighted by how much it can tell us (the
    Mantel-Haenszel weight), so a feature that mostly lives in a store with
    low survival is not penalised for the store.
    """
    weighted_gap = total_weight = 0.0
    for _, store_apps in apps.groupby(COLUMN_STORE):
        is_alive = store_apps[COLUMN_STATUS] == STATUS_OPERATIONAL
        store_has_feature = has_feature[store_apps.index]
        n_with, n_without = int(store_has_feature.sum()), int((~store_has_feature).sum())
        if n_with == 0 or n_without == 0:
            continue
        weight = n_with * n_without / len(store_apps)
        weighted_gap += weight * (is_alive[store_has_feature].mean() - is_alive[~store_has_feature].mean())
        total_weight += weight
    return weighted_gap / total_weight if total_weight else None


def survival_by_feature_across_stores(apps: pd.DataFrame, feature_columns: list[str],
                                      min_apps: int = MIN_APPS_PER_GROUP) -> pd.DataFrame:
    """Every feature's survival rate over all stores, with the store-adjusted gap to apps without it."""
    checked = verified(apps)
    rows = []
    for feature in feature_columns:
        has_feature = pd.to_numeric(checked[feature], errors="coerce") == FEATURE_PRESENT
        if has_feature.sum() < min_apps:
            continue
        rate = survival_rate(feature, checked[has_feature])
        rows.append({"feature": feature, "apps": rate["apps"], "surviving": rate["surviving"],
                     "survival_rate": rate["survival_rate"], "low": rate["low"], "high": rate["high"],
                     "store_adjusted_difference": store_adjusted_difference(checked, has_feature)})
    table = pd.DataFrame(rows)
    return table.sort_values("store_adjusted_difference", ascending=False, ignore_index=True) if rows else table
