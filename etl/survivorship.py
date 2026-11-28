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
