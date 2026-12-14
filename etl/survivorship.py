"""Survival rates of the Lyngs et al. (2019) apps, with uncertainty.

Also relates survival to what each app looked like in the study's August 2018
store scrape: user numbers, star rating and how recently it had been updated.

Counts alone mislead here: the stores differ sharply in how many apps
survive, and most features are concentrated in one store. So every
comparison is a rate with a 95% interval, and feature comparisons are made
within a store.
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True)
class Band:
    """A labelled range of a 2018 measurement: `low` inclusive, `high` exclusive."""

    label: str
    low: float
    high: float


# What the study's own August 2018 store scrape recorded for each app
# (scripts/build_lyngs_2018_snapshot.py).
COLUMN_USERS_2018 = "users_2018"
COLUMN_RATING_2018 = "rating_2018"
COLUMN_RATING_COUNT_2018 = "rating_count_2018"
COLUMN_LAST_UPDATED_2018 = "last_updated_2018"
COLUMN_MONTHS_SINCE_UPDATE = "months_since_update_2018"
SNAPSHOT_DATE = pd.Timestamp("2018-08-27")
DAYS_PER_MONTH = 30.44

# An average of a handful of ratings says little about an app, so rating
# bands only use apps with at least this many.
MIN_RATINGS_FOR_RATING_BAND = 20

USERS_2018_BANDS = (
    Band("Under 100", 0, 100),
    Band("100 to 999", 100, 1_000),
    Band("1,000 to 9,999", 1_000, 10_000),
    Band("10,000 to 99,999", 10_000, 100_000),
    Band("100,000 or more", 100_000, float("inf")),
)
RATING_2018_BANDS = (
    Band("Under 3.5 stars", 0, 3.5),
    Band("3.5 to 3.9", 3.5, 4.0),
    Band("4.0 to 4.4", 4.0, 4.5),
    Band("4.5 to 5.0", 4.5, float("inf")),
)
# Rating count is the one popularity measure all three stores published.
RATING_COUNT_2018_BANDS = (
    Band("Under 10 ratings", 0, 10),
    Band("10 to 99", 10, 100),
    Band("100 to 999", 100, 1_000),
    Band("1,000 or more", 1_000, float("inf")),
)
MONTHS_SINCE_UPDATE_BANDS = (
    Band("Within 3 months", 0, 3),
    Band("3 to 12 months", 3, 12),
    Band("1 to 2 years", 12, 24),
    Band("Over 2 years", 24, float("inf")),
)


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


def band_labels(values: pd.Series, bands: tuple[Band, ...]) -> pd.Series:
    """The label of the band each value falls in; missing values count as the lowest band."""
    labels = pd.Series(bands[0].label, index=values.index)
    for band in bands:
        labels[(values >= band.low) & (values < band.high)] = band.label
    return labels


def store_and_popularity_strata(apps: pd.DataFrame) -> pd.Series:
    """Groups of apps in the same store that were about equally popular in 2018."""
    return apps[COLUMN_STORE] + " / " + band_labels(apps[COLUMN_RATING_COUNT_2018], RATING_COUNT_2018_BANDS)


def store_adjusted_difference(apps: pd.DataFrame, has_feature: pd.Series,
                              strata: pd.Series | None = None) -> float | None:
    """Survival gap between apps with and without a feature, averaged within strata.

    The strata are the stores unless given. Each stratum's gap is weighted by
    how much it can tell us (the Mantel-Haenszel weight), so a feature that
    mostly lives in a store with low survival is not penalised for the store.
    """
    weighted_gap = total_weight = 0.0
    for _, store_apps in apps.groupby(apps[COLUMN_STORE] if strata is None else strata):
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
    has_popularity = COLUMN_RATING_COUNT_2018 in checked.columns
    popularity_strata = store_and_popularity_strata(checked) if has_popularity else None
    rows = []
    for feature in feature_columns:
        has_feature = pd.to_numeric(checked[feature], errors="coerce") == FEATURE_PRESENT
        if has_feature.sum() < min_apps:
            continue
        rate = survival_rate(feature, checked[has_feature])
        rows.append({"feature": feature, "apps": rate["apps"], "surviving": rate["surviving"],
                     "survival_rate": rate["survival_rate"], "low": rate["low"], "high": rate["high"],
                     "store_adjusted_difference": store_adjusted_difference(checked, has_feature),
                     # Apps with some features were already far more popular in 2018, and
                     # popular apps survive; this gap compares like with like.
                     "popularity_adjusted_difference": (
                         store_adjusted_difference(checked, has_feature, popularity_strata)
                         if has_popularity else None)})
    table = pd.DataFrame(rows)
    return table.sort_values("store_adjusted_difference", ascending=False, ignore_index=True) if rows else table


def with_months_since_update(apps: pd.DataFrame) -> pd.DataFrame:
    """Add how stale each listing already was when the study scraped it."""
    last_updated = pd.to_datetime(apps[COLUMN_LAST_UPDATED_2018], errors="coerce")
    months = (SNAPSHOT_DATE - last_updated).dt.days / DAYS_PER_MONTH
    return apps.assign(**{COLUMN_MONTHS_SINCE_UPDATE: months.clip(lower=0)})


def rated_enough(apps: pd.DataFrame) -> pd.DataFrame:
    return apps[apps[COLUMN_RATING_COUNT_2018] >= MIN_RATINGS_FOR_RATING_BAND]


def survival_by_band(apps: pd.DataFrame, column: str, bands: tuple[Band, ...]) -> pd.DataFrame:
    """Survival rate of the apps whose 2018 value of `column` falls in each band."""
    checked = verified(apps)
    rows = []
    for band in bands:
        in_band = checked[(checked[column] >= band.low) & (checked[column] < band.high)]
        if len(in_band) > 0:
            rows.append(survival_rate(band.label, in_band))
    return pd.DataFrame(rows, columns=RATE_COLUMNS)


COLUMN_DEVELOPER_2018 = "developer_2018"
COLUMN_URL = "url"
COLUMN_DEVELOPER_KEY = "developer_key"
# Words that differ between a developer's store names without meaning a different developer.
DEVELOPER_NOISE_WORDS = r"\b(?:inc|llc|ltd|co|gmbh|limited|corp|pty|com)\b\.?"


def developer_key(developer: object, url: str) -> str:
    """A name that matches across spellings; an app with no recorded developer stands alone."""
    if pd.isna(developer):
        return url
    without_noise = pd.Series([str(developer).lower()]).str.replace(DEVELOPER_NOISE_WORDS, "", regex=True).iloc[0]
    return "".join(character for character in without_noise if character.isalnum()) or url


def one_row_per_developer(apps: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Collapse a developer's apps into one row, so a studio with several apps counts once.

    The developer survives if any of its apps does, has a feature if any of
    its apps has it, and is filed under the store where it had the most apps.
    """
    checked = verified(apps).copy()
    checked[COLUMN_DEVELOPER_KEY] = [developer_key(developer, url) for developer, url
                                     in zip(checked[COLUMN_DEVELOPER_2018], checked[COLUMN_URL], strict=True)]
    features = checked[feature_columns].apply(pd.to_numeric, errors="coerce").eq(FEATURE_PRESENT).astype(int)
    grouped = pd.concat([checked[[COLUMN_DEVELOPER_KEY, COLUMN_STORE, COLUMN_STATUS]], features], axis=1).groupby(COLUMN_DEVELOPER_KEY)
    collapsed = grouped[feature_columns].max()
    collapsed[COLUMN_STORE] = grouped[COLUMN_STORE].agg(lambda stores: stores.mode().iloc[0])
    collapsed[COLUMN_STATUS] = grouped[COLUMN_STATUS].agg(
        lambda statuses: STATUS_OPERATIONAL if (statuses == STATUS_OPERATIONAL).any() else STATUS_DEFUNCT)
    collapsed["apps"] = grouped.size()
    return collapsed.reset_index()
