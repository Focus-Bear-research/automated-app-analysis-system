"""Which features go with surviving to today, once store, popularity, upkeep and age are held equal.

The raw comparison in etl/survivorship.py cannot separate "apps with this
feature last longer" from "apps with this feature were already bigger, newer
or better maintained in 2018". This fits one logistic regression per feature:

    survived ~ feature + store + log(ratings in 2018) + months since last update

and, for the two stores that publish a release date, a second one adding the
app's age in 2018.

    python -m etl.survival_model

We know each app was alive in August 2018 and whether it is listed today, but
not when a dead one was removed, so survival curves over time cannot be drawn;
this models the single eight-year outcome.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

from etl.survivorship import (
    COLUMN_MONTHS_SINCE_UPDATE,
    COLUMN_RATING_COUNT_2018,
    COLUMN_STATUS,
    COLUMN_STORE,
    DAYS_PER_MONTH,
    FEATURE_PRESENT,
    SNAPSHOT_DATE,
    STATUS_OPERATIONAL,
    verified,
    with_months_since_update,
)
from llm.lyngs_coder import LYNGS_COLUMN_PREFIXES

CURATED_DIR = Path("data/curated")
SURVIVORSHIP_CSV = CURATED_DIR / "survivorship_results.csv"
SNAPSHOT_CSV = CURATED_DIR / "lyngs_2018_store_snapshot.csv"
ADJUSTED_CSV = Path("data/dashboard/survival_adjusted.csv")

COLUMN_URL = "url"
COLUMN_RELEASED = "released"
COLUMN_SURVIVED = "survived"
COLUMN_LOG_RATINGS = "log_ratings_2018"
COLUMN_AGE_YEARS = "age_years_2018"
MONTHS_PER_YEAR = 12
# Fewer apps than this with (or without) a feature gives an estimate too unstable to report.
MIN_APPS_PER_GROUP = 15
CONFIDENCE_Z = 1.96
SNAPSHOT_COLUMNS = [COLUMN_URL, COLUMN_RATING_COUNT_2018, "last_updated_2018", COLUMN_RELEASED]
BASE_CONTROLS = [COLUMN_LOG_RATINGS, COLUMN_MONTHS_SINCE_UPDATE]
ADJUSTED_COLUMNS = ["feature", "apps_with_feature", "survival_with", "survival_without", "odds_ratio", "odds_ratio_low",
                    "odds_ratio_high", "p_value", "apps_in_model", "odds_ratio_with_age", "age_odds_ratio_low",
                    "age_odds_ratio_high", "apps_in_age_model"]


def feature_columns(apps: pd.DataFrame) -> list[str]:
    prefixes = tuple(prefix for cluster_prefixes in LYNGS_COLUMN_PREFIXES.values() for prefix in cluster_prefixes)
    return [column for column in apps.columns if column.startswith(prefixes)]


def model_frame(apps: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    """One row per app whose status was verified, with the outcome and the 2018 covariates."""
    frame = with_months_since_update(verified(apps).drop_duplicates(COLUMN_URL).merge(snapshot[SNAPSHOT_COLUMNS], on=COLUMN_URL, how="left"))
    released = pd.to_datetime(frame[COLUMN_RELEASED], errors="coerce")
    return frame.assign(**{
        COLUMN_SURVIVED: (frame[COLUMN_STATUS] == STATUS_OPERATIONAL).astype(int),
        COLUMN_LOG_RATINGS: np.log1p(pd.to_numeric(frame[COLUMN_RATING_COUNT_2018], errors="coerce")),
        COLUMN_AGE_YEARS: ((SNAPSHOT_DATE - released).dt.days / DAYS_PER_MONTH / MONTHS_PER_YEAR).clip(lower=0),
    })


def fit_feature(frame: pd.DataFrame, feature: str, controls: list[str]) -> dict[str, float] | None:
    """Odds ratio of surviving for apps with the feature, with a 95% interval; None when it cannot be estimated."""
    data = frame.assign(has_feature=(pd.to_numeric(frame[feature], errors="coerce") == FEATURE_PRESENT).astype(int))
    data = data.dropna(subset=controls)
    if min(data["has_feature"].sum(), (1 - data["has_feature"]).sum()) < MIN_APPS_PER_GROUP:
        return None
    stores = pd.get_dummies(data[COLUMN_STORE], drop_first=True, dtype=float)
    design = sm.add_constant(pd.concat([data[["has_feature", *controls]].astype(float), stores], axis=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=ConvergenceWarning)
        warnings.simplefilter("error", category=PerfectSeparationWarning)
        try:
            fitted = sm.Logit(data[COLUMN_SURVIVED], design).fit(disp=False)
        except (ConvergenceWarning, PerfectSeparationWarning, np.linalg.LinAlgError):
            return None
    estimate, error = fitted.params["has_feature"], fitted.bse["has_feature"]
    return {"odds_ratio": float(np.exp(estimate)), "low": float(np.exp(estimate - CONFIDENCE_Z * error)),
            "high": float(np.exp(estimate + CONFIDENCE_Z * error)), "p_value": float(fitted.pvalues["has_feature"]),
            "apps": int(len(data))}


def adjusted_survival(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in feature_columns(frame):
        base = fit_feature(frame, feature, BASE_CONTROLS)
        if base is None:
            continue
        has_feature = pd.to_numeric(frame[feature], errors="coerce") == FEATURE_PRESENT
        with_age = fit_feature(frame, feature, [*BASE_CONTROLS, COLUMN_AGE_YEARS]) or {}
        rows.append({
            "feature": feature, "apps_with_feature": int(has_feature.sum()),
            "survival_with": frame.loc[has_feature, COLUMN_SURVIVED].mean(),
            "survival_without": frame.loc[~has_feature, COLUMN_SURVIVED].mean(),
            "odds_ratio": base["odds_ratio"], "odds_ratio_low": base["low"], "odds_ratio_high": base["high"],
            "p_value": base["p_value"], "apps_in_model": base["apps"],
            "odds_ratio_with_age": with_age.get("odds_ratio"), "age_odds_ratio_low": with_age.get("low"),
            "age_odds_ratio_high": with_age.get("high"), "apps_in_age_model": with_age.get("apps"),
        })
    return pd.DataFrame(rows, columns=ADJUSTED_COLUMNS).sort_values("odds_ratio", ascending=False, ignore_index=True)


def main() -> None:
    frame = model_frame(pd.read_csv(SURVIVORSHIP_CSV), pd.read_csv(SNAPSHOT_CSV))
    adjusted = adjusted_survival(frame)
    ADJUSTED_CSV.parent.mkdir(parents=True, exist_ok=True)
    adjusted.round(4).to_csv(ADJUSTED_CSV, index=False)
    print(f"[survival-model] {len(adjusted)} features over {len(frame)} apps -> {ADJUSTED_CSV}")


if __name__ == "__main__":
    main()
