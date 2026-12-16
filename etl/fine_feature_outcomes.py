"""Do the specific design features go with more popular, better rated or less bypassed apps?

    python -m etl.fine_feature_outcomes

For each feature coded by llm/fine_features.py this reports how common it is,
whether Focus Bear has it, and how apps with it compare on:

* popularity: the number of store ratings (the one size measure all three stores publish);
* satisfaction: the store's average rating, for apps with enough ratings to trust it;
* bypass complaints: the share of an app's bad reviews saying it is too easy to get around.

Each comparison is also adjusted for store and app type, and satisfaction for
popularity too, with one regression per feature. It is made twice: over every
app, and over app blockers alone, where most of these features live and where
the comparison is like with like. It then does the same for the number of
review-recommended features an app has.

These are associations in one snapshot of store data. Big apps can afford more
features, so a feature going with popularity does not show that it causes it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from llm.app_taxonomy import COL_APP_TYPE, AppType
from llm.fine_features import FEATURE_SPECS, REVIEW_RECOMMENDED, FineFeature
from llm.lyngs_coder import COL_ERROR

CURATED_DIR = Path("data/curated")
DASHBOARD_DIR = Path("data/dashboard")
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
APP_TAXONOMY_CSV = CURATED_DIR / "app_taxonomy.csv"
FINE_FEATURES_CSV = CURATED_DIR / "features_fine.csv"
OWN_FINE_FEATURES_CSV = CURATED_DIR / "own_features_fine.csv"
COMPLAINTS_CSV = CURATED_DIR / "competitor_complaints_summary.csv"
OUTCOMES_CSV = DASHBOARD_DIR / "fine_feature_outcomes.csv"
SCORE_CSV = DASHBOARD_DIR / "review_recommendation_score.csv"

COL_APP_KEY = "app_key"
COL_STORE = "store"
COL_RATING_COUNT = "rating_count"
COL_RATING_AVG = "rating_avg"
COL_LOG_RATINGS = "log_rating_count"
COL_BYPASS_SHARE = "bypass_complaint_share"
COL_SCORE = "recommendations_met"
COL_SELF_CONTROL_TOOL = "is_self_control_tool"
COL_SCOPE = "scope"
SCOPE_ALL, SCOPE_BLOCKERS, SCOPE_SELF_CONTROL = "all apps", "app blockers", "self-control tools"
THEME_BYPASS = "too_easy_to_bypass"

# The app types whose main job is the user's own self-control: the tools the review is about.
SELF_CONTROL_TYPES = frozenset({AppType.APP_BLOCKER.value, AppType.FOCUS_TIMER.value})
# A store average over a handful of ratings is noise.
MIN_RATINGS_FOR_SATISFACTION = 50
# Fewer apps than this with (or without) a feature gives an estimate too unstable to report.
MIN_APPS_PER_GROUP = 15
CONFIDENCE_Z = 1.96
SIGNIFICANCE_LEVEL = 0.05
FEATURE_PRESENT = 1

OUTCOME_COLUMNS = [
    COL_SCOPE, "feature", "review_section", "focus_bear_has", "apps_with_feature", "share_of_apps", "share_self_control_tools",
    "median_ratings_with", "median_ratings_without", "popularity_ratio", "popularity_ratio_low", "popularity_ratio_high",
    "popularity_p", "mean_rating_with", "mean_rating_without", "rating_difference", "rating_difference_low",
    "rating_difference_high", "rating_p", "bypass_share_with", "bypass_share_without", "bypass_difference", "bypass_p",
    "apps_with_complaint_data", "holds_after_correction",
]
SCORE_COLUMNS = ["scope", "outcome", "apps", "effect", "effect_low", "effect_high", "p_value"]


def load_apps(apps_csv: Path, taxonomy_csv: Path, fine_csv: Path, complaints_csv: Path) -> pd.DataFrame:
    """One row per labelled app: its fine features, store, type and the three outcomes."""
    fine = pd.read_csv(fine_csv)
    fine = fine[fine[COL_ERROR].fillna("") == ""]
    apps = pd.read_csv(apps_csv, usecols=[COL_APP_KEY, COL_STORE, COL_RATING_COUNT, COL_RATING_AVG])
    taxonomy = pd.read_csv(taxonomy_csv, usecols=[COL_APP_KEY, COL_APP_TYPE])
    complaints = pd.read_csv(complaints_csv)
    bypass = complaints[complaints["theme"] == THEME_BYPASS].set_index(COL_APP_KEY)["share"]
    # An app with coded complaints but none about bypassing has a share of zero, not a missing one.
    bypass = bypass.reindex(complaints[COL_APP_KEY].unique(), fill_value=0.0).rename(COL_BYPASS_SHARE)
    merged = fine.merge(apps, on=COL_APP_KEY).merge(taxonomy, on=COL_APP_KEY).merge(bypass, left_on=COL_APP_KEY, right_index=True, how="left")
    merged[COL_LOG_RATINGS] = np.log1p(merged[COL_RATING_COUNT].fillna(0))
    merged[COL_SCORE] = merged[[feature.value for feature in REVIEW_RECOMMENDED]].sum(axis=1)
    merged[COL_SELF_CONTROL_TOOL] = merged[COL_APP_TYPE].isin(SELF_CONTROL_TYPES)
    return merged


def adjusted_effect(apps: pd.DataFrame, predictor: str, outcome: str, extra_controls: tuple[str, ...] = ()) -> dict[str, float]:
    """Coefficient of the predictor on the outcome, holding store and app type (and any extra controls) equal.

    Empty when too few apps have, or lack, a 0/1 predictor.
    """
    rows = apps.dropna(subset=[outcome, predictor])
    is_flag = set(rows[predictor].unique()) <= {0, FEATURE_PRESENT}
    if is_flag and min((rows[predictor] == FEATURE_PRESENT).sum(), (rows[predictor] != FEATURE_PRESENT).sum()) < MIN_APPS_PER_GROUP:
        return {}
    dummies = pd.get_dummies(rows[[COL_STORE, COL_APP_TYPE]], drop_first=True, dtype=float)
    design = sm.add_constant(pd.concat([rows[[predictor, *extra_controls]].astype(float), dummies], axis=1))
    # Robust errors: rating counts and shares are far from evenly spread.
    fit = sm.OLS(rows[outcome].astype(float), design).fit(cov_type="HC3")
    estimate, error = fit.params[predictor], fit.bse[predictor]
    return {"effect": estimate, "low": estimate - CONFIDENCE_Z * error, "high": estimate + CONFIDENCE_Z * error,
            "p": fit.pvalues[predictor], "apps": len(rows)}


def rated_enough(apps: pd.DataFrame) -> pd.DataFrame:
    return apps[apps[COL_RATING_COUNT] >= MIN_RATINGS_FOR_SATISFACTION]


def feature_row(apps: pd.DataFrame, feature: FineFeature, own_has: bool | None) -> dict[str, object]:
    has = apps[feature.value] == FEATURE_PRESENT
    rated, complained = rated_enough(apps), apps.dropna(subset=[COL_BYPASS_SHARE])
    popularity = adjusted_effect(apps, feature.value, COL_LOG_RATINGS)
    rating = adjusted_effect(rated, feature.value, COL_RATING_AVG, (COL_LOG_RATINGS,))
    bypass = adjusted_effect(complained, feature.value, COL_BYPASS_SHARE, (COL_LOG_RATINGS,))
    rated_has, complained_has = rated[feature.value] == FEATURE_PRESENT, complained[feature.value] == FEATURE_PRESENT
    return {
        "feature": feature.value, "review_section": FEATURE_SPECS[feature].review_section, "focus_bear_has": own_has,
        "apps_with_feature": int(has.sum()), "share_of_apps": has.mean(),
        "share_self_control_tools": has[apps[COL_SELF_CONTROL_TOOL]].mean(),
        "median_ratings_with": apps.loc[has, COL_RATING_COUNT].median(), "median_ratings_without": apps.loc[~has, COL_RATING_COUNT].median(),
        # The model is on log ratings, so the exponent of its coefficient is "times as many ratings".
        "popularity_ratio": np.exp(popularity["effect"]) if popularity else None,
        "popularity_ratio_low": np.exp(popularity["low"]) if popularity else None,
        "popularity_ratio_high": np.exp(popularity["high"]) if popularity else None,
        "popularity_p": popularity.get("p"),
        "mean_rating_with": rated.loc[rated_has, COL_RATING_AVG].mean(), "mean_rating_without": rated.loc[~rated_has, COL_RATING_AVG].mean(),
        "rating_difference": rating.get("effect"), "rating_difference_low": rating.get("low"),
        "rating_difference_high": rating.get("high"), "rating_p": rating.get("p"),
        "bypass_share_with": complained.loc[complained_has, COL_BYPASS_SHARE].mean(),
        "bypass_share_without": complained.loc[~complained_has, COL_BYPASS_SHARE].mean(),
        "bypass_difference": bypass.get("effect"), "bypass_p": bypass.get("p"), "apps_with_complaint_data": int(complained_has.sum()),
    }


def benjamini_hochberg(p_values: pd.Series, level: float = SIGNIFICANCE_LEVEL) -> pd.Series:
    """Which results survive testing many features at once (false discovery rate held at the level)."""
    tested = p_values.dropna().sort_values()
    thresholds = level * np.arange(1, len(tested) + 1) / len(tested)
    passing = tested.to_numpy() <= thresholds
    cutoff = tested.to_numpy()[passing].max() if passing.any() else -1.0
    return (p_values <= cutoff).fillna(False)


def scoped(apps: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {SCOPE_ALL: apps, SCOPE_BLOCKERS: apps[apps[COL_APP_TYPE] == AppType.APP_BLOCKER.value],
            SCOPE_SELF_CONTROL: apps[apps[COL_SELF_CONTROL_TOOL]]}


def feature_outcomes(apps: pd.DataFrame, own: pd.Series | None, scope: str = SCOPE_ALL) -> pd.DataFrame:
    """One row per feature for the apps given; the correction for many tests is made within them."""
    rows = [feature_row(apps, feature, bool(own[feature.value]) if own is not None else None) for feature in FineFeature]
    table = pd.DataFrame(rows).assign(**{COL_SCOPE: scope})
    all_p_values = pd.concat([table["popularity_p"], table["rating_p"], table["bypass_p"]], ignore_index=True)
    survives = benjamini_hochberg(all_p_values).to_numpy().reshape(3, len(table))
    labels = np.array(["popularity", "rating", "bypass"])
    table["holds_after_correction"] = [", ".join(labels[survives[:, row]]) for row in range(len(table))]
    return table[OUTCOME_COLUMNS]


def score_outcomes(apps: pd.DataFrame) -> pd.DataFrame:
    """Does meeting one more of the review's recommendations go with each outcome, for all apps and for self-control tools?"""
    rows = []
    for scope, subset in scoped(apps).items():
        outcomes = (
            ("ratings count (times as many)", subset, COL_LOG_RATINGS, ()),
            ("average rating (stars)", rated_enough(subset), COL_RATING_AVG, (COL_LOG_RATINGS,)),
            ("bypass complaints (share of bad reviews)", subset.dropna(subset=[COL_BYPASS_SHARE]), COL_BYPASS_SHARE, (COL_LOG_RATINGS,)),
        )
        for outcome_name, frame, outcome, controls in outcomes:
            effect = adjusted_effect(frame, COL_SCORE, outcome, controls)
            is_ratio = outcome == COL_LOG_RATINGS
            convert = np.exp if is_ratio else (lambda value: value)
            rows.append({"scope": scope, "outcome": outcome_name, "apps": effect["apps"], "effect": convert(effect["effect"]),
                         "effect_low": convert(effect["low"]), "effect_high": convert(effect["high"]), "p_value": effect["p"]})
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def own_flags(own_fine_csv: Path) -> pd.Series | None:
    """Focus Bear has a feature when any of its own listings shows it."""
    if not own_fine_csv.exists():
        return None
    return pd.read_csv(own_fine_csv)[[feature.value for feature in FineFeature]].max()


def main() -> None:
    apps = load_apps(APPS_CSV, APP_TAXONOMY_CSV, FINE_FEATURES_CSV, COMPLAINTS_CSV)
    own = own_flags(OWN_FINE_FEATURES_CSV)
    subsets = scoped(apps)
    outcomes = pd.concat([feature_outcomes(subsets[scope], own, scope) for scope in (SCOPE_ALL, SCOPE_BLOCKERS)], ignore_index=True)
    scores = score_outcomes(apps)
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    outcomes.to_csv(OUTCOMES_CSV, index=False)
    scores.to_csv(SCORE_CSV, index=False)
    print(f"[fine-feature-outcomes] {len(apps)} apps, {len(FineFeature)} features -> {OUTCOMES_CSV}, {SCORE_CSV}")
    print(outcomes[[COL_SCOPE, "feature", "apps_with_feature", "share_self_control_tools", "popularity_ratio", "rating_difference",
                    "bypass_difference", "holds_after_correction"]].round(3).to_string(index=False))
    print(scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
