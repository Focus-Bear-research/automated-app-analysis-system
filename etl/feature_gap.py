"""What competitors offer that Focus Bear does not, and the reverse.

For every feature, Lyngs cluster and extended mechanism: whether Focus Bear
has it (on any of its store listings), what share of competitors have it, and
how reviewers of highly rated apps talk about it.

    python -m etl.feature_gap

Focus Bear's own labels come from the same models as the competitors' and are
read from its store listings and website, so a feature the listings do not
mention shows as missing even if the product has it.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from llm.app_taxonomy import COL_APP_TYPE, COL_IN_SCOPE, AppType, ExtendedMechanism
from llm.feature_registry import COL_APP_KEY, COL_FEATURE, LyngsCluster

CURATED_DIR = Path("data/curated")
DASHBOARD_DIR = Path("data/dashboard")
FEATURES_LONG_CSV = CURATED_DIR / "features_long.csv"
APP_TAXONOMY_CSV = CURATED_DIR / "app_taxonomy.csv"
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
OWN_FEATURES_LLM_CSV = CURATED_DIR / "own_features_llm.csv"
OWN_LYNGS_CODER_CSV = CURATED_DIR / "own_features_lyngs_coder.csv"
OWN_TAXONOMY_CSV = CURATED_DIR / "own_app_taxonomy.csv"
PRAISED_FEATURES_CSV = DASHBOARD_DIR / "praised_features.csv"
FEATURE_GAP_CSV = DASHBOARD_DIR / "focus_bear_feature_gap.csv"

# The app types Focus Bear competes with directly; meditation and parental-control apps are a different purchase.
DIRECT_COMPETITOR_TYPES = frozenset({AppType.APP_BLOCKER, AppType.FOCUS_TIMER, AppType.HABIT_ROUTINE,
                                     AppType.PLANNER_TODO, AppType.ADHD})
TOP_COMPETITOR_COUNT = 20
FEATURE_PRESENT = 1
LLM_STATUS_PRESENT = "present"
# A browser extension is a platform, not something to build or skip.
NOT_A_PRODUCT_FEATURE = frozenset({"browser_extension"})

KIND_FEATURE, KIND_CLUSTER, KIND_MECHANISM = "feature", "lyngs_cluster", "mechanism"
CLUSTERS = [cluster.value for cluster in LyngsCluster]
MECHANISMS = [mechanism.value for mechanism in ExtendedMechanism]
GAP_COLUMNS = ["feature", "kind", "focus_bear_has", "share_all_competitors", "share_direct_competitors",
               "share_top_direct_competitors", "praise_to_complaint_ratio", "positive_mentions"]


def competitor_flags(features_long: pd.DataFrame, taxonomy: pd.DataFrame) -> pd.DataFrame:
    """One row per competitor, one 0/1 column per feature, cluster and mechanism (blank where unlabelled)."""
    flags = features_long.pivot_table(index=COL_APP_KEY, columns=COL_FEATURE, values="flag", aggfunc="max")
    relevant = taxonomy[taxonomy[COL_IN_SCOPE] == FEATURE_PRESENT].set_index(COL_APP_KEY)
    return flags.join(relevant[[COL_APP_TYPE, *MECHANISMS]], how="inner")


def own_flags(own_features: pd.DataFrame, own_clusters: pd.DataFrame, own_taxonomy: pd.DataFrame) -> pd.Series:
    """True where any of Focus Bear's listings has the feature."""
    features = own_features.assign(flag=own_features["llm_status"] == LLM_STATUS_PRESENT).groupby(COL_FEATURE)["flag"].any()
    clusters = own_clusters.groupby(COL_FEATURE)["predicted_flag"].max() == FEATURE_PRESENT
    mechanisms = own_taxonomy[MECHANISMS].max() == FEATURE_PRESENT
    # The Lyngs coder is the validated source for the four clusters, so it replaces the extractor's answer.
    return pd.concat([features.drop(index=CLUSTERS, errors="ignore"), clusters, mechanisms])


def kind_of(feature: str) -> str:
    if feature in CLUSTERS:
        return KIND_CLUSTER
    return KIND_MECHANISM if feature in MECHANISMS else KIND_FEATURE


def feature_gap(competitors: pd.DataFrame, rating_counts: pd.Series, own: pd.Series, praise: pd.DataFrame) -> pd.DataFrame:
    direct = competitors[competitors[COL_APP_TYPE].isin(DIRECT_COMPETITOR_TYPES)]
    top_direct = direct.loc[rating_counts.reindex(direct.index).fillna(0).nlargest(TOP_COMPETITOR_COUNT).index]
    praise_by_feature = praise.set_index("feature")
    rows = [
        {"feature": feature, "kind": kind_of(feature), "focus_bear_has": bool(has_it),
         # mean() skips blanks, so an app with no label for a feature does not count as lacking it.
         "share_all_competitors": competitors[feature].mean(),
         "share_direct_competitors": direct[feature].mean(),
         "share_top_direct_competitors": top_direct[feature].mean(),
         "praise_to_complaint_ratio": praise_by_feature["praise_to_complaint_ratio"].get(feature),
         "positive_mentions": praise_by_feature["positive_mentions"].get(feature)}
        for feature, has_it in own.items() if feature in competitors.columns and feature not in NOT_A_PRODUCT_FEATURE
    ]
    return pd.DataFrame(rows, columns=GAP_COLUMNS).sort_values("share_direct_competitors", ascending=False, ignore_index=True)


def main() -> None:
    competitors = competitor_flags(pd.read_csv(FEATURES_LONG_CSV), pd.read_csv(APP_TAXONOMY_CSV))
    rating_counts = pd.read_csv(APPS_CSV, usecols=[COL_APP_KEY, "rating_count"]).set_index(COL_APP_KEY)["rating_count"]
    own = own_flags(pd.read_csv(OWN_FEATURES_LLM_CSV), pd.read_csv(OWN_LYNGS_CODER_CSV), pd.read_csv(OWN_TAXONOMY_CSV))
    gap = feature_gap(competitors, rating_counts, own, pd.read_csv(PRAISED_FEATURES_CSV))
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    gap.round(4).to_csv(FEATURE_GAP_CSV, index=False)
    print(f"[feature-gap] {len(gap)} rows over {len(competitors)} competitors -> {FEATURE_GAP_CSV}")


if __name__ == "__main__":
    main()
