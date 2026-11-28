"""Which features competitors advertise, by competitor group."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.apps import load_apps
from dashboard.data import CURATED_DIR, load_csv, require
from llm.feature_registry import HEURISTIC_FEATURES, LYNGS_CLUSTERS

TITLE = "Features"
FEATURE_FLAGS_CSV = CURATED_DIR / "features_matrix_flags.csv"
BUILD_COMMAND = "python -m etl.build_feature_matrix"
MIN_APPS_PER_GROUP = 10
FEATURE_PRESENT = 1


def display_name(feature: str) -> str:
    return feature.replace("_", " ").capitalize()


def load_flags() -> pd.DataFrame:
    flags = load_csv(FEATURE_FLAGS_CSV)
    apps = load_apps()[["app_key", "title", "Store", "Group", "rating_count", "store_url"]]
    return flags.merge(apps, on="app_key", how="inner")


def render_prevalence(flags: pd.DataFrame) -> None:
    st.subheader("Share of apps advertising each feature, by group")
    big_groups = flags["Group"].value_counts().loc[lambda counts: counts >= MIN_APPS_PER_GROUP].index
    # mean() skips blanks, so apps with no evidence either way do not count as lacking the feature.
    prevalence = flags[flags["Group"].isin(big_groups)].groupby("Group")[list(HEURISTIC_FEATURES)].mean()
    prevalence = prevalence.rename(columns=display_name).T
    chart = px.imshow(prevalence, aspect="auto", text_auto=".0%", color_continuous_scale="Blues", zmin=0, zmax=1,
                      labels={"x": "", "y": "", "color": "Share of apps"})
    chart.update_layout(height=640, coloraxis_showscale=False)
    st.plotly_chart(chart, width="stretch")


def render_feature_apps(flags: pd.DataFrame) -> None:
    st.subheader("Which apps have it?")
    feature = st.selectbox("Feature", [*HEURISTIC_FEATURES, *LYNGS_CLUSTERS], format_func=display_name)
    with_feature = flags[flags[feature] == FEATURE_PRESENT].sort_values("rating_count", ascending=False)
    st.caption(f"{len(with_feature):,} of {flags[feature].notna().sum():,} apps.")
    st.dataframe(
        with_feature[["title", "Store", "Group", "rating_count", "store_url"]], hide_index=True, width="stretch",
        column_config={"title": "App", "rating_count": st.column_config.NumberColumn("Ratings", format="compact"),
                       "store_url": st.column_config.LinkColumn("Listing", display_text="Open")},
    )


def render() -> None:
    st.title(TITLE)
    require(FEATURE_FLAGS_CSV, BUILD_COMMAND)
    flags = load_flags()
    st.info(
        "Features are detected by keyword rules over each app's store listing and website, so this shows "
        "what apps **say** they do. On a spot check the rules were right for 80-93% of flagged apps, and "
        "against the 14 apps hand-coded by Lyngs et al. only the reward/punishment cluster clearly beat "
        "guessing. A missing flag means the listing doesn't mention it, not that the app lacks it. "
        "Details: docs/feature_validation.md."
    )
    render_prevalence(flags)
    render_feature_apps(flags)
