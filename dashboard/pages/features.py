"""Which features competitors advertise, by competitor group."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.apps import load_apps
from dashboard.data import CURATED_DIR, PRAISED_FEATURES_CSV, load_csv, require
from etl.praised_features import HIGH_RATING_THRESHOLD, MIN_REVIEWS_PER_APP
from llm.feature_registry import HEURISTIC_FEATURES, LYNGS_CLUSTERS

TITLE = "Features"
FEATURE_FLAGS_CSV = CURATED_DIR / "features_matrix_flags.csv"
BUILD_COMMAND = "python -m etl.build_feature_matrix"
MIN_APPS_PER_GROUP = 10
FEATURE_PRESENT = 1
EXPORT_FILE_NAME = "feature_matrix.csv"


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
    chart.update_layout(height=700, coloraxis_showscale=False)
    chart.update_xaxes(side="top")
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


def render_praised_features() -> None:
    st.subheader("What reviewers praise in highly rated apps")
    praised = load_csv(PRAISED_FEATURES_CSV)
    praised = praised.assign(Feature=praised["feature"].map(display_name))
    chart = px.bar(praised.sort_values("mean_app_share"), x="mean_app_share", y="Feature", orientation="h",
                   text=praised.sort_values("mean_app_share")["mean_app_share"].map("{:.1%}".format),
                   hover_data={"positive_mentions": True, "most_praised_apps": True},
                   labels={"mean_app_share": "Share of a typical app's 4-5 star reviews that mention it", "Feature": ""})
    chart.update_xaxes(tickformat=".0%")
    chart.update_layout(height=620)
    st.plotly_chart(chart, width="stretch")
    st.dataframe(
        praised[["Feature", "mean_app_share", "positive_share", "negative_share", "praise_to_complaint_ratio", "most_praised_apps"]],
        hide_index=True, width="stretch",
        column_config={
            "mean_app_share": st.column_config.NumberColumn("Typical app, 4-5 stars", format="percent"),
            "positive_share": st.column_config.NumberColumn("All 4-5 star reviews", format="percent"),
            "negative_share": st.column_config.NumberColumn("In 1-2 star reviews", format="percent"),
            "praise_to_complaint_ratio": st.column_config.NumberColumn("Praise : complaint", format="%.1f"),
            "most_praised_apps": "Most praised for it",
        },
    )
    st.caption(
        f"English 4-5 star reviews of blockers, timers, habit, planner and ADHD apps averaging {HIGH_RATING_THRESHOLD} stars or more over at least "
        f"{MIN_REVIEWS_PER_APP} reviews, against 1-2 star reviews of every app. A ratio above 1 means the "
        "feature comes up more in praise than in complaints; below 1, it is more often what people are "
        "unhappy about. Mentions are found by keyword rules, so read the ranking, not the decimals."
    )


def render() -> None:
    st.title(TITLE)
    require(FEATURE_FLAGS_CSV, BUILD_COMMAND)
    flags = load_flags()
    if flags.empty:
        st.info("No apps match the sidebar filters.")
        return
    st.download_button("Download the feature table for these apps (CSV)", flags.to_csv(index=False), EXPORT_FILE_NAME, "text/csv")
    st.info(
        "Features are read from each app's store listing and website by Claude Sonnet 5.5, with the four Lyngs "
        "clusters coded by Jev and Sonnet, so this shows what apps **say** they do. Against the hand coding of 188 "
        "apps by Lyngs et al. the clusters agree 92% of the time (kappa 0.84) and the features 88% (kappa 0.74). "
        "A missing flag means the listing doesn't mention it, not that the app lacks it. "
        "Details: docs/lyngs_comparison.md."
    )
    if PRAISED_FEATURES_CSV.exists():
        render_praised_features()
    render_prevalence(flags)
    render_feature_apps(flags)
