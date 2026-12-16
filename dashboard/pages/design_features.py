"""Specific design features: how common each is, whether Focus Bear has it, and what it goes with."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.data import DASHBOARD_DIR, load_csv, require

TITLE = "Design features"
OUTCOMES_CSV = DASHBOARD_DIR / "fine_feature_outcomes.csv"
SCORE_CSV = DASHBOARD_DIR / "review_recommendation_score.csv"
BUILD_COMMAND = "python -m llm.fine_features --apps data/curated/apps_all_clean.csv --web data/curated/websites.csv " \
                "--out data/curated/features_fine.csv && python -m etl.fine_feature_outcomes"
REVIEW_CITATION = ("Monge Roffarello & De Russis (2023), Achieving Digital Wellbeing Through Digital Self-control Tools: "
                   "A Systematic Review and Meta-analysis, ACM TOCHI 30(4)")
FEATURE_COLUMNS = ["feature", "review_section", "focus_bear_has", "apps_with_feature", "share_of_apps", "share_self_control_tools",
                   "popularity_ratio", "rating_difference", "bypass_difference", "holds_after_correction"]


def display_feature(feature: str) -> str:
    return feature.replace("_", " ").capitalize()


def render_features(outcomes: pd.DataFrame) -> None:
    scope = st.radio("Compare among", outcomes["scope"].unique(), horizontal=True)
    only_recommended = st.toggle("Only features the review recommends", value=False)
    shown = outcomes[outcomes["scope"] == scope]
    shown = shown[shown["review_section"].notna()] if only_recommended else shown
    st.dataframe(
        shown[FEATURE_COLUMNS].assign(feature=shown["feature"].map(display_feature)).sort_values("share_self_control_tools", ascending=False),
        hide_index=True, width="stretch",
        column_config={
            "feature": "Feature", "review_section": "Review section", "focus_bear_has": "Focus Bear has it",
            "apps_with_feature": "Apps with it",
            "share_of_apps": st.column_config.NumberColumn("Share of these apps", format="percent"),
            "share_self_control_tools": st.column_config.NumberColumn("Share of blockers and focus timers", format="percent"),
            "popularity_ratio": st.column_config.NumberColumn("Times as many ratings", format="%.2f"),
            "rating_difference": st.column_config.NumberColumn("Stars difference", format="%+.2f"),
            "bypass_difference": st.column_config.NumberColumn("Bypass-complaint difference", format="%+.2f"),
            "holds_after_correction": "Holds after correcting for many tests",
        },
    )


def render() -> None:
    st.title(TITLE)
    require(OUTCOMES_CSV, BUILD_COMMAND)
    st.caption(
        f"Coded by Sonnet from each app's listing, website and store screenshots. Features with a review section come from {REVIEW_CITATION}. "
        "Comparisons hold store and app type equal (and popularity, for stars and bypass complaints). They are associations in one "
        "snapshot: bigger apps can afford more features, so a feature going with popularity does not show it causes it. "
        "Empty cells mean too few apps have the feature to estimate anything."
    )
    render_features(load_csv(OUTCOMES_CSV))
    st.subheader("Meeting more of the review's recommendations")
    st.dataframe(load_csv(SCORE_CSV), hide_index=True, width="stretch",
                 column_config={"scope": "Apps", "outcome": "Outcome", "apps": "Apps in model",
                                "effect": st.column_config.NumberColumn("Per extra recommendation met", format="%.3f"),
                                "effect_low": st.column_config.NumberColumn("Low", format="%.3f"),
                                "effect_high": st.column_config.NumberColumn("High", format="%.3f"),
                                "p_value": st.column_config.NumberColumn("p", format="%.3f")})
