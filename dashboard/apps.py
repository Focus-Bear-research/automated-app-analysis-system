"""The competitor app list, shaped for display."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.data import APP_TAXONOMY_CSV, APPS_CSV, load_csv

STORE_DISPLAY_NAMES = {"playstore": "Google Play", "appstore": "App Store", "chromews": "Chrome Web Store"}
GROUP_DISPLAY_NAMES = {
    "app_blocker": "App & site blockers",
    "focus_timer": "Focus timers",
    "habit_routine": "Habits & routines",
    "planner_todo": "Planners & to-dos",
    "adhd": "ADHD-specific",
    "meditation_wellbeing": "Meditation & wellbeing",
    "parental_control": "Parental controls",
    "other": "Other",
}
UNGROUPED = "Not grouped"
ALL = "All"
# Sidebar filters chosen once and applied on every page that lists apps.
FILTER_KEY_GROUP = "filter_app_type"
FILTER_KEY_STORE = "filter_store"


def load_apps() -> pd.DataFrame:
    """Every relevant app with its app type, narrowed to the sidebar's app-type and store filters."""
    apps = load_csv(APPS_CSV).copy()
    groups = load_csv(APP_TAXONOMY_CSV)[["app_key", "app_type"]].rename(columns={"app_type": "group"}).drop_duplicates("app_key")
    apps = apps.merge(groups, on="app_key", how="left")
    apps["Store"] = apps["store"].map(STORE_DISPLAY_NAMES).fillna(apps["store"])
    apps["Group"] = apps["group"].map(GROUP_DISPLAY_NAMES).fillna(UNGROUPED)
    # Stores without a public install count (App Store) record 0.
    apps["installs_or_users"] = apps["installs_or_users"].where(apps["installs_or_users"] > 0)
    apps["rating_avg"] = apps["rating_avg"].where(apps["rating_count"] > 0)
    return apply_sidebar_filters(apps)


def apply_sidebar_filters(apps: pd.DataFrame) -> pd.DataFrame:
    for column, key in (("Group", FILTER_KEY_GROUP), ("Store", FILTER_KEY_STORE)):
        chosen = st.session_state.get(key, ALL)
        if chosen != ALL:
            apps = apps[apps[column] == chosen]
    return apps


def render_sidebar_filters() -> None:
    st.sidebar.divider()
    st.sidebar.selectbox("App type", [ALL, *GROUP_DISPLAY_NAMES.values()], key=FILTER_KEY_GROUP)
    st.sidebar.selectbox("Store", [ALL, *STORE_DISPLAY_NAMES.values()], key=FILTER_KEY_STORE)
    st.sidebar.caption("Applies to the pages that list apps: Overview, Competitors and Features.")
