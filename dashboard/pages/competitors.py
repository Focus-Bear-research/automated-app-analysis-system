"""Browse and filter the competitor list."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.apps import load_apps
from dashboard.data import APP_REVIEW_STATS_CSV, load_csv

TITLE = "Competitors"
ALL = "All"
EXPORT_FILE_NAME = "focus_bear_competitors.csv"

DISPLAY_COLUMNS = {
    "title": "App",
    "developer": "Developer",
    "Store": "Store",
    "Group": "Group",
    "rating_avg": "Store rating",
    "rating_count": "Ratings",
    "installs_or_users": "Installs",
    "reviews": "Reviews collected",
    "share_negative": "1-2 star share",
    "nd_reviews": "ND reviews",
    "store_url": "Listing",
}


def with_review_stats(apps: pd.DataFrame) -> pd.DataFrame:
    if not APP_REVIEW_STATS_CSV.exists():
        return apps.assign(reviews=pd.NA, share_negative=pd.NA, nd_reviews=pd.NA)
    stats = load_csv(APP_REVIEW_STATS_CSV)[["app_key", "reviews", "share_negative", "nd_reviews"]]
    return apps.merge(stats, on="app_key", how="left")


def filter_apps(apps: pd.DataFrame) -> pd.DataFrame:
    search_box, store_box, group_box = st.columns([3, 2, 2])
    search = search_box.text_input("Search by name")
    store = store_box.selectbox("Store", [ALL, *sorted(apps["Store"].dropna().unique())])
    group = group_box.selectbox("Group", [ALL, *sorted(apps["Group"].unique())])

    if search:
        apps = apps[apps["title"].str.contains(search, case=False, na=False, regex=False)]
    if store != ALL:
        apps = apps[apps["Store"] == store]
    if group != ALL:
        apps = apps[apps["Group"] == group]
    return apps


def render() -> None:
    st.title(TITLE)
    apps = filter_apps(with_review_stats(load_apps()))
    table = (apps[list(DISPLAY_COLUMNS)].rename(columns=DISPLAY_COLUMNS)
             .sort_values("Ratings", ascending=False, na_position="last"))

    st.caption(f"{len(table):,} apps. Click a column header to sort.")
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "Store rating": st.column_config.NumberColumn(format="%.2f"),
            "Ratings": st.column_config.NumberColumn(format="compact"),
            "Installs": st.column_config.NumberColumn(format="compact"),
            "1-2 star share": st.column_config.NumberColumn(format="percent"),
            "Listing": st.column_config.LinkColumn(display_text="Open"),
        },
    )
    st.download_button("Download this list (CSV)", table.to_csv(index=False), EXPORT_FILE_NAME, "text/csv")
