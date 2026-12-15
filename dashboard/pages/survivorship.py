"""Which of the apps studied by Lyngs et al. in 2019 are still in their store."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data import DASHBOARD_DIR, LYNGS_2018_SNAPSHOT_CSV, SURVIVORSHIP_CSV, load_csv, require
from etl.survivorship import (
    ALL_STORES,
    COLUMN_MONTHS_SINCE_UPDATE,
    COLUMN_RATING_2018,
    COLUMN_STATUS,
    COLUMN_STORE,
    COLUMN_USERS_2018,
    MIN_RATINGS_FOR_RATING_BAND,
    MONTHS_SINCE_UPDATE_BANDS,
    RATING_2018_BANDS,
    STATUS_OPERATIONAL,
    USERS_2018_BANDS,
    rated_enough,
    survival_by_band,
    survival_by_feature,
    survival_by_feature_across_stores,
    survival_by_store,
    with_months_since_update,
)

SURVIVAL_ADJUSTED_CSV = DASHBOARD_DIR / "survival_adjusted.csv"
TITLE = "Survivorship"
RECHECK_COMMAND = "python scripts/survivorship_scraper.py"
STATUS_UNKNOWN = "Unknown"
CHECKED_AT_COLUMN = "status_checked_at"

# The original study's coding columns start with their feature cluster.
FEATURE_COLUMN_PREFIXES = ("Block", "Self-tracking", "Goal-advancement", "Reward/punish", "Feature min",
                           "Blacklist", "Whitelist")
MAIN_CATEGORY_COLUMN = "main category"
ALL = "All"
# Rates are shown as whole percentages.
RATE_DECIMALS = 2
# The listing text is only needed for feature validation, not for this page.
SNAPSHOT_COLUMNS_NOT_SHOWN = ["store", "store_id", "description_2018"]


def feature_columns(apps: pd.DataFrame) -> list[str]:
    return [column for column in apps.columns if column.startswith(FEATURE_COLUMN_PREFIXES)]


def render_by_store(apps: pd.DataFrame) -> None:
    rates = survival_by_store(apps)
    overall = rates[rates["group"] == ALL_STORES].iloc[0]
    n_unknown = int((apps[COLUMN_STATUS] == STATUS_UNKNOWN).sum())

    studied, surviving, unknown = st.columns(3)
    studied.metric("Apps in the 2019 study", len(apps))
    surviving.metric("Still listed", f"{overall['survival_rate']:.0%}",
                     f"{overall['low']:.0%}-{overall['high']:.0%} (95% interval)", delta_color="off")
    unknown.metric("Could not be checked", n_unknown)

    chart = px.bar(rates, x="group", y="survival_rate", text=rates["survival_rate"].map("{:.0%}".format),
                   error_y=rates["high"] - rates["survival_rate"],
                   error_y_minus=rates["survival_rate"] - rates["low"],
                   hover_data={"apps": True, "surviving": True},
                   labels={"group": "", "survival_rate": "Still listed"})
    chart.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(chart, width="stretch")
    st.caption(
        "An app counts as still listed when its store page (or, for the App Store, Apple's lookup "
        "service) still returns it. Many Chrome extensions disappeared when Chrome retired its older "
        "extension format, so the Chrome figure reflects that platform change as well as products failing."
    )


def render_by_feature(apps: pd.DataFrame) -> None:
    st.subheader("Do apps with a given feature survive more often?")
    stores = sorted(apps[COLUMN_STORE].dropna().unique())
    store = st.selectbox("Store", stores)
    comparison = survival_by_feature(apps, feature_columns(apps), store)
    if comparison.empty:
        st.info("No feature has enough apps both with and without it in this store to compare.")
        return

    table = comparison[["feature", "apps_with", "survival_with", "apps_without", "survival_without",
                        "difference", "intervals_overlap"]]
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "feature": "Feature (2019 coding)",
            "apps_with": "Apps with it",
            "survival_with": st.column_config.NumberColumn("Still listed, with", format="percent"),
            "apps_without": "Apps without it",
            "survival_without": st.column_config.NumberColumn("Still listed, without", format="percent"),
            "difference": st.column_config.NumberColumn("Difference", format="percent"),
            "intervals_overlap": st.column_config.CheckboxColumn("Could be chance"),
        },
    )
    st.caption(
        "Compared within one store, because stores differ far more than features do. "
        "\"Could be chance\" is ticked when the two 95% intervals overlap. App age is not "
        "controlled for, and features are as coded in 2019, so read this as a prompt for "
        "questions, not as evidence that a feature keeps an app alive."
    )


def render_feature_ranking(apps: pd.DataFrame) -> None:
    st.subheader("Which features lasted?")
    ranking = survival_by_feature_across_stores(apps, feature_columns(apps)).round(RATE_DECIMALS)
    st.dataframe(
        ranking[["feature", "apps", "surviving", "survival_rate", "store_adjusted_difference",
                 "popularity_adjusted_difference"]],
        hide_index=True, width="stretch",
        column_config={
            "feature": st.column_config.TextColumn("Feature (2019 coding)", width="medium"),
            "apps": "Apps", "surviving": "Still listed",
            "survival_rate": st.column_config.NumberColumn("Survival", format="percent"),
            "store_adjusted_difference": st.column_config.NumberColumn("Vs apps without it", format="percent"),
            "popularity_adjusted_difference": st.column_config.NumberColumn(
                "Vs equally popular apps", format="percent"),
        },
    )
    st.caption(
        "\"Vs apps without it\" is the survival gap within each store, averaged across stores, so a "
        "feature is not marked down for being common on the Chrome Web Store, where most extensions vanished. "
        "\"Vs equally popular apps\" also compares only apps with a similar number of ratings in 2018: "
        "apps with reward features were already about ten times more popular then, and popular apps survive."
    )


def render_band_chart(rates: pd.DataFrame, axis_label: str) -> None:
    chart = px.bar(rates, x="group", y="survival_rate", text=rates["survival_rate"].map("{:.0%}".format),
                   error_y=rates["high"] - rates["survival_rate"],
                   error_y_minus=rates["survival_rate"] - rates["low"],
                   hover_data={"apps": True, "surviving": True},
                   labels={"group": axis_label, "survival_rate": "Still listed"})
    chart.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(chart, width="stretch")


def render_2018_signals(apps: pd.DataFrame) -> None:
    st.subheader("Could you have told in 2018 which apps would last?")
    stores = sorted(apps[COLUMN_STORE].dropna().unique())
    store = st.selectbox("Store  ", [ALL, *stores])
    shown = apps if store == ALL else apps[apps[COLUMN_STORE] == store]

    users_tab, rating_tab, update_tab = st.tabs(["Users in 2018", "Star rating in 2018", "Last updated"])
    with users_tab:
        render_band_chart(survival_by_band(shown, COLUMN_USERS_2018, USERS_2018_BANDS), "Users or installs, August 2018")
        st.caption("Google Play installs and Chrome Web Store users. The App Store never published user numbers.")
    with rating_tab:
        render_band_chart(survival_by_band(rated_enough(shown), COLUMN_RATING_2018, RATING_2018_BANDS),
                          "Average rating, August 2018")
        st.caption(
            f"Only apps with at least {MIN_RATINGS_FOR_RATING_BAND} ratings in 2018; half the apps had "
            "fewer than 11, where an average means little."
        )
    with update_tab:
        render_band_chart(survival_by_band(shown, COLUMN_MONTHS_SINCE_UPDATE, MONTHS_SINCE_UPDATE_BANDS),
                          "Time since the app's last update, as of August 2018")
    st.caption(
        "From the store data the study's authors scraped in August 2018 and published with the paper. "
        "Bars show the share of apps in each band that are still listed, with 95% intervals."
    )


def render_app_list(apps: pd.DataFrame) -> None:
    st.subheader("Which apps?")
    status_box, store_box, category_box = st.columns(3)
    status = status_box.selectbox("Status", [STATUS_OPERATIONAL, *sorted(set(apps[COLUMN_STATUS]) - {STATUS_OPERATIONAL})])
    store = store_box.selectbox("Store ", [ALL, *sorted(apps[COLUMN_STORE].dropna().unique())])
    category = category_box.selectbox("Main category", [ALL, *sorted(apps[MAIN_CATEGORY_COLUMN].dropna().unique())])

    listed = apps[apps[COLUMN_STATUS] == status]
    if store != ALL:
        listed = listed[listed[COLUMN_STORE] == store]
    if category != ALL:
        listed = listed[listed[MAIN_CATEGORY_COLUMN] == category]
    st.caption(f"{len(listed)} apps.")
    st.dataframe(
        listed[["title", COLUMN_STORE, MAIN_CATEGORY_COLUMN, "url"]], hide_index=True, width="stretch",
        column_config={"title": "App", COLUMN_STORE: "Store", MAIN_CATEGORY_COLUMN: "Main category",
                       "url": st.column_config.LinkColumn("2019 listing", display_text="Open")},
    )


def render_adjusted() -> None:
    if not SURVIVAL_ADJUSTED_CSV.exists():
        return
    st.subheader("Holding store, popularity and upkeep equal")
    adjusted = load_csv(SURVIVAL_ADJUSTED_CSV)
    st.dataframe(
        adjusted[["feature", "apps_with_feature", "survival_with", "survival_without", "odds_ratio", "odds_ratio_low",
                  "odds_ratio_high", "p_value"]],
        hide_index=True, width="stretch",
        column_config={
            "feature": "Feature (2019 coding)", "apps_with_feature": "Apps with it",
            "survival_with": st.column_config.NumberColumn("Survival with it", format="percent"),
            "survival_without": st.column_config.NumberColumn("Survival without it", format="percent"),
            "odds_ratio": st.column_config.NumberColumn("Adjusted odds ratio", format="%.2f"),
            "odds_ratio_low": st.column_config.NumberColumn("Low", format="%.2f"),
            "odds_ratio_high": st.column_config.NumberColumn("High", format="%.2f"),
            "p_value": st.column_config.NumberColumn("p", format="%.2f"),
        },
    )
    st.caption(
        "One logistic regression per feature: survived to today against the feature, the store, the number of "
        "ratings in 2018 and months since the last update in 2018. An odds ratio above 1 means apps with the "
        "feature were more likely to survive than otherwise similar apps; an interval that includes 1 means the "
        "data cannot tell. With about 30 features tested, one or two would fall below p = 0.05 by chance alone."
    )


def render() -> None:
    st.title(TITLE)
    require(SURVIVORSHIP_CSV, RECHECK_COMMAND)
    apps = load_csv(SURVIVORSHIP_CSV)
    if CHECKED_AT_COLUMN in apps.columns:
        st.caption(f"Store listings last checked {apps[CHECKED_AT_COLUMN].iloc[0][:10]}.")
    render_by_store(apps)
    st.divider()
    if LYNGS_2018_SNAPSHOT_CSV.exists():
        snapshot = load_csv(LYNGS_2018_SNAPSHOT_CSV).drop(columns=SNAPSHOT_COLUMNS_NOT_SHOWN)
        apps = with_months_since_update(apps.merge(snapshot, on="url", how="left"))
        render_2018_signals(apps)
        st.divider()
    render_feature_ranking(apps)
    render_adjusted()
    render_by_feature(apps)
    st.divider()
    render_app_list(apps)
