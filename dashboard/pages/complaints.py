"""Why users leave competitors: complaint themes in 1-2 star reviews."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data import COMPLAINTS_BY_APP_CSV, COMPLAINTS_MARKET_CSV, load_csv, require
from etl.complaint_summary import MIN_APP_BAD_REVIEWS_FOR_MARKET, QUOTE_SEPARATOR
from etl.complaint_themes import MIN_CONFIDENCE, THEME_DISPLAY_NAMES

TITLE = "Why users leave competitors"
# Per-app cap used for the classification run behind the committed labels.
SAMPLE_PER_APP = 150
ANALYSIS_COMMAND = "python scripts/analyze_competitor_complaints.py --summary-only"

VIEW_PER_APP = "Typical app (every app counts once)"
VIEW_POOLED = "All reviews pooled"
SHARE_COLUMN_BY_VIEW = {VIEW_PER_APP: "mean_app_share", VIEW_POOLED: "pooled_share"}

MIN_REVIEWS_SLIDER_RANGE = (5, 200)


def with_theme_names(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["Theme"] = table["theme"].map(THEME_DISPLAY_NAMES).fillna(table["theme"])
    return table


def render_market(market: pd.DataFrame, by_app: pd.DataFrame) -> None:
    st.subheader("Across competitors")
    n_apps = int(market["n_apps"].max())
    view = st.radio("Count by", list(SHARE_COLUMN_BY_VIEW), horizontal=True)
    share_column = SHARE_COLUMN_BY_VIEW[view]
    ranked = market.sort_values(share_column)
    top = ranked.iloc[-1]

    reviews, apps, top_theme = st.columns(3)
    reviews.metric("Bad reviews classified", f"{int(by_app['n_reviews'].sum()):,}")
    apps.metric("Apps in this view", n_apps)
    top_theme.metric("Top complaint", top["Theme"], f"{top[share_column]:.0%}", delta_color="off")

    chart = px.bar(ranked, x=share_column, y="Theme", orientation="h",
                   text=ranked[share_column].map("{:.0%}".format),
                   labels={share_column: "Share of bad reviews", "Theme": ""})
    chart.update_xaxes(tickformat=".0%")
    st.plotly_chart(chart, width="stretch")
    st.caption(
        f"Apps with fewer than {MIN_APP_BAD_REVIEWS_FOR_MARKET} classified bad reviews, and Android's "
        "built-in Digital Wellbeing, are left out of this chart. The pooled view is dominated by a "
        "few apps with thousands of reviews; the typical-app view is the fairer market picture."
    )


def render_one_app(by_app: pd.DataFrame) -> None:
    st.subheader("Which competitor is weakest at what?")
    min_reviews = st.slider("Only show apps with at least this many bad reviews",
                            *MIN_REVIEWS_SLIDER_RANGE, MIN_APP_BAD_REVIEWS_FOR_MARKET)
    app_totals = by_app.groupby(["app_key", "app_name"], as_index=False)["app_bad_reviews"].first()
    app_totals = (app_totals[app_totals["app_bad_reviews"] >= min_reviews]
                  .sort_values("app_bad_reviews", ascending=False))
    if app_totals.empty:
        st.warning("No apps have that many bad reviews. Move the slider down.")
        return

    option_labels = {row.app_key: f"{row.app_name} ({row.app_bad_reviews} bad reviews)"
                     for row in app_totals.itertuples()}
    chosen_app = st.selectbox("Competitor", list(option_labels), format_func=option_labels.get)
    app_themes = by_app[by_app["app_key"] == chosen_app].sort_values("share")

    chart = px.bar(app_themes, x="share", y="Theme", orientation="h",
                   text=app_themes["share"].map("{:.0%}".format),
                   labels={"share": "Share of this app's bad reviews", "Theme": ""})
    chart.update_xaxes(tickformat=".0%")
    st.plotly_chart(chart, width="stretch")

    chosen_theme = st.selectbox("Example reviews for", app_themes.sort_values("share", ascending=False)["Theme"])
    quotes = app_themes.loc[app_themes["Theme"] == chosen_theme, "example_quotes"].fillna("").iloc[0]
    for quote in filter(None, quotes.split(QUOTE_SEPARATOR)):
        # st.text renders scraped review text literally, so it cannot inject markup.
        st.text(quote)


def render() -> None:
    st.title(TITLE)
    require(COMPLAINTS_BY_APP_CSV, ANALYSIS_COMMAND)
    require(COMPLAINTS_MARKET_CSV, ANALYSIS_COMMAND)
    by_app = with_theme_names(load_csv(COMPLAINTS_BY_APP_CSV))
    market = with_theme_names(load_csv(COMPLAINTS_MARKET_CSV))

    st.info(
        "**Scope:** 1-2 star reviews of competitor apps on Google Play and the App Store "
        f"({by_app['app_key'].nunique()} apps). Apps with many bad reviews are represented by a random "
        f"sample of up to {SAMPLE_PER_APP} of them. Each review got one "
        f"main complaint from Jev (TypeSafe AI); answers below {MIN_CONFIDENCE:.0%} confidence are shown as "
        "Uncertain. On a 100-review hand-labelled check Jev matched the human label 82% of the time "
        "(kappa 0.77), so differences of a few points between themes are not meaningful."
    )
    render_market(market, by_app)
    st.divider()
    render_one_app(by_app)
