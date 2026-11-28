"""How reviewers rate competitors, by store, app and month."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.apps import GROUP_DISPLAY_NAMES, UNGROUPED
from dashboard.data import (
    APP_REVIEW_STATS_CSV,
    CORPUS_SUMMARY_JSON,
    MONTHLY_RATINGS_CSV,
    RATING_DISTRIBUTION_CSV,
    load_csv,
    load_json,
    require,
)
from etl.sentiment import NEGATIVE, NEUTRAL, POSITIVE

TITLE = "Ratings & sentiment"
ALL = "All"
MIN_REVIEWS_SLIDER_RANGE = (20, 2000)
DEFAULT_MIN_REVIEWS = 200
APPS_PER_RANKING = 15


def render_headline(summary: dict) -> None:
    shares = summary["sentiment_shares"]
    positive, neutral, negative, mean_rating = st.columns(4)
    positive.metric("Positive (4-5 stars)", f"{shares.get(POSITIVE, 0):.0%}")
    neutral.metric("Neutral (3 stars)", f"{shares.get(NEUTRAL, 0):.0%}")
    negative.metric("Negative (1-2 stars)", f"{shares.get(NEGATIVE, 0):.0%}")
    mean_rating.metric("Mean rating", f"{summary['mean_rating']:.2f}")
    st.caption(
        "Sentiment here is the star rating the reviewer chose. On a hand-labelled multilingual sample "
        "that rule matched the human reading 89% of the time (VADER, used previously: 32%). It misreads "
        "some 3-4 star reviews that complain; see docs/sentiment_validation.md."
    )


def render_rating_distribution(distribution: pd.DataFrame) -> None:
    st.subheader("Star ratings by store")
    chart = px.bar(distribution, x="rating", y="share", color="store", barmode="group",
                   text=distribution["share"].map("{:.0%}".format),
                   labels={"rating": "Stars", "share": "Share of the store's reviews", "store": "Store"})
    chart.update_yaxes(tickformat=".0%")
    st.plotly_chart(chart, width="stretch")


def render_trend(monthly: pd.DataFrame) -> None:
    st.subheader("Share of 1-2 star reviews over time")
    chart = px.line(monthly, x="month", y="share_negative", color="store",
                    hover_data={"reviews": True},
                    labels={"month": "", "share_negative": "1-2 star share", "store": "Store"})
    chart.update_yaxes(tickformat=".0%")
    st.plotly_chart(chart, width="stretch")
    st.caption("Stores serve only each app's most recent reviews, so early months come from fewer, "
               "smaller apps. Treat the long-run shape with caution.")


def render_app_ranking(stats: pd.DataFrame) -> None:
    st.subheader("Which apps get the most 1-2 star reviews?")
    stats = stats.assign(Group=stats["group"].map(GROUP_DISPLAY_NAMES).fillna(UNGROUPED))
    group_box, threshold_box = st.columns(2)
    group = group_box.selectbox("Group", [ALL, *sorted(stats["Group"].unique())])
    min_reviews = threshold_box.slider("Apps with at least this many reviews",
                                       *MIN_REVIEWS_SLIDER_RANGE, DEFAULT_MIN_REVIEWS)

    eligible = stats[stats["reviews"] >= min_reviews]
    if group != ALL:
        eligible = eligible[eligible["Group"] == group]
    if eligible.empty:
        st.info("No apps match. Lower the review threshold or pick another group.")
        return

    worst = eligible.nlargest(APPS_PER_RANKING, "share_negative").sort_values("share_negative")
    chart = px.bar(worst, x="share_negative", y="app_name", orientation="h", color="store",
                   text=worst["share_negative"].map("{:.0%}".format),
                   hover_data={"reviews": True, "mean_rating": ":.2f"},
                   labels={"share_negative": "1-2 star share", "app_name": "", "store": "Store"})
    chart.update_xaxes(tickformat=".0%")
    st.plotly_chart(chart, width="stretch")


def render() -> None:
    st.title(TITLE)
    for path in (CORPUS_SUMMARY_JSON, RATING_DISTRIBUTION_CSV, MONTHLY_RATINGS_CSV, APP_REVIEW_STATS_CSV):
        require(path)
    render_headline(load_json(CORPUS_SUMMARY_JSON))
    render_rating_distribution(load_csv(RATING_DISTRIBUTION_CSV))
    render_trend(load_csv(MONTHLY_RATINGS_CSV))
    render_app_ranking(load_csv(APP_REVIEW_STATS_CSV))
