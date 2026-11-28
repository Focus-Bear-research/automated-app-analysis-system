"""What reviewers who mention ADHD, autism or another ND condition say."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data import (
    APP_REVIEW_STATS_CSV,
    CORPUS_SUMMARY_JSON,
    ND_COMPLAINT_THEMES_CSV,
    ND_DISTINCTIVE_TERMS_CSV,
    ND_RATING_COMPARISON_CSV,
    ND_REVIEWS_CSV,
    load_csv,
    load_json,
    require,
)
from etl.complaint_themes import THEME_DISPLAY_NAMES
from etl.sentiment import NEGATIVE, POSITIVE

TITLE = "Neurodivergent reviewers"
ALL = "All"
EXPORT_FILE_NAME = "nd_reviews.csv"
MIN_ND_REVIEWS_FOR_RANKING = 20
APPS_PER_RANKING = 15
TERMS_SHOWN = 20
MAX_REVIEWS_SHOWN = 200
MIN_CLASSIFIED_ND_REVIEWS = 30

CATEGORY_COLUMNS = {"ADHD": "is_adhd", "Autism": "is_autism", "Other ND": "is_other_nd"}
SENTIMENT_HEADINGS = {NEGATIVE: "In 1-2 star reviews", POSITIVE: "In 4-5 star reviews"}


def render_headline(summary: dict) -> None:
    total, adhd, autism, other = st.columns(4)
    total.metric("Reviews mentioning an ND condition", f"{summary['nd_reviews']:,}",
                 f"{summary['nd_reviews'] / summary['reviews']:.2%} of all reviews", delta_color="off")
    adhd.metric("ADHD", f"{summary['adhd_reviews']:,}")
    autism.metric("Autism", f"{summary['autism_reviews']:,}")
    other.metric("Other ND", f"{summary['other_nd_reviews']:,}")
    st.caption(
        "Found by keyword rules (etl/nd_detection.py), so this counts reviewers who name a condition, "
        "not all neurodivergent reviewers. English terms only. Precision on a hand-read sample is in "
        "docs/nd_detection_validation.md."
    )


def render_rating_comparison(comparison: pd.DataFrame) -> None:
    st.subheader("Do they rate the same apps differently?")
    chart = px.bar(comparison, x="rating", y="share", color="group", barmode="group", facet_col="store",
                   labels={"rating": "Stars", "share": "Share of the group's reviews", "group": ""})
    chart.update_yaxes(tickformat=".0%")
    chart.update_layout(legend={"orientation": "h", "y": -0.25})
    st.plotly_chart(chart, width="stretch")


def render_distinctive_terms(terms: pd.DataFrame) -> None:
    st.subheader("What they talk about more than other reviewers")
    columns = st.columns(len(SENTIMENT_HEADINGS))
    for column, (sentiment, heading) in zip(columns, SENTIMENT_HEADINGS.items(), strict=True):
        top_terms = terms[terms["sentiment"] == sentiment].head(TERMS_SHOWN)
        column.markdown(f"**{heading}**")
        column.dataframe(
            top_terms[["term", "target_count", "z_score"]], hide_index=True, width="stretch",
            column_config={"term": "Word or phrase", "target_count": "ND reviews using it",
                           "z_score": st.column_config.NumberColumn("Distinctiveness", format="%.1f")},
        )
    st.caption(
        "English reviews, compared with other reviews of the same apps and the same star band. "
        "Distinctiveness is a z-score: above about 2 the term is used clearly more often by reviewers "
        "who mention an ND condition. The condition names themselves are left out."
    )


def render_complaint_themes(themes: pd.DataFrame) -> None:
    n_classified = int(themes["nd_reviews"].sum())
    if n_classified < MIN_CLASSIFIED_ND_REVIEWS:
        return
    st.subheader("What their 1-2 star reviews complain about")
    themes = themes.assign(Theme=themes["theme"].map(THEME_DISPLAY_NAMES).fillna(themes["theme"]))
    long = themes.melt(id_vars="Theme", value_vars=["nd_share", "other_share"], var_name="group", value_name="share")
    long["group"] = long["group"].map({"nd_share": "Mention an ND condition", "other_share": "Other bad reviews"})
    chart = px.bar(long, x="share", y="Theme", color="group", barmode="group", orientation="h",
                   labels={"share": "Share of the group's bad reviews", "Theme": "", "group": ""})
    chart.update_xaxes(tickformat=".0%")
    chart.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(chart, width="stretch")
    st.caption(f"Google Play only; {n_classified:,} ND bad reviews have been classified by Jev so far, "
               "so gaps of a few points are noise.")


def render_app_ranking(stats: pd.DataFrame) -> None:
    st.subheader("Where ND reviewers are most present")
    eligible = stats[stats["nd_reviews"] >= MIN_ND_REVIEWS_FOR_RANKING]
    top = eligible.nlargest(APPS_PER_RANKING, "nd_share").sort_values("nd_share")
    chart = px.bar(top, x="nd_share", y="app_name", orientation="h", color="store",
                   text=top["nd_share"].map("{:.1%}".format), hover_data={"nd_reviews": True, "reviews": True},
                   labels={"nd_share": "Share of the app's reviews mentioning an ND condition",
                           "app_name": "", "store": "Store"})
    chart.update_xaxes(tickformat=".0%")
    st.plotly_chart(chart, width="stretch")
    st.caption(f"Apps with at least {MIN_ND_REVIEWS_FOR_RANKING} such reviews.")


def filter_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    category_box, rating_box, app_box, search_box = st.columns([2, 2, 3, 3])
    category = category_box.selectbox("Condition", [ALL, *CATEGORY_COLUMNS])
    rating = rating_box.selectbox("Stars", [ALL, 1, 2, 3, 4, 5])
    app = app_box.selectbox("App", [ALL, *sorted(reviews["app_name"].dropna().unique())])
    search = search_box.text_input("Text contains")

    if category != ALL:
        reviews = reviews[reviews[CATEGORY_COLUMNS[category]]]
    if rating != ALL:
        reviews = reviews[reviews["rating"] == rating]
    if app != ALL:
        reviews = reviews[reviews["app_name"] == app]
    if search:
        reviews = reviews[reviews["body"].str.contains(search, case=False, na=False, regex=False)]
    return reviews


def render_review_browser(reviews: pd.DataFrame) -> None:
    st.subheader("Read the reviews")
    matching = filter_reviews(reviews)
    st.caption(f"{len(matching):,} reviews match; showing the newest {min(len(matching), MAX_REVIEWS_SHOWN)}.")
    shown = matching.head(MAX_REVIEWS_SHOWN)[["at", "app_name", "store", "rating", "title", "body"]]
    st.dataframe(
        shown, hide_index=True, width="stretch",
        column_config={"at": "Date", "app_name": "App", "store": "Store", "rating": "Stars", "title": "Title",
                       "body": st.column_config.TextColumn("Review", width="large")},
    )
    st.download_button("Download all matching reviews (CSV)", matching.to_csv(index=False), EXPORT_FILE_NAME, "text/csv")


def render() -> None:
    st.title(TITLE)
    for path in (CORPUS_SUMMARY_JSON, ND_RATING_COMPARISON_CSV, ND_DISTINCTIVE_TERMS_CSV,
                 ND_COMPLAINT_THEMES_CSV, APP_REVIEW_STATS_CSV, ND_REVIEWS_CSV):
        require(path)
    render_headline(load_json(CORPUS_SUMMARY_JSON))
    render_rating_comparison(load_csv(ND_RATING_COMPARISON_CSV))
    render_distinctive_terms(load_csv(ND_DISTINCTIVE_TERMS_CSV))
    render_complaint_themes(load_csv(ND_COMPLAINT_THEMES_CSV))
    render_app_ranking(load_csv(APP_REVIEW_STATS_CSV))
    st.divider()
    render_review_browser(load_csv(ND_REVIEWS_CSV))
