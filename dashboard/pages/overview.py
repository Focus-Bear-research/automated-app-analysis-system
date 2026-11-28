"""What data the dashboard is built on."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.apps import load_apps
from dashboard.data import CORPUS_SUMMARY_JSON, MONTHLY_RATINGS_CSV, load_csv, load_json, require

TITLE = "Overview"


def render_corpus_metrics(summary: dict) -> None:
    reviews, apps, neurodivergent, non_english = st.columns(4)
    reviews.metric("Unique reviews", f"{summary['reviews']:,}")
    apps.metric("Apps with reviews", f"{summary['apps_with_reviews']:,}")
    neurodivergent.metric("Mention ADHD, autism or other ND", f"{summary['nd_reviews']:,}",
                          f"{summary['nd_reviews'] / summary['reviews']:.1%} of reviews", delta_color="off")
    non_english.metric("Not in English", f"{summary['non_english_reviews'] / summary['reviews']:.0%}")
    st.caption(
        f"Reviews run from {summary['first_review_date']} to {summary['last_review_date']}: "
        + ", ".join(f"{count:,} from {store}" for store, count in summary["reviews_by_store"].items()) + "."
    )


def render_app_mix() -> None:
    apps = load_apps()
    st.subheader(f"{len(apps):,} apps discovered")
    by_store, by_group = st.columns(2)
    store_counts = apps["Store"].value_counts().rename_axis("Store").reset_index(name="Apps")
    by_store.plotly_chart(px.bar(store_counts, x="Apps", y="Store", orientation="h", text="Apps"),
                          width="stretch")
    group_counts = apps["Group"].value_counts().rename_axis("Group").reset_index(name="Apps")
    by_group.plotly_chart(px.bar(group_counts, x="Apps", y="Group", orientation="h", text="Apps"),
                          width="stretch")


def render_review_volume() -> None:
    monthly = load_csv(MONTHLY_RATINGS_CSV)
    st.subheader("Reviews collected per month")
    chart = px.area(monthly, x="month", y="reviews", color="store",
                    labels={"month": "", "reviews": "Reviews", "store": "Store"})
    st.plotly_chart(chart, width="stretch")
    st.caption("Each store only serves its most recent reviews per app, so older months are thinner "
               "than the apps' real review volume.")


def render() -> None:
    st.title(TITLE)
    require(CORPUS_SUMMARY_JSON)
    require(MONTHLY_RATINGS_CSV)
    render_corpus_metrics(load_json(CORPUS_SUMMARY_JSON))
    st.divider()
    render_app_mix()
    render_review_volume()
