"""Headline findings, each computed from the tables behind the other pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.data import (
    COMPLAINTS_BY_APP_CSV,
    COMPLAINTS_MARKET_CSV,
    CORPUS_SUMMARY_JSON,
    ND_DISTINCTIVE_TERMS_CSV,
    load_csv,
    load_json,
    require,
)
from etl.complaint_summary import MIN_APP_BAD_REVIEWS_FOR_MARKET
from etl.complaint_themes import THEME_DISPLAY_NAMES, THEME_UNCERTAIN
from etl.sentiment import NEGATIVE, POSITIVE

TITLE = "Summary"
THEME_BYPASS = "too_easy_to_bypass"
THEME_OTHER = "other"
NOT_A_FINDING_THEMES = (THEME_OTHER, THEME_UNCERTAIN)
TOP_THEMES_SHOWN = 3
TOP_APPS_SHOWN = 5
TOP_TERMS_SHOWN = 8

# Results of one-off validation runs; update the row when its check is re-run.
EVIDENCE_QUALITY = pd.DataFrame(
    [
        ("Sentiment from star ratings", "89% agreement, kappa 0.77", "150 hand-labelled reviews in 5 languages",
         "docs/sentiment_validation.md"),
        ("Complaint themes (Jev)", "82% agreement, kappa 0.77", "100 hand-labelled Google Play reviews; wording tuned on them",
         "data/labels/complaint_analysis_agreement_report.md"),
        ("ND keyword detection", "199 of 200 flagged reviews are real mentions", "Hand-read random sample; recall not measured",
         "docs/nd_detection_validation.md"),
        ("Feature keyword rules", "76% agreement, kappa 0.52", "72 surviving apps hand-coded by Lyngs et al.",
         "docs/lyngs_comparison.md"),
        ("Feature LLM extractor", "81% agreement, kappa 0.61", "The same 72 apps",
         "docs/lyngs_comparison.md"),
    ],
    columns=["Measure", "Checked accuracy", "Checked against", "Details"],
)


def top_complaints(market: pd.DataFrame) -> str:
    findings = market[~market["theme"].isin(NOT_A_FINDING_THEMES)].nlargest(TOP_THEMES_SHOWN, "mean_app_share")
    return ", ".join(f"{THEME_DISPLAY_NAMES[row.theme].lower()} ({row.mean_app_share:.0%})"
                     for row in findings.itertuples())


def bypass_leaders(by_app: pd.DataFrame) -> str:
    bypass = by_app[(by_app["theme"] == THEME_BYPASS)
                    & (by_app["app_bad_reviews"] >= MIN_APP_BAD_REVIEWS_FOR_MARKET)]
    leaders = bypass.nlargest(TOP_APPS_SHOWN, "share")
    return ", ".join(f"{row.app_name} ({row.share:.0%})" for row in leaders.itertuples())


def distinctive_phrases(terms: pd.DataFrame, sentiment: str) -> str:
    return ", ".join(terms.loc[terms["sentiment"] == sentiment, "term"].head(TOP_TERMS_SHOWN))


def render() -> None:
    st.title(TITLE)
    for path in (CORPUS_SUMMARY_JSON, COMPLAINTS_MARKET_CSV, COMPLAINTS_BY_APP_CSV, ND_DISTINCTIVE_TERMS_CSV):
        require(path)
    summary = load_json(CORPUS_SUMMARY_JSON)
    market = load_csv(COMPLAINTS_MARKET_CSV)
    by_app = load_csv(COMPLAINTS_BY_APP_CSV)
    terms = load_csv(ND_DISTINCTIVE_TERMS_CSV)
    bypass_market_share = market.loc[market["theme"] == THEME_BYPASS, "mean_app_share"].iloc[0]

    st.caption("Every figure on this page is computed from the current data when the page loads.")
    st.markdown(f"""
- **The data:** {summary['reviews']:,} unique reviews of {summary['apps_with_reviews']:,} apps
  ({summary['first_review_date']} to {summary['last_review_date']}).
  {summary['sentiment_shares'].get(NEGATIVE, 0):.0%} are 1-2 stars and
  {summary['sentiment_shares'].get(POSITIVE, 0):.0%} are 4-5 stars.
- **Why people leave competitors** (1-2 star reviews, typical app):
  {top_complaints(market)}.
- **Blockers that are easy to get around:** rare across the market ({bypass_market_share:.0%} of a typical
  app's bad reviews) but a leading complaint for strict blockers: {bypass_leaders(by_app)}.
- **Neurodivergent reviewers:** {summary['nd_reviews']:,} reviews
  ({summary['nd_reviews'] / summary['reviews']:.2%}) name ADHD, autism or another ND condition.
  In their 1-2 star reviews they over-use: {distinctive_phrases(terms, NEGATIVE)}.
  In their 4-5 star reviews: {distinctive_phrases(terms, POSITIVE)}.
""")

    st.subheader("How far to trust these numbers")
    st.dataframe(EVIDENCE_QUALITY, hide_index=True, width="stretch")
    st.caption(
        "Reviews come from people who chose to write one, mostly in English-language storefronts, and the "
        "complaint themes come from a sample of each app's bad reviews. Use the findings to decide what to look into, not as "
        "market-share or retention figures."
    )
