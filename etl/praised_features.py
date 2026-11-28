"""Which features reviewers bring up when they praise an app, and when they complain.

A feature that is often mentioned is not necessarily liked: "timer" appears
in complaints too. So each feature gets its mention rate in positive reviews
of highly rated apps next to its rate in negative reviews, and the ratio of
the two shows whether it is mostly a reason for praise or for complaint.
"""

from __future__ import annotations

import pandas as pd

from etl.proportions import wilson_interval
from etl.sentiment import NEGATIVE, POSITIVE
from llm.feature_flags import COMPILED_PATTERNS
from llm.feature_registry import Feature

# An app is "highly rated" when its collected reviews average at least this,
# over enough reviews for the average to mean something.
HIGH_RATING_THRESHOLD = 4.5
MIN_REVIEWS_PER_APP = 200

# Says nothing about what the app does; every Chrome extension matches it.
FEATURES_NOT_ABOUT_FUNCTION = frozenset({Feature.BROWSER_EXTENSION})

# Competitor groups whose reviews are about focus and self-management; the
# corpus also holds meditation, parental-control and unrelated utility apps.
CORE_COMPETITOR_GROUPS = frozenset({"app_blocker", "focus_timer", "habit_routine", "planner_todo", "adhd"})

TOP_APPS_PER_FEATURE = 3
APP_SEPARATOR = "; "

PRAISE_COLUMNS = ["feature", "positive_mentions", "positive_share", "positive_share_low", "positive_share_high",
                  "mean_app_share",
                  "negative_mentions", "negative_share", "praise_to_complaint_ratio", "apps_praised_for_it",
                  "most_praised_apps"]


def highly_rated_app_keys(reviews: pd.DataFrame, min_reviews: int = MIN_REVIEWS_PER_APP,
                          rating_threshold: float = HIGH_RATING_THRESHOLD) -> set[str]:
    by_app = reviews.groupby("app_key")["rating"].agg(["size", "mean"])
    return set(by_app[(by_app["size"] >= min_reviews) & (by_app["mean"] >= rating_threshold)].index)


def mention_flags(texts: pd.Series) -> pd.DataFrame:
    """One boolean column per feature: does the review text mention it?"""
    features = [feature for feature in COMPILED_PATTERNS if feature not in FEATURES_NOT_ABOUT_FUNCTION]
    return pd.DataFrame({feature.value: texts.str.contains(COMPILED_PATTERNS[feature], na=False)
                         for feature in features}, index=texts.index)


def most_praised_apps(app_names: pd.Series, is_mentioned: pd.Series) -> tuple[int, str]:
    """How many apps get at least one positive mention, and the apps with the most."""
    mentions_by_app = app_names[is_mentioned].value_counts()
    leaders = [f"{app} ({count:,})" for app, count in mentions_by_app.head(TOP_APPS_PER_FEATURE).items()]
    return len(mentions_by_app), APP_SEPARATOR.join(leaders)


def praised_features(reviews: pd.DataFrame, min_reviews: int = MIN_REVIEWS_PER_APP) -> pd.DataFrame:
    """Per feature: mention rate in positive reviews of highly rated apps vs in negative reviews of any app.

    `reviews` needs app_key, app_name, rating, sentiment and body.
    """
    top_apps = highly_rated_app_keys(reviews, min_reviews)
    praise = reviews[reviews["app_key"].isin(top_apps) & (reviews["sentiment"] == POSITIVE)]
    complaints = reviews[reviews["sentiment"] == NEGATIVE]
    praise_flags = mention_flags(praise["body"])
    complaint_flags = mention_flags(complaints["body"])

    # Every app counts once here, so one app with thousands of reviews cannot set the ranking.
    mean_app_shares = praise_flags.groupby(praise["app_key"]).mean().mean()

    rows = []
    for feature in praise_flags.columns:
        positive = wilson_interval(int(praise_flags[feature].sum()), len(praise))
        negative_mentions = int(complaint_flags[feature].sum())
        negative_share = negative_mentions / len(complaints) if len(complaints) else None
        n_apps, leaders = most_praised_apps(praise["app_name"], praise_flags[feature])
        rows.append({
            "feature": feature,
            "positive_mentions": positive.successes,
            "positive_share": positive.rate,
            "positive_share_low": positive.low,
            "positive_share_high": positive.high,
            "mean_app_share": mean_app_shares[feature],
            "negative_mentions": negative_mentions,
            "negative_share": negative_share,
            "praise_to_complaint_ratio": positive.rate / negative_share if negative_share else None,
            "apps_praised_for_it": n_apps,
            "most_praised_apps": leaders,
        })
    table = pd.DataFrame(rows, columns=PRAISE_COLUMNS)
    return table.sort_values("mean_app_share", ascending=False, ignore_index=True)
