"""Sentiment labels for app-store reviews.

The star rating the reviewer chose is the default signal: it needs no model,
works in every language, and on the hand-labelled multilingual test set it
agrees with the human label more often than VADER (see
docs/sentiment_validation.md). Jev is more accurate on mixed reviews (3-4
stars that both praise and complain) and should be preferred where its
answers exist.
"""

from __future__ import annotations

import pandas as pd

POSITIVE = "positive"
NEUTRAL = "neutral"
NEGATIVE = "negative"
SENTIMENT_LABELS = (POSITIVE, NEUTRAL, NEGATIVE)

MAX_NEGATIVE_RATING = 2
NEUTRAL_RATING = 3


def sentiment_from_rating(rating: float | None) -> str | None:
    """Map a 1-5 star rating to a sentiment label; None when there is no rating."""
    if rating is None or pd.isna(rating):
        return None
    if rating <= MAX_NEGATIVE_RATING:
        return NEGATIVE
    if rating == NEUTRAL_RATING:
        return NEUTRAL
    return POSITIVE


def sentiment_from_ratings(ratings: pd.Series) -> pd.Series:
    return ratings.map(sentiment_from_rating)
