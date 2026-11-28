import pandas as pd
import pytest

from etl.sentiment import NEGATIVE, NEUTRAL, POSITIVE, sentiment_from_rating, sentiment_from_ratings


@pytest.mark.parametrize(("rating", "expected"), [
    (1, NEGATIVE), (2, NEGATIVE), (3, NEUTRAL), (4, POSITIVE), (5, POSITIVE),
    (None, None), (float("nan"), None),
])
def test_sentiment_from_rating(rating, expected):
    assert sentiment_from_rating(rating) == expected


def test_sentiment_from_ratings_keeps_the_index():
    labels = sentiment_from_ratings(pd.Series([5, 1], index=["a", "b"]))
    assert labels.to_dict() == {"a": POSITIVE, "b": NEGATIVE}
