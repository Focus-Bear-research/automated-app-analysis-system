"""ND-rates are computed over the unbiased sample: no "most helpful"-only App Store rows."""
import pandas as pd
import pytest

import make_target_list as mtl
import verify_nd_count as vnc
from etl.review_corpus import COL_APP_KEY, COL_IS_HELPFUL_ONLY, COL_SPECIAL_REVIEWS

APP = "ios:id1"


@pytest.fixture
def reviews():
    # Two reviews from the newest-reviews feed (one ND) and two ND reviews only the
    # vote-ranked feed returned: the rate is 1/2, or 3/4 if the upvoted ones counted.
    return pd.DataFrame({
        COL_APP_KEY: [APP] * 4,
        COL_SPECIAL_REVIEWS: [True, False, True, True],
        COL_IS_HELPFUL_ONLY: [False, False, True, True],
    })


def test_per_app_nd_rate_leaves_out_helpful_only_rows(reviews):
    row = mtl.nd_rate_per_app(reviews).set_index(COL_APP_KEY).loc[APP]
    assert (row[mtl.COL_TOTAL_REVIEWS], row[mtl.COL_ND_REVIEWS], row[mtl.COL_ND_RATE]) == (2, 1, 0.5)


def test_per_app_nd_rate_can_include_them_for_comparison(reviews):
    row = mtl.nd_rate_per_app(reviews, include_helpful_only=True).set_index(COL_APP_KEY).loc[APP]
    assert (row[mtl.COL_TOTAL_REVIEWS], row[mtl.COL_ND_RATE]) == (4, 0.75)


def test_minimum_review_count_applies_to_the_unbiased_sample(reviews):
    assert mtl.high_nd_apps(reviews, min_nd_rate=0.5, min_reviews=3).empty
    assert len(mtl.high_nd_apps(reviews, min_nd_rate=0.5, min_reviews=3, include_helpful_only=True)) == 1


def test_overall_nd_rate_leaves_out_helpful_only_rows(reviews):
    assert vnc.nd_rate(reviews) == 0.5
    assert vnc.nd_rate(reviews, include_helpful_only=True) == 0.75
