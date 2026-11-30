import pandas as pd
import pytest

from etl.complaint_summary import (
    MAX_QUOTE_LENGTH,
    assign_themes,
    sample_per_app,
    shorten_quote,
    summarise_by_app,
    summarise_market,
)
from etl.complaint_themes import THEME_UNCERTAIN

BIG_APP = "play:big"
SMALL_APP = "play:small"
BUILT_IN_APP = "play:builtin"


def reviews_for(app_key: str, themes: list[str], first_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = [str(first_id + offset) for offset in range(len(themes))]
    bad = pd.DataFrame({"review_id": ids, "app_key": app_key, "rating": 1, "body": [f"{t} text" for t in themes]})
    labels = pd.DataFrame({"review_id": ids, "jev_label": themes, "jev_confidence": 0.9})
    return bad, labels


def classified_fixture() -> pd.DataFrame:
    parts = [
        reviews_for(BIG_APP, ["pricing"] * 80 + ["bugs_crashes"] * 20, 0),
        reviews_for(SMALL_APP, ["bugs_crashes"] * 20, 1000),
        reviews_for(BUILT_IN_APP, ["other"] * 50, 2000),
    ]
    bad = pd.concat([part[0] for part in parts], ignore_index=True)
    labels = pd.concat([part[1] for part in parts], ignore_index=True)
    return assign_themes(bad, labels)


def test_low_confidence_answers_become_uncertain():
    bad = pd.DataFrame({"review_id": ["1", "2"], "app_key": "play:a", "rating": 1, "body": ["x", "y"]})
    labels = pd.DataFrame({"review_id": ["1", "2"], "jev_label": ["pricing", "pricing"], "jev_confidence": [0.9, 0.2]})
    assert assign_themes(bad, labels)["theme"].tolist() == ["pricing", THEME_UNCERTAIN]


def test_reviews_without_an_answer_are_left_out():
    bad = pd.DataFrame({"review_id": ["1", "2"], "app_key": "play:a", "rating": 1, "body": ["x", "y"]})
    labels = pd.DataFrame({"review_id": ["1"], "jev_label": ["pricing"], "jev_confidence": [0.9]})
    assert len(assign_themes(bad, labels)) == 1


def test_app_shares_sum_to_one_and_use_names():
    summary = summarise_by_app(classified_fixture(), {BIG_APP: "Big App"})
    big = summary[summary["app_key"] == BIG_APP].set_index("theme")
    assert big.loc["pricing", "share"] == pytest.approx(0.8)
    assert big["share"].sum() == pytest.approx(1.0)
    assert big["app_name"].unique().tolist() == ["Big App"]
    assert summary.loc[summary["app_key"] == SMALL_APP, "app_name"].iloc[0] == SMALL_APP


def test_market_reports_pooled_and_per_app_shares_separately():
    app_summary = summarise_by_app(classified_fixture(), {})
    market = summarise_market(app_summary, excluded_app_keys=frozenset({BUILT_IN_APP})).set_index("theme")
    # Pooled: 80 of 120 reviews are pricing. Per app: (0.8 + 0.0) / 2.
    assert market.loc["pricing", "pooled_share"] == pytest.approx(0.667, abs=0.001)
    assert market.loc["pricing", "mean_app_share"] == pytest.approx(0.4)
    assert market.loc["bugs_crashes", "mean_app_share"] == pytest.approx(0.6)
    assert market["n_apps"].unique().tolist() == [2]
    assert "other" not in market.index


def test_market_leaves_out_apps_with_too_few_reviews():
    app_summary = summarise_by_app(classified_fixture(), {})
    market = summarise_market(app_summary, min_app_bad_reviews=30, excluded_app_keys=frozenset())
    assert market["n_apps"].unique().tolist() == [2]
    assert set(market["theme"]) == {"pricing", "bugs_crashes", "other"}


def test_market_is_empty_when_no_app_qualifies():
    app_summary = summarise_by_app(classified_fixture(), {})
    assert summarise_market(app_summary, min_app_bad_reviews=10_000).empty


def test_long_quotes_are_shortened():
    assert len(shorten_quote("x" * 1000)) == MAX_QUOTE_LENGTH
    assert shorten_quote("short") == "short"


def test_sample_per_app_caps_each_app_and_is_repeatable():
    reviews = pd.DataFrame({"review_id": [str(i) for i in range(30)], "app_key": [BIG_APP] * 25 + [SMALL_APP] * 5})
    sampled = sample_per_app(reviews, max_per_app=10)
    assert sampled["app_key"].value_counts().to_dict() == {BIG_APP: 10, SMALL_APP: 5}
    assert sampled["review_id"].tolist() == sample_per_app(reviews, max_per_app=10)["review_id"].tolist()
    assert len(sample_per_app(reviews, max_per_app=None)) == 30
