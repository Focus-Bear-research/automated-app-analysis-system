import pandas as pd
import pytest

from etl.build_dashboard_tables import (
    ND_GROUP,
    OTHER_GROUP,
    app_review_stats,
    build_tables,
    corpus_summary,
    monthly_ratings,
    nd_complaint_themes,
    nd_rating_comparison,
    nd_review_table,
    prepare,
    rating_distribution,
)

APP_WITH_ND = "play:with.nd"
APP_WITHOUT_ND = "ios:id1"


def corpus_fixture() -> pd.DataFrame:
    rows = [
        # review_id, app_key, store, rating, body, at, is_adhd, language
        ("1", APP_WITH_ND, "PlayStore", 1, "paywall and my adhd", "2026-01-10", True, "en"),
        ("2", APP_WITH_ND, "PlayStore", 5, "great timer", "2026-01-11", False, "en"),
        ("3", APP_WITH_ND, "PlayStore", 5, "love it", "2026-02-01", False, "en"),
        ("4", APP_WITH_ND, "PlayStore", 3, "fine", None, False, "en"),
        ("5", APP_WITHOUT_ND, "AppStore", 2, "zu teuer", "2026-01-20", False, "de"),
    ]
    corpus = pd.DataFrame(rows, columns=["review_id", "app_key", "store", "rating", "body", "at", "is_adhd", "language"])
    corpus["at"] = pd.to_datetime(corpus["at"], utc=True)
    corpus["title"] = ""
    corpus["country"] = "au"
    corpus["is_helpful_only"] = False
    corpus["is_autism"] = False
    corpus["is_other_nd"] = False
    corpus["special_reviews"] = corpus["is_adhd"]
    return corpus


@pytest.fixture
def reviews() -> pd.DataFrame:
    return prepare(corpus_fixture(), {APP_WITH_ND: "Focus App"})


def test_prepare_adds_sentiment_and_falls_back_to_the_app_key(reviews):
    assert reviews["sentiment"].tolist() == ["negative", "positive", "positive", "neutral", "negative"]
    assert reviews.loc[reviews["app_key"] == APP_WITHOUT_ND, "app_name"].iloc[0] == APP_WITHOUT_ND


def test_corpus_summary(reviews):
    summary = corpus_summary(reviews)
    assert summary["reviews"] == 5
    assert summary["apps_with_reviews"] == 2
    assert summary["nd_reviews"] == 1
    assert summary["non_english_reviews"] == 1
    assert summary["reviews_by_store"] == {"PlayStore": 4, "AppStore": 1}
    assert summary["sentiment_shares"]["positive"] == pytest.approx(0.4)
    assert (summary["first_review_date"], summary["last_review_date"]) == ("2026-01-10", "2026-02-01")


def test_app_review_stats(reviews):
    groups = pd.DataFrame({"app_key": [APP_WITH_ND], "group": ["focus_timer"]})
    stats = app_review_stats(reviews, groups).set_index("app_key")
    with_nd = stats.loc[APP_WITH_ND]
    assert with_nd["reviews"] == 4
    assert with_nd["share_negative"] == pytest.approx(0.25)
    assert with_nd["share_positive"] == pytest.approx(0.5)
    assert with_nd["nd_share"] == pytest.approx(0.25)
    assert with_nd["group"] == "focus_timer"
    assert pd.isna(stats.loc[APP_WITHOUT_ND, "group"])


def test_rating_distribution_shares_sum_to_one_per_store(reviews):
    distribution = rating_distribution(reviews)
    assert distribution.groupby("store")["share"].sum().round(6).tolist() == [1.0, 1.0]


def test_monthly_ratings_skips_undated_reviews_and_thin_months(reviews):
    monthly = monthly_ratings(reviews, min_reviews=2)
    assert monthly[["month", "store", "reviews"]].values.tolist() == [["2026-01", "PlayStore", 2]]
    assert monthly["share_negative"].iloc[0] == pytest.approx(0.5)


def test_nd_comparison_only_uses_apps_that_have_nd_reviews(reviews):
    comparison = nd_rating_comparison(reviews)
    assert set(comparison["store"]) == {"PlayStore"}
    assert comparison.loc[comparison["group"] == ND_GROUP, "reviews"].sum() == 1
    assert comparison.loc[comparison["group"] == OTHER_GROUP, "reviews"].sum() == 3


def test_nd_complaint_themes_splits_classified_reviews_by_group(reviews):
    labels = pd.DataFrame({"review_id": ["1", "5"], "jev_label": ["pricing", "pricing"], "jev_confidence": [0.9, 0.9]})
    themes = nd_complaint_themes(reviews, labels).set_index("theme")
    assert themes.loc["pricing", "nd_reviews"] == 1
    assert themes.loc["pricing", "other_reviews"] == 1
    assert themes.loc["pricing", "nd_share"] == pytest.approx(1.0)


def test_nd_review_table_holds_only_flagged_reviews(reviews):
    table = nd_review_table(reviews)
    assert table["review_id"].tolist() == ["1"]
    assert table["app_name"].tolist() == ["Focus App"]


def test_most_helpful_rows_stay_out_of_ratings_but_not_out_of_the_review_table(reviews):
    helpful = reviews[reviews["review_id"] == "1"].assign(review_id="6", is_helpful_only=True, rating=1)
    with_helpful = pd.concat([reviews, helpful], ignore_index=True)
    groups = pd.DataFrame({"app_key": [APP_WITH_ND], "group": ["not_a_core_group"]})
    labels = pd.DataFrame({"review_id": ["1"], "jev_label": ["pricing"], "jev_confidence": [0.9]})

    before, after = build_tables(reviews, groups, labels), build_tables(with_helpful, groups, labels)
    for name in ("app_review_stats.csv", "rating_distribution.csv", "monthly_ratings.csv", "nd_rating_comparison.csv"):
        pd.testing.assert_frame_equal(before[name], after[name])
    assert set(after["nd_reviews.csv.gz"]["review_id"]) == {"1", "6"}

    summary = corpus_summary(with_helpful)
    assert summary["reviews"] == 6
    assert summary["mean_rating"] == corpus_summary(reviews)["mean_rating"]


def test_prepare_drops_excluded_apps():
    kept = prepare(corpus_fixture(), {}, excluded_app_keys=frozenset({APP_WITHOUT_ND}))
    assert set(kept["app_key"]) == {APP_WITH_ND}


def test_prepare_drops_a_general_ai_assistant_by_name_when_its_id_is_not_listed():
    kept = prepare(corpus_fixture(), {APP_WITH_ND: "Focus App", APP_WITHOUT_ND: "ChatGPT"})
    assert set(kept["app_key"]) == {APP_WITH_ND}
    assert kept["app_name"].tolist() == ["Focus App"] * 4


def test_the_per_app_tables_leave_out_excluded_apps():
    reviews = prepare(corpus_fixture(), {APP_WITH_ND: "Focus App"}, excluded_app_keys=frozenset({APP_WITHOUT_ND}))
    groups = pd.DataFrame({"app_key": [APP_WITH_ND, APP_WITHOUT_ND], "group": "app_blocker"})
    assert set(app_review_stats(reviews, groups)["app_key"]) == {APP_WITH_ND}
    assert set(nd_review_table(reviews)["app_key"]) == {APP_WITH_ND}
