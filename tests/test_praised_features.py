import pandas as pd
import pytest

from etl.praised_features import highly_rated_app_keys, mention_flags, praised_features

LOVED_APP = "play:loved"
DISLIKED_APP = "play:disliked"


def reviews_fixture() -> pd.DataFrame:
    loved = pd.DataFrame({
        "app_key": LOVED_APP, "app_name": "Loved", "rating": 5, "sentiment": "positive",
        "body": ["the pomodoro timer is great"] * 6 + ["nice app"] * 4,
    })
    disliked = pd.DataFrame({
        "app_key": DISLIKED_APP, "app_name": "Disliked", "rating": 1, "sentiment": "negative",
        "body": ["the timer keeps resetting"] * 5 + ["too expensive"] * 5,
    })
    return pd.concat([loved, disliked], ignore_index=True)


def test_highly_rated_apps_need_enough_reviews_and_a_high_average():
    reviews = reviews_fixture()
    assert highly_rated_app_keys(reviews, min_reviews=10) == {LOVED_APP}
    assert highly_rated_app_keys(reviews, min_reviews=11) == set()


def test_mention_flags_detects_features_in_review_text():
    flags = mention_flags(pd.Series(["love the pomodoro timer", "nothing relevant", None]))
    assert flags["pomodoro"].tolist() == [True, False, False]
    assert flags["timer"].tolist() == [True, False, False]
    assert "browser_extension" not in flags.columns


def test_praise_is_compared_with_complaints():
    table = praised_features(reviews_fixture(), min_reviews=10).set_index("feature")
    timer = table.loc["timer"]
    assert timer["positive_share"] == pytest.approx(0.6)
    assert timer["mean_app_share"] == pytest.approx(0.6)
    assert timer["negative_share"] == pytest.approx(0.5)
    assert timer["praise_to_complaint_ratio"] == pytest.approx(1.2)
    assert timer["most_praised_apps"] == "Loved (6)"
    pomodoro = table.loc["pomodoro"]
    assert pomodoro["positive_share"] == pytest.approx(0.6)
    assert pd.isna(pomodoro["praise_to_complaint_ratio"])


def test_mean_app_share_counts_every_app_once():
    big = pd.DataFrame({"app_key": "play:big", "app_name": "Big", "rating": 5, "sentiment": "positive",
                        "body": ["love the pomodoro"] * 90 + ["nice"] * 10})
    small = pd.DataFrame({"app_key": "play:small", "app_name": "Small", "rating": 5, "sentiment": "positive",
                          "body": ["nice"] * 10})
    pomodoro = praised_features(pd.concat([big, small], ignore_index=True), min_reviews=10).set_index("feature").loc["pomodoro"]
    assert pomodoro["positive_share"] == pytest.approx(90 / 110)
    assert pomodoro["mean_app_share"] == pytest.approx(0.45)
