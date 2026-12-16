import numpy as np
import pandas as pd
import pytest

from etl.fine_feature_outcomes import (
    COL_BYPASS_SHARE,
    COL_SCORE,
    MIN_APPS_PER_GROUP,
    adjusted_effect,
    benjamini_hochberg,
    feature_outcomes,
    load_apps,
    score_outcomes,
)
from llm.fine_features import REVIEW_RECOMMENDED, FineFeature

APP_COUNT = 120


def write_inputs(tmp_path, rating_boost: float = 1.0):
    """Apps where cross-device blocking goes with ten times the ratings and a higher star rating."""
    random = np.random.default_rng(0)
    keys = [f"play:app{n}" for n in range(APP_COUNT)]
    has = np.arange(APP_COUNT) % 2
    fine = pd.DataFrame({"app_key": keys, **{feature.value: 0 for feature in FineFeature}, "error": ""})
    fine[FineFeature.CROSS_DEVICE_BLOCKING.value] = has
    pd.concat([fine, pd.DataFrame({"app_key": ["play:failed"], "error": ["timed out"]})]).to_csv(tmp_path / "fine.csv", index=False)
    pd.DataFrame({"app_key": [*keys, "play:failed"], "store": "playstore",
                  "rating_count": [*(1000 * np.where(has, 10, 1) * random.uniform(0.8, 1.2, APP_COUNT)), 5],
                  "rating_avg": [*(4.0 + rating_boost * 0.5 * has + random.normal(0, 0.05, APP_COUNT)), 3.0]}).to_csv(tmp_path / "apps.csv", index=False)
    pd.DataFrame({"app_key": [*keys, "play:failed"], "app_type": "app_blocker"}).to_csv(tmp_path / "taxonomy.csv", index=False)
    pd.DataFrame({"app_key": [keys[0], keys[0], keys[1]], "theme": ["too_easy_to_bypass", "pricing", "pricing"],
                  "share": [0.4, 0.2, 0.5]}).to_csv(tmp_path / "complaints.csv", index=False)
    return load_apps(tmp_path / "apps.csv", tmp_path / "taxonomy.csv", tmp_path / "fine.csv", tmp_path / "complaints.csv")


def test_apps_whose_labelling_failed_are_left_out(tmp_path):
    assert "play:failed" not in write_inputs(tmp_path)["app_key"].tolist()


def test_an_app_with_complaints_but_none_about_bypassing_has_a_share_of_zero(tmp_path):
    shares = write_inputs(tmp_path).set_index("app_key")[COL_BYPASS_SHARE]
    assert shares["play:app0"] == 0.4
    assert shares["play:app1"] == 0.0
    assert np.isnan(shares["play:app2"])


def test_the_score_counts_only_review_recommended_features(tmp_path):
    apps = write_inputs(tmp_path)
    apps[FineFeature.STRICT_MODE.value] = 1
    assert FineFeature.CROSS_DEVICE_BLOCKING in REVIEW_RECOMMENDED
    assert apps[COL_SCORE].tolist() == apps[FineFeature.CROSS_DEVICE_BLOCKING.value].tolist()


def test_a_feature_that_goes_with_popularity_and_rating_is_found(tmp_path):
    outcomes = feature_outcomes(write_inputs(tmp_path), own=None).set_index("feature")
    row = outcomes.loc[FineFeature.CROSS_DEVICE_BLOCKING.value]
    assert row["popularity_ratio"] == pytest.approx(10, rel=0.1)
    # Held equal for popularity, which the feature fully explains here, so the interval is what matters.
    assert row["rating_difference_low"] < 0.5 < row["rating_difference_high"]
    assert "popularity" in row["holds_after_correction"]
    assert pd.isna(row["focus_bear_has"])


def test_a_feature_too_few_apps_have_gets_no_estimate(tmp_path):
    apps = write_inputs(tmp_path)
    apps.loc[apps.index[: MIN_APPS_PER_GROUP - 1], FineFeature.STRICT_MODE.value] = 1
    assert adjusted_effect(apps, FineFeature.STRICT_MODE.value, "log_rating_count") == {}
    row = feature_outcomes(apps, own=None).set_index("feature").loc[FineFeature.STRICT_MODE.value]
    assert pd.isna(row["popularity_ratio"])


def test_focus_bear_flags_are_reported(tmp_path):
    own = pd.Series({feature.value: 0 for feature in FineFeature})
    own[FineFeature.CROSS_DEVICE_BLOCKING.value] = 1
    outcomes = feature_outcomes(write_inputs(tmp_path), own).set_index("feature")
    assert outcomes.loc["cross_device_blocking", "focus_bear_has"]
    assert not outcomes.loc["strict_mode", "focus_bear_has"]


def test_score_is_tested_against_each_outcome_for_both_scopes(tmp_path):
    scores = score_outcomes(write_inputs(tmp_path).assign(bypass_complaint_share=0.1))
    assert scores["scope"].tolist() == ["all apps"] * 3 + ["app blockers"] * 3 + ["self-control tools"] * 3
    popularity = scores.iloc[0]
    assert popularity["effect"] == pytest.approx(10, rel=0.1)


def test_correction_for_many_tests_keeps_only_strong_results():
    p_values = pd.Series([0.001, 0.045, 0.045, 0.045, 0.5, None])
    assert benjamini_hochberg(p_values).tolist() == [True, False, False, False, False, False]
