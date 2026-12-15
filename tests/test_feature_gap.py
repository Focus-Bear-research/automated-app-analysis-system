import pandas as pd
import pytest

from etl.feature_gap import competitor_flags, feature_gap, own_flags

FEATURES_LONG = pd.DataFrame({
    "app_key": ["a", "a", "b", "b", "c", "c", "chatbot", "chatbot"],
    "feature": ["blocking", "block_removal"] * 4,
    "flag": [1, 1, 0, 0, 1, 1, 1, 1],
})
TAXONOMY = pd.DataFrame({
    "app_key": ["a", "b", "c", "chatbot"], "in_scope": [1, 1, 1, 0],
    "app_type": ["app_blocker", "meditation_wellbeing", "focus_timer", "not_relevant"],
    **{m: [1, 0, 0, 0] for m in ("planning_organisation", "habit_building", "mindfulness_relaxation", "mood_journaling",
                                 "social_accountability", "coaching_education", "external_supervision")},
})
PRAISE = pd.DataFrame({"feature": ["blocking"], "praise_to_complaint_ratio": [0.3], "positive_mentions": [470]})


def test_irrelevant_apps_are_not_competitors():
    competitors = competitor_flags(FEATURES_LONG, TAXONOMY)
    assert set(competitors.index) == {"a", "b", "c"}


def test_focus_bear_has_a_feature_if_any_listing_does_and_the_coder_decides_clusters():
    own_features = pd.DataFrame({"app_key": ["ios", "play", "ios", "play"], "feature": ["blocking", "blocking", "block_removal", "block_removal"],
                                 "llm_status": ["absent", "present", "present", "present"]})
    own_clusters = pd.DataFrame({"app_key": ["ios", "play"], "feature": ["block_removal"] * 2, "predicted_flag": [0, 0]})
    own_taxonomy = TAXONOMY.head(1)
    own = own_flags(own_features, own_clusters, own_taxonomy)
    assert own["blocking"]
    assert not own["block_removal"]
    assert own["habit_building"]


def test_shares_are_over_all_and_over_direct_competitors():
    competitors = competitor_flags(FEATURES_LONG, TAXONOMY)
    own = pd.Series({"blocking": False, "habit_building": True, "browser_extension": True})
    gap = feature_gap(competitors, pd.Series({"a": 100, "b": 5, "c": 50}), own, PRAISE).set_index("feature")
    assert "browser_extension" not in gap.index
    assert gap.loc["blocking", "share_all_competitors"] == pytest.approx(2 / 3)
    assert gap.loc["blocking", "share_direct_competitors"] == pytest.approx(1.0)
    assert gap.loc["blocking", "praise_to_complaint_ratio"] == pytest.approx(0.3)
    assert gap.loc["habit_building", "share_direct_competitors"] == pytest.approx(0.5)
    assert bool(gap.loc["habit_building", "focus_bear_has"])
