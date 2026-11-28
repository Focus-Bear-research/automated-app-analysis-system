import pandas as pd
import pytest

from etl.survivorship import (
    ALL_STORES,
    survival_by_feature,
    survival_by_feature_across_stores,
    survival_by_store,
)

PLAY = "Google Play"
CHROME = "Chrome Web Store"
FEATURE = "Block: Time limit"


def apps_fixture() -> pd.DataFrame:
    play_with = pd.DataFrame({"store": PLAY, "Status": ["Operational"] * 24 + ["Defunct"] * 8, FEATURE: 1})
    play_without = pd.DataFrame({"store": PLAY, "Status": ["Operational"] * 8 + ["Defunct"] * 24, FEATURE: None})
    chrome = pd.DataFrame({"store": CHROME, "Status": ["Operational"] * 4 + ["Unknown"] * 6, FEATURE: 1})
    return pd.concat([play_with, play_without, chrome], ignore_index=True)


def test_unknown_status_is_left_out_of_the_rates():
    rates = survival_by_store(apps_fixture()).set_index("group")
    assert rates.loc[CHROME, "apps"] == 4
    assert rates.loc[PLAY, "survival_rate"] == pytest.approx(0.5)
    assert rates.loc[ALL_STORES, "apps"] == 68
    assert rates.loc[PLAY, "low"] < 0.5 < rates.loc[PLAY, "high"]


def test_feature_comparison_is_within_one_store():
    comparison = survival_by_feature(apps_fixture(), [FEATURE], PLAY)
    row = comparison.iloc[0]
    assert (row["apps_with"], row["apps_without"]) == (32, 32)
    assert row["survival_with"] == pytest.approx(0.75)
    assert row["survival_without"] == pytest.approx(0.25)
    assert row["difference"] == pytest.approx(0.5)
    assert not row["intervals_overlap"]


def test_features_with_too_few_apps_are_skipped():
    assert survival_by_feature(apps_fixture(), [FEATURE], CHROME).empty


def test_small_gaps_are_flagged_as_overlapping():
    apps = pd.DataFrame({
        "store": PLAY,
        "Status": ["Operational"] * 7 + ["Defunct"] * 5 + ["Operational"] * 5 + ["Defunct"] * 7,
        FEATURE: [1] * 12 + [0] * 12,
    })
    assert survival_by_feature(apps, [FEATURE], PLAY).iloc[0]["intervals_overlap"]


def test_store_adjusted_difference_ignores_the_gap_between_stores():
    # The feature lives mostly in a store where everything dies, but within
    # each store apps with it survive exactly as often as apps without it.
    doomed_store = pd.DataFrame({"store": CHROME, "Status": ["Defunct"] * 40, FEATURE: [1] * 30 + [0] * 10})
    healthy_store = pd.DataFrame({"store": PLAY, "Status": ["Operational"] * 40, FEATURE: [1] * 10 + [0] * 30})
    apps = pd.concat([doomed_store, healthy_store], ignore_index=True)
    row = survival_by_feature_across_stores(apps, [FEATURE]).iloc[0]
    assert row["survival_rate"] == pytest.approx(0.25)
    assert row["store_adjusted_difference"] == pytest.approx(0.0)
