import pandas as pd
import pytest

from etl.survivorship import (
    ALL_STORES,
    COLUMN_MONTHS_SINCE_UPDATE,
    COLUMN_RATING_COUNT_2018,
    COLUMN_USERS_2018,
    USERS_2018_BANDS,
    rated_enough,
    store_adjusted_difference,
    store_and_popularity_strata,
    survival_by_band,
    survival_by_feature,
    survival_by_feature_across_stores,
    survival_by_store,
    verified,
    with_months_since_update,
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


def test_survival_by_band_groups_apps_by_their_2018_value():
    apps = pd.DataFrame({
        "store": PLAY,
        "Status": ["Operational", "Defunct", "Defunct", "Operational", "Unknown"],
        COLUMN_USERS_2018: [50, 99, 100, 5_000_000, 50],
    })
    rates = survival_by_band(apps, COLUMN_USERS_2018, USERS_2018_BANDS).set_index("group")
    assert rates.loc["Under 100", ["apps", "surviving"]].tolist() == [2, 1]
    assert rates.loc["100 to 999", "apps"] == 1
    assert rates.loc["100,000 or more", "survival_rate"] == 1.0
    assert "1,000 to 9,999" not in rates.index


def test_rating_bands_ignore_apps_with_too_few_ratings():
    apps = pd.DataFrame({COLUMN_RATING_COUNT_2018: [3, 20, None]})
    assert rated_enough(apps).index.tolist() == [1]


def test_months_since_update_is_measured_from_the_2018_scrape():
    apps = pd.DataFrame({"last_updated_2018": ["2018-08-27", "2017-08-27", "2018-09-30", None]})
    months = with_months_since_update(apps)[COLUMN_MONTHS_SINCE_UPDATE]
    assert months[0] == 0
    assert months[1] == pytest.approx(12, abs=0.1)
    assert months[2] == 0
    assert pd.isna(months[3])


def test_popularity_adjustment_removes_a_gap_that_popularity_explains():
    """Every popular app has the feature and survives; within a popularity band there is no gap."""
    popular = pd.DataFrame({"store": PLAY, "Status": ["Operational"] * 18 + ["Defunct"] * 2,
                            COLUMN_RATING_COUNT_2018: 5_000, FEATURE: [1] * 10 + [None] * 10})
    popular.loc[[0, 19], "Status"] = ["Defunct", "Operational"]
    popular.loc[[9, 18], "Status"] = ["Operational", "Defunct"]
    obscure = pd.DataFrame({"store": PLAY, "Status": ["Operational"] * 4 + ["Defunct"] * 36,
                            COLUMN_RATING_COUNT_2018: 2, FEATURE: [1, None] * 20})
    apps = verified(pd.concat([popular, obscure, obscure.assign(**{FEATURE: None})], ignore_index=True))
    has_feature = apps[FEATURE] == 1

    by_store = store_adjusted_difference(apps, has_feature)
    by_popularity = store_adjusted_difference(apps, has_feature, store_and_popularity_strata(apps))
    assert by_store > 0.15
    assert abs(by_popularity) < 0.05


def test_a_developer_with_several_apps_counts_once():
    from etl.survivorship import one_row_per_developer

    apps = pd.DataFrame({
        "url": ["a", "b", "c", "d"],
        "store": ["Google Play", "Google Play", "Chrome Web Store", "Chrome Web Store"],
        "developer_2018": ["Seekrtech Co., Ltd.", "SEEKRTECH", "Solo Dev", None],
        "Status": ["Operational", "Defunct", "Defunct", "Unknown"],
        "Reward": [1, 0, 0, 1],
    })
    developers = one_row_per_developer(apps, ["Reward"]).set_index("developer_key")
    assert len(developers) == 2
    assert developers.loc["seekrtech", "apps"] == 2
    assert developers.loc["seekrtech", "Status"] == "Operational"
    assert developers.loc["seekrtech", "Reward"] == 1
    assert developers.loc["solodev", "Status"] == "Defunct"
