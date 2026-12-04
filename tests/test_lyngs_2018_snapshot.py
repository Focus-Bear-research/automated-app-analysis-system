import pandas as pd

from scripts.build_lyngs_2018_snapshot import (
    STORE_APP_STORE,
    STORE_CHROME_WEB_STORE,
    STORE_GOOGLE_PLAY,
    app_store_rows,
    chrome_rows,
    play_rows,
    store_id,
    to_count,
)
from scripts.validate_features_against_lyngs import FOLD_DEVELOPMENT, FOLD_HELD_OUT, fold_of

CHROME_ID = "abcdefghijklmnopabcdefghijklmnop"


def test_store_id_is_read_from_each_stores_url_shape():
    assert store_id(STORE_GOOGLE_PLAY, "https://play.google.com/store/apps/details?id=cc.forestapp&hl=en") == "cc.forestapp"
    assert store_id(STORE_APP_STORE, "https://itunes.apple.com/gb/app/forest/id866450515?mt=8") == "866450515"
    assert store_id(STORE_CHROME_WEB_STORE, f"https://chrome.google.com/webstore/detail/forest/{CHROME_ID}") == CHROME_ID
    assert store_id(STORE_GOOGLE_PLAY, None) is None
    assert store_id("Some other store", "https://example.com") is None


def test_counts_drop_thousands_separators_and_plus_signs():
    assert to_count("5,000,000+") == 5_000_000
    assert to_count("") is None
    assert to_count(None) is None


def test_play_rows_keep_rating_installs_and_dates():
    scrape = [{"results": [{"appId": "cc.forestapp", "score": "4.38", "ratings": "75011", "minInstalls": "5000000",
                            "free": True, "released": "Aug 25, 2014", "updated": "1534924885000",
                            "summary": "The best cure.", "description": "Stay focused."}]}]
    row = next(play_rows(scrape))
    assert row["store_id"] == "cc.forestapp"
    assert row["rating_2018"] == 4.38
    assert row["users_2018"] == 5_000_000
    assert row["released"] == "2014-08-25"
    assert row["last_updated_2018"] == "2018-08-22"
    assert row["description_2018"] == "The best cure. Stay focused."


def test_app_store_rows_have_no_user_count():
    scrape = [{"results": [{"id": 866450515, "score": 5, "reviews": 4658, "free": False,
                            "released": "2014-05-10T07:46:44Z", "updated": "2018-08-17T01:38:28Z",
                            "description": "Stay focused."}]}]
    row = next(app_store_rows(scrape))
    assert row["store_id"] == "866450515"
    assert row["users_2018"] is None
    assert row["rating_count_2018"] == 4658
    assert row["last_updated_2018"] == "2018-08-17"


def test_chrome_rows_read_the_scraped_header_and_skip_entries_without_an_id():
    listed = {"searchData": {"storeURL": f"https://chrome.google.com/webstore/detail/df-tube/{CHROME_ID}"},
              "scrapedData": {"header": {"userCount": "75,662", "rating": "4.48", "ratingCount": "282"},
                              "overview": {"summary": "Focus on YouTube.", "description": "Hides the feed.",
                                           "lastUpdatedDate": "August 15, 2018"}}}
    no_id = {"searchData": {"storeURL": ""}, "scrapedData": {"header": {}, "overview": {}}}
    rows = list(chrome_rows([listed, no_id]))
    assert len(rows) == 1
    assert rows[0]["users_2018"] == 75_662
    assert rows[0]["last_updated_2018"] == "2018-08-15"
    assert rows[0]["description_2018"] == "Focus on YouTube. Hides the feed."


def test_fold_split_is_stable_and_roughly_even():
    keys = pd.Series([f"https://example.com/app/{number}" for number in range(400)])
    folds = keys.map(fold_of)
    assert folds.tolist() == keys.map(fold_of).tolist()
    assert set(folds) == {FOLD_DEVELOPMENT, FOLD_HELD_OUT}
    assert 150 < (folds == FOLD_HELD_OUT).sum() < 250
