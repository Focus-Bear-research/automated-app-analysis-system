from dashboard.data import reviews_as_of


def test_reviews_as_of_names_each_store_so_a_stale_one_shows():
    summary = {"last_review_date": "2026-12-25",
               "last_review_date_by_store": {"PlayStore": "2026-10-21", "AppStore": "2026-12-25"}}
    assert reviews_as_of(summary) == "Reviews up to App Store 2026-12-25, Google Play 2026-10-21"


def test_reviews_as_of_falls_back_to_the_overall_date_for_an_older_summary():
    assert reviews_as_of({"last_review_date": "2026-12-25"}) == "Reviews up to 2026-12-25"
