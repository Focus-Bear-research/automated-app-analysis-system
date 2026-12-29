"""Offline tests for scrapers/ios_reviews.py - Apple's feed is faked at requests.get."""
import re
from collections import Counter

import pandas as pd
import pytest

from scrapers import ios_reviews as ios
from scrapers import reviews_pipeline as rp
from scrapers.common import SORT_MOST_HELPFUL, SORT_MOST_RECENT

APP = "123456789"
PAGE_SIZE = rp.IOS_REVIEWS_PER_PAGE
URL_RX = re.compile(r"itunes\.apple\.com/(?P<country>\w+)/rss/customerreviews/page=(?P<page>\d+)/id=(?P<app>\d+)/sortby=(?P<sort>\w+)/")


def entry(review_id):
    return {
        "id": {"label": review_id}, "im:rating": {"label": "4"}, "title": {"label": f"title {review_id}"},
        "content": {"label": f"body {review_id}"}, "author": {"name": {"label": "someone"}},
        "updated": {"label": "2026-03-01T10:00:00-07:00"}, "im:version": {"label": "2.1"},
    }


def page(prefix, size=PAGE_SIZE):
    return [entry(f"{prefix}-{n}") for n in range(size)]


def pages(prefix, count):
    return {number: page(f"{prefix}{number}") for number in range(1, count + 1)}


class FakeResponse:
    def __init__(self, status_code, entries=()):
        self.status_code = status_code
        self._entries = list(entries)

    def json(self):
        return {"feed": {"entry": self._entries}}


@pytest.fixture
def app_store(monkeypatch):
    """app_store.feeds[(country, sort)] = {page: entries | status | [answer per request]}.

    Pages and feeds that are not listed answer 200 with no reviews, as Apple does.
    `app_store.requests` counts requests per (country, sort, page), without the
    checks on the reference apps, which have reviews unless `app_store.is_blank`.
    """
    class AppStore:
        feeds: dict = {}
        requests: Counter = Counter()

    store = AppStore()
    store.feeds, store.requests, store.sleeps, store.is_blank = {}, Counter(), [], False

    def fake_get(url, params=None, timeout=None):
        match = URL_RX.search(url)
        if match["app"] in rp.IOS_REFERENCE_APP_IDS:
            return FakeResponse(200, [] if store.is_blank else page("reference"))
        key = (match["country"], match["sort"], int(match["page"]))
        answer = store.feeds.get(key[:2], {}).get(key[2], [])
        if answer and isinstance(answer, list) and not isinstance(answer[0], dict):
            answer = answer[min(store.requests[key], len(answer) - 1)]
        store.requests[key] += 1
        return FakeResponse(answer) if isinstance(answer, int) else FakeResponse(200, answer)

    monkeypatch.setattr(rp.requests, "get", fake_get)
    monkeypatch.setattr(rp.time, "sleep", store.sleeps.append)
    return store


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """run("us,gb", ...) runs the command -> (exit code, saved reviews, skip report, printed text)."""
    out, skipped = tmp_path / "ios_reviews.csv.gz", tmp_path / "skipped.csv"

    def run_command(countries="us", *extra, apps=APP):
        monkeypatch.setattr("sys.argv", ["ios_reviews", "--app-ids", apps, "--countries", countries,
                                         "--out-csv", str(out), "--skip-report", str(skipped), *extra])
        try:
            ios.main()
            code = 0
        except SystemExit as stopped:
            code = stopped.code
        saved = pd.read_csv(out, dtype=str) if out.exists() else pd.DataFrame(columns=ios.IOS_CSV_COLS)
        report = pd.read_csv(skipped, dtype=str) if skipped.exists() else None
        return code, saved, report, capsys.readouterr().out

    run_command.out = out
    return run_command


# ------------------ throttling is never reported as "no reviews" ------------------

def test_a_429_that_never_recovers_is_reported_as_skipped(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: 429}
    code, saved, skipped, printed = run()
    assert app_store.requests["us", SORT_MOST_RECENT, 1] == rp.DEFAULT_RETRIES
    assert code == 1
    assert saved.empty
    assert skipped[["app_id", "country", "status"]].values.tolist() == [[APP, "us", "failed"]]
    assert "429" in skipped["reason"].item()
    assert "THIS SCRAPE IS INCOMPLETE" in printed


def test_a_429_that_recovers_leaves_a_clean_run(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: [429, page("a", 3)]}
    code, saved, skipped, printed = run()
    assert (code, len(saved), len(skipped)) == (0, 3, 0)
    assert "INCOMPLETE" not in printed


def test_a_404_is_accepted_as_no_reviews(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: 404}
    code, saved, skipped, printed = run()
    assert app_store.requests.total() == 1
    assert (code, len(saved)) == (0, 0)
    assert skipped.empty and skipped.columns.tolist() == rp.SKIP_REPORT_COLS
    assert "INCOMPLETE" not in printed


def test_a_country_without_reviews_is_not_a_problem(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: page("a", 2)}
    code, saved, skipped, _ = run("us,gb,de")
    assert (code, len(saved), len(skipped)) == (0, 2, 0)


@pytest.mark.parametrize("status", [429, 403], ids=["throttled", "refused"])
def test_pages_fetched_before_a_failure_are_kept_and_reported(app_store, run, status):
    app_store.feeds["us", SORT_MOST_RECENT] = {**pages("p", 2), 3: status}
    code, saved, skipped, _ = run()
    assert (code, len(saved)) == (1, 2 * PAGE_SIZE)
    assert "kept 100 partial rows" in skipped["reason"].item()


def test_a_block_stops_the_run_and_lists_what_was_not_tried(app_store, run):
    for country in ("us", "gb", "de", "fr"):
        app_store.feeds[country, SORT_MOST_RECENT] = {1: 503}
    code, _, skipped, _ = run("us,gb,de,fr", "--max-consecutive-failures", "2")
    assert code == 1
    assert skipped["status"].tolist() == ["failed", "failed", "not_attempted", "not_attempted"]
    assert {country for country, _, _ in app_store.requests} == {"us", "gb"}


# ------------------ blank feeds: HTTP 200 without reviews ------------------

def test_blank_feeds_for_every_app_are_throttling_not_no_reviews(app_store, run):
    app_store.is_blank = True
    code, _, skipped, printed = run("us,gb,de", "--max-consecutive-failures", "2")
    assert code == 1
    assert skipped["status"].tolist() == ["failed", "failed", "not_attempted"]
    assert "blank feeds" in skipped["reason"][0]
    assert "THIS SCRAPE IS INCOMPLETE" in printed


def test_an_app_that_had_reviews_cannot_come_back_empty_unnoticed(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: page("a", 4)}
    run()
    app_store.feeds.clear()
    code, saved, skipped, _ = run("us,gb")
    assert (code, len(saved)) == (1, 4)
    assert skipped[["country", "status"]].values.tolist() == [["us", "failed"]]
    assert "came back empty" in skipped["reason"].item()


def test_an_app_that_left_the_store_does_not_stop_the_run(app_store, run):
    for country in ("us", "gb", "de"):
        app_store.feeds[country, SORT_MOST_RECENT] = {1: page(country, 4)}
    run("us,gb,de")
    app_store.feeds.clear()
    _, _, skipped, _ = run("us,gb,de", "--max-consecutive-failures", "2")
    assert skipped["status"].tolist() == ["failed"] * 3


def test_a_blank_second_feed_is_reported(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = pages("recent", rp.IOS_MAX_PAGES)
    code, saved, skipped, _ = run()
    assert (code, len(saved)) == (1, 500)
    assert skipped["reason"].item().startswith("mosthelpful feed: came back empty")


# ------------------ empty pages in the middle of a feed ------------------

def test_an_empty_page_in_the_middle_is_requested_again(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {**pages("p", 3), 2: [[], page("p2")], 4: page("p4", 5)}
    code, saved, skipped, _ = run()
    assert (code, len(saved), len(skipped)) == (0, 3 * PAGE_SIZE + 5, 0)


def test_a_longer_gap_is_filled_by_fetching_the_feed_again(app_store, run):
    asked_in_first_pass = 1 + ios.EMPTY_PAGE_RETRIES
    app_store.feeds["us", SORT_MOST_RECENT] = {**pages("p", 2), 2: [[]] * asked_in_first_pass + [page("p2")], 3: page("p3", 5)}
    code, saved, skipped, _ = run()
    assert (code, len(saved), len(skipped)) == (0, 2 * PAGE_SIZE + 5, 0)
    assert rp.DEFAULT_RETRY_WAIT_SECONDS in app_store.sleeps


def test_a_gap_that_never_fills_is_reported(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {**pages("p", 3), 2: []}
    code, saved, skipped, _ = run()
    assert (code, len(saved)) == (1, 2 * PAGE_SIZE)
    assert "left page 2 of the feed empty" in skipped["reason"].item()


def test_a_gap_on_the_last_page_is_noticed(app_store, run):
    asked_in_first_pass = 1 + ios.EMPTY_PAGE_RETRIES
    app_store.feeds["us", SORT_MOST_RECENT] = {**pages("p", 1), 2: [[]] * asked_in_first_pass + [page("p2", 8)]}
    code, saved, skipped, _ = run()
    assert (code, len(saved), len(skipped)) == (0, PAGE_SIZE + 8, 0)


def test_a_feed_that_ends_on_a_full_page_is_complete(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = pages("p", 2)
    code, saved, skipped, _ = run()
    assert (code, len(saved), len(skipped)) == (0, 2 * PAGE_SIZE, 0)


def test_a_short_page_ends_the_feed(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: page("p1"), 2: page("p2", 20)}
    code, saved, _, _ = run()
    assert (code, len(saved)) == (0, PAGE_SIZE + 20)
    # Page 3 is asked for once to confirm the end, not retried as a possible gap.
    assert app_store.requests["us", SORT_MOST_RECENT, 3] == 1
    assert app_store.requests["us", SORT_MOST_RECENT, 4] == 0


# ------------------ the second, "most helpful" feed ------------------

def test_an_app_at_the_cap_also_gets_its_most_helpful_reviews(app_store, run):
    recent = pages("recent", rp.IOS_MAX_PAGES)
    app_store.feeds["us", SORT_MOST_RECENT] = recent
    app_store.feeds["us", SORT_MOST_HELPFUL] = {1: recent[1], 2: page("old", 7)}
    code, saved, _, _ = run()
    assert code == 0
    assert saved.columns.tolist() == ios.IOS_CSV_COLS
    assert saved["sort"].value_counts().to_dict() == {SORT_MOST_RECENT: 500, SORT_MOST_HELPFUL: 7}
    assert saved["review_id"].is_unique


def test_an_app_below_the_cap_is_not_asked_for_a_second_feed(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = pages("recent", rp.IOS_MAX_PAGES - 1)
    run()
    assert {sort for _, sort, _ in app_store.requests} == {SORT_MOST_RECENT}


def test_a_failed_second_feed_is_reported_with_its_name(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = pages("recent", rp.IOS_MAX_PAGES)
    app_store.feeds["us", SORT_MOST_HELPFUL] = {1: 429}
    code, saved, skipped, _ = run()
    assert (code, len(saved)) == (1, 500)
    assert skipped["reason"].item().startswith("mosthelpful feed: gave up")


# ------------------ output file ------------------

def test_every_country_is_appended_to_one_readable_compressed_file(app_store, run):
    for country in ("us", "gb", "de"):
        app_store.feeds[country, SORT_MOST_RECENT] = {1: page(country, 4)}
    _, saved, _, _ = run("us,gb,de")
    assert run.out.read_bytes()[:2] == b"\x1f\x8b"
    assert saved["country"].tolist() == ["us"] * 4 + ["gb"] * 4 + ["de"] * 4


def test_running_again_adds_only_new_reviews(app_store, run):
    app_store.feeds["us", SORT_MOST_RECENT] = {1: page("a", 4)}
    run()
    app_store.feeds["us", SORT_MOST_RECENT] = {1: [entry("new"), *page("a", 4)]}
    _, saved, _, printed = run()
    assert len(saved) == 5
    assert "5 fetched, 1 new" in printed


def test_a_file_without_the_sort_column_is_not_appended_to(app_store, run):
    pd.DataFrame(columns=rp.CSV_COLS).to_csv(run.out, index=False)
    before = run.out.read_bytes()
    app_store.feeds["us", SORT_MOST_RECENT] = {1: page("a", 4)}
    code, _, _, _ = run()
    assert "misalign" in code
    assert run.out.read_bytes() == before


def test_an_apify_run_that_does_not_return_is_not_an_empty_answer():
    class Client:
        def actor(self, _name):
            return self

        def call(self, **_kwargs):
            return None

    outcome = ios.fetch_apify(Client(), APP, "us", "en", 10)
    assert not outcome.is_complete
