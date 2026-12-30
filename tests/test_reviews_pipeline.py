"""Offline tests for scrapers/reviews_pipeline.py - every store call is faked."""
import json

import pandas as pd
import pytest
import requests

from scrapers import reviews_pipeline as rp
from scrapers.common import STORE_CWS, STORE_IOS, STORE_PLAY

APP_ID = "com.example.focus"
IOS_APP_ID = "123456789"


def make_review(review_id, body=None, store=STORE_PLAY, app_id=APP_ID):
    return {
        "store": store, "app_id": app_id, "app_key": rp.compute_app_key(store, app_id),
        "country": "au", "lang": "en", "review_id": review_id, "user_name": "u", "rating": 5,
        "title": "", "body": body or f"review text {review_id}", "version": "1.0",
        "at": "2026-01-01T00:00:00Z", "special_reviews": False,
    }


def fake_sequence(*results):
    """A fetcher that returns (or raises) each result in turn, repeating the last."""
    calls = []

    def fetcher(*args, **kwargs):
        calls.append(args)
        outcome = results[min(len(calls) - 1, len(results) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    fetcher.calls = calls
    return fetcher


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


def ios_entry(review_id, rating="5"):
    return {
        "id": {"label": review_id}, "im:rating": {"label": rating}, "title": {"label": f"title {review_id}"},
        "content": {"label": f"body {review_id}"}, "author": {"name": {"label": "someone"}},
        "updated": {"label": "2026-03-01T10:00:00-07:00"}, "im:version": {"label": "2.1"},
    }


APP_METADATA_ENTRY = {"id": {"label": "app"}, "title": {"label": "The App"}, "im:name": {"label": "The App"}}


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def fetch(monkeypatch, sleeps):
    """fetch(store, play=..., ios=...) -> FetchOutcome, with fake fetchers and no real sleeping."""
    def run(store, play=None, ios=None, retries=3):
        monkeypatch.setattr(rp, "fetch_play_reviews", play or fake_sequence([]))
        monkeypatch.setattr(rp, "fetch_ios_reviews", ios or fake_sequence([]))
        return rp.fetch_reviews_with_retry(store, APP_ID, "au", "en", 10, retries=retries,
                                           base_wait=30.0, sleep=sleeps.append)
    return run


# ------------------ iOS RSS parsing ------------------

def test_first_entry_is_kept_when_it_is_a_review():
    page = {"feed": {"entry": [ios_entry("r1"), ios_entry("r2")]}}
    assert [e["id"]["label"] for e in rp.parse_ios_feed_page(page)] == ["r1", "r2"]


def test_app_metadata_entry_is_dropped_wherever_it_is():
    page = {"feed": {"entry": [APP_METADATA_ENTRY, ios_entry("r1"), ios_entry("r2")]}}
    assert [e["id"]["label"] for e in rp.parse_ios_feed_page(page)] == ["r1", "r2"]


def test_single_review_page_is_an_object_not_a_list():
    assert len(rp.parse_ios_feed_page({"feed": {"entry": ios_entry("only")}})) == 1


def test_empty_feed_has_no_reviews():
    assert rp.parse_ios_feed_page({"feed": {}}) == []
    assert rp.parse_ios_feed_page({}) == []


def test_fetch_ios_reviews_returns_every_review_on_every_page(monkeypatch):
    pages = {
        1: FakeResponse(200, {"feed": {"entry": [ios_entry("r1"), ios_entry("r2")]}}),
        2: FakeResponse(200, {"feed": {"entry": [ios_entry("r3")]}}),
        3: FakeResponse(404),
    }
    monkeypatch.setattr(rp.requests, "get", lambda url, **_: pages[int(url.split("page=")[1].split("/")[0])])
    monkeypatch.setattr(rp.time, "sleep", lambda _seconds: None)
    rows = rp.fetch_ios_reviews(f"id{IOS_APP_ID}", "us", "en", max_per_app=500)
    assert [row["review_id"] for row in rows] == ["r1", "r2", "r3"]
    first = rows[0]
    assert (first["store"], first["app_key"], first["rating"]) == (STORE_IOS, f"ios:id{IOS_APP_ID}", 5)
    assert first["at"] == "2026-03-01T17:00:00Z"
    assert first["title"] == "title r1"


@pytest.mark.parametrize("status", [429, 503])
def test_ios_throttling_is_transient(monkeypatch, status):
    monkeypatch.setattr(rp.requests, "get", lambda *_a, **_k: FakeResponse(status))
    with pytest.raises(rp.TransientFetchError):
        rp.fetch_ios_reviews(IOS_APP_ID, "au", "en", 10)


@pytest.mark.parametrize("reference_apps_with_reviews", [0, 1, 2], ids=["throttled", "one-is-blank", "no-reviews"])
def test_ios_blank_feed_is_checked_against_apps_that_have_reviews(monkeypatch, reference_apps_with_reviews):
    answering = rp.IOS_REFERENCE_APP_IDS[len(rp.IOS_REFERENCE_APP_IDS) - reference_apps_with_reviews:]

    def fake_get(url, **_):
        has_reviews = any(f"id={app_id}/" in url for app_id in answering)
        return FakeResponse(200, {"feed": {"entry": [ios_entry("r1")] if has_reviews else []}})

    monkeypatch.setattr(rp.requests, "get", fake_get)
    if not answering:
        with pytest.raises(rp.TransientFetchError, match="blank feeds"):
            rp.fetch_ios_reviews(IOS_APP_ID, "au", "en", 10)
    else:
        assert rp.fetch_ios_reviews(IOS_APP_ID, "au", "en", 10) == []


def test_ios_404_is_a_real_empty(monkeypatch):
    monkeypatch.setattr(rp.requests, "get", lambda *_a, **_k: FakeResponse(404))
    assert rp.fetch_ios_reviews(IOS_APP_ID, "au", "en", 10) == []


@pytest.mark.parametrize("status", [400, 403])
def test_ios_other_client_errors_are_permanent(monkeypatch, status):
    monkeypatch.setattr(rp.requests, "get", lambda *_a, **_k: FakeResponse(status))
    with pytest.raises(rp.PermanentFetchError):
        rp.fetch_ios_reviews(IOS_APP_ID, "au", "en", 10)


def test_ios_failure_on_a_later_page_keeps_earlier_pages(monkeypatch):
    pages = {1: FakeResponse(200, {"feed": {"entry": [ios_entry("r1")]}}), 2: FakeResponse(429)}
    monkeypatch.setattr(rp.requests, "get", lambda url, **_: pages[int(url.split("page=")[1].split("/")[0])])
    monkeypatch.setattr(rp.time, "sleep", lambda _seconds: None)
    with pytest.raises(rp.TransientFetchError) as raised:
        rp.fetch_ios_reviews(IOS_APP_ID, "au", "en", 500)
    assert [row["review_id"] for row in raised.value.partial_rows] == ["r1"]


def test_play_rows_have_no_title_and_keep_the_version():
    row = rp._play_review_to_row(
        {"reviewId": "p1", "content": "great for my ADHD", "reviewCreatedVersion": "4.96.0", "score": 5},
        APP_ID, "au", "en",
    )
    assert (row["title"], row["version"], row["special_reviews"]) == ("", "4.96.0", True)


# ------------------ retry policy ------------------

def test_rows_are_returned_without_retry(fetch, sleeps):
    play = fake_sequence([make_review("r1")])
    outcome = fetch(STORE_PLAY, play=play)
    assert (len(outcome.rows), outcome.skip_reason, len(play.calls), sleeps) == (1, None, 1, [])


def test_play_app_with_no_reviews_costs_one_cheap_confirmation_and_is_not_a_skip(fetch, sleeps):
    play = fake_sequence([])
    outcome = fetch(STORE_PLAY, play=play, retries=4)
    assert outcome.rows == []
    assert outcome.is_complete
    assert len(play.calls) == 2
    assert sleeps == [rp.EMPTY_CONFIRMATION_WAIT_SECONDS]


def test_play_empty_then_rows_recovers_the_reviews(fetch):
    outcome = fetch(STORE_PLAY, play=fake_sequence([], [make_review("r1")]))
    assert len(outcome.rows) == 1
    assert outcome.is_complete


def test_ios_empty_is_trusted_immediately(fetch, sleeps):
    ios = fake_sequence([])
    outcome = fetch(STORE_IOS, ios=ios)
    assert (outcome.rows, outcome.is_complete, len(ios.calls), sleeps) == ([], True, 1, [])


def test_permanent_error_is_not_retried_and_is_reported(fetch, sleeps):
    play = fake_sequence(rp.PermanentFetchError("Play app not found: com.example.focus"))
    outcome = fetch(STORE_PLAY, play=play, retries=4)
    assert len(play.calls) == 1
    assert sleeps == []
    assert "permanent" in outcome.skip_reason
    assert "not found" in outcome.skip_reason


def test_http_404_from_a_fetcher_is_permanent(fetch):
    response = requests.Response()
    response.status_code = 404
    ios = fake_sequence(requests.HTTPError("404 Not Found", response=response))
    outcome = fetch(STORE_IOS, ios=ios, retries=4)
    assert len(ios.calls) == 1
    assert not outcome.is_complete


def test_unsupported_store_is_reported_without_retry(fetch, sleeps):
    outcome = fetch("ChromeWS")
    assert "not supported" in outcome.skip_reason
    assert sleeps == []


def test_network_error_backs_off_then_recovers(fetch, sleeps):
    play = fake_sequence(ConnectionError("getaddrinfo failed"), rp.TransientFetchError("HTTP 429"), [make_review("r1")])
    outcome = fetch(STORE_PLAY, play=play, retries=4)
    assert len(outcome.rows) == 1
    assert outcome.is_complete
    assert sleeps == [30.0, 60.0]


def test_persistent_throttling_gives_up_with_a_reason(fetch, sleeps):
    ios = fake_sequence(rp.TransientFetchError("App Store HTTP 429"))
    outcome = fetch(STORE_IOS, ios=ios, retries=3)
    assert len(ios.calls) == 3
    assert sleeps == [30.0, 60.0]
    assert outcome.rows == []
    assert "429" in outcome.skip_reason


def test_partial_rows_survive_when_every_attempt_fails(fetch):
    partial = [make_review("r1", store=STORE_IOS, app_id=IOS_APP_ID)]
    ios = fake_sequence(rp.TransientFetchError("App Store HTTP 429", partial_rows=partial))
    outcome = fetch(STORE_IOS, ios=ios, retries=2)
    assert outcome.rows == partial
    assert not outcome.is_complete
    assert "partial" in outcome.skip_reason


# ------------------ writer: each review exactly once ------------------

@pytest.fixture
def run_pipeline(tmp_path, monkeypatch):
    """run(play_results_by_app) -> (RunReport, output DataFrame); reuses one output CSV across calls."""
    apps_csv = tmp_path / "apps.csv"
    out_csv = tmp_path / "reviews.csv"
    skip_csv = tmp_path / "skipped.csv"
    monkeypatch.setattr(rp, "load_excluded_app_keys", lambda: set())
    monkeypatch.setattr(rp.time, "sleep", lambda _seconds: None)

    def run(results_by_app, flush_every=2, **kwargs):
        pd.DataFrame({"app_key": [f"play:{app}" for app in results_by_app], "title": "x"}).to_csv(apps_csv, index=False)

        def fake_play(app_id, lang, country, max_per_app):
            result = results_by_app[app_id]
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(rp, "fetch_play_reviews", fake_play)
        report = rp.run_reviews_to_csv(
            str(apps_csv), str(out_csv), ["play"], ["au"], ["en"], max_per_app=100, since_days=0,
            flush_every=flush_every, retry_wait=0, skip_report=str(skip_csv), **kwargs,
        )
        written = pd.read_csv(out_csv, dtype=str) if out_csv.exists() else pd.DataFrame(columns=rp.CSV_COLS)
        return report, written

    run.skip_csv = skip_csv
    return run


def reviews_for(app_id, count, start=0):
    return [make_review(f"{app_id}-{i}", app_id=app_id) for i in range(start, start + count)]


def test_multiple_flushes_write_each_review_exactly_once(run_pipeline):
    apps = {f"app{n}": reviews_for(f"app{n}", 3) for n in range(5)}
    report, written = run_pipeline(apps, flush_every=2)
    assert len(written) == 15
    assert written["review_id"].is_unique
    assert report.rows_written == 15
    assert list(written.columns) == rp.CSV_COLS


def test_resume_appends_only_new_reviews(run_pipeline):
    run_pipeline({"app0": reviews_for("app0", 3)})
    report, written = run_pipeline({"app0": reviews_for("app0", 5), "app1": reviews_for("app1", 2)})
    assert report.rows_written == 4
    assert len(written) == 7
    assert written["review_id"].is_unique


def test_rerunning_the_same_scrape_adds_nothing(run_pipeline):
    apps = {"app0": reviews_for("app0", 4)}
    run_pipeline(apps)
    report, written = run_pipeline(apps)
    assert (report.rows_written, len(written)) == (0, 4)


def test_overwrite_starts_from_an_empty_file(run_pipeline):
    run_pipeline({"app0": reviews_for("app0", 4)})
    _, written = run_pipeline({"app0": reviews_for("app0", 2)}, overwrite=True)
    assert len(written) == 2


def test_same_text_under_a_new_id_is_written_once(run_pipeline):
    duplicate_text = [make_review("a", body="Great app!", app_id="app0"), make_review("b", body="great app", app_id="app0")]
    _, written = run_pipeline({"app0": duplicate_text})
    assert written["review_id"].tolist() == ["a"]


def test_same_text_for_another_app_is_kept(run_pipeline):
    apps = {"app0": [make_review("a", body="Great app!", app_id="app0")],
            "app1": [make_review("b", body="Great app!", app_id="app1")]}
    _, written = run_pipeline(apps)
    assert len(written) == 2


def test_report_separates_failures_from_genuinely_empty_apps(run_pipeline):
    apps = {f"app{n}": reviews_for(f"app{n}", 1) for n in range(8)}
    apps["gone"] = rp.PermanentFetchError("Play app not found: gone")
    apps["quiet"] = []
    report, written = run_pipeline(apps)
    assert len(written) == 8
    assert (report.attempted, report.completed) == (10, 9)
    assert [row["app_id"] for row in report.failed] == ["gone"]
    assert not report.is_complete

    skipped = pd.read_csv(run_pipeline.skip_csv)
    assert set(zip(skipped["app_id"], skipped["status"], strict=True)) == {("gone", "failed"), ("quiet", "empty")}
    assert "not found" in skipped.loc[skipped["app_id"] == "gone", "reason"].item()


def test_a_few_empty_apps_do_not_make_the_run_incomplete(run_pipeline):
    apps = {f"app{n}": reviews_for(f"app{n}", 1) for n in range(9)}
    apps["quiet"] = []
    report, _ = run_pipeline(apps)
    assert report.is_complete


def test_mostly_empty_play_run_is_flagged_as_throttled(run_pipeline):
    apps = {f"app{n}": [] for n in range(4)}
    apps["ok"] = reviews_for("ok", 1)
    report, _ = run_pipeline(apps)
    assert report.failed == []
    assert report.has_suspicious_empties
    assert not report.is_complete


def test_clean_rerun_empties_the_skip_report(run_pipeline):
    run_pipeline({"gone": rp.PermanentFetchError("nope")})
    run_pipeline({"app0": reviews_for("app0", 1)})
    assert pd.read_csv(run_pipeline.skip_csv).empty


# ------------------ stores without a review fetcher ------------------

@pytest.fixture
def run_with_chrome(tmp_path, monkeypatch):
    """run(play_results_by_app, chrome_apps, stores) -> RunReport, for a dump that mixes both stores."""
    apps_csv = tmp_path / "apps.csv"
    out_csv = tmp_path / "reviews.csv"
    skip_csv = tmp_path / "skipped.csv"
    monkeypatch.setattr(rp, "load_excluded_app_keys", lambda: set())
    monkeypatch.setattr(rp.time, "sleep", lambda _seconds: None)

    def run(play_results_by_app, chrome_apps, stores=("play", "ios", "cws"), **kwargs):
        app_keys = [f"play:{app}" for app in play_results_by_app] + [f"cws:{app}" for app in chrome_apps]
        pd.DataFrame({"app_key": app_keys, "title": "x"}).to_csv(apps_csv, index=False)

        def fake_play(app_id, lang, country, max_per_app):
            result = play_results_by_app[app_id]
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(rp, "fetch_play_reviews", fake_play)
        return rp.run_reviews_to_csv(
            str(apps_csv), str(out_csv), list(stores), ["au"], ["en"], max_per_app=100, since_days=0,
            flush_every=2, retry_wait=0, skip_report=str(skip_csv), **kwargs,
        )

    run.out_csv = out_csv
    run.skip_csv = skip_csv
    return run


def test_chrome_apps_do_not_make_a_clean_run_incomplete(run_with_chrome, capsys):
    report = run_with_chrome({"app0": reviews_for("app0", 2)}, ["chrome0", "chrome1", "chrome2"])
    assert report.is_complete
    assert (report.attempted, report.completed) == (1, 1)
    assert pd.read_csv(run_with_chrome.skip_csv).empty

    printed = capsys.readouterr().out
    assert "INCOMPLETE" not in printed
    assert printed.count("review API") == 1
    assert f"[SUMMARY] 3 {STORE_CWS} apps were left out" in printed


def test_a_failed_play_fetch_is_still_incomplete_alongside_chrome_apps(run_with_chrome, capsys):
    apps = {"app0": reviews_for("app0", 2), "gone": rp.PermanentFetchError("Play app not found: gone")}
    report = run_with_chrome(apps, ["chrome0"])
    assert not report.is_complete
    assert pd.read_csv(run_with_chrome.skip_csv)["store"].tolist() == [STORE_PLAY]
    assert "THIS SCRAPE IS INCOMPLETE" in capsys.readouterr().out


def test_summary_does_not_mention_chrome_when_the_dump_has_no_chrome_apps(run_with_chrome, capsys):
    run_with_chrome({"app0": reviews_for("app0", 1)}, [])
    assert "left out" not in capsys.readouterr().out


def test_chrome_only_run_is_refused_and_leaves_existing_reviews_alone(run_with_chrome):
    run_with_chrome({"app0": reviews_for("app0", 2)}, [])
    before = run_with_chrome.out_csv.read_bytes()
    with pytest.raises(rp.NoFetchableStoresError, match=f"no review fetcher for {STORE_CWS}"):
        run_with_chrome({}, ["chrome0"], stores=["cws"], overwrite=True)
    assert run_with_chrome.out_csv.read_bytes() == before


def test_chrome_only_command_exits_with_a_message(tmp_path, monkeypatch):
    out_csv = tmp_path / "reviews.csv"
    monkeypatch.setattr("sys.argv", [
        "reviews_pipeline", "all", "--stores", "cws", "--in", str(tmp_path / "apps.csv"),
        "--out-csv", str(out_csv), "--skip-report", str(tmp_path / "skipped.csv"),
    ])
    with pytest.raises(SystemExit, match="no review fetcher for") as stopped:
        rp.main()
    assert stopped.value.code != 0
    assert not out_csv.exists()


# ------------------ circuit breaker: stop when a store is blocking us ------------------

BLOCKED = rp.TransientFetchError("HTTP 429")


@pytest.fixture
def run_stores(tmp_path, monkeypatch, sleeps):
    """run(play=[...], ios=[...]) -> (RunReport, skip-report DataFrame); one result per app, in order.

    `run.calls` lists every app id a store was actually asked for.
    """
    apps_csv = tmp_path / "apps.csv"
    skip_csv = tmp_path / "skipped.csv"
    monkeypatch.setattr(rp, "load_excluded_app_keys", lambda: set())
    monkeypatch.setattr(rp.time, "sleep", sleeps.append)

    def run(play=(), ios=(), limit=3, countries=("au",), retries=2):
        results = {f"play{n}": result for n, result in enumerate(play)}
        results |= {str(n): result for n, result in enumerate(ios)}
        app_keys = [f"play:play{n}" for n in range(len(play))] + [f"ios:id{n}" for n in range(len(ios))]
        pd.DataFrame({"app_key": app_keys, "title": "x"}).to_csv(apps_csv, index=False)
        run.calls = []

        def answer(app_id):
            app_id = app_id.removeprefix("id")
            run.calls.append(app_id)
            if isinstance(results[app_id], Exception):
                raise results[app_id]
            return results[app_id]

        monkeypatch.setattr(rp, "fetch_play_reviews", lambda app_id, *_args: answer(app_id))
        monkeypatch.setattr(rp, "fetch_ios_reviews", lambda app_id, *_args: answer(app_id))
        report = rp.run_reviews_to_csv(
            str(apps_csv), str(tmp_path / "reviews.csv"), ["play", "ios"], list(countries), ["en"], max_per_app=100,
            since_days=0, flush_every=50, retries=retries, retry_wait=30, skip_report=str(skip_csv),
            max_consecutive_failures=limit,
        )
        return report, pd.read_csv(skip_csv, dtype=str)

    return run


def test_breaker_stops_a_blocked_store_and_lists_what_it_never_tried(run_stores, sleeps, capsys):
    report, skipped = run_stores(play=[BLOCKED] * 6, countries=("au", "us"))
    # Two countries per app: the third failure in a row is play1/au.
    assert run_stores.calls == ["play0"] * 4 + ["play1"] * 2
    assert sleeps == [30, 30, 30]
    assert (report.attempted, len(report.failed), len(report.not_attempted)) == (3, 3, 9)
    assert not report.is_complete

    assert len(skipped) == 12
    untried = skipped[skipped["status"] == "not_attempted"]
    assert set(untried["reason"]) == {f"not attempted: {STORE_PLAY} stopped after 3 consecutive failures"}
    first = untried.iloc[0]
    assert (first["app_id"], first["country"]) == ("play1", "us")

    printed = capsys.readouterr().out
    assert "[SUMMARY] 9 fetches were not attempted" in printed
    assert f"{STORE_PLAY} stopped after 3 consecutive failures - THIS SCRAPE IS INCOMPLETE" in printed


def test_a_blocked_store_does_not_stop_the_other_one(run_stores):
    ios_reviews = [[make_review(f"r{n}", store=STORE_IOS, app_id=str(n))] for n in range(4)]
    report, skipped = run_stores(play=[BLOCKED] * 5, ios=ios_reviews)
    assert run_stores.calls[-4:] == ["0", "1", "2", "3"]
    assert report.rows_written == 4
    assert set(skipped["store"]) == {STORE_PLAY}


def test_failures_are_counted_per_store(run_stores):
    report, _ = run_stores(play=[BLOCKED] * 2, ios=[BLOCKED] * 2)
    assert report.not_attempted == []
    assert len(report.failed) == 4


def test_a_successful_fetch_resets_the_breaker(run_stores):
    ok = [make_review("ok", app_id="play2")]
    report, _ = run_stores(play=[BLOCKED, BLOCKED, ok, BLOCKED, BLOCKED])
    assert report.attempted == 5
    assert report.not_attempted == []


@pytest.mark.parametrize("answer", [[], rp.PermanentFetchError("Play app not found")], ids=["empty", "not found"])
def test_empty_and_missing_apps_never_trip_the_breaker(run_stores, answer):
    report, _ = run_stores(play=[answer] * 8)
    assert report.attempted == 8
    assert report.not_attempted == []


def test_an_empty_answer_between_failures_does_not_hide_a_block(run_stores):
    # Play also signals throttling with empty results, so an empty is not proof that it is answering again.
    report, _ = run_stores(play=[BLOCKED, [], BLOCKED, [], BLOCKED, BLOCKED])
    assert report.attempted == 5
    assert len(report.not_attempted) == 1


def test_a_give_up_that_kept_partial_rows_still_counts(run_stores):
    partial = [make_review("half", app_id="play0")]
    report, _ = run_stores(play=[rp.TransientFetchError("HTTP 429", partial_rows=partial)] * 4)
    assert report.rows_written == 1
    assert len(report.not_attempted) == 1


def test_deduper_rejects_unknown_scope():
    with pytest.raises(ValueError, match="dedupe scope"):
        rp.ReviewDeduper("everywhere")


def test_country_scope_keeps_the_same_review_per_country():
    deduper = rp.ReviewDeduper(rp.DEDUPE_SCOPE_COUNTRY)
    review = make_review("r1")
    assert deduper.add(review)
    assert deduper.add({**review, "country": "us"})
    assert not deduper.add(review)


def test_candidates_leave_out_excluded_apps_by_key_and_assistants_by_title(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "load_excluded_app_keys", lambda: {"play:listed.out"})
    dump = tmp_path / "apps.jsonl"
    dump.write_text("\n".join(json.dumps(app) for app in [
        {"store": "PlayStore", "id": "focus.timer", "title": "Focus Timer"},
        {"store": "PlayStore", "id": "listed.out", "title": "Prayer Times"},
        {"store": "PlayStore", "id": "unlisted.chatbot", "title": "ChatGPT"},
    ]))
    assert [app["id"] for app in rp.load_candidates_from_dump(dump)] == ["focus.timer"]
