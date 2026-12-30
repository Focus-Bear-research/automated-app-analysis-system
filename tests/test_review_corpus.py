import argparse

import pandas as pd
import pytest

from etl import review_corpus as rc
from scrapers.common import COL_SORT, SORT_MOST_HELPFUL, SORT_MOST_RECENT, STORE_IOS, STORE_PLAY
from scrapers.ios_reviews import IOS_CSV_COLS

UUID_1 = "27f2a90a-b4ea-4aa9-b573-ebc443ef1422"
UUID_2 = "e7a1dfb7-1714-4424-87e3-14fa1bee7a39"


def source_row(**overrides):
    row = {
        "app_key": "play:com.example.focus", "store": STORE_PLAY, "app_id": "com.example.focus",
        "country": "au", "lang": "en", "review_id": UUID_1, "user_name": "someone", "rating": "5",
        "title": "", "body": "This is a really good app and it helps me", "version": "1.0",
        "at": "2026-05-31T13:06:34Z", "special_reviews": "False",
    }
    return {**row, **overrides}


def ios_row(**overrides):
    base = source_row(app_key="ios:id1596403446", store=STORE_IOS, app_id="1596403446", country="us",
                      review_id="14715029266", title="I like it")
    return {**base, **overrides}


@pytest.fixture
def corpus_files(tmp_path, monkeypatch):
    """write(main=[...], ios=[...], latest=[...]) creates the source files the loader reads."""
    paths = {
        "main": tmp_path / "reviews.csv.gz",
        "ios": tmp_path / "ios_reviews.csv.gz",
        "latest": tmp_path / "reviews_latest.csv",
    }
    monkeypatch.setattr(rc, "MAIN_REVIEWS_PATH", paths["main"])
    monkeypatch.setattr(rc, "IOS_REVIEWS_PATH", paths["ios"])
    monkeypatch.setattr(rc, "LATEST_REVIEWS_PATH", paths["latest"])
    monkeypatch.setattr(rc, "LANGUAGE_CACHE_PATH", tmp_path / "review_languages.csv")

    def write(**rows_by_source):
        for name, rows in rows_by_source.items():
            columns = [*source_row(), "sort"] if name == "ios" else list(source_row())
            pd.DataFrame(rows, columns=columns).to_csv(paths[name], index=False)
        return paths

    return write


# ------------------ failing loudly ------------------

def test_missing_input_raises_a_helpful_error(corpus_files):
    corpus_files(ios=[ios_row()])
    with pytest.raises(rc.ReviewCorpusError, match="missing"):
        rc.load_review_corpus()


def test_git_lfs_pointer_raises_a_helpful_error(corpus_files):
    paths = corpus_files(ios=[ios_row()])
    paths["main"].write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 70643873\n")
    with pytest.raises(rc.ReviewCorpusError, match="git lfs pull"):
        rc.load_review_corpus()


def test_missing_columns_raise(corpus_files):
    paths = corpus_files(main=[source_row()])
    pd.DataFrame({"review_id": ["1"], "body": ["x"]}).to_csv(paths["ios"], index=False)
    with pytest.raises(rc.ReviewCorpusError, match="columns"):
        rc.load_review_corpus()


# ------------------ cleaning steps ------------------

def test_review_ids_are_normalised_to_strings():
    ids = rc.normalise_review_ids(pd.Series([10059510025, "10059510025.0", " abc ", "", None]))
    assert ids.tolist()[:3] == ["10059510025", "10059510025", "abc"]
    assert ids.isna().tolist() == [False, False, False, True, True]


def test_store_and_app_key_are_inferred_from_the_app_id_shape():
    reviews = pd.DataFrame([
        source_row(app_key=None, store=None, app_id="1644737181"),
        source_row(app_key=None, store=None, app_id="blueprint.project.management"),
        source_row(app_key=None, store=STORE_IOS, app_id="469337564"),
        source_row(app_key=None, store=STORE_PLAY, app_id="com.teqtic.lockmeout"),
        source_row(),
    ])
    repaired = rc.repair_store_and_app_key(reviews)
    assert repaired[rc.COL_STORE].tolist() == [STORE_IOS, STORE_PLAY, STORE_IOS, STORE_PLAY, STORE_PLAY]
    assert repaired[rc.COL_APP_KEY].tolist() == [
        "ios:id1644737181", "play:blueprint.project.management", "ios:id469337564",
        "play:com.teqtic.lockmeout", "play:com.example.focus",
    ]
    assert repaired[rc.COL_APP_KEY_REPAIRED].tolist() == [True, True, True, True, False]


def test_repaired_keys_match_the_scraper_convention():
    from scrapers.common import compute_app_key

    reviews = pd.DataFrame([source_row(app_key=None, store=None, app_id=app_id) for app_id in ("1644737181", "cc.forestapp")])
    repaired = rc.repair_store_and_app_key(reviews)
    expected = [compute_app_key(STORE_IOS, "1644737181"), compute_app_key(STORE_PLAY, "cc.forestapp")]
    assert repaired[rc.COL_APP_KEY].tolist() == expected


def test_unrecognisable_app_id_is_left_without_a_key():
    repaired = rc.repair_store_and_app_key(pd.DataFrame([source_row(app_key=None, store=None, app_id="???")]))
    assert repaired[rc.COL_APP_KEY].isna().all()
    assert not repaired[rc.COL_APP_KEY_REPAIRED].any()


def test_duplicate_review_across_files_is_kept_once_with_the_complete_row(corpus_files):
    corpus_files(
        ios=[ios_row()],
        main=[ios_row(app_key=None, country=None, at=None), source_row()],
    )
    reviews = rc.load_review_corpus()
    assert len(reviews) == 2
    ios = reviews[reviews[rc.COL_STORE] == STORE_IOS].iloc[0]
    assert ios[rc.COL_COUNTRY] == "us"
    assert not ios[rc.COL_APP_KEY_REPAIRED]


def test_same_review_id_in_different_stores_is_not_a_duplicate(corpus_files):
    corpus_files(ios=[ios_row(review_id="42")], main=[source_row(review_id="42")])
    assert len(rc.load_review_corpus()) == 2


def test_idless_rows_are_deduplicated_by_app_and_normalised_text(corpus_files):
    body = "Meditations in the app help me to practise every day"
    idless = ios_row(app_key=None, store=None, review_id=None, title="Plum Village: Zen Meditation")
    corpus_files(
        ios=[ios_row(body=body, title="")],
        main=[
            {**idless, "body": body.upper() + "!!"},
            {**idless, "body": "A different review of the same app"},
            {**idless, "body": "a different review   of the same app."},
            {**idless, "app_id": "999", "body": body},
        ],
    )
    reviews = rc.load_review_corpus()
    assert len(reviews) == 3
    assert reviews[rc.COL_REVIEW_ID].notna().sum() == 1
    assert sorted(reviews[rc.COL_APP_KEY].unique()) == ["ios:id1596403446", "ios:id999"]


def test_latest_scrape_file_is_merged_when_present(corpus_files):
    corpus_files(ios=[ios_row()], main=[source_row()])
    assert len(rc.load_review_corpus()) == 2
    corpus_files(latest=[source_row(review_id=UUID_2, body="fresh review from the newest scrape"), source_row()])
    reviews = rc.load_review_corpus()
    assert len(reviews) == 3
    assert UUID_2 in set(reviews[rc.COL_REVIEW_ID])


# ------------------ junk titles and ND columns ------------------

def test_titles_repeated_per_app_and_version_titles_are_junk(corpus_files):
    app_name = "Inflow - Manage your ADHD"
    keyless = [ios_row(app_key=None, store=None, review_id=str(n), title=app_name, body=f"nice {n}") for n in range(3)]
    corpus_files(
        ios=[ios_row(title="Helps my ADHD", body="so good")],
        main=[*keyless, source_row(title="4.96.0", body="fine"), source_row(review_id=UUID_2, title="8.1 (799019792)")],
    )
    reviews = rc.load_review_corpus().set_index(rc.COL_REVIEW_ID)
    assert reviews.loc[["0", "1", "2", UUID_1, UUID_2], rc.COL_TITLE_IS_JUNK].all()
    assert not reviews.at["14715029266", rc.COL_TITLE_IS_JUNK]
    # The app name contains "ADHD" but no reviewer wrote it.
    assert not reviews.loc[["0", "1", "2"], rc.COL_SPECIAL_REVIEWS].any()
    assert reviews.at["14715029266", rc.COL_IS_ADHD]


def test_app_name_title_on_a_single_keyless_row_is_still_junk(corpus_files):
    corpus_files(ios=[ios_row()], main=[ios_row(app_key=None, store=None, review_id=None, app_id="555",
                                                title="Hiki: Autism ADHD & ND Dating", body="met nice people")])
    reviews = rc.load_review_corpus()
    keyless = reviews[reviews[rc.COL_APP_KEY] == "ios:id555"].iloc[0]
    assert keyless[rc.COL_TITLE_IS_JUNK]
    assert not keyless[rc.COL_SPECIAL_REVIEWS]


def test_nd_columns_are_recomputed_not_read_from_the_file(corpus_files):
    corpus_files(
        ios=[ios_row(body="I am autistic and have ADHD", special_reviews="False")],
        main=[source_row(body="please add dark mode", special_reviews="True"),
              source_row(review_id=UUID_2, body="great for neurodivergent folks")],
    )
    reviews = rc.load_review_corpus().set_index(rc.COL_REVIEW_ID)
    flags = reviews[[rc.COL_SPECIAL_REVIEWS, rc.COL_IS_ADHD, rc.COL_IS_AUTISM, rc.COL_IS_OTHER_ND]]
    assert flags.loc["14715029266"].tolist() == [True, True, True, False]
    assert flags.loc[UUID_1].tolist() == [False, False, False, False]
    assert flags.loc[UUID_2].tolist() == [True, False, False, True]
    assert flags.dtypes.eq(bool).all()


# ------------------ language ------------------

def language_of(body, country="us", title=""):
    reviews = pd.DataFrame([ios_row(body=body, country=country, title=title)])
    reviews[rc.COL_TITLE_IS_JUNK] = False
    language, _ = rc.detect_languages(reviews)
    return language.iloc[0]


@pytest.mark.parametrize(("body", "country", "expected"), [
    ("This app really helps me to focus on my work", "de", "en"),
    ("good", "us", "en"),
    ("Super", "de", "de"),
    ("Increíble", "mx", "es"),
    ("ADHDでもだいぶ集中できます", "us", "ja"),
    ("집중이 자주 흩으러지고", "us", "ko"),
    ("👍👍👍", "us", rc.LANGUAGE_UNDETERMINED),
    ("", "us", rc.LANGUAGE_UNDETERMINED),
    ("Diese App hilft mir sehr, meinen Alltag besser zu strukturieren und pünktlich zu sein", "us", "de"),
    ("Esta aplicación me ayuda muchísimo a organizar mis tareas diarias y mi tiempo", "us", "es"),
    ("Cette application m'aide beaucoup à organiser mes journées et mon travail", "gb", "fr"),
])
def test_language_detection(body, country, expected):
    assert language_of(body, country) == expected


def test_missing_country_defaults_to_english_for_short_text():
    assert language_of("Marvellous", country=None) == "en"


def test_language_detection_is_deterministic():
    body = "Muito bom aplicativo, ajuda bastante na rotina e na organização do dia"
    assert {language_of(body) for _ in range(5)} == {"pt"}


def test_cached_language_is_used_instead_of_langdetect(monkeypatch):
    reviews = pd.DataFrame([ios_row(body="Esta aplicación me ayuda muchísimo a organizar mis tareas diarias")])
    reviews[rc.COL_TITLE_IS_JUNK] = False

    def fail(*_args):
        raise AssertionError("langdetect should not run for a cached review")

    monkeypatch.setattr(rc, "_detect_with_langdetect", fail)
    language, detected = rc.detect_languages(reviews, cache={"14715029266": "es"})
    assert language.tolist() == ["es"]
    assert detected == {"14715029266": "es"}


def test_language_cache_round_trips_and_respects_the_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "languages.csv"
    assert rc.write_language_cache({"b": "de", "a": "es"}, path)
    assert rc.load_language_cache(path) == {"a": "es", "b": "de"}

    monkeypatch.setattr(rc, "LANGUAGE_CACHE_MAX_BYTES", 10)
    too_big = tmp_path / "too_big.csv"
    assert not rc.write_language_cache({"a": "es"}, too_big)
    assert not too_big.exists()
    assert list(tmp_path.glob("tmp_*")) == []


# ------------------ public API ------------------

def test_loader_returns_typed_columns_and_summary(corpus_files):
    corpus_files(
        ios=[ios_row(body="I have ADHD and this helps")],
        main=[source_row(), source_row(app_key=None, store=None, review_id=UUID_2, at=None, country=None,
                                       title="Focus App", body="j'adore apprendre avec cette application tous les jours")],
    )
    reviews = rc.load_review_corpus()
    expected_columns = {
        "app_key", "store", "country", "language", "rating", "title", "body", "at", "review_id",
        "special_reviews", "is_adhd", "is_autism", "is_other_nd",
    }
    assert expected_columns <= set(reviews.columns)
    assert not any(column.startswith("_") for column in reviews.columns)
    assert isinstance(reviews[rc.COL_AT].dtype, pd.DatetimeTZDtype)
    assert reviews[rc.COL_AT].isna().sum() == 1
    assert pd.api.types.is_numeric_dtype(reviews[rc.COL_RATING])

    summary = rc.corpus_summary(reviews)
    assert summary["total_reviews"] == 3
    assert summary["reviews_per_store"] == {STORE_PLAY: 2, STORE_IOS: 1}
    assert summary["apps"] == 2
    assert summary["app_key_repaired_rows"] == 1
    assert summary["rows_without_app_key"] == 0
    assert (summary["nd_reviews"], summary["adhd_reviews"]) == (1, 1)
    assert summary["reviews_per_language"] == {"en": 2, "fr": 1}


def test_include_text_false_drops_review_text(corpus_files):
    corpus_files(ios=[ios_row()], main=[source_row()])
    reviews = rc.load_review_corpus(include_text=False)
    assert not {rc.COL_TITLE, rc.COL_BODY, rc.COL_USER_NAME} & set(reviews.columns)
    assert rc.COL_LANGUAGE in reviews.columns


# ------------------ the "most helpful" App Store feed ------------------

@pytest.fixture
def corpus_with_helpful_rows(corpus_files):
    corpus_files(
        ios=[ios_row(review_id="recent", sort=SORT_MOST_RECENT), ios_row(review_id="untagged", body="Before the column"),
             ios_row(review_id="helpful", body="Very helpful", sort=SORT_MOST_HELPFUL),
             ios_row(review_id="both", body="In the archive too", sort=SORT_MOST_HELPFUL)],
        main=[ios_row(review_id="both", body="In the archive too"), source_row()],
    )
    return rc.load_review_corpus()


def test_only_reviews_no_other_source_has_are_marked_helpful_only(corpus_with_helpful_rows):
    reviews = corpus_with_helpful_rows.set_index(rc.COL_REVIEW_ID)
    assert len(reviews) == 5
    assert reviews.index[reviews[rc.COL_IS_HELPFUL_ONLY]].tolist() == ["helpful"]
    assert "sort" not in reviews.columns


def test_representative_reviews_leave_out_helpful_only_rows(corpus_with_helpful_rows):
    kept = rc.representative_reviews(corpus_with_helpful_rows)
    assert "helpful" not in set(kept[rc.COL_REVIEW_ID])
    assert len(kept) == 4
    assert rc.corpus_summary(corpus_with_helpful_rows)["helpful_only_reviews"] == 1


def test_rates_leave_out_helpful_only_rows_unless_asked(corpus_with_helpful_rows):
    assert "helpful" not in set(rc.rate_sample(corpus_with_helpful_rows)[rc.COL_REVIEW_ID])
    everything = rc.rate_sample(corpus_with_helpful_rows, include_helpful_only=True)
    assert len(everything) == len(corpus_with_helpful_rows)


@pytest.mark.parametrize(("argv", "expected"), [([], False), ([rc.INCLUDE_HELPFUL_ONLY_OPTION], True)])
def test_the_include_helpful_only_switch_is_off_by_default(argv, expected):
    parser = argparse.ArgumentParser()
    rc.add_include_helpful_only_option(parser)
    assert parser.parse_args(argv).include_helpful_only is expected


def test_the_loader_reads_the_feed_column_the_ios_scraper_writes(corpus_files, tmp_path):
    # Written with the scraper's own column list: if the scraper renamed the column, the
    # loader would read every row as "not helpful-only" and the rates would be biased again.
    assert COL_SORT in IOS_CSV_COLS
    rows = [ios_row(review_id="recent", sort=SORT_MOST_RECENT),
            ios_row(review_id="helpful", body="Upvoted", sort=SORT_MOST_HELPFUL)]
    paths = corpus_files(main=[source_row()])
    pd.DataFrame(rows).reindex(columns=IOS_CSV_COLS).to_csv(paths["ios"], index=False)
    reviews = rc.load_review_corpus().set_index(rc.COL_REVIEW_ID)
    assert reviews.index[reviews[rc.COL_IS_HELPFUL_ONLY]].tolist() == ["helpful"]


# ------------------ the real corpus ------------------

@pytest.fixture(scope="module")
def real_corpus():
    try:
        return rc.load_review_corpus()
    except rc.ReviewCorpusError as error:
        pytest.skip(f"real corpus unavailable: {error}")


@pytest.mark.corpus
def test_real_corpus_invariants(real_corpus):
    with_id = real_corpus[real_corpus[rc.COL_REVIEW_ID].notna()]
    assert not with_id.duplicated(subset=[rc.COL_STORE, rc.COL_REVIEW_ID]).any()
    assert real_corpus[rc.COL_APP_KEY].notna().all()
    assert set(real_corpus[rc.COL_STORE].unique()) == {STORE_PLAY, STORE_IOS}
    assert real_corpus[rc.COL_APP_KEY].str.match(r"^(play:[\w.]+|ios:id\d+)$").all()
    assert real_corpus[rc.COL_LANGUAGE].notna().all()
    assert len(real_corpus) > 900_000


@pytest.mark.corpus
def test_real_ios_file_labels_each_row_with_a_known_feed(real_corpus):
    feeds = pd.read_csv(rc.IOS_REVIEWS_PATH, usecols=[COL_SORT], dtype=str)[COL_SORT]
    assert set(feeds.dropna().unique()) <= {SORT_MOST_RECENT, SORT_MOST_HELPFUL}
    assert feeds.eq(SORT_MOST_HELPFUL).any()
    assert real_corpus[rc.COL_IS_HELPFUL_ONLY].any()
