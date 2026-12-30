"""Canonical review corpus: one cleaned table every analysis should read.

    from etl.review_corpus import load_review_corpus
    reviews = load_review_corpus()

Merges the committed review files (plus data/curated/reviews_latest.csv, the
output of a fresh scrape, when it exists), repairs rows that lost their app_key or
store, de-duplicates, recomputes the neurodivergent flags with
etl.nd_detection and adds a detected `language`. Run
`python -m etl.review_corpus` to print the summary (and refresh the language
cache when new reviews were added).

Runtime on the Nov-2026 corpus (~920k rows): under a minute of CPU with the
committed language cache (data/curated/review_languages.csv), ~5 minutes
without it - langdetect then has to read ~60k reviews.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Final

import pandas as pd

from etl.nd_detection import CATEGORY_ADHD, CATEGORY_AUTISM, CATEGORY_OTHER_ND, nd_category_flags
from scrapers.common import (
    APP_KEY_PREFIX_IOS,
    APP_KEY_PREFIX_PLAY,
    APP_KEY_SEPARATOR,
    COL_SORT,
    IOS_ID_PREFIX,
    SORT_MOST_HELPFUL,
    STORE_IOS,
    STORE_PLAY,
)

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
CURATED_DIR: Final = PROJECT_ROOT / "data" / "curated"
MAIN_REVIEWS_PATH: Final = CURATED_DIR / "reviews.csv.gz"
IOS_REVIEWS_PATH: Final = CURATED_DIR / "ios_reviews.csv.gz"
# Output of a fresh scripts/refresh_all.py scrape. Optional: merged in when present.
LATEST_REVIEWS_PATH: Final = CURATED_DIR / "reviews_latest.csv"
# Plain .csv on purpose: .gitattributes sends data/curated/*.csv.gz to Git LFS,
# and this small file must be readable on a clone without LFS.
LANGUAGE_CACHE_PATH: Final = CURATED_DIR / "review_languages.csv"

COL_APP_KEY: Final = "app_key"
COL_STORE: Final = "store"
COL_APP_ID: Final = "app_id"
COL_COUNTRY: Final = "country"
COL_LANG: Final = "lang"
COL_REVIEW_ID: Final = "review_id"
COL_USER_NAME: Final = "user_name"
COL_RATING: Final = "rating"
COL_TITLE: Final = "title"
COL_BODY: Final = "body"
COL_VERSION: Final = "version"
COL_AT: Final = "at"
COL_SPECIAL_REVIEWS: Final = "special_reviews"
COL_IS_ADHD: Final = "is_adhd"
COL_IS_AUTISM: Final = "is_autism"
COL_IS_OTHER_ND: Final = "is_other_nd"
COL_LANGUAGE: Final = "language"
COL_APP_KEY_REPAIRED: Final = "app_key_repaired"
COL_TITLE_IS_JUNK: Final = "title_is_junk"
# True for reviews only Apple's "most helpful" feed returned. They are not a
# random sample, so leave them out of rating shares and trends (see
# `representative_reviews`); they are fine for reading and complaint mining.
COL_IS_HELPFUL_ONLY: Final = "is_helpful_only"
INCLUDE_HELPFUL_ONLY_OPTION: Final = "--include-helpful-only"
# Working column, dropped before the corpus is returned.
_COL_STORE_WAS_MISSING: Final = "_store_was_missing"

SOURCE_COLUMNS: Final[tuple[str, ...]] = (
    COL_APP_KEY, COL_STORE, COL_APP_ID, COL_COUNTRY, COL_LANG, COL_REVIEW_ID,
    COL_USER_NAME, COL_RATING, COL_TITLE, COL_BODY, COL_VERSION, COL_AT,
)
TEXT_COLUMNS: Final[tuple[str, ...]] = (COL_TITLE, COL_BODY, COL_USER_NAME)
ND_COLUMN_BY_CATEGORY: Final[dict[str, str]] = {
    CATEGORY_ADHD: COL_IS_ADHD,
    CATEGORY_AUTISM: COL_IS_AUTISM,
    CATEGORY_OTHER_ND: COL_IS_OTHER_ND,
}

LANGUAGE_ENGLISH: Final = "en"
LANGUAGE_JAPANESE: Final = "ja"
LANGUAGE_KOREAN: Final = "ko"
LANGUAGE_UNDETERMINED: Final = "und"

# App Store storefront -> language most reviews there are written in. Play rows
# were all scraped from the AU storefront in English.
STOREFRONT_LANGUAGE: Final[dict[str, str]] = {
    "us": "en", "gb": "en", "ca": "en", "au": "en", "nz": "en", "ie": "en", "in": "en",
    "sg": "en", "za": "en", "de": "de", "fr": "fr", "nl": "nl", "se": "sv", "es": "es",
    "it": "it", "br": "pt", "mx": "es", "jp": "ja",
}

# A title used this many times for one app is not something a reviewer wrote:
# the keyless rows carry the app's store name in `title`.
JUNK_TITLE_MIN_REPEATS: Final = 3
# Play rows carry the app version ("4.96.0", "8.1 (799019792)") in `title`.
_VERSION_LIKE_TITLE_RX: Final = r"^\d+(?:\.\d+)+\S*(?:\s+\(\d+\))?$"

_GIT_LFS_POINTER_PREFIX: Final = b"version https://git-lfs"
_IOS_APP_ID_RX: Final = r"^(?:id)?\d+$"
_PLAY_PACKAGE_RX: Final = r"^[A-Za-z][\w]*(?:\.[\w]+)+$"

# Distinctively English words: none is a common word in another storefront
# language (so no "in", "is", "was", "we", "on", "an", "also", "want", "app").
# Contractions appear as their stem because words are split on apostrophes.
ENGLISH_WORDS: Final[frozenset[str]] = frozenset(
    """
    the and this that it its to for with you your my have has not but very of so are good great
    love nice best help helps really can cant dont doesn isn didn would could should when what
    which just they them their there these those from more much been will all use using easy
    like too only get out how if than then about because every any some still ever always never
    make makes made well way keep try tried such since without while sometimes better please
    add feature work works working need needs does did our his she after money phone awesome
    amazing excellent useful helpful thank thanks worst bad ads
    """.split()
)
_WORD_RX: Final = re.compile(r"[^\W\d_]+")
_KANA_RX: Final = r"[぀-ヿ]"
_HANGUL_RX: Final = r"[가-힯]"

ENGLISH_MIN_WORD_SHARE: Final = 0.2
# langdetect guesses wildly below this length ("Nice one" -> Somali), so
# shorter texts fall back to the storefront language.
LANGDETECT_MIN_WORDS: Final = 4
LANGDETECT_MIN_PROBABILITY: Final = 0.8
LANGDETECT_SEED: Final = 0
LANGUAGE_CACHE_MAX_BYTES: Final = 5 * 1024 * 1024
_CACHE_COL_KEY: Final = "review_key"
_TEXT_KEY_PREFIX: Final = "text:"


class ReviewCorpusError(RuntimeError):
    """A corpus input file is missing or is not the real data."""


# ------------------ reading ------------------

def _require_real_file(path: Path) -> None:
    if not path.exists():
        raise ReviewCorpusError(
            f"Review corpus input is missing: {path}. It is committed to the repo; "
            "check you are on an up-to-date checkout."
        )
    with path.open("rb") as handle:
        head = handle.read(len(_GIT_LFS_POINTER_PREFIX))
    if head == _GIT_LFS_POINTER_PREFIX:
        raise ReviewCorpusError(
            f"{path} is a Git LFS pointer, not the data. Install git-lfs and run "
            "`git lfs pull` to download the real file."
        )


def _read_source(path: Path) -> pd.DataFrame:
    _require_real_file(path)
    frame = pd.read_csv(path, dtype=str, low_memory=False)
    missing = [column for column in SOURCE_COLUMNS if column not in frame.columns]
    if missing:
        raise ReviewCorpusError(f"{path} is missing expected columns: {missing}")
    return frame.reindex(columns=[*SOURCE_COLUMNS, COL_SORT])


def _read_all_sources() -> pd.DataFrame:
    # Order matters: de-duplication keeps the first copy of a review, and the
    # iOS file and a fresh scrape carry complete rows (app_key, country, date)
    # where the big archive's copy of the same review may not.
    sources = [_read_source(IOS_REVIEWS_PATH)]
    if LATEST_REVIEWS_PATH.exists():
        sources.append(_read_source(LATEST_REVIEWS_PATH))
    sources.append(_read_source(MAIN_REVIEWS_PATH))
    return pd.concat(sources, ignore_index=True)


# ------------------ cleaning steps ------------------

def normalise_review_ids(review_ids: pd.Series) -> pd.Series:
    """Review ids as stripped strings; blank -> <NA>.

    A numeric id that an earlier export wrote as a float ('10059510025.0') must
    equal the same id written as text, or the review survives de-duplication twice.
    """
    cleaned = review_ids.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return cleaned.mask(cleaned.eq(""))


def _blank_to_na(values: pd.Series) -> pd.Series:
    cleaned = values.astype("string").str.strip()
    return cleaned.mask(cleaned.eq(""))


def repair_store_and_app_key(reviews: pd.DataFrame) -> pd.DataFrame:
    """Fill missing `store` / `app_key` from the shape of `app_id`.

    All-digit ids are App Store ids and dotted names are Play packages. Adds
    COL_APP_KEY_REPAIRED so the repaired rows stay countable.
    """
    reviews = reviews.copy()
    app_id = reviews[COL_APP_ID].astype("string").str.strip()
    store = _blank_to_na(reviews[COL_STORE])
    app_key = _blank_to_na(reviews[COL_APP_KEY])

    looks_ios = app_id.str.match(_IOS_APP_ID_RX, na=False)
    looks_play = app_id.str.match(_PLAY_PACKAGE_RX, na=False) & ~looks_ios
    store = store.mask(store.isna() & looks_ios, STORE_IOS).mask(store.isna() & looks_play, STORE_PLAY)

    ios_digits = app_id.str.extract(r"(\d+)", expand=False)
    ios_key = APP_KEY_PREFIX_IOS + APP_KEY_SEPARATOR + IOS_ID_PREFIX + ios_digits
    play_key = APP_KEY_PREFIX_PLAY + APP_KEY_SEPARATOR + app_id
    inferred_key = ios_key.where(store.eq(STORE_IOS), play_key.where(store.eq(STORE_PLAY)))

    reviews[_COL_STORE_WAS_MISSING] = reviews[COL_STORE].isna() | reviews[COL_STORE].astype("string").str.strip().eq("")
    reviews[COL_APP_KEY_REPAIRED] = app_key.isna() & inferred_key.notna()
    reviews[COL_APP_KEY] = app_key.fillna(inferred_key)
    reviews[COL_STORE] = store
    reviews[COL_APP_ID] = app_id
    return reviews


def flag_junk_titles(reviews: pd.DataFrame) -> pd.Series:
    """True where `title` is an app name or version string, not reviewer text."""
    title = reviews[COL_TITLE]
    has_title = title.ne("")
    repeats = reviews.groupby([COL_APP_KEY, COL_TITLE], dropna=False)[COL_TITLE].transform("size")
    is_repeated = has_title & repeats.ge(JUNK_TITLE_MIN_REPEATS)
    is_version = title.str.match(_VERSION_LIKE_TITLE_RX) | (has_title & title.eq(reviews[COL_VERSION].fillna("")))
    # Rows exported without a store always carry the app's store name as `title`.
    return is_repeated | is_version | (has_title & reviews[_COL_STORE_WAS_MISSING])


def reviewer_titles(reviews: pd.DataFrame) -> pd.Series:
    """Titles with junk ones blanked - the only title text safe to analyse."""
    return reviews[COL_TITLE].mask(reviews[COL_TITLE_IS_JUNK], "")


def _normalised_text(reviews: pd.DataFrame) -> pd.Series:
    text = reviewer_titles(reviews) + " " + reviews[COL_BODY]
    text = text.str.lower().str.replace(r"[^\w\s]", " ", regex=True)
    return text.str.replace(r"\s+", " ", regex=True).str.strip()


def flag_helpful_only(reviews: pd.DataFrame) -> pd.Series:
    """True where no copy of the review came from anywhere but the "most helpful" feed.

    Call it before de-duplicating: a review that another file also holds is part
    of the ordinary sample, whichever copy survives.
    """
    from_other_feed = reviews[COL_SORT].ne(SORT_MOST_HELPFUL)
    is_elsewhere = from_other_feed.groupby([reviews[COL_STORE], reviews[COL_REVIEW_ID]], dropna=False).transform("any")
    return ~from_other_feed & ~is_elsewhere


def representative_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """The reviews to use for rating shares, averages and trends."""
    return reviews[~reviews[COL_IS_HELPFUL_ONLY]]


def rate_sample(reviews: pd.DataFrame, include_helpful_only: bool = False) -> pd.DataFrame:
    """The reviews an ND-rate or other per-app rate is computed over.

    Apple ranks its "most helpful" feed by votes, so those rows over-represent
    whatever readers upvote, and only apps that hit the 500-review cap get them.
    Leaving them out leaves each app's newest-500 window: a different time span
    per app, but not vote-ranked. `include_helpful_only` keeps them, to compare.
    """
    return reviews if include_helpful_only else representative_reviews(reviews)


def add_include_helpful_only_option(parser: argparse.ArgumentParser) -> None:
    """The one command-line switch every rate script offers for `rate_sample`."""
    parser.add_argument(INCLUDE_HELPFUL_ONLY_OPTION, action="store_true",
                        help='also count App Store reviews only the vote-ranked "most helpful" feed returned '
                             "(biased; for comparison only)")


def _drop_duplicate_ids(reviews: pd.DataFrame) -> pd.DataFrame:
    has_id = reviews[COL_REVIEW_ID].notna()
    with_id = reviews[has_id].drop_duplicates(subset=[COL_STORE, COL_REVIEW_ID], keep="first")
    return pd.concat([with_id, reviews[~has_id]], ignore_index=True)


def _drop_duplicate_idless_text(reviews: pd.DataFrame) -> pd.DataFrame:
    """Rows without a review_id are duplicates when the same app already has that text."""
    has_id = reviews[COL_REVIEW_ID].notna()
    if has_id.all():
        return reviews
    idless_apps = reviews.loc[~has_id, COL_APP_KEY].dropna().unique()
    comparable = reviews[reviews[COL_APP_KEY].isin(idless_apps) | ~has_id]
    text_key = comparable[COL_APP_KEY].fillna("") + "|" + _normalised_text(comparable)
    # Stable sort keeps rows with an id ahead of id-less copies of the same text.
    order = has_id.loc[comparable.index].sort_values(ascending=False, kind="stable").index
    is_duplicate = text_key.loc[order].duplicated(keep="first")
    duplicate_idless = is_duplicate[is_duplicate & ~has_id.loc[order]].index
    return reviews.drop(index=duplicate_idless).reset_index(drop=True)


def add_nd_columns(reviews: pd.DataFrame) -> pd.DataFrame:
    flags = nd_category_flags(reviewer_titles(reviews), reviews[COL_BODY])
    for category, column in ND_COLUMN_BY_CATEGORY.items():
        reviews[column] = flags[category]
    reviews[COL_SPECIAL_REVIEWS] = flags.any(axis=1)
    return reviews


# ------------------ language ------------------

def review_keys(reviews: pd.DataFrame) -> pd.Series:
    """Stable per-review key for the language cache: review_id, else a text hash."""
    has_id = reviews[COL_REVIEW_ID].notna()
    keys = reviews[COL_REVIEW_ID].astype("object").copy()
    if not has_id.all():
        idless = reviews[~has_id]
        raw = idless[COL_APP_KEY].fillna("") + "|" + idless[COL_TITLE] + "|" + idless[COL_BODY]
        keys.loc[~has_id] = [
            _TEXT_KEY_PREFIX + hashlib.md5(value.encode("utf-8")).hexdigest() for value in raw
        ]
    return keys


def _storefront_prior(reviews: pd.DataFrame) -> pd.Series:
    country = reviews[COL_COUNTRY].astype("string").str.lower()
    return country.map(STOREFRONT_LANGUAGE).fillna(LANGUAGE_ENGLISH).astype("object")


def _detect_with_langdetect(text: str, fallback: str) -> str:
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    # langdetect samples n-grams randomly; a fixed seed makes reruns identical.
    DetectorFactory.seed = LANGDETECT_SEED
    try:
        best = detect_langs(text)[0]
    except LangDetectException:
        return fallback
    return best.lang if best.prob >= LANGDETECT_MIN_PROBABILITY else fallback


def _word_stats(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(number of words, share of them that are distinctively English) per text.

    A plain loop with set lookups: ~4x faster over the corpus than counting
    matches of one large alternation regex.
    """
    word_counts = []
    english_counts = []
    for value in text:
        words = _WORD_RX.findall(value.lower())
        word_counts.append(len(words))
        english_counts.append(sum(word in ENGLISH_WORDS for word in words))
    word_count = pd.Series(word_counts, index=text.index)
    english_share = pd.Series(english_counts, index=text.index) / word_count.where(word_count > 0)
    return word_count, english_share


def load_language_cache(path: Path = LANGUAGE_CACHE_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    cache = pd.read_csv(path, dtype=str)
    return dict(zip(cache[_CACHE_COL_KEY], cache[COL_LANGUAGE], strict=True))


def detect_languages(reviews: pd.DataFrame, cache: dict[str, str] | None = None) -> tuple[pd.Series, dict[str, str]]:
    """Return (language per review, langdetect results keyed by review key).

    Cheap rules settle ~95% of rows (script, English function words, storefront
    prior for very short text); only the rest go through langdetect, which
    costs ~4 ms per review. `cache` skips reviews langdetect has already seen.
    """
    cache = cache or {}
    text = (reviewer_titles(reviews) + " " + reviews[COL_BODY]).str.strip()
    prior = _storefront_prior(reviews)
    word_count, english_share = _word_stats(text)

    language = pd.Series(pd.NA, index=reviews.index, dtype="object")
    language = language.mask(word_count.eq(0), LANGUAGE_UNDETERMINED)
    language = language.mask(language.isna() & text.str.contains(_KANA_RX), LANGUAGE_JAPANESE)
    language = language.mask(language.isna() & text.str.contains(_HANGUL_RX), LANGUAGE_KOREAN)
    language = language.mask(language.isna() & english_share.ge(ENGLISH_MIN_WORD_SHARE), LANGUAGE_ENGLISH)
    too_short = language.isna() & word_count.lt(LANGDETECT_MIN_WORDS)
    language = language.mask(too_short, prior)

    pending = language[language.isna()].index
    detected: dict[str, str] = {}
    if len(pending):
        keys = review_keys(reviews.loc[pending])
        for index, key in keys.items():
            detected[key] = cache[key] if key in cache else _detect_with_langdetect(text.at[index], prior.at[index])
        language.loc[pending] = keys.map(detected)
    return language.astype("string"), detected


def write_language_cache(detected: dict[str, str], path: Path = LANGUAGE_CACHE_PATH) -> bool:
    """Persist langdetect results; returns False (and writes nothing) if too big to commit."""
    cache = pd.DataFrame(sorted(detected.items()), columns=[_CACHE_COL_KEY, COL_LANGUAGE])
    temporary = path.with_name(f"tmp_{path.name}")
    cache.to_csv(temporary, index=False)
    if temporary.stat().st_size >= LANGUAGE_CACHE_MAX_BYTES:
        temporary.unlink()
        return False
    temporary.replace(path)
    return True


# ------------------ public API ------------------

def _load_with_language_cache(include_text: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    reviews = _read_all_sources()
    reviews[COL_REVIEW_ID] = normalise_review_ids(reviews[COL_REVIEW_ID])
    for column in (COL_TITLE, COL_BODY):
        reviews[column] = reviews[column].fillna("")
    reviews = repair_store_and_app_key(reviews)
    reviews[COL_IS_HELPFUL_ONLY] = flag_helpful_only(reviews)
    reviews = _drop_duplicate_ids(reviews.drop(columns=[COL_SORT]))
    reviews[COL_TITLE_IS_JUNK] = flag_junk_titles(reviews)
    reviews = _drop_duplicate_idless_text(reviews)
    reviews = add_nd_columns(reviews)
    reviews[COL_LANGUAGE], detected = detect_languages(reviews, load_language_cache())
    reviews[COL_RATING] = pd.to_numeric(reviews[COL_RATING], errors="coerce")
    reviews[COL_AT] = pd.to_datetime(reviews[COL_AT], errors="coerce", utc=True)
    reviews = reviews.drop(columns=[_COL_STORE_WAS_MISSING])
    if not include_text:
        reviews = reviews.drop(columns=list(TEXT_COLUMNS))
    return reviews, detected


def load_review_corpus(include_text: bool = True) -> pd.DataFrame:
    """Every unique review from reviews.csv.gz + ios_reviews.csv.gz, cleaned.

    Raises ReviewCorpusError when an input is missing or is a Git LFS pointer.
    `include_text=False` drops title/body/user_name for aggregate-only callers.
    """
    reviews, _ = _load_with_language_cache(include_text)
    return reviews


def corpus_summary(reviews: pd.DataFrame) -> dict[str, Any]:
    """Headline counts for the corpus: size, stores, apps, ND flags, languages."""
    return {
        "total_reviews": int(len(reviews)),
        "reviews_per_store": reviews[COL_STORE].value_counts(dropna=False).to_dict(),
        "apps": int(reviews[COL_APP_KEY].nunique()),
        "apps_per_store": reviews.groupby(COL_STORE)[COL_APP_KEY].nunique().to_dict(),
        "app_key_repaired_rows": int(reviews[COL_APP_KEY_REPAIRED].sum()),
        "rows_without_app_key": int(reviews[COL_APP_KEY].isna().sum()),
        "rows_without_review_id": int(reviews[COL_REVIEW_ID].isna().sum()),
        "helpful_only_reviews": int(reviews[COL_IS_HELPFUL_ONLY].sum()),
        "nd_reviews": int(reviews[COL_SPECIAL_REVIEWS].sum()),
        "adhd_reviews": int(reviews[COL_IS_ADHD].sum()),
        "autism_reviews": int(reviews[COL_IS_AUTISM].sum()),
        "other_nd_reviews": int(reviews[COL_IS_OTHER_ND].sum()),
        "adhd_and_autism_reviews": int((reviews[COL_IS_ADHD] & reviews[COL_IS_AUTISM]).sum()),
        "reviews_per_language": reviews[COL_LANGUAGE].value_counts(dropna=False).to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the review corpus summary.")
    parser.add_argument("--no-cache-write", action="store_true",
                        help=f"do not refresh {LANGUAGE_CACHE_PATH.name}")
    args = parser.parse_args()

    reviews, detected = _load_with_language_cache(include_text=False)
    print(json.dumps(corpus_summary(reviews), indent=2, default=str))
    if args.no_cache_write or detected == load_language_cache():
        return
    if write_language_cache(detected):
        print(f"language cache refreshed: {LANGUAGE_CACHE_PATH} ({len(detected):,} reviews)")
    else:
        print(f"language cache would exceed {LANGUAGE_CACHE_MAX_BYTES:,} bytes; not written")


if __name__ == "__main__":
    main()
