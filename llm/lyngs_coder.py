"""Code an app on the four Lyngs et al. (2019) clusters the way the study's coders did.

The general extractor (``llm/feature_llm.py``) reads a listing against our own
feature definitions. This one imitates the study instead: the model is given
the study's codebook and, for each app, the listings of the most similar apps
the study coded, with the codes they received. That teaches it the coders'
conventions, which the definitions alone do not convey (a tree that dies when
you leave the app is a punishment, not a block).

Validation run (examples from the development half only, so the held-out half
stays unseen):

    python -m llm.lyngs_coder --apps data/validation/lyngs_2018_listings.csv \
        --apps-fold held_out --examples-fold development \
        --out data/validation/lyngs_2018_coder.csv

Calls go to AWS Bedrock by default. The 91% in docs/lyngs_comparison.md was
measured with ``--provider openai --model gpt-5.5-2026-04-23``, which is not
the default because coding all 729 apps with it cost tens of dollars; those
replies are in the cache, so that command still reproduces the figure for free.
Each run ends by printing how many paid calls and tokens it used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from llm.feature_registry import COL_APP_KEY, COL_FEATURE, LyngsCluster
from llm.llm_client import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_BY_PROVIDER,
    DEFAULT_PROVIDER,
    PROVIDERS,
    ChatRequest,
    LlmRequestError,
    LlmTransientError,
    LlmTruncatedError,
    ResponseCache,
    SendChat,
    TokenMeter,
    complete,
    make_sender,
    read_base_url,
)
from llm.llm_json import LlmParseError, extract_json_object

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LYNGS_CODING_CSV = PROJECT_ROOT / "data" / "curated" / "survivorship_results.csv"
LYNGS_LISTINGS_CSV = PROJECT_ROOT / "data" / "validation" / "lyngs_2018_listings.csv"

DEFAULT_EXAMPLE_COUNT = 25
MAX_WORKERS = 12

FOLD_DEVELOPMENT = "development"
FOLD_HELD_OUT = "held_out"

COL_URL = "url"
COL_TITLE = "title"
COL_DESCRIPTION = "description"
COL_PREDICTED_FLAG = "predicted_flag"
COL_MODEL = "model"
COL_REASONING = "reasoning"
COL_ERROR = "error"
OUTPUT_COLUMNS = [COL_APP_KEY, COL_FEATURE, COL_PREDICTED_FLAG, COL_MODEL, COL_REASONING, COL_ERROR]

# Column-name prefixes in the study's coding sheet -> cluster.
LYNGS_COLUMN_PREFIXES: dict[LyngsCluster, tuple[str, ...]] = {
    LyngsCluster.BLOCK_REMOVAL: ("Block", "Feature min", "Blacklist", "Whitelist"),
    LyngsCluster.SELF_TRACKING: ("Self-tracking",),
    LyngsCluster.GOAL_ADVANCEMENT: ("Goal-advancement",),
    LyngsCluster.REWARD_PUNISHMENT: ("Reward/punish",),
}
FEATURE_PRESENT = 1

MAX_EXAMPLE_LISTING_CHARS = 1200
MAX_TARGET_LISTING_CHARS = 3500
WORD_PATTERN = re.compile(r"[a-z]{3,}")
# Words in fewer listings than this, or in more than this share of them, say
# nothing about which apps are alike.
MIN_LISTINGS_PER_WORD = 2
MAX_LISTING_SHARE_PER_WORD = 0.5

SYSTEM_PROMPT = """You are replicating the hand coding in Lyngs et al. (2019), "Self-Control in Cyberspace", a review of 367 digital self-control tools. The coders read each tool's store listing and coded which of four feature clusters it has. Code what the tool itself does for the user's self-control, as the original coders would.

The clusters and the sub-features the coders used:

1. block_removal: the tool blocks or removes distractions. Sub-features: blocking sites/apps/internet/notifications/calls (temporarily, on a schedule, always-on, by location, after a time or launch limit, with a delay); feature minimisation (hiding or removing parts of a site or app such as a newsfeed, recommendations, ads, counters, or replacing the new-tab page to remove distraction); blacklists/whitelists; friction against overriding a block.
2. self_tracking: the tool shows the user their own behaviour. Sub-features: displays a timer (of time used, or of time spent focusing / not using the device); records history of use or non-use; visualisations/statistics of it.
3. goal_advancement: the tool reminds the user of, or helps them act on, their goals. Sub-features: set activity goals / tasks to focus on; set concrete time goals (e.g. a usage limit as a target); reminders of a concrete goal (e.g. alert when limit reached, to-do list shown on new tab); reminders of values or general goals (prompts like "is this what you want to be doing?"); motivational quotes; comparing behaviour with the goal; redirecting to a more useful activity.
4. reward_punishment: the tool rewards or punishes behaviour. Sub-features: gain or lose points/streaks; points shown as a lifeform (a tree or pet that grows or dies); unlockable achievements; social sharing/leaderboards; praise, blame, shaming or annoying the user; real-world rewards or punishments (money, electric shock).

The coding has conventions that are not obvious, so follow the worked examples closely: they are tools the original coders coded, chosen for similarity to the tool you are coding. When a similar example's listing mentions something and the coders still did not code a cluster, apply the same convention."""

REPLY_INSTRUCTION = (
    'Reply with JSON: {"reasoning": "<two or three sentences comparing with the closest examples>", '
    + ", ".join(f'"{cluster.value}": true/false' for cluster in LyngsCluster)
    + "}"
)


@dataclass(frozen=True)
class Listing:
    app_key: str
    title: str
    description: str

    @property
    def text(self) -> str:
        return f"{self.title} {self.description}"


@dataclass(frozen=True)
class CodedExample:
    """A listing with the sub-features the study's coders gave it, by cluster."""

    listing: Listing
    sub_features: dict[LyngsCluster, tuple[str, ...]]


def fold_of(app_key: str) -> str:
    """Stable half-and-half split, so the held-out apps never change between runs."""
    is_even = int(hashlib.sha256(app_key.encode()).hexdigest(), 16) % 2 == 0
    return FOLD_DEVELOPMENT if is_even else FOLD_HELD_OUT


def in_fold(app_keys: pd.Series, fold: str | None) -> pd.Series:
    if fold is None:
        return pd.Series(True, index=app_keys.index)
    return app_keys.map(fold_of) == fold


def to_listings(frame: pd.DataFrame) -> list[Listing]:
    rows = frame[[COL_APP_KEY, COL_TITLE, COL_DESCRIPTION]].fillna("")
    return [Listing(*row) for row in rows.itertuples(index=False)]


def coded_sub_features(coding_row: pd.Series) -> dict[LyngsCluster, tuple[str, ...]]:
    return {
        cluster: tuple(
            column for column in coding_row.index
            if column.startswith(prefixes) and pd.to_numeric(coding_row[column], errors="coerce") == FEATURE_PRESENT
        )
        for cluster, prefixes in LYNGS_COLUMN_PREFIXES.items()
    }


def load_examples(listings: pd.DataFrame, coding: pd.DataFrame) -> list[CodedExample]:
    coding_by_url = coding.drop_duplicates(COL_URL).set_index(COL_URL)
    coded = listings[listings[COL_APP_KEY].isin(coding_by_url.index)]
    return [CodedExample(listing, coded_sub_features(coding_by_url.loc[listing.app_key])) for listing in to_listings(coded)]


class ExampleIndex:
    """Finds the coded examples whose listings read most like a given listing (TF-IDF cosine)."""

    def __init__(self, examples: list[CodedExample]) -> None:
        self.examples = examples
        word_counts = [self._word_counts(example.listing.text) for example in examples]
        listings_per_word = Counter(word for counts in word_counts for word in counts)
        most_listings = len(examples) * MAX_LISTING_SHARE_PER_WORD
        kept_words = [word for word, n in listings_per_word.items() if MIN_LISTINGS_PER_WORD <= n <= most_listings]
        self._column = {word: column for column, word in enumerate(kept_words)}
        self._idf = {word: math.log(len(examples) / listings_per_word[word]) for word in kept_words}
        self._matrix = np.vstack([self._vector(counts) for counts in word_counts]) if examples else np.zeros((0, 0))

    @staticmethod
    def _word_counts(text: str) -> Counter[str]:
        return Counter(WORD_PATTERN.findall(text.lower()))

    def _vector(self, word_counts: Counter[str]) -> np.ndarray:
        vector = np.zeros(len(self._column))
        for word, count in word_counts.items():
            if word in self._column:
                vector[self._column[word]] = (1 + math.log(count)) * self._idf[word]
        length = np.linalg.norm(vector)
        return vector / length if length else vector

    def nearest(self, listing: Listing, count: int) -> list[CodedExample]:
        """The ``count`` most similar examples, most similar first, never the listing itself."""
        similarity = self._matrix @ self._vector(self._word_counts(listing.text))
        ranked = [self.examples[position] for position in np.argsort(-similarity, kind="stable")]
        return [example for example in ranked if example.listing.app_key != listing.app_key][:count]


def format_example(example: CodedExample) -> str:
    answer = {cluster.value: bool(sub_features) for cluster, sub_features in example.sub_features.items()}
    coded = "; ".join(name for sub_features in example.sub_features.values() for name in sub_features) or "none"
    return "\n".join([
        "<example>",
        f"Title: {example.listing.title}",
        f"Listing: {example.listing.description[:MAX_EXAMPLE_LISTING_CHARS]}",
        f"Coded sub-features: {coded}",
        f"Answer: {json.dumps(answer)}",
        "</example>",
    ])


def build_user_prompt(listing: Listing, nearest_examples: list[CodedExample]) -> str:
    # The closest example goes last, next to the listing being coded.
    examples_text = "\n\n".join(format_example(example) for example in reversed(nearest_examples))
    return (
        f"Worked examples coded by the original coders:\n\n{examples_text}\n\n"
        f"Now code this tool.\n\nTitle: {listing.title}\nListing: {listing.description[:MAX_TARGET_LISTING_CHARS]}\n\n"
        f"{REPLY_INSTRUCTION}"
    )


def parse_reply(reply_text: str) -> tuple[dict[LyngsCluster, int], str]:
    """Cluster flags and the model's reasoning.

    Raises:
        LlmParseError: the reply is not JSON or lacks a true/false for a cluster.
    """
    answer = extract_json_object(reply_text)
    flags = {}
    for cluster in LyngsCluster:
        if not isinstance(answer.get(cluster.value), bool):
            raise LlmParseError(f"no true/false for {cluster.value}")
        flags[cluster] = int(answer[cluster.value])
    return flags, str(answer.get(COL_REASONING, ""))


def code_listing(
    listing: Listing, index: ExampleIndex, example_count: int, model: str, send: SendChat, cache: ResponseCache
) -> list[dict[str, object]]:
    """One output row per cluster. A failed call gives rows with no flag and the error, never a silent 'absent'."""
    request = ChatRequest(model=model, system_prompt=SYSTEM_PROMPT,
                          user_prompt=build_user_prompt(listing, index.nearest(listing, example_count)))
    try:
        flags, reasoning = parse_reply(complete(request, send, cache).text)
        error = ""
    except (LlmRequestError, LlmTransientError, LlmTruncatedError, LlmParseError) as failure:
        flags, reasoning, error = {}, "", str(failure)
    return [
        {COL_APP_KEY: listing.app_key, COL_FEATURE: cluster.value, COL_PREDICTED_FLAG: flags.get(cluster),
         COL_MODEL: model, COL_REASONING: reasoning, COL_ERROR: error}
        for cluster in LyngsCluster
    ]


def code_listings(
    listings: list[Listing], index: ExampleIndex, example_count: int, model: str, send: SendChat, cache: ResponseCache
) -> pd.DataFrame:
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        rows_per_listing = pool.map(lambda listing: code_listing(listing, index, example_count, model, send, cache), listings)
        rows = [row for listing_rows in rows_per_listing for row in listing_rows]
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apps", type=Path, required=True, help="CSV of listings to code: app_key, title, description")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--apps-fold", choices=(FOLD_DEVELOPMENT, FOLD_HELD_OUT), help="code only this half of --apps")
    parser.add_argument("--examples", type=Path, default=LYNGS_LISTINGS_CSV, help="listings of the apps the study coded")
    parser.add_argument("--coding", type=Path, default=LYNGS_CODING_CSV, help="the study's coding sheet")
    parser.add_argument("--examples-fold", choices=(FOLD_DEVELOPMENT, FOLD_HELD_OUT),
                        help="draw examples from this half only (for validation)")
    parser.add_argument("--example-count", type=int, default=DEFAULT_EXAMPLE_COUNT)
    parser.add_argument("--provider", choices=PROVIDERS, default=DEFAULT_PROVIDER)
    parser.add_argument("--model", help="defaults to the provider's default model")
    parser.add_argument("--base-url", default=read_base_url())
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    meter = TokenMeter(make_sender(args.provider, args.base_url))
    apps = pd.read_csv(args.apps)
    example_listings = pd.read_csv(args.examples)
    examples = load_examples(example_listings[in_fold(example_listings[COL_APP_KEY], args.examples_fold)],
                             pd.read_csv(args.coding))
    listings = to_listings(apps[in_fold(apps[COL_APP_KEY], args.apps_fold)])

    coded = code_listings(listings, ExampleIndex(examples), args.example_count, model, meter,
                          ResponseCache(args.cache_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    coded.to_csv(args.out, index=False)
    failed = coded.loc[coded[COL_ERROR] != "", COL_APP_KEY].nunique()
    print(f"[lyngs-coder] coded {len(listings)} apps from {len(examples)} examples -> {args.out} ({failed} apps failed)")
    print(f"[lyngs-coder] {model}: {meter.summary()}")


if __name__ == "__main__":
    main()
