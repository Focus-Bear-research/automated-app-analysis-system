# etl/review_filters.py
# =====================================================================
# Shared app and review filters   (scraping, analysis, dashboard)
# =====================================================================
# WHAT IS THIS FOR?
#   Jeremy asked for two clean-ups before analysing competitor reviews:
#     1. leave out apps that aren't Focus Bear competitors
#     2. remove reviews that have no app_key, because we can't tell
#        which app they are about
#   An app is left out when ANY of these says so:
#     - `exclude_app_keys` in scrapers/seeds.yml (chosen by hand)
#     - `general_ai_assistant_app_keys` in scrapers/seeds.yml (ChatGPT,
#       Grok, Gemini, Claude, Copilot...: never the tools we study)
#     - data/curated/app_taxonomy.csv labels it not relevant (in_scope 0)
#     - its name is a general AI assistant's (a fallback for a store
#       listing whose id is not in the list yet)
#   Keeping every rule here, in one place, means the app discovery, the
#   review scraper, the test sets, the Jev analysis and the dashboard
#   tables all leave out the same apps. Before Dec 2026 the dashboard
#   used only the hand-made list, which had Grok under the wrong id and
#   no ChatGPT at all, so ChatGPT, Grok and Claude stayed on it.
#
# HOW TO USE IT:
#   from etl.review_filters import filter_reviews, load_excluded_app_keys
#   reviews = filter_reviews(reviews)            # prints what it removed
#   is_excluded_app(app_key, title, excluded)    # one app, e.g. a scrape candidate
# =====================================================================

import re
import unicodedata
from collections.abc import Collection
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS_YML = PROJECT_ROOT / "scrapers" / "seeds.yml"
APP_TAXONOMY_CSV = PROJECT_ROOT / "data" / "curated" / "app_taxonomy.csv"
EXCLUDE_APP_KEYS_SETTING = "exclude_app_keys"
GENERAL_AI_ASSISTANT_KEYS_SETTING = "general_ai_assistant_app_keys"
APP_KEY_COLUMN = "app_key"
IN_SCOPE_COLUMN = "in_scope"
OUT_OF_SCOPE = 0
# Unicode "format" characters such as zero-width spaces: Play lists Microsoft
# Copilot as "\u200b\u200bMicrosoft Copilot", which would dodge a start-anchored match.
INVISIBLE_CHARACTER_CATEGORY = "Cf"

# Anchored at the start of the store title, so "ChatGPT" and "Grok • Smartest AI
# Advisor" match but a planner that mentions one ("AI Planner, works with
# ChatGPT") does not.
GENERAL_AI_ASSISTANT_NAME = re.compile(
    r"^\s*(?:chatgpt|grok|(?:google\s+)?gemini|claude|(?:microsoft\s+)?copilot|perplexity|meta\s+ai|deepseek"
    r"|character[\s.]?ai)\b",
    re.IGNORECASE,
)


def _seed_app_keys(cfg: dict, setting: str) -> set[str]:
    return {str(k).strip() for k in (cfg.get(setting) or [])}


def load_seed_excluded_app_keys(seeds_path: Path = SEEDS_YML) -> set[str]:
    """The app_keys excluded by hand in seeds.yml, general AI assistants included."""
    if not seeds_path.exists():
        return set()
    cfg = yaml.safe_load(seeds_path.read_text()) or {}
    return _seed_app_keys(cfg, EXCLUDE_APP_KEYS_SETTING) | _seed_app_keys(cfg, GENERAL_AI_ASSISTANT_KEYS_SETTING)


def load_out_of_scope_app_keys(taxonomy_path: Path = APP_TAXONOMY_CSV) -> set[str]:
    """The app_keys llm/app_taxonomy.py labelled not relevant. Unlabelled apps are not in it."""
    if not taxonomy_path.exists():
        return set()
    taxonomy = pd.read_csv(taxonomy_path, usecols=[APP_KEY_COLUMN, IN_SCOPE_COLUMN])
    return set(taxonomy.loc[taxonomy[IN_SCOPE_COLUMN] == OUT_OF_SCOPE, APP_KEY_COLUMN])


def load_excluded_app_keys(seeds_path: Path = SEEDS_YML, taxonomy_path: Path = APP_TAXONOMY_CSV) -> set[str]:
    """Every app_key left out of scraping, analysis and the dashboard.

    Returns an empty set if neither file exists, so nothing breaks on an
    older checkout.
    """
    return load_seed_excluded_app_keys(seeds_path) | load_out_of_scope_app_keys(taxonomy_path)


def _without_invisible_characters(text: str) -> str:
    return "".join(char for char in text if unicodedata.category(char) != INVISIBLE_CHARACTER_CATEGORY)


def is_general_ai_assistant_name(name: object) -> bool:
    return isinstance(name, str) and GENERAL_AI_ASSISTANT_NAME.match(_without_invisible_characters(name)) is not None


def is_excluded_app(app_key: str, name: object, excluded_app_keys: Collection[str]) -> bool:
    """By app_key first; by name only as a fallback for an id not listed yet."""
    return app_key in excluded_app_keys or is_general_ai_assistant_name(name)


def filter_reviews(reviews: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove reviews with no app_key, and reviews of excluded apps.

    `reviews` must have an `app_key` column. Returns a new DataFrame;
    the one passed in is not changed.
    """
    if APP_KEY_COLUMN not in reviews.columns:
        raise ValueError(f"filter_reviews needs an '{APP_KEY_COLUMN}' column")

    before = len(reviews)

    # 1. No app_key: empty cells come in as NaN or as "" depending on how
    #    the CSV was read, so treat both as missing.
    keys = reviews[APP_KEY_COLUMN].fillna("").astype(str).str.strip()
    has_key = keys != ""

    # 2. Excluded (non-competitor) apps.
    excluded = load_excluded_app_keys()
    not_excluded = ~keys.isin(excluded)

    kept = reviews[has_key & not_excluded].copy()

    if verbose:
        print(f"filter_reviews: {before:,} reviews in")
        print(f"  - {(~has_key).sum():,} removed: no app_key")
        print(f"  - {(has_key & ~not_excluded).sum():,} removed: excluded app ({len(excluded)} apps excluded)")
        print(f"  = {len(kept):,} reviews kept")
    return kept
