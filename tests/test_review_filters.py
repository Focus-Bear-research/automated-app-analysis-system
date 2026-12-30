from pathlib import Path

import pandas as pd
import pytest

from etl.review_filters import (
    is_excluded_app,
    is_general_ai_assistant_name,
    load_excluded_app_keys,
    load_seed_excluded_app_keys,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
DASHBOARD_DIR = PROJECT_ROOT / "data" / "dashboard"
# Every list in the repo that names an app; a general AI assistant in any of them must be excluded by its id.
APP_NAME_CSVS = ("apps_all_clean.csv", "apps_dropped.csv", "competitor_apps.csv", "app_names_extra.csv")
DASHBOARD_TABLES_WITH_APPS = ("app_review_stats.csv", "nd_reviews.csv.gz", "pricing_apps.csv")

GENERAL_AI_ASSISTANT_TITLES = [
    "ChatGPT", "Grok • Smartest AI Advisor", "Grok AI", "Google Gemini", "Gemini", "Claude by Anthropic",
    "Microsoft Copilot", "\u200b\u200bMicrosoft Copilot", "Perplexity - Ask Anything", "Meta AI", "DeepSeek - AI Assistant",
    "Character AI: Chat, Talk, Text", "Character.AI",
]
COMPETITOR_TITLES = [
    "neurolist: AI Planner for ADHD", "Homey: Productivity New Tab", "Focus Bear", "Tiimo: Visual Planner",
    "AI Planner that works with ChatGPT", None, "",
]
EXAMPLE_ASSISTANT_KEYS = [
    "play:com.openai.chatgpt", "ios:id6448311069", "play:ai.x.grok", "play:com.anthropic.claude",
    "play:com.microsoft.copilot", "play:ai.perplexity.app.android", "play:com.google.android.apps.bard",
    "play:com.facebook.stella", "play:com.deepseek.chat", "play:ai.character.app",
]


@pytest.mark.parametrize("title", GENERAL_AI_ASSISTANT_TITLES)
def test_general_ai_assistant_names_are_recognised(title):
    assert is_general_ai_assistant_name(title)


@pytest.mark.parametrize("title", COMPETITOR_TITLES)
def test_apps_that_only_mention_an_assistant_are_not(title):
    assert not is_general_ai_assistant_name(title)


def test_an_app_is_excluded_by_key_or_by_name():
    assert is_excluded_app("play:listed", "Focus Timer", {"play:listed"})
    assert is_excluded_app("play:new.chatgpt.id", "ChatGPT", set())
    assert not is_excluded_app("play:focus", "Focus Timer", {"play:listed"})


def test_excluded_keys_combine_both_seed_lists_and_the_taxonomy(tmp_path):
    seeds = tmp_path / "seeds.yml"
    seeds.write_text("exclude_app_keys:\n  - play:meditation\ngeneral_ai_assistant_app_keys:\n  - play:chatbot\n")
    taxonomy = tmp_path / "app_taxonomy.csv"
    pd.DataFrame({"app_key": ["play:office", "play:blocker", "play:unlabelled"], "in_scope": [0, 1, None]}).to_csv(
        taxonomy, index=False)
    assert load_excluded_app_keys(seeds, taxonomy) == {"play:meditation", "play:chatbot", "play:office"}


def test_missing_files_exclude_nothing(tmp_path):
    assert load_excluded_app_keys(tmp_path / "seeds.yml", tmp_path / "app_taxonomy.csv") == set()


@pytest.mark.parametrize("app_key", EXAMPLE_ASSISTANT_KEYS)
def test_the_example_assistants_are_listed_by_id(app_key):
    assert app_key in load_seed_excluded_app_keys()


def test_every_assistant_in_the_app_lists_is_excluded_by_id():
    excluded = load_excluded_app_keys()
    named = pd.concat([pd.read_csv(CURATED_DIR / name, usecols=["app_key", "title"], low_memory=False)
                       for name in APP_NAME_CSVS])
    assistants = named[named["title"].map(is_general_ai_assistant_name)]
    assert not assistants.empty
    assert set(assistants["app_key"]) <= excluded


@pytest.mark.parametrize("table_name", DASHBOARD_TABLES_WITH_APPS)
def test_the_committed_dashboard_tables_have_no_excluded_app(table_name):
    table = pd.read_csv(DASHBOARD_DIR / table_name, low_memory=False)
    name_column = "app_name" if "app_name" in table.columns else "title"
    assert not table["app_key"].isin(load_excluded_app_keys()).any()
    assert not table[name_column].map(is_general_ai_assistant_name).any()
