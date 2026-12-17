"""Code reviews about one topic (a feature) by stance and theme, many reviews per model call.

A topic names the reviews it covers, how the model should read them, and the
themes to look for. etl/reel_review_themes.py and etl/stats_review_themes.py
are the topics coded so far.

The codes are a single model pass with no human check.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from llm.llm_client import (
    ChatRequest,
    LlmRequestError,
    LlmTransientError,
    LlmTruncatedError,
    ResponseCache,
    SendChat,
    complete,
)
from llm.llm_json import LlmParseError, extract_json_object

COL_APP_KEY, COL_BODY, COL_RATING = "app_key", "body", "rating"
COL_STANCE, COL_THEMES = "stance", "themes"
THEME_SEPARATOR = ";"
STANCE_NOT_ABOUT_TOPIC = "not_about_feature"
STANCES = ("positive", "negative", "mixed", STANCE_NOT_ABOUT_TOPIC)
UNHAPPY_MAX_STARS = 3
# Enough reviews per call to keep the call count low, few enough that the model codes each one carefully.
REVIEWS_PER_CALL = 30
MAX_REVIEW_CHARS = 700
MAX_WORKERS = 10
REPLY_INSTRUCTION = 'Reply with one JSON object: {"<review number>": {"stance": "...", "themes": ["..."]}, ...} covering every review number.'
SUMMARY_COLUMNS = ["theme", "reviews", "share_of_reviews", "mean_stars", "share_of_unhappy_reviews", "apps"]


@dataclass(frozen=True)
class ReviewTopic:
    name: str
    system_prompt: str
    themes: dict[str, str]


def build_system_prompt(reviewed_apps: str, feature: str, not_about: str, themes: dict[str, str]) -> str:
    return (
        f"You code app-store reviews of {reviewed_apps}. For each review say how the reviewer feels about {feature} "
        "and which themes it raises.\n"
        f"stance: {', '.join(STANCES[:-1])}, or {STANCE_NOT_ABOUT_TOPIC} ({not_about}).\n"
        "themes (zero or more, only when clearly stated):\n" + "\n".join(f"- {theme}: {definition}" for theme, definition in themes.items())
    )


def build_user_prompt(batch: pd.DataFrame) -> str:
    lines = "\n".join(f"{number}: [{row[COL_RATING]} stars] {str(row[COL_BODY])[:MAX_REVIEW_CHARS]}" for number, row in batch.iterrows())
    return f"Reviews:\n{lines}\n\n{REPLY_INSTRUCTION}"


def parse_reply(reply_text: str, review_numbers: pd.Index, themes: dict[str, str]) -> dict[int, tuple[str, str]]:
    """Stance and ';'-joined known themes per review number; reviews the reply skipped are left out.

    Raises:
        LlmParseError: the reply is not JSON.
    """
    answer = extract_json_object(reply_text)
    coded = {}
    for number in review_numbers:
        judgement = answer.get(str(number))
        if not isinstance(judgement, dict) or judgement.get(COL_STANCE) not in STANCES:
            continue
        known = [theme for theme in judgement.get(COL_THEMES) or [] if theme in themes]
        coded[number] = (judgement[COL_STANCE], THEME_SEPARATOR.join(known))
    return coded


def code_batch(batch: pd.DataFrame, topic: ReviewTopic, model: str, send: SendChat, cache: ResponseCache) -> dict[int, tuple[str, str]]:
    request = ChatRequest(model=model, system_prompt=topic.system_prompt, user_prompt=build_user_prompt(batch))
    try:
        return parse_reply(complete(request, send, cache).text, batch.index, topic.themes)
    except (LlmRequestError, LlmTransientError, LlmTruncatedError, LlmParseError) as failure:
        print(f"[{topic.name}] reviews {batch.index[0]}-{batch.index[-1]} failed: {failure}")
        return {}


def code_reviews(reviews: pd.DataFrame, topic: ReviewTopic, model: str, send: SendChat, cache: ResponseCache) -> pd.DataFrame:
    """The reviews with a stance and themes column; reviews whose call failed keep both empty."""
    reviews = reviews.reset_index(drop=True)
    batches = [reviews.iloc[start:start + REVIEWS_PER_CALL] for start in range(0, len(reviews), REVIEWS_PER_CALL)]
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        coded = {number: codes for result in pool.map(lambda batch: code_batch(batch, topic, model, send, cache), batches)
                 for number, codes in result.items()}
    return reviews.join(pd.DataFrame.from_dict(coded, orient="index", columns=[COL_STANCE, COL_THEMES]))


def about_topic(coded: pd.DataFrame) -> pd.DataFrame:
    return coded[coded[COL_STANCE].notna() & (coded[COL_STANCE] != STANCE_NOT_ABOUT_TOPIC)]


def one_row_per_theme(coded: pd.DataFrame) -> pd.DataFrame:
    exploded = coded.assign(theme=coded[COL_THEMES].fillna("").str.split(THEME_SEPARATOR)).explode("theme")
    return exploded[exploded["theme"] != ""]


def summarise(coded: pd.DataFrame) -> pd.DataFrame:
    """One row per theme, over the reviews that are about the topic."""
    about = about_topic(coded)
    unhappy_count = int((about[COL_RATING] <= UNHAPPY_MAX_STARS).sum())
    rows = [{
        "theme": theme, "reviews": len(group), "share_of_reviews": len(group) / len(about),
        "mean_stars": group[COL_RATING].mean(),
        "share_of_unhappy_reviews": (group[COL_RATING] <= UNHAPPY_MAX_STARS).sum() / unhappy_count if unhappy_count else None,
        "apps": group[COL_APP_KEY].nunique(),
    } for theme, group in one_row_per_theme(about).groupby("theme")]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).sort_values("reviews", ascending=False)


def write_outputs(coded: pd.DataFrame, coded_csv: Path, summary_csv: Path) -> pd.DataFrame:
    coded.to_csv(coded_csv, index=False)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary = summarise(coded)
    summary.to_csv(summary_csv, index=False)
    return summary
