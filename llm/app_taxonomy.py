"""Label each app with its type and with mechanisms beyond the four Lyngs clusters.

Lyngs et al. (2019) studied digital self-control tools, and their four clusters
(coded by ``llm/lyngs_coder.py``) are what the survivorship analysis uses. The
apps scraped today are wider: about half are habit trackers, planners or
meditation apps, whose main mechanisms the four clusters have no word for.
This module adds, for every app:

* an app type, which also marks apps that do not belong in the dataset at all
  (general AI assistants, prayer apps and the like that matched a keyword);
* the extended mechanisms below, as true/false flags.

    python -m llm.app_taxonomy --apps data/curated/apps_all_clean.csv \
        --out data/curated/app_taxonomy.csv

These labels have no hand-coded ground truth yet; the blind review
(scripts/blind_review_ui.py) is what checks them.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path

import pandas as pd

from llm.feature_registry import COL_APP_KEY
from llm.llm_client import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_BY_PROVIDER,
    PROVIDER_CLAUDE_CLI,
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
from llm.lyngs_coder import (
    COL_ERROR,
    COL_MODEL,
    COL_REASONING,
    MAX_WORKERS,
    Listing,
    format_target,
    load_website_text,
    to_listings,
)

COL_APP_TYPE = "app_type"
COL_IN_SCOPE = "in_scope"


class AppType(StrEnum):
    """What kind of product the app is. Names match the groups in competitor_apps.csv."""

    APP_BLOCKER = "app_blocker"
    FOCUS_TIMER = "focus_timer"
    HABIT_ROUTINE = "habit_routine"
    PLANNER_TODO = "planner_todo"
    MEDITATION_WELLBEING = "meditation_wellbeing"
    PARENTAL_CONTROL = "parental_control"
    ADHD = "adhd"
    OTHER = "other"
    NOT_RELEVANT = "not_relevant"


class ExtendedMechanism(StrEnum):
    """Mechanisms outside the four Lyngs clusters."""

    PLANNING_ORGANISATION = "planning_organisation"
    HABIT_BUILDING = "habit_building"
    MINDFULNESS_RELAXATION = "mindfulness_relaxation"
    MOOD_JOURNALING = "mood_journaling"
    SOCIAL_ACCOUNTABILITY = "social_accountability"
    COACHING_EDUCATION = "coaching_education"
    EXTERNAL_SUPERVISION = "external_supervision"


APP_TYPE_DEFINITIONS: dict[AppType, str] = {
    AppType.APP_BLOCKER: "its main job is to block, limit or monitor the user's own use of apps, sites or the device (blockers, screen-time limiters and trackers, feed removers, phone-lock and detox apps)",
    AppType.FOCUS_TIMER: "its main job is timed focus or study sessions (Pomodoro timers, focus timers, including ones that grow a tree while the phone is left alone)",
    AppType.HABIT_ROUTINE: "its main job is building or tracking recurring habits or daily routines",
    AppType.PLANNER_TODO: "its main job is planning: to-do lists, task managers, calendars, day planners, time blocking, work time tracking",
    AppType.MEDITATION_WELLBEING: "its main job is meditation, mindfulness, breathing, sleep, relaxation, mood or general mental wellbeing",
    AppType.PARENTAL_CONTROL: "its main job is letting a parent or other person control or monitor someone else's device",
    AppType.ADHD: "it is built specifically for people with ADHD or other neurodivergent users (ADHD organisers, coaching, body doubling), whatever mechanism it uses",
    AppType.OTHER: "it helps people manage their attention, time or self-control but fits none of the types above",
    AppType.NOT_RELEVANT: "it is not a tool for managing attention, time, habits or self-control at all (general AI assistants, religious apps, games, office suites, security or privacy lock apps, call blockers, ad blockers, readers, unrelated utilities)",
}

EXTENDED_MECHANISM_DEFINITIONS: dict[ExtendedMechanism, str] = {
    ExtendedMechanism.PLANNING_ORGANISATION: "the user plans or organises what to do: tasks, to-do lists, calendars, schedules, time blocking, project lists",
    ExtendedMechanism.HABIT_BUILDING: "the user defines recurring habits or routines and checks them off over days",
    ExtendedMechanism.MINDFULNESS_RELAXATION: "guided meditation, breathing exercises, sleep or relaxation content, calming or focus sounds and music",
    ExtendedMechanism.MOOD_JOURNALING: "the user records mood, feelings, symptoms or journal entries",
    ExtendedMechanism.SOCIAL_ACCOUNTABILITY: "other people keep the user on track: accountability partners, body doubling, group sessions, a community, a human coach",
    ExtendedMechanism.COACHING_EDUCATION: "the app teaches or advises: courses, lessons, tips, therapy-based programmes, an AI coach",
    ExtendedMechanism.EXTERNAL_SUPERVISION: "someone other than the user sets the rules or sees the activity (a parent, teacher or employer)",
}

SYSTEM_PROMPT = (
    "You classify apps from their store listings for a study of tools that help people manage attention, time, "
    "habits and self-control. Judge only what the listing, and the developer's website when it is given, say the app does.\n\n"
    "First choose the one app type that fits best:\n"
    + "\n".join(f"- {app_type.value}: {definition}" for app_type, definition in APP_TYPE_DEFINITIONS.items())
    + "\n\nWhen two types fit, choose the app's main job; choose adhd only when the app is built specifically for that audience. "
    "Choose not_relevant when the app only matched a keyword such as 'focus' or 'block' by accident.\n\n"
    "Then say whether the app has each of these mechanisms:\n"
    + "\n".join(f"- {mechanism.value}: {definition}" for mechanism, definition in EXTENDED_MECHANISM_DEFINITIONS.items())
)
REPLY_INSTRUCTION = (
    'Reply with JSON: {"reasoning": "<one or two sentences>", "app_type": "<one of the types>", '
    + ", ".join(f'"{mechanism.value}": true/false' for mechanism in ExtendedMechanism)
    + "}"
)
OUTPUT_COLUMNS = [COL_APP_KEY, COL_APP_TYPE, COL_IN_SCOPE, *[mechanism.value for mechanism in ExtendedMechanism],
                  COL_MODEL, COL_REASONING, COL_ERROR]


def build_user_prompt(listing: Listing, store_category: str) -> str:
    return f"Store category: {store_category}\n{format_target(listing)}\n\n{REPLY_INSTRUCTION}"


def parse_reply(reply_text: str) -> dict[str, object]:
    """App type, scope flag, mechanism flags and reasoning.

    Raises:
        LlmParseError: the reply is not JSON, names no known app type or lacks a true/false for a mechanism.
    """
    answer = extract_json_object(reply_text)
    try:
        app_type = AppType(answer.get(COL_APP_TYPE))
    except ValueError as error:
        raise LlmParseError(f"unknown app type {answer.get(COL_APP_TYPE)!r}") from error
    flags = {}
    for mechanism in ExtendedMechanism:
        if not isinstance(answer.get(mechanism.value), bool):
            raise LlmParseError(f"no true/false for {mechanism.value}")
        flags[mechanism.value] = int(answer[mechanism.value])
    return {COL_APP_TYPE: app_type.value, COL_IN_SCOPE: int(app_type is not AppType.NOT_RELEVANT), **flags,
            COL_REASONING: str(answer.get(COL_REASONING, ""))}


def classify_listing(listing: Listing, store_category: str, model: str, send: SendChat, cache: ResponseCache) -> dict[str, object]:
    """One output row. A failed call leaves the labels empty and records the error, never a silent default."""
    request = ChatRequest(model=model, system_prompt=SYSTEM_PROMPT, user_prompt=build_user_prompt(listing, store_category))
    try:
        labels, error = parse_reply(complete(request, send, cache).text), ""
    except (LlmRequestError, LlmTransientError, LlmTruncatedError, LlmParseError) as failure:
        labels, error = {}, str(failure)
    return {COL_APP_KEY: listing.app_key, **labels, COL_MODEL: model, COL_ERROR: error}


def classify_apps(apps: pd.DataFrame, model: str, send: SendChat, cache: ResponseCache,
                  website_text_by_app: dict[str, str] | None = None) -> pd.DataFrame:
    categories = apps["category"].fillna("").tolist() if "category" in apps else [""] * len(apps)
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        rows = list(pool.map(lambda pair: classify_listing(pair[0], pair[1], model, send, cache), zip(to_listings(apps, website_text_by_app), categories, strict=True)))
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def with_earlier_labels(labelled: pd.DataFrame, earlier_csv: Path) -> pd.DataFrame:
    """Keep the labels of apps this run did not see.

    Apps judged not relevant are removed from the app list, so later runs never
    relabel them; dropping their rows would let the cleaning step bring them back.
    """
    if not earlier_csv.exists():
        return labelled
    earlier = pd.read_csv(earlier_csv)
    unseen = earlier[~earlier[COL_APP_KEY].isin(labelled[COL_APP_KEY])]
    return pd.concat([labelled, unseen[OUTPUT_COLUMNS]], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apps", type=Path, required=True, help="CSV of listings: app_key, title, description, category")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--web", type=Path, help="website text CSV (app_key, website_text)")
    parser.add_argument("--provider", choices=PROVIDERS, default=PROVIDER_CLAUDE_CLI)
    parser.add_argument("--model", help="defaults to the provider's default model")
    parser.add_argument("--base-url", default=read_base_url())
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    meter = TokenMeter(make_sender(args.provider, args.base_url))
    labelled = classify_apps(pd.read_csv(args.apps), model, meter, ResponseCache(args.cache_dir), load_website_text(args.web))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with_earlier_labels(labelled, args.out).to_csv(args.out, index=False)
    failed = int((labelled[COL_ERROR] != "").sum())
    print(f"[app-taxonomy] labelled {len(labelled)} apps -> {args.out} ({failed} failed)")
    print(f"[app-taxonomy] {model}: {meter.summary()}")


if __name__ == "__main__":
    main()
