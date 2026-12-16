"""Label each app with specific design features, finer than "it blocks" or "it tracks".

The four Lyngs clusters and the 26 broad features say that an app blocks or
tracks; they cannot say whether it blocks across the user's devices, or blocks
the Shorts tab while leaving the rest of YouTube usable. This step codes those
specifics from the listing, the developer's website and the store screenshots.

Most features come from the design recommendations of Monge Roffarello and
De Russis (2023), "Achieving Digital Wellbeing Through Digital Self-control
Tools: A Systematic Review and Meta-analysis", ACM TOCHI 30(4); each feature
names the section it comes from. The rest describe how an app blocks, which
the review does not recommend either way but which reviews complain about.

    python -m llm.fine_features --apps data/curated/apps_all_clean.csv \
        --web data/curated/websites.csv --out data/curated/features_fine.csv

These labels have no hand-coded ground truth, so every flag keeps the evidence
the model gave for it and where it saw it.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd

from llm.feature_registry import COL_APP_KEY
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
)
from llm.llm_json import LlmParseError, extract_json_object
from llm.lyngs_coder import COL_ERROR, COL_MODEL, Listing, format_target, load_website_text, to_listings
from scrapers.screenshots import SCREENSHOT_DIR, saved_screenshots

COL_EVIDENCE = "evidence"
COL_SCREENSHOTS_SEEN = "screenshots_seen"
KEY_PRESENT = "present"
KEY_SOURCE = "source"
# Each call reads up to five images and takes a couple of minutes, so the run is only bearable with this many at once.
MAX_WORKERS = 14


class FineFeature(StrEnum):
    CROSS_DEVICE_BLOCKING = "cross_device_blocking"
    MULTI_PLATFORM = "multi_platform"
    IN_APP_CONTENT_BLOCKING = "in_app_content_blocking"
    FRICTION_BEFORE_ACCESS = "friction_before_access"
    INTENTION_PROMPT = "intention_prompt"
    ALTERNATIVE_ACTIVITY = "alternative_activity"
    CONTEXT_TRIGGERED = "context_triggered"
    ADAPTIVE_PERSONALISATION = "adaptive_personalisation"
    PROGRESSIVE_PROGRAMME = "progressive_programme"
    REFLECTION_INSIGHTS = "reflection_insights"
    NOTIFICATION_MANAGEMENT = "notification_management"
    PRIVACY_ON_DEVICE = "privacy_on_device"
    CITES_SCIENTIFIC_BASIS = "cites_scientific_basis"
    SCHEDULED_BLOCKING = "scheduled_blocking"
    STRICT_MODE = "strict_mode"
    ALLOWLIST_MODE = "allowlist_mode"
    KEYWORD_CATEGORY_FILTER = "keyword_category_filter"
    APPS_AND_WEBSITES = "apps_and_websites"


@dataclass(frozen=True)
class FeatureSpec:
    definition: str
    # Section of the review that recommends it; empty for features the review does not recommend.
    review_section: str = ""


FEATURE_SPECS: dict[FineFeature, FeatureSpec] = {
    FineFeature.CROSS_DEVICE_BLOCKING: FeatureSpec(
        "a block, limit or focus session set once also applies on the user's other devices (phone and computer, or several "
        "phones or computers), through an account or sync. Being sold on several platforms is not enough: the rules or "
        "sessions must carry across. A parent managing a child's phone from their own counts only when the rule covers several of the child's devices", "7.1.1"),
    FineFeature.MULTI_PLATFORM: FeatureSpec(
        "the same product has versions for both a phone or tablet and a computer or browser (for example iOS plus Mac, or "
        "Android plus a Chrome extension), whether or not anything syncs. iPhone plus iPad, or iPhone plus Android, alone does not count", "7.1.1"),
    FineFeature.IN_APP_CONTENT_BLOCKING: FeatureSpec(
        "blocks or hides a specific part inside an app or site while leaving the rest usable: Shorts, Reels, a news feed, "
        "recommendations, autoplay, comments, a like counter, an explore tab. Blocking the whole app or site does not count; nor "
        "does filtering explicit or unsafe content (adult-image filters, safe search, blocking single videos or channels), which is keyword_category_filter", "7.1.2"),
    FineFeature.FRICTION_BEFORE_ACCESS: FeatureSpec(
        "puts a delay or an effortful step in front of a distracting app instead of, or before, a hard block: a wait timer, a "
        "breathing pause, typing a sentence, a puzzle, a walk, slower loading", "7.1.1"),
    FineFeature.INTENTION_PROMPT: FeatureSpec(
        "asks the user, at the moment they open a distracting app or start a session, why they are opening it, what they intend "
        "to do or for how long", "7.1.1"),
    FineFeature.ALTERNATIVE_ACTIVITY: FeatureSpec(
        "offers or redirects to something to do instead of the blocked app: a suggested offline activity, a task from the "
        "user's list, a productive site, an exercise. A plain motivational quote on the block page does not count", "7.1.2"),
    FineFeature.CONTEXT_TRIGGERED: FeatureSpec(
        "rules switch on from the user's situation other than the clock: location, Wi-Fi network, calendar events, the app or "
        "document in use, motion or sleep state. Judging whether a page is relevant to the task is adaptive_personalisation, not this", "7.1.1"),
    FineFeature.ADAPTIVE_PERSONALISATION: FeatureSpec(
        "the app itself works out what to block, limit or suggest from the user's behaviour or stated goal: learns usage "
        "patterns, proposes limits, uses AI to judge whether a page is relevant to the current task. Settings the user picks by hand do not count", "7.1.1"),
    FineFeature.PROGRESSIVE_PROGRAMME: FeatureSpec(
        "difficulty or support changes over time by design: limits that tighten step by step, a multi-day or multi-week "
        "programme or challenge with stages, support that fades as the user improves", "7.1.1"),
    FineFeature.REFLECTION_INSIGHTS: FeatureSpec(
        "helps the user interpret their use beyond totals and charts: session-level breakdowns, what triggered pickups, "
        "written or prompted reflection, a weekly review with interpretation, labelling use as meaningful or not. A screen-time total or usage chart alone does not count", "7.3.1"),
    FineFeature.NOTIFICATION_MANAGEMENT: FeatureSpec(
        "filters, batches, delays or silences notifications from other apps", "4.2"),
    FineFeature.PRIVACY_ON_DEVICE: FeatureSpec(
        "states that usage data stays on the device, is not collected or sold, or that no account is needed. A statement about "
        "one permission only does not count", "7.3.1"),
    FineFeature.CITES_SCIENTIFIC_BASIS: FeatureSpec(
        "names a behavioural theory, a therapy (CBT, ACT), research studies or researchers as the basis of its design. "
        "'Science-backed' with nothing named does not count", "7.2.1"),
    FineFeature.SCHEDULED_BLOCKING: FeatureSpec(
        "blocks or limits can be scheduled by time of day or day of week"),
    FineFeature.STRICT_MODE: FeatureSpec(
        "has a mode built to stop the user undoing a block: locked sessions that cannot be cancelled, uninstall protection, a "
        "password or approval held by someone else, a paid or timed penalty to unlock"),
    FineFeature.ALLOWLIST_MODE: FeatureSpec(
        "can block everything except a chosen list of apps or sites"),
    FineFeature.KEYWORD_CATEGORY_FILTER: FeatureSpec(
        "blocks by keyword or by content category (adult content, gambling, news, social media as a category) and not only by a "
        "list of named apps or sites"),
    FineFeature.APPS_AND_WEBSITES: FeatureSpec(
        "blocks or limits both apps and websites, not only one of the two"),
}
REVIEW_RECOMMENDED: tuple[FineFeature, ...] = tuple(feature for feature, spec in FEATURE_SPECS.items() if spec.review_section)

SOURCE_LISTING, SOURCE_WEBSITE, SOURCE_SCREENSHOT = "listing", "website", "screenshot"
EVIDENCE_SOURCES: tuple[str, ...] = (SOURCE_LISTING, SOURCE_WEBSITE, SOURCE_SCREENSHOT)

SYSTEM_PROMPT = (
    "You code apps for a study of tools that help people manage attention, time, habits and self-control. For each app you get "
    "its store listing, the developer's website text when there is one, and its store screenshots when there are any.\n\n"
    "Say whether the app has each feature below. Mark a feature present only when the listing, website or a screenshot shows the "
    "app doing it; a benefit claim ('stay focused everywhere') is not evidence. When unsure, mark it absent. Most apps have few "
    "of these features, and an app that blocks nothing can still have some of them.\n\n"
    + "\n".join(f"- {feature.value}: {spec.definition}." for feature, spec in FEATURE_SPECS.items())
)
REPLY_INSTRUCTION = (
    "Reply with one JSON object and nothing else. For every feature give "
    '{"present": true/false, "evidence": "<the words or the screenshot detail that show it, at most 20 words; empty when absent>", '
    f'"source": "<{" | ".join(EVIDENCE_SOURCES)}; empty when absent>"}}. Keys: '
    + ", ".join(feature.value for feature in FineFeature)
)
OUTPUT_COLUMNS = [COL_APP_KEY, *[feature.value for feature in FineFeature], COL_SCREENSHOTS_SEEN, COL_EVIDENCE, COL_MODEL, COL_ERROR]


def build_user_prompt(listing: Listing) -> str:
    return f"{format_target(listing)}\n\n{REPLY_INSTRUCTION}"


def parse_reply(reply_text: str) -> dict[str, object]:
    """One 0/1 flag per feature, plus the evidence for the present ones as JSON.

    Raises:
        LlmParseError: the reply is not JSON or lacks a true/false for a feature.
    """
    answer = extract_json_object(reply_text)
    flags: dict[str, object] = {}
    evidence: dict[str, dict[str, str]] = {}
    for feature in FineFeature:
        judgement = answer.get(feature.value)
        if not isinstance(judgement, dict) or not isinstance(judgement.get(KEY_PRESENT), bool):
            raise LlmParseError(f"no true/false for {feature.value}")
        flags[feature.value] = int(judgement[KEY_PRESENT])
        if judgement[KEY_PRESENT]:
            evidence[feature.value] = {COL_EVIDENCE: str(judgement.get(COL_EVIDENCE, "")), KEY_SOURCE: str(judgement.get(KEY_SOURCE, ""))}
    return {**flags, COL_EVIDENCE: json.dumps(evidence, ensure_ascii=False)}


def label_listing(listing: Listing, screenshots: tuple[Path, ...], model: str, send: SendChat, cache: ResponseCache) -> dict[str, object]:
    """One output row. A failed call leaves the flags empty and records the error, never a silent 'absent'."""
    request = ChatRequest(model=model, system_prompt=SYSTEM_PROMPT, user_prompt=build_user_prompt(listing), image_paths=screenshots)
    try:
        labels, error = parse_reply(complete(request, send, cache).text), ""
    except (LlmRequestError, LlmTransientError, LlmTruncatedError, LlmParseError) as failure:
        labels, error = {}, str(failure)
    return {COL_APP_KEY: listing.app_key, **labels, COL_SCREENSHOTS_SEEN: len(screenshots), COL_MODEL: model, COL_ERROR: error}


def label_apps(apps: pd.DataFrame, model: str, send: SendChat, cache: ResponseCache,
               website_text_by_app: dict[str, str] | None = None, screenshot_dir: Path | None = None) -> pd.DataFrame:
    listings = to_listings(apps, website_text_by_app)
    screenshots = [tuple(saved_screenshots(listing.app_key, screenshot_dir)) if screenshot_dir else () for listing in listings]
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        rows = list(pool.map(lambda pair: label_listing(pair[0], pair[1], model, send, cache), zip(listings, screenshots, strict=True)))
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apps", type=Path, required=True, help="CSV of listings: app_key, title, description")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--web", type=Path, help="website text CSV (app_key, website_text)")
    parser.add_argument("--screenshots", type=Path, default=SCREENSHOT_DIR, help="directory written by scrapers.screenshots")
    parser.add_argument("--no-screenshots", action="store_true", help="label from text only")
    parser.add_argument("--provider", choices=PROVIDERS, default=DEFAULT_PROVIDER)
    parser.add_argument("--model", help="defaults to the provider's default model")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    meter = TokenMeter(make_sender(args.provider))
    labelled = label_apps(pd.read_csv(args.apps), model, meter, ResponseCache(args.cache_dir), load_website_text(args.web),
                          None if args.no_screenshots else args.screenshots)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(args.out, index=False)
    failed = int((labelled[COL_ERROR] != "").sum())
    with_screenshots = int((labelled[COL_SCREENSHOTS_SEEN] > 0).sum())
    print(f"[fine-features] labelled {len(labelled)} apps ({with_screenshots} with screenshots) -> {args.out} ({failed} failed)")
    print(f"[fine-features] {model}: {meter.summary()}")


if __name__ == "__main__":
    main()
