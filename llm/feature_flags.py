"""Regex feature flags from app listing text, with review mentions as corroboration.

For every app and every feature in ``llm.feature_registry.Feature`` this writes
one row saying whether the listing text (title, description, website) names the
feature. Review mentions are counted but never flag a feature on their own:
reviews say what users talk about ("please add a timer"), not what exists.

The store *category* is deliberately not matched: the Play scraper recorded
"Kids" for nearly every Play app, which used to flag them all as parental
control.

Measured flag rates and a hand-read precision/recall spot check are in
docs/feature_validation.md.

Example:
    python -m llm.feature_flags --apps data/curated/apps_all_clean.csv \
        --reviews data/curated/reviews.csv --out-dir data/curated
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from llm.feature_registry import (
    COL_APP_KEY,
    COL_CONFIDENCE,
    COL_EVIDENCE,
    COL_FEATURE,
    COL_FLAG,
    COL_REVIEW_HITS,
    COL_SIGNALS,
    FEATURES_HEURISTIC_CSV,
    FLAG_ABSENT,
    FLAG_PRESENT,
    HEURISTIC_FEATURES,
    Feature,
)

# Pattern rules (enforced by tests/test_feature_flags.py):
#   * every pattern starts and ends on a word boundary;
#   * matching is case-insensitive, except tokens wrapped in (?-i:...), which
#     are acronyms or proper nouns that are ordinary words in lower case;
#   * no bare everyday words ("add", "i", "break", "tasks", "progress",
#     "levels", "kids"): a pattern must name the feature, not a word that
#     merely co-occurs with it;
#   * non-capturing groups only.
# GAP allows up to three filler words, e.g. "block [all your distracting] apps".
GAP = r"(?:[\w'’-]+\s+){0,3}?"

FEATURE_PATTERNS: dict[Feature, tuple[str, ...]] = {
    Feature.BLOCKING: (
        r"\b(?:apps?|sites?|websites?|web|url|distractions?|porn|social(?:\s+media)?|shorts|reels?|"
        r"notifications?|games?|internet|focus|screen[\s-]*time|(?:news\s?)?feeds?)[\s-]*block(?:er|ers|ing|s)?\b",
        r"\bblock(?:s|ed|ing)?\s+" + GAP + r"(?:apps?|sites?|websites?|urls?|distract\w*|notifications?|"
        r"social\s+media|games?|internet|porn\w*|access|(?:web\s?)?pages?|(?:news\s?)?feeds?)\b",
        r"\b(?:block|allow|deny|black|white)[\s-]?lists?\b",
        r"\block(?:s|ing)?\s+(?:you\s+out|yourself\s+out|" + GAP + r"(?:smart)?(?:phone|device|screen))\b",
        r"\bnuclear\s+option\b",
    ),
    Feature.DISTRACTION_REMOVAL: (
        r"\b(?:hid(?:e|es|ing)|remov(?:e|es|ing)|eradicat\w+|eliminat\w+|stops?|disabl\w+|mut(?:e|es|ing))\s+" + GAP
        + r"(?:distract\w*|news\s?feeds?|feeds?|recommend\w*|suggest\w*|related\s+videos?|comments?|"
        r"animations?|images?|trends?|notifications?|interruptions?|annoying\s+elements?|clutter)\b",
        r"\bdistraction[\s-]free\b",
        r"\b(?:without|no|fewer|less|reduce[sd]?|prevent\w*)\s+" + GAP + r"distractions?\b",
        r"\b(?:reader|reading|theat(?:er|re)|zen|focus(?:ed)?)\s+(?:mode|view)\b",
        r"\bgr[ae]yscale\b",
        r"\b(?:hid(?:e|es|ing)|kills?|remov(?:e|es|ing)|get(?:s|ting)?\s+rid\s+of)\s+" + GAP
        + r"(?:side\s?bars?|labels?|gifs?|most\s+visited|(?:web)?sites?|logo)\b",
        r"\b(?:blank|clean|minimal(?:ist)?|custom)\s+" + GAP + r"new[\s-]tab\b",
        r"\bminimal(?:ist|istic)?\s+(?:design|interface|layout|writing|text\s+editor)\b",
        r"\bcut(?:s|ting)?\s+out\s+" + GAP + r"(?:ads|clutter|distractions?)\b",
        r"\b(?:pause|snooze|batch)\w*\s+" + GAP + r"(?:inbox|e-?mails?|notifications?)\b",
    ),
    Feature.USAGE_LIMITS: (
        r"\b(?:usage|app|time|daily|screen[\s-]*time|launch)\s+limits?\b",
        r"\blimit(?:s|ing)?\s+" + GAP + r"(?:usage|screen[\s-]*time|phone\s+use|time\s+(?:on|spent)|app\s+use)\b",
        r"\bapp\s+(?:timer\s+)?locks?\b",
        r"\block(?:s|ing)?\s+" + GAP + r"apps?\b",
        r"\bdigital\s+detox\b",
    ),
    Feature.TIMER: (
        r"\btimers?\b",
        r"\bcount[\s-]?(?:down|up)s?\b",
        r"\bstopwatch\b",
        r"\btime[\s-]track(?:er|ing)\b",
        r"\b(?:focus|work|study)\s+sessions?\b",
        r"\b(?:real[\s-]time|time)\s+counters?\b",
    ),
    Feature.POMODORO: (
        r"\bpomodoros?\b",
        r"\bpomo\b",
        r"\btomato\s+timer\b",
        r"\b(?:short|long)\s+breaks?\b",
    ),
    Feature.HABIT_TRACKING: (
        r"\bhabits?[\s-]*(?:track\w*|build\w*|form\w*|streaks?|log\w*|journal)\b",
        # Only habit-neutral adjectives may sit between verb and "habits":
        # "build better screen time habits" is a benefit claim, not a tracker.
        r"\b(?:track|build|form|create|develop)(?:s|ing)?\s+"
        r"(?:(?:your|new|good|better|healthy|positive|lasting|daily|great)\s+){0,3}habits\b",
        r"\bstreaks?\b",
        r"\bdaily\s+(?:goals?|check[\s-]?ins?)\b",
        # Bare "daily routine" is omitted: "fits into your daily routine".
        r"\b(?:build|create|plan|track|design)(?:s|ing)?\s+(?:your\s+|a\s+|custom\s+|daily\s+|morning\s+)*routines?\b",
        r"\broutine\s+(?:builder|planner|tracker)\b",
    ),
    Feature.FOCUS_MODE: (
        r"\bfocus[\s-]*modes?\b",
        r"\bfocus\s+sessions?\b",
        r"\bdeep[\s-]*(?:work|focus)\b",
        r"\bdistraction[\s-]*free\b",
        r"\bflow\s+state\b",
        r"\bdo\s+not\s+disturb\b",
        r"\b(?:zen|strict)\s+mode\b",
    ),
    Feature.SCREEN_TIME: (
        r"\bscreen[\s-]*time\b",
        r"\b(?:app|phone|device|screen|internet|web)\s+usage\b",
        r"\busage\s+(?:stats?|statistics|limits?|reports?|history|track(?:er|ing))\b",
        r"\b(?:app|time|daily)\s+limits?\b",
        r"\bdigital\s+well[\s-]?being\b",
        r"\b(?:keeps?\s+track\s+of|track(?:s|ing)?|monitor(?:s|ing)?|record(?:s|ing)?|measur(?:e|es|ing)|count(?:s|ing)?)\s+"
        + GAP + r"(?:time|usage|unlocks|visits|browsing|behaviou?r)\b",
        r"\bhow\s+(?:much|long|often|many\s+times)\s+(?:time\s+)?you(?:['’]ve|\s+have|\s+are)?\s+"
        r"(?:spen[dt]|spending|used?|using|unlock(?:ed)?|check(?:ed)?|pick(?:ed)?)\b",
        r"\btime\s+(?:you(?:['’]ve)?\s+)?spent\s+(?:on|in)\b",
    ),
    Feature.PARENTAL_CONTROL: (
        r"\bparental[\s-]*controls?\b",
        r"\bchild[\s-]*lock\b",
        r"\b(?:kid|child)[\s-]*safe\b",
        r"\bfamily\s+link\b",
        r"\bparents?\s+can\s+(?:monitor|supervise|block|limit|manage|set|control)\b",
        r"\b(?:monitor|supervise|protect|manage|limit)\s+(?:your\s+)?(?:child(?:ren)?|kids?)(?:['’]s?)?\b",
        r"\bapprove\s+downloads?\b",
        r"\bremote(?:ly)?\s+lock\b",
    ),
    Feature.ADHD_SUPPORT: (
        # Bare "ADD" is omitted on purpose: it is the verb "add" in 25% of
        # descriptions, and listings that mean the condition also say "ADHD".
        r"\bADHD(?:ers?)?\b",
        r"\bAuDHD\b",
        r"\battention[\s-]+deficit\b",
        r"\bneuro[\s-]*divergen(?:t|ts|ce|cy)\b",
        r"\bneuro[\s-]*divers(?:e|ity)\b",
        r"\bautis(?:m|tic)\b",
        r"\b(?-i:ASD)\b",
        r"\bexecutive\s+(?:function(?:s|ing)?|dysfunction)\b",
        r"\bdyslexi[ac]\b",
    ),
    Feature.REMINDERS: (
        r"\breminders?\b",
        r"\bremind(?:s|ing)?\s+(?:you|me)\b",
        r"\bnudges?\b",
        r"\bsnooze\b",
        # Bare "alarm" is omitted: it is usually a thing the app silences or part of a name.
        r"\b(?:set|custom|daily|smart)\s+alarms?\b",
        # Bare "notifications" is omitted: it mostly appears as the thing being
        # blocked or in permission boilerplate.
        r"\b(?:get|receive|sends?|daily|gentle|custom|smart)\s+(?:[\w-]+\s+)?notifications?\b",
    ),
    Feature.ANALYTICS: (
        r"\banalytics\b",
        r"\bstat(?:s|istics)\b",
        r"\binsights\b",
        r"\b(?:charts?|graphs?|heat[\s-]?maps?)\b",
        r"\bdashboards?\b",
        r"\btrends\b",
        r"\b(?:daily|weekly|monthly|detailed|usage|progress|activity)\s+reports?\b",
        r"\b(?:track|monitor|visuali[sz]e|view|see|check)(?:s|ing)?\s+(?:your\s+)?progress\b",
        r"\bprogress\s+(?:track\w*|charts?|reports?|graphs?|stat(?:s|istics))\b",
        r"\btime\s+breakdown\b",
    ),
    Feature.GAMIFICATION: (
        r"\bgamif(?:y|ied|ies|ying|ication)\b",
        # "quest to quit ..." is a figure of speech, not a game mechanic.
        r"\bquests?\b(?!\s+(?:to|for)\b)",
        r"\bstreaks?\b",
        r"\bleader[\s-]?boards?\b",
        # Bare "badges"/"achievements" are omitted: notification badges and
        # "celebrate your achievements" are not game mechanics.
        r"\b(?:unlock|earn|collect|win)(?:s|ing)?\s+(?:[\w-]+\s+){0,2}(?:badges|achievements|trophies)\b",
        r"\b(?:achievement\s+badges|gamified\s+achievements)\b",
        r"\blevel(?:s|ing|led|ed)?\s+up\b",
        r"\b(?:earn|collect|gain|win)(?:s|ing)?\s+(?:[\w-]+\s+)?(?:points|coins|xp|gems|stars)\b",
        r"\b(?-i:XP|RPG)\b",
        r"\b\d+\s+points?\b",
        r"\b(?:your|my|addiction|focus|productivity)\s+scores?\b",
    ),
    Feature.REWARDS: (
        r"\brewards?\b",
        r"\bearn(?:s|ing)?\s+(?:[\w-]+\s+)?(?:coins|points|gems|credits)\b",
        r"\bunlock(?:s|ing)?\s+(?:new\s+)?(?:trees|plants|themes|characters|items|achievements|species|pets)\b",
        r"\bvirtual\s+(?:pets?|trees?|gardens?|plants?|forests?|homes?)\b",
        r"\b(?:plant|grow|breed|raise|hatch|collect)(?:s|ing)?\s+" + GAP
        + r"(?:trees?|plants?|fish|pets?|cats?|animals?|seeds?|forests?|gardens?)\b",
        r"\b(?:trees?|plants?|pets?|fish)\s+(?:will\s+)?(?:die|dies|wither|withers)\b",
    ),
    Feature.CALENDAR_INTEGRATION: (
        r"\b(?:google|apple|outlook|exchange|system|device|phone)\s+calendars?\b",
        r"\biCal(?:endar)?\b",
        r"\b(?-i:Outlook)\b",
        r"\bcalendars?\s+(?:app\s+)?(?:integrations?|sync\w*|import|subscriptions?)\b",
        r"\b(?:sync|integrat|connect|import|link)\w*\s+" + GAP + r"calendars?\b",
    ),
    Feature.TODO_INTEGRATION: (
        # "to do" with a space is only accepted before "list": "what to do",
        # "things to do" are not task lists.
        r"\bto-?dos?\b",
        r"\bto[\s-]do\s+lists?\b",
        r"\btask\s+(?:lists?|manage\w*|track\w*|planner)\b",
        r"\b(?:manage|organi[sz]e|track|add|create|prioriti[sz]e|plan)(?:s|ing)?\s+(?:your\s+)?(?:daily\s+)?tasks\b",
        r"\bchecklists?\b",
        r"\b(?:todoist|ticktick|trello|asana|google\s+tasks|microsoft\s+to\s+do)\b",
        r"\b(?-i:Notion)\b",
    ),
    Feature.BROWSER_EXTENSION: (
        r"\b(?:chrome|firefox|safari|edge|browser)\s+(?:extension|add[\s-]?on|plug[\s-]?in)s?\b",
        r"\bextensions?\s+for\s+(?:chrome|firefox|safari|edge|your\s+browser)\b",
        r"\b(?:this|the|our)\s+extension\b",
    ),
    Feature.WEB_FILTERING: (
        r"\b(?:content|web|website|site|url|porn\w*|gambling|adult|keyword|internet)\s+filter(?:s|ing)?\b",
        r"\bfilter(?:s|ing)?\s+" + GAP + r"(?:websites?|content|adult|porn\w*|urls?)\b",
        r"\bsafe\s?search\b",
        r"\bporn\s+block(?:er|ing)\b",
        r"\bblock(?:s|ing)?\s+" + GAP + r"(?:adult|porn\w*|explicit|gambling)\b",
    ),
    Feature.WHITELIST_BLACKLIST: (
        r"\b(?:allow|deny|block|white|black)[\s-]?list(?:s|ed|ing)?\b",
    ),
    Feature.SCHEDULING: (
        r"\bschedul(?:e|es|ed|ing)\s+" + GAP
        + r"(?:block\w*|sessions?|focus|limits?|locks?|downtime|breaks?|reminders?|tasks?|routines?)\b",
        r"\b(?:block(?:ing)?|lock|focus|session|limit)s?\s+schedul(?:e|es|ing|er)\b",
        r"\b(?:custom|daily|weekly|recurring|flexible)\s+schedules?\b",
        r"\b(?:set|create)(?:s|ing)?\s+(?:a\s+|your\s+|up\s+)?schedules?\b",
        r"\bon\s+a\s+schedule\b",
        r"\bschedule\s+(?:planner|mode|maker|builder)\b",
        r"\b(?:usage|work|study|sleep|school|class)\s+schedules?\b",
        r"\btimetables?\b",
        r"\bbedtime\s+(?:mode|schedule|lock)\b",
        r"\bdowntime\b",
        r"\bcurfew\b",
    ),
    Feature.CROSS_DEVICE_SYNC: (
        r"\bsync\w*\s+(?:[\w'’-]+\s+){0,4}?(?:across|between|with)\s+" + GAP
        + r"(?:devices?|platforms?|phones?|computers?|desktop|browsers?|iphone|ipad|mac|android)\b",
        r"\bsync\w*\s+(?:your\s+)?(?:data|progress|settings)\b",
        r"\bcross[\s-]?(?:device|platform)\b",
        r"\bmulti[\s-]?(?:device|platform)\b",
        r"\b(?:cloud|icloud|device)\s+(?:sync\w*|backup)\b",
        r"\bacross\s+(?:all\s+)?(?:of\s+)?(?:your\s+)?devices\b",
    ),
    Feature.GOAL_SETTING: (
        r"\b(?:set|define|choose|reach|achiev|meet|hit)(?:e|es|s|ting|ing)?\s+" + GAP + r"goals?\b",
        r"\b(?:daily|weekly|word|time|usage|personal|focus|study)\s+goals?\b",
        r"\byour\s+goals\b",
        r"\b(?:usage|time)\s+alerts?\b",
        r"\b(?:alert|notif(?:y|ies)|warn|nudge)(?:s|ed)?\s+(?:you\s+)?(?:when|if|once)\b",
    ),
    Feature.MOTIVATIONAL_PROMPTS: (
        r"\b(?:motivat\w+|inspir\w+)\s+(?:quotes?|pictures?|images?|messages?|words|reminders?)\b",
        r"\bquotes\b",
        r"\breplac(?:e|es|ing)\s+" + GAP + r"(?:news\s?feeds?|feeds?|new[\s-]tab)\b",
        r"\bredirect(?:s|ed|ing)?\s+(?:you|to)\b",
        r"\bget\s+back\s+to\s+(?:work|whatever)\b",
        r"\bmessage\s+reminding\b",
    ),
    Feature.SOCIAL_COMPARISON: (
        r"\bcompar(?:e|es|ing)\s+" + GAP + r"(?:with|to|against)\s+" + GAP + r"(?:friends|others|users)\b",
        r"\b(?:compet(?:e|es|ing|ition)|challeng(?:e|es|ing))\s+" + GAP + r"(?:friends|others|family|users|classmates)\b",
        r"\b(?:leader|score)[\s-]?boards?\b",
        r"\byou\s+rank\b",
        r"\brankings?\b",
    ),
    Feature.PENALTIES: (
        r"\bpunish\w*\b",
        r"\bpenalt(?:y|ies)\b",
        r"\b(?:annoying|non-?stop)\s+(?:alerts?|notifications?|sounds?)\b",
        r"\bnotifications\s+non-?stop\b",
        r"\bsham(?:e|es|ing)\b",
        r"\b(?:lose|lost|losing)\s+" + GAP + r"money\b",
    ),
    Feature.FOCUS_MUSIC_NOISE: (
        r"\bfocus\s+(?:music|sounds?)\b",
        r"\b(?:background|ambient|nature|relaxing|calming|rain)\s+(?:sounds?|noise|music)\b",
        r"\b(?:white|brown|pink)\s+noise\b",
        r"\bsoundscapes?\b",
        r"\blo[\s-]?fi\b",
        r"\bbinaural\s+beats?\b",
    ),
}


def compile_feature_pattern(patterns: tuple[str, ...]) -> re.Pattern[str]:
    """One alternation per feature, so each text is scanned once per feature."""
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.IGNORECASE)


COMPILED_PATTERNS: dict[Feature, re.Pattern[str]] = {
    feature: compile_feature_pattern(patterns) for feature, patterns in FEATURE_PATTERNS.items()
}

# The store an app was scraped from is structural, reliable metadata (unlike
# the category field), so a Chrome Web Store listing is a browser extension.
STORE_CHROME_WEB_STORE = "chromews"
STORE_IMPLIED_FEATURES: dict[str, frozenset[Feature]] = {
    STORE_CHROME_WEB_STORE: frozenset({Feature.BROWSER_EXTENSION}),
}

SIGNAL_TITLE = "title"
SIGNAL_DESCRIPTION = "description"
SIGNAL_WEBSITE = "website"
SIGNAL_STORE = "store"
LISTING_TEXT_SIGNALS: tuple[str, ...] = (SIGNAL_TITLE, SIGNAL_DESCRIPTION, SIGNAL_WEBSITE)
SIGNAL_SEPARATOR = ","

COL_STORE = "store"
COL_TITLE = "title"
COL_DESCRIPTION = "description"
COL_WEBSITE_TEXT = "website_text"
COL_REVIEW_ID = "review_id"
COL_REVIEW_BODY = "body"
COL_REVIEW_TEXT = "review_text"

# Confidence is an ordinal evidence score, not a calibrated probability.
CONFIDENCE_ABSENT = 0.0
CONFIDENCE_SINGLE_SOURCE = 0.6
CONFIDENCE_MULTI_SOURCE = 0.8
CONFIDENCE_REVIEW_BONUS = 0.1
MIN_REVIEW_HITS_FOR_BONUS = 5

EVIDENCE_CONTEXT_CHARS = 60
ALL_FEATURES_CHOICE = "all"

OUTPUT_COLUMNS: tuple[str, ...] = (
    COL_APP_KEY,
    COL_FEATURE,
    COL_FLAG,
    COL_CONFIDENCE,
    COL_SIGNALS,
    COL_REVIEW_HITS,
    COL_EVIDENCE,
)


@dataclass(frozen=True)
class ListingEvidence:
    """Where a feature was found in one app's listing."""

    signals: tuple[str, ...]
    snippet: str


def find_match_snippet(text: str, pattern: re.Pattern[str]) -> str | None:
    """Return the match with some surrounding context, or None if no match."""
    if not text:
        return None
    match = pattern.search(text)
    if match is None:
        return None
    start = max(match.start() - EVIDENCE_CONTEXT_CHARS, 0)
    end = min(match.end() + EVIDENCE_CONTEXT_CHARS, len(text))
    return " ".join(text[start:end].split())


def find_listing_evidence(listing_texts: dict[str, str], store: str, feature: Feature) -> ListingEvidence:
    """Collect every listing source that names the feature."""
    pattern = COMPILED_PATTERNS[feature]
    signals: list[str] = []
    snippets: list[str] = []
    for signal in LISTING_TEXT_SIGNALS:
        snippet = find_match_snippet(listing_texts.get(signal, ""), pattern)
        if snippet is None:
            continue
        signals.append(signal)
        snippets.append(snippet)
    if feature in STORE_IMPLIED_FEATURES.get(store.strip().lower(), frozenset()):
        signals.append(SIGNAL_STORE)
    return ListingEvidence(signals=tuple(signals), snippet=snippets[0] if snippets else "")


def score_confidence(signals: tuple[str, ...], review_hits: int) -> float:
    """Ordinal evidence score: more independent sources, more confidence."""
    if not signals:
        return CONFIDENCE_ABSENT
    base = CONFIDENCE_MULTI_SOURCE if len(signals) > 1 else CONFIDENCE_SINGLE_SOURCE
    if review_hits >= MIN_REVIEW_HITS_FOR_BONUS:
        return round(base + CONFIDENCE_REVIEW_BONUS, 2)
    return base


def has_listing_text(listing_texts: dict[str, str]) -> bool:
    return any(text.strip() for text in listing_texts.values())


def build_feature_row(
    app_key: str,
    listing_texts: dict[str, str],
    store: str,
    feature: Feature,
    review_hits: int,
) -> dict[str, object]:
    """One output row. Flag is None (unknown) when the app has no listing text:
    with nothing to read we cannot say the feature is absent."""
    evidence = find_listing_evidence(listing_texts, store, feature)
    is_evaluable = has_listing_text(listing_texts) or bool(evidence.signals)
    if not is_evaluable:
        flag, confidence = None, None
    elif evidence.signals:
        flag, confidence = FLAG_PRESENT, score_confidence(evidence.signals, review_hits)
    else:
        flag, confidence = FLAG_ABSENT, CONFIDENCE_ABSENT
    return {
        COL_APP_KEY: app_key,
        COL_FEATURE: feature.value,
        COL_FLAG: flag,
        COL_CONFIDENCE: confidence,
        COL_SIGNALS: SIGNAL_SEPARATOR.join(evidence.signals),
        COL_REVIEW_HITS: review_hits,
        COL_EVIDENCE: evidence.snippet,
    }


def select_listing_columns(apps: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns used as evidence; category and developer are
    dropped here so they can never be matched."""
    required = {COL_APP_KEY, COL_TITLE}
    if not required.issubset(apps.columns):
        raise SystemExit(f"apps table must include columns: {sorted(required)}")
    apps = apps.copy()
    for column in (COL_STORE, COL_DESCRIPTION):
        if column not in apps.columns:
            apps[column] = ""
    return apps[[COL_APP_KEY, COL_STORE, COL_TITLE, COL_DESCRIPTION]].fillna("")


def load_apps(apps_csv: Path) -> pd.DataFrame:
    return select_listing_columns(pd.read_csv(apps_csv, dtype=str))


def load_website_text(web_csv: Path | None) -> pd.DataFrame:
    """Website text per app; empty when the file was not scraped."""
    empty = pd.DataFrame({COL_APP_KEY: [], COL_WEBSITE_TEXT: []}, dtype=str)
    if web_csv is None or not web_csv.exists():
        return empty
    web = pd.read_csv(web_csv, dtype=str)
    if not {COL_APP_KEY, COL_WEBSITE_TEXT}.issubset(web.columns):
        raise SystemExit(f"{web_csv} must contain {COL_APP_KEY} and {COL_WEBSITE_TEXT}")
    web = web[[COL_APP_KEY, COL_WEBSITE_TEXT]].fillna("")
    return web.groupby(COL_APP_KEY, as_index=False)[COL_WEBSITE_TEXT].agg(" ".join)


def load_reviews(reviews_csv: Path | None) -> pd.DataFrame:
    """Distinct reviews per app. The committed reviews file repeats rows, and
    counting repeats would inflate review hits."""
    empty = pd.DataFrame({COL_APP_KEY: [], COL_REVIEW_TEXT: []}, dtype=str)
    if reviews_csv is None or not reviews_csv.exists():
        return empty
    available = pd.read_csv(reviews_csv, nrows=0).columns
    wanted = [c for c in (COL_APP_KEY, COL_REVIEW_ID, COL_TITLE, COL_REVIEW_BODY) if c in available]
    if COL_APP_KEY not in wanted:
        raise SystemExit(f"{reviews_csv} must contain {COL_APP_KEY}")
    reviews = pd.read_csv(reviews_csv, usecols=wanted, dtype=str).dropna(subset=[COL_APP_KEY]).fillna("")
    text_columns = [c for c in (COL_TITLE, COL_REVIEW_BODY) if c in reviews.columns]
    reviews[COL_REVIEW_TEXT] = reviews[text_columns].agg(" ".join, axis=1).str.strip()
    identity = [COL_APP_KEY, COL_REVIEW_ID] if COL_REVIEW_ID in reviews.columns else [COL_APP_KEY, COL_REVIEW_TEXT]
    return reviews.drop_duplicates(identity)[[COL_APP_KEY, COL_REVIEW_TEXT]]


def count_review_hits(reviews: pd.DataFrame, feature: Feature) -> dict[str, int]:
    """Number of distinct reviews per app that mention the feature."""
    if reviews.empty:
        return {}
    mentions = reviews[COL_REVIEW_TEXT].str.contains(COMPILED_PATTERNS[feature])
    return mentions.groupby(reviews[COL_APP_KEY]).sum().astype(int).to_dict()


def detect_features(
    apps: pd.DataFrame,
    website_text: pd.DataFrame,
    reviews: pd.DataFrame,
    features: tuple[Feature, ...],
) -> pd.DataFrame:
    """Long table with one row per (app, feature)."""
    listings = apps.merge(website_text, on=COL_APP_KEY, how="left").fillna("")
    rows: list[dict[str, object]] = []
    for feature in features:
        review_hits = count_review_hits(reviews, feature)
        for listing in listings.itertuples(index=False):
            listing_texts = {
                SIGNAL_TITLE: listing.title,
                SIGNAL_DESCRIPTION: listing.description,
                SIGNAL_WEBSITE: listing.website_text,
            }
            rows.append(
                build_feature_row(
                    listing.app_key, listing_texts, listing.store, feature, review_hits.get(listing.app_key, 0)
                )
            )
    table = pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))
    # Nullable integer keeps "unknown" as an empty cell instead of 0 or 1.0.
    table[COL_FLAG] = table[COL_FLAG].astype("Int64")
    return table


def parse_feature_choice(choice: str) -> tuple[Feature, ...]:
    if choice == ALL_FEATURES_CHOICE:
        return tuple(Feature)
    if choice not in HEURISTIC_FEATURES:
        raise SystemExit(f"Unknown feature '{choice}'. Valid: {ALL_FEATURES_CHOICE}, {', '.join(HEURISTIC_FEATURES)}")
    return (Feature(choice),)


def print_flag_rates(table: pd.DataFrame) -> None:
    rates = table.groupby(COL_FEATURE, sort=False)[COL_FLAG].agg(["sum", "count"])
    for feature, row in rates.iterrows():
        share = row["sum"] / row["count"] if row["count"] else float("nan")
        print(f"[features] {feature:<22} {int(row['sum']):>4}/{int(row['count']):<4} apps flagged ({share:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regex feature flags from app listings (+ review mention counts).")
    parser.add_argument("--feature", default=ALL_FEATURES_CHOICE, help="One feature name, or 'all'.")
    parser.add_argument("--apps", required=True, type=Path, help="Apps CSV with app_key, title, description.")
    parser.add_argument("--web", default=None, type=Path, help="Optional website text CSV.")
    parser.add_argument("--reviews", default=None, type=Path, help="Optional reviews CSV (adds review_hits).")
    parser.add_argument("--out-dir", default=None, type=Path, help=f"Directory for {FEATURES_HEURISTIC_CSV}.")
    parser.add_argument("--out", default=None, type=Path, help="Explicit output CSV path (overrides --out-dir).")
    args = parser.parse_args()

    if args.out is None and args.out_dir is None:
        raise SystemExit("Pass --out-dir or --out")
    out_csv = args.out or args.out_dir / FEATURES_HEURISTIC_CSV

    table = detect_features(
        load_apps(args.apps),
        load_website_text(args.web),
        load_reviews(args.reviews),
        parse_feature_choice(args.feature),
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    print_flag_rates(table)
    print(f"[features] wrote {len(table)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
