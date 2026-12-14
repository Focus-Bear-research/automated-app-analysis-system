import re

import pandas as pd
import pytest

from llm import feature_flags as ff
from llm.feature_registry import HEURISTIC_FEATURES, Feature

NO_WEBSITES = ff.load_website_text(None)
NO_REVIEWS = ff.load_reviews(None)

# Everyday words that used to trigger a feature on their own.
AMBIGUOUS_WORDS = [
    "i", "a", "add", "break", "tasks", "lists", "progress", "reports", "levels", "points", "kids",
    "unlock", "schedule", "habits", "routine", "notifications", "extension", "calendar", "sync",
    "badges", "achievements", "concentrate", "outlook", "notion", "block", "limit",
]


def matches(feature: Feature, text: str) -> bool:
    return ff.COMPILED_PATTERNS[feature].search(text) is not None


def detect(apps: list[dict], reviews: pd.DataFrame = NO_REVIEWS) -> pd.DataFrame:
    table = ff.detect_features(pd.DataFrame(apps), NO_WEBSITES, reviews, tuple(Feature))
    return table.set_index(["app_key", "feature"])


def test_every_registry_feature_has_patterns():
    assert {feature.value for feature in ff.FEATURE_PATTERNS} == set(HEURISTIC_FEATURES)


@pytest.mark.parametrize("feature", list(Feature))
def test_patterns_are_word_bounded_and_non_capturing(feature):
    for pattern in ff.FEATURE_PATTERNS[feature]:
        assert pattern.startswith(r"\b"), pattern
        assert re.search(r"\\b(\(\?!.*\))?$", pattern), pattern
        assert re.compile(pattern).groups == 0, pattern


@pytest.mark.parametrize("feature", list(Feature))
@pytest.mark.parametrize("word", AMBIGUOUS_WORDS)
def test_no_feature_fires_on_a_bare_everyday_word(feature, word):
    assert not matches(feature, f"You can {word} here"), (feature, word)


@pytest.mark.parametrize(
    ("feature", "text"),
    [
        (Feature.ADHD_SUPPORT, "Tap + to add tasks. ADD sessions anytime."),
        (Feature.ADHD_SUPPORT, "asd qwerty keyboard"),
        (Feature.CALENDAR_INTEGRATION, "I love it and I use it daily"),
        (Feature.CALENDAR_INTEGRATION, "keep a positive outlook"),
        (Feature.CALENDAR_INTEGRATION, "see your streaks in a calendar view"),
        (Feature.PARENTAL_CONTROL, "Great for adults and kids"),
        (Feature.TODO_INTEGRATION, "nothing to do today; a list of tasks you must do"),
        (Feature.TIMER, "take a break"),
        (Feature.ANALYTICS, "make progress and report bugs"),
        (Feature.GAMIFICATION, "three difficulty levels; mute notification badges; your quest to quit"),
        (Feature.REWARDS, "unlock premium; a rewarding experience"),
        (Feature.BLOCKING, "time blocking and building blocks for your calendar"),
        (Feature.HABIT_TRACKING, "fits into your daily routine and builds better screen time habits"),
        (Feature.SCHEDULING, "fits your busy schedule"),
        (Feature.CROSS_DEVICE_SYNC, "sync with Google Calendar"),
        (Feature.REMINDERS, "block notifications from other apps"),
        (Feature.FOCUS_MODE, "improve your concentration"),
        (Feature.REMINDERS, "silences rings, calls, alarms and other noise"),
        (Feature.SOCIAL_COMPARISON, "please share with your friends; ranked by productivity level"),
        (Feature.MOTIVATIONAL_PROMPTS, "a quote from our users: best app ever"),
        (Feature.GOAL_SETTING, "our goal is to help you focus"),
        (Feature.PENALTIES, "pay for a subscription"),
    ],
)
def test_known_false_positives_do_not_match(feature, text):
    assert not matches(feature, text)


@pytest.mark.parametrize(
    ("feature", "text"),
    [
        (Feature.BLOCKING, "Block distracting apps and websites"),
        (Feature.BLOCKING, "a powerful screen time blocker"),
        (Feature.TIMER, "a countdown timer"),
        (Feature.POMODORO, "Pomodoro technique with short breaks"),
        (Feature.HABIT_TRACKING, "Habit tracker: build good habits and keep your streak"),
        (Feature.FOCUS_MODE, "Start a deep work session in Focus Mode"),
        (Feature.SCREEN_TIME, "See your screen time and app usage"),
        (Feature.PARENTAL_CONTROL, "Parental controls let you monitor your child's phone"),
        (Feature.ADHD_SUPPORT, "Designed for ADHDers and neurodivergent brains"),
        (Feature.ADHD_SUPPORT, "support for ASD"),
        (Feature.REMINDERS, "Smart reminders remind you to stretch"),
        (Feature.ANALYTICS, "Weekly reports and statistics"),
        (Feature.GAMIFICATION, "Level up, earn XP and climb the leaderboard"),
        (Feature.REWARDS, "Earn coins and unlock new trees"),
        (Feature.CALENDAR_INTEGRATION, "Syncs with your Google Calendar and Outlook"),
        (Feature.TODO_INTEGRATION, "A simple to-do list with Todoist import"),
        (Feature.BROWSER_EXTENSION, "Also available as a Chrome extension"),
        (Feature.WEB_FILTERING, "Content filtering blocks adult sites"),
        (Feature.WHITELIST_BLACKLIST, "Whitelist mode and custom blocklists"),
        (Feature.SCHEDULING, "Set a schedule to block apps at bedtime"),
        (Feature.CROSS_DEVICE_SYNC, "Sync across all your devices"),
        (Feature.FOCUS_MUSIC_NOISE, "White noise and lo-fi soundscapes"),
        (Feature.BLOCKING, "Facebook feed blocking; lock the screen of the smartphone"),
        (Feature.DISTRACTION_REMOVAL, "This extension hides the right sidebar"),
        (Feature.DISTRACTION_REMOVAL, "A clean custom new tab page"),
        (Feature.SCREEN_TIME, "keeps track of how much time you've spent on various sites"),
        (Feature.TIMER, "a real-time counter showing your age"),
        (Feature.GAMIFICATION, "30 minutes without your phone give you 1 point"),
        (Feature.REWARDS, "collect cats in a cozy virtual home"),
        (Feature.GOAL_SETTING, "Set goals for your digital life and get usage alerts"),
        (Feature.MOTIVATIONAL_PROMPTS, "replaces your news feed with an inspiring quote"),
        (Feature.MOTIVATIONAL_PROMPTS, "you will be redirected to a productive site"),
        (Feature.SOCIAL_COMPARISON, "compare your stats with friends and see where you rank"),
        (Feature.PENALTIES, "Punish yourself for wasting time; more exit penalty options"),
    ],
)
def test_explicit_feature_mentions_match(feature, text):
    assert matches(feature, text)


def test_store_category_is_never_used_as_evidence():
    apps = [{"app_key": "play:x", "store": "playstore", "title": "Notes", "description": "Take notes.", "category": "Kids"}]
    table = ff.detect_features(ff.select_listing_columns(pd.DataFrame(apps)), NO_WEBSITES, NO_REVIEWS, (Feature.PARENTAL_CONTROL,))
    assert table["flag"].tolist() == [0]


def test_description_alone_flags_a_feature_without_any_reviews():
    table = detect([{"app_key": "ios:1", "store": "appstore", "title": "Calm", "description": "Includes a pomodoro timer."}])
    row = table.loc[("ios:1", "pomodoro")]
    assert row["flag"] == 1
    assert row["review_hits"] == 0
    assert row["confidence"] == ff.CONFIDENCE_SINGLE_SOURCE
    assert "pomodoro" in row["evidence"]


def test_app_without_listing_text_is_unknown_not_absent():
    table = detect([{"app_key": "ios:2", "store": "appstore", "title": "", "description": ""}])
    assert table["flag"].isna().all()
    assert table["confidence"].isna().all()


def test_chrome_web_store_listing_is_a_browser_extension():
    table = detect([{"app_key": "cws:a", "store": "chromews", "title": "Tabs", "description": "Manage tabs."}])
    assert table.loc[("cws:a", "browser_extension"), "flag"] == 1
    assert table.loc[("cws:a", "browser_extension"), "signals"] == ff.SIGNAL_STORE


def test_reviews_never_flag_alone_but_raise_confidence():
    apps = [
        {"app_key": "play:a", "store": "playstore", "title": "A", "description": "A pomodoro app."},
        {"app_key": "play:b", "store": "playstore", "title": "B", "description": "A notes app."},
    ]
    reviews = pd.DataFrame(
        [
            {"app_key": key, "review_text": "love the pomodoro"}
            for key in ("play:a", "play:b")
            for _ in range(ff.MIN_REVIEW_HITS_FOR_BONUS)
        ]
    )
    table = detect(apps, reviews)
    assert table.loc[("play:a", "pomodoro"), "review_hits"] == ff.MIN_REVIEW_HITS_FOR_BONUS
    assert table.loc[("play:a", "pomodoro"), "confidence"] == pytest.approx(
        ff.CONFIDENCE_SINGLE_SOURCE + ff.CONFIDENCE_REVIEW_BONUS
    )
    assert table.loc[("play:b", "pomodoro"), "flag"] == 0
    assert table.loc[("play:b", "pomodoro"), "review_hits"] == ff.MIN_REVIEW_HITS_FOR_BONUS


def test_load_reviews_counts_each_review_once(tmp_path):
    path = tmp_path / "reviews.csv"
    rows = [{"app_key": "play:a", "review_id": "r1", "title": "4.2.0", "body": "nice timer"}] * 6
    pd.DataFrame(rows).to_csv(path, index=False)
    reviews = ff.load_reviews(path)
    assert len(reviews) == 1
    assert ff.count_review_hits(reviews, Feature.TIMER) == {"play:a": 1}
