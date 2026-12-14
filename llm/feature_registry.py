"""Single registry of feature names, file names and column names.

Every module that produces or consumes feature data (regex flags, LLM
extraction, the feature matrix, validation) imports from here, so a feature
can only exist if it is declared in this file. The previous approach of
globbing ``features_*.csv`` turned any stray file into a "feature".
"""
from __future__ import annotations

from enum import StrEnum


class Feature(StrEnum):
    """Product features detected by regex (and, optionally, by the LLM)."""

    BLOCKING = "blocking"
    TIMER = "timer"
    POMODORO = "pomodoro"
    HABIT_TRACKING = "habit_tracking"
    FOCUS_MODE = "focus_mode"
    SCREEN_TIME = "screen_time"
    PARENTAL_CONTROL = "parental_control"
    ADHD_SUPPORT = "adhd_support"
    REMINDERS = "reminders"
    ANALYTICS = "analytics"
    GAMIFICATION = "gamification"
    REWARDS = "rewards"
    CALENDAR_INTEGRATION = "calendar_integration"
    TODO_INTEGRATION = "todo_integration"
    BROWSER_EXTENSION = "browser_extension"
    WEB_FILTERING = "web_filtering"
    WHITELIST_BLACKLIST = "whitelist_blacklist"
    SCHEDULING = "scheduling"
    CROSS_DEVICE_SYNC = "cross_device_sync"
    FOCUS_MUSIC_NOISE = "focus_music_noise"
    # Lyngs et al. count hiding or stripping out distracting parts of an app or
    # site ("feature minimisation") and usage caps as block/removal, alongside
    # outright blocking.
    DISTRACTION_REMOVAL = "distraction_removal"
    USAGE_LIMITS = "usage_limits"
    # Lyngs' goal-advancement and reward/punishment clusters include mechanisms
    # the product-feature list above has no word for: stating a goal, being
    # prompted back towards it, being compared with other people, and being
    # penalised for slipping.
    GOAL_SETTING = "goal_setting"
    MOTIVATIONAL_PROMPTS = "motivational_prompts"
    SOCIAL_COMPARISON = "social_comparison"
    PENALTIES = "penalties"


class LyngsCluster(StrEnum):
    """The four feature clusters of Lyngs et al. (2019), CHI '19."""

    BLOCK_REMOVAL = "block_removal"
    SELF_TRACKING = "self_tracking"
    GOAL_ADVANCEMENT = "goal_advancement"
    REWARD_PUNISHMENT = "reward_punishment"


HEURISTIC_FEATURES: tuple[str, ...] = tuple(feature.value for feature in Feature)
LYNGS_CLUSTERS: tuple[str, ...] = tuple(cluster.value for cluster in LyngsCluster)
ALL_FEATURES: tuple[str, ...] = HEURISTIC_FEATURES + LYNGS_CLUSTERS

# Which regex features count as evidence for each Lyngs cluster. Set from the
# cluster definitions in the paper and tuned only on the development half of
# the study's apps; docs/lyngs_comparison.md reports the untouched half.
HEURISTIC_TO_LYNGS: dict[LyngsCluster, tuple[Feature, ...]] = {
    LyngsCluster.BLOCK_REMOVAL: (
        Feature.BLOCKING,
        Feature.WEB_FILTERING,
        Feature.WHITELIST_BLACKLIST,
        Feature.DISTRACTION_REMOVAL,
        Feature.USAGE_LIMITS,
    ),
    LyngsCluster.SELF_TRACKING: (
        Feature.SCREEN_TIME,
        Feature.ANALYTICS,
        Feature.TIMER,
        Feature.POMODORO,
    ),
    LyngsCluster.GOAL_ADVANCEMENT: (
        Feature.REMINDERS,
        Feature.TODO_INTEGRATION,
        Feature.GOAL_SETTING,
        Feature.MOTIVATIONAL_PROMPTS,
    ),
    LyngsCluster.REWARD_PUNISHMENT: (
        Feature.GAMIFICATION,
        Feature.REWARDS,
        Feature.SOCIAL_COMPARISON,
        Feature.PENALTIES,
    ),
}


class FlagSource(StrEnum):
    """Which method produced a row of the combined long table."""

    HEURISTIC = "heuristic"
    LLM = "llm"
    HEURISTIC_DERIVED = "heuristic_derived"
    LYNGS_CODER = "lyngs_coder"


class LlmStatus(StrEnum):
    """Outcome of one (app, feature) LLM judgement.

    Only PRESENT and ABSENT are judgements. Everything else means "we do not
    know" and must never be read as "feature absent".
    """

    PRESENT = "present"
    ABSENT = "absent"
    UNVERIFIED = "unverified"
    ERROR = "error"


LLM_JUDGEMENT_STATUSES: frozenset[str] = frozenset({LlmStatus.PRESENT, LlmStatus.ABSENT})

FLAG_PRESENT = 1
FLAG_ABSENT = 0

# File names (all relative to the curated data directory).
FEATURES_HEURISTIC_CSV = "features_heuristic.csv"
FEATURES_LLM_CSV = "features_llm.csv"
FEATURES_LYNGS_CODER_CSV = "features_lyngs_coder.csv"
FEATURES_LONG_CSV = "features_long.csv"
FEATURES_MATRIX_FLAGS_CSV = "features_matrix_flags.csv"
FEATURES_MATRIX_CONFIDENCE_CSV = "features_matrix_confidence.csv"
FEATURES_MATRIX_REVIEW_HITS_CSV = "features_matrix_review_hits.csv"
FEATURES_BUNDLE_CSV = "features_bundle.csv"

# Column names shared across the feature tables.
COL_APP_KEY = "app_key"
COL_FEATURE = "feature"
COL_FLAG = "flag"
COL_CONFIDENCE = "confidence"
COL_REVIEW_HITS = "review_hits"
COL_SIGNALS = "signals"
COL_EVIDENCE = "evidence"
COL_SOURCE = "source"

COL_LLM_STATUS = "llm_status"
COL_LLM_FLAG = "llm_flag"
COL_LLM_CONFIDENCE = "llm_confidence"
COL_LLM_EVIDENCE = "llm_evidence"
COL_LLM_MODEL = "llm_model"
COL_LLM_ERROR = "llm_error"
