"""What do reviews say about the statistics, charts and insights apps show?

    python -m etl.stats_review_themes

Takes every review that mentions stats, charts, insights, trends or usage
reports, in apps of every type except those judged not relevant, and codes
each one's stance on the app's statistics and the themes it raises
(etl/review_topic_coding.py). Written to inform a redesign of Focus Bear's
stats; the codes are a single model pass with no human check.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from etl.review_topic_coding import (
    COL_APP_KEY,
    COL_BODY,
    COL_RATING,
    COL_STANCE,
    ReviewTopic,
    build_system_prompt,
    code_reviews,
    write_outputs,
)
from llm.app_taxonomy import COL_APP_TYPE, AppType
from llm.llm_client import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_BY_PROVIDER,
    DEFAULT_PROVIDER,
    PROVIDERS,
    ResponseCache,
    TokenMeter,
    make_sender,
)

CURATED_DIR = Path("data/curated")
REVIEWS_CSV = CURATED_DIR / "reviews.csv.gz"
APP_TAXONOMY_CSV = CURATED_DIR / "app_taxonomy.csv"
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
CODED_CSV = CURATED_DIR / "stats_review_themes.csv"
SUMMARY_CSV = Path("data/dashboard/stats_review_themes_summary.csv")
COL_TITLE = "title"
# "report" and "history" alone mostly mean bug reports and browsing history, so they only count with a usage word.
STATS_WORDS = re.compile(
    r"\b(?:stats|statistics|analytics|insights?|charts?|graphs?|dashboard|weekly (?:summary|review|report)"
    r"|(?:usage|screen ?time|progress|daily|weekly|monthly) (?:report|data|chart|graph|history|tracking)|heat ?map|trends?)\b",
    re.IGNORECASE,
)

THEMES: dict[str, str] = {
    "praise_motivating": "seeing their progress, streaks, totals or time saved motivates them or keeps them going",
    "praise_awareness": "the numbers were eye-opening: made them realise how much they use their phone or where their time goes",
    "praise_clear_design": "the charts or stats are clear, beautiful or easy to read",
    "wants_more_detail": "wants finer breakdowns: per app, per session, per hour or day, per task or category, longer history",
    "wants_trends_or_goals": "wants trends over time, week-on-week comparison, or progress shown against their own goals",
    "wants_focus_or_habit_stats": "wants stats on focus sessions, pomodoros, habits or routines completed (calendar, heatmap, completion rate)",
    "wants_export_or_share": "wants to export, back up or share their data or charts",
    "wants_summary_or_widget": "wants a weekly or daily summary, a widget or a notification with their stats",
    "wants_cross_device": "wants stats combined across devices (phone, computer, tablet)",
    "missing_stats": "the app has no stats, or too few, and they want them",
    "inaccurate": "numbers are wrong: inflated, missing time, counts background use, doesn't match the phone's own screen time",
    "data_lost_or_reset": "history disappeared, reset, or didn't carry over to a new phone or after an update",
    "confusing_or_cluttered": "the stats are hard to find, confusing, cluttered or need too many taps",
    "paywalled": "stats or history are locked behind a subscription, or the free version shows too little",
    "demotivating_or_guilt": "seeing the numbers makes them feel bad, guilty, judged or anxious, or a broken streak demotivates them",
    "privacy_worry": "worried about what usage data is collected or where it goes",
}
TOPIC = ReviewTopic(
    name="stats-review-themes",
    system_prompt=build_system_prompt(
        reviewed_apps="focus, habit, planning, meditation and screen-time apps",
        feature="the statistics, charts, insights and progress tracking the app shows them",
        not_about="the review uses a word like 'stats', 'chart' or 'trend' but is not about the app's statistics",
        themes=THEMES,
    ),
    themes=THEMES,
)


def stats_reviews(reviews: pd.DataFrame, taxonomy: pd.DataFrame) -> pd.DataFrame:
    """Reviews that mention statistics, of apps that belong in the study."""
    relevant = taxonomy.loc[taxonomy[COL_APP_TYPE] != AppType.NOT_RELEVANT.value, [COL_APP_KEY, COL_APP_TYPE]]
    mentions = reviews[reviews[COL_BODY].fillna("").str.contains(STATS_WORDS)]
    return mentions.merge(relevant, on=COL_APP_KEY).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=PROVIDERS, default=DEFAULT_PROVIDER)
    parser.add_argument("--model", help="defaults to the provider's default model")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    reviews = pd.read_csv(REVIEWS_CSV, low_memory=False, usecols=[COL_APP_KEY, "store", COL_RATING, COL_BODY, "at"])
    selected = stats_reviews(reviews, pd.read_csv(APP_TAXONOMY_CSV))
    meter = TokenMeter(make_sender(args.provider))
    titles = pd.read_csv(APPS_CSV, usecols=[COL_APP_KEY, COL_TITLE])
    coded = code_reviews(selected, TOPIC, model, meter, ResponseCache(args.cache_dir)).merge(titles, on=COL_APP_KEY, how="left")
    summary = write_outputs(coded, CODED_CSV, SUMMARY_CSV)
    print(f"[{TOPIC.name}] coded {int(coded[COL_STANCE].notna().sum())} of {len(coded)} reviews -> {CODED_CSV}, {SUMMARY_CSV}")
    print(f"[{TOPIC.name}] {model}: {meter.summary()}")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
