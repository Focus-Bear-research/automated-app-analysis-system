"""What do reviews say about blocking Reels and Shorts inside other apps?

    python -m etl.reel_review_themes

Takes the reviews that mention Reels, Shorts, Spotlight, feeds or stories in
the apps coded as blocking content inside apps (llm/fine_features.py), and
codes each one's stance on that feature and the themes it raises
(etl/review_topic_coding.py). Written to inform Focus Bear's Android Reels and
Shorts lock.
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
from llm.fine_features import FineFeature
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
FINE_FEATURES_CSV = CURATED_DIR / "features_fine.csv"
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
CODED_CSV = CURATED_DIR / "reel_review_themes.csv"
SUMMARY_CSV = Path("data/dashboard/reel_review_themes_summary.csv")
COL_TITLE = "title"
SHORT_VIDEO_WORDS = re.compile(r"\b(?:reels?|shorts|short[- ]form|spotlight|feeds?|stories)\b", re.IGNORECASE)

THEMES: dict[str, str] = {
    "stops_working": "the Reels/Shorts blocking silently stops, works only for minutes or days, or never activates",
    "broke_after_update": "it broke after an update of the blocker or of Instagram/YouTube/Facebook (layout change)",
    "permission_drops": "the accessibility permission or background service keeps switching off and must be re-granted",
    "over_blocking": "it blocks more than intended: the whole app, messages/DMs, notes, normal long videos, music, a reel a friend sent",
    "leaks": "Reels/Shorts are still reachable some way: from the home feed, search, long-press, a shared link, the browser, autoplay",
    "harsh_block_action": "what happens on a block is annoying: kicked out of the app, app closed, loses their place, hard to dismiss the block screen",
    "wants_allowance": "wants or values a limited allowance instead of a total block: minutes per day, a few reels, a pause, a schedule",
    "wants_more_coverage": "wants another app, section or browser covered (Facebook, Snapchat, TikTok, explore, a browser)",
    "wants_hidden_not_blocked": "wants the Shorts/Reels shelf or button hidden from view, not just blocked on entry",
    "privacy_worry": "worried that the app watches the screen or about the accessibility permission",
    "battery_or_lag": "battery drain, lag, freezes, crashes, scrolling glitches",
    "paywall": "the feature is behind a paywall, limited to a few apps for free, moved to a subscription, or needs ads to unlock",
    "easy_to_bypass": "they can just pause, switch off or uninstall the blocker",
    "stuck_locked": "a strict or accountability mode trapped them: cannot unblock or uninstall",
    "praise_keeps_rest_of_app": "values keeping the useful parts (messages, long videos, posts) while the short videos are gone",
    "praise_time_saved": "reports less scrolling, hours saved, better study, sleep or focus",
}
TOPIC = ReviewTopic(
    name="reel-review-themes",
    system_prompt=build_system_prompt(
        reviewed_apps="apps that block short videos (Instagram Reels, YouTube Shorts and similar) inside other apps",
        feature="that short-video blocking feature",
        not_about="the review mentions reels/shorts/feeds but is not about blocking them inside an app",
        themes=THEMES,
    ),
    themes=THEMES,
)


def short_video_reviews(reviews: pd.DataFrame, fine_features: pd.DataFrame) -> pd.DataFrame:
    """Reviews mentioning short videos, of apps that block them inside other apps."""
    blockers = fine_features.loc[fine_features[FineFeature.IN_APP_CONTENT_BLOCKING.value] == 1, COL_APP_KEY]
    mentions = reviews[COL_BODY].fillna("").str.contains(SHORT_VIDEO_WORDS)
    return reviews[mentions & reviews[COL_APP_KEY].isin(blockers)].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=PROVIDERS, default=DEFAULT_PROVIDER)
    parser.add_argument("--model", help="defaults to the provider's default model")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    reviews = pd.read_csv(REVIEWS_CSV, low_memory=False, usecols=[COL_APP_KEY, "store", COL_RATING, COL_BODY, "at"])
    selected = short_video_reviews(reviews, pd.read_csv(FINE_FEATURES_CSV))
    meter = TokenMeter(make_sender(args.provider))
    titles = pd.read_csv(APPS_CSV, usecols=[COL_APP_KEY, COL_TITLE])
    coded = code_reviews(selected, TOPIC, model, meter, ResponseCache(args.cache_dir)).merge(titles, on=COL_APP_KEY, how="left")
    summary = write_outputs(coded, CODED_CSV, SUMMARY_CSV)
    print(f"[{TOPIC.name}] coded {int(coded[COL_STANCE].notna().sum())} of {len(coded)} reviews -> {CODED_CSV}, {SUMMARY_CSV}")
    print(f"[{TOPIC.name}] {model}: {meter.summary()}")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
