"""What do reviews say about blocking Reels and Shorts inside other apps?

    python -m etl.reel_review_themes

Takes the reviews that mention Reels, Shorts, Spotlight, feeds or stories in
the apps coded as blocking content inside apps (llm/fine_features.py), has
Sonnet code each one's stance on that feature and the themes it raises, and
writes one row per review plus one row per theme.

Written to inform Focus Bear's Android Reels and Shorts lock; the codes are a
single model pass with no human check.
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from llm.fine_features import FineFeature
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

CURATED_DIR = Path("data/curated")
REVIEWS_CSV = CURATED_DIR / "reviews.csv.gz"
FINE_FEATURES_CSV = CURATED_DIR / "features_fine.csv"
APPS_CSV = CURATED_DIR / "apps_all_clean.csv"
CODED_CSV = CURATED_DIR / "reel_review_themes.csv"
SUMMARY_CSV = Path("data/dashboard/reel_review_themes_summary.csv")

COL_APP_KEY, COL_BODY, COL_RATING, COL_TITLE = "app_key", "body", "rating", "title"
COL_STANCE, COL_THEMES = "stance", "themes"
THEME_SEPARATOR = ";"
STANCE_NOT_ABOUT_FEATURE = "not_about_feature"
STANCES = ("positive", "negative", "mixed", STANCE_NOT_ABOUT_FEATURE)
UNHAPPY_MAX_STARS = 3
SHORT_VIDEO_WORDS = re.compile(r"\b(?:reels?|shorts|short[- ]form|spotlight|feeds?|stories)\b", re.IGNORECASE)
# Enough reviews per call to keep the call count near 50, few enough that the model codes each one carefully.
REVIEWS_PER_CALL = 30
MAX_REVIEW_CHARS = 700
MAX_WORKERS = 10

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
SYSTEM_PROMPT = (
    "You code app-store reviews of apps that block short videos (Instagram Reels, YouTube Shorts and similar) inside other apps. "
    "For each review say how the reviewer feels about that short-video blocking feature and which themes it raises.\n"
    f"stance: {', '.join(STANCES[:-1])}, or {STANCE_NOT_ABOUT_FEATURE} (the review mentions reels/shorts/feeds but is not about blocking them inside an app).\n"
    "themes (zero or more, only when clearly stated):\n" + "\n".join(f"- {theme}: {definition}" for theme, definition in THEMES.items())
)
REPLY_INSTRUCTION = 'Reply with one JSON object: {"<review number>": {"stance": "...", "themes": ["..."]}, ...} covering every review number.'
SUMMARY_COLUMNS = ["theme", "reviews", "share_of_reviews", "mean_stars", "share_of_unhappy_reviews", "apps"]


def short_video_reviews(reviews: pd.DataFrame, fine_features: pd.DataFrame) -> pd.DataFrame:
    """Reviews mentioning short videos, of apps that block them inside other apps."""
    blockers = fine_features.loc[fine_features[FineFeature.IN_APP_CONTENT_BLOCKING.value] == 1, COL_APP_KEY]
    mentions = reviews[COL_BODY].fillna("").str.contains(SHORT_VIDEO_WORDS)
    return reviews[mentions & reviews[COL_APP_KEY].isin(blockers)].reset_index(drop=True)


def build_user_prompt(batch: pd.DataFrame) -> str:
    lines = "\n".join(f"{number}: [{row[COL_RATING]} stars] {str(row[COL_BODY])[:MAX_REVIEW_CHARS]}" for number, row in batch.iterrows())
    return f"Reviews:\n{lines}\n\n{REPLY_INSTRUCTION}"


def parse_reply(reply_text: str, review_numbers: pd.Index) -> dict[int, tuple[str, str]]:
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
        themes = [theme for theme in judgement.get(COL_THEMES) or [] if theme in THEMES]
        coded[number] = (judgement[COL_STANCE], THEME_SEPARATOR.join(themes))
    return coded


def code_batch(batch: pd.DataFrame, model: str, send: SendChat, cache: ResponseCache) -> dict[int, tuple[str, str]]:
    request = ChatRequest(model=model, system_prompt=SYSTEM_PROMPT, user_prompt=build_user_prompt(batch))
    try:
        return parse_reply(complete(request, send, cache).text, batch.index)
    except (LlmRequestError, LlmTransientError, LlmTruncatedError, LlmParseError) as failure:
        print(f"[reel-review-themes] reviews {batch.index[0]}-{batch.index[-1]} failed: {failure}")
        return {}


def code_reviews(reviews: pd.DataFrame, model: str, send: SendChat, cache: ResponseCache) -> pd.DataFrame:
    batches = [reviews.iloc[start:start + REVIEWS_PER_CALL] for start in range(0, len(reviews), REVIEWS_PER_CALL)]
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        coded = {number: codes for result in pool.map(lambda batch: code_batch(batch, model, send, cache), batches)
                 for number, codes in result.items()}
    codes = pd.DataFrame.from_dict(coded, orient="index", columns=[COL_STANCE, COL_THEMES])
    return reviews.join(codes)


def summarise(coded: pd.DataFrame) -> pd.DataFrame:
    """One row per theme, over the reviews that are about the feature."""
    about = coded[coded[COL_STANCE].notna() & (coded[COL_STANCE] != STANCE_NOT_ABOUT_FEATURE)]
    unhappy_count = int((about[COL_RATING] <= UNHAPPY_MAX_STARS).sum())
    per_theme = about.assign(theme=about[COL_THEMES].fillna("").str.split(THEME_SEPARATOR)).explode("theme")
    per_theme = per_theme[per_theme["theme"] != ""]
    rows = [{
        "theme": theme, "reviews": len(group), "share_of_reviews": len(group) / len(about),
        "mean_stars": group[COL_RATING].mean(),
        "share_of_unhappy_reviews": (group[COL_RATING] <= UNHAPPY_MAX_STARS).sum() / unhappy_count if unhappy_count else None,
        "apps": group[COL_APP_KEY].nunique(),
    } for theme, group in per_theme.groupby("theme")]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).sort_values("reviews", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=PROVIDERS, default=DEFAULT_PROVIDER)
    parser.add_argument("--model", help="defaults to the provider's default model")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    reviews = pd.read_csv(REVIEWS_CSV, low_memory=False, usecols=[COL_APP_KEY, "store", COL_RATING, COL_BODY, "at"])
    selected = short_video_reviews(reviews, pd.read_csv(FINE_FEATURES_CSV))
    titles = pd.read_csv(APPS_CSV, usecols=[COL_APP_KEY, COL_TITLE])
    meter = TokenMeter(make_sender(args.provider))
    coded = code_reviews(selected, model, meter, ResponseCache(args.cache_dir)).merge(titles, on=COL_APP_KEY, how="left")
    coded.to_csv(CODED_CSV, index=False)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary = summarise(coded)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"[reel-review-themes] coded {int(coded[COL_STANCE].notna().sum())} of {len(coded)} reviews -> {CODED_CSV}, {SUMMARY_CSV}")
    print(f"[reel-review-themes] {model}: {meter.summary()}")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
