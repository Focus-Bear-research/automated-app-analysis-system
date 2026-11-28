# scripts/analyze_competitor_complaints.py
# =====================================================================
# Why do users leave competitors?   (complaint analysis)
# =====================================================================
# WHAT IT DOES:
#   1. Takes the bad reviews (1-2 stars) of Focus Bear's competitors.
#      Reviews with no app_key and non-competitor apps are removed first
#      (etl/review_filters.py, list in scrapers/seeds.yml).
#   2. Asks Jev (TypeSafe AI) for each review's MAIN complaint theme
#      (themes in etl/complaint_themes.py).
#   3. Adds up, per app, how many bad reviews fall in each theme and what
#      share of that app's bad reviews that is, with example quotes.
#
# HOW TO RUN IT (from the project folder, in a terminal where you've set
# the key with `read -s` + `export TYPESAFE_API_KEY`):
#   .venv/bin/python scripts/analyze_competitor_complaints.py --limit 200   # cheap test first
#   .venv/bin/python scripts/analyze_competitor_complaints.py               # all reviews
#   .venv/bin/python scripts/analyze_competitor_complaints.py --summary-only  # re-count, no Jev calls
#
# IT CAN BE STOPPED AND RESTARTED: every answer is saved to the labels
# file, and a re-run only asks Jev about reviews it hasn't answered yet.
#
# OUTPUT (in data/curated/, or CURATED_DIR if set):
#   competitor_complaint_labels.csv   one row per review: Jev's theme + confidence
#   competitor_complaints_summary.csv one row per app + theme: counts, share, quotes
#   competitor_complaints_market.csv  one row per theme: pooled share and mean per-app share
#
# COST: about 700 tokens per review (~8,000 reviews -> ~5.6M tokens).
# =====================================================================

import argparse
import asyncio
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Let this script import from the project's own folders (e.g. etl/).
sys.path.insert(0, str(PROJECT_ROOT))
from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy, TypeSafeError  # noqa: E402

from etl.app_names import load_app_names  # noqa: E402
from etl.complaint_summary import assign_themes, sample_per_app, summarise_by_app, summarise_market  # noqa: E402
from etl.complaint_themes import JEV_MODEL, PROMPT_VERSION, QUESTION  # noqa: E402
from etl.praised_features import CORE_COMPETITOR_GROUPS  # noqa: E402
from etl.review_corpus import load_review_corpus  # noqa: E402
from etl.review_filters import filter_reviews  # noqa: E402

CURATED_DIR = Path(os.environ.get("CURATED_DIR", PROJECT_ROOT / "data" / "curated"))
LABELS_CSV = CURATED_DIR / "competitor_complaint_labels.csv"
SUMMARY_CSV = CURATED_DIR / "competitor_complaints_summary.csv"
MARKET_CSV = CURATED_DIR / "competitor_complaints_market.csv"
COMPETITOR_APPS_CSV = CURATED_DIR / "competitor_apps.csv"

SAVE_EVERY = 100       # write answers to disk after this many new ones


# ---------------------------------------------------------------------
# 1. Which reviews to analyse
# ---------------------------------------------------------------------
def load_bad_competitor_reviews() -> pd.DataFrame:
    """Bad reviews of competitor apps, one row per unique review."""
    reviews = load_review_corpus()

    # Jeremy's clean-ups: no app_key -> removed; non-competitors -> removed.
    reviews = filter_reviews(reviews)

    bad = reviews[reviews["rating"] <= 2].copy()
    bad["body"] = bad["body"].fillna("").astype(str).str.strip()
    bad = bad[bad["body"] != ""]                      # nothing to classify without text

    # The same review can be scraped once per country (same review_id),
    # and some text is copy-pasted (same app + body). Keep each once.
    bad = bad.drop_duplicates(subset="review_id")
    bad = bad.drop_duplicates(subset=["app_key", "body"])
    print(f"Bad competitor reviews to classify: {len(bad):,} from {bad['app_key'].nunique()} apps")
    return bad[["review_id", "app_key", "rating", "body"]]


# ---------------------------------------------------------------------
# 2. Ask Jev (many reviews at the same time)
# ---------------------------------------------------------------------
LABEL_COLUMNS = ["review_id", "jev_label", "jev_confidence", "jev_model", "prompt_version"]

# Fingerprint of the v2 descriptions + jev-1.14.0, which made the committed
# labels file before it had a prompt_version column.
LEGACY_PROMPT_VERSION = "56112ff106b3"


def load_saved_labels() -> pd.DataFrame:
    """Answers from earlier runs (the cache) that were made with the CURRENT
    question (same PROMPT_VERSION). Answers to an older question are dropped,
    so they get asked again. Empty table if there are none."""
    if not LABELS_CSV.exists():
        return pd.DataFrame(columns=LABEL_COLUMNS)
    labels = pd.read_csv(LABELS_CSV, dtype={"review_id": str, "prompt_version": str})
    if "prompt_version" not in labels.columns:
        labels["prompt_version"] = LEGACY_PROMPT_VERSION
    stale = labels["prompt_version"] != PROMPT_VERSION
    if stale.any():
        print(f"{stale.sum():,} saved answers are from an older question/model; they will be asked again.")
    return labels[~stale]


async def classify(todo: pd.DataFrame, saved: pd.DataFrame, concurrency: int) -> pd.DataFrame:
    """Send every review in `todo` to Jev. Saves progress as it goes."""
    new_rows: list[dict] = []
    # A semaphore lets at most `concurrency` requests run at the same time,
    # so ~8,000 reviews take minutes instead of hours, without flooding Jev.
    limit = asyncio.Semaphore(concurrency)
    failed: list[str] = []

    def save() -> pd.DataFrame:
        # On the first run `saved` is empty; leave it out so pandas doesn't warn.
        parts = [p for p in (saved, pd.DataFrame(new_rows)) if not p.empty]
        all_rows = pd.concat(parts, ignore_index=True) if parts else saved
        all_rows.to_csv(LABELS_CSV, index=False)
        return all_rows

    # Retry short network hiccups and rate limits a few times before giving up.
    retry = RetryPolicy(max_retries=4, backoff_initial=1.0, backoff_max=20.0)

    async with AsyncTypeSafeClient(model=JEV_MODEL, retry=retry) as client:

        async def one(review_id: str, body: str):
            async with limit:
                try:
                    response = await client.system_one(
                        state={"review": body},
                        questions={"theme": QUESTION},
                    )
                except TypeSafeError as e:
                    # Don't stop the whole run for one review: note it and
                    # move on. A re-run will try it again.
                    failed.append(review_id)
                    print(f"  ! Jev error on {review_id}: {e}")
                    return
                answer = response.choices["theme"]
                new_rows.append({
                    "review_id": review_id,
                    "jev_label": answer.choice,
                    "jev_confidence": round(answer.confidence, 3),
                    "jev_model": response.model,
                    "prompt_version": PROMPT_VERSION,
                })
                if len(new_rows) % SAVE_EVERY == 0:
                    save()
                    print(f"  {len(new_rows):,}/{len(todo):,} done")

        await asyncio.gather(*(one(r.review_id, r.body) for r in todo.itertuples(index=False)))

    all_rows = save()
    print(f"Classified {len(new_rows):,} reviews this run.")
    if failed:
        print(f"{len(failed)} reviews failed; run the script again to retry them.")
    return all_rows


# ---------------------------------------------------------------------
# 3. Add up per app and theme
# ---------------------------------------------------------------------
def core_app_keys() -> set[str]:
    groups = pd.read_csv(COMPETITOR_APPS_CSV, usecols=["app_key", "group"])
    return set(groups.loc[groups["group"].isin(CORE_COMPETITOR_GROUPS), "app_key"])


def summarise(bad: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    classified = assign_themes(bad, labels)
    if classified.empty:
        sys.exit("No classified reviews yet. Run without --summary-only first.")

    app_summary = summarise_by_app(classified, load_app_names())
    market = summarise_market(app_summary)
    app_summary.to_csv(SUMMARY_CSV, index=False)
    market.to_csv(MARKET_CSV, index=False)
    return app_summary, market


def main():
    parser = argparse.ArgumentParser(description="Classify competitor complaints with Jev (complaint analysis).")
    parser.add_argument("--limit", type=int, default=None,
                        help="only classify this many new reviews (cheap test run)")
    parser.add_argument("--concurrency", type=int, default=10,
                        help="how many Jev requests run at the same time (default 10)")
    parser.add_argument("--max-per-app", type=int, default=None,
                        help="classify at most this many (randomly chosen) new reviews per app")
    parser.add_argument("--core-groups-only", action="store_true",
                        help="only classify blockers, timers, habit, planner and ADHD apps")
    parser.add_argument("--summary-only", action="store_true",
                        help="don't call Jev; just rebuild the summary from saved answers")
    args = parser.parse_args()

    bad = load_bad_competitor_reviews()
    labels = load_saved_labels()

    if not args.summary_only:
        todo = bad[~bad["review_id"].isin(labels["review_id"])]
        if args.core_groups_only:
            todo = todo[todo["app_key"].isin(core_app_keys())]
        todo = sample_per_app(todo, args.max_per_app)
        if args.limit is not None:
            todo = todo.sample(n=min(args.limit, len(todo)), random_state=42)
        print(f"{len(labels):,} already classified, {len(todo):,} to send to Jev now.")
        if len(todo):
            if not os.environ.get("TYPESAFE_API_KEY"):
                sys.exit("TYPESAFE_API_KEY isn't set in this terminal. Run the `read -s` and `export` steps first.")
            labels = asyncio.run(classify(todo, labels, args.concurrency))

    app_summary, market = summarise(bad, labels)

    n_classified = bad["review_id"].isin(labels["review_id"]).sum()
    print()
    print(f"{n_classified:,} of {len(bad):,} bad reviews classified, {app_summary['app_key'].nunique()} apps.")
    print(f"Market view ({market['n_apps'].max()} apps with enough reviews, built-in OS tools left out):")
    print(f"  {'theme':<20} {'reviews':>8} {'pooled':>7} {'per app':>8}")
    for row in market.itertuples(index=False):
        print(f"  {row.theme:<20} {row.n_reviews:>8,} {row.pooled_share:>7.0%} {row.mean_app_share:>8.0%}")
    print()
    print(f"Saved: {LABELS_CSV}")
    print(f"       {SUMMARY_CSV}")
    print(f"       {MARKET_CSV}")


if __name__ == "__main__":
    main()
