"""Print the neurodivergent (ND) review counts for the canonical corpus.

    python verify_nd_count.py [--out data/curated/nd_verified.csv] [--include-helpful-only]

Counts cover every review; the ND rate leaves out the vote-ranked "most helpful"
App Store rows (see etl.review_corpus.rate_sample). Reads the corpus through etl.review_corpus, so the numbers are reproducible
from a fresh clone (after `git lfs pull`) and fail loudly if an input is missing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from etl.review_corpus import (
    COL_APP_KEY,
    COL_BODY,
    COL_IS_ADHD,
    COL_IS_AUTISM,
    COL_IS_OTHER_ND,
    COL_SPECIAL_REVIEWS,
    COL_STORE,
    add_include_helpful_only_option,
    load_review_corpus,
    rate_sample,
)

TOP_APPS_SHOWN = 10
SAMPLE_REVIEWS_SHOWN = 5
SAMPLE_SNIPPET_CHARS = 110
SAMPLE_SEED = 0
RULE_WIDTH = 55


def nd_counts(reviews: pd.DataFrame) -> dict[str, int]:
    adhd, autism, other = reviews[COL_IS_ADHD], reviews[COL_IS_AUTISM], reviews[COL_IS_OTHER_ND]
    return {
        "Total unique reviews analysed": len(reviews),
        "ADHD-labelled": int(adhd.sum()),
        "Autism-labelled": int(autism.sum()),
        "Both ADHD and autism": int((adhd & autism).sum()),
        "Other neurodivergent": int(other.sum()),
        "ADHD or autism": int((adhd | autism).sum()),
        "TOTAL NEURODIVERGENT REVIEWS": int(reviews[COL_SPECIAL_REVIEWS].sum()),
    }


def nd_rate(reviews: pd.DataFrame, include_helpful_only: bool = False) -> float:
    sample = rate_sample(reviews, include_helpful_only)
    return float(sample[COL_SPECIAL_REVIEWS].mean())


def print_report(reviews: pd.DataFrame, include_helpful_only: bool = False) -> None:
    counts = nd_counts(reviews)
    print("=" * RULE_WIDTH)
    print("NEURODIVERGENT REVIEW COUNT")
    print("=" * RULE_WIDTH)
    for label, value in counts.items():
        print(f"{label:<30}: {value:,}")
    print(f"{'ND rate':<30}: {nd_rate(reviews, include_helpful_only):.2%}")

    nd_reviews = reviews[reviews[COL_SPECIAL_REVIEWS]]
    print("\nND reviews per store:")
    for store, count in nd_reviews[COL_STORE].value_counts().items():
        print(f"  {store:<45} {count:,}")
    print(f"\nTop {TOP_APPS_SHOWN} apps by ND review count:")
    for app_key, count in nd_reviews[COL_APP_KEY].value_counts().head(TOP_APPS_SHOWN).items():
        print(f"  {app_key:<45} {count:,}")
    print("\nRandom ND reviews (spot-check that these are genuine):")
    sample = nd_reviews.sample(min(SAMPLE_REVIEWS_SHOWN, len(nd_reviews)), random_state=SAMPLE_SEED)
    for body in sample[COL_BODY]:
        print(f"  {body[:SAMPLE_SNIPPET_CHARS]!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="also save the ND-flagged reviews to this CSV")
    add_include_helpful_only_option(parser)
    args = parser.parse_args()

    # Review text contains emoji; Windows consoles default to a codec that cannot print them.
    sys.stdout.reconfigure(encoding="utf-8")
    reviews = load_review_corpus()
    print_report(reviews, args.include_helpful_only)
    if args.out:
        reviews[reviews[COL_SPECIAL_REVIEWS]].to_csv(args.out, index=False)
        print(f"\nSaved ND-flagged reviews to {args.out}")


if __name__ == "__main__":
    main()
