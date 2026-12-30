"""List the apps whose reviews mention neurodivergence most often.

    python make_target_list.py [--min-nd-rate 0.05] [--min-reviews 30] [--out apps_high_nd.csv]
                               [--include-helpful-only]

These are the apps worth scraping deeper when collecting ND reviews. Rates leave
out the vote-ranked "most helpful" App Store rows (see etl.review_corpus.rate_sample).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from etl.review_corpus import (
    COL_APP_KEY,
    COL_SPECIAL_REVIEWS,
    add_include_helpful_only_option,
    load_review_corpus,
    rate_sample,
)

DEFAULT_MIN_ND_RATE = 0.05
# Below this an app's rate is noise: 1 ND review out of 4 is not a "25% ND app".
DEFAULT_MIN_REVIEWS = 30
COL_TOTAL_REVIEWS = "total_reviews"
COL_ND_REVIEWS = "nd_reviews"
COL_ND_RATE = "nd_rate"


def nd_rate_per_app(reviews: pd.DataFrame, include_helpful_only: bool = False) -> pd.DataFrame:
    stats = rate_sample(reviews, include_helpful_only).groupby(COL_APP_KEY)[COL_SPECIAL_REVIEWS].agg(["size", "sum"])
    stats.columns = [COL_TOTAL_REVIEWS, COL_ND_REVIEWS]
    stats[COL_ND_RATE] = stats[COL_ND_REVIEWS] / stats[COL_TOTAL_REVIEWS]
    return stats.sort_values(COL_ND_RATE, ascending=False).reset_index()


def high_nd_apps(reviews: pd.DataFrame, min_nd_rate: float, min_reviews: int,
                 include_helpful_only: bool = False) -> pd.DataFrame:
    stats = nd_rate_per_app(reviews, include_helpful_only)
    return stats[(stats[COL_ND_RATE] >= min_nd_rate) & (stats[COL_TOTAL_REVIEWS] >= min_reviews)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-nd-rate", type=float, default=DEFAULT_MIN_ND_RATE)
    parser.add_argument("--min-reviews", type=int, default=DEFAULT_MIN_REVIEWS)
    parser.add_argument("--out", type=Path, help="save the list to this CSV")
    add_include_helpful_only_option(parser)
    args = parser.parse_args()

    reviews = load_review_corpus(include_text=False)
    targets = high_nd_apps(reviews, args.min_nd_rate, args.min_reviews, args.include_helpful_only)
    print(f"High-ND apps: {len(targets)}")
    for row in targets.itertuples(index=False):
        print(f"  {row.app_key:<50} {row.nd_rate:6.1%}  ({row.nd_reviews}/{row.total_reviews})")
    if args.out:
        targets.to_csv(args.out, index=False)
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
