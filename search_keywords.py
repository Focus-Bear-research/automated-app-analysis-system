"""Count (and optionally export) reviews in the corpus that mention given terms.

    python search_keywords.py "time blindness" "body doubling" --out matches.csv

Terms are matched as whole words/phrases, case-insensitively. For ADHD/autism
counts use verify_nd_count.py: it applies the validated definitions in
etl/nd_detection.py rather than a bare keyword.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from etl.review_corpus import COL_BODY, load_review_corpus, reviewer_titles


def term_pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(term.strip())}(?!\w)", re.IGNORECASE)


def find_mentions(reviews: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """One boolean column per term, indexed like `reviews`."""
    text = reviewer_titles(reviews) + "\n" + reviews[COL_BODY]
    return pd.DataFrame({term: text.str.contains(term_pattern(term)) for term in terms})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("terms", nargs="+", help="words or phrases to search for")
    parser.add_argument("--out", type=Path, help="save reviews matching any term to this CSV")
    args = parser.parse_args()

    reviews = load_review_corpus()
    mentions = find_mentions(reviews, args.terms)
    print(f"Total unique reviews: {len(reviews):,}")
    for term in args.terms:
        print(f'Mention "{term}": {int(mentions[term].sum()):,}')
    mentions_any = mentions.any(axis=1)
    print(f"Mention any: {int(mentions_any.sum()):,}")
    if args.out:
        reviews[mentions_any].to_csv(args.out, index=False)
        print(f"Saved matches to {args.out}")


if __name__ == "__main__":
    main()
