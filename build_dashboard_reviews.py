"""Export the canonical review corpus as one flat file.

    python build_dashboard_reviews.py --out data/curated/reviews_export.csv.gz

The corpus is ~920k reviews, so there is deliberately no default output path:
this must never silently overwrite data/curated/reviews.csv (which an earlier
version did, replacing it with iOS-only rows on a fresh clone). The dashboard
reads the small aggregates from etl/build_dashboard_tables.py instead.
Fails loudly if a corpus input is missing or is a Git LFS pointer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from etl.review_corpus import CURATED_DIR, corpus_summary, load_review_corpus

PROTECTED_OUTPUTS = frozenset({
    (CURATED_DIR / "reviews.csv").resolve(),
    (CURATED_DIR / "reviews.csv.gz").resolve(),
    (CURATED_DIR / "ios_reviews.csv.gz").resolve(),
})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="output .csv or .csv.gz path")
    parser.add_argument("--no-text", action="store_true", help="leave out title/body/user_name")
    args = parser.parse_args()
    if args.out.resolve() in PROTECTED_OUTPUTS:
        parser.error(f"{args.out} is a corpus input or the dashboard's file; choose another path")

    reviews = load_review_corpus(include_text=not args.no_text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(args.out, index=False)
    print(json.dumps(corpus_summary(reviews), indent=2, default=str))
    print(f"Wrote {len(reviews):,} reviews to {args.out}")


if __name__ == "__main__":
    main()
