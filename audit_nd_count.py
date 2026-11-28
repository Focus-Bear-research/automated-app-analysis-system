"""Independent audit of the neurodivergent (ND) review count.

    python audit_nd_count.py

verify_nd_count.py reports the number; this script checks it can be trusted:
no duplicated reviews, every ND review attributed to an app, and the corpus
flags (computed by the vectorised detector) agreeing with the plain
per-review detector on every flagged review and on a random unflagged sample.
Exits non-zero if any check fails.
"""
from __future__ import annotations

import sys

import pandas as pd

from etl.nd_detection import ND_CATEGORIES, get_nd_categories
from etl.review_corpus import (
    COL_APP_KEY,
    COL_BODY,
    COL_REVIEW_ID,
    COL_SPECIAL_REVIEWS,
    COL_STORE,
    ND_COLUMN_BY_CATEGORY,
    load_review_corpus,
    reviewer_titles,
)

ND_REVIEW_TARGET = 5000
UNFLAGGED_SAMPLE_SIZE = 20_000
SAMPLE_SEED = 0


def count_duplicate_ids(reviews: pd.DataFrame) -> int:
    with_id = reviews[reviews[COL_REVIEW_ID].notna()]
    return int(with_id.duplicated(subset=[COL_STORE, COL_REVIEW_ID]).sum())


def count_detector_disagreements(reviews: pd.DataFrame) -> int:
    """Rows where the per-review detector disagrees with the corpus ND columns."""
    titles = reviewer_titles(reviews)
    disagreements = 0
    for index, title, body in zip(reviews.index, titles, reviews[COL_BODY], strict=True):
        expected = set(get_nd_categories(title, body))
        flagged = {category for category in ND_CATEGORIES if reviews.at[index, ND_COLUMN_BY_CATEGORY[category]]}
        disagreements += expected != flagged
    return disagreements


def run_checks(reviews: pd.DataFrame) -> dict[str, int]:
    """Each value is a count of problems; 0 means the check passed."""
    nd_reviews = reviews[reviews[COL_SPECIAL_REVIEWS]]
    unflagged = reviews[~reviews[COL_SPECIAL_REVIEWS]]
    unflagged_sample = unflagged.sample(min(UNFLAGGED_SAMPLE_SIZE, len(unflagged)), random_state=SAMPLE_SEED)
    return {
        "duplicate store+review_id pairs": count_duplicate_ids(reviews),
        "ND reviews with no app_key": int(nd_reviews[COL_APP_KEY].isna().sum()),
        "ND reviews the per-review detector labels differently": count_detector_disagreements(nd_reviews),
        f"of {len(unflagged_sample):,} random unflagged reviews, ones the per-review detector flags":
            count_detector_disagreements(unflagged_sample),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    reviews = load_review_corpus()
    nd_total = int(reviews[COL_SPECIAL_REVIEWS].sum())
    checks = run_checks(reviews)

    print("NEURODIVERGENT REVIEW COUNT - INDEPENDENT AUDIT")
    print(f"Unique reviews: {len(reviews):,}   ND reviews: {nd_total:,}")
    for description, problems in checks.items():
        print(f"  [{'OK' if problems == 0 else 'PROBLEM'}] {description}: {problems:,}")
    status = "TARGET MET" if nd_total >= ND_REVIEW_TARGET else "below target"
    print(f"Target {ND_REVIEW_TARGET:,}: {nd_total / ND_REVIEW_TARGET:.0%} - {status}")
    if any(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
