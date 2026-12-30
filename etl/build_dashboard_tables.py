"""Build the small tables the dashboard reads, from the full review corpus.

    python -m etl.build_dashboard_tables

The corpus is ~930k reviews and needs Git LFS; the outputs in data/dashboard/
are a few MB and are committed, so the dashboard runs from a plain clone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from etl.app_names import load_app_names
from etl.complaint_summary import assign_themes
from etl.distinctive_terms import distinctive_terms
from etl.praised_features import CORE_COMPETITOR_GROUPS, praised_features
from etl.review_corpus import load_review_corpus, representative_reviews
from etl.review_filters import load_excluded_app_keys
from etl.sentiment import NEGATIVE, NEUTRAL, POSITIVE, sentiment_from_ratings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
DASHBOARD_DIR = PROJECT_ROOT / "data" / "dashboard"

COMPETITOR_APPS_CSV = CURATED_DIR / "competitor_apps.csv"
COMPLAINT_LABELS_CSV = CURATED_DIR / "competitor_complaint_labels.csv"

ENGLISH = "en"
MONTH_FORMAT = "%Y-%m"
DATE_FORMAT = "%Y-%m-%d"

# Months with fewer reviews than this give ratings too noisy to chart.
MIN_REVIEWS_PER_MONTH = 100

ND_GROUP = "Mention ADHD, autism or other ND"
OTHER_GROUP = "Other reviews of the same apps"

# Reviews compared against the ND ones when looking for distinctive words:
# enough to estimate ordinary usage, small enough to count in seconds.
COMPARISON_SAMPLE_SIZE = 150_000
SAMPLE_SEED = 42
TERMS_PER_POLARITY = 40

# Words that put a review in the ND group in the first place; listing them as
# "distinctive" would be circular.
ND_DEFINING_WORDS = frozenset("""
adhd add audhd adhders adhder autism autistic autist asd asperger asperger's aspergers neurodivergent
neurodiverse neurodivergence neurospicy neurotypical dyslexia dyslexic dyspraxia dyspraxic tourette tourette's
tourettes ocd spectrum disorder deficit diagnosed
""".split())

ND_REVIEW_COLUMNS = ["review_id", "app_key", "app_name", "store", "country", "language", "rating", "sentiment",
                     "is_adhd", "is_autism", "is_other_nd", "at", "title", "body"]


def prepare(corpus: pd.DataFrame, app_names: dict[str, str],
            excluded_app_keys: frozenset[str] = frozenset()) -> pd.DataFrame:
    """Drop non-competitor apps and add the columns every table needs."""
    reviews = corpus[~corpus["app_key"].isin(excluded_app_keys)].copy()
    reviews["sentiment"] = sentiment_from_ratings(reviews["rating"])
    reviews["app_name"] = reviews["app_key"].map(app_names).fillna(reviews["app_key"])
    reviews["reviewed_at"] = pd.to_datetime(reviews["at"], errors="coerce", utc=True)
    return reviews


def corpus_summary(reviews: pd.DataFrame) -> dict[str, object]:
    """Counts cover every review; rating averages and shares only the representative ones."""
    representative = representative_reviews(reviews)
    return {
        "reviews": len(reviews),
        "apps_with_reviews": int(reviews["app_key"].nunique()),
        "reviews_by_store": {store: int(count) for store, count in reviews["store"].value_counts().items()},
        "nd_reviews": int(reviews["special_reviews"].sum()),
        "adhd_reviews": int(reviews["is_adhd"].sum()),
        "autism_reviews": int(reviews["is_autism"].sum()),
        "other_nd_reviews": int(reviews["is_other_nd"].sum()),
        "non_english_reviews": int((reviews["language"] != ENGLISH).sum()),
        "sentiment_shares": representative["sentiment"].value_counts(normalize=True).round(4).to_dict(),
        "mean_rating": round(float(representative["rating"].mean()), 3),
        "first_review_date": reviews["reviewed_at"].min().strftime(DATE_FORMAT),
        "last_review_date": reviews["reviewed_at"].max().strftime(DATE_FORMAT),
        "last_review_date_by_store": {
            store: newest.strftime(DATE_FORMAT)
            for store, newest in reviews.groupby("store")["reviewed_at"].max().dropna().items()
        },
    }


def app_review_stats(reviews: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """One row per app: volume, rating-based sentiment mix and ND mentions."""
    sentiment_flags = pd.get_dummies(reviews["sentiment"]).reindex(columns=[NEGATIVE, NEUTRAL, POSITIVE], fill_value=0)
    with_flags = pd.concat([reviews, sentiment_flags.astype(float)], axis=1)
    stats = with_flags.groupby(["app_key", "app_name", "store"], as_index=False).agg(
        reviews=("rating", "size"),
        mean_rating=("rating", "mean"),
        share_negative=(NEGATIVE, "mean"),
        share_neutral=(NEUTRAL, "mean"),
        share_positive=(POSITIVE, "mean"),
        nd_reviews=("special_reviews", "sum"),
        adhd_reviews=("is_adhd", "sum"),
        autism_reviews=("is_autism", "sum"),
        first_review=("reviewed_at", "min"),
        last_review=("reviewed_at", "max"),
    )
    stats["nd_share"] = stats["nd_reviews"] / stats["reviews"]
    for date_column in ("first_review", "last_review"):
        stats[date_column] = stats[date_column].dt.strftime(DATE_FORMAT)
    stats = stats.merge(groups, on="app_key", how="left")
    return stats.sort_values("reviews", ascending=False, ignore_index=True).round(4)


def rating_distribution(reviews: pd.DataFrame) -> pd.DataFrame:
    counts = reviews.groupby(["store", "rating"]).size().rename("reviews").reset_index()
    counts["share"] = (counts["reviews"] / counts.groupby("store")["reviews"].transform("sum")).round(4)
    return counts


def monthly_ratings(reviews: pd.DataFrame, min_reviews: int = MIN_REVIEWS_PER_MONTH) -> pd.DataFrame:
    dated = reviews.dropna(subset=["reviewed_at"]).copy()
    dated["month"] = dated["reviewed_at"].dt.strftime(MONTH_FORMAT)
    dated["is_negative"] = dated["sentiment"] == NEGATIVE
    monthly = dated.groupby(["month", "store"], as_index=False).agg(
        reviews=("rating", "size"),
        mean_rating=("rating", "mean"),
        share_negative=("is_negative", "mean"),
    )
    return monthly[monthly["reviews"] >= min_reviews].round(4).reset_index(drop=True)


def same_app_comparison(reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ND reviews, and the other reviews of apps that have at least one ND review.

    Comparing within the same apps stops the result being a comparison of
    which apps ND reviewers happen to use.
    """
    nd_reviews = reviews[reviews["special_reviews"]]
    same_apps = reviews["app_key"].isin(nd_reviews["app_key"].unique())
    return nd_reviews, reviews[same_apps & ~reviews["special_reviews"]]


def nd_rating_comparison(reviews: pd.DataFrame) -> pd.DataFrame:
    nd_reviews, other_reviews = same_app_comparison(reviews)
    rows = []
    for group, group_reviews in ((ND_GROUP, nd_reviews), (OTHER_GROUP, other_reviews)):
        counts = group_reviews.groupby(["store", "rating"]).size().rename("reviews").reset_index()
        counts["share"] = (counts["reviews"] / counts.groupby("store")["reviews"].transform("sum")).round(4)
        counts.insert(0, "group", group)
        rows.append(counts)
    return pd.concat(rows, ignore_index=True)


def review_text(reviews: pd.DataFrame) -> pd.Series:
    return reviews["title"].fillna("") + " " + reviews["body"].fillna("")


def nd_distinctive_terms(reviews: pd.DataFrame) -> pd.DataFrame:
    """Per polarity, the words English ND reviews use more than other reviews of the same apps."""
    english = reviews[reviews["language"] == ENGLISH]
    nd_reviews, other_reviews = same_app_comparison(english)
    tables = []
    for polarity in (NEGATIVE, POSITIVE):
        target = nd_reviews[nd_reviews["sentiment"] == polarity]
        comparison = other_reviews[other_reviews["sentiment"] == polarity]
        if len(comparison) > COMPARISON_SAMPLE_SIZE:
            comparison = comparison.sample(COMPARISON_SAMPLE_SIZE, random_state=SAMPLE_SEED)
        terms = distinctive_terms(review_text(target), review_text(comparison), ND_DEFINING_WORDS)
        terms = terms.head(TERMS_PER_POLARITY)
        terms.insert(0, "sentiment", polarity)
        terms["target_reviews"] = len(target)
        terms["comparison_reviews"] = len(comparison)
        tables.append(terms)
    return pd.concat(tables, ignore_index=True)


def nd_complaint_themes(reviews: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Complaint-theme mix of ND bad reviews against other bad reviews, where Jev has classified them."""
    classified = assign_themes(reviews[["review_id", "app_key", "body", "special_reviews"]], labels)
    counts = (classified.groupby(["theme", "special_reviews"]).size()
              .unstack(fill_value=0).reindex(columns=[True, False], fill_value=0))
    themes = pd.DataFrame({
        "nd_reviews": counts[True],
        "nd_share": (counts[True] / max(counts[True].sum(), 1)).round(4),
        "other_reviews": counts[False],
        "other_share": (counts[False] / max(counts[False].sum(), 1)).round(4),
    })
    return themes.sort_values("nd_share", ascending=False).reset_index()


def nd_review_table(reviews: pd.DataFrame) -> pd.DataFrame:
    nd_reviews = reviews.loc[reviews["special_reviews"], ND_REVIEW_COLUMNS]
    return nd_reviews.sort_values("at", ascending=False, ignore_index=True)


def core_english_reviews(reviews: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """English reviews of apps in the core competitor groups (the feature patterns are English)."""
    core_app_keys = groups.loc[groups["group"].isin(CORE_COMPETITOR_GROUPS), "app_key"]
    return reviews[reviews["app_key"].isin(core_app_keys) & (reviews["language"] == ENGLISH)]


def build_tables(reviews: pd.DataFrame, groups: pd.DataFrame, labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Tables of rating shares, averages and trends leave out the "most helpful" App Store
    # rows, which over-represent some ratings. Tables about what reviews say keep them.
    representative = representative_reviews(reviews)
    return {
        "app_review_stats.csv": app_review_stats(representative, groups),
        "rating_distribution.csv": rating_distribution(representative),
        "monthly_ratings.csv": monthly_ratings(representative),
        "nd_reviews.csv.gz": nd_review_table(reviews),
        "nd_rating_comparison.csv": nd_rating_comparison(representative),
        "nd_distinctive_terms.csv": nd_distinctive_terms(reviews),
        "nd_complaint_themes.csv": nd_complaint_themes(reviews, labels),
        "praised_features.csv": praised_features(core_english_reviews(representative, groups)).round(4),
    }


def main() -> None:
    reviews = prepare(load_review_corpus(), load_app_names(), frozenset(load_excluded_app_keys()))
    groups = pd.read_csv(COMPETITOR_APPS_CSV, usecols=["app_key", "group"]).drop_duplicates("app_key")
    labels = pd.read_csv(COMPLAINT_LABELS_CSV, dtype={"review_id": str})

    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    (DASHBOARD_DIR / "corpus_summary.json").write_text(json.dumps(corpus_summary(reviews), indent=2) + "\n")
    for file_name, table in build_tables(reviews, groups, labels).items():
        table.to_csv(DASHBOARD_DIR / file_name, index=False)
        print(f"  {file_name}: {len(table):,} rows")
    print(f"Saved to {DASHBOARD_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
