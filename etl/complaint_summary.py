"""Turn per-review complaint themes into per-app and market-wide tables.

Two market views are reported side by side because they answer different
questions and can disagree:

- pooled share: of all bad reviews, how many are about this theme. A few apps
  with thousands of reviews dominate it.
- mean app share: the typical app's share for this theme, every app counting
  once. This is the one to quote for "what do competitors get wrong".
"""

from __future__ import annotations

import pandas as pd

from etl.complaint_themes import MIN_CONFIDENCE, THEME_UNCERTAIN

QUOTES_PER_THEME = 3
MAX_QUOTE_LENGTH = 300
QUOTE_SEPARATOR = " || "
ELLIPSIS = "..."

# An app needs this many classified bad reviews before its theme shares are
# stable enough to average into the market view (1 review = 5 points at n=20).
MIN_APP_BAD_REVIEWS_FOR_MARKET = 20

# Pre-installed OS tools. Their reviews are mostly about the phone, not a
# product people chose, so they are reported per app but kept out of the
# market view.
PLATFORM_BUILT_IN_APP_KEYS = frozenset({"play:com.google.android.apps.wellbeing"})

APP_SUMMARY_COLUMNS = ["app_key", "app_name", "theme", "n_reviews", "app_bad_reviews", "share", "example_quotes"]
MARKET_SUMMARY_COLUMNS = ["theme", "n_reviews", "pooled_share", "mean_app_share", "n_apps"]


def assign_themes(bad_reviews: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Join reviews to Jev's answers; low-confidence answers become "uncertain"
    so they cannot quietly inflate a real theme."""
    classified = bad_reviews.merge(labels, on="review_id", how="inner")
    is_confident = classified["jev_confidence"] >= MIN_CONFIDENCE
    classified["theme"] = classified["jev_label"].where(is_confident, THEME_UNCERTAIN)
    return classified


def shorten_quote(body: str) -> str:
    if len(body) <= MAX_QUOTE_LENGTH:
        return body
    return body[: MAX_QUOTE_LENGTH - len(ELLIPSIS)] + ELLIPSIS


def example_quotes(theme_reviews: pd.DataFrame) -> str:
    most_confident = theme_reviews.sort_values("jev_confidence", ascending=False).head(QUOTES_PER_THEME)
    return QUOTE_SEPARATOR.join(shorten_quote(body) for body in most_confident["body"])


def summarise_by_app(classified: pd.DataFrame, app_names: dict[str, str]) -> pd.DataFrame:
    """One row per app and theme: count, share of that app's bad reviews, example quotes."""
    rows = []
    for app_key, app_reviews in classified.groupby("app_key"):
        for theme, theme_reviews in app_reviews.groupby("theme"):
            rows.append({
                "app_key": app_key,
                "app_name": app_names.get(app_key, app_key),
                "theme": theme,
                "n_reviews": len(theme_reviews),
                "app_bad_reviews": len(app_reviews),
                "share": round(len(theme_reviews) / len(app_reviews), 3),
                "example_quotes": example_quotes(theme_reviews),
            })
    summary = pd.DataFrame(rows, columns=APP_SUMMARY_COLUMNS)
    return summary.sort_values(["app_key", "n_reviews"], ascending=[True, False], ignore_index=True)


def summarise_market(
    app_summary: pd.DataFrame,
    min_app_bad_reviews: int = MIN_APP_BAD_REVIEWS_FOR_MARKET,
    excluded_app_keys: frozenset[str] = PLATFORM_BUILT_IN_APP_KEYS,
) -> pd.DataFrame:
    """One row per theme across competitors: pooled share and mean per-app share."""
    is_included = (
        (app_summary["app_bad_reviews"] >= min_app_bad_reviews)
        & ~app_summary["app_key"].isin(excluded_app_keys)
    )
    included = app_summary[is_included]
    if included.empty:
        return pd.DataFrame(columns=MARKET_SUMMARY_COLUMNS)

    # An app with no reviews for a theme has a 0% share; without the explicit
    # zeros the mean would be taken only over apps that have the complaint.
    app_shares = included.pivot_table(index="app_key", columns="theme", values="share", fill_value=0.0)
    theme_counts = included.groupby("theme")["n_reviews"].sum()

    market = pd.DataFrame({
        "n_reviews": theme_counts,
        "pooled_share": (theme_counts / theme_counts.sum()).round(3),
        "mean_app_share": app_shares.mean().round(3),
    })
    market["n_apps"] = len(app_shares)
    market = market.sort_values("mean_app_share", ascending=False).reset_index(names="theme")
    return market[MARKET_SUMMARY_COLUMNS]


SAMPLE_SEED = 42


def sample_per_app(reviews: pd.DataFrame, max_per_app: int | None, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """At most `max_per_app` randomly chosen reviews of each app.

    A random sample keeps each app's theme shares unbiased while bounding the
    cost of classifying apps that have thousands of bad reviews.
    """
    if max_per_app is None:
        return reviews
    shuffled = reviews.sample(frac=1, random_state=seed)
    return shuffled.groupby("app_key").head(max_per_app).sort_index()
