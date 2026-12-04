"""Combine regex flags (and LLM labels, when present) into the feature matrix.

Inputs, read from ``--in-dir`` by their registry file names only:
    features_heuristic.csv   required, from ``llm.feature_flags``
    features_llm.csv         optional, from ``llm.feature_llm``
    features_lyngs_coder.csv optional, from ``llm.lyngs_coder``: the four Lyngs clusters only

For a Lyngs cluster the coder's label wins, then the LLM's, then the one derived
from the regex features: that is their order of agreement with the study's hand
coding (docs/lyngs_comparison.md).

Outputs, written to ``--out-dir``:
    features_long.csv                 one row per (app, feature) with its source
    features_matrix_flags.csv         apps x features: 1 present, 0 no evidence found, blank unknown
    features_matrix_confidence.csv    apps x features
    features_matrix_review_hits.csv   apps x features
    features_bundle.csv               the long table + app metadata + sentiment (needs --apps-csv)

A blank cell means "not evaluated" (no listing text, or the LLM call failed).
It is not the same as 0, and consumers must not fill it with 0.

Example:
    python -m etl.build_feature_matrix --in-dir data/curated --out-dir data/curated \
        --apps-csv data/curated/apps_all_clean.csv --sent-csv data/curated/app_sentiment.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llm.feature_llm import load_llm_features
from llm.feature_registry import (
    ALL_FEATURES,
    COL_APP_KEY,
    COL_CONFIDENCE,
    COL_FEATURE,
    COL_FLAG,
    COL_LLM_CONFIDENCE,
    COL_LLM_FLAG,
    COL_LLM_STATUS,
    COL_REVIEW_HITS,
    COL_SOURCE,
    FEATURES_BUNDLE_CSV,
    FEATURES_HEURISTIC_CSV,
    FEATURES_LLM_CSV,
    FEATURES_LONG_CSV,
    FEATURES_LYNGS_CODER_CSV,
    FEATURES_MATRIX_CONFIDENCE_CSV,
    FEATURES_MATRIX_FLAGS_CSV,
    FEATURES_MATRIX_REVIEW_HITS_CSV,
    FLAG_ABSENT,
    FLAG_PRESENT,
    HEURISTIC_FEATURES,
    HEURISTIC_TO_LYNGS,
    LLM_JUDGEMENT_STATUSES,
    LYNGS_CLUSTERS,
    FlagSource,
)
from llm.lyngs_coder import COL_PREDICTED_FLAG

LONG_COLUMNS: tuple[str, ...] = (COL_APP_KEY, COL_FEATURE, COL_FLAG, COL_CONFIDENCE, COL_REVIEW_HITS, COL_SOURCE)
FEATURE_KEY: list[str] = [COL_APP_KEY, COL_FEATURE]

BUNDLE_APP_COLUMNS: tuple[str, ...] = (
    "store",
    "title",
    "rating_avg",
    "rating_count",
    "installs_or_users",
    "relevance_score",
)

COL_SENTIMENT_WEIGHT = "n_reviews"
SENTIMENT_COUNT_COLUMNS: tuple[str, ...] = ("n_reviews", "n_nd")
SENTIMENT_MEAN_COLUMNS: tuple[str, ...] = ("avg_rating", "mean_compound", "pct_positive", "pct_negative")

DEFAULT_MIN_CONFIDENCE = 0.0


def load_heuristic_long(in_dir: Path, min_confidence: float) -> pd.DataFrame:
    """Regex rows in the long schema. A present flag whose confidence is under
    the threshold is downgraded to 0; unknown stays unknown."""
    path = in_dir / FEATURES_HEURISTIC_CSV
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m llm.feature_flags` first")
    table = pd.read_csv(path, dtype={COL_FLAG: "Int64"})
    table = table[table[COL_FEATURE].isin(HEURISTIC_FEATURES)].copy()
    below_threshold = (table[COL_FLAG] == FLAG_PRESENT) & (table[COL_CONFIDENCE] < min_confidence)
    table.loc[below_threshold, COL_FLAG] = FLAG_ABSENT
    table[COL_SOURCE] = FlagSource.HEURISTIC.value
    return table[list(LONG_COLUMNS)]


def derive_lyngs_clusters(heuristic: pd.DataFrame) -> pd.DataFrame:
    """Lyngs cluster rows as the OR of their mapped regex features.

    ``max`` over nullable flags gives 1 if any mapped feature is present, 0 if
    all were evaluated and absent, and <NA> if none could be evaluated.
    """
    derived: list[pd.DataFrame] = []
    for cluster, features in HEURISTIC_TO_LYNGS.items():
        mapped = heuristic[heuristic[COL_FEATURE].isin([feature.value for feature in features])]
        cluster_rows = mapped.groupby(COL_APP_KEY, as_index=False).agg(
            {COL_FLAG: "max", COL_CONFIDENCE: "max", COL_REVIEW_HITS: "max"}
        )
        cluster_rows[COL_FEATURE] = cluster.value
        cluster_rows[COL_SOURCE] = FlagSource.HEURISTIC_DERIVED.value
        derived.append(cluster_rows[list(LONG_COLUMNS)])
    return pd.concat(derived, ignore_index=True)


def load_llm_long(in_dir: Path) -> pd.DataFrame:
    """LLM judgements in the long schema. Error and unverified rows are left
    out, so they fall back to the regex row instead of becoming a false 0."""
    path = in_dir / FEATURES_LLM_CSV
    empty = pd.DataFrame(columns=list(LONG_COLUMNS))
    if not path.exists():
        return empty
    latest = load_llm_features(path)
    judged = latest[latest[COL_LLM_STATUS].isin(LLM_JUDGEMENT_STATUSES) & latest[COL_FEATURE].isin(ALL_FEATURES)]
    if judged.empty:
        return empty
    return pd.DataFrame(
        {
            COL_APP_KEY: judged[COL_APP_KEY],
            COL_FEATURE: judged[COL_FEATURE],
            COL_FLAG: judged[COL_LLM_FLAG],
            COL_CONFIDENCE: judged[COL_LLM_CONFIDENCE],
            COL_REVIEW_HITS: pd.NA,
            COL_SOURCE: FlagSource.LLM.value,
        }
    )


def load_lyngs_coder_long(in_dir: Path) -> pd.DataFrame:
    """Lyngs coder labels in the long schema. Apps whose call failed have no
    flag and are left out, so they fall back to the next source."""
    path = in_dir / FEATURES_LYNGS_CODER_CSV
    if not path.exists():
        return pd.DataFrame(columns=list(LONG_COLUMNS))
    coded = pd.read_csv(path).dropna(subset=[COL_PREDICTED_FLAG])
    coded = coded[coded[COL_FEATURE].isin(LYNGS_CLUSTERS)]
    return pd.DataFrame(
        {
            COL_APP_KEY: coded[COL_APP_KEY],
            COL_FEATURE: coded[COL_FEATURE],
            COL_FLAG: coded[COL_PREDICTED_FLAG].astype("Int64"),
            COL_CONFIDENCE: pd.NA,
            COL_REVIEW_HITS: pd.NA,
            COL_SOURCE: FlagSource.LYNGS_CODER.value,
        }
    )


def combine_sources(base: pd.DataFrame, preferred: pd.DataFrame) -> pd.DataFrame:
    """A preferred judgement replaces the base flag for the same (app, feature)
    but keeps the base review-hit count, which only the regex pass produces."""
    if preferred.empty:
        return base
    review_hits = base.set_index(FEATURE_KEY)[COL_REVIEW_HITS]
    preferred = preferred.drop(columns=COL_REVIEW_HITS).join(review_hits, on=FEATURE_KEY)
    combined = pd.concat([base, preferred[list(LONG_COLUMNS)]], ignore_index=True)
    return combined.drop_duplicates(FEATURE_KEY, keep="last")


def complete_app_feature_grid(long: pd.DataFrame, app_keys: list[str]) -> pd.DataFrame:
    """Guarantee one row per (app, registry feature), unknown where nothing was
    evaluated, so every app appears in every output and gap tables can join."""
    grid = pd.MultiIndex.from_product([app_keys, ALL_FEATURES], names=FEATURE_KEY).to_frame(index=False)
    completed = grid.merge(long, on=FEATURE_KEY, how="left")
    completed[COL_FLAG] = completed[COL_FLAG].astype("Int64")
    completed[COL_REVIEW_HITS] = completed[COL_REVIEW_HITS].astype("Int64")
    return completed[list(LONG_COLUMNS)]


def build_long_table(in_dir: Path, min_confidence: float, app_keys: list[str] | None) -> pd.DataFrame:
    heuristic = load_heuristic_long(in_dir, min_confidence)
    with_clusters = pd.concat([heuristic, derive_lyngs_clusters(heuristic)], ignore_index=True)
    combined = combine_sources(combine_sources(with_clusters, load_llm_long(in_dir)), load_lyngs_coder_long(in_dir))
    all_app_keys = app_keys if app_keys is not None else sorted(combined[COL_APP_KEY].unique())
    return complete_app_feature_grid(combined, all_app_keys)


def pivot_feature_values(long: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Apps x features, with ``app_key`` as a real column and no fill value."""
    matrix = long.pivot(index=COL_APP_KEY, columns=COL_FEATURE, values=value_column)
    return matrix.reindex(columns=list(ALL_FEATURES)).reset_index()


def collapse_sentiment_to_app(sentiment: pd.DataFrame) -> pd.DataFrame:
    """One sentiment row per app: counts are summed across countries and means
    are weighted by review count (a plain mean of means would let a country
    with three reviews count as much as one with three thousand)."""
    counts = [c for c in SENTIMENT_COUNT_COLUMNS if c in sentiment.columns]
    means = [c for c in SENTIMENT_MEAN_COLUMNS if c in sentiment.columns]
    if COL_SENTIMENT_WEIGHT not in counts:
        return sentiment[[COL_APP_KEY, *means]].groupby(COL_APP_KEY, as_index=False).mean()
    weighted = sentiment[[COL_APP_KEY, *counts]].copy()
    for column in means:
        weighted[column] = sentiment[column] * sentiment[COL_SENTIMENT_WEIGHT]
    per_app = weighted.groupby(COL_APP_KEY, as_index=False).sum(min_count=1)
    for column in means:
        per_app[column] = per_app[column] / per_app[COL_SENTIMENT_WEIGHT]
    return per_app


def load_app_sentiment(sentiment_csv: Path | None) -> pd.DataFrame | None:
    if sentiment_csv is None or not sentiment_csv.exists():
        return None
    return collapse_sentiment_to_app(pd.read_csv(sentiment_csv))


def build_bundle(long: pd.DataFrame, apps: pd.DataFrame, sentiment: pd.DataFrame | None) -> pd.DataFrame:
    app_columns = [COL_APP_KEY, *(c for c in BUNDLE_APP_COLUMNS if c in apps.columns)]
    bundle = long.merge(apps[app_columns], on=COL_APP_KEY, how="left")
    if sentiment is None:
        return bundle
    return bundle.merge(sentiment, on=COL_APP_KEY, how="left")


def load_apps(apps_csv: Path | None) -> pd.DataFrame | None:
    if apps_csv is None or not apps_csv.exists():
        return None
    return pd.read_csv(apps_csv).drop_duplicates(COL_APP_KEY)


def write_outputs(long: pd.DataFrame, apps: pd.DataFrame | None, sentiment: pd.DataFrame | None, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / FEATURES_LONG_CSV, index=False)
    pivot_feature_values(long, COL_FLAG).to_csv(out_dir / FEATURES_MATRIX_FLAGS_CSV, index=False)
    pivot_feature_values(long, COL_CONFIDENCE).to_csv(out_dir / FEATURES_MATRIX_CONFIDENCE_CSV, index=False)
    pivot_feature_values(long, COL_REVIEW_HITS).to_csv(out_dir / FEATURES_MATRIX_REVIEW_HITS_CSV, index=False)
    print(f"[features-matrix] wrote long table and 3 matrices for {long[COL_APP_KEY].nunique()} apps -> {out_dir}")
    if apps is None:
        print(f"[features-matrix] no --apps-csv: skipped {FEATURES_BUNDLE_CSV}")
        return
    build_bundle(long, apps, sentiment).to_csv(out_dir / FEATURES_BUNDLE_CSV, index=False)
    print(f"[features-matrix] wrote {FEATURES_BUNDLE_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine feature flags into matrices and a bundle.")
    parser.add_argument("--in-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help="Regex flags below this confidence count as not flagged.",
    )
    # Accepted and ignored so the existing scripts/refresh_all.py call keeps
    # working: requiring review hits made every app without linked reviews
    # (all iOS and Chrome apps) unflaggable. Remove once refresh_all stops
    # passing it.
    parser.add_argument("--min-review-hits", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--apps-csv", default=None, type=Path, help="Apps CSV; lists every app and enables the bundle.")
    parser.add_argument("--sent-csv", default=None, type=Path, help="Per-app sentiment CSV (optional).")
    args = parser.parse_args()

    apps = load_apps(args.apps_csv)
    app_keys = None if apps is None else apps[COL_APP_KEY].tolist()
    long = build_long_table(args.in_dir, args.min_confidence, app_keys)
    write_outputs(long, apps, load_app_sentiment(args.sent_csv), args.out_dir)


if __name__ == "__main__":
    main()
