"""Compare our feature detection with the Lyngs et al. (2019) hand coding.

Two test sets, both scored on the study's four clusters:

1. The August 2018 store listings of every app the study coded (from
   scripts/build_lyngs_2018_snapshot.py): the text the coders had in front of
   them. The apps are split in two by a hash of their URL. The keyword rules
   are tuned on the development half only; the held-out half is the honest
   figure.
2. The current listings of the apps still in their store.

The LLM extractor's labels are scored on both sets when its output files exist.

    .venv/bin/python scripts/validate_features_against_lyngs.py            # fetch listings, then score
    .venv/bin/python scripts/validate_features_against_lyngs.py --offline  # score the saved listings
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
from google_play_scraper import app as fetch_play_app
from google_play_scraper.exceptions import GooglePlayScraperException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from etl.agreement import to_markdown  # noqa: E402
from etl.build_feature_matrix import derive_lyngs_clusters  # noqa: E402
from etl.validate_feature_classification import PredictionStatus, score_predictions  # noqa: E402
from llm.feature_flags import detect_features  # noqa: E402
from llm.feature_registry import HEURISTIC_FEATURES, HEURISTIC_TO_LYNGS, Feature  # noqa: E402
from llm.lyngs_coder import (  # noqa: E402
    COL_ERROR,
    COL_PREDICTED_FLAG,
    FEATURE_PRESENT,
    FOLD_DEVELOPMENT,
    FOLD_HELD_OUT,
    LYNGS_COLUMN_PREFIXES,
    fold_of,
)

SURVIVORSHIP_CSV = PROJECT_ROOT / "data" / "curated" / "survivorship_results.csv"
SNAPSHOT_2018_CSV = PROJECT_ROOT / "data" / "curated" / "lyngs_2018_store_snapshot.csv"
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"
LISTINGS_CSV = VALIDATION_DIR / "lyngs_survivor_listings.csv"
RESULTS_CSV = VALIDATION_DIR / "results" / "lyngs_survivors_regex.csv"
RESULTS_2018_CSV = VALIDATION_DIR / "results" / "lyngs_2018_listings_regex.csv"
LISTINGS_2018_CSV = VALIDATION_DIR / "lyngs_2018_listings.csv"
# Each predictions file is made by: python -m llm.feature_llm --apps <the listings file> --out <this file>
LLM_PREDICTIONS_CSV = VALIDATION_DIR / "lyngs_survivor_llm.csv"
LLM_RESULTS_CSV = VALIDATION_DIR / "results" / "lyngs_survivors_llm.csv"
LLM_PREDICTIONS_2018_CSV = VALIDATION_DIR / "lyngs_2018_llm.csv"
LLM_RESULTS_2018_CSV = VALIDATION_DIR / "results" / "lyngs_2018_listings_llm.csv"
# Made by llm/lyngs_coder.py on the held-out half, with examples from the development half only.
CODER_PREDICTIONS_CSV = VALIDATION_DIR / "lyngs_2018_coder.csv"
# The same run with --jev-first: Jev codes the apps it is confident about, gpt-5.5 the rest.
CODER_JEV_FIRST_PREDICTIONS_CSV = VALIDATION_DIR / "lyngs_2018_coder_jev_first.csv"
# --jev-first --jev-min-confidence 0: Jev codes every app.
CODER_JEV_ONLY_PREDICTIONS_CSV = VALIDATION_DIR / "lyngs_2018_coder_jev_only.csv"
# --jev-first --provider claude-cli: what refresh_all.py runs.
CODER_JEV_SONNET_PREDICTIONS_CSV = VALIDATION_DIR / "lyngs_2018_coder_jev_sonnet.csv"
COL_CODER = "coder"
CODER_RUNS: dict[str, Path] = {
    "gpt-5.5 codes every app": CODER_PREDICTIONS_CSV,
    "Jev first, gpt-5.5 for the apps Jev is unsure about": CODER_JEV_FIRST_PREDICTIONS_CSV,
    "Jev codes every app": CODER_JEV_ONLY_PREDICTIONS_CSV,
    "Jev first, Sonnet 5.5 for the apps Jev is unsure about (the pipeline's coder)": CODER_JEV_SONNET_PREDICTIONS_CSV,
}
CODER_RESULTS_CSV = VALIDATION_DIR / "results" / "lyngs_2018_listings_coder.csv"
LLM_STATUS_PRESENT = "present"
REPORT_MD = PROJECT_ROOT / "docs" / "lyngs_comparison.md"

STATUS_OPERATIONAL = "Operational"
STORE_GOOGLE_PLAY = "Google Play"
STORE_APP_STORE = "Apple App Store"
STORE_CHROME_WEB_STORE = "Chrome Web Store"
# Store names as the feature detector expects them.
DETECTOR_STORE = {STORE_GOOGLE_PLAY: "playstore", STORE_APP_STORE: "appstore", STORE_CHROME_WEB_STORE: "chromews"}

PLAY_ID_PATTERN = re.compile(r"id=([\w.]+)")
IOS_ID_PATTERN = re.compile(r"/id(\d+)")
META_DESCRIPTION_PATTERN = re.compile(r'<meta\s+property="og:description"\s+content="([^"]*)"', re.I)
# The full description sits in the first block after the "Overview" heading.
CHROME_OVERVIEW_PATTERN = re.compile(r"Overview</div></h2></div><div[^>]*><div[^>]*>(.*?)</div>", re.S)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"
LISTING_LANGUAGE = "en"
LISTING_COUNTRY = "us"
REQUEST_TIMEOUT_SECONDS = 20.0
PAUSE_BETWEEN_APPS_SECONDS = 0.3
BROWSER_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36"

LISTING_COLUMNS = ["app_key", "store", "title", "description"]
REPORT_COLUMNS = ["n_scored", "tp", "fp", "fn", "tn", "precision", "recall", "kappa", "accuracy",
                  "baseline_majority_accuracy"]


def play_description(url: str) -> str | None:
    package = PLAY_ID_PATTERN.search(url)
    if package is None:
        return None
    try:
        return fetch_play_app(package.group(1), lang=LISTING_LANGUAGE, country=LISTING_COUNTRY).get("description")
    except GooglePlayScraperException:
        return None


def ios_description(client: httpx.Client, url: str) -> str | None:
    app_id = IOS_ID_PATTERN.search(url)
    if app_id is None:
        return None
    # The study used the UK storefront; fall back to the US one for apps only listed there.
    for country in ("gb", LISTING_COUNTRY):
        response = client.get(ITUNES_LOOKUP_URL, params={"id": app_id.group(1), "country": country})
        results = response.json().get("results", []) if response.is_success else []
        if results:
            return results[0].get("description")
    return None


def chrome_description(client: httpx.Client, url: str) -> str | None:
    """The extension's summary plus its full "Overview" text."""
    response = client.get(url.split("?")[0])
    if not response.is_success:
        return None
    summary = META_DESCRIPTION_PATTERN.search(response.text)
    overview = CHROME_OVERVIEW_PATTERN.search(response.text)
    parts = [summary.group(1) if summary else "", HTML_TAG_PATTERN.sub(" ", overview.group(1)) if overview else ""]
    return html.unescape(" ".join(part for part in parts if part)) or None


def fetch_listings(apps: pd.DataFrame) -> pd.DataFrame:
    fetchers = {
        STORE_GOOGLE_PLAY: lambda client, url: play_description(url),
        STORE_APP_STORE: ios_description,
        STORE_CHROME_WEB_STORE: chrome_description,
    }
    rows = []
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True,
                      headers={"User-Agent": BROWSER_USER_AGENT}) as client:
        for app in apps.itertuples(index=False):
            description = fetchers[app.store](client, app.url)
            if description:
                rows.append({"app_key": app.url, "store": DETECTOR_STORE[app.store],
                             "title": app.title, "description": description})
            time.sleep(PAUSE_BETWEEN_APPS_SECONDS)
    return pd.DataFrame(rows, columns=LISTING_COLUMNS)


def listings_2018(apps: pd.DataFrame) -> pd.DataFrame:
    """The 2018 listing of every app the study coded (it excluded a few after screening)."""
    coded = apps[apps["Exclude"].isna()]
    snapshot = pd.read_csv(SNAPSHOT_2018_CSV, usecols=["url", "description_2018"]).dropna()
    merged = coded[["url", "store", "title"]].merge(snapshot, on="url")
    return pd.DataFrame({"app_key": merged["url"], "store": merged["store"].map(DETECTOR_STORE),
                         "title": merged["title"], "description": merged["description_2018"]})


def score_by_fold(apps: pd.DataFrame, listings: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Metrics for one set of predictions on the 2018 listings, one block of rows per fold."""
    folds = listings["app_key"].map(fold_of)
    blocks = []
    for fold in (FOLD_HELD_OUT, FOLD_DEVELOPMENT):
        fold_listings = listings[folds == fold]
        metrics = score(apps, fold_listings, predictions)
        metrics.insert(0, "apps", len(fold_listings))
        metrics.insert(0, "fold", fold)
        blocks.append(metrics)
    return pd.concat(blocks, ignore_index=True)


def lyngs_clusters(apps: pd.DataFrame) -> pd.DataFrame:
    """Long table (app_key, feature, expected_flag): a cluster is present when
    the study coded any feature in it."""
    rows = []
    for cluster, prefixes in LYNGS_COLUMN_PREFIXES.items():
        cluster_columns = [column for column in apps.columns if column.startswith(prefixes)]
        coded = apps[cluster_columns].apply(pd.to_numeric, errors="coerce")
        is_present = (coded == FEATURE_PRESENT).any(axis=1)
        rows.append(pd.DataFrame({"app_key": apps["url"], "feature": cluster.value,
                                  "expected_flag": is_present.astype(int)}))
    return pd.concat(rows, ignore_index=True)


def predicted_clusters(listings: pd.DataFrame) -> pd.DataFrame:
    no_website_text = pd.DataFrame(columns=["app_key", "website_text"])
    no_reviews = pd.DataFrame(columns=["app_key", "review_id", "review_text"])
    features = tuple(Feature(name) for name in HEURISTIC_FEATURES)
    flags = detect_features(listings, no_website_text, no_reviews, features)
    clusters = derive_lyngs_clusters(flags)
    return clusters.rename(columns={"flag": "predicted_flag"})[["app_key", "feature", "predicted_flag"]]


def llm_predicted_clusters(predictions_csv: Path) -> pd.DataFrame:
    """A cluster is present when the LLM asserts it, or any feature mapped to it, with a verified quote."""
    labels = pd.read_csv(predictions_csv)
    labels["predicted_flag"] = (labels["llm_status"] == LLM_STATUS_PRESENT).astype(int)
    clusters = []
    for cluster, features in HEURISTIC_TO_LYNGS.items():
        evidence_for_cluster = [cluster.value, *(feature.value for feature in features)]
        flags = labels[labels["feature"].isin(evidence_for_cluster)].groupby("app_key", as_index=False)["predicted_flag"].max()
        clusters.append(flags.assign(feature=cluster.value))
    return pd.concat(clusters, ignore_index=True)


def coder_predicted_clusters(predictions_csv: Path) -> pd.DataFrame:
    """The Lyngs coder's flags. An app whose call failed has no flag and is dropped, not scored as absent."""
    predictions = pd.read_csv(predictions_csv)
    return predictions[predictions[COL_ERROR].isna()][["app_key", "feature", COL_PREDICTED_FLAG]]


def score_coder_runs(apps: pd.DataFrame, listings: pd.DataFrame) -> pd.DataFrame | None:
    """Metrics of every coder run whose predictions exist, one block of rows per run."""
    scored = [score_coder(apps, listings, predictions_csv).assign(**{COL_CODER: label})
              for label, predictions_csv in CODER_RUNS.items() if predictions_csv.exists()]
    return pd.concat(scored, ignore_index=True) if scored else None


def score_coder(apps: pd.DataFrame, listings: pd.DataFrame, predictions_csv: Path) -> pd.DataFrame:
    predictions = coder_predicted_clusters(predictions_csv)
    coded_listings = listings[listings["app_key"].isin(predictions["app_key"])]
    metrics = score(apps, coded_listings, predictions)
    metrics.insert(0, "apps", len(coded_listings))
    metrics.insert(0, "fold", FOLD_HELD_OUT)
    return metrics


def score(apps: pd.DataFrame, listings: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    truth = lyngs_clusters(apps[apps["url"].isin(listings["app_key"])])
    joined = truth.merge(predictions, on=["app_key", "feature"], how="left")
    joined["prediction_status"] = PredictionStatus.OK.value
    joined["predicted_flag"] = joined["predicted_flag"].fillna(0).astype(int)
    return score_predictions(joined)


def llm_section(llm_metrics: pd.DataFrame | None) -> list[str]:
    if llm_metrics is None:
        return []
    return [
        "## LLM extractor on today's listings of the surviving apps",
        "",
        to_markdown(llm_metrics.set_index("feature")[REPORT_COLUMNS]),
        "",
    ]


def llm_2018_section(llm_metrics_2018: pd.DataFrame | None) -> list[str]:
    if llm_metrics_2018 is None:
        return []
    return [
        "## LLM extractor on the 2018 listings",
        "",
        "`llm/feature_llm.py` read the same descriptions. A cluster counts as present when the model",
        "asserts it, or a feature mapped to it, and its evidence quote appears in the listing. The",
        "model was not fitted to either half, but the feature definitions it is given were written",
        "after looking at the development half, so the held-out half is again the figure to quote.",
        "",
        *fold_section(llm_metrics_2018, FOLD_HELD_OUT, "Held-out half"),
        *fold_section(llm_metrics_2018, FOLD_DEVELOPMENT, "Development half"),
    ]


def coder_section(coder_metrics: pd.DataFrame | None) -> list[str]:
    if coder_metrics is None:
        return []
    return [
        "## Lyngs coder on the 2018 listings",
        "",
        "`llm/lyngs_coder.py` imitates the study rather than applying our own definitions: the model",
        "gets the study's codebook and, for each app, the 25 most similar apps the study coded with",
        "their codes. Only the held-out half was coded, and its examples came from the development",
        "half alone, so no held-out app or code was seen.",
        "",
        "Jev (`llm/jev_client.py`) answers yes/no with a probability and costs about 7 US cents for",
        "this half, against tens of dollars for gpt-5.5. With `--jev-first` it codes the apps where",
        "it is at least 0.5 confident on all four clusters and gpt-5.5 codes the rest.",
        "",
        *[line for label, run_metrics in coder_metrics.groupby(COL_CODER, sort=False)
          for line in fold_section(run_metrics, FOLD_HELD_OUT, f"Held-out half, {label}")],
    ]


def fold_section(metrics_2018: pd.DataFrame, fold: str, heading: str) -> list[str]:
    fold_metrics = metrics_2018[metrics_2018["fold"] == fold]
    return [
        f"### {heading} ({int(fold_metrics['apps'].iloc[0])} apps)",
        "",
        to_markdown(fold_metrics.set_index("feature")[REPORT_COLUMNS]),
        "",
    ]


def write_report(metrics_2018: pd.DataFrame, llm_metrics_2018: pd.DataFrame | None,
                 coder_metrics: pd.DataFrame | None, metrics: pd.DataFrame, llm_metrics: pd.DataFrame | None,
                 listings: pd.DataFrame, n_survivors: int) -> None:
    by_store = listings["store"].value_counts().to_dict()
    table = metrics.set_index("feature")[REPORT_COLUMNS]
    REPORT_MD.write_text("\n".join([
        "# Does our feature detection match Lyngs et al. (2019)?",
        "",
        "Generated by `scripts/validate_features_against_lyngs.py`.",
        "",
        "Every table compares our four Lyngs clusters with the clusters the study's authors coded by hand.",
        "",
        "## Keyword rules on the 2018 listings",
        "",
        "The study's own August 2018 store scrape gives the listing text its coders saw. The apps are",
        "split in half by a hash of their URL. The keyword rules were tuned on the development half;",
        "the held-out half was scored afterwards and is the figure to quote.",
        "",
        *fold_section(metrics_2018, FOLD_HELD_OUT, "Held-out half"),
        *fold_section(metrics_2018, FOLD_DEVELOPMENT, "Development half (tuned on, so optimistic)"),
        *llm_2018_section(llm_metrics_2018),
        *coder_section(coder_metrics),
        "## Keyword rules on today's listings of the surviving apps",
        "",
        f"Of the {n_survivors} apps from the study that are still listed, a current store description",
        f"could be fetched for {len(listings)} ({by_store}). Half of these apps are in the development",
        "half above, so this table is partly in-sample.",
        "",
        to_markdown(table),
        "",
        *llm_section(llm_metrics),
        "Limits: the study coded what an app *does* (from using it) while we read what its listing",
        "*says*, so features a listing never mentions (a blocker's praise or blame messages, for",
        "example) cannot be found; and today's listings describe apps that have changed since 2018.",
        "",
    ]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="score the saved listings without fetching")
    args = parser.parse_args()

    apps = pd.read_csv(SURVIVORSHIP_CSV)
    survivors = apps[apps["Status"] == STATUS_OPERATIONAL]
    if not args.offline:
        fetch_listings(survivors).to_csv(LISTINGS_CSV, index=False)
    listings = pd.read_csv(LISTINGS_CSV)

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    listings_from_2018 = listings_2018(apps)
    listings_from_2018.to_csv(LISTINGS_2018_CSV, index=False)
    metrics_2018 = score_by_fold(apps, listings_from_2018, predicted_clusters(listings_from_2018))
    metrics_2018.to_csv(RESULTS_2018_CSV, index=False)
    metrics = score(apps, listings, predicted_clusters(listings))
    metrics.to_csv(RESULTS_CSV, index=False)

    llm_metrics_2018 = None
    if LLM_PREDICTIONS_2018_CSV.exists():
        llm_metrics_2018 = score_by_fold(apps, listings_from_2018, llm_predicted_clusters(LLM_PREDICTIONS_2018_CSV))
        llm_metrics_2018.to_csv(LLM_RESULTS_2018_CSV, index=False)
    coder_metrics = score_coder_runs(apps, listings_from_2018)
    if coder_metrics is not None:
        coder_metrics.to_csv(CODER_RESULTS_CSV, index=False)
    llm_metrics = None
    if LLM_PREDICTIONS_CSV.exists():
        llm_metrics = score(apps, listings, llm_predicted_clusters(LLM_PREDICTIONS_CSV))
        llm_metrics.to_csv(LLM_RESULTS_CSV, index=False)

    write_report(metrics_2018, llm_metrics_2018, coder_metrics, metrics, llm_metrics, listings, len(survivors))
    fold_columns = ["fold", "feature", *REPORT_COLUMNS]
    for table in (metrics_2018[fold_columns], llm_metrics_2018, coder_metrics, metrics, llm_metrics):
        if table is not None:
            print(table[[column for column in fold_columns if column in table.columns]].to_string(index=False))
    print(f"Saved: {REPORT_MD.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
