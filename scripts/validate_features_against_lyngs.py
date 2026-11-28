"""Compare our feature detection with the Lyngs et al. (2019) hand coding.

The earlier check used 14 apps that the LLM prompt had been tuned on. This one
uses every app from the original study that is still in its store: it fetches
each app's current listing, runs the regex feature flags on it, derives the
four Lyngs clusters, and scores them against the clusters the study coded.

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
from llm.feature_registry import HEURISTIC_FEATURES, HEURISTIC_TO_LYNGS, Feature, LyngsCluster  # noqa: E402

SURVIVORSHIP_CSV = PROJECT_ROOT / "data" / "curated" / "survivorship_results.csv"
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"
LISTINGS_CSV = VALIDATION_DIR / "lyngs_survivor_listings.csv"
RESULTS_CSV = VALIDATION_DIR / "results" / "lyngs_survivors_regex.csv"
# Made by: python -m llm.feature_llm --apps data/validation/lyngs_survivor_listings.csv --out <this file>
LLM_PREDICTIONS_CSV = VALIDATION_DIR / "lyngs_survivor_llm.csv"
LLM_RESULTS_CSV = VALIDATION_DIR / "results" / "lyngs_survivors_llm.csv"
LLM_STATUS_PRESENT = "present"
REPORT_MD = PROJECT_ROOT / "docs" / "lyngs_comparison.md"

STATUS_OPERATIONAL = "Operational"
STORE_GOOGLE_PLAY = "Google Play"
STORE_APP_STORE = "Apple App Store"
STORE_CHROME_WEB_STORE = "Chrome Web Store"
# Store names as the feature detector expects them.
DETECTOR_STORE = {STORE_GOOGLE_PLAY: "playstore", STORE_APP_STORE: "appstore", STORE_CHROME_WEB_STORE: "chromews"}

# Column-name prefixes in the study's coding sheet -> cluster.
LYNGS_COLUMN_PREFIXES: dict[LyngsCluster, tuple[str, ...]] = {
    LyngsCluster.BLOCK_REMOVAL: ("Block", "Feature min", "Blacklist", "Whitelist"),
    LyngsCluster.SELF_TRACKING: ("Self-tracking",),
    LyngsCluster.GOAL_ADVANCEMENT: ("Goal-advancement",),
    LyngsCluster.REWARD_PUNISHMENT: ("Reward/punish",),
}
FEATURE_PRESENT = 1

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


def llm_predicted_clusters() -> pd.DataFrame:
    """A cluster is present when the LLM asserts it, or any feature mapped to it, with a verified quote."""
    labels = pd.read_csv(LLM_PREDICTIONS_CSV)
    labels["predicted_flag"] = (labels["llm_status"] == LLM_STATUS_PRESENT).astype(int)
    clusters = []
    for cluster, features in HEURISTIC_TO_LYNGS.items():
        evidence_for_cluster = [cluster.value, *(feature.value for feature in features)]
        flags = labels[labels["feature"].isin(evidence_for_cluster)].groupby("app_key", as_index=False)["predicted_flag"].max()
        clusters.append(flags.assign(feature=cluster.value))
    return pd.concat(clusters, ignore_index=True)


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
        "## LLM extractor on the same apps",
        "",
        "`llm/feature_llm.py` read the same descriptions. A cluster counts as present when the model",
        "asserts it, or a feature mapped to it, and its evidence quote appears in the listing.",
        "",
        to_markdown(llm_metrics.set_index("feature")[REPORT_COLUMNS]),
        "",
    ]


def write_report(metrics: pd.DataFrame, llm_metrics: pd.DataFrame | None, listings: pd.DataFrame,
                 n_survivors: int) -> None:
    by_store = listings["store"].value_counts().to_dict()
    table = metrics.set_index("feature")[REPORT_COLUMNS]
    REPORT_MD.write_text("\n".join([
        "# Does our feature detection match Lyngs et al. (2019)?",
        "",
        "Generated by `scripts/validate_features_against_lyngs.py`.",
        "",
        f"Of the {n_survivors} apps from the study that are still listed, a current store description",
        f"could be fetched for {len(listings)} ({by_store}). The regex feature flags were run on each",
        "description and rolled up into the study's four clusters, then compared with the clusters the",
        "study's authors coded by hand.",
        "",
        "## Keyword rules",
        "",
        to_markdown(table),
        "",
        *llm_section(llm_metrics),
        "Read with these limits in mind: the study coded the apps in 2018 and listings have changed since;",
        "the study coded what an app *does* (from using it), while we read what its listing *says*; and",
        "the `distraction_removal` and `usage_limits` patterns were added after reading the misses on",
        "these same apps, so the block/removal row is partly in-sample.",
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

    metrics = score(apps, listings, predicted_clusters(listings))
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(RESULTS_CSV, index=False)

    llm_metrics = None
    if LLM_PREDICTIONS_CSV.exists():
        llm_metrics = score(apps, listings, llm_predicted_clusters())
        llm_metrics.to_csv(LLM_RESULTS_CSV, index=False)

    write_report(metrics, llm_metrics, listings, len(survivors))
    print(metrics[["feature", *REPORT_COLUMNS]].to_string(index=False))
    if llm_metrics is not None:
        print(llm_metrics[["feature", *REPORT_COLUMNS]].to_string(index=False))
    print(f"Saved: {REPORT_MD.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
