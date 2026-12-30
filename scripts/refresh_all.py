"""Run the whole pipeline: scrape -> clean -> reviews -> features -> dashboard tables.

    python scripts/refresh_all.py --dry-run            # print every command, run nothing
    python scripts/refresh_all.py --discover           # full refresh, searching the stores for new apps
    python scripts/refresh_all.py --from features      # rebuild from existing scrapes onward
    python scripts/refresh_all.py --only dashboard     # just the dashboard tables

Each step is one command, so any step can also be run by hand; --dry-run shows them.
Steps that call a paid API are off unless asked for (--use-llm, --classify-complaints).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = PROJECT_ROOT / "data" / "curated"

FULL_DUMP_JSONL = PROJECT_ROOT / "data" / "input" / "full_dump.jsonl"
APPS_ALL_CSV = CURATED_DIR / "apps_all.csv"
APPS_CLEAN_CSV = CURATED_DIR / "apps_all_clean.csv"
APPS_DROPPED_CSV = CURATED_DIR / "apps_dropped.csv"
WEBSITES_CSV = CURATED_DIR / "websites.csv"
# The fresh scrape; etl/review_corpus.py merges it into the committed corpus.
REVIEWS_LATEST_CSV = CURATED_DIR / "reviews_latest.csv"
# Play reviews newer than the archive, added to by every play-reviews step.
PLAY_REVIEWS_CSV = CURATED_DIR / "play_reviews.csv.gz"
FEATURES_LLM_CSV = CURATED_DIR / "features_llm.csv"
FEATURES_LYNGS_CODER_CSV = CURATED_DIR / "features_lyngs_coder.csv"
APP_TAXONOMY_CSV = CURATED_DIR / "app_taxonomy.csv"
FEATURES_FINE_CSV = CURATED_DIR / "features_fine.csv"

STEP_SCRAPE = "scrape"
STEP_NORMALIZE = "normalize"
STEP_CLEAN = "clean"
STEP_APP_TAXONOMY = "app-taxonomy"
STEP_APP_SCOPE = "app-scope"
STEP_WEBSITES = "websites"
STEP_SCREENSHOTS = "screenshots"
STEP_REVIEWS = "reviews"
STEP_PLAY_REVIEWS = "play-reviews"
STEP_FEATURES = "features"
STEP_FEATURES_LLM = "features-llm"
STEP_FEATURES_LYNGS_CODER = "features-lyngs-coder"
STEP_FEATURES_FINE = "features-fine"
STEP_FEATURE_MATRIX = "feature-matrix"
STEP_COMPLAINTS = "complaints"
STEP_DASHBOARD = "dashboard"
STEP_PRICING = "pricing"
STEP_PRICING_SUMMARY = "pricing-summary"
STEP_FEATURE_GAP = "feature-gap"
STEP_SURVIVAL_MODEL = "survival-model"
STEP_FINE_FEATURE_OUTCOMES = "fine-feature-outcomes"

DEFAULT_STORES = "play,ios"
DEFAULT_COUNTRIES = "au,us"
DEFAULT_LANGS = "en"
PLAY_UPDATE_STORE = "play"
# Every Play review in the archive came from the AU storefront in English; asking
# other storefronts mostly returns the same reviews again.
PLAY_UPDATE_COUNTRY = "au"
PLAY_UPDATE_LANG = "en"
DEFAULT_MAX_REVIEWS_PER_APP = 2000
# 0 keeps every review; a positive value silently discards older ones.
KEEP_ALL_REVIEWS = 0


@dataclass(frozen=True)
class Step:
    name: str
    command: list[str]


def python_module(module: str, *arguments: object) -> list[str]:
    return [sys.executable, "-m", module, *map(str, arguments)]


def python_script(script: str, *arguments: object) -> list[str]:
    return [sys.executable, script, *map(str, arguments)]


def build_steps(args: argparse.Namespace) -> list[Step]:
    scrape = python_module("scrapers.scrape_pipeline", "full", "--out", FULL_DUMP_JSONL)
    if args.discover:
        scrape.append("--discover")

    complaints = python_script("scripts/analyze_competitor_complaints.py")
    if not args.classify_complaints:
        complaints.append("--summary-only")

    # The app-type labels decide which apps are relevant at all. They read the website text, so they run
    # straight after the website scrape and before everything else that reads the app list.
    taxonomy_steps = [
        Step(STEP_APP_TAXONOMY, python_module("llm.app_taxonomy", "--apps", APPS_CLEAN_CSV, "--web", WEBSITES_CSV,
                                              "--out", APP_TAXONOMY_CSV)),
        Step(STEP_APP_SCOPE, python_module("etl.app_scope", "--apps", APPS_CLEAN_CSV, "--dropped", APPS_DROPPED_CSV,
                                           "--taxonomy", APP_TAXONOMY_CSV)),
    ] if args.use_llm else []
    steps = [
        Step(STEP_SCRAPE, scrape),
        Step(STEP_NORMALIZE, python_script("etl/normalize_apps.py", "--in", FULL_DUMP_JSONL, "--out", APPS_ALL_CSV)),
        Step(STEP_CLEAN, python_module("etl.clean_apps", "--in", APPS_ALL_CSV, "--out", APPS_CLEAN_CSV,
                                       "--out-dropped", APPS_DROPPED_CSV)),
        Step(STEP_WEBSITES, python_module("etl.scrape_websites", "--apps", APPS_CLEAN_CSV, "--out", WEBSITES_CSV,
                                          "--resume")),
        Step(STEP_SCREENSHOTS, python_module("scrapers.screenshots")),
        *taxonomy_steps,
        Step(STEP_REVIEWS, python_module(
            "scrapers.reviews_pipeline", "all", "--in", APPS_CLEAN_CSV, "--out-csv", REVIEWS_LATEST_CSV,
            "--stores", args.stores, "--countries", args.countries, "--langs", args.langs,
            "--max-per-app", args.max_per_app, "--since-days", KEEP_ALL_REVIEWS)),
        Step(STEP_PLAY_REVIEWS, python_module(
            "scrapers.reviews_pipeline", "all", "--only-new", "--stores", PLAY_UPDATE_STORE,
            "--in", APPS_CLEAN_CSV, "--out-csv", PLAY_REVIEWS_CSV, "--countries", PLAY_UPDATE_COUNTRY, "--langs", PLAY_UPDATE_LANG,
            "--max-per-app", args.max_per_app)),
        Step(STEP_FEATURES, python_module("llm.feature_flags", "--feature", "all", "--apps", APPS_CLEAN_CSV,
                                          "--web", WEBSITES_CSV, "--out-dir", CURATED_DIR)),
    ]
    if args.use_llm:
        steps.append(Step(STEP_FEATURES_LLM, python_module(
            "llm.feature_llm", "--apps", APPS_CLEAN_CSV, "--web", WEBSITES_CSV, "--out", FEATURES_LLM_CSV, "--resume")))
        steps.append(Step(STEP_FEATURES_LYNGS_CODER, python_module(
            "llm.lyngs_coder", "--apps", APPS_CLEAN_CSV, "--web", WEBSITES_CSV, "--out", FEATURES_LYNGS_CODER_CSV,
            "--jev-first")))
        steps.append(Step(STEP_FEATURES_FINE, python_module(
            "llm.fine_features", "--apps", APPS_CLEAN_CSV, "--web", WEBSITES_CSV, "--out", FEATURES_FINE_CSV)))
    steps += [
        Step(STEP_FEATURE_MATRIX, python_module("etl.build_feature_matrix", "--in-dir", CURATED_DIR,
                                                "--out-dir", CURATED_DIR, "--apps-csv", APPS_CLEAN_CSV)),
        Step(STEP_COMPLAINTS, complaints),
        Step(STEP_DASHBOARD, python_module("etl.build_dashboard_tables")),
        Step(STEP_PRICING, python_module("scrapers.pricing")),
        Step(STEP_PRICING_SUMMARY, python_module("etl.pricing_summary")),
        Step(STEP_FEATURE_GAP, python_module("etl.feature_gap")),
        Step(STEP_SURVIVAL_MODEL, python_module("etl.survival_model")),
        Step(STEP_FINE_FEATURE_OUTCOMES, python_module("etl.fine_feature_outcomes")),
    ]
    return steps


def select_steps(steps: list[Step], only: list[str] | None, start_from: str | None,
                 skip: list[str]) -> list[Step]:
    names = [step.name for step in steps]
    unknown = [name for name in [*(only or []), *skip, *([start_from] if start_from else [])] if name not in names]
    if unknown:
        sys.exit(f"Unknown step(s) {unknown}. Steps in this run: {', '.join(names)}")
    if only:
        return [step for step in steps if step.name in only]
    first = names.index(start_from) if start_from else 0
    return [step for step in steps[first:] if step.name not in skip]


def run_step(step: Step, dry_run: bool) -> None:
    print(f"\n>>> {step.name}: {' '.join(step.command)}", flush=True)
    if dry_run:
        return
    completed = subprocess.run(step.command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        sys.exit(f"Step '{step.name}' failed (exit {completed.returncode}). Fix it, then re-run with --from {step.name}.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    parser.add_argument("--from", dest="start_from", metavar="STEP", help="start at this step")
    parser.add_argument("--skip", nargs="+", default=[], metavar="STEP", help="leave these steps out")
    parser.add_argument("--discover", action="store_true", help="search the stores for apps beyond the seed list")
    parser.add_argument("--use-llm", action="store_true", help="also label features with Sonnet 5.5 through the local claude CLI, and Jev (needs a Claude Code login and TYPESAFE_AI_API_KEY)")
    parser.add_argument("--classify-complaints", action="store_true",
                        help="send unclassified 1-2 star reviews to Jev (needs TYPESAFE_API_KEY)")
    parser.add_argument("--stores", default=DEFAULT_STORES)
    parser.add_argument("--countries", default=DEFAULT_COUNTRIES)
    parser.add_argument("--langs", default=DEFAULT_LANGS)
    parser.add_argument("--max-per-app", type=int, default=DEFAULT_MAX_REVIEWS_PER_APP)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    steps = select_steps(build_steps(args), args.only, args.start_from, args.skip)
    print(f"=== Refresh started {datetime.now().isoformat(timespec='seconds')}: "
          f"{', '.join(step.name for step in steps)} ===")
    for step in steps:
        run_step(step, args.dry_run)
    print(f"\n=== Refresh finished {datetime.now().isoformat(timespec='seconds')} ===")


if __name__ == "__main__":
    main()
