"""Blind human review of the model's labels on today's apps: the sample, the answers and the scoring.

The Lyngs coder was validated against the study's hand coding of 2018 digital
self-control tools, and the app-type and extended-mechanism labels
(llm/app_taxonomy.py) have no ground truth at all. So a fifth of the apps are
coded by people who have not seen the model's answer.

    python scripts/blind_review_ui.py --reviewer <name>   # code the sample in a browser
    python scripts/blind_review.py score                  # agreement with the models and between reviewers
    python scripts/blind_review.py build                  # draw the sample (already done; kept for the record)

The sample file holds listings only. Each reviewer's answers go to their own
file, so two reviewers never see each other's answers either.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from etl.agreement import cohen_kappa  # noqa: E402
from llm.app_taxonomy import COL_APP_TYPE, AppType, ExtendedMechanism  # noqa: E402
from llm.feature_registry import COL_APP_KEY, COL_FEATURE, LyngsCluster  # noqa: E402
from llm.lyngs_coder import COL_ERROR, COL_MODEL, COL_PREDICTED_FLAG  # noqa: E402

APPS_CSV = PROJECT_ROOT / "data" / "curated" / "apps_all_clean.csv"
CODER_CSV = PROJECT_ROOT / "data" / "curated" / "features_lyngs_coder.csv"
TAXONOMY_CSV = PROJECT_ROOT / "data" / "curated" / "app_taxonomy.csv"
REVIEW_DIR = PROJECT_ROOT / "data" / "validation" / "blind_review"
SAMPLE_CSV = REVIEW_DIR / "sample.csv"
ANSWERS_PREFIX = "answers_"

SAMPLE_SHARE = 0.2
# Fixed so the same apps are drawn each time the sample is rebuilt.
SAMPLE_SEED = 20261215
LISTING_COLUMNS = [COL_APP_KEY, "store", "category", "title", "store_url", "description"]
COL_NOTES = "reviewer_notes"
CLUSTER_COLUMNS = [cluster.value for cluster in LyngsCluster]
MECHANISM_COLUMNS = [mechanism.value for mechanism in ExtendedMechanism]
FLAG_COLUMNS = [*CLUSTER_COLUMNS, *MECHANISM_COLUMNS]
ANSWER_COLUMNS = [COL_APP_KEY, COL_APP_TYPE, *FLAG_COLUMNS, COL_NOTES]
ANSWER_PRESENT, ANSWER_ABSENT = 1, 0
MODEL_RATER = "model"

# What a reviewer is shown for each Lyngs cluster (definitions from Lyngs et al., 2019).
CLUSTER_DEFINITIONS: dict[LyngsCluster, str] = {
    LyngsCluster.BLOCK_REMOVAL: "blocks or limits sites, apps, the internet, notifications or calls; hides or removes parts of a site or app; uses a blacklist or whitelist; makes a block hard to switch off",
    LyngsCluster.SELF_TRACKING: "shows the user their own behaviour: a timer or countdown, a history of use or of focus sessions, statistics or charts",
    LyngsCluster.GOAL_ADVANCEMENT: "lets the user set tasks, goals or time limits as targets; reminds them of a goal or their values; motivational quotes; compares behaviour with a goal; redirects to something more useful",
    LyngsCluster.REWARD_PUNISHMENT: "points or streaks gained or lost; a plant or pet that grows or dies; achievements; sharing or leaderboards; praise, scolding or annoyance; real-world rewards or penalties",
}


def answers_path(reviewer: str) -> Path:
    return REVIEW_DIR / f"{ANSWERS_PREFIX}{reviewer}.csv"


def sample_app_keys(coded: pd.DataFrame) -> list[str]:
    """A fifth of the apps, drawn separately from those each model decided so both are represented."""
    deciding_model = coded.drop_duplicates(COL_APP_KEY).set_index(COL_APP_KEY)[COL_MODEL]
    sampled = deciding_model.groupby(deciding_model).sample(frac=SAMPLE_SHARE, random_state=SAMPLE_SEED)
    return sorted(sampled.index)


def build_sample(apps: pd.DataFrame, coded: pd.DataFrame) -> pd.DataFrame:
    sample = apps[apps[COL_APP_KEY].isin(sample_app_keys(coded))][LISTING_COLUMNS]
    # Shuffled so the order says nothing about which model decided an app.
    return sample.sample(frac=1, random_state=SAMPLE_SEED).reset_index(drop=True)


def model_answers(coded: pd.DataFrame, taxonomy: pd.DataFrame) -> pd.DataFrame:
    """The models' labels in the same shape as a reviewer's answers."""
    clusters = coded[coded[COL_ERROR].isna()].pivot(index=COL_APP_KEY, columns=COL_FEATURE, values=COL_PREDICTED_FLAG)
    labelled = taxonomy[taxonomy[COL_ERROR].isna()].set_index(COL_APP_KEY)[[COL_APP_TYPE, *MECHANISM_COLUMNS]]
    return clusters.join(labelled, how="inner").reset_index()


def compare(first: pd.DataFrame, second: pd.DataFrame, pair: str) -> list[dict[str, object]]:
    """Agreement and kappa on app type and on every flag, over the apps both raters labelled.

    Flags are only compared on apps both raters consider relevant, since an
    out-of-scope app has no cluster answers.
    """
    both = first.merge(second, on=COL_APP_KEY, suffixes=("_a", "_b"))
    rows = [{"pair": pair, "label": COL_APP_TYPE, "apps": len(both),
             "agreement": (both[f"{COL_APP_TYPE}_a"] == both[f"{COL_APP_TYPE}_b"]).mean(),
             "kappa": cohen_kappa(both[f"{COL_APP_TYPE}_a"], both[f"{COL_APP_TYPE}_b"])}]
    relevant = both[(both[f"{COL_APP_TYPE}_a"] != AppType.NOT_RELEVANT) & (both[f"{COL_APP_TYPE}_b"] != AppType.NOT_RELEVANT)]
    for flag in FLAG_COLUMNS:
        a, b = relevant[f"{flag}_a"].astype(int), relevant[f"{flag}_b"].astype(int)
        rows.append({"pair": pair, "label": flag, "apps": len(relevant), "agreement": (a == b).mean(), "kappa": cohen_kappa(a, b)})
    return rows


def score(answers_by_rater: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [row for (first, second) in combinations(answers_by_rater, 2)
            for row in compare(answers_by_rater[first], answers_by_rater[second], f"{first} vs {second}")]
    return pd.DataFrame(rows).round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "score"))
    args = parser.parse_args()
    coded = pd.read_csv(CODER_CSV)
    if args.action == "build":
        if SAMPLE_CSV.exists():
            raise SystemExit(f"{SAMPLE_CSV} already exists; reviewers' answers refer to it, so it is not overwritten")
        SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
        sample = build_sample(pd.read_csv(APPS_CSV), coded)
        sample.to_csv(SAMPLE_CSV, index=False)
        print(f"[blind-review] {len(sample)} apps -> {SAMPLE_CSV}")
        return
    raters = {path.stem.removeprefix(ANSWERS_PREFIX): pd.read_csv(path) for path in sorted(REVIEW_DIR.glob(f"{ANSWERS_PREFIX}*.csv"))}
    if not raters:
        raise SystemExit("no answers yet: run scripts/blind_review_ui.py --reviewer <name> first")
    raters[MODEL_RATER] = model_answers(coded, pd.read_csv(TAXONOMY_CSV))
    print(score(raters).to_string(index=False))


if __name__ == "__main__":
    main()
