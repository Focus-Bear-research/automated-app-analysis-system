"""Blind human review of the Lyngs coder's cluster labels on today's apps.

The coder was validated against the study's hand coding of 2018 digital
self-control tools. Most of today's 729 apps were never hand coded, and many
are habit, planner or meditation apps the study did not cover, so a person
needs to code a sample without seeing the model's answer.

    python scripts/blind_review.py build     # writes the sheet to fill in
    python scripts/blind_review.py score     # after the sheet is filled in

The sheet holds the listing and four empty columns, never the model's labels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from etl.agreement import cohen_kappa  # noqa: E402
from llm.feature_registry import COL_APP_KEY, COL_FEATURE, LyngsCluster  # noqa: E402
from llm.lyngs_coder import COL_ERROR, COL_MODEL, COL_PREDICTED_FLAG  # noqa: E402

APPS_CSV = PROJECT_ROOT / "data" / "curated" / "apps_all_clean.csv"
CODER_CSV = PROJECT_ROOT / "data" / "curated" / "features_lyngs_coder.csv"
SHEET_CSV = PROJECT_ROOT / "data" / "validation" / "blind_review" / "lyngs_cluster_review_sheet.csv"

SAMPLE_SHARE = 0.2
# Fixed so the same apps are drawn each time the sheet is rebuilt.
SAMPLE_SEED = 20261215
LISTING_COLUMNS = [COL_APP_KEY, "store", "category", "title", "store_url", "description"]
COL_NOTES = "reviewer_notes"
CLUSTER_COLUMNS = [cluster.value for cluster in LyngsCluster]
ANSWER_PRESENT, ANSWER_ABSENT = 1, 0


def sample_app_keys(coded: pd.DataFrame) -> list[str]:
    """A fifth of the apps, drawn separately from those each model decided so both are represented."""
    deciding_model = coded.drop_duplicates(COL_APP_KEY).set_index(COL_APP_KEY)[COL_MODEL]
    sampled = deciding_model.groupby(deciding_model).sample(frac=SAMPLE_SHARE, random_state=SAMPLE_SEED)
    return sorted(sampled.index)


def build_sheet(apps: pd.DataFrame, coded: pd.DataFrame) -> pd.DataFrame:
    sheet = apps[apps[COL_APP_KEY].isin(sample_app_keys(coded))][LISTING_COLUMNS].copy()
    # Shuffled so the order says nothing about which model decided an app.
    sheet = sheet.sample(frac=1, random_state=SAMPLE_SEED).reset_index(drop=True)
    return sheet.assign(**{column: "" for column in [*CLUSTER_COLUMNS, COL_NOTES]})


def score_sheet(sheet: pd.DataFrame, coded: pd.DataFrame) -> pd.DataFrame:
    """Agreement and kappa between the reviewer and the coder, per cluster and by deciding model.

    Raises:
        ValueError: a cluster cell is not 0 or 1.
    """
    human = sheet.melt(id_vars=[COL_APP_KEY], value_vars=CLUSTER_COLUMNS, var_name=COL_FEATURE, value_name="human_flag")
    if not human["human_flag"].isin([ANSWER_PRESENT, ANSWER_ABSENT]).all():
        raise ValueError("every cluster cell must be 0 or 1; the sheet is not fully filled in")
    joined = human.merge(coded[coded[COL_ERROR].isna()], on=[COL_APP_KEY, COL_FEATURE])
    groups = {**{name: group for name, group in joined.groupby(COL_FEATURE)},
              **{f"decided by {name}": group for name, group in joined.groupby(COL_MODEL)}, "ALL": joined}
    return pd.DataFrame([
        {"group": name, "decisions": len(group),
         "agreement": (group["human_flag"] == group[COL_PREDICTED_FLAG]).mean(),
         "kappa": cohen_kappa(group["human_flag"].astype(int), group[COL_PREDICTED_FLAG].astype(int))}
        for name, group in groups.items()
    ]).round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "score"))
    parser.add_argument("--sheet", type=Path, default=SHEET_CSV)
    args = parser.parse_args()
    coded = pd.read_csv(CODER_CSV)
    if args.action == "score":
        print(score_sheet(pd.read_csv(args.sheet), coded).to_string(index=False))
        return
    if args.sheet.exists():
        raise SystemExit(f"{args.sheet} already exists; move it aside first so filled-in answers are not overwritten")
    sheet = build_sheet(pd.read_csv(APPS_CSV), coded)
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.sheet, index=False)
    print(f"[blind-review] {len(sheet)} apps ({len(sheet) * len(CLUSTER_COLUMNS)} decisions) -> {args.sheet}")


if __name__ == "__main__":
    main()
