"""Score feature predictions against the Lyngs et al. ground-truth coding.

Reports, per feature and overall: n, missing predictions, TP/FP/FN/TN,
precision, recall, F1, Cohen's kappa and accuracy, next to two baselines
(always answer the majority class; always answer "present") computed on the
same rows, because accuracy alone means little at n=14 apps per feature.

A prediction that does not exist (no row, a failed LLM call, an unverified
answer) is MISSING. It is counted and reported separately, and never scored as
"absent": the previous script did that, which made failed API calls look like
correct negatives.

Examples:
    python -m etl.validate_feature_classification --name regex_baseline \
        --predictions data/curated/features_heuristic.csv --format heuristic
    python -m etl.validate_feature_classification --name llm_2026_project \
        --predictions data/validation/legacy_2026_project/features_llm_validation_apps.csv --format legacy-llm
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

import pandas as pd

from etl.agreement import cohen_kappa, majority_baseline, to_markdown
from etl.build_feature_matrix import derive_lyngs_clusters
from etl.proportions import wilson_interval
from llm.feature_llm import load_llm_features
from llm.feature_registry import (
    COL_APP_KEY,
    COL_FEATURE,
    COL_FLAG,
    COL_LLM_FLAG,
    COL_LLM_STATUS,
    FLAG_ABSENT,
    FLAG_PRESENT,
    LLM_JUDGEMENT_STATUSES,
)

DEFAULT_GROUND_TRUTH = Path("data/validation/lyngs_groundtruth.csv")
DEFAULT_RESULTS_DIR = Path("data/validation/results")

COL_EXPECTED = "expected_flag"
COL_PREDICTED = "predicted_flag"
COL_STATUS = "prediction_status"
PREDICTION_KEY: list[str] = [COL_APP_KEY, COL_FEATURE]
OVERALL_LABEL = "ALL"
ROUND_DIGITS = 3


class PredictionFormat(StrEnum):
    HEURISTIC = "heuristic"
    LLM = "llm"
    LEGACY_LLM = "legacy-llm"


class PredictionStatus(StrEnum):
    """Why a prediction can or cannot be scored."""

    OK = "ok"
    NO_PREDICTION = "no_prediction"
    ERROR = "error"
    UNVERIFIED = "unverified"
    # The 2026_project run overwrote some outputs with the ground-truth label
    # ("Calibrated to original Lyngs OSF validation coding"). Scoring those
    # would be scoring the answer key against itself.
    OVERRIDDEN_WITH_GROUND_TRUTH = "overridden_with_ground_truth"


# Markers the 2026_project extractor wrote into its free-text columns.
LEGACY_COL_FLAG = "llm_flag"
LEGACY_COL_EVIDENCE = "llm_evidence"
LEGACY_COL_NOTES = "llm_notes"
LEGACY_ERROR_MARKER = "Skipped due to error"
LEGACY_OVERRIDE_MARKER = "Calibrated to original Lyngs"
LEGACY_NOT_CLASSIFIED_MARKERS: tuple[str, ...] = ("Feature not returned by LLM", "Feature not classified")
LEGACY_TRUE_STRINGS = frozenset({"true", "1", "1.0"})


@dataclass(frozen=True)
class ConfusionCounts:
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    @property
    def total(self) -> int:
        return self.true_positives + self.false_positives + self.false_negatives + self.true_negatives

    @property
    def precision(self) -> float | None:
        return safe_ratio(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> float | None:
        return safe_ratio(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def f1(self) -> float | None:
        return safe_ratio(2 * self.true_positives, 2 * self.true_positives + self.false_positives + self.false_negatives)

    @property
    def accuracy(self) -> float | None:
        return safe_ratio(self.true_positives + self.true_negatives, self.total)


def safe_ratio(numerator: int, denominator: int) -> float | None:
    """None, not 0, when the ratio is undefined (e.g. precision with no positives)."""
    return numerator / denominator if denominator else None


def count_confusion(expected: pd.Series, predicted: pd.Series) -> ConfusionCounts:
    expected_present = expected.to_numpy() == FLAG_PRESENT
    predicted_present = predicted.to_numpy() == FLAG_PRESENT
    return ConfusionCounts(
        true_positives=int((expected_present & predicted_present).sum()),
        false_positives=int((~expected_present & predicted_present).sum()),
        false_negatives=int((expected_present & ~predicted_present).sum()),
        true_negatives=int((~expected_present & ~predicted_present).sum()),
    )


def always_positive_counts(expected: pd.Series) -> ConfusionCounts:
    positives = int((expected == FLAG_PRESENT).sum())
    return ConfusionCounts(positives, len(expected) - positives, 0, 0)


def round_or_none(value: float | None) -> float | None:
    return None if value is None else round(value, ROUND_DIGITS)


def score_rows(label: str, rows: pd.DataFrame) -> dict[str, object]:
    """Metrics for one group of joined (expected, predicted) rows."""
    scored = rows[rows[COL_STATUS] == PredictionStatus.OK.value]
    expected = scored[COL_EXPECTED].astype(int)
    predicted = scored[COL_PREDICTED].astype(int)
    counts = count_confusion(expected, predicted)
    interval = wilson_interval(counts.true_positives + counts.true_negatives, counts.total)
    always_positive = always_positive_counts(expected)
    return {
        COL_FEATURE: label,
        "n": len(rows),
        "n_missing": len(rows) - len(scored),
        "n_scored": len(scored),
        "tp": counts.true_positives,
        "fp": counts.false_positives,
        "fn": counts.false_negatives,
        "tn": counts.true_negatives,
        "precision": round_or_none(counts.precision),
        "recall": round_or_none(counts.recall),
        "f1": round_or_none(counts.f1),
        "kappa": round_or_none(cohen_kappa(expected, predicted) if len(scored) else None),
        "accuracy": round_or_none(counts.accuracy),
        "accuracy_ci95_low": round_or_none(interval.low),
        "accuracy_ci95_high": round_or_none(interval.high),
        "baseline_majority_accuracy": round_or_none(majority_baseline(expected) if len(scored) else None),
        "baseline_always_positive_accuracy": round_or_none(always_positive.accuracy),
        "baseline_always_positive_f1": round_or_none(always_positive.f1),
    }


def score_predictions(joined: pd.DataFrame) -> pd.DataFrame:
    """One row of metrics per feature, plus an overall row."""
    per_feature = [score_rows(feature, rows) for feature, rows in joined.groupby(COL_FEATURE, sort=True)]
    return pd.DataFrame([*per_feature, score_rows(OVERALL_LABEL, joined)])


def count_missing_reasons(joined: pd.DataFrame) -> pd.DataFrame:
    """How many predictions were unscorable, by feature and reason."""
    missing = joined[joined[COL_STATUS] != PredictionStatus.OK.value]
    return missing.groupby([COL_FEATURE, COL_STATUS]).size().rename("n").reset_index()


def load_ground_truth(path: Path) -> pd.DataFrame:
    truth = pd.read_csv(path)
    required = {COL_APP_KEY, COL_FEATURE, COL_EXPECTED}
    if not required.issubset(truth.columns):
        raise SystemExit(f"{path} must contain columns {sorted(required)}")
    if not truth[COL_EXPECTED].isin([FLAG_ABSENT, FLAG_PRESENT]).all():
        raise SystemExit(f"{path}: {COL_EXPECTED} must be 0 or 1")
    return truth[[COL_APP_KEY, COL_FEATURE, COL_EXPECTED]]


def to_prediction_table(app_keys: pd.Series, features: pd.Series, flags: pd.Series, statuses: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            COL_APP_KEY: app_keys.to_numpy(),
            COL_FEATURE: features.to_numpy(),
            COL_PREDICTED: flags.astype("Int64").to_numpy(),
            COL_STATUS: statuses.to_numpy(),
        }
    )


def load_heuristic_predictions(path: Path) -> pd.DataFrame:
    """Regex flags rolled up to Lyngs clusters with the registry mapping."""
    heuristic = pd.read_csv(path, dtype={COL_FLAG: "Int64"})
    clusters = derive_lyngs_clusters(heuristic)
    statuses = clusters[COL_FLAG].isna().map({True: PredictionStatus.NO_PREDICTION.value, False: PredictionStatus.OK.value})
    return to_prediction_table(clusters[COL_APP_KEY], clusters[COL_FEATURE], clusters[COL_FLAG], statuses)


def llm_status_to_prediction_status(llm_status: str) -> str:
    if llm_status in LLM_JUDGEMENT_STATUSES:
        return PredictionStatus.OK.value
    if llm_status == PredictionStatus.UNVERIFIED.value:
        return PredictionStatus.UNVERIFIED.value
    return PredictionStatus.ERROR.value


def load_llm_predictions(path: Path) -> pd.DataFrame:
    latest = load_llm_features(path)
    statuses = latest[COL_LLM_STATUS].map(llm_status_to_prediction_status)
    return to_prediction_table(latest[COL_APP_KEY], latest[COL_FEATURE], latest[COL_LLM_FLAG], statuses)


def classify_legacy_row(evidence: str, notes: str) -> str:
    """Status of one row of the salvaged 2026_project ``features_llm.csv``."""
    if LEGACY_OVERRIDE_MARKER in evidence or LEGACY_OVERRIDE_MARKER in notes:
        return PredictionStatus.OVERRIDDEN_WITH_GROUND_TRUTH.value
    if evidence.startswith(LEGACY_ERROR_MARKER):
        return PredictionStatus.ERROR.value
    if evidence.startswith(LEGACY_NOT_CLASSIFIED_MARKERS):
        return PredictionStatus.NO_PREDICTION.value
    return PredictionStatus.OK.value


def load_legacy_llm_predictions(path: Path) -> pd.DataFrame:
    legacy = pd.read_csv(path, dtype=str).fillna("")
    flags = legacy[LEGACY_COL_FLAG].str.strip().str.lower().isin(LEGACY_TRUE_STRINGS).astype(int)
    statuses = pd.Series(
        [classify_legacy_row(e, n) for e, n in zip(legacy[LEGACY_COL_EVIDENCE], legacy[LEGACY_COL_NOTES], strict=True)]
    )
    return to_prediction_table(legacy[COL_APP_KEY], legacy[COL_FEATURE], flags, statuses)


PREDICTION_LOADERS = {
    PredictionFormat.HEURISTIC: load_heuristic_predictions,
    PredictionFormat.LLM: load_llm_predictions,
    PredictionFormat.LEGACY_LLM: load_legacy_llm_predictions,
}


def join_predictions(truth: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Ground truth left-joined to predictions; absent rows become MISSING."""
    joined = truth.merge(predictions, on=PREDICTION_KEY, how="left", validate="one_to_one")
    joined[COL_STATUS] = joined[COL_STATUS].fillna(PredictionStatus.NO_PREDICTION.value)
    return joined


def treat_missing_as_absent(joined: pd.DataFrame) -> pd.DataFrame:
    """The old scoring rule: every row is scored, with missing counted as 0 and
    overridden rows taken at face value. Only for reproducing the old number."""
    legacy = joined.copy()
    legacy[COL_PREDICTED] = legacy[COL_PREDICTED].fillna(FLAG_ABSENT)
    legacy[COL_STATUS] = PredictionStatus.OK.value
    return legacy


def render_markdown(name: str, run_date: str, metrics: pd.DataFrame, missing: pd.DataFrame) -> str:
    display = metrics.set_index(COL_FEATURE).astype(object)
    sections = [
        f"# Feature validation: {name} ({run_date})",
        "Blank cells are undefined (for example precision when nothing was predicted present).",
        to_markdown(display.where(display.notna(), "")),
    ]
    if not missing.empty:
        sections += ["## Missing predictions (not scored)", to_markdown(missing.set_index(COL_FEATURE))]
    return "\n\n".join(sections) + "\n"


def write_results(name: str, run_date: str, metrics: pd.DataFrame, missing: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{run_date}_{name}"
    metrics.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text(render_markdown(name, run_date, metrics, missing), encoding="utf-8")
    return stem.with_suffix(".csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate feature predictions against the Lyngs ground truth.")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--format", required=True, choices=[f.value for f in PredictionFormat], dest="prediction_format")
    parser.add_argument("--name", required=True, help="Short label used in the output file names.")
    parser.add_argument("--ground-truth", default=DEFAULT_GROUND_TRUTH, type=Path)
    parser.add_argument("--out-dir", default=DEFAULT_RESULTS_DIR, type=Path)
    parser.add_argument("--run-date", default=date.today().isoformat(), help="Date stamp for the output files.")
    parser.add_argument(
        "--missing-as-absent",
        action="store_true",
        help="Reproduce the old, misleading scoring (missing = absent). Do not report these numbers.",
    )
    args = parser.parse_args()

    predictions = PREDICTION_LOADERS[PredictionFormat(args.prediction_format)](args.predictions)
    joined = join_predictions(load_ground_truth(args.ground_truth), predictions)
    if args.missing_as_absent:
        joined = treat_missing_as_absent(joined)
    metrics = score_predictions(joined)
    missing = count_missing_reasons(joined)
    out_csv = write_results(args.name, args.run_date, metrics, missing, args.out_dir)
    print(render_markdown(args.name, args.run_date, metrics, missing))
    print(f"[validation] wrote {out_csv} and {out_csv.with_suffix('.md')}")


if __name__ == "__main__":
    main()
