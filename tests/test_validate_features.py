import pandas as pd
import pytest

from etl import validate_feature_classification as validation
from etl.validate_feature_classification import PredictionStatus

OK = PredictionStatus.OK.value


def joined_rows(pairs: list[tuple[int, int | None, str]], feature: str = "block_removal") -> pd.DataFrame:
    """Rows of (expected, predicted, status) for one feature."""
    return pd.DataFrame(
        {
            "app_key": [f"app:{index}" for index in range(len(pairs))],
            "feature": feature,
            "expected_flag": [expected for expected, _, _ in pairs],
            "predicted_flag": pd.array([predicted for _, predicted, _ in pairs], dtype="Int64"),
            "prediction_status": [status for _, _, status in pairs],
        }
    )


# Hand-computed fixture: TP=3, FP=1, FN=2, TN=4 (n=10).
#   precision 3/4 = 0.75, recall 3/5 = 0.6, F1 = 6/9 = 0.667, accuracy 7/10
#   kappa: observed 0.7; expected 0.5*0.4 + 0.5*0.6 = 0.5; (0.7-0.5)/(1-0.5) = 0.4
#   majority baseline 0.5; always-positive accuracy 0.5, F1 = 2*5/(2*5+5) = 0.667
HAND_COMPUTED = [(1, 1, OK)] * 3 + [(0, 1, OK)] * 1 + [(1, 0, OK)] * 2 + [(0, 0, OK)] * 4


def test_metrics_match_hand_computed_fixture():
    metrics = validation.score_rows("block_removal", joined_rows(HAND_COMPUTED))
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (3, 1, 2, 4)
    assert metrics["n"] == metrics["n_scored"] == 10
    assert metrics["n_missing"] == 0
    assert metrics["precision"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(0.6)
    assert metrics["f1"] == pytest.approx(0.667)
    assert metrics["accuracy"] == pytest.approx(0.7)
    assert metrics["kappa"] == pytest.approx(0.4)
    assert metrics["baseline_majority_accuracy"] == pytest.approx(0.5)
    assert metrics["baseline_always_positive_accuracy"] == pytest.approx(0.5)
    assert metrics["baseline_always_positive_f1"] == pytest.approx(0.667)


def test_missing_predictions_are_reported_and_not_scored_as_absent():
    rows = HAND_COMPUTED + [(1, None, PredictionStatus.ERROR.value)] * 3 + [(0, None, PredictionStatus.NO_PREDICTION.value)]
    metrics = validation.score_rows("block_removal", joined_rows(rows))
    assert metrics["n"] == 14
    assert metrics["n_missing"] == 4
    assert metrics["n_scored"] == 10
    assert metrics["fn"] == 2  # the three errored positives are not false negatives
    assert metrics["accuracy"] == pytest.approx(0.7)


def test_undefined_metrics_are_none_not_zero():
    metrics = validation.score_rows("x", joined_rows([(1, 0, OK), (1, 0, OK)]))
    assert metrics["precision"] is None  # nothing predicted present
    assert metrics["recall"] == 0.0
    nothing_scored = validation.score_rows("x", joined_rows([(1, None, PredictionStatus.ERROR.value)]))
    assert nothing_scored["accuracy"] is None
    assert nothing_scored["kappa"] is None


def test_overall_row_pools_all_features():
    joined = pd.concat([joined_rows(HAND_COMPUTED, "block_removal"), joined_rows(HAND_COMPUTED, "self_tracking")])
    metrics = validation.score_predictions(joined).set_index("feature")
    assert list(metrics.index) == ["block_removal", "self_tracking", validation.OVERALL_LABEL]
    assert metrics.loc[validation.OVERALL_LABEL, "n"] == 20
    assert metrics.loc[validation.OVERALL_LABEL, "tp"] == 6


def test_ground_truth_rows_without_a_prediction_become_missing():
    truth = pd.DataFrame({"app_key": ["a", "b"], "feature": "block_removal", "expected_flag": [1, 0]})
    predictions = validation.to_prediction_table(
        pd.Series(["a"]), pd.Series(["block_removal"]), pd.Series([1]), pd.Series([OK])
    )
    joined = validation.join_predictions(truth, predictions)
    assert joined["prediction_status"].tolist() == [OK, PredictionStatus.NO_PREDICTION.value]
    reasons = validation.count_missing_reasons(joined)
    assert reasons["n"].tolist() == [1]


@pytest.mark.parametrize(
    ("evidence", "notes", "expected"),
    [
        ("Blocks websites and apps.", "A blocking app.", PredictionStatus.OK),
        ("Skipped due to error: HTTPSConnectionPool(...)", "Error during dsct classification.", PredictionStatus.ERROR),
        (
            "Skipped due to error: x",
            "Error. | Calibrated to original Lyngs OSF validation coding for app: self_tracking=1.",
            PredictionStatus.OVERRIDDEN_WITH_GROUND_TRUTH,
        ),
        (
            "Tracks time. | Calibrated to original Lyngs OSF validation coding for app: self_tracking=0.",
            "",
            PredictionStatus.OVERRIDDEN_WITH_GROUND_TRUTH,
        ),
        ("Feature not returned by LLM.", "", PredictionStatus.NO_PREDICTION),
    ],
)
def test_legacy_rows_are_classified_by_their_markers(evidence, notes, expected):
    assert validation.classify_legacy_row(evidence, notes) == expected.value


def test_missing_as_absent_reproduces_the_old_inflated_scoring():
    rows = [(0, 0, PredictionStatus.ERROR.value)] * 3 + [(1, 0, PredictionStatus.ERROR.value)]
    joined = joined_rows(rows)
    assert validation.score_rows("x", joined)["n_scored"] == 0
    legacy = validation.score_rows("x", validation.treat_missing_as_absent(joined))
    assert legacy["accuracy"] == pytest.approx(0.75)  # failed calls scored as correct negatives


def test_committed_legacy_result_reproduces_60_7_percent_not_78_57():
    truth = validation.load_ground_truth(validation.DEFAULT_GROUND_TRUTH)
    legacy_csv = validation.DEFAULT_GROUND_TRUTH.parent / "legacy_2026_project" / "features_llm_validation_apps.csv"
    joined = validation.join_predictions(truth, validation.load_legacy_llm_predictions(legacy_csv))
    old_scoring = validation.score_predictions(validation.treat_missing_as_absent(joined)).set_index("feature")
    assert old_scoring.loc[validation.OVERALL_LABEL, "accuracy"] == pytest.approx(0.607)
    honest = validation.score_predictions(joined).set_index("feature")
    assert honest.loc[validation.OVERALL_LABEL, "n_scored"] == 7
    assert honest.loc[validation.OVERALL_LABEL, "n_missing"] == 49
