import pandas as pd
import pytest

from etl.agreement import accuracy, cohen_kappa, majority_baseline, per_label_scores, to_markdown


def test_kappa_matches_hand_computed_value():
    # 2x2 table: both yes 20, ref yes/pred no 5, ref no/pred yes 10, both no 15.
    reference = pd.Series(["yes"] * 25 + ["no"] * 25)
    predicted = pd.Series(["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15)
    # observed 0.7; expected 0.5*0.6 + 0.5*0.4 = 0.5; kappa 0.4
    assert cohen_kappa(reference, predicted) == pytest.approx(0.4)
    assert accuracy(reference, predicted) == pytest.approx(0.7)


def test_kappa_is_zero_for_a_constant_predictor():
    reference = pd.Series(["a", "a", "b", "b"])
    predicted = pd.Series(["a", "a", "a", "a"])
    assert cohen_kappa(reference, predicted) == pytest.approx(0.0)


def test_kappa_is_undefined_when_both_sides_use_one_label():
    constant = pd.Series(["a", "a", "a"])
    assert cohen_kappa(constant, constant) is None


def test_kappa_ignores_index_alignment():
    reference = pd.Series(["a", "b"], index=[10, 11])
    predicted = pd.Series(["a", "b"], index=[0, 1])
    assert cohen_kappa(reference, predicted) == pytest.approx(1.0)


def test_majority_baseline():
    assert majority_baseline(pd.Series(["neg"] * 7 + ["pos"] * 3)) == pytest.approx(0.7)


def test_per_label_scores_reports_missing_predictions_as_none():
    reference = pd.Series(["neg", "neg", "neutral", "pos"])
    predicted = pd.Series(["neg", "pos", "pos", "pos"])
    scores = {score.label: score for score in per_label_scores(reference, predicted)}
    assert scores["neg"].precision == pytest.approx(1.0)
    assert scores["neg"].recall == pytest.approx(0.5)
    assert scores["neutral"].precision is None
    assert scores["neutral"].recall == pytest.approx(0.0)
    assert scores["pos"].precision == pytest.approx(1 / 3)


def test_to_markdown_keeps_integers():
    table = pd.DataFrame({"n": [28]}, index=pd.Index(["all"], name="group"))
    assert to_markdown(table) == "| group | n |\n|---|---|\n| all | 28 |"
