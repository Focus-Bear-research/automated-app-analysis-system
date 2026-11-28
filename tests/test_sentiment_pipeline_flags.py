import pandas as pd
import pytest

from llm.sentiment_pipeline import parse_bool_flag, parse_special_reviews


@pytest.mark.parametrize("value", ["True", "true", " TRUE ", "1", "1.0", "yes", True])
def test_truthy_cells_parse_as_true(value):
    assert parse_bool_flag(value) is True


@pytest.mark.parametrize("value", ["False", "false", "0", "", "nan", "no", None, False, float("nan")])
def test_false_blank_and_unknown_cells_parse_as_false(value):
    assert parse_bool_flag(value) is False


def test_string_false_is_not_counted_as_neurodivergent():
    # Regression: .astype(bool) turned the string "False" into True, so every
    # review was counted as neurodivergent (n_nd == n_reviews).
    column = pd.Series(["False", "True", "False", ""])
    assert parse_special_reviews(column).tolist() == [False, True, False, False]
    assert parse_special_reviews(column).sum() == 1
