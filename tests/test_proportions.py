import pytest

from etl.proportions import wilson_interval


def test_wilson_interval_matches_published_example():
    # Newcombe (1998), Statistics in Medicine 17:857-872: 81 of 263 gives 0.2553 to 0.3662.
    result = wilson_interval(81, 263)
    assert result.rate == pytest.approx(81 / 263)
    assert result.low == pytest.approx(0.2553, abs=0.0001)
    assert result.high == pytest.approx(0.3662, abs=0.0001)


def test_wilson_interval_stays_inside_zero_and_one():
    none_of_ten = wilson_interval(0, 10)
    all_of_ten = wilson_interval(10, 10)
    assert none_of_ten.low == 0.0 and none_of_ten.high > 0
    assert all_of_ten.high == pytest.approx(1.0) and all_of_ten.low < 1


def test_wilson_interval_with_no_observations():
    assert wilson_interval(0, 0).rate is None
