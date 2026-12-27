"""Tests for the ranking-based increasing/decreasing coefficients."""

import pandas as pd
import pytest

from unique.evaluation.evaluation_metrics import (
    decreasing_coefficient,
    increasing_coefficient,
)


def _bins(values):
    return pd.DataFrame({"MAE": values})


@pytest.mark.parametrize(
    "values, expected",
    [
        ([5.0, 4.0, 3.0, 2.0, 1.0], 1.0),  # every bin lower than the previous one
        ([5.0, 4.0, 4.0, 4.0, 4.0], 0.25),  # one drop, first pair
        ([4.0, 4.0, 4.0, 4.0, 3.0], 0.25),  # one drop, last pair
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.0),  # no drop
    ],
)
def test_decreasing_coefficient_is_fraction_of_drops(values, expected):
    assert decreasing_coefficient(_bins(values), "MAE") == pytest.approx(expected)


@pytest.mark.parametrize(
    "values",
    [[5.0, 4.0, 3.0, 2.0, 1.0], [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]],
)
def test_coefficients_are_between_zero_and_one(values):
    for coefficient in (decreasing_coefficient, increasing_coefficient):
        assert 0.0 <= coefficient(_bins(values), "MAE") <= 1.0


@pytest.mark.parametrize(
    "values, expected",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 1.0),  # every bin higher than the previous one
        ([1.0, 1.0, 1.0, 1.0, 2.0], 0.25),  # one rise
        ([5.0, 4.0, 3.0, 2.0, 1.0], 0.0),  # no rise
    ],
)
def test_increasing_coefficient_is_fraction_of_rises(values, expected):
    assert increasing_coefficient(_bins(values), "MAE") == pytest.approx(expected)
