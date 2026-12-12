"""A cubature that measures its boxes ahead of time gives the bits one box at a time gives."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyroofit import cubature_ahead
from pyroofit.cubature import adaptive_integral
from pyroofit.cubature_ahead import Ahead


def peak(where: float, width: float) -> Any:
    return lambda x: 1.0 / (width + ((x - where) ** 2).sum(axis=1))


def same(ahead: Ahead, func: Any, ends: Any, eps: float = 1e-7, most: int = 100000) -> int:
    """That both ways agree to the bit, NaNs too; and the evaluations ROOT is charged."""
    one = ahead.integral(func, eps, most)
    other = adaptive_integral(func, *ends, 0.0, eps, max_pts=most, vectorized=True)
    assert [x.hex() for x in map(float, one)] == [x.hex() for x in map(float, other)]
    return one.neval


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_each_integral_of_a_fit_is_the_one_made_a_box_at_a_time(ndim: int) -> None:
    ends = ([-2.0] * ndim, [3.0] * ndim)
    ahead = Ahead(*ends)
    for step in range(6):  # the last of them run into the limit on the evaluations
        same(ahead, peak(0.1 * step, 0.5 / 4**step), ends, 1e-5, 20000)


def test_the_points_of_the_next_integral_are_asked_for_at_once() -> None:
    ends = ([0.0, 0.0], [1.0, 2.0])
    ahead, calls = Ahead(*ends), []

    def counted(points: Any) -> Any:
        calls.append(len(points))
        return np.exp(-3 * points[:, 0] * points[:, 1])

    first = ahead.integral(counted, 1e-9, 100000)
    assert len(calls) > 2 and sum(calls) >= first.neval
    calls.clear()
    assert ahead.integral(counted, 1e-9, 100000) == first
    assert len(calls) == 1 and calls[0] >= first.neval


def test_an_integrand_that_is_zero_or_not_a_number_ends_as_root_ends_it() -> None:
    ends = ([0.0, 0.0], [1.0, 1.0])
    assert same(Ahead(*ends), lambda x: np.zeros(len(x)), ends) == 17
    for most in range(50, 400, 34):  # the last box measured at some of these limits is all zero
        same(Ahead(*ends), lambda x: np.where(x[:, 0] < 0.3, x[:, 1], 0.0), ends, most=most)
    for bad in (math.nan, math.inf):
        same(Ahead(*ends), lambda x, bad=bad: np.where(x[:, 0] > 0.7, bad, 1.0), ends, most=500)


def test_a_box_of_no_width_or_turned_round_is_walked_as_root_walks_it() -> None:
    for ends in (([0.0, 1.0], [1.0, 1.0]), ([1.0, 0.0], [0.0, 1.0])):
        same(Ahead(*ends), lambda x: x[:, 0] + x[:, 1] ** 2, ends, most=1000)


def test_a_tree_grown_too_big_is_planted_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cubature_ahead, "MOST", 20)
    ends = ([0.0, 0.0], [1.0, 1.0])
    ahead = Ahead(*ends)
    for where in (0.2, 0.9):
        same(ahead, peak(where, 0.1), ends)
        assert len(ahead.tree.boxes) == 1
