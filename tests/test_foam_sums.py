"""The sums a foam's exploration makes, one compiled step at a time as ``TFoam::Explore`` does.

ROOT's ``booked.C`` in pyfoam's tests is the evidence: cut by the variance, a cell's driver
integral is ROOT's to the last digit only when ``ceSum[1] += wt*wt`` is one instruction.
"""

import numpy as np
from pymaths.contraction import fmuladd

from pyroofit.generation import foam

WEIGHTS = np.array([0.1, 0.3, 0.7, 1e-9, 0.2])


def test_the_squares_of_the_weights_are_added_by_fused_steps():
    total = 0.5
    for w in WEIGHTS:
        total = fmuladd(float(w), float(w), total)
    assert foam._squares_added(WEIGHTS, 0.5) == total


def test_each_edge_s_bins_get_their_squares_in_the_order_of_the_points():
    alpha = np.array([[0.1, 0.9], [0.2, 0.6], [0.6, 0.1], [0.7, 0.95], [0.3, 0.7]])
    squares = foam._edge_squares(alpha, WEIGHTS, 2)
    first = foam._squares_added(WEIGHTS[[0, 1, 4]], 0.0)
    assert squares.shape == (2, 2)
    assert squares[0, 0] == first
    assert squares[1, 0] == foam._squares_added(WEIGHTS[[2]], 0.0)
