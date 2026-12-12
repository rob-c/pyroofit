"""The Poisson density's last digits: ROOT's compiler fuses its first multiply and subtract."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs.shapes import RooPoisson
from pyroofit.variables import RooRealVar
from rootsnumbers import roots

#: A mean, then ROOT 6.40.04's ``getVal()`` of 160 events and the likelihood of one such event.
POINTS = [
    (150.0, 0.022749555881041765),
    (155.44999999999999, 0.029510921313637216),
    (183.0, 0.0069635055792244679),
    (114.965, 1.2256927916188573e-05),
    (157.50800000000001, 0.030910584581427654),
]


@pytest.mark.parametrize(("mean", "expected"), POINTS)
def test_a_poissons_value_is_roots_to_the_last_digit(mean: float, expected: float) -> None:
    n = RooRealVar("n", "n", 160, 0, 300)
    count = RooPoisson("c", "c", n, RooRealVar("m", "m", mean, 0, 1000))
    assert count.getVal() == roots(expected, 1e-12)  # 160 times a logarithm, whose last digit moves


def test_a_poissons_likelihood_is_the_same_of_one_event_and_of_many() -> None:
    """One event takes plain floats and several an array: the same arithmetic either way."""
    n = RooRealVar("n", "n", 160, 0, 300)
    mean = RooRealVar("m", "m", 150, 0, 1000)
    count = RooPoisson("c", "c", n, mean)
    found: list[Any] = []
    for events in (1, 2):
        data = RooDataSet("d", "d", [n])
        for _ in range(events):
            data.add([n])
        nll = count.createNLL(data)
        values = []
        for at, _ in POINTS:
            mean.setVal(at)
            values.append(nll.getVal() / events)
        found.append(values)
    assert found[0] == found[1]
    assert found[0] == pytest.approx([-np.log(value) for _, value in POINTS], rel=1e-12)
