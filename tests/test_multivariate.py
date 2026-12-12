"""``RooMultiVarGaussian`` over some of its variables, and a dataset as a plane, as in ROOT 6.40.

A C++ macro made the same calls and printed seventeen figures; the matrices' inverses are ROOT's
but for their last digits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.collections import RooArgSet
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.multivar import RooMultiVarGaussian
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar

COVARIANCE = [[1.0, 0.3, 0.2], [0.3, 2.0, -0.4], [0.2, -0.4, 1.5]]
#: The integrals over the variables named: ``z``'s range ends inside four sigma, so it is
#: integrated numerically.
INTEGRALS = {
    "x": 2.0700397024392729,
    "y": 2.9388938979791406,
    "xy": 8.2081220114746536,
    "z": 2.3502829746405878,
    "a": 2.0700397024392729,
    "xa": 82.801588097570914,
    "xyz": 25.282907589164964,
}


class Three:
    """``x``, ``y`` and ``z`` about ``a``, ``b`` and ``c``."""

    def __init__(self) -> None:
        self.x = RooRealVar("x", "x", 1, -10, 10)
        self.y = RooRealVar("y", "y", 0.5, -10, 10)
        self.z = RooRealVar("z", "z", 0.2, -3, 3)
        self.a = RooRealVar("a", "", 0.5, -20, 20)
        means = [self.a, RooRealVar("b", "", -0.2), RooRealVar("c", "", 0.1)]
        self.pdf = RooMultiVarGaussian("g", "g", [self.x, self.y, self.z], means, COVARIANCE)
        self.all = RooArgSet([self.x, self.y, self.z])


@pytest.mark.parametrize(("names", "expected"), sorted(INTEGRALS.items()))
def test_an_integral_over_some_variables_leaves_the_others_gaussian(
    names: str, expected: float
) -> None:
    three = Three()
    integral = three.pdf.createIntegral(RooArgSet([getattr(three, one) for one in names]))
    assert integral.getVal() == pytest.approx(expected, rel=1e-13)


def test_the_density_and_its_integral_in_a_range_are_roots() -> None:
    three = Three()
    assert three.pdf.getVal() == pytest.approx(0.81002454796116363, rel=1e-14)
    assert three.pdf.getVal(three.all) == pytest.approx(0.032038425371150793, rel=1e-14)
    three.x.setRange("r", -5, 5)
    part = three.pdf.createIntegral(RooArgSet([three.x, three.y]), NormSet=three.all, Range="r")
    assert part.getVal() == pytest.approx(0.32465103084078267, rel=1e-14)


def test_the_projection_over_one_variable_is_binned_as_floats() -> None:
    three = Three()
    made = three.pdf.createProjection(three.x).createHistogram("y,z", 5, 5)
    assert made.classname == "TH2F"
    assert float(made.values()[1, 2]) == pytest.approx(0.0094514628872275352, rel=1e-13)


def test_some_variables_are_drawn_given_the_others(capsys: Any) -> None:
    """Their means move with ``y``, and no integral is wanted for it."""
    three = Three()
    generator().SetSeed(11)
    data = three.pdf.generate(RooArgSet([three.x, three.z]), 5)
    np.testing.assert_allclose(
        data.column("x"),
        [-0.50574552146881535, 0.22815548554199888, 0.47133865060350011, -0.57780396272891332,
         1.163595033188447], rtol=1e-13)  # fmt: skip
    np.testing.assert_allclose(
        data.column("z"),
        [-2.2465272785042809, -1.7551061280606046, 0.7312960188383546, 1.9734137756487979,
         -2.2838766113620625], rtol=1e-13)  # fmt: skip
    assert "NumericIntegration" not in capsys.readouterr().out
    assert three.pdf.generator_code(frozenset({"x", "w"})) == 0


def test_two_variables_of_a_dataset_make_a_plane(capsys: Any) -> None:
    """``createHistogram(x, y, nx, ny, cut, name)``: ROOT's ``TH2F`` titled "Events"."""
    three = Three()
    generator().SetSeed(11)
    three.pdf.generate(RooArgSet([three.x, three.z]), 5)  # as the macro drew before
    data = three.pdf.generate(three.all, 200)
    made = data.createHistogram(three.x, three.y, 4, 3)
    assert (made.classname, made.title) == ("TH2F", "Events")
    assert made.name.startswith("gData_hist_0000")
    assert made.values().shape == (4, 3) and made.values()[1, 1] == 63
    cut = data.createHistogram(three.x, three.y, 4, 3, "x>0", "sel")
    assert cut.name.startswith("gData_sel_0000") and cut.entries == 137
    whole = data.createHistogram(three.x, three.y, "z>0", "hist")
    assert whole.entries == 116 and whole.values().shape == (100, 100)
    capsys.readouterr()
    assert data.createHistogram(three.x, RooRealVar("o", "", 0, 1), 4, 3) is None
    assert capsys.readouterr().out == (
        "[#0] ERROR:InputArguments -- gData::createHistogram: Argument o is not in dataset and is "
        "also not dependent on data set\n"
    )


def test_a_plane_of_something_worked_out_from_the_data() -> None:
    three = Three()
    data = three.pdf.generate(three.all, 20)

    class Sum(RooFormulaVar):
        """An lvalue that depends on the data, as RooLinearVar is."""

        def getMin(self) -> float:
            return -20.0

        def getMax(self) -> float:
            return 20.0

    made = data.createHistogram(Sum("s", "x+y", [three.x, three.y]), three.y, 2, 1)
    right = np.sum(data.column("x") + data.column("y") >= 0)
    assert made.values()[:, 0].tolist() == [20 - right, right]
