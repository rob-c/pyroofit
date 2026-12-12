"""Errors for weighted events that hold asymptotically, and the derivatives they are made of.

The numbers are ROOT 6.40.04's, of the same 200 events.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs.extend import RooExtendPdf
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.rng import TRandom3
from pyroofit.variables import RooRealVar

#: HESSE's numeric second derivatives of a numeric integral set the errors' last digits.
ERROR_REL = 1e-6

#: ``SumW2Error``'s errors of ``n`` and ``t``.
SQUARED = [14.6195328987132, 0.0673796960681489]


class Weighted:
    """``exp(t x) + c``, extended or not, and 200 events of weights between a half and 1.5."""

    def __init__(self) -> None:
        self.x = RooRealVar("x", "x", 0, 10)
        weight = RooRealVar("w", "", 0.0, 100.0)
        self.c = RooRealVar("c", "", 0.1, 0, 2)
        variables = RooArgList(self.x, RooRealVar("t", "", -0.3, -2.0, 0.0), self.c)
        self.shape = RooGenericPdf("e", "", "exp(t*x)+c", variables)
        self.pdf = RooExtendPdf("p", "", self.shape, RooRealVar("n", "", 50, 0, 500))
        self.data = RooDataSet(
            "d", "", RooArgSet(self.x, weight), RooCmdArg("WeightVar", weight.GetName())
        )
        random = TRandom3(5)
        for _ in range(200):
            self.x.setVal(10 * random.rndm() * random.rndm())
            self.data.add(RooArgSet(self.x), 0.5 + random.rndm())

    def fit(self, pdf: Any, data: Any, *options: RooCmdArg) -> Any:
        self.c.setConstant(True)
        quiet = (RooCmdArg("Save", True), RooCmdArg("PrintLevel", -1))
        return pdf.fitTo(data, RooCmdArg("AsymptoticError", True), *options, *quiet)


def _errors(result: Any) -> list[float]:
    return [one.getError() for one in result.floatParsFinal()]


def test_the_errors_of_an_extended_fit_are_roots_and_said_as_root_says_them(capsys: Any) -> None:
    made = Weighted()
    found = made.fit(made.pdf, made.data)
    values = [one.getVal() for one in found.floatParsFinal()]
    assert values == pytest.approx([198.080756147055, -0.427754511570078], rel=1e-9)
    assert _errors(found) == pytest.approx([14.6190901623262, 0.0563349393617752], rel=ERROR_REL)
    assert found.covarianceMatrix()[0][1] == pytest.approx(0.0373, abs=5e-5)
    assert (found.covQual(), found.status()) == (3, 0)
    said = capsys.readouterr().out.splitlines()
    at = next(i for i, one in enumerate(said) if "asymptotically correct approach" in one)
    integral = "NumericIntegration -- RooRealIntegral::init(e_Int[x]) using numeric integrator"
    assert integral in said[at - 1] and integral in said[at + 1]


def test_a_fit_of_the_shape_alone_has_no_number_of_events_to_differentiate() -> None:
    made = Weighted()
    extended = _errors(made.fit(made.pdf, made.data))[1]
    (alone,) = _errors(made.fit(made.shape, made.data))
    assert alone == pytest.approx(extended, rel=1e-2)


def test_binned_events_are_corrected_with_a_warning(capsys: Any) -> None:
    made = Weighted()
    made.fit(made.pdf, made.data)  # whose minimum, as in ROOT, is where the second starts
    binned = RooDataHist("dh", "", RooArgSet(made.x), made.data)
    found = _errors(made.fit(made.pdf, binned))
    assert found == pytest.approx([14.6148330725195, 0.0551012018953693], rel=ERROR_REL)
    assert "This method is not designed to handle binned data." in capsys.readouterr().out


def test_errors_from_the_squared_weights_are_still_made() -> None:
    made = Weighted()
    made.c.setConstant(True)
    quiet = (RooCmdArg("Save", True), RooCmdArg("PrintLevel", -1))
    found = made.pdf.fitTo(made.data, RooCmdArg("SumW2Error", True), *quiet)
    assert _errors(found) == pytest.approx(SQUARED, rel=ERROR_REL)


@pytest.mark.parametrize(
    ("option", "word"),
    [
        ("SumW2Error", "ERROR: Cannot compute both asymptotically correct and SumW2 errors."),
        ("Minos", " sum-of-weights and asymptotic error correction do not work with MINOS errors."),
    ],
)
def test_errors_of_two_kinds_are_not_made_together(option: str, word: str, capsys: Any) -> None:
    made = Weighted()
    assert made.fit(made.pdf, made.data, RooCmdArg(option, True)) is None
    assert f"RooAbsPdf::fitTo(p): {word}" in capsys.readouterr().out


def test_a_derivative_near_an_end_is_taken_from_inside(capsys: Any) -> None:
    made = Weighted()
    made.shape.getVal(RooArgSet(made.x))
    made.x.setVal(1.5)
    for one in made.shape.getParameters(RooArgSet(made.x)):
        if one.GetName() == "t":
            one.setVal(-0.425563111321627)
    slope = made.shape.derivative(made.c, RooArgSet(made.x), 1, 1e-3)
    made.c.setVal(0.00005)
    assert slope.getVal() == pytest.approx(-0.552328337248608, rel=1e-9)
    assert made.c.getVal() == pytest.approx(0.00105, rel=1e-12)
    made.c.setVal(1.9999)
    assert slope.getVal() == pytest.approx(-0.00595436342457992, rel=1e-8)
    assert made.c.getVal() == pytest.approx(1.9989, rel=1e-12)
    many = slope.value({"c": np.array([0.00005, 1.0, 1.9999]), "x": 1.5})
    assert many[0] == pytest.approx(-0.552328337248608, rel=1e-9) and many[1] < many[2] < 0
    capsys.readouterr()


def test_a_higher_derivative_needs_both_sides_but_of_a_constant(capsys: Any) -> None:
    made = Weighted()
    made.x.setVal(1.5)
    made.c.setVal(1.9999)
    with pytest.raises(RuntimeError, match="variable value is to close to limits"):
        made.shape.derivative(made.c, RooArgSet(made.x), 2, 1e-3).getVal()
    assert "ERROR:Eval -- error in numerical derivator" in capsys.readouterr().out
    assert made.shape.derivative(made.c, RooArgSet(made.x), 3, 1e-5).compute({}) != 0
    flat = RooGenericPdf("flat", "", "1+0*c", made.c)
    assert flat.derivative(made.c, 2).getVal() == 0
    with pytest.raises(ValueError, match="derivation order must be 1, 2 or 3"):
        flat.derivative(made.c, 4)
    with pytest.raises(RuntimeError, match="2 \\* epsilon is larger than the variable range"):
        flat.derivative(made.c, 1, 3.0).getVal()
