"""A formula evaluates the inputs its node has now, whatever it was first written with."""

from __future__ import annotations

import pytest

from pyroofit.customizer import RooCustomizer
from pyroofit.formula import RooFormula
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.variables import RooRealVar


@pytest.mark.parametrize("expression", ["@0 * 2 + @1", "x * 2 + y"])
@pytest.mark.parametrize("kind", [RooFormulaVar, RooGenericPdf])
def test_a_customised_formula_takes_the_substitutes_value(kind: type, expression: str) -> None:
    x, y, z = RooRealVar("x", "x", 1.0), RooRealVar("y", "y", 5.0), RooRealVar("z", "z", 3.0)
    made = kind("f", expression, [x, y])
    customizer = RooCustomizer(made, "new")
    customizer.replaceArg(x, z)
    copied = customizer.build(False)
    assert copied.getVal() == 11.0
    assert copied.compute({"z": 4.0}) == 13.0
    assert made.getVal() == 7.0  # the original, whose formula the copy shares, is as it was


def test_a_formula_by_itself_evaluates_the_variables_it_was_given() -> None:
    x = RooRealVar("x", "x", 2.0)
    assert RooFormula("x * x", [x]).evaluate({}) == 4.0
