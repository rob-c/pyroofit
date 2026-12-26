"""A formula evaluates the inputs its node has now, whatever it was first written with."""

from __future__ import annotations

import pytest

from pyroofit.customizer import RooCustomizer
from pyroofit.formula import RooFormula
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.variables import RooConstVar, RooRealVar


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


def test_the_public_formula_takes_its_name_formula_and_one_variable() -> None:
    x = RooRealVar("x", "x", 1.337)
    form = RooFormula("form", "x+10", x)
    assert form.GetName() == "form"
    assert form.GetTitle() == "x+10"
    assert form.ok()
    assert form.eval(None) == 11.337
    assert form.formulaString() == "x[0]+10"


def test_a_numeric_variable_name_must_be_a_constant_equal_to_it() -> None:
    x = RooRealVar("x", "x", 1.547)
    zero = RooRealVar("0", "0", 0.0)
    with pytest.raises(ValueError, match="Variables with a name that is a number"):
        RooFormula("formula", "x + 0", [x, zero])


def test_a_numeric_constant_is_left_for_the_formula_literal() -> None:
    from pyroofit.variables import real_constant

    const = real_constant(2.0)
    form = RooFormula("f", "2.7*@0", [const])
    assert form.eval(None) == 5.4
    trouble = RooConstVar("3.4", "troubleConst", 2.1)
    with pytest.raises(ValueError, match="value equal to the name"):
        RooFormula("f", "2.7*@0", [trouble])


def test_dangerous_variable_names_do_not_replace_index_expressions() -> None:
    dt = RooRealVar("dt", "dt", -10.0, 10.0)
    x = RooRealVar("x", "x", 1.547)
    zero = RooConstVar("0", "0", 0.0)
    form = RooFormula("formula", "exp(-abs(@0)/@1)*cos(@0*@2)", [dt, x, zero])
    assert form.ok()
    assert form.eval(None) == pytest.approx(1.0)
