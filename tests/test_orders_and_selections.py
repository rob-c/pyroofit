"""Whose random number is whose, which terms of a sum are drawn, and what a likelihood is called."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.cmdargs import Commands, RooCmdArg
from pyroofit.collections import RooArgSet
from pyroofit.fitting.nll import RooNLLVar
from pyroofit.functions import RooFormulaVar
from pyroofit.generation.contexts import Asked, sampled
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.rng import generator
from pyroofit.selection import held, selecting
from pyroofit.variables import RooConstVar, RooRealVar


class Sum:
    """``x^2 y + 2 y x`` over the unit square: integrals of a sixth and a half."""

    def __init__(self) -> None:
        self.x, self.y = RooRealVar("x", "x", 0, 1), RooRealVar("y", "y", 0, 1)
        self.terms = [RooFormulaVar("a", "x*x*y", [self.x, self.y]),
                      RooFormulaVar("b", "x*y", [self.x, self.y])]  # fmt: skip
        self.pdf = RooRealSumPdf("s", "s", self.terms, [RooConstVar("1", "", 1),
                                                       RooConstVar("2", "", 2)])  # fmt: skip


def test_the_observables_sampled_are_in_the_order_asked_for() -> None:
    made = Sum()
    asked = Asked(["y", "x"])
    assert asked == frozenset({"x", "y"})
    assert [one.GetName() for one in sampled(made.pdf, asked)] == ["y", "x"]
    assert [one.GetName() for one in sampled(made.pdf, frozenset({"x", "y"}))] == ["x", "y"]
    assert [one.GetName() for one in sampled(made.pdf, asked, frozenset({"y"}))] == ["x"]


def test_an_observable_the_density_could_have_drawn_is_sampled_after_those_it_could_not() -> None:
    """``x`` serves the density itself and ``y`` only through a formula: ``y`` is first, though
    asked for last."""
    x, y = RooRealVar("x", "x", 0, 1), RooRealVar("y", "y", 0, 1)
    pdf = RooGenericPdf("g", "g", "1+x*f", [x, RooFormulaVar("f", "y*y", [y])])
    assert [one.GetName() for one in sampled(pdf, Asked(["x", "y"]))] == ["y", "x"]


def test_two_orders_of_the_variables_generate_different_events() -> None:
    made, columns = Sum(), []
    for order in ([made.x, made.y], [made.y, made.x], [made.x, made.y]):
        generator().SetSeed(7)
        columns.append(made.pdf.generate(RooArgSet(order), 50).column("x"))
    np.testing.assert_array_equal(columns[0], columns[2])
    assert not np.array_equal(columns[0], columns[1])


def test_a_selected_term_is_integrated_alone_and_normalised_by_the_whole() -> None:
    made, both = Sum(), frozenset({"x", "y"})
    made.x.setVal(0.5)
    assert held() is None
    with selecting({"a"}):
        assert held() == {"a"}
        part = made.pdf.fraction(frozenset({"y"}), {}, both, None)
    # One eighth of the whole's two thirds.
    assert part == pytest.approx(0.125 / (2 / 3), rel=1e-9)
    assert made.pdf.fraction(frozenset({"y"}), {}, both, None) == pytest.approx(0.625 * 1.5)


def test_an_empty_string_does_not_replace_an_option_given_before_it() -> None:
    suffix = RooCmdArg("CurveNameSuffix", "_Comp[b]")
    assert Commands([suffix, RooCmdArg("CurveNameSuffix", "")]).get("CurveNameSuffix") == "_Comp[b]"
    assert Commands([RooCmdArg("CurveNameSuffix", "")]).get("CurveNameSuffix") == ""


def test_a_formula_prints_numbered_until_it_is_redirected(capsys: Any) -> None:
    x, y = RooRealVar("x", "x", 2, 0, 5), RooRealVar("y", "y", 3, 0, 5)
    formula = RooFormulaVar("f", "f", "x*y+@0", [x, y])
    formula.Print()
    formula.cloneTree().Print()
    assert capsys.readouterr().out == (
        'RooFormulaVar::f[ actualVars=(x,y) formula="x[0]*x[1]+x[0]" ] = 8\n'
        'RooFormulaVar::f[ actualVars=(x,y) formula="x*y+@0" ] = 8\n'
    )
    assert RooFormulaVar("k", "2*3").expression() == "2*3"


def test_the_likelihood_handed_out_is_the_wrapper_round_its_sum(capsys: Any) -> None:
    x = RooRealVar("x", "x", -5, 5)
    mean, width = RooRealVar("m", "m", 0, -5, 5), RooRealVar("s", "s", 1, 0.1, 5)
    pdf = RooGaussian("g", "g", x, mean, width)
    generator().SetSeed(7)
    data = pdf.generate(x, 20)
    alone = RooNLLVar(pdf, data, name="mine")
    assert alone.ClassName() == "RooNLLVar" and "topNode" not in alone.printArgs()
    nll = pdf.createNLL(data)
    assert (nll.GetName(), nll.GetTitle(), nll.ClassName()) == (
        "RooEvaluatorWrapper", "RooEvaluatorWrapper", "RooAbsReal")  # fmt: skip
    assert nll.printArgs() == "[ topNode=nll_g_over_g_Int[x]_gData paramSet=(m,s) ]"
    capsys.readouterr()
    assert nll.defaultErrorLevel() == 0.5
    assert "defaultErrorLevel(nll_g_over_g_Int[x]_gData)" in capsys.readouterr().out
