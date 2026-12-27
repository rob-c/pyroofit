"""The coefficient ranges and normalisation sets of a sum, and the curve identity it uses.

These are the behaviours ROOT 6.40.04's ``testRooAddPdf.cxx`` pins: ``ProjCacheTest``,
``Issue10988``, ``ImplicitDimensions`` and ``RecursiveCoefficients``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooGaussian, RooPolynomial, RooUniform
from pyroofit.pdfs.histpdf import RooHistPdf
from pyroofit.plot.curve import RooCurve
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def _histograms() -> tuple[RooRealVar, RooAddPdf, RooArgSet]:
    """``ProjCacheTest``'s two four-bin templates and their sum."""
    x = RooRealVar("x", "x", 0, 4)
    x.setBins(4)
    for name, low, high in (("B1", 0, 2), ("B2", 2, 4), ("FULL", 0, 4)):
        x.setRange(name, low, high)
    first = RooDataHist("dh1", "dh1", RooArgSet(x))
    second = RooDataHist("dh2", "dh2", RooArgSet(x))
    for i in range(4):
        first.set(i, i + 1, 0.0)
        second.set(i, 4.0 - i, 0.0)
    pdf1 = RooHistPdf("pdf1", "pdf1", x, first)
    pdf2 = RooHistPdf("pdf2", "pdf2", x, second)
    fraction = RooRealVar("frac", "frac", 0.5, 0, 1)
    return x, RooAddPdf("pdf", "pdf", RooArgList(pdf1, pdf2), fraction), RooArgSet(x)


@pytest.mark.parametrize("fixed_norm", [False, True])
def test_a_fixed_coefficient_range_keeps_the_fractions_referred_to_it(fixed_norm: bool) -> None:
    x, pdf, norm = _histograms()
    x.setRange(2, 4)
    pdf.fixCoefRange("FULL")
    if fixed_norm:
        pdf.fixCoefNormalization(norm)
    x.setVal(2.5)
    assert pdf.getVal(norm) == pytest.approx(0.5, abs=1e-6)
    x.setVal(3.5)
    assert pdf.getVal(norm) == pytest.approx(0.5, abs=1e-6)


def test_selecting_a_coefficient_range_or_norm_set_only_moves_what_was_not_fixed() -> None:
    x = RooRealVar("x", "x", 0, 4)
    first = RooUniform("u1", "", x)
    second = RooUniform("u2", "", x)
    inner = RooAddPdf("inner", "", RooArgList(first, second), RooRealVar("fi", "", 0.5, 0, 1))
    flat = RooPolynomial("flat", "", x)
    outer = RooAddPdf("outer", "", RooArgList(inner, flat), RooRealVar("fo", "", 0.5, 0, 1))
    outer.selectNormalizationRange("left", False)
    outer.selectNormalizationRange("right", False)
    assert outer.getCoefRange() == "left"
    outer.selectNormalizationRange("right", True)
    assert outer.getCoefRange() == "right"
    outer.selectNormalization(None, True)
    assert outer.getCoefRange() == "right"
    outer.selectNormalization(RooArgSet(x), False)
    assert outer.getCoefNormalization().names() == ["x"]
    outer.selectNormalization(RooArgSet(x), False)
    assert outer.getCoefNormalization().names() == ["x"]
    outer.selectNormalization(None, True)
    assert outer.getCoefNormalization().names() == ["x"]
    outer.fixAddCoefRange("FULL")
    outer.fixAddCoefNormalization(RooArgSet(x))
    assert outer.getCoefRange() == "FULL" and inner.getCoefRange() == "FULL"
    assert outer.getCoefNormalization().names() == ["x"]
    assert inner.getCoefNormalization().names() == ["x"]
    formula = RooFormulaVar("formula", "x + 1", RooArgList(x))
    assert formula.fixAddCoefNormalization(RooArgSet(x)) is None
    assert formula.fixAddCoefRange("FULL") is None


def test_a_ranged_likelihood_with_a_sum_coefficient_range_holds_two_component_integrals() -> None:
    x = RooRealVar("x", "", 0, 1)
    gaussian = RooGaussian("g", "", x, 0.5, 0.2)
    uniform = RooUniform("u", "", x)
    fraction = RooRealVar("f", "", 0.5, 0, 1)
    model = RooAddPdf("a", "", RooArgList(gaussian, uniform), fraction)
    data = RooDataSet("d", "d", RooArgSet(x))
    for value in (0.1, 0.5, 0.9):
        x.setVal(value)
        data.add(RooArgSet(x))
    x.setRange("limited", 0.2, 0.8)
    nll = model.createNLL(
        data,
        RooCmdArg("Range", "limited"),
        RooCmdArg("SumCoefRange", "limited"),
        RooCmdArg("EvalBackend", "cpu"),
    )
    assert model.getCoefRange() == "limited"
    nodes = RooArgList()
    nll.treeNodeServerList(nodes)
    assert sum(node.InheritsFrom("RooRealIntegral") for node in nodes) == 2


def test_a_workspace_copied_from_another_owns_its_own_model() -> None:
    source = RooWorkspace("w1")
    source.factory("x[3., 0., 10.]")
    source.var("x").setRange("range_int", 0.0, 4.0)
    source.factory(
        "AddPdf::sum(Gaussian(x, mean1[1.], sigma1[2., 0.1, 10.]), "
        "Gaussian(x, mean2[5.], sigma2[10., 0.1, 10.]), coef[0.3])"
    )
    copied = RooWorkspace(source)
    assert copied.GetName() == "w1"
    assert copied.var("x") is not source.var("x")
    assert copied.pdf("sum") is not source.pdf("sum")
    copied_leaves = list(copied.pdf("sum").leaves())
    assert any(one is copied.var("x") for one in copied_leaves)
    assert all(one is not source.var("x") for one in copied_leaves)
    before = source.pdf("sum").createIntegral(
        source.var("x"), RooArgSet(source.var("x")), "range_int"
    ).getVal()
    source.var("x").setRange("fixCoefRange", 0.0, 1.0)
    source.pdf("sum").fixCoefRange("fixCoefRange")
    copied.var("x").setRange("fixCoefRange", 0.0, 1.0)
    copied.pdf("sum").fixCoefRange("fixCoefRange")
    after_source = source.pdf("sum").createIntegral(
        source.var("x"), RooArgSet(source.var("x")), "range_int"
    ).getVal()
    after_copy = copied.pdf("sum").createIntegral(
        copied.var("x"), RooArgSet(copied.var("x")), "range_int"
    ).getVal()
    assert after_source != before
    assert after_copy == after_source


def _curve(xs: list[float], ys: list[float]) -> Any:
    made = object.__new__(RooCurve)
    made.x = np.asarray(xs, dtype=float)
    made.y = np.asarray(ys, dtype=float)
    return made


def test_a_curve_is_identical_when_its_interior_follows_the_other_curve(capsys: Any) -> None:
    reference = _curve([0, 1, 2, 3, 4, 5], [0, 1, 4, 9, 16, 25])
    same_inside = _curve([0, 1, 2, 3, 4, 5], [99, 99, 4, 9, 99, 99])
    assert reference.isIdentical(same_inside) is True
    assert capsys.readouterr().out == ""
    moved = _curve([0, 1, 2, 3, 4, 5], [0, 1, 4.1, 9, 16, 25])
    assert reference.isIdentical(moved, verbose=False) is False
    assert capsys.readouterr().out == ""
    assert reference.isIdentical(moved) is False
    printed = capsys.readouterr().out
    assert "RooCurve::isIdentical[  2] Y tolerance exceeded" in printed
    assert "[Nearest point from ref: j=2" in printed


def test_finding_and_interpolating_a_curve_point_respects_its_tolerance() -> None:
    curve = _curve([0, 1, 2, 3, 4, 5], [0, 1, 4, 9, 16, 25])
    assert curve.findPoint(2.0) == 2
    assert curve.findPoint(2.4, 0.1) == -1
    assert curve.findPoint(2.4, 1.0) == 2
    assert curve.interpolate(2.5) == pytest.approx(6.5)
    assert curve.interpolate(-1) == pytest.approx(0.0)
    assert curve.interpolate(6) == pytest.approx(25.0)
    assert list(curve.interpolate(np.array([1.0, 2.0]))) == [1.0, 4.0]
