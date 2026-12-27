"""The three gaps ROOT 6.40.04's ``testRooAbsPdf.cxx`` found: a conditional batch warning,
a two-dimensional simultaneous draw, and ``RooParametricStepFunction``."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pyroofit import messages, registry
from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.functions import RooFormulaVar
from pyroofit.helpers import HijackMessageStream
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.parametricstep import RooParametricStepFunction
from pyroofit.pdfs.simultaneous import RooSimultaneous
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def _two_dimensional_simultaneous() -> tuple[RooWorkspace, RooSimultaneous, RooCategory]:
    ws = RooWorkspace("ws")
    for line in (
        "Uniform::uniform1({x[1.0, 2.], y[1.0, 2.]})",
        "Uniform::uniform2({x, y})",
        "Gaussian::gauss1(x, mu1[2., 0., 5.], 0.1)",
        "Gaussian::gauss2(x, mu1[2., 0., 5.], 0.1)",
        "Gaussian::gauss3(x, mu1[2., 0., 5.], 0.1)",
        "AddPdf::gauss12(gauss1, gauss2, 0.1)",
        "AddPdf::sig_x(gauss3, gauss12, 0.1)",
        "Uniform::sig_y(y)",
        "ProdPdf::sig(sig_y, sig_x)",
        "AddPdf::model({sig, sig_y, uniform2, uniform1}, {yield[100], yield, yield, yield})",
    ):
        ws.factory(line)
    sample = RooCategory("sample", "sample", {"cat0": 0, "cat1": 1})
    sim = RooSimultaneous("simPdf", "simultaneous pdf", sample)
    sim.addPdf(ws.pdf("model"), "cat0")
    sim.addPdf(ws.pdf("model"), "cat1")
    return ws, sim, sample


def test_a_two_dimensional_simultaneous_draw_fills_every_asked_column() -> None:
    ws, sim, sample = _two_dimensional_simultaneous()
    generator().SetSeed(1337)
    data = sim.generate([sample, ws.var("x"), ws.var("y")])
    assert data.numEntries() == 800
    columns = data.to_numpy()
    assert set(columns) == {"sample", "x", "y"}
    assert set(columns["sample"].tolist()) == {0, 1}
    assert columns["x"].min() >= 1.0 and columns["x"].max() <= 2.0
    assert columns["y"].min() >= 1.0 and columns["y"].max() <= 2.0


def _conditional_workspace() -> tuple[RooWorkspace, RooDataSet]:
    ws = RooWorkspace("ws")
    ws.factory("Product::mean1({factor[1.0, 0.0, 10.0], y[1.0, 5]})")
    ws.factory("Product::mean2({factor})")
    ws.factory("Poisson::model1(x[0, 30], mean1)")
    ws.factory("Poisson::model2(x, mean2)")
    data = RooDataSet("d", "d", RooArgSet(ws.var("x"), ws.var("y")))
    for i in range(4):
        ws.var("x").setVal(1.0 + i)
        ws.var("y").setVal(2.0)
        data.add(RooArgSet(ws.var("x"), ws.var("y")))
    return ws, data


def _batch_warning(ws: RooWorkspace, data: RooDataSet, model: str, backend: str) -> str:
    conditional = RooCmdArg("ConditionalObservables", RooArgSet(ws.var("y")))
    with HijackMessageStream(messages.INFO, messages.TOPICS["FastEvaluations"]) as seen:
        ws.pdf(model).createNLL(data, conditional, RooCmdArg("EvalBackend", backend))
    return seen.str()


def test_a_conditional_batch_likelihood_warns_only_where_its_integral_needs_y() -> None:
    ws, data = _conditional_workspace()
    assert "does not implement the faster batch" in _batch_warning(ws, data, "model1", "cpu")
    assert "does not implement the faster batch" not in _batch_warning(ws, data, "model2", "cpu")
    assert "does not implement the faster batch" not in _batch_warning(ws, data, "model1", "legacy")


def test_the_registry_publishes_the_parametric_step_function() -> None:
    assert registry.find("RooParametricStepFunction") is RooParametricStepFunction


def _formula() -> RooFormulaVar:
    arg = math.sqrt(-8.0 * math.log(0.5))
    gauss = RooGaussian("gauss1", "", 10.0 - arg, 10.0, 2.0)
    return RooFormulaVar("func1", "x[0]", [gauss])


def _step_function(limits: list[float] | None = None) -> tuple[RooRealVar, Any]:
    x = RooRealVar("x", "x", 0.0, 1.0)
    edges = [0.0, 1.0 - 1e-9, 1.0] if limits is None else limits
    pdf = RooParametricStepFunction("pdf", "pdf", x, [_formula()], edges, len(edges) - 1)
    return x, pdf


def test_a_parametric_step_is_the_unnormalised_bin_height_and_integrates_one() -> None:
    x, pdf = _step_function()
    assert pdf.getnBins() == 2
    assert list(pdf.getLimits()) == pytest.approx([0.0, 1.0 - 1e-9, 1.0])
    x.setVal(0.25)
    assert pdf.getVal() == pytest.approx(0.5, rel=1e-12)
    x.setVal(0.9999999995)
    edge = 1.0 - 1e-9
    assert pdf.getVal() == pytest.approx((1.0 - 0.5 * edge) / (1.0 - edge), rel=1e-12)
    names = frozenset({"x"})
    assert pdf.analytic_names(names, None) == names
    assert pdf.analytic(names, {}, None) == 1.0
    assert pdf.analytic(frozenset({"y"}), {}, None) == 0.0
    x.setRange("part", 0.0, 0.25)
    assert pdf.analytic(names, {}, "part") == pytest.approx(0.125, rel=1e-12)
    assert pdf.createIntegral(RooArgSet(x), Range="part").getVal() == pytest.approx(0.125)
    x.setRange("whole", 0.0, 1.0)
    assert pdf.analytic(names, {}, "whole") == pytest.approx(1.0, rel=1e-12)
    x.setRange("middle", 0.25, 0.75)
    assert pdf.analytic(names, {}, "middle") == pytest.approx(0.25, rel=1e-12)


def test_a_parametric_step_answers_zero_outside_its_limits() -> None:
    x = RooRealVar("x", "x", -1.0, 2.0)
    pdf = RooParametricStepFunction("pdf", "pdf", x, [_formula()], [0.0, 1.0], 1)
    x.setVal(-0.1)
    assert pdf.getVal() == 0.0
    x.setVal(1.0)
    assert pdf.getVal() == 0.0
    x.setVal(0.5)
    assert pdf.getVal() == 1.0


def test_a_parametric_steps_binned_likelihood_is_the_unnormalised_reference() -> None:
    x, pdf = _step_function()
    generator().SetSeed(1337)
    data = pdf.generateBinned(x, 10000)
    nll = pdf.createNLL(data, RooCmdArg("EvalBackend", "legacy"))
    assert nll.getVal() == pytest.approx(10000 * -math.log(0.5), rel=1e-9)


def test_a_parametric_step_hints_both_sides_of_each_interior_boundary() -> None:
    _x, pdf = _step_function([0.0, 0.4, 1.0])
    hint = pdf.plot_sampling_hint("x", 0.0, 1.0)
    delta = 1e-9
    assert hint == pytest.approx([delta, 0.4 - delta, 0.4 + delta, 1.0 - delta])
    assert pdf.plot_sampling_hint("y", 0.0, 1.0) is None
    _x2, edge = _step_function()
    assert edge.plot_sampling_hint("x", 0.0, 1.0) == pytest.approx([delta, 1.0 - delta])


def test_a_parametric_step_with_no_bins_answers_zero() -> None:
    x = RooRealVar("x", "x", 0.0, 1.0)
    empty = RooParametricStepFunction("empty", "empty", x, [_formula()], [0.0, 1.0], 0)
    assert empty.getnBins() == 0
    x.setVal(0.25)
    assert empty.getVal() == 0.0
    names = frozenset({"x"})
    assert empty.analytic_names(names, None) == names
    assert empty.analytic(names, {}, None) == 1.0
    assert empty.analytic(names, {}, "part") == 0.0


def test_a_negative_bin_count_warns_and_becomes_zero(capsys: Any) -> None:
    x = RooRealVar("x", "x", 0.0, 1.0)
    pdf = RooParametricStepFunction("pdf", "pdf", x, [_formula()], [0.0, 1.0], -1)
    assert pdf.getnBins() == 0
    assert "nBins must be >=0" in capsys.readouterr().out
