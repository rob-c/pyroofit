"""``RooFit::Detail::compileForNormSet`` and redirecting a model's inputs.

The numbers are ROOT 6.40.04's, printed by the same steps in PyROOT."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pyroofit import kernels
from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.detail import Detail
from pyroofit.functions import RooFormulaVar, RooProduct
from pyroofit.normsets import degenerate, evaluating, register
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooGaussian, RooUniform
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.variables import RooRealVar, real_constant


@pytest.fixture
def model():
    x, y = RooRealVar("x", "x", 1, -5, 15), RooRealVar("y", "y", 1, 0, 4)
    m = RooRealVar("m", "m", 2, 0, 4)
    parts = [RooGaussian("gx", "gx", x, m, 1.5), RooGaussian("gy", "gy", y, m, 1.0)]
    product, flat = RooProdPdf("g", "g", parts), RooUniform("u", "u", [x, y])
    ratio = RooFormulaVar("r", "x[0] / x[1]", [product, flat])
    return SimpleNamespace(x=x, y=y, m=m, gx=parts[0], g=product, r=ratio, both=RooArgSet(x, y))


def close(value):
    return pytest.approx(value, rel=1e-8)


def test_a_compiled_density_is_its_normalised_value_whatever_it_is_asked_for(model):
    made = Detail.compileForNormSet(model.gx, model.both)
    assert (made.GetName(), made.GetTitle()) == ("gx_over_gx_Int[x,y]",) * 2
    assert made.ClassName() == "RooFit::Detail::RooNormalizedPdf"
    assert [made.getVal(), made.getVal(model.both)] == [close(0.0532414157)] * 2
    model.x.setVal(3)
    model.m.setVal(1)
    assert made.getVal() == close(0.0273358782)


def test_a_compiled_product_of_densities_is_fixed_and_keeps_its_name(model):
    made = Detail.compileForNormSet(model.g, model.both)
    assert (made.GetName(), made.ClassName()) == ("g", "RooFit::Detail::RooFixedProdPdf")
    assert [made.getVal(), made.getVal(RooArgSet(model.x))] == [close(0.0539879204)] * 2


def test_a_compiled_function_takes_its_products_fixed_and_nothing_normalised_for_no_set(model):
    made = Detail.compileForNormSet(RooProduct("s", "s", [model.r, model.m]), model.both)
    assert (made.GetName(), made.ClassName()) == ("s", "RooProduct")
    assert made.getVal() == close(0.97134357)
    assert made.getVal(model.both) == close(8.63806726)
    assert model.r.getVal() == close(0.485671785)  # the one it was made from is as it was


def test_a_variable_is_compiled_to_itself(model):
    assert Detail.compileForNormSet(model.m, model.both) is model.m


def test_a_single_observable_is_a_normalisation_set_of_one(model):
    made = Detail.compileForNormSet(model.gx, model.x)
    assert made.GetName() == "gx_over_gx_Int[x]"
    assert made.getVal() == close(0.21296566298583922)
    from pyroofit.normset import RooNormalizedPdf

    assert RooNormalizedPdf(model.gx, model.x).getVal() == close(0.21296566298583922)


def test_redirecting_takes_the_inputs_of_the_names_given(model):
    other = RooRealVar("m", "another", 1, 0, 4)
    before = model.r.getVal()
    assert model.r.recursiveRedirectServers(model.both) is False
    assert model.r.getVal() == before
    model.r.recursiveRedirectServers([other])
    model.x.setVal(3)
    assert model.r.getVal() == close(0.411112291)
    assert model.gx.findServer("m") is other


def test_redirecting_says_when_an_input_that_had_to_be_replaced_was_not(model):
    spare = RooUniform("u", "spare", model.x)
    assert model.r.redirectServers([spare], mustReplaceAll=True) is True
    assert model.r.findServer("u") is spare
    stand_in = RooUniform("other", "other", model.x)
    stand_in.setAttribute("ORIGNAME:u")
    model.r.redirectServers([stand_in], nameChange=True)
    assert model.r.findServer("other") is stand_in


# --- what a likelihood's compilation does to an integral it makes constant ------------


def test_the_registry_answers_only_while_its_likelihood_evaluates() -> None:
    node = SimpleNamespace()
    register(node, frozenset({"x"}), 0.2)
    assert degenerate(node) is None  # nothing is evaluating
    with evaluating(frozenset({"x"})):
        assert degenerate(node) == 0.2
    assert degenerate(node) is None  # the likelihood is over


def test_the_registry_answers_whichever_likelihood_is_evaluating() -> None:
    node = SimpleNamespace()
    register(node, frozenset({"x"}), 0.2)
    register(node, frozenset({"y"}), 0.4)
    assert degenerate(node) is None
    with evaluating(frozenset({"y"})):
        assert degenerate(node) == 0.4
    with evaluating(frozenset({"y"})), evaluating(frozenset({"x"})):
        assert degenerate(node) == 0.2  # the inner likelihood's own


def test_an_integrals_compiled_constant_is_the_ratio_of_the_ranges(model) -> None:
    gy = RooGaussian("gy", "gy", model.y, model.m, 1.0)
    intProb = gy.createIntegral(RooArgSet(model.y))
    # over its own variables the compiled wrapper is the reciprocal of its normalisation
    # over the data's, so the integral is the ratio of the two ranges' widths
    assert intProb.compiled_constant({"x": model.x}, None) == pytest.approx(4 / 20)
    assert intProb.getVal() == pytest.approx(2.3925760266452163)  # outside, the real one


def _summed_with_yields(model, yield_sig):
    flat = RooUniform("u", "u", [model.x])
    summed = RooAddPdf("s", "s", RooArgList(model.gx, flat),
                       RooArgList(yield_sig, real_constant(500.0)))  # fmt: skip
    return summed


def test_a_likelihood_compiles_an_integral_disjoint_from_its_data(model) -> None:
    gy = RooGaussian("gy", "gy", model.y, model.m, 1.0)
    intProb = gy.createIntegral(RooArgSet(model.y))  # of a density over y, fitted over x
    summed = _summed_with_yields(model, RooProduct("nsig", "nsig", [intProb, real_constant(50.0)]))
    data = RooDataSet("d", "d", RooArgSet(model.x))
    for value in (0.5, 1.5, 3.0):
        model.x.setVal(value)
        data.add(RooArgSet(model.x))
    nll = summed.createNLL(data, RooCmdArg("Extended", True))
    # compiled, the integral is the ranges' ratio (4/20), not the density's own area
    twin = _summed_with_yields(model, real_constant(0.2 * 50.0))
    assert nll.getVal() == pytest.approx(
        twin.createNLL(data, RooCmdArg("Extended", True)).getVal(), rel=1e-9
    )


def test_an_integral_over_the_likelihoods_observables_is_left_as_it_is(model) -> None:
    intProb = model.gx.createIntegral(RooArgSet(model.x))
    real = intProb.getVal()  # the shape's whole area: nothing between here and the fit moves it
    summed = _summed_with_yields(model, RooProduct("nsig", "nsig", [intProb, real_constant(50.0)]))
    data = RooDataSet("d", "d", RooArgSet(model.x))
    for value in (0.5, 1.5, 3.0):
        model.x.setVal(value)
        data.add(RooArgSet(model.x))
    nll = summed.createNLL(data, RooCmdArg("Extended", True))
    twin = _summed_with_yields(model, real_constant(real * 50.0))
    assert nll.getVal() == pytest.approx(
        twin.createNLL(data, RooCmdArg("Extended", True)).getVal(), rel=1e-9
    )


def test_a_likelihood_normalises_over_the_observables_the_pdf_itself_has(model) -> None:
    gy = RooGaussian("gy", "gy", model.y, model.m, 1.0)
    intProb = gy.createIntegral(RooArgSet(model.y))
    summed = _summed_with_yields(model, RooProduct("nsig", "nsig", [intProb, real_constant(50.0)]))
    data = RooDataSet("d", "d", RooArgSet(model.x, model.y))
    for value in (0.5, 1.5, 3.0):
        model.x.setVal(value)
        model.y.setVal(value)
        data.add(RooArgSet(model.x, model.y))
    nll = summed.createNLL(data, RooCmdArg("Extended", True))
    # not over every column the data carries: the set is the pdf's own observables, so
    # an integral over a variable only the data has is compiled like any other
    twin = _summed_with_yields(model, real_constant(0.2 * 50.0))
    assert nll.getVal() == pytest.approx(
        twin.createNLL(data, RooCmdArg("Extended", True)).getVal(), rel=1e-9
    )


def test_a_projection_gives_every_event_the_observables_own_values_in_a_likelihood(model) -> None:
    projected = model.g.createProjection(RooArgSet(model.x))  # a density over y alone
    model.y.setVal(1.0)
    events = {"y": np.array([0.5, 1.0, 2.0, 3.5])}
    with kernels.likelihood():
        one = float(np.asarray(projected.value(events, frozenset({"y"}))))
    per_event = projected.value(events, frozenset({"y"}))
    at_own = float(np.asarray(projected.value({}, frozenset({"y"}))))
    assert one == pytest.approx(at_own)  # the batch evaluator's one evaluate, broadcast
    assert not np.allclose(per_event, at_own)  # outside a likelihood, each event is its own
