"""``RooFit::Detail::compileForNormSet`` and redirecting a model's inputs.

The numbers are ROOT 6.40.04's, printed by the same steps in PyROOT."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pyroofit.collections import RooArgSet
from pyroofit.detail import Detail
from pyroofit.functions import RooFormulaVar, RooProduct
from pyroofit.pdfs.basic import RooGaussian, RooUniform
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.variables import RooRealVar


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
