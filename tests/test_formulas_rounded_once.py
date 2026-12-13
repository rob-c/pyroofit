"""RooFit's closed forms to their last bit: values alone, values in a fit, integrals and sums.

``reference/shapes.C``, ``integrals.C`` and ``sums.C`` print them from ROOT 6.40.04. A value
asked for alone is ``evaluate()``'s and one among a likelihood's events is ``RooBatchCompute``'s,
which are different formulas for many densities; and where a product is added to something, the
compiler ROOT was built with rounds the two once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyroofit import batchforms, kernels, mathsfuncs
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.fitting.hfprogram import Program
from pyroofit.functions import RooPolyVar
from pyroofit.pdfs import basic, shapes
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.chisquare import RooChiSquarePdf
from pyroofit.pdfs.gamma import RooGamma
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.variables import RooConstVar, RooRealVar
from rootsnumbers import roots

REFERENCE = Path(__file__).parent / "reference"

#: What calls a gamma function ROOT has from Cephes or from the C library and Python has not:
#: the last few digits of its logarithm are all that can be asked for.
ANOTHER_GAMMA = {("gamma", 0), ("chi2", 0), ("chi2", 1), ("pois", 0)}


def _lines(name: str) -> list[list[str]]:
    return [line.split() for line in (REFERENCE / f"{name}.out").read_text().splitlines()]


def _const(value: float) -> RooConstVar:
    return RooConstVar(str(value), "", value)


def _densities(x: Any, a: Any, b: Any, c: Any, d: Any, e: Any) -> dict[str, Any]:
    coefs, positive = RooArgList(d, b, c, e), RooArgList(b, c, e)
    return {
        "gauss": basic.RooGaussian("gauss", "", x, a, b),
        "bifur": shapes.RooBifurGauss("bifur", "", x, a, b, c),
        "bw": shapes.RooBreitWigner("bw", "", x, a, b),
        "cb": shapes.RooCBShape("cb", "", x, a, b, d, c),
        "expo": basic.RooExponential("expo", "", x, d),
        "poly": basic.RooPolynomial("poly", "", x, coefs),
        "cheb": basic.RooChebychev("cheb", "", x, coefs),
        "bern": basic.RooBernstein("bern", "", x, positive),
        "bern4": basic.RooBernstein("bern4", "", x, RooArgList(b, c, e, b, c)),
        "argus": shapes.RooArgusBG("argus", "", x, _const(8.2), d, b),
        "landau": shapes.RooLandau("landau", "", x, a, b),
        "logn": shapes.RooLognormal("logn", "", x, b, _const(1.7)),
        "gamma": RooGamma("gamma", "", x, b, c, _const(0.1)),
        "chi2": RooChiSquarePdf("chi2", "", x, b),
        "pois": shapes.RooPoisson("pois", "", x, b, True),
    }


def _shapes() -> list[Any]:
    """Each density's name with its shape's numbers and the points ROOT has values at."""
    lines = _lines("shapes")
    return [
        pytest.param(head[0], head[1:], np.array(lines[at + 1 : at + 13], dtype=float),
                     id=f"{head[0]}-{at // 13 % 4}")
        for at, head in enumerate(lines) if at % 13 == 0
    ]  # fmt: skip


def _expected(name: str, batch: int, column: Any) -> Any:
    values = column.tolist()
    return pytest.approx(values, rel=2e-14) if (name, batch) in ANOTHER_GAMMA else roots(values)


@pytest.mark.parametrize("name, shape, points", _shapes())
def test_a_density_has_roots_value_alone_and_in_a_likelihood(
    name: str, shape: list[str], points: Any
) -> None:
    x = RooRealVar("x", "", 0.5, 8)
    rest = [RooRealVar(one, "", float(v), -30, 30) for one, v in zip("abcde", shape, strict=True)]
    pdf = _densities(x, *rest)[name]
    with kernels.likelihood(), np.errstate(all="ignore"):
        batch = np.broadcast_to(pdf.compute({"x": points[:, 0]}), 12)
    assert batch.tolist() == _expected(name, 1, points[:, 2])
    alone = []
    for value in points[:, 0]:
        x.setVal(float(value))
        alone.append(pdf.getVal())
    assert alone == _expected(name, 0, points[:, 1])


@pytest.mark.parametrize("line", _lines("integrals"), ids=lambda line: line[0])
def test_a_densitys_integrals_are_roots(line: list[str]) -> None:
    at, c0, c1, c2, c3, n, alpha, low, high, value, whole, part = map(float, line[1:])
    x = RooRealVar("x", "", at, -3, 8)
    x.setRange("part", -1.5, 5)
    c = [RooRealVar(f"c{i}", "", one, -10, 10) for i, one in enumerate((c0, c1, c2, c3))]
    width, other = RooRealVar("low", "", low, 0.1, 10), RooRealVar("high", "", high, 0.1, 10)
    power, turn = RooRealVar("n", "", n, 0.5, 20), RooRealVar("alpha", "", alpha, -5, 5)
    pdf = {
        "cheb": lambda: basic.RooChebychev("cheb", "", x, RooArgList(*c)),
        "poly": lambda: basic.RooPolynomial("poly", "", x, RooArgList(*c)),
        "even": lambda: basic.RooPolynomial("even", "", x, RooArgList(*c[:3]), 0),
        "bern": lambda: basic.RooBernstein("bern", "", x, RooArgList(width, other, power, c[3])),
        "two": lambda: shapes.RooBifurGauss("two", "", x, c[3], width, other),
        "ball": lambda: shapes.RooCBShape("ball", "", x, c[3], width, turn, power),
        "fall": lambda: basic.RooExponential("fall", "", x, c[0]),
        "bell": lambda: basic.RooGaussian("bell", "", x, c[3], width),
    }[line[0]]()
    over = RooArgSet(x)
    found = [pdf.getVal(), pdf.createIntegral(over).getVal(),
             pdf.createIntegral(over, Range="part").getVal()]  # fmt: skip
    assert found == roots([value, whole, part], rel=1e-11)


@pytest.fixture(scope="module")
def sums() -> Any:
    """``sums.C``'s parameters, its eight likelihoods and integral, and its two sums."""
    x = RooRealVar("x", "", 0, 11)
    for name, low, high in (("r", 0.0, 5.0), ("left", 0.0, 3.0), ("right", 6.0, 11.0)):
        x.setRange(name, low, high)
    mean = RooRealVar("mean", "", 5)
    a0, a1, f = (RooRealVar(name, "", 0.5, 0.0, 1.0) for name in ("a0", "a1", "f"))
    ns, nb = (RooRealVar(name, "", 60, 0.0, 1000) for name in ("ns", "nb"))
    narrow = basic.RooGaussian("g1", "", x, mean, RooRealVar("w1", "", 0.5))
    wide = basic.RooGaussian("g2", "", x, mean, RooRealVar("w2", "", 1))
    bkg = basic.RooChebychev("bkg", "", x, RooArgList(a0, a1))
    sig = RooAddPdf("sig", "", RooArgList(narrow, wide), f)
    model = RooAddPdf("model", "", RooArgList(bkg, sig), RooArgList(nb, ns))
    data = RooDataSet("data", "", RooArgSet(x))
    for value in _lines("sums")[0][1:]:
        x.setVal(float(value))
        data.add(RooArgSet(x))
    every = [
        pdf.createNLL(data, **options)
        for pdf in (sig, model)
        for options in ({}, {"Range": "r"}, {"Range": "left,right"})
    ]
    every.append(model.createNLL(data, Range="r", Extended=False))
    over = RooArgSet(x)
    every.append(model.createIntegral(over, NormSet=over, Range="r"))
    return x, (a0, a1, f, ns, nb), every, (sig, model)


@pytest.mark.parametrize("line", _lines("sums")[1:])
def test_a_sum_of_densities_is_added_as_root_adds_it(sums: Any, line: list[str]) -> None:
    x, params, every, pdfs = sums
    for param, value in zip(params, line, strict=False):
        param.setVal(float(value))
    found = [one.getVal() for one in every]
    x.setVal(4.5)
    found += [pdf.getVal(RooArgSet(x)) for pdf in pdfs]
    assert found == roots([float(value) for value in line[5:]], rel=1e-12)


@pytest.mark.parametrize("lowest", [0, 1, 3])
def test_a_polynomials_kernel_has_the_orders_below_the_lowest(lowest: int) -> None:
    x = RooRealVar("x", "", 2.0, 0, 8)
    args = (x, RooArgList(_const(1.5), _const(-0.25)), lowest)
    density, function = basic.RooPolynomial("p", "", *args), RooPolyVar("f", "", *args)
    with kernels.likelihood():
        found = density.compute({"x": 2.0}), function.compute({"x": 2.0})
    assert found == (2.0**lowest + (1.0 if lowest else 0.0), 2.0**lowest)


def test_landaus_kernel_covers_every_range_and_no_width() -> None:
    """The eight of CERNLIB's ranges against the function they approximate."""
    from pyroofit._special import landau_pdf

    at = np.array([-6.0, -2.0, 0.5, 3.0, 8.0, 30.0, 200.0, 500.0])
    assert batchforms.landau(at, 0.0, 1.0) == pytest.approx(landau_pdf(at), rel=1e-12)
    assert batchforms.landau(at, 0.0, -1.0).tolist() == [0.0] * 8
    assert float(batchforms.landau(0.5, 0.0, 1.0)) == pytest.approx(float(landau_pdf(0.5)))


def test_a_standard_lognormals_kernel_takes_the_logarithms_themselves() -> None:
    x, mean, width = (
        RooRealVar(*one, 0.1, 9) for one in (("x", "", 2), ("m", "", 1), ("k", "", 1))
    )
    pdf = shapes.RooLognormal("l", "", x, mean, width, True)
    alone = pdf.getVal()
    with kernels.likelihood():
        assert float(pdf.compute({})) == pytest.approx(alone, rel=1e-14)
    assert float(pdf.compute({"x": -1.0})) == 0.0


def test_a_compiled_sum_of_histograms_is_added_as_the_sum_itself_is() -> None:
    """HistFactory's likelihoods are written out as plain arithmetic, rounded as any other's."""
    levels = [RooRealVar(f"f{i}", "", value, 0.0, 9.0) for i, value in enumerate((0.1, 0.7, 1.3))]
    scales = [RooRealVar(f"c{i}", "", value, 0.0, 9.0) for i, value in enumerate((0.3, 2.7, 1.1))]
    total = RooRealSumPdf("total", "", RooArgList(*levels), RooArgList(*scales), True)
    predict, source = Program({}, 1).build(total)
    with kernels.likelihood():
        assert predict() == (float(total.compute({})),)
    assert source.count("_fmuladd") == 3


@pytest.mark.parametrize("low, high", [(-3.0, 1.0), (4.0, 9.0)])
def test_a_two_sided_gaussians_integral_on_one_side_is_that_sides(low: float, high: float) -> None:
    both = mathsfuncs.bifurgauss_integral(low, high, 2.0, 1.5, 1.5)
    assert both == pytest.approx(mathsfuncs.gaussian_integral(low, high, 2.0, 1.5), rel=1e-12)


@pytest.mark.parametrize("name", ["gamma", "pois"])
def test_one_events_kernel_is_the_columns(name: str) -> None:
    """A toy evaluates one event over and over, for which there is a form without arrays."""
    x = RooRealVar("x", "", 3.0, 0.5, 8)
    rest = [RooRealVar(one, "", 1.7, -30, 30) for one in "abcde"]
    pdf = _densities(x, *rest)[name]
    with kernels.likelihood():
        one = float(pdf.compute({"x": 3.0}))
        assert one == float(pdf.compute({"x": np.array([3.0, 4.0])})[0])
