"""Moments and cubatures that run out of evaluations: where they do is ROOT's, to its rounding.

The numbers are ROOT 6.40.04's on arm64, of a histogram of fifty by fifty bins made here.
"""

from __future__ import annotations

from typing import Any

import pytest
from pymaths import contraction

from pyroofit.collections import RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.functions import RooFormulaVar, RooProduct
from pyroofit.pdfs.histpdf import RooHistPdf
from pyroofit.variables import RooRealVar

Surface = tuple[RooRealVar, RooRealVar, RooDataHist]


@pytest.fixture(scope="module")
def surface() -> Surface:
    x, y = RooRealVar("x", "x", -5, 15), RooRealVar("y", "y", -5, 15)
    for one in (x, y):
        one.setBins(50)
    both = RooArgSet(x, y)
    data = RooDataHist("h", "", both)
    for i in range(50):
        for j in range(50):
            x.setVal(-4.8 + 0.4 * i)
            y.setVal(-4.8 + 0.4 * j)
            slope = 1.0 + (i * 7 + j * 3) % 5 + (i < 20) * (j % 7)
            data.add(both, slope + 30.0 / (1 + (i - 18) ** 2 + (j - 20) ** 2))
    return x, y, data


@pytest.mark.parametrize(
    ("order", "along_x", "along_y"),
    [(0, 36358.833841546555, 55366.82513514711), (1, 36284.85582870898, 55328.41165558971)],
)
def test_a_cubature_that_runs_out_is_rounded_as_the_compiler_rounds_it(
    surface: Surface, order: int, along_x: float, along_y: float
) -> None:
    x, y, data = surface
    density = RooHistPdf("f", "", RooArgSet(x, y), data, order)
    for one, expected in ((x, along_x), (y, along_y)):
        product = RooProduct("p", "", [density, one])
        found = product.createIntegral(RooArgSet(x, y)).getVal()
        # Where nothing is fused the errors of the boxes are other roundings: the cuts may differ.
        assert found == (expected if contraction.CONTRACTS else pytest.approx(expected, rel=1e-6))


@pytest.mark.parametrize(
    ("order", "expected"),
    [(0, (3.2813313337360306, 5.606393364451483, 5.0026693948082555, 5.631507298821127)),
     (1, (3.2805919191713984, 5.6072841895972, 5.002360793019945, 5.6331028455347285))],
)  # fmt: skip
def test_a_moment_over_a_set_is_of_the_density_normalised_over_it(
    surface: Surface, order: int, expected: Any
) -> None:
    x, y, data = surface
    both = RooArgSet(x, y)
    density = RooHistPdf("f", "", both, data, order)
    found = [q.getVal() for v in (x, y) for q in (density.mean(v, both), density.sigma(v, both))]
    # The last digits are the sums' order; the normalisation itself moves the eighth.
    assert found == pytest.approx(expected, rel=1e-13 if contraction.CONTRACTS else 1e-6)


def test_a_formula_has_the_bins_of_the_first_input_that_has_any(
    surface: Surface, capsys: pytest.CaptureFixture[str]
) -> None:
    x, y, data = surface
    density = RooHistPdf("f", "", RooArgSet(x, y), data, 0)
    edges = RooFormulaVar("v", "@0*@1", [x, density]).bin_boundaries("x")
    assert len(edges) == 51 and (edges[0], edges[-1]) == (-5.0, 15.0)
    assert RooFormulaVar("w", "@0+1", [x]).bin_boundaries("x") is None
    density.sigma(x, RooArgSet(x, y)).getVal()
    assert "substituting default binning" not in capsys.readouterr().out
