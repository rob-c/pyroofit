"""A binned likelihood's terms to the last bit, as ``reference/binned.C`` prints their sum.

``mu - n log(mu) + log(n!)`` is one expression in ROOT, whose first product its compiler fuses
with the subtraction: a toy study follows the difference, one fit in a few stopping elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.fitting import hffit, parameterbatch
from pyroofit.fitting.minimizer import RooMinimizer
from pyroofit.pdfs.histpdf import RooHistFunc
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.variables import RooRealVar
from rootsnumbers import roots

LINES = [
    [float(value) for value in line.split()]
    for line in (Path(__file__).parent / "reference" / "binned.out").read_text().splitlines()
]


def _filled(name: str, x: Any, contents: list[float]) -> RooDataHist:
    made = RooDataHist(name, "", RooArgSet(x))
    for at, content in enumerate(contents):
        x.setVal(at + 0.5)
        made.add(RooArgSet(x), content)
    return made


@pytest.fixture(scope="module")
def made() -> Any:
    """``binned.C``'s scales, its model, and its likelihood with and without bins' offsets."""
    x = RooRealVar("x", "", 0, 4)
    x.setBins(4)
    s, b = (RooRealVar(name, "", 1, 0, 5) for name in ("s", "b"))
    signal = _filled("ds", x, [1.3, 20.7, 33.1, 4.9])
    background = _filled("db", x, [100.3, 90.1, 81.7, 70.9])
    data = _filled("data", x, [97, 118, 109, 82])
    terms = [RooHistFunc("fs", "", x, signal), RooHistFunc("fb", "", x, background)]
    model = RooRealSumPdf("model", "", RooArgList(*terms), RooArgList(s, b), True)
    model.setAttribute("BinnedLikelihood")
    return s, b, model.createNLL(data), model.createNLL(data, Offset="bin")


@pytest.mark.parametrize("line", LINES)
def test_a_binned_likelihood_is_added_as_root_adds_it(made: Any, line: list[float]) -> None:
    s, b, plain, offset = made
    s.setVal(line[0])
    b.setVal(line[1])
    assert plain.getVal() == roots(line[2], rel=1e-12)
    assert offset.getVal() == roots(line[3], rel=1e-11)


def test_a_fits_compiled_terms_are_the_likelihoods_own(made: Any) -> None:
    s, b, plain, _ = made
    minimizer = RooMinimizer(plain)
    minimizer._optimizing = True
    minimizer.setPrintLevel(-1)
    plan = hffit._prepare(minimizer, minimizer._migrad)
    assert plan is not None
    for line in LINES:
        s.setVal(line[0])
        b.setVal(line[1])
        assert plan.total() == plain.getVal()


def test_a_likelihood_at_many_points_at_once_is_the_likelihood_at_each(made: Any) -> None:
    s, b, plain, _ = made
    points = [line[:2] for line in LINES]
    found = parameterbatch.evaluate(plain, [s, b], points)
    assert found is not None
    assert found.tolist() == pytest.approx([line[2] for line in LINES], rel=1e-12)
