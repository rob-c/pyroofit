"""Integrals of a sum's terms: a term that does not depend on an observable is still integrated."""

from __future__ import annotations

import pytest

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.functions import RooProduct
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.variables import RooConstVar, RooRealVar


def test_a_constant_term_in_a_sum_is_integrated_over_the_observable_range() -> None:
    """ROOT 6.40.04 fits ``a0 * one`` over ``[-5, 5]`` as ``10 * a0``, not ``a0``."""
    x = RooRealVar("x", "x", -5.0, 5.0)
    a0 = RooRealVar("a0", "a0", 3.0, 1.0, 10.0)
    a1 = RooRealVar("a1", "a1", -2.0, -2.1, -1.9)
    a2 = RooRealVar("a2", "a2", 1.0, 1.0, 5.0)
    x_id = RooProduct("xId", "x", RooArgList(x))
    x_sq = RooProduct("xSq", "x^2", RooArgList(x, x))
    one = RooConstVar("one", "one", 1.0)
    pol = RooRealSumPdf("pol", "pol", RooArgList(one, x_id, x_sq), RooArgList(a0, a1, a2))
    norm = RooArgSet(x)
    assert pol.getNorm(norm) == pytest.approx(113.33333333333333, rel=1e-12)
    for xv, expected in (
        (-4.0, 0.238235294117647),
        (0.0, 0.0264705882352941),
        (2.0, 0.0264705882352941),
        (4.0, 0.0970588235294118),
    ):
        x.setVal(xv)
        assert pol.getVal(norm) == pytest.approx(expected, rel=1e-12)
