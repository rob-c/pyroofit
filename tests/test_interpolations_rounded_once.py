"""HistFactory's interpolation codes to the last bit, as ``reference/interpolations.C`` has them.

Each line is a code, two parameters, the nominal value and two low and high ones, and what a
``FlexibleInterpVar`` and a ``PiecewiseInterpolation`` of them are in ROOT 6.40.04.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyroofit.collections import RooArgList
from pyroofit.fitting import hfinterpolation
from pyroofit.pdfs.histfactory import FlexibleInterpVar, PiecewiseInterpolation
from pyroofit.variables import RooRealVar
from rootsnumbers import roots

LINES = [
    line.split()
    for line in (Path(__file__).parent / "reference" / "interpolations.out")
    .read_text()
    .splitlines()
]


def _variables(values: list[float]) -> list[RooRealVar]:
    names = ("a", "b", "n", "l1", "h1", "l2", "h2")
    return [RooRealVar(*one, -20, 20) for one in zip(names, names, values, strict=True)]


def _flexible(code: int, values: list[float]) -> FlexibleInterpVar:
    a, b, *_ = _variables(values)
    _, _, n, l1, h1, l2, h2 = values
    made = FlexibleInterpVar("f", "", RooArgList(a, b), n, [l1, l2], [h1, h2])
    made.setAllInterpCodes(code)
    return made


@pytest.mark.parametrize("line", LINES)
def test_an_interpolation_has_roots_value(line: list[str]) -> None:
    code, values = int(line[0]), [float(value) for value in line[1:8]]
    a, b, n, l1, h1, l2, h2 = _variables(values)
    moved = PiecewiseInterpolation(
        "p", "", n, RooArgList(l1, l2), RooArgList(h1, h2), RooArgList(a, b)
    )
    moved.setAllInterpCodes(code)
    assert moved.getVal() == roots(float(line[9]), rel=1e-13)
    columns = {"n": np.full(3, values[2])}
    assert np.asarray(moved.compute(columns)).tolist() == [roots(float(line[9]), rel=1e-13)] * 3
    if line[8] != "-":
        assert _flexible(code, values).getVal() == roots(float(line[8]), rel=1e-13)


def test_a_fits_kept_polynomial_is_the_interpolations_own() -> None:
    """A fit keeps the polynomial's coefficients; what it adds up is the same to the last bit."""
    seen = 0
    for line in LINES:
        if line[0] in ("4", "5"):
            node = _flexible(int(line[0]), [float(value) for value in line[1:8]])
            kept = hfinterpolation.prepare(node)
            assert kept is not None and kept() == node.getVal()
            seen += 1
    assert seen == 24
