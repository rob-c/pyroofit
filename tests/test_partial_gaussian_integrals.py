"""``RooMultiVarGaussian`` integrated over some of its variables: ROOT 6.40.04's numbers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.functions import RooProduct
from pyroofit.pdfs.multivar import RooMultiVarGaussian
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.shapes import RooPoisson
from pyroofit.variables import RooRealVar


@pytest.fixture
def made() -> tuple[Any, dict[str, Any]]:
    """Three correlated variables, the range of the last too narrow for a closed integral."""
    found = {"x": RooRealVar("x", "x", 0.5, -10, 10), "y": RooRealVar("y", "y", -0.3, -10, 10),
             "z": RooRealVar("z", "z", 0.7, -2, 2)}  # fmt: skip
    means = [RooRealVar(f"m{i}", "", value) for i, value in enumerate((0.1, 0.0, 0.2))]
    cov = np.array([[1, 0.3, 0.2], [0.3, 1.5, -0.1], [0.2, -0.1, 0.5]])
    found["y"].setRange("n", -1, 1)
    found["x"].setRange("w", -8, 8)
    return RooMultiVarGaussian("g", "g", RooArgList(*found.values()), RooArgList(*means),
                               cov), found  # fmt: skip


@pytest.mark.parametrize(
    ("names", "rng", "expected", "numeric"),
    [
        ("x", None, 1.76715903159272, ""),
        ("y", None, 2.22300397171161, ""),
        ("xy", None, 5.46217075542408, ""),
        ("z", None, 1.43591051157329, "z"),
        ("xz", None, 3.90437641796902, "z"),
        ("xyz", None, 12.4312222597771, ""),  # over everything, whatever the ranges
        ("xy", "n", 3.20816107956538, "y"),
        ("xy", "w", 5.46217075542408, ""),
    ],
)
def test_a_variable_wide_enough_is_integrated_in_closed_form(
    made: Any, capsys: Any, names: str, rng: Any, expected: float, numeric: str
) -> None:
    gaussian, variables = made
    over = RooArgSet(*(variables[name] for name in names))
    integral = gaussian.createIntegral(over, *([rng] if rng else []))
    capsys.readouterr()
    assert integral.getVal() == pytest.approx(expected, rel=1e-12)
    said = capsys.readouterr().out
    assert said.endswith(f"to calculate Int({numeric})\n") if numeric else said == ""


def test_the_parameters_constraints_are_normalised_over_are_said_as_given(capsys: Any) -> None:
    """``Constrain``'s own order, and not a name's: ROOT 6.40.04's line for each."""
    n, s = RooRealVar("n", "n", 5, 0, 30), RooRealVar("s", "s", 5, 0, 20)
    b = RooRealVar("b", "b", 1, 0, 3)
    count = RooPoisson("c", "c", n, RooProduct("sb", "sb", RooArgList(s, b)))
    terms = [RooMultiVarGaussian(f"c{one.GetName()}", "", RooArgList(one),
                                 RooArgList(RooRealVar("m", "", 1.0)), np.eye(1))
             for one in (s, b)]  # fmt: skip
    model = RooProdPdf("m", "m", RooArgSet(count, *terms))
    data = RooDataSet("d", "d", RooArgSet(n))
    data.add(RooArgSet(n))
    for given in ((s, b), (b, s)):
        capsys.readouterr()
        model.createNLL(data, RooCmdArg("Constrain", RooArgSet(*given)))
        names = ",".join(one.GetName() for one in given)
        assert f"with respect to the parameters ({names})\n" in capsys.readouterr().out
