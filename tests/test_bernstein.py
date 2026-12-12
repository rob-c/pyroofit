"""``RooStats::BernsteinCorrection`` and the numbers under it, against ROOT 6.40.04's own."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pyroofit import _defaults, kernels
from pyroofit import mathsfuncs as mf
from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.dataset import RooDataSet
from pyroofit.messages import SERVICE
from pyroofit.pdfs.basic import RooBernstein, RooGaussian
from pyroofit.pdfs.effprod import RooEffProd
from pyroofit.rng import generator
from pyroofit.roostats import bernstein
from pyroofit.roostats.bernstein import BernsteinCorrection
from pyroofit.roostats.registry import members
from pyroofit.variables import RooConstVar, RooRealVar
from pyroofit.workspace import RooWorkspace
from rootsnumbers import roots

COEFFICIENTS = [1.0, 0.1, 1.5, 0.37, 2.2, 0.6, 3.1]
QUIET = RooCmdArg("Silence")


class Printed:
    """A histogram that keeps what it is filled with."""

    def __init__(self) -> None:
        self.values: list[float] = []

    def Fill(self, value: float) -> None:
        self.values.append(value)


def workspace() -> RooWorkspace:
    """A Gaussian at zero and two hundred events that are not its own."""
    x, s = RooRealVar("x", "x", -1, 5), RooRealVar("s", "", 1.0, 0.1, 10)
    data = RooDataSet("d", "", [x])
    for i in range(200):
        u = (i + 0.5) / 200
        x.setVal(-1 + 6 * u * u * u)
        data.add([x])
    w = RooWorkspace("w")
    w.Import(data, QUIET)
    w.Import(RooGaussian("g", "", x, RooConstVar("0", "0", 0.0), s), QUIET)
    return w


def few(tolerance: float) -> BernsteinCorrection:
    made = BernsteinCorrection(tolerance)
    made.SetMaxDegree(2)
    made.SetMaxCorrection(3)
    return made


@pytest.mark.parametrize(
    ("count", "value", "whole", "part"),
    [
        (1, 1.0, 6.0, 3.2),
        (2, 0.6445, 3.3000000000000003, 2.096),
        (3, 0.6478575, 5.2, 2.2479703703703704),
        (4, 0.71240020375000013, 4.455, 2.3639755555555544),
        (7, 0.96632777730699992, 7.6028571428571601, 3.0978322523221595),
    ],
)
def test_a_bernstein_polynomial_and_its_integrals_are_roots(
    count: int, value: float, whole: float, part: float
) -> None:
    x = RooRealVar("x", "x", -1, 5)
    x.setRange("r", -0.3, 2.9)
    x.setVal(1.37)
    made = RooBernstein(
        "b", "", x, [RooConstVar(f"c{i}", "", c) for i, c in enumerate(COEFFICIENTS[:count])]
    )
    over = frozenset({"x"})
    found = [
        float(v) for v in (made.getVal(), made.integrate(over, {}), made.integrate(over, {}, "r"))
    ]
    assert found == roots([value, whole, part])


def test_a_likelihoods_events_have_the_kernels_last_digit() -> None:
    """``computeBernstein`` sums what ``evaluate`` nests: ROOT's two values for four events."""
    x = [
        float.fromhex(v)
        for v in ("-0x1.1594b7ccp-1", "0x1.bbc7466ap+0", "0x1.378c480ap+2", "0x1.88c43b0cp+0")
    ]
    alone = [
        float.fromhex(v)
        for v in (
            "0x1.806b295601a33p-1",
            "0x1.0cc012d5a2b29p+0",
            "0x1.662777a57d0c7p+1",
            "0x1.00f4da6de0d67p+0",
        )
    ]
    events = [
        float.fromhex(v)
        for v in (
            "0x1.806b295601a34p-1",
            "0x1.0cc012d5a2b26p+0",
            "0x1.662777a57d0c4p+1",
            "0x1.00f4da6de0d68p+0",
        )
    ]
    made = RooBernstein(
        "b",
        "",
        RooRealVar("x", "x", -1, 5),
        [RooConstVar(f"c{i}", "", c) for i, c in enumerate(COEFFICIENTS)],
    )
    assert list(made.compute({"x": np.array(x)})) == roots(alone)
    with kernels.likelihood():
        assert list(made.compute({"x": np.array(x)})) == roots(events)
    odd = mf.bernstein_events(COEFFICIENTS[:4], np.array([1.37]), -1.0, 5.0)
    assert odd[0] == pytest.approx(0.71240020375000013, rel=1e-14)


def test_a_product_with_an_efficiency_integrates_what_root_integrates() -> None:
    """The density, and an efficiency that is one, come in normalised: the scale at which the
    numerical integral stops, one step sooner here than for the product of the bare two."""
    x, s = RooRealVar("x", "x", -1, 5), RooRealVar("s", "", 1.0, 0, 10)
    nominal = RooGaussian("g", "", x, RooConstVar("0", "0", 0.0), s)
    poly = RooBernstein(
        "p", "", x, [RooConstVar(f"c{i}", "", c) for i, c in enumerate((1.0, 0.1, 1.5))]
    )
    made = RooEffProd("e", "", nominal, poly)
    x.setVal(2.0)
    over = frozenset({"x"})
    assert float(made.value({}, over)) == roots(0.057004672356051132)
    assert float(made.integrate(over, {})) == roots(1.6025226769152598)
    assert float(made.fraction(over, {}, over, None)) == pytest.approx(1.0, rel=1e-12)


def test_degrees_are_added_until_the_greatest_and_told_as_root_tells_them(capsys: Any) -> None:
    w = workspace()
    assert few(0.9999).ImportCorrectedPdf(w, "g", "x", "d") == 2
    said = capsys.readouterr().out
    assert "[#0] PROGRESS:Eval -- BernsteinCorrection::ImportCorrectedPdf -  Doing initial" in said
    assert said.endswith(
        "[#1] INFO:Eval -- ------ Begin Bernstein Correction Log --------\n"
        "degree = 1 -log L(0) = 324.444 -log L(1) = 306.015 q = 36.8579 "
        "P(chi^2_1 > q) = 1.27058e-09\n"
        "degree = 2 -log L(1) = 306.015 -log L(2) = 284.701 q = 42.6279 "
        "P(chi^2_1 > q) = 6.62069e-11\n"
        "------ End Bernstein Correction Log --------\n"
    )
    assert w.pdf("corrected").ClassName() == "RooEffProd" and w.pdf("poly") is not None
    assert (w.var("c_0").isConstant(), w.var("c_2").getMax()) == (True, 3.0)
    assert w.var("c_2").getVal() == pytest.approx(0.145443, rel=1e-3)


def test_one_degree_is_enough_when_the_next_would_be_chance() -> None:
    assert few(1e-12).ImportCorrectedPdf(workspace(), "g", "x", "d") == 1
    assert members()["BernsteinCorrection"] is BernsteinCorrection


def test_what_is_not_in_the_workspace_is_said(capsys: Any) -> None:
    w = workspace()
    capsys.readouterr()
    one, two = Printed(), Printed()
    made = BernsteinCorrection()
    assert made.ImportCorrectedPdf(w, "zz", "x", "d") == -1
    made.CreateQSamplingDist(w, "g", "x", "zz", one, two, 2, 3)
    start = "[#0] ERROR:InputArguments -- Error:  wrong name for pdf or variable or dataset "
    assert capsys.readouterr().out == f"{start}- return -1 \n{start}! \n"
    assert one.values == two.values == []


@pytest.mark.parametrize(
    ("good", "what"), [(0, "nominal model failed - exit"), (1, "corrected model failed")]
)
def test_a_fit_that_fails_ends_the_correction(
    good: int, what: str, monkeypatch: Any, capsys: Any
) -> None:
    states = iter([0] * good + [4])
    monkeypatch.setattr(
        bernstein,
        "_fit",
        lambda pdf, data: SimpleNamespace(status=lambda: next(states), minNll=lambda: 1.0),
    )
    assert BernsteinCorrection().ImportCorrectedPdf(workspace(), "g", "x", "d") == -1
    assert f"BernsteinCorrection::ImportCorrectedPdf  - Error fit with {what}\n" in (
        capsys.readouterr().out
    )


def test_toys_fill_twice_the_gain_of_the_last_degree_and_of_one_more(
    monkeypatch: Any, capsys: Any
) -> None:
    """One toy from ROOT's generator at its seed; a print level above one tells each."""
    w, one, two = workspace(), Printed(), Printed()
    monkeypatch.setitem(_defaults.DEFAULTS, "PrintLevel", -1)
    generator().SetSeed(4357)
    before = SERVICE.globalKillBelow()
    BernsteinCorrection().CreateQSamplingDist(w, "g", "x", "d", one, two, 1, 1)
    assert SERVICE.globalKillBelow() == before
    assert "on toy" not in capsys.readouterr().out
    assert len(one.values) == len(two.values) == 1 and min(one.values + two.values) > -1e-3
    monkeypatch.setitem(_defaults.DEFAULTS, "PrintLevel", 2)
    BernsteinCorrection().CreateQSamplingDist(w, "g", "x", "d", one, two, 1, 1)
    said = capsys.readouterr().out
    assert "[#0] PROGRESS:Generation -- on toy 0\n" in said and "NLL Results: null " in said
