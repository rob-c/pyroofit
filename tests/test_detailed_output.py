"""What RooStats keeps of the fits behind its test statistics, against ``reference/detail.C``.

The statistic is one-sided, so the fit at the point tested is left out of some toys: its columns
are not numbers there - and there are none, where the first toy had no such fit.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.messages import FATAL, service
from pyroofit.rng import generator
from pyroofit.roostats.calculators import FrequentistCalculator
from pyroofit.roostats.modelconfig import ModelConfig
from pyroofit.roostats.teststats import ProfileLikelihoodTestStat
from pyroofit.roostats.toymc import ToyMCSampler
from pyroofit.workspace import RooWorkspace

#: A fitted value and its error, to where the minimiser stops on another machine's arithmetic.
CLOSE = {"rel": 1e-5, "abs": 2e-6}

Row = tuple[tuple[str, ...], list[float]]


def _kept(one: Any) -> int:
    return int(one.getAttribute("StoreError")) + 2 * int(one.getAttribute("StoreAsymError"))


def _row(what: str, event: int, weight: float, one: Any) -> Row:
    """A variable as ``detail.C`` prints it: what is said of it, then its numbers."""
    said = (what, str(event), f"{weight:g}", one.GetName(), one.GetTitle(),
            str(int(one.isConstant())), str(_kept(one)))  # fmt: skip
    error = one.getError() if one.hasError() else -1.0
    return said, [one.getVal(), error, one.getAsymErrorLo(), one.getAsymErrorHi()]


def _read(line: str) -> Row:
    head, title, rest = line.split("|")
    what, event, weight, name = head.split(" ", 3)
    constant, kept, *numbers = rest.split()
    said = (what, event, weight, name, title, constant, kept)
    return said, [float(number) for number in numbers]


LINES = (Path(__file__).parent / "reference" / "detail.out").read_text().splitlines()


def _roots(what: str) -> list[Row]:
    return [_read(line) for line in LINES if line.startswith(f"{what} ") and line.count("|") == 2]


def _agree(found: list[Row], expected: list[Row]) -> None:
    assert [one[0] for one in found] == [one[0] for one in expected]
    for (said, numbers), (_, roots) in zip(found, expected, strict=True):
        count = 4 if int(said[-1]) & 2 else 2  # an asymmetric error not kept is the last fit's
        assert numbers[:count] == pytest.approx(roots[:count], nan_ok=True, **CLOSE), said


def _tested(seed: int, detail: bool, pulls: bool) -> Any:
    """``test`` of ``detail.C``."""
    generator().SetSeed(seed)
    w = RooWorkspace("w")
    w.factory("SUM::events(s[5,0,50]*Gaussian::sig(x[0,10],5,1),b[20,0,100]*Uniform::flat(x))")
    w.factory("PROD::model(events,Gaussian::known(b0[20,0,100],b,3))")
    w.var("b0").setConstant(True)
    models = {"sb": ModelConfig("sb", w), "bonly": ModelConfig("bonly", w)}
    for name, model in models.items():
        model.SetPdf("model")
        model.SetObservables("x")
        model.SetParametersOfInterest("s")
        model.SetNuisanceParameters("b")
        model.SetGlobalObservables("b0")
        w.var("s").setVal(8 if name == "sb" else 0)
        model.SetSnapshot([w.var("s")])
    w.var("s").setVal(8)
    data = w.pdf("model").generate([w.var("x")], RooCmdArg("Extended"))
    statistic = ProfileLikelihoodTestStat(w.pdf("model"))
    statistic.SetOneSided(True)
    if detail:
        statistic.EnableDetailedOutput(True, pulls)
    calculator = FrequentistCalculator(data, models["bonly"], models["sb"],
                                       ToyMCSampler(statistic, 10))  # fmt: skip
    calculator.SetToys(8, 3)
    calculator.StoreFitInfo(detail)
    return calculator.GetHypoTest()


@pytest.fixture(autouse=True)
def _quiet() -> Any:
    before = service().globalKillBelow()
    service().setGlobalKillBelow(FATAL)
    yield
    service().setGlobalKillBelow(before)
    service().getStream(1).addTopic(16384)  # NumericIntegration, which a ToyMCSampler silences


@pytest.mark.parametrize(("what", "seed"), [("plain", 4359), ("pulls", 4357)])
def test_the_fits_of_every_toy_are_kept_beside_its_statistic(what: str, seed: int) -> None:
    result = _tested(seed, True, what == "pulls")
    kept = {"null": result.GetNullDetailedOutput(), "alt": result.GetAltDetailedOutput(),
            "fits": result.GetFitInfo()}  # fmt: skip
    for which, data in kept.items():
        name = f"{what}-{which}"
        assert f"{name} |{data.GetName()}|{data.GetTitle()}| {data.numEntries()}" in LINES
        assert data.store_names() == ("", "")
        found = [_row(name, event, data.weight(), one) for event in range(data.numEntries())
                 for one in data.get(event)]  # fmt: skip
        _agree(found, _roots(name))
    _agree([_row(f"{what}-data", 0, 1, one) for one in result.GetAllTestStatisticsData()],
           _roots(f"{what}-data"))  # fmt: skip


def test_a_fit_a_toy_has_no_need_of_is_not_a_number_there() -> None:
    column = _tested(4359, True, False).GetNullDetailedOutput().column("sb_TS0_fitCond_b")
    expected = [numbers[0] for said, numbers in _roots("plain-null")
                if said[3] == "sb_TS0_fitCond_b"]  # fmt: skip
    assert [math.isnan(value) for value in column] == [math.isnan(value) for value in expected]
    assert 0 < sum(math.isnan(value) for value in column) < len(column)


def test_a_statistic_that_keeps_nothing_leaves_only_its_distribution() -> None:
    result = _tested(4357, False, False)
    assert [result.GetNullDetailedOutput(), result.GetAltDetailedOutput(), result.GetFitInfo(),
            result.GetAllTestStatisticsData()] == [None] * 4  # fmt: skip
    assert len(result.GetNullDistribution().GetSamplingDistribution()) == 8
