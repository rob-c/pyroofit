"""``MCMCInterval`` from a smooth density of the chain, and from the bins the chain visits.

The numbers are ROOT 6.40.04's, of the same chain.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyroofit import integration
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.roostats.markov import MarkovChain
from pyroofit.roostats.mcmc import MCMCInterval
from pyroofit.roostats.mcmckeys import Heaviside, _Points
from pyroofit.variables import RooRealVar

#: ROOT's chain was filled on one machine's libm and fused multiply-adds: a kernel's
#: exponential, and the sums of them, differ elsewhere in the last few digits.
ROUNDING = 1e-12


def chain_of(points: list[tuple[Any, ...]], **ranges: tuple[float, float, int]) -> Any:
    """A chain of ``(values..., weight)``, and its variables."""
    variables = []
    for name, (low, high, bins) in ranges.items():
        variables.append(RooRealVar(name, name, low, high))
        variables[-1].setBins(bins)
    chain = MarkovChain()
    for *values, weight in points:
        for one, value in zip(variables, values, strict=True):
            one.setVal(value)
        chain.Add(RooArgSet(variables), 1.0, weight)
    return chain, variables


POINTS = [(0.5, 2), (1.0, 1), (1.25, 3), (1.75, 2), (2.0, 4), (2.5, 1), (3.25, 1)]


def keys_of(cl: float, **settings: float) -> tuple[Any, Any]:
    chain, (x,) = chain_of(POINTS, x=(0, 4, 20))
    made = MCMCInterval("k", RooArgSet(x), chain)
    made.SetUseKeys(True)
    for name, value in settings.items():
        getattr(made, name)(value)
    made.SetConfidenceLevel(cl)
    return made, x


# -- a keys density -----------------------------------------------------------------------


@pytest.mark.parametrize(("cl", "level", "low", "high", "cut"), [
    (0.5, 0.49729120068787347, 1.105, 2.205, 0.4375),
    (0.7, 0.6940586422534496, 0.905, 2.295, 0.3125),
    (0.9, 0.89675501610268404, 0.235, 2.625, 0.125),
    (0.99, 0.99513333105099089, 0.005, 3.805, 0.03125),
])  # fmt: skip
def test_the_density_is_cut_where_it_holds_the_level(
    cl: float, level: float, low: float, high: float, cut: float
) -> None:
    made, x = keys_of(cl)
    assert made.GetActualConfidenceLevel() == pytest.approx(level, rel=ROUNDING)
    assert (made.LowerLimit(x), made.UpperLimit(x)) == pytest.approx((low, high), rel=ROUNDING)
    assert made.GetKeysPdfCutoff() == pytest.approx(cut, rel=ROUNDING)
    assert made.GetKeysMax() == pytest.approx(0.69577152639010331, rel=ROUNDING)
    assert x.numBins() == 20


def test_the_search_is_said_as_root_says_it(capsys: Any) -> None:
    keys_of(0.7)
    said = [line for line in capsys.readouterr().out.splitlines() if "INFO:Eval" in line]
    assert [line.removeprefix("[#1] INFO:Eval -- ") for line in said] == [
        "cutoff = 0.249911, conf = 0.746468",
        "cutoff = 0.499822, conf = 0.311111",
        "range set: [0.249911, 0.499822]",
        "cutoff = 0.374867, conf = 0.644244",
        "cutoff range: [0.249911, 0.374867]",
        "cutoff = 0.312389, conf = 0.694059",
    ]  # fmt: skip


def test_the_search_stops_where_two_heights_are_as_good_as_one() -> None:
    made, _ = keys_of(0.7, SetEpsilon=1e-9, SetDelta=0.3)
    assert made.GetActualConfidenceLevel() == pytest.approx(0.72287141480242356, rel=ROUNDING)


def test_a_first_guess_that_holds_the_level_is_the_cutoff(capsys: Any) -> None:
    made, _ = keys_of(0.5, SetEpsilon=0.9)
    assert made.GetKeysPdfCutoff() == 0.25
    assert capsys.readouterr().out.count("cutoff = ") == 1


def test_negative_tolerances_are_not_taken(capsys: Any) -> None:
    made, _ = keys_of(0.7, SetEpsilon=-1, SetDelta=-1)
    said = capsys.readouterr().out
    assert "MCMCInterval::SetEpsilon will not allow negative epsilon value\n" in said
    assert "MCMCInterval::SetDelta will not allow negative delta value\n" in said
    assert (made.epsilon, made.delta) == (0.01, 1e-5)


def test_a_parameter_the_chain_is_not_in_has_its_own_ends() -> None:
    made, _ = keys_of(0.5)
    y = RooRealVar("y", "y", -1, 3)
    assert (made.LowerLimit(y), made.UpperLimit(y)) == (-1.0, 3.0)


def test_a_point_is_inside_where_the_density_is_high_enough() -> None:
    made, x = keys_of(0.7)
    inside = []
    for value in (0.5, 1.5, 2.0, 3.5):
        x.setVal(value)
        inside.append(made.IsInInterval(RooArgSet(x)))
    assert inside == [False, True, True, False]


def test_the_density_and_the_part_of_it_inside_are_given_as_copies(capsys: Any) -> None:
    chain, (x,) = chain_of(POINTS, x=(0, 4, 20))
    made = MCMCInterval("k", RooArgSet(x), chain)
    made.SetUseKeys(True)
    pdf, product = made.GetPosteriorKeysPdf(), made.GetPosteriorKeysProduct()
    assert (pdf.GetName(), product.GetName()) == (
        "MCMCPosterior_keys", "MCMCPosterior_keysproduct")  # fmt: skip
    x.setVal(2.0)
    assert product.getVal(RooArgSet(x)) == pytest.approx(0.67452189375284499, rel=ROUNDING)
    said = capsys.readouterr().out
    assert "Error in MCMCInterval::GetPosteriorKeysPdf: confidence level not set \n" in said
    assert "-- MCMCInterval::GetPosteriorKeysProduct: confidence level not set \n" in said
    assert made.GetPosteriorKeysProduct() is not product


def test_two_parameters_are_on_their_own_bins_and_their_integrals_stop_short(capsys: Any) -> None:
    """The step's edge is what the cubature spends its evaluations on: it says so, once for
    each integral, when that is done with."""
    points = [(0.5, 0, 2), (1.5, 1, 3), (2.5, 1.5, 1), (1.6, 0.5, 2), (1.5, 1, 2)]
    chain, (x, y) = chain_of(points, x=(0, 4, 8), y=(-1, 3, 8))
    made = MCMCInterval("k", RooArgSet(x, y), chain)
    made.SetUseKeys(True)
    made.SetEpsilon(0.2)
    made.SetConfidenceLevel(0.8)
    assert (made.LowerLimit(x), made.UpperLimit(x)) == (0.25, 2.75)
    assert (made.LowerLimit(y), made.UpperLimit(y)) == (-0.25, 1.75)
    assert made.GetKeysMax() == pytest.approx(1.4680772162989391, rel=ROUNDING)
    said = capsys.readouterr().out
    assert said.count("RooAdaptiveIntegratorND::dtor(product) WARNING: ") == said.count("init(")


def test_a_density_that_reaches_past_the_ends_is_warned_of(capsys: Any) -> None:
    made, _ = keys_of(0.5)
    density = made._density
    density._integral = lambda height: 0.9 if height == 0.0 else 0.45
    density.determine()
    assert "Warning: Integral of Keys PDF came out to 0.9 instead of expected value 1." in (
        capsys.readouterr().out
    )
    assert (density.level, density.full) == (0.5, 0.9)


def test_the_points_are_those_after_the_burn_in() -> None:
    chain, _ = chain_of(POINTS, x=(0, 4, 20))
    points = _Points(chain, 5)
    assert (points.numEntries(), list(points.column("x"))) == (2, [2.5, 3.25])


def test_the_step_is_one_from_its_edge_up() -> None:
    x, c = RooRealVar("x", "x", 0, 4), RooRealVar("c", "c", 1, 0, 4)
    step = Heaviside("h", "h", x, c)
    assert step.compute({"x": np.array([0.5, 1.0, 2.0])}).tolist() == [0.0, 1.0, 1.0]


def test_an_integral_outside_of_any_count_is_not_counted() -> None:
    class Stopped:
        status, value = 1, 2.0

    assert (integration._precise("f", Stopped), integration.COUNTING) == (2.0, [])


# -- the bins a chain visits ----------------------------------------------------------------


def sparse_of(cl: float, strict: bool, burn_in: int = 0) -> tuple[Any, Any]:
    chain, (x,) = chain_of(POINTS, x=(0, 4, 4))
    made = MCMCInterval("h", RooArgSet(x), chain)
    made.SetUseSparseHist(True)
    made.SetHistStrict(strict)
    made.SetNumBurnInSteps(burn_in)
    made.SetConfidenceLevel(cl)
    return made, x


@pytest.mark.parametrize(("strict", "cl", "level", "low", "high", "cut", "inside"), [
    (False, 0.3, 0.0, 1.5, 1.5, 6.0, [0, 1, 0, 0]),
    (False, 0.5, 0.42857142857142855, 1.5, 1.5, 6.0, [0, 1, 0, 0]),
    (False, 1.0, 0.9285714285714286, 0.5, 2.5, 2.0, [1, 1, 1, 0]),
    (True, 0.3, 0.42857142857142855, 1.5, 1.5, 6.0, [0, 1, 0, 0]),
    (True, 0.9, 0.9285714285714286, 0.5, 2.5, 2.0, [1, 1, 1, 0]),
    (True, 1.0, 1.0, 0.5, 3.5, 1.0, [1, 1, 1, 1]),
])  # fmt: skip
def test_the_highest_bins_are_the_interval(
    strict: bool, cl: float, level: float, low: float, high: float, cut: float, inside: list[int]
) -> None:
    made, x = sparse_of(cl, strict)
    assert (made.GetActualConfidenceLevel(), made.GetHistCutoff()) == (level, cut)
    assert (made.LowerLimit(x), made.UpperLimit(x)) == (low, high)
    found = []
    for value in (0.1, 1.1, 2.1, 3.9):
        x.setVal(value)
        found.append(int(made.IsInInterval(RooArgSet(x))))
    assert found == inside


def test_a_chain_of_burn_in_alone_visits_no_bins(capsys: Any) -> None:
    made, x = sparse_of(0.9, True, burn_in=7)
    assert math.isnan(made.GetActualConfidenceLevel())
    assert made.IsInInterval(RooArgSet(x)) is True  # as ROOT has it: no weight, and no cutoff
    assert (made.LowerLimit(x), made.UpperLimit(x)) == (0.0, 4.0)
    said = capsys.readouterr().out
    assert said.count("MCMCInterval::CreateSparseHist: creation of histogram failed") == 1
    assert "In MCMCInterval::LowerLimitBySparseHist: couldn't determine cutoff." in said
    assert "Returning param.getMax()." in said


def test_two_parameters_have_no_ends_in_a_sparse_histogram(capsys: Any) -> None:
    chain, (x, y) = chain_of([(0.5, 0, 2), (1.5, 1, 3)], x=(0, 4, 4), y=(-1, 3, 4))
    made = MCMCInterval("h", RooArgSet(x, y), chain)
    made.SetUseSparseHist(True)
    made.SetConfidenceLevel(0.5)
    assert (made.LowerLimit(y), made.UpperLimit(x)) == (-1.0, 4.0)
    said = capsys.readouterr().out
    head = "[#0] ERROR:InputArguments -- In MCMCInterval::"
    assert f"{head}LowerLimitBySparseHist: Sorry, will not compute lower limit unless " in said
    assert f"{head}UpperLimitBySparseHist: Sorry, will not compute upper limit unless " in said


def test_a_point_outside_the_axes_is_in_a_bin_of_its_own() -> None:
    from pyroofit.roostats.mcmcsparse import SparseBins

    chain, variables = chain_of(POINTS, x=(0, 4, 4))
    variables[0].setRange(1.0, 3.0)
    bins = SparseBins(variables, chain, 0)
    assert [(c[0], w) for c, w in zip(bins.centres, bins.weights, strict=True)] == [
        (0.75, 2.0), (1.25, 4.0), (1.75, 2.0), (2.25, 4.0), (2.75, 1.0), (3.25, 1.0),
    ]  # fmt: skip


def test_each_histogram_is_cut_for_itself() -> None:
    chain, (x,) = chain_of(POINTS, x=(0, 4, 4))
    x.setBins(2)
    made = MCMCInterval("h", RooArgSet(x), chain)
    made.SetConfidenceLevel(0.5)
    assert made.GetHistCutoff() == 8.0
    x.setBins(4)
    made.SetUseSparseHist(True)
    assert made.LowerLimit(x) == 1.5
    made.SetUseSparseHist(True)  # as it was, so its cutoff stands
    assert made.GetHistCutoff() == 5.0


# -- clues to a proposal --------------------------------------------------------------------


@pytest.mark.parametrize(("start", "settings", "values"), [
    (None, {}, (0.021333365156967654, 0.38142610953861755, 0.028431247357006417)),
    ((3.0, 5.0), {"SetCluesOptions": "a", "SetCluesFraction": 0.5, "SetUniformFraction": 0.1},
     (0.0027122130953660863, 0.74081018903394369, 0.052829211681387982)),
])  # fmt: skip
def test_clues_send_the_chain_where_they_are(
    start: Any, settings: dict[str, Any], values: tuple[float, ...], capsys: Any
) -> None:
    from pyrandom import MersenneTwister

    from pyroofit.data.dataset import RooDataSet
    from pyroofit.roostats.proposals import ProposalHelper

    x, y = RooRealVar("x", "x", 1, 0, 4), RooRealVar("y", "y", 1, -3, 7)
    both, rng = RooArgSet(x, y), MersenneTwister(9)
    clues = RooDataSet("clues", "clues", both)
    for _ in range(30):
        x.setVal(rng.uniform(1, 2))
        y.setVal(rng.uniform(3, 4))
        clues.add(both)
    helper = ProposalHelper()
    helper.SetVariables(RooArgList(x, y))
    helper.SetClues(clues)
    for name, value in settings.items():
        getattr(helper, name)(value)
    if start is not None:  # the Gaussian is about where the variables are: the last clue, or here
        x.setVal(start[0])
        y.setVal(start[1])
    pdf = helper.GetProposalFunction().GetPdf()
    fraction = settings.get("SetCluesFraction", 0.2)
    assert f"added clues from dataset clues with fraction {fraction}\n" in capsys.readouterr().out
    found = []
    for value in (0.5, 1.5, 3.0):
        x.setVal(value)
        y.setVal(value + 2)
        found.append(pdf.getVal(both))
    assert found == pytest.approx(values, rel=ROUNDING)


# -- the histogram, and the calculator's bins -------------------------------------------------


def test_a_histogram_not_cut_yet_is_cut_when_its_cutoff_is_asked_for() -> None:
    """With a density first its interval, which leaves the histogram to be cut for this."""
    made, x = keys_of(0.5)
    x.setBins(4)
    assert made.GetHistCutoff() == 5.0
    made.SetUseKeys(False)
    inside = []
    for value in (0.5, 1.5, 2.5, 3.5):  # weights 2, 6, 5 and 1 of 14: the second and the third
        x.setVal(value)
        inside.append(made.IsInInterval(RooArgSet(x)))
    assert inside == [False, True, True, False]


def test_the_level_between_tails_is_the_tails_own() -> None:
    """3.5 of 14 in each tail: the points of weight 3, 2 and 4 are between them."""
    made, x = keys_of(0.5)
    made.SetIntervalType(MCMCInterval.kTailFraction)
    made.SetLeftSideTailFraction(0.5)
    made.SetConfidenceLevel(0.5)
    assert (made.LowerLimit(x), made.UpperLimit(x)) == (1.0, 2.5)
    assert made.GetActualConfidenceLevel() == pytest.approx(9 / 14, rel=1e-15)


def test_the_calculators_bins_are_its_parameters_and_its_proposals() -> None:
    from pyroofit.data.dataset import RooDataSet
    from pyroofit.pdfs.basic import RooGaussian
    from pyroofit.roostats.mcmc import MCMCCalculator
    from pyroofit.roostats.proposals import PdfProposal

    x, mean = RooRealVar("x", "x", 0, -5, 5), RooRealVar("mean", "mean", 0, -2, 2)
    centre, width = RooRealVar("c", "c", 0, -2, 2), RooRealVar("w", "w", 0.5, 0.1, 1)
    data = RooDataSet("d", "d", RooArgSet(x))
    data.add(RooArgSet(x))
    proposal = PdfProposal(RooGaussian("step", "step", mean, centre, width))
    proposal.AddMapping(centre, mean)
    made = MCMCCalculator()
    made.SetData(data)
    made.SetPdf(RooGaussian("g", "g", x, mean, RooRealVar("one", "one", 1)))
    made.SetParameters(RooArgSet(mean))
    made.SetConfidenceLevel(0.7)
    made.SetProposalFunction(proposal)
    made.SetNumIters(40)
    made.SetNumBurnInSteps(0)
    made.SetNumBins(0)
    made.GetInterval()  # with no number of bins, each keeps its own
    assert [one.numBins() for one in (mean, centre, width)] == [100, 100, 100]
    made.SetNumBins(8)
    assert made.GetInterval().GetActualConfidenceLevel() >= 0.7
    assert [one.numBins() for one in (mean, centre, width)] == [8, 8, 8]
