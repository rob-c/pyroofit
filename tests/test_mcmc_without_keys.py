"""``MCMCInterval`` by a keys density, of a chain that its burn-in is the whole of."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pyroofit.collections import RooArgSet
from pyroofit.errors import UnsupportedFeatureError
from pyroofit.roostats.markov import MarkovChain
from pyroofit.roostats.mcmc import MCMCInterval
from pyroofit.variables import RooRealVar

FAILED = "[#0] ERROR:InputArguments -- MCMCInterval::CreateKeysPdf: creation of Keys PDF failed: "
FAILED += "Number of burn-in steps (num steps to ignore) >= number of steps in Markov chain.\n"
CHECK = "check that the number of burn in steps < number of total steps in the Markov chain."


@pytest.fixture
def found() -> tuple[Any, Any]:
    x, chain = RooRealVar("x", "x", 0, 4), MarkovChain()
    for value in (0.5, 1.5):
        x.setVal(value)
        chain.Add(RooArgSet(x), 0.0, 1.0)
    made = MCMCInterval("i", RooArgSet(x), chain)
    made.SetUseKeys(True)
    made.SetNumBurnInSteps(2)
    return x, made


def test_there_is_no_density_and_no_interval(found: Any, capsys: Any) -> None:
    x, interval = found
    interval.SetConfidenceLevel(0.9)
    assert capsys.readouterr().out == FAILED
    assert (interval.GetUseKeys(), interval.GetActualConfidenceLevel()) == (True, 0.0)
    assert (interval.GetPosteriorKeysPdf(), interval.GetKeysPdfCutoff()) == (None, -math.inf)
    assert interval.IsInInterval(RooArgSet(x)) is False


def test_each_answer_is_the_parameters_end_with_why(found: Any, capsys: Any) -> None:
    x, interval = found
    head = f"{FAILED}{FAILED}[#0] ERROR:Eval -- in MCMCInterval::"
    for asked, value, said, returned in (
        (interval.GetKeysMax, 0.0, "KeysMax(): couldn't find Keys max value", "0"),
        (lambda: interval.LowerLimit(x), 0.0, "LowerLimitByKeys(): couldn't find lower limit",
         "param.getMin()"),
        (lambda: interval.UpperLimit(x), 4.0, "UpperLimitByKeys(): couldn't find upper limit",
         "param.getMax()"),
    ):  # fmt: skip
        assert asked() == value
        assert capsys.readouterr().out == f"{head}{said}, {CHECK}  Returning {returned}\n"


def test_a_chain_that_has_a_density_or_a_sparse_histogram_is_refused(found: Any) -> None:
    _, interval = found
    interval.SetNumBurnInSteps(0)
    with pytest.raises(UnsupportedFeatureError, match="a keys density"):
        interval.SetConfidenceLevel(0.9)
    interval.SetUseKeys(False)
    interval.SetUseSparseHist(True)
    with pytest.raises(UnsupportedFeatureError, match="a sparse histogram"):
        interval.SetConfidenceLevel(0.9)
