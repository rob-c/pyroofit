"""The records of RooStats' results: ROOT 6.40.04's, whose bytes a host's tests compare."""

from __future__ import annotations

import math

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.io.stream import Streamed
from pyroofit.io.wworkspace import workspace
from pyroofit.roostats.hypotest import HypoTestResult
from pyroofit.roostats.inverterresult import HypoTestInverterResult
from pyroofit.roostats.sampling import SamplingDistribution
from pyroofit.variables import RooRealVar


def test_a_distribution_is_its_values_weights_and_variable() -> None:
    made = workspace(SamplingDistribution("d", "toys", [3, 1], [1, 0.5], "q"), 0)
    assert (made.classname, made.title, made.process_id_needed) == (
        "RooStats::SamplingDistribution", "toys", False)  # fmt: skip
    held = made.value.m
    assert (held["fSamplingDist"], held["fSampleWeights"], held["fVarName"]) == (
        [3.0, 1.0], [1.0, 0.5], "q")  # fmt: skip


def test_a_test_points_at_what_it_has_and_at_nothing_else() -> None:
    bare = workspace(HypoTestResult("bare", 0.05, 0.4), 0).value.m
    pointers = ("fAllTestStatisticsData", "fNullDistr", "fAltDistr", "fNullDetailedOutput",
                "fAltDetailedOutput", "fFitInfo")  # fmt: skip
    assert [bare[name] for name in pointers] == [None] * 6
    assert (bare["fNullPValue"], bare["fAlternatePValue"]) == (0.05, 0.4)
    assert math.isnan(bare["fTestStatisticData"]) and bare["fPValueIsRightTail"] is True

    q = RooRealVar("q", "q", 1.5, -10, 10)
    data = RooDataSet("toys", "toys", [q])
    data.add([q])
    full = HypoTestResult("full")
    full.SetNullDistribution(SamplingDistribution("n", "n", [1.0, 2.0]))
    full.SetAltDistribution(SamplingDistribution("a", "a", [2.0, 3.0]))
    full.SetAllTestStatisticsData(RooArgList([q]))
    for put in (full.SetNullDetailedOutput, full.SetAltDetailedOutput, full.SetFitInfo):
        put(data)
    made = workspace(full, 0)
    assert made.process_id_needed
    held = [made.value.m[name] for name in pointers]
    assert [one.cls for one in held if isinstance(one, Streamed)] == [
        "RooArgList", "RooStats::SamplingDistribution", "RooStats::SamplingDistribution",
        "RooDataSet", "RooDataSet", "RooDataSet"]  # fmt: skip
    assert (made.value.m["fNullPValue"], made.value.m["fTestStatisticData"]) == (0.5, 1.5)


def test_a_scan_owns_its_parameter_and_holds_the_test_at_each_point() -> None:
    scan = HypoTestInverterResult("scan", RooRealVar("mu", "mu", 1, 0, 5), 0.9)
    scan.UseCLs()
    for x in (0.5, 1.5):
        scan.Add(x, HypoTestResult("", 0.1 * x, 0.5))
    held = workspace(scan, 0).value.m
    interval = held["RooStats::SimpleInterval"].m
    parameters = interval["fParameters"].m["RooAbsCollection"].m
    assert (interval["fConfidenceLevel"], parameters["_ownCont"]) == (0.9, True)
    assert [one.cls for one in parameters["_list"]] == ["RooRealVar"]
    assert (held["fUseCLs"], held["fXValues"], held["fCLsCleanupThreshold"]) == (
        True, [0.5, 1.5], 0.005)  # fmt: skip
    tests = held["fYObjects"].m["items"]
    assert [one.m["fNullPValue"] for one in tests] == [0.1 * 0.5, 0.1 * 1.5]
    assert RooArgSet(scan.GetParameters()).names() == ["mu"]
