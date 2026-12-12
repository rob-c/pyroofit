"""RooStats' results as ROOT writes them: a test statistic's toys, a test, and a scan of tests."""

from __future__ import annotations

from typing import Any

from .records import collection, named, object_list, put, record
from .stream import Streamed
from .wdata import dataset
from .wnodes import Nodes


def _optional(made: Streamed, nodes: Nodes, member: str, held: Any, write: Any) -> None:
    """What a pointer of a result points at; nothing is a null one."""
    if held is not None:
        made.m[member] = write(nodes, held)


def sampling(_nodes: Nodes, value: Any) -> Streamed:
    """``SamplingDistribution``: each toy's value, and its weight."""
    made = record("RooStats::SamplingDistribution")
    named(made, value.GetName(), value.GetTitle())
    made.m.update(fSamplingDist=list(value._values), fSampleWeights=list(value._weights),
                  fVarName=value.GetVarName())  # fmt: skip
    return made


def hypothesis_test(nodes: Nodes, value: Any) -> Streamed:
    """``HypoTestResult``: its p-values as they stand, and whatever toys they came from."""
    made = record("RooStats::HypoTestResult")
    named(made, value.GetName(), value.GetTitle())
    made.m.update(
        fNullPValue=value.NullPValue(), fAlternatePValue=value.AlternatePValue(),
        fNullPValueError=value._null_error, fAlternatePValueError=value._alt_error,
        fTestStatisticData=value.GetTestStatisticData(),
        fPValueIsRightTail=value.GetPValueIsRightTail(),
        fBackgroundIsAlt=value.GetBackGroundIsAlt(),
    )  # fmt: skip
    _optional(made, nodes, "fAllTestStatisticsData", value.GetAllTestStatisticsData(), _snapshot)
    _optional(made, nodes, "fNullDistr", value.GetNullDistribution(), sampling)
    _optional(made, nodes, "fAltDistr", value.GetAltDistribution(), sampling)
    _optional(made, nodes, "fNullDetailedOutput", value.GetNullDetailedOutput(), dataset)
    _optional(made, nodes, "fAltDetailedOutput", value.GetAltDetailedOutput(), dataset)
    _optional(made, nodes, "fFitInfo", value.GetFitInfo(), dataset)
    return made


def inverted(nodes: Nodes, value: Any) -> Streamed:
    """``HypoTestInverterResult``: the scan's points and the test at each, and its limits as
    far as they have been asked for."""
    made = record("RooStats::HypoTestInverterResult")
    named(made, value.GetName(), value.GetTitle())
    put(made, "fParameters", _snapshot(nodes, value.GetParameters(), "RooArgSet"))
    put(made, "fLowerLimit", value._lower)
    put(made, "fUpperLimit", value._upper)
    put(made, "fConfidenceLevel", value.ConfidenceLevel())
    made.m.update(
        fUseCLs=value._use_cls, fIsTwoSided=value._two_sided,
        fInterpolateLowerLimit=value._interpolate[0], fInterpolateUpperLimit=value._interpolate[1],
        fFittedLowerLimit=value._fitted[0], fFittedUpperLimit=value._fitted[1],
        fInterpolOption=int(value._interpolation), fLowerLimitError=value._errors[0],
        fUpperLimitError=value._errors[1], fCLsCleanupThreshold=value._cleanup,
        fXValues=list(value._x),
        fYObjects=object_list([hypothesis_test(nodes, one) for one in value._results]),
    )  # fmt: skip
    return made


def _snapshot(nodes: Nodes, values: Any, classname: str = "RooArgList") -> Streamed:
    """Copies of parameters, which the result owns."""
    copies = [one.clone(one.GetName()) for one in values]
    for one in copies:
        one.setAttribute("SnapShot_ExtRefClone")
    return collection(classname, [nodes.node(one) for one in copies], owned=True)
