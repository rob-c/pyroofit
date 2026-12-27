"""Reading a :class:`~.measurement.Measurement` back from the members its ROOT file holds.

The reader hands a key back as the nested dictionaries its streamers described:
a measurement's channels, their data and samples, every systematic and the
histograms the class names.  This module puts those members into the engine's
own classes, keeping the persisted names, values and histogram pointers, so a
measurement written by ROOT and read again answers its getters as the one that
wrote it did.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .channel import Channel
from .measurement import Measurement
from .model import Data, Sample, _Items
from .shapes import (
    Asimov,
    PreprocessFunction,
    ShapeFactor,
    ShapeSys,
    StatError,
    StatErrorConfig,
)
from .systematics import HistoFactor, HistoSys, NormFactor, OverallSys

__all__ = ["measurement_from"]

#: The name ROOT gives the base class a histogram-bearing systematic inherits.
BASE = "RooStats::HistFactory::HistogramUncertaintyBase"


def _record(value: Any) -> Mapping[str, Any]:
    """A member that is a class record, or an empty mapping for a null pointer."""
    return value if isinstance(value, Mapping) else {}


def _items(value: Any) -> list[Any]:
    """A vector member, or no items for a null one."""
    return list(value) if isinstance(value, (list, tuple)) else []


def _mapping(value: Any) -> dict[str, Any]:
    """A persisted ``std::map`` as a dictionary, whichever shape its reader returned."""
    if isinstance(value, Mapping):
        return {str(key): found for key, found in value.items()}
    if isinstance(value, (list, tuple)):
        return {str(pair[0]): pair[1] for pair in value if len(pair) >= 2}
    return {}


def _histogram(value: Any) -> Any:
    """A histogram pointer, directly or inside a ``HistRef`` record."""
    if isinstance(value, Mapping):
        return value.get("fHist")
    return value


def _named(record: Mapping[str, Any]) -> tuple[str, str]:
    """The name and title a persisted ``TNamed`` carries."""
    named = _record(record.get("TNamed"))
    return str(named.get("fName", "")), str(named.get("fTitle", ""))


def _base(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The ``HistogramUncertaintyBase`` record nested in a systematic's members."""
    found = record.get(BASE)
    if found is None:
        found = record.get("HistogramUncertaintyBase")
    return found if isinstance(found, Mapping) else record


def _locations(target: Any, base: Mapping[str, Any]) -> None:
    """The file, name and path each side of a histogram systematic names."""
    for side, suffix in (("low", "Low"), ("high", "High")):
        target._where[side] = {
            "file": str(base.get(f"fInputFile{suffix}", "")),
            "name": str(base.get(f"fHistoName{suffix}", "")),
            "path": str(base.get(f"fHistoPath{suffix}", "")),
        }
        hist = _histogram(base.get(f"fh{suffix}"))
        if hist is not None:
            target._hists[side] = hist


def _overall(record: Mapping[str, Any]) -> OverallSys:
    made = OverallSys()
    made.SetName(str(record.get("fName", "")))
    made.SetLow(float(record.get("fLow", 0.0)))
    made.SetHigh(float(record.get("fHigh", 0.0)))
    return made


def _norm(record: Mapping[str, Any]) -> NormFactor:
    made = NormFactor()
    made.SetName(str(record.get("fName", "")))
    made.SetVal(float(record.get("fVal", 1.0)))
    made.SetLow(float(record.get("fLow", 1.0)))
    made.SetHigh(float(record.get("fHigh", 1.0)))
    return made


def _hist_sys(kind: type[HistoSys] | type[HistoFactor], record: Mapping[str, Any]) -> Any:
    made = kind()
    base = _base(record)
    made.SetName(str(base.get("fName", "")))
    _locations(made, base)
    return made


def _shape_sys(record: Mapping[str, Any]) -> ShapeSys:
    made = ShapeSys()
    base = _base(record)
    made.SetName(str(base.get("fName", "")))
    _locations(made, base)
    made.SetConstraintType(int(record.get("fConstraintType", 0)))
    return made


def _shape_factor(record: Mapping[str, Any]) -> ShapeFactor:
    made = ShapeFactor()
    base = _base(record)
    made.SetName(str(base.get("fName", "")))
    _locations(made, base)
    made.SetConstant(bool(record.get("fConstant", False)))
    made._has_shape = bool(record.get("fHasInitialShape", False))
    made.SetVal(float(record.get("fVal", 1.0)))
    made.SetLow(float(record.get("fLow", 0.0)))
    made.SetHigh(float(record.get("fHigh", 1000.0)))
    return made


def _stat_error(record: Mapping[str, Any]) -> StatError:
    made = StatError()
    base = _base(record)
    made.SetName(str(base.get("fName", "")))
    _locations(made, base)
    made.Activate(bool(record.get("fActivate", False)))
    made.SetUseHisto(bool(record.get("fUseHisto", False)))
    return made


def _stat_config(record: Mapping[str, Any]) -> StatErrorConfig:
    made = StatErrorConfig()
    made.SetRelErrorThreshold(float(record.get("fRelErrorThreshold", 0.05)))
    made.SetConstraintType(int(record.get("fConstraintType", 1)))
    return made


def _data(record: Any) -> Data:
    found = _record(record)
    made = Data(str(found.get("fHistoName", "")), str(found.get("fInputFile", "")),
                str(found.get("fHistoPath", "")))  # fmt: skip
    made.SetName(str(found.get("fName", "")))
    hist = _histogram(found.get("fhData"))
    if hist is not None:
        made._hist = hist
    return made


def _sample(record: Any) -> Sample:
    found = _record(record)
    name = str(found.get("fName", ""))
    made = Sample(name, str(found.get("fHistoName", "")), str(found.get("fInputFile", "")),
                  str(found.get("fHistoPath", "")))  # fmt: skip
    made.SetChannelName(str(found.get("fChannelName", "")))
    made.SetNormalizeByTheory(bool(found.get("fNormalizeByTheory", bool(name))))
    nominal = _histogram(found.get("fhNominal"))
    made._hist = nominal if nominal is not None else _histogram(found.get("fhCountingHist"))
    made._lists["overall"] = _Items(_overall(one) for one in _items(found.get("fOverallSysList")))
    made._lists["norm"] = _Items(_norm(one) for one in _items(found.get("fNormFactorList")))
    made._lists["histosys"] = _Items(
        _hist_sys(HistoSys, _record(one)) for one in _items(found.get("fHistoSysList"))
    )
    made._lists["histofactor"] = _Items(
        _hist_sys(HistoFactor, _record(one)) for one in _items(found.get("fHistoFactorList"))
    )
    made._lists["shapesys"] = _Items(
        _shape_sys(_record(one)) for one in _items(found.get("fShapeSysList"))
    )
    made._lists["shapefactor"] = _Items(
        _shape_factor(_record(one)) for one in _items(found.get("fShapeFactorList"))
    )
    made._stat = _stat_error(_record(found.get("fStatError")))
    return made


def _channel(record: Any) -> Channel:
    found = _record(record)
    made = Channel(str(found.get("fName", "")), str(found.get("fInputFile", "")))
    made.SetHistoPath(str(found.get("fHistoPath", "")))
    made._data = _data(found.get("fData"))
    made._additional = _Items(_data(one) for one in _items(found.get("fAdditionalData")))
    made._stat_config = _stat_config(_record(found.get("fStatErrorConfig")))
    made._samples = _Items(_sample(one) for one in _items(found.get("fSamples")))
    return made


def _preprocess(record: Any) -> PreprocessFunction:
    found = _record(record)
    return PreprocessFunction(str(found.get("fName", "")), str(found.get("fExpression", "")),
                              str(found.get("fDependents", "")))  # fmt: skip


def _asimov(record: Any) -> Asimov:
    found = _record(record)
    made = Asimov(str(found.get("fName", "")))
    made._fix = {str(k): bool(v) for k, v in _mapping(found.get("fParamsToFix")).items()}
    made._values = {str(k): float(v) for k, v in _mapping(found.get("fParamValsToSet")).items()}
    return made


def measurement_from(members: Any) -> Measurement:
    """The ``Measurement`` whose persisted members these are, with its channels and systematics."""
    record = _record(members)
    name, title = _named(record)
    made = Measurement(name, title)
    made._prefix = str(record.get("fOutputFilePrefix", ""))
    made._poi = _Items(str(one) for one in _items(record.get("fPOI")))
    made._lumi = float(record.get("fLumi", 1.0))
    made._lumi_rel_err = float(record.get("fLumiRelErr", 0.1))
    made._bin_low = int(record.get("fBinLow", 0))
    made._bin_high = int(record.get("fBinHigh", 1))
    made._channels = _Items(_channel(one) for one in _items(record.get("fChannels")))
    made._constant = _Items(str(one) for one in _items(record.get("fConstantParams")))
    made._values = {k: float(v) for k, v in _mapping(record.get("fParamValues")).items()}
    made._functions = _Items(_preprocess(one) for one in _items(record.get("fFunctionObjects")))
    made._asimovs = _Items(_asimov(one) for one in _items(record.get("fAsimovDatasets")))
    for member, kind in (("fGammaSyst", "gamma"), ("fUniformSyst", "uniform"),
                         ("fLogNormSyst", "lognorm"), ("fNoSyst", "none")):  # fmt: skip
        made._syst[kind] = {k: float(v) for k, v in _mapping(record.get(member)).items()}
    return made
