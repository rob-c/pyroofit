"""Reading a :class:`~pyroofit.histfactory.measurement.Measurement` back from its members.

The persisted members are the nested dictionaries ROOT's streamer described;
the engine's reader puts them into its own classes, keeps the vector getters a
C++ caller asks for, and hands a measurement's histograms through unchanged.
"""

from __future__ import annotations

import copy
from typing import Any

from histfactoryhists import Hist
from pyroofit.histfactory.channel import Channel
from pyroofit.histfactory.measurement import Measurement
from pyroofit.histfactory.model import Data, Sample
from pyroofit.histfactory.readback import measurement_from

FULL_BASE = "RooStats::HistFactory::HistogramUncertaintyBase"


def _hist(name: str, first: float = 1.0, second: float = 2.0) -> Hist:
    return Hist(name, (first, second))


def _base(name: str, low: Any = None, high: Any = None) -> dict[str, Any]:
    return {
        FULL_BASE: {
            "fName": name,
            "fInputFileLow": "lo.root",
            "fHistoNameLow": "lo",
            "fHistoPathLow": "lp/",
            "fInputFileHigh": "hi.root",
            "fHistoNameHigh": "hi",
            "fHistoPathHigh": "hp/",
            "fhLow": low,
            "fhHigh": high,
        }
    }


def _sample_members() -> dict[str, Any]:
    nominal = _hist("signal")
    low, high = _hist("low", 0.5, 1.5), _hist("high", 1.5, 2.5)
    return {
        "fName": "signal",
        "fInputFile": "input.root",
        "fHistoName": "signal",
        "fHistoPath": "sp/",
        "fChannelName": "channel",
        "fNormalizeByTheory": True,
        "fOverallSysList": [{"fName": "os", "fLow": 0.9, "fHigh": 1.1}],
        "fNormFactorList": [{"fName": "nf", "fVal": 2.0, "fLow": 0.0, "fHigh": 5.0}],
        "fHistoSysList": [_base("hs", low, high)],
        "fHistoFactorList": [{**(_base("hf", None, high)), "HistogramUncertaintyBase": {
            "fName": "hf", "fInputFileLow": "", "fHistoNameLow": "", "fHistoPathLow": "",
            "fInputFileHigh": "", "fHistoNameHigh": "", "fHistoPathHigh": "",
            "fhLow": None, "fhHigh": high}}],
        "fShapeSysList": [{**_base("ss", None, _hist("sserr")), "fConstraintType": 1}],
        "fShapeFactorList": [{**_base("sf", None, _hist("sfinit")), "fConstant": True,
                              "fHasInitialShape": True, "fVal": 2.5, "fLow": 0.5,
                              "fHigh": 7.0}],
        "fStatError": {**_base("stat", None, _hist("staterr")), "fActivate": True,
                       "fUseHisto": True},
        "fhNominal": {"fHist": nominal},
        "fhCountingHist": None,
    }


def _channel_members() -> dict[str, Any]:
    return {
        "fName": "channel",
        "fInputFile": "channel.root",
        "fHistoPath": "cp/",
        "fData": {"fName": "dataName", "fInputFile": "data.root", "fHistoName": "data",
                  "fHistoPath": "dp/", "fhData": {"fHist": _hist("data", 3.0, 4.0)}},
        "fAdditionalData": [],
        "fStatErrorConfig": {"fRelErrorThreshold": 0.03, "fConstraintType": 1},
        "fSamples": [_sample_members()],
    }


def _measurement_members() -> dict[str, Any]:
    return {
        "TNamed": {"fName": "meas", "fTitle": "title"},
        "fOutputFilePrefix": "prefix",
        "fPOI": ["mu", "nu"],
        "fLumi": 2.0,
        "fLumiRelErr": 0.05,
        "fBinLow": 1,
        "fBinHigh": 2,
        "fChannels": [_channel_members()],
        "fConstantParams": ["Lumi"],
        "fParamValues": {"mu": 1.5},
        "fFunctionObjects": [{"fName": "f", "fExpression": "mu*2", "fDependents": "mu"}],
        "fAsimovDatasets": [{"fName": "a", "fParamsToFix": {"mu": True},
                              "fParamValsToSet": {"mu": 1.2}}],
        "fGammaSyst": {"g": 0.1},
        "fUniformSyst": {"u": 1.0},
        "fLogNormSyst": {"l": 0.2},
        "fNoSyst": {"n": 1.0},
    }


def test_a_measurement_is_read_with_its_counts_functions_and_asimovs() -> None:
    made = measurement_from(_measurement_members())
    assert isinstance(made, Measurement)
    assert (made.GetName(), made.GetTitle()) == ("meas", "title")
    assert made.GetOutputFilePrefix() == "prefix"
    assert made.GetPOIList() == ["mu", "nu"]
    assert (made.GetLumi(), made.GetLumiRelErr()) == (2.0, 0.05)
    assert (made.GetBinLow(), made.GetBinHigh()) == (1, 2)
    assert made.GetConstantParams() == ["Lumi"]
    assert made.GetParamValues() == {"mu": 1.5}
    assert made.GetGammaSyst() == {"g": 0.1}
    assert made.GetUniformSyst() == {"u": 1.0}
    assert made.GetLogNormSyst() == {"l": 0.2}
    assert made.GetNoSyst() == {"n": 1.0}
    [function] = made.GetFunctionObjects()
    assert (function.GetName(), function.GetExpression(), function.GetDependents()) == (
        "f", "mu*2", "mu")
    [asimov] = made.GetAsimovDatasets()
    assert asimov.GetName() == "a" and asimov.GetParamsToFix() == {"mu": True}
    assert asimov.GetParamsToSet() == {"mu": 1.2}


def test_a_read_channel_keeps_its_data_samples_and_stat_configuration() -> None:
    [channel] = measurement_from(_measurement_members()).GetChannels()
    assert isinstance(channel, Channel)
    assert (channel.GetName(), channel.GetInputFile(), channel.GetHistoPath()) == (
        "channel", "channel.root", "cp/")
    data = channel.GetData()
    assert isinstance(data, Data)
    assert (data.GetName(), data.GetInputFile(), data.GetHistoName(), data.GetHistoPath()) == (
        "dataName", "data.root", "data", "dp/")
    assert (data.GetHisto().GetName(), data.GetHisto().GetBinContent(1)) == ("data", 3.0)
    config = channel.GetStatErrorConfig()
    assert (config.GetRelErrorThreshold(), config.GetConstraintType()) == (0.03, 1)
    [sample] = channel.GetSamples()
    assert isinstance(sample, Sample)
    assert (sample.GetName(), sample.GetChannelName(), sample.GetNormalizeByTheory()) == (
        "signal", "channel", True)
    assert (sample.GetHisto().GetName(), sample.GetHisto().GetBinContent(2)) == ("signal", 2.0)


def test_a_read_sample_keeps_every_systematics_list_and_location() -> None:
    [channel] = measurement_from(_measurement_members()).GetChannels()
    sample = channel.GetSamples().front()
    [overall] = sample.GetOverallSysList()
    assert (overall.GetName(), overall.GetLow(), overall.GetHigh()) == ("os", 0.9, 1.1)
    [norm] = sample.GetNormFactorList()
    assert (norm.GetName(), norm.GetVal(), norm.GetLow(), norm.GetHigh()) == (
        "nf", 2.0, 0.0, 5.0)
    [histosys] = sample.GetHistoSysList()
    assert (histosys.GetName(), histosys.GetInputFileLow(), histosys.GetHistoNameLow()) == (
        "hs", "lo.root", "lo")
    assert (histosys.GetHistoPathHigh(), histosys.GetHistoHigh().GetName()) == ("hp/", "high")
    [histofactor] = sample.GetHistoFactorList()
    assert histofactor.GetName() == "hf"
    assert histofactor.GetHistoLow() is None
    [shapesys] = sample.GetShapeSysList()
    assert (shapesys.GetName(), shapesys.GetConstraintType()) == ("ss", 1)
    assert shapesys.GetErrorHist().GetName() == "sserr"
    [shapefactor] = sample.GetShapeFactorList()
    assert (shapefactor.GetName(), shapefactor.GetVal(), shapefactor.GetLow(),
            shapefactor.GetHigh()) == ("sf", 2.5, 0.5, 7.0)
    assert shapefactor.IsConstant() and shapefactor.HasInitialShape()
    assert shapefactor.GetInitialShape().GetName() == "sfinit"
    stat = sample.GetStatError()
    assert (stat.GetName(), stat.GetActivate(), stat.GetUseHisto()) == ("stat", True, True)
    assert (stat.GetInputFile(), stat.GetErrorHist().GetName()) == ("hi.root", "staterr")


def test_vector_getters_expose_the_members_a_cpp_caller_asks_for() -> None:
    made = measurement_from(_measurement_members())
    assert made.GetChannels().size() == 1 and not made.GetChannels().empty()
    assert made.GetPOIList().front() == "mu" and made.GetPOIList().back() == "nu"
    assert made.GetPOIList().at(1) == "nu"
    assert made.GetConstantParams().size() == 1
    sample = made.GetChannels().front().GetSamples().front()
    assert sample.GetShapeFactorList().front().GetName() == "sf"
    copied = copy.deepcopy(made)
    assert copied.GetChannels().front().GetSamples().front().GetName() == "signal"


def test_a_bare_measurement_defaults_and_accepts_pair_maps() -> None:
    made = measurement_from({
        "TNamed": {"fName": "bare"},
        "fParamValues": [("mu", 1.5)],
        "fGammaSyst": [("g", 0.25)],
    })
    assert (made.GetName(), made.GetTitle()) == ("bare", "")
    assert (made.GetLumi(), made.GetLumiRelErr()) == (1.0, 0.1)
    assert (made.GetBinLow(), made.GetBinHigh()) == (0, 1)
    assert made.GetParamValues() == {"mu": 1.5}
    assert made.GetGammaSyst() == {"g": 0.25}
    assert measurement_from(None).GetName() == ""


class _Folder:
    def __init__(self, path: str) -> None:
        self.path, self.made, self.written = path, {}, []

    def GetName(self) -> str:
        return "file.root"

    def GetPath(self) -> str:
        return "file.root:" + self.path

    def mkdir(self, name: str) -> _Folder:
        self.made[name] = _Folder(self.path + "/" + name)
        return self.made[name]

    def WriteTObject(self, obj: Any, name: str | None = None) -> int:
        self.written.append((name or obj.GetName(), obj))
        return len(self.written)


def test_a_measurement_writes_its_histograms_and_then_a_pristine_copy() -> None:
    made, channel, sample = Measurement("M"), Channel("channel"), Sample("signal")
    channel.SetData(_hist("data"))
    sample.SetHisto(_hist("signal"))
    channel.AddSample(sample)
    made.AddChannel(channel)
    root = _Folder("")
    made.writeToFile(root)
    assert root.written[0][0] == "M" and root.written[0][1] is not made
    assert made.GetChannels().front().GetSamples().front().GetHistoPath() == (
        "/channel_hists/signal/")
    pristine = root.written[0][1]
    assert pristine.GetChannels().front().GetSamples().front().GetHistoPath() == ""
    histdir = root.made["channel_hists"]
    assert histdir.made["data"].written[0][0] == "data"
    assert histdir.made["signal"].written[0][0] == "signal"
