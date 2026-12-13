"""``hist2workspace``: from XML documents to the workspaces it hands to be written."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from histfactoryhists import read
from pyroofit import hooks
from pyroofit.errors import UnsupportedFeatureError
from pyroofit.histfactory.factory import Configuration, HistoToWorkspaceFactoryFast
from pyroofit.histfactory.make import MakeModelAndMeasurementFast
from pyroofit.histfactory.measurement import Measurement
from pyroofit.histfactory.program import HELP, hist2workspace
from pyroofit.messages import INFO, service

DRIVER = """<!DOCTYPE Combination SYSTEM 'HistFactorySchema.dtd'>
<Combination OutputFilePrefix="{place}/results/{prefix}">
  <Input>{place}/channel.xml</Input>
  <Measurement Name="M" Lumi="1." LumiRelErr="0.1">
    <POI>mu</POI>
    <ParamSetting Const="True">Lumi</ParamSetting>
  </Measurement>
</Combination>
"""

CHANNEL = """<!DOCTYPE Channel SYSTEM 'HistFactorySchema.dtd'>
<Channel Name="c" InputFile="f">
  <Data HistoName="data"/>
  <Sample Name="s" HistoName="signal">
    <NormFactor Name="mu" Val="1" Low="0" High="3"/>
  </Sample>
  <Sample Name="b" HistoName="background">
    <StatError Activate="True" HistoName="relative"/>
    <HistoSys Name="shape" HistoNameLow="low" HistoNameHigh="high"/>
  </Sample>
</Channel>
"""


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The workspaces written, by file - of a host with histograms and no files."""
    found: dict[str, Any] = {}

    def write(measurement: Any, filename: str, ws: Any, channel: Any = None) -> None:
        found[Path(filename).name] = ws

    monkeypatch.setitem(hooks._LOCAL_PROVIDERS, "histfactory.read_histogram", read)
    monkeypatch.setitem(hooks._LOCAL_PROVIDERS, "histfactory.write_model", write)
    monkeypatch.setattr(hooks, "_REQUIRE", None)
    return found


@pytest.fixture
def driver(tmp_path: Path) -> str:
    (tmp_path / "channel.xml").write_text(CHANNEL)
    (tmp_path / "driver.xml").write_text(DRIVER.format(place=tmp_path, prefix="made"))
    return str(tmp_path / "driver.xml")


def test_without_a_document_it_says_it_needs_one(capsys: Any) -> None:
    assert hist2workspace([]) == 1
    assert capsys.readouterr() == ("", "need input file\n")


@pytest.mark.parametrize("word", ["-h", "--help"])
def test_help_is_printed_on_the_standard_error_and_nothing_is_made(capsys: Any, word: str) -> None:
    assert hist2workspace([word, "nowhere.xml"]) == 0
    out, err = capsys.readouterr()
    assert out == ("[#2] INFO:HistFactory -- hist2workspace is less verbose now. "
                   "Use -v and -vv for more details.\n")  # fmt: skip
    assert err == HELP


def test_each_channel_and_the_combination_are_written(
    written: dict[str, Any], driver: str, capsys: Any
) -> None:
    assert hist2workspace([driver]) == 0
    assert list(written) == ["made_c_M_model.root", "made_combined_M_model.root"]
    channel, combined = written.values()
    assert combined.var("mu") is not None and combined.var("Lumi").isConstant()
    assert channel.data("asimovData") is not None
    assert channel.pdf("c_model").getAttribute("BinnedLikelihood")
    assert (Path(driver).parent / "results").is_dir()
    out = capsys.readouterr().out
    assert "INFO:HistFactory" not in out.split("more details.\n", 1)[1]
    assert "PROGRESS:HistFactory -- Starting to process channel: c\n" in out
    assert "DEBUG" not in out


def test_v_says_each_step_and_vv_the_asimov_data_too(
    written: dict[str, Any], driver: str, capsys: Any
) -> None:
    hist2workspace(["-v", driver])
    said = capsys.readouterr().out
    assert "[#2] INFO:HistFactory -- Creating Sample Element\n" in said
    assert "RooArgList::dependents" not in said and "DEBUG" not in said
    hist2workspace(["-vv", driver])
    said = capsys.readouterr().out
    assert "[#2] DEBUG:HistFactory -- Collecting Nominal Histogram\n" in said
    assert "RooArgList::dependents = (obs_x_c)\n" in said
    assert said.count("RooDataSet::AsimovData0[obs_x_c,channelCat,weight:binWeightAsimov]") == 2


def test_the_message_service_is_left_as_it_was(written: dict[str, Any], driver: str) -> None:
    hist2workspace(["-vv", driver])
    assert service().getStream(2).minLevel == INFO


def test_the_fits_by_bins_can_be_turned_off(written: dict[str, Any], driver: str) -> None:
    hist2workspace(["-disable_binned_fit_optimization", driver])
    density = written["made_c_M_model.root"].pdf("c_model")
    assert density.getAttribute("GenerateBinned") and not density.getAttribute("BinnedLikelihood")


def test_a_prefix_with_no_directory_makes_none(
    written: dict[str, Any], driver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    place = Path(driver).parent
    monkeypatch.chdir(place)
    Path(driver).write_text(DRIVER.replace("{place}/results/", "").format(place=place, prefix="p"))
    hist2workspace([driver])
    assert list(written) == ["p_c_M_model.root", "p_combined_M_model.root"]
    assert not (place / "results").exists()


def _measurement(driver: str) -> Measurement:
    from pyroofit.histfactory.configparser import ConfigParser

    [made] = ConfigParser().GetMeasurementsFromXML(driver)
    made.CollectHistograms()
    return made


def test_a_configuration_may_want_neither_file(written: dict[str, Any], driver: str) -> None:
    config = HistoToWorkspaceFactoryFast.Configuration()
    config.createWorkspaceFile = config.createPerRegionWorkspaces = False
    ws = MakeModelAndMeasurementFast(_measurement(driver), config)
    assert not written
    assert ws.data("asimovData") is not None and ws.data("obsData").numEntries() == 2
    assert MakeModelAndMeasurementFast(_measurement(driver)).pdf("simPdf") is not None
    assert len(written) == 2


def test_a_channel_without_its_histograms_is_fatal(written: dict[str, Any], driver: str) -> None:
    measurement = _measurement(driver)
    measurement.GetChannels()[0].GetSamples()[0]._hist = None
    with pytest.raises(RuntimeError, match="Channel: c has uninitialized histogram pointers"):
        MakeModelAndMeasurementFast(measurement)


def test_a_directory_that_cannot_be_made_is_fatal(written: dict[str, Any], driver: str) -> None:
    (Path(driver).parent / "results").write_text("a file")
    with pytest.raises(RuntimeError, match="Failed to make output directory"):
        MakeModelAndMeasurementFast(_measurement(driver))


def test_storing_the_datas_errors_is_refused() -> None:
    config = Configuration()
    config.storeDataError = True
    with pytest.raises(UnsupportedFeatureError, match="storeDataError keeps the data"):
        HistoToWorkspaceFactoryFast(Measurement("M"), config)
