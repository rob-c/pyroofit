"""``MakeModelAndMeasurementFast``: every channel's workspace, the combined one, their files.

Each channel's workspace is made and configured, and - as ROOT writes it -
its file ``<prefix>_<channel>_<measurement>_model.root`` opened; then the
combined workspace, configured, and ``<prefix>_combined_<measurement>
_model.root``. What xrdroot writes of each file is the measurement's
histograms (:mod:`.output`); the workspace, a class it does not write yet,
is said so on the standard error. The combined workspace is returned.
"""

from __future__ import annotations

import os
from typing import Any

from pyroofit.hooks import require
from pyroofit.messages import DEBUG, INFO, PROGRESS, TOPICS, service

from .assemble import log_fatal
from .factory import Configuration, HistoToWorkspaceFactoryFast
from .model import _hf

__all__ = ["MakeModelAndMeasurementFast"]


def _output_directory(prefix: str) -> None:
    """The directory of the output prefix, made if it is not there."""
    head = prefix.rpartition("/")[0] if "/" in prefix else ""
    if not head:
        return
    _hf(DEBUG, f"Checking if output directory : {head} -  exists")
    if not os.path.isdir(head):
        _hf(DEBUG, f"Output directory : {head} - does not exist, try to create")
        try:
            os.makedirs(head)
        except OSError:
            log_fatal(f"Error: Failed to make output directory: {os.getcwd()}/{head}")


def _written(measurement: Any, filename: str, ws: Any, channel: Any = None) -> None:
    require("histfactory.write_model")(measurement, filename, ws, channel)


def MakeModelAndMeasurementFast(measurement: Any, cfg: Any = None) -> Any:
    """The measurement's combined workspace, each channel's made and written on the way."""
    stream = service().getStream(1)
    stream.removeTopic(TOPICS["ObjectHandling"])
    try:
        return _make(measurement, cfg if cfg is not None else Configuration())
    finally:
        stream.addTopic(TOPICS["ObjectHandling"])


def _announced(measurement: Any) -> None:
    """What is to be made, and with what luminosity, bins and constants."""
    from pyroofit.printing import g

    _hf(INFO, f"Making Model and Measurements (Fast) for measurement: {measurement.GetName()}")
    error = measurement.GetLumi() * measurement.GetLumiRelErr()
    _hf(INFO, f"using lumi = {g(measurement.GetLumi())} and lumiError = {g(error)} including "
        f"bins between {measurement.GetBinLow()} and {measurement.GetBinHigh()}")  # fmt: skip
    fixed = "".join(f"   {p}\n" for p in measurement.GetConstantParams())
    service_text = f"fixing the following parameters:\n{fixed}"
    _hf(INFO, service_text[:-1])


def _channel(factory: Any, measurement: Any, channel: Any, cfg: Any) -> Any:
    """One channel's workspace - in a file of its own, if ``cfg`` wants one."""
    name = channel.GetName()
    if not channel.CheckHistograms():
        log_fatal(f"MakeModelAndMeasurementsFast: Channel: {name} has "
                  "uninitialized histogram pointers")  # fmt: skip
    _hf(PROGRESS, f"Starting to process channel: {name}")
    ws = factory.MakeSingleChannelModel(measurement, channel)
    if cfg.createPerRegionWorkspaces:
        prefix = measurement.GetOutputFilePrefix()
        _output_directory(prefix)
        filename = f"{prefix}_{name}_{measurement.GetName()}_model.root"
        _hf(INFO, f"Opening File to hold channel: {filename}")
        _written(measurement, filename, ws, channel)
        _hf(PROGRESS, "Successfully wrote channel to file")
    return ws


def _make(measurement: Any, cfg: Any) -> Any:
    from .combine import configure_for_measurement

    _announced(measurement)
    _hf(INFO, "Creating the HistoToWorkspaceFactoryFast factory")
    factory = HistoToWorkspaceFactoryFast(measurement, cfg)
    _hf(INFO, "Setting preprocess functions")
    factory.SetFunctionsToPreprocess(measurement.GetPreprocessFunctions())
    channels = measurement.GetChannels()
    workspaces = [_channel(factory, measurement, one, cfg) for one in channels]
    ws = factory.MakeCombinedModel([one.GetName() for one in channels], workspaces)
    configure_for_measurement("simPdf", ws, measurement)
    if cfg.createWorkspaceFile:
        prefix = measurement.GetOutputFilePrefix()
        _output_directory(prefix)
        filename = f"{prefix}_combined_{measurement.GetName()}_model.root"
        _hf(PROGRESS, f"Writing combined workspace to file: {filename}")
        _written(measurement, filename, ws)
    return ws
