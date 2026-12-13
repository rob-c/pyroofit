"""``ConfigParser``: HistFactory's XML configuration, read into measurements.

A driver document, ``<Combination>``, names the channels' own documents and the
measurements to make of them; every measurement gets every channel. Nothing is
read from a ROOT file here: ``Measurement.CollectHistograms`` does that, when the
whole configuration is known to be good.
"""

from __future__ import annotations

import copy
import sys
from typing import Any

from pyroofit import cout
from pyroofit.messages import ERROR, INFO, WARNING, log
from pyroofit.printing import g

from .channel import Channel
from .measurement import Measurement
from .model import _hf
from .shapes import Asimov
from .systematics import HistFactoryError
from .xmlelements import ElementReader
from .xmlnodes import (
    INFORMED,
    attributes,
    children,
    document,
    number,
    refuse,
    set_from,
    text,
    words,
)

__all__ = ["ConfigParser"]


def _driver(path: str) -> Any:
    """The driver document's root element, which must be a ``<Combination>``."""
    root = document(path)
    if root is None:
        sys.stderr.write(f'Loading of xml document "{path}" failed\n')
        raise HistFactoryError(f'HistFactory - loading of the XML document "{path}" failed')
    _hf(INFO, f"reading input : {path}")
    if root.tagName != "Combination":
        refuse("Error: Driver DOCTYPE not equal to 'Combination'")
    return root


def _prefix(root: Any) -> str:
    """The output files' prefix, the one attribute a ``<Combination>`` may have."""
    found = {"OutputFilePrefix": ""}

    def kept(value: str) -> None:
        found["OutputFilePrefix"] = value
        _hf(INFO, f"output file prefix is : {value}")

    set_from(root, {"OutputFilePrefix": kept},
             " Error: Unknown attribute for 'Combination' encountered: ")  # fmt: skip
    return found["OutputFilePrefix"]


def _inputs(root: Any) -> list[str]:
    """The channels' documents. Their list is a message ROOT leaves unended: what is said of
    the functions follows on its line, which is ended after them."""
    files = [text(one) for one in children(root) if one.tagName == "Input"]
    if not files:
        sys.stderr.write("no input channels found\n")
        raise HistFactoryError("HistFactory - the driver document names no input channels")
    log(None, INFO, "HistFactory", f"Found Channels:  {' '.join(files)}", end="")
    return files


class ConfigParser(ElementReader):
    """Reads HistFactory's XML documents, saying what it finds as ROOT's parser does."""

    def GetMeasurementsFromXML(self, path: str) -> list[Measurement]:
        """The measurements of the driver document at ``path``, each with all its channels."""
        root = _driver(str(path))
        prefix = _prefix(root)
        files = _inputs(root)
        functions = [self.ParseFunctionConfig(one) for one in children(root)
                     if one.tagName == "Function"]  # fmt: skip
        cout.write("\n")
        found = self._measurements(root, prefix)
        for one in found:
            one.SetFunctionObjects(functions)
        channels = []
        for name in files:
            _hf(INFO, f"Parsing Channel: {name}")
            channels.append(self.ParseChannelXMLFile(name))
        for one in found:
            one.GetChannels().extend(copy.deepcopy(channels))
        return found

    def _measurements(self, root: Any, prefix: str) -> list[Measurement]:
        """Every ``<Measurement>`` - without one, there is nothing to make."""
        found = []
        for node in children(root):
            if node.tagName == "Measurement":
                found.append(self.CreateMeasurementFromDriverNode(node))
                found[-1].SetOutputFilePrefix(prefix)
            elif node.tagName not in ("Function", "Input"):
                refuse("Error: Unknown node found in Measurement Driver XML: " + node.tagName)
        _hf(INFO, "Done Processing Measurements")
        if not found:
            refuse("Error: No Measurements found in XML Driver File")
        _hf(INFO, f"Found Measurements:  {' '.join(one.GetName() for one in found)}")
        return found

    # -- one measurement ------------------------------------------------------------------

    def CreateMeasurementFromDriverNode(self, node: Any) -> Measurement:
        """``<Measurement>``: its luminosity, parameters of interest, constants, constraints."""
        made = Measurement()
        if node is None:
            _hf(WARNING, "Input driver node is undefined, ignoring")
            return made
        _hf(INFO, "Creating new measurement:")
        set_from(node, {
            "Name": made.SetName,
            "Lumi": lambda v: made.SetLumi(number(v)),
            "LumiRelErr": lambda v: made.SetLumiRelErr(number(v)),
            "BinLow": lambda v: made.SetBinLow(int(number(v))),
            "BinHigh": lambda v: made.SetBinHigh(int(number(v))),
            "Mode": lambda v: cout.write("\n INFO: Mode attribute is deprecated and no longer "
                                         "supported, will ignore\n"),
            "ExportOnly": lambda v: _hf(INFO, 'The "ExportOnly" attribute is ignored it is always '
                                        '"true" for any Measurement.'),
        }, "Found unknown XML attribute in Measurement: ")  # fmt: skip
        readers = {"POI": self._poi, "ParamSetting": self._setting, "Asimov": self._asimov,
                   "ConstraintTerm": self._constraint_term}  # fmt: skip
        for child in children(node):
            if child.tagName not in readers:
                refuse(f"Found XML child of Measurement with unknown name: {child.tagName}")
            readers[child.tagName](made, child)
        made.PrintTree(INFORMED)
        return made

    @staticmethod
    def _poi(made: Measurement, node: Any) -> None:
        made.GetPOIList().extend(words(text(node)))

    @staticmethod
    def _setting(made: Measurement, node: Any) -> None:
        """``<ParamSetting>``: the parameters listed made constant, or given a value."""

        def constant(value: str) -> None:
            if value == "True":
                made.GetConstantParams().extend(words(text(node)))

        def valued(value: str) -> None:
            for name in words(text(node)):
                made.SetParamValue(name, number(value))

        set_from(node, {"Const": constant, "Val": valued},
                 "Found tag attribute with unknown name in ParamSetting: ")  # fmt: skip

    @staticmethod
    def _asimov(made: Measurement, node: Any) -> None:
        """``<Asimov>``: a dataset made with some parameters fixed, at a value if one is given."""
        asimov, fixed = Asimov(), {"": ""}
        set_from(node, {"Name": asimov.SetName, "FixParams": lambda v: fixed.update({"": v})},
                 "Found tag attribute with unknown name in ConstraintTerm: ")  # fmt: skip
        if not fixed[""]:
            _hf(WARNING, f"Warning: Asimov Dataset with name: {asimov.GetName()} added, but no "
                "parameters are set to be fixed")  # fmt: skip
        for param in words(fixed[""]):
            name, equals, value = param.partition("=")
            if equals:
                cout.write(f"ASIMOV - Param Name: {name} Param Val: {g(number(value))}\n")
                asimov.SetParamValue(name, number(value))
            asimov.SetFixedParam(name)
        made.AddAsimovDataset(asimov)

    @staticmethod
    def _constraint_term(made: Measurement, node: Any) -> None:
        """``<ConstraintTerm>``: the systematics listed constrained otherwise than by a Gaussian.

        A type ROOT does not know is refused only without a relative uncertainty: with one,
        nothing is done with it."""
        names = words(text(node))
        found = {"Type": "", "RelativeUncertainty": "0"}
        set_from(node, {"Type": lambda v: found.update(Type=v),
                        "RelativeUncertainty": lambda v: found.update(RelativeUncertainty=v)},
                 "Found tag attribute with unknown name in ConstraintTerm: ")  # fmt: skip
        uncertainty, kind = number(found["RelativeUncertainty"]), found["Type"]
        if uncertainty != 0:
            kinds = {"Gamma": made.GetGammaSyst(), "Uniform": made.GetUniformSyst(),
                     "LogNormal": made.GetLogNormSyst()}  # fmt: skip
            kinds.get(kind, {}).update(dict.fromkeys(names, uncertainty))
        elif kind == "NoConstraint":
            made.GetNoSyst().update(dict.fromkeys(names, 1.0))
        else:
            refuse(f"Error: Encountered unknown type for ConstraintTerm: {kind}")

    # -- one channel ----------------------------------------------------------------------

    def ParseChannelXMLFile(self, path: str) -> Channel:
        """The channel the document at ``path`` describes."""
        _hf(INFO, f"Parsing file: {path}")
        root = document(str(path))
        if root is None:
            refuse(f'Loading of xml document "{path}" failed')
        if root.tagName != "Channel":
            _hf(ERROR, "Error: In parsing a Channel XML, Encountered XML with DOCTYPE: "
                f"{root.tagName}")  # fmt: skip
            refuse(" DOCTYPE for channels must be 'Channel'  Check that your XML is properly "
                   "written")  # fmt: skip
        channel = Channel()
        for name, value in attributes(root):
            self._channel_attribute(channel, name, value)
        if not channel.GetName():
            refuse("Error: Channel created with no name")
        self._channel = channel.GetName()
        self._data_given = False
        for node in children(root):
            self._file, self._path = channel.GetInputFile(), channel.GetHistoPath()
            self._channel_child(channel, node)
        _hf(INFO, "Created Channel: ")
        channel.Print(INFORMED)
        return channel

    def _channel_attribute(self, channel: Channel, name: str, value: str) -> None:
        if name == "Name":
            channel.SetName(value)
            _hf(INFO, f" : creating a channel named {value}")
        elif name in ("InputFile", "HistoPath"):
            _hf(INFO, f"Setting {name} for this channel: {value}")
            getattr(channel, f"Set{name}")(value)
        elif name == "HistoName":
            _hf(ERROR, "Use of HistoName in Channel is deprecated")
            _hf(ERROR, "This will be ignored")
        else:
            refuse(f" Error: Unknown attribute for 'Channel' encountered: {name}")

    def _channel_child(self, channel: Channel, node: Any) -> None:
        """One element of a channel: its data, how its statistical errors are treated, a sample."""
        if node.tagName == "Data":
            self._add_data(channel, self.CreateDataElement(node))
        elif node.tagName == "StatErrorConfig":
            channel.SetStatErrorConfig(self.CreateStatErrorConfigElement(node))
        elif node.tagName == "Sample":
            channel.GetSamples().append(self.CreateSampleElement(node))
        else:
            refuse(f"Error: Encountered node in Channel with unknown name: {node.tagName}")

    def _add_data(self, channel: Channel, data: Any) -> None:
        """The first ``<Data>`` is the channel's own, and unnamed; others are datasets beside it."""
        if self._data_given:
            channel.AddAdditionalData(data)
            return
        if data.GetName():
            refuse("Error: You can only rename the datasets of additional data sets.    Remove "
                   f"the 'Name={data.GetName()}' tag from channel: {channel.GetName()}")
        channel.SetData(data)
        self._data_given = True
