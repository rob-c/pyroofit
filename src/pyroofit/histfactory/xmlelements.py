"""What ``ConfigParser`` makes of the elements inside a channel: data, samples, systematics.

Each element's attributes set the HistFactory object it describes. An input file
or a directory not written takes the value of the element around it, which is
what the parser remembers between elements; what is missing, unknown or out of
range is refused as ROOT refuses it.
"""

from __future__ import annotations

from typing import Any, TypeVar

from pyroofit import cout
from pyroofit.messages import ERROR, INFO
from pyroofit.printing import g

from .model import Data, Sample, _hf
from .shapes import PreprocessFunction, ShapeFactor, ShapeSys, StatError, StatErrorConfig
from .systematics import Constraint, HistFactoryError, HistoFactor, HistoSys, NormFactor, OverallSys
from .xmlnodes import INFORMED, attributes, children, number, refuse, set_from

__all__ = ["ElementReader"]

#: Any of a sample's uncertainties: each prints itself.
Systematic = TypeVar(
    "Systematic", NormFactor, OverallSys, HistoSys, ShapeSys, ShapeFactor, StatError
)

#: The spellings of the two constraint types.
CONSTRAINTS = {
    "Gaussian": Constraint.Gaussian,
    "Gauss": Constraint.Gaussian,
    "Poisson": Constraint.Poisson,
    "Pois": Constraint.Poisson,
}


def _made(one: Systematic) -> Systematic:
    """``one.Print(oocoutI(nullptr, HistFactory))``, and ``one``."""
    one.Print(INFORMED)
    return one


def _needs(one: Any, what: tuple[tuple[str, str], ...]) -> None:
    """The first of ``what`` - a getter, and the complaint - that is empty is refused."""
    for getter, complaint in what:
        if not getattr(one, getter)():
            refuse(complaint)


def _constraint(written: str, empty: str, unknown: str) -> int:
    """A constraint type by name; an unknown one is said on ``cout``, as ROOT says it."""
    if not written:
        refuse(empty)
    if written not in CONSTRAINTS:
        cout.write(f"{unknown}{written}\n")
        raise HistFactoryError(f"HistFactory - {unknown}{written}")
    return CONSTRAINTS[written]


def _check_range(norm: NormFactor) -> None:
    """A factor starts inside its range, and the range is one."""
    low, high, value = norm.GetLow(), norm.GetHigh(), norm.GetVal()
    limits = f" Lower: {g(low)} Upper: {g(high)}. Please Fix"
    if low >= high:
        refuse(f"Error: NormFactor: {norm.GetName()} has lower limit >= its upper limit: {limits}")
    if not low <= value <= high:
        refuse(f"Error: NormFactor: {norm.GetName()} has initial value not within its range:  "
               f"Val: {g(value)}{limits}")  # fmt: skip


class ElementReader:
    """The elements of a channel, and the file, directory and channel they default to."""

    def __init__(self) -> None:
        self._file = self._path = self._channel = ""
        self._data_given = False

    # -- what the channel-level reader and this one share ---------------------------------

    def CheckTrueFalse(self, value: str, title: str) -> bool:
        """``True``, ``true``, ``False`` or ``false``, and nothing else."""
        if value in ("True", "true", "False", "false"):
            return value.lower() == "true"
        refuse(f"Error: In {title} Expected either 'True' or 'False' but found"
               f"{': ' + value if value else ' empty'}")  # fmt: skip

    def _set_file(self, value: str) -> None:
        self._file = value

    def _set_path(self, value: str) -> None:
        self._path = value

    # -- the channel's own elements -------------------------------------------------------

    def CreateDataElement(self, node: Any) -> Data:
        """``<Data>``: the observed histogram, or a further, named, set of data."""
        _hf(INFO, "Creating Data Element")
        data = Data("", self._file, self._path)
        set_from(node, {"Name": data.SetName, "InputFile": data.SetInputFile,
                        "HistoName": data.SetHistoName, "HistoPath": data.SetHistoPath},
                 " Error: Unknown attribute for 'Data' encountered: ")  # fmt: skip
        _needs(data, (("GetInputFile", "Error: Data Node has no InputFile"),
                      ("GetHistoName", "Error: Data Node has no HistoName")))  # fmt: skip
        named = f" Name: {data.GetName()}" if data.GetName() else ""
        _hf(INFO, f"Created Data Node with InputFile: {data.GetInputFile()} HistoName: "
            f"{data.GetHistoName()} HistoPath: {data.GetHistoPath()}{named}")  # fmt: skip
        return data

    def CreateStatErrorConfigElement(self, node: Any) -> StatErrorConfig:
        """``<StatErrorConfig>``: an attribute it does not know is passed over, unlike others'."""
        _hf(INFO, "Creating StatErrorConfig Element")
        config = StatErrorConfig()
        for name, value in attributes(node):
            if name == "RelErrorThreshold":
                config.SetRelErrorThreshold(number(value))
            elif name == "ConstraintType":
                config.SetConstraintType(_constraint(
                    value, "Error: Bad Value for StatErrorConfig Constraint Type Found",
                    "Invalid Stat Constraint Type: "))  # fmt: skip
        _hf(INFO, f"Created StatErrorConfig Element with Constraint type: "
            f"{config.GetConstraintType()} RelError Threshold: "
            f"{g(config.GetRelErrorThreshold())}")  # fmt: skip
        return config

    def CreateSampleElement(self, node: Any) -> Sample:
        """``<Sample>``: its histogram, and the systematics inside it. Its input file and
        directory are its systematics' too."""
        _hf(INFO, "Creating Sample Element")
        sample = Sample("", "", self._file, self._path)
        sample.SetChannelName(self._channel)
        sample.SetNormalizeByTheory(True)
        for name, value in attributes(node):
            self._sample_attribute(sample, name, value)
        _needs(sample, (("GetName", "Error: Sample Node has no Name"),
                        ("GetInputFile", "Error: Sample Node has no InputFile"),
                        ("GetHistoName", "Error: Sample Node has no HistoName")))  # fmt: skip
        for child in children(node):
            self._systematic(sample, child)
        _hf(INFO, f"Created Sample Node with Name: {sample.GetName()} InputFile: "
            f"{sample.GetInputFile()} HistoName: {sample.GetHistoName()} HistoPath: "
            f"{sample.GetHistoPath()}")  # fmt: skip
        return sample

    def _sample_attribute(self, sample: Sample, name: str, value: str) -> None:
        if name == "NormalizeByTheory":
            sample.SetNormalizeByTheory(self.CheckTrueFalse(value, "Sample"))
            return
        if name not in ("Name", "InputFile", "HistoName", "HistoPath"):
            refuse(f" Error: Unknown attribute for 'Sample' encountered: {name}")
        getattr(sample, f"Set{name}")(value)
        if name == "InputFile":
            self._set_file(value)
        elif name == "HistoPath":
            self._set_path(value)

    def _systematic(self, sample: Sample, child: Any) -> None:
        """One element of a sample, added to the list of its kind."""
        kind = child.tagName
        makers = {
            "NormFactor": (sample.GetNormFactorList, self.MakeNormFactor),
            "OverallSys": (sample.GetOverallSysList, self.MakeOverallSys),
            "HistoSys": (sample.GetHistoSysList, self.MakeHistoSys),
            "ShapeSys": (sample.GetShapeSysList, self.MakeShapeSys),
            "ShapeFactor": (sample.GetShapeFactorList, self.MakeShapeFactor),
        }
        if kind == "StatError":
            sample.SetStatError(self.ActivateStatError(child))
        elif kind == "HistoFactor":
            _hf(ERROR, "WARNING: HistoFactor not yet supported")
        elif kind in makers:
            listed, make = makers[kind]
            listed().append(make(child))
        else:
            refuse(f"Error: Encountered node in Sample with unknown name: {kind}")

    # -- a sample's systematics -----------------------------------------------------------

    def MakeNormFactor(self, node: Any) -> NormFactor:
        """``<NormFactor>``: a free factor's value and range."""
        _hf(INFO, "Making NormFactor:")
        norm = NormFactor()
        set_from(node, {"Name": norm.SetName, "Val": lambda v: norm.SetVal(number(v)),
                        "Low": lambda v: norm.SetLow(number(v)),
                        "High": lambda v: norm.SetHigh(number(v))},
                 "Error: Encountered Element in NormFactor with unknown name: ")  # fmt: skip
        _needs(norm, (("GetName", "Error: NormFactor Node has no Name"),))
        _check_range(norm)
        return _made(norm)

    def MakeHistoFactor(self, node: Any) -> HistoFactor:
        """``<HistoFactor>``, which ROOT's parser makes empty and never puts in a sample."""
        _hf(INFO, "Making HistoFactor")
        made = HistoFactor()
        self._default_histograms(made)
        _hf(INFO, "Made HistoFactor")
        return made

    def _default_histograms(self, made: Any) -> None:
        for side in ("Low", "High"):
            getattr(made, f"SetInputFile{side}")(self._file)
            getattr(made, f"SetHistoPath{side}")(self._path)

    def MakeHistoSys(self, node: Any) -> HistoSys:
        """``<HistoSys>``: where the low and the high histogram are read from."""
        _hf(INFO, "Making HistoSys:")
        made = HistoSys()
        self._default_histograms(made)
        setters = {"Name": made.SetName}
        for side in ("Low", "High"):
            setters[f"HistoFile{side}"] = getattr(made, f"SetInputFile{side}")
            setters[f"HistoPath{side}"] = getattr(made, f"SetHistoPath{side}")
            setters[f"HistoName{side}"] = getattr(made, f"SetHistoName{side}")
        set_from(node, setters, "Error: Encountered Element in HistoSys with unknown name: ")
        sides = [f"{what}{side}" for what in ("InputFile", "HistoName") for side in ("High", "Low")]
        _needs(made, (("GetName", "Error: HistoSys Node has no Name"),
                      *((f"Get{one}", f"Error: HistoSysSample Node has no {one}")
                        for one in sides)))  # fmt: skip
        return _made(made)

    def MakeOverallSys(self, node: Any) -> OverallSys:
        """``<OverallSys>``: what the yield is multiplied by at minus and plus one sigma."""
        _hf(INFO, "Making OverallSys:")
        made = OverallSys()
        set_from(node, {"Name": made.SetName, "High": lambda v: made.SetHigh(number(v)),
                        "Low": lambda v: made.SetLow(number(v))},
                 "Error: Encountered Element in OverallSys with unknown name: ")  # fmt: skip
        _needs(made, (("GetName", "Error: Encountered OverallSys with no name"),))
        return _made(made)

    def MakeShapeFactor(self, node: Any) -> ShapeFactor:
        """``<ShapeFactor>``: free bins, from an initial shape if a ``HistoName`` is written."""
        _hf(INFO, "Making ShapeFactor")
        made = ShapeFactor()
        where = {"InputFile": self._file, "HistoPath": self._path}
        set_from(node, {"Name": made.SetName, "Val": lambda v: made.SetVal(number(v)),
                        "Low": lambda v: made.SetLow(number(v)),
                        "High": lambda v: made.SetHigh(number(v)),
                        "Const": lambda v: made.SetConstant(self.CheckTrueFalse(v, "ShapeFactor")),
                        "HistoName": made.SetHistoName,
                        "InputFile": lambda v: where.update(InputFile=v),
                        "HistoPath": lambda v: where.update(HistoPath=v)},
                 "Error: Encountered Element in ShapeFactor with unknown name: ")  # fmt: skip
        _needs(made, (("GetName", "Error: Encountered ShapeFactor with no name"),))
        if made.HasInitialShape():
            _needs(made, (("GetHistoName", f"Error: ShapeFactor: {made.GetName()} is configured "
                           "to have an initial shape, but its histogram doesn't have a name"),))
            made.SetHistoPath(where["HistoPath"])
            made.SetInputFile(where["InputFile"])
        return _made(made)

    def MakeShapeSys(self, node: Any) -> ShapeSys:
        """``<ShapeSys>``: the histogram of each bin's relative error, and its constraint."""
        _hf(INFO, "Making ShapeSys")
        made = ShapeSys()
        made.SetInputFile(self._file)
        made.SetHistoPath(self._path)
        set_from(node, {"Name": made.SetName, "HistoName": made.SetHistoName,
                        "HistoPath": made.SetHistoPath, "InputFile": made.SetInputFile,
                        "ConstraintType": lambda v: made.SetConstraintType(_constraint(
                            v, "Error: ShapeSys Constraint type is empty",
                            "Error: Encountered unknown ShapeSys Constraint type: "))},
                 "Error: Encountered Element in ShapeSys with unknown name: ")  # fmt: skip
        _needs(made, (("GetName", "Error: Encountered ShapeSys with no Name"),
                      ("GetInputFile", "Error: Encountered ShapeSys with no InputFile"),
                      ("GetHistoName", "Error: Encountered ShapeSys with no HistoName")))
        return _made(made)

    def ActivateStatError(self, node: Any) -> StatError:
        """``<StatError>``: the sample's own errors, or - ``HistoName`` written - a histogram's."""
        _hf(INFO, "Activating StatError")
        made = StatError()
        set_from(node, {"Activate": lambda v: made.Activate(
                            self.CheckTrueFalse(v, "ActivateStatError")),
                        "HistoName": made.SetHistoName, "HistoPath": made.SetHistoPath,
                        "InputFile": made.SetInputFile},
                 "Error: Encountered Element in ActivateStatError with unknown name: ")
        if made.GetHistoName():
            made.SetUseHisto(True)
            made.SetInputFile(made.GetInputFile() or self._file)
            made.SetHistoPath(made.GetHistoPath() or self._path)
        return _made(made)

    def ParseFunctionConfig(self, node: Any) -> PreprocessFunction:
        """``<Function>``: an expression of the model's parameters, made before the model is."""
        _hf(INFO, "Parsing FunctionConfig")
        found = dict(attributes(node))
        for key in ("Name", "Expression", "Dependents"):
            if not found.get(key):
                refuse(f"Error processing PreprocessFunction: {key} attribute is empty")
        made = PreprocessFunction(found["Name"], found["Expression"], found["Dependents"])
        _hf(INFO, f"Created Preprocess Function: {made.GetCommand()}")
        return made
