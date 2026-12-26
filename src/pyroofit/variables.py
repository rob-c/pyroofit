"""``RooRealVar`` and ``RooConstVar``: the variables and constants a model is made of.

A variable has a value, a range it is clipped to, an error once it has been
fitted, a default binning of 100 bins and any number of named ranges and
binnings, which it shares with its copies - a dataset's copy of ``x`` knows
the ``"signal"`` range defined on ``x`` - as ROOT's shared properties do.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from . import errors as _errors
from .arg import RooAbsArg
from .binning import RooAbsBinning, RooParamBinning, RooRangeBinning, RooUniformBinning
from .messages import ERROR, INFO, WARNING, log
from .printing import g, kClassName, kExtras, kName, kValue
from .real import Context, RooAbsReal, value_of
from .shared import SharedBinnings

__all__ = [
    "RooAbsRealLValue",
    "RooConstVar",
    "RooLinearVar",
    "RooRealVar",
    "RooStringVar",
    "is_infinite",
    "real_constant",
]

#: ``RooNumber::infinity()``.
INFINITY = math.inf


def is_infinite(value: float) -> bool:
    return math.isinf(value) or abs(value) >= 1e30


def _number(value: float) -> str:
    """A number as ROOT's ``std::stringstream`` writes it by default: six significant digits."""
    return f"{value:.6g}"


def _slightly_outside(one: Any, value: float, clipped: float, low: float, high: float) -> None:
    """``printOutOfRangeWarning`` - or ``throwOutOfRangeError`` - for a value out of range.

    ROOT measures the distance from the clipped value against
    ``std::numeric_limits<double>::epsilon()`` *absolutely*: within it, a value a numerical
    step has pushed a single ulp past the boundary gets ``printOutOfRangeWarning`` and is
    clipped; further out, ``throwOutOfRangeError`` raises ``std::invalid_argument`` whose
    ``what()`` is the same sentence without the clipping advice. The numbers are printed as
    a default ``stringstream`` prints them, which is how ROOT's own message reads.
    """
    where = (
        f"Value {_number(value)} is "
        + ("slightly " if abs(clipped - value) <= sys.float_info.epsilon else "")
        + f"outside the default range [{_number(low)}, {_number(high)}] of the variable "
        f'"{one.GetName()}"!'
    )
    advice = (
        "The value will be clipped. To restore the dangerous old behavior of silently "
        "clipping the value to the range, call `RooRealVar::enableSilentClipping()`."
    )
    if abs(clipped - value) > sys.float_info.epsilon:
        raise _errors.cpp_invalid_argument(
            where + "\nTo restore the dangerous old behavior of silently clipping the value "
            "to the range, call `RooRealVar::enableSilentClipping()`."
        )
    log(one, WARNING, "InputArguments", f"{where}\n{advice}")


class RooAbsRealLValue(RooAbsReal):
    """A real value that can be set: what a dataset has columns of and a plot has an axis of."""

    def __init__(self, name: Any = "", title: Any = "", unit: str = "") -> None:
        super().__init__(name, title, unit)
        self._val = 0.0
        #: How many setter calls have reached this variable: RooFit's setters
        #: dirty the value tree even when they leave it as it was -
        #: ``RooRealVar::setVal`` raises ``setValueDirty()`` whatever it stores -
        #: so a cached profile re-fits after a redundant assignment, as ROOT's
        #: flags make it.
        self._touched = 0
        self._binning: RooAbsBinning = RooUniformBinning(-INFINITY, INFINITY, 100)
        #: The named binnings and ranges, shared with every copy.
        self._shared: dict[str, RooAbsBinning] = SharedBinnings()
        #: The named binnings and ranges this variable keeps to itself.
        self._private: dict[str, RooAbsBinning] = {}

    def isFundamental(self) -> bool:
        return True

    def isDerived(self) -> bool:
        return False

    def compute(self, ctx: Context) -> Any:
        return ctx.get(self._name, self._val)

    def getVal(self, nset: Any = None) -> float:
        return self._val

    @property
    def touched(self) -> int:
        """How many setter calls have reached this variable: what RooFit's
        value-dirty flag records, counted rather than flagged so a cached value
        can tell one touch from the next.
        """
        return self._touched

    def _assign(self, value: Any) -> None:
        """``x = 3.0``, ``x = y``: C++'s ``operator=`` of a variable.

        ``RooAbsRealLValue::operator=`` clips the value into the range with ``inRange`` and
        then calls ``setVal``, so a value outside the range is clipped without a word - unlike
        ``setVal``, which raises.
        """
        given = float(value.getVal()) if hasattr(value, "getVal") else float(value)
        low, high = self.getMin(), self.getMax()
        if not is_infinite(high) and given > high:
            given = high
        if not is_infinite(low) and given < low:
            given = low
        self.setVal(given)

    #: ``RooRealVar::enableSilentClipping``'s flag: whether a value outside the range is
    #: clipped without a word. ROOT's default is false - it warns, and raises for a value
    #: further out than one epsilon, as :func:`_slightly_outside` says.
    SILENT_CLIPPING = False

    @staticmethod
    def enableSilentClipping(flag: bool = True) -> None:
        """``RooRealVar::enableSilentClipping``: clip a value outside the range without a word -
        but for this one, that it is so from now on."""
        RooAbsRealLValue.SILENT_CLIPPING = bool(flag)
        if flag:
            said = "Silent clipping of values to range in `RooRealVar::setVal()` enabled."
            log(None, INFO, "InputArguments", said)

    @staticmethod
    def isSilentClippingEnabled() -> bool:
        """``RooRealVar::isSilentClippingEnabled``."""
        return RooAbsRealLValue.SILENT_CLIPPING

    def setVal(self, value: float) -> None:
        """``RooRealVar::setVal``: the value, clipped into the range - with ROOT's word about it.

        A value an epsilon or less outside the range is clipped with ROOT's warning; one
        further out raises ``std::invalid_argument``, as ``RooRealVar::setVal`` does, and the
        value is left as it was. A NaN is neither: ROOT keeps it without a word - that is how
        a minimiser that has walked into an undefined region carries on, as
        ``rf606_nllerrorhandling`` shows.
        """
        self._touched += 1
        value = float(value)
        low = self._binning.lowBound()
        high = self._binning.highBound()
        if math.isnan(value):
            self._val = value
            return
        if low <= value <= high:
            self._val = value
            return
        clipped = min(max(value, low), high)
        if clipped != value and not self.isSilentClippingEnabled():
            _slightly_outside(self, value, clipped, low, high)
        self._val = clipped

    def copy_value_from(self, other: Any) -> None:
        self._touched += 1
        self._val = float(other.getVal())

    def bins(self) -> Any:
        """PyROOT's ``bins``: this variable's binning as a NumPy array of the bin edges.

        Meant for ``numpy.histogram(..., bins=var.bins())``, which takes its bins as
        a monotonically increasing array of edges, as ``rf409`` passes it.
        """
        return np.array(self.getBinning().array(), dtype=np.float64)

    # -- as a dataset keeps it ----------------------------------------------------

    def stored_value(self) -> float:
        """What a dataset's column keeps of this variable: its value."""
        return self._val

    def load_value(self, value: Any) -> None:
        """Take a dataset's value, unclipped, as a data store sets it."""
        self._val = float(value)

    def can_hold(self, value: Any) -> bool:
        """``isValidReal``: whether ``value`` is inside the range."""
        return bool(self.getMin() <= value <= self.getMax())

    def value_text(self, value: Any) -> str:
        return g(value)

    # -- ranges and binnings ------------------------------------------------------

    def _named_binnings(self) -> dict[str, RooAbsBinning]:
        """Every named binning and range: private ones first, then shared ones."""
        return {**self._shared, **self._private}

    def getBinning(
        self,
        name: Any = None,
        verbose: bool = True,
        createOnTheFly: bool = False,
        shared: bool = True,
    ) -> Any:
        if not name:
            return self._binning
        found = self._private.get(str(name)) or self._shared.get(str(name))
        if found is None:
            if not createOnTheFly:
                return self._binning
            found = RooRangeBinning(self.getMin(), self.getMax(), str(name))
            (self._shared if shared else self._private)[str(name)] = found
        return found

    def hasBinning(self, name: str) -> bool:
        return str(name) in self._private or str(name) in self._shared

    def hasRange(self, name: Any) -> bool:
        return name is None or (bool(name) and self.hasBinning(str(name)))

    def getBinningNames(self) -> list[str]:
        return ["", *sorted(self._named_binnings())]

    def getMin(self, name: Any = None) -> Any:  # an array, for a range whose end is a column
        return self.getBinning(name).lowBound()

    def getMax(self, name: Any = None) -> Any:  # an array, for a range whose end is a column
        return self.getBinning(name).highBound()

    def min(self, name: Any = None) -> Any:
        """``RooAbsRealLValue::min``: the low end, as ``getMin`` gives it."""
        return self.getMin(name)

    def max(self, name: Any = None) -> Any:
        """``RooAbsRealLValue::max``: the high end, as ``getMax`` gives it."""
        return self.getMax(name)

    def getRange(self, name: Any = None) -> tuple[float, float]:
        return self.getMin(name), self.getMax(name)

    def hasMin(self, name: Any = None) -> bool:
        return not is_infinite(self.getMin(name))

    def hasMax(self, name: Any = None) -> bool:
        return not is_infinite(self.getMax(name))

    def inRange(self, value: float, name: Any = None) -> bool:
        return bool(self.getMin(name) <= float(value) <= self.getMax(name))

    def getBins(self, name: Any = None) -> int:
        return int(self.getBinning(name).numBins())

    def numBins(self, name: Any = None) -> int:
        return self.getBins(name)

    def getBinWidth(self, i: int, name: Any = None) -> float:
        return float(self.getBinning(name).binWidth(int(i)))

    def frame(self, *args: Any, **kwargs: Any) -> Any:
        """A :class:`~xrdroot.roofit.plot.RooPlot` with this variable on its axis."""
        from .plot.frame import make_frame

        return make_frame(self, args, kwargs)

    # -- printing -----------------------------------------------------------------

    def printValue(self) -> str:
        return g(self.getVal())


class RooStringVar(RooAbsArg):
    """``RooStringVar``: a string-valued fundamental variable kept in a dataset's columns."""

    #: Tells a dataset's column handling, and a collection's ``getStringValue``, what this is.
    _is_string_var = True

    def __init__(self, name: Any = "", title: Any = "", value: Any = "", size: Any = 1024) -> None:
        super().__init__(name, title)
        self._value = "" if value is None else str(value)
        self._size = int(size)

    def getVal(self) -> str:
        return self._value

    def setVal(self, value: Any) -> None:
        self._value = "" if value is None else str(value)

    def _assign(self, value: Any) -> None:
        """``str = "text"``: C++'s ``RooStringVar::operator=(const char*)`` writes in place."""
        self.setVal(value)

    def isFundamental(self) -> bool:
        return True

    def isDerived(self) -> bool:
        return False

    def stored_value(self) -> str:
        return self._value

    def load_value(self, value: Any) -> None:
        self.setVal(value)

    def can_hold(self, value: Any) -> bool:
        return True

    def value_text(self, value: Any) -> str:
        return str(value)

    def copy_value_from(self, other: Any) -> None:
        self.setVal(other.getVal())


class RooRealVar(RooAbsRealLValue):
    """A variable: a value in a range, with an error once fitted, constant or free."""

    def __init__(self, name: Any = "", title: Any = "", *args: Any) -> None:
        unit = str(args[-1]) if args and isinstance(args[-1], str) else ""
        numbers = [float(a) for a in args if not isinstance(a, str)]
        super().__init__(name, title, unit)
        self._error = -1.0
        self._asym = (1.0, -1.0)
        self._start(numbers)

    def _start(self, numbers: list[float]) -> None:
        """The three constructors: a constant, a range, or a value in a range."""
        if len(numbers) == 1:
            self._val = numbers[0]
            self.setConstant(True)
        elif len(numbers) == 2:
            low, high = numbers
            self._binning = RooUniformBinning(low, high, 100)
            self._val = _middle(low, high)
            self.setRange(low, high)
        elif len(numbers) == 3:
            self._binning = RooUniformBinning(numbers[1], numbers[2], 100)
            self.setRange(numbers[1], numbers[2])
            self._val = min(max(numbers[0], numbers[1]), numbers[2])

    def _copy_state(self, other: Any) -> None:
        self._binning = other._binning.clone()
        self._private = {name: one.clone(name) for name, one in other._private.items()}
        if isinstance(other._shared, SharedBinnings):
            other._shared.key(create=True)

    # -- ranges -------------------------------------------------------------------

    def setRange(self, *args: Any) -> None:
        """``setRange(min, max)``, or ``setRange(name, min, max[, shared])`` for a named range."""
        if args and isinstance(args[0], str):
            shared = bool(args[3]) if len(args) > 3 else True
            target = self._shared if shared else self._private
            if any(hasattr(one, "getVal") for one in args[1:3]):
                target[args[0]] = self._param_binning(args[1], args[2], 100, args[0])
                return  # RooFit says nothing of a named range whose ends are functions
            self._set_named_range(args[0], float(args[1]), float(args[2]), shared)
            return
        if any(hasattr(one, "getVal") for one in args[:2]):
            self._param_range(*args[:2])
            return
        low, high = float(args[0]), float(args[1])
        if low > high:
            log(
                self,
                WARNING,
                "InputArguments",
                f"RooRealVar::setRange({self._name}): Proposed "
                "new fit max. smaller than min., setting max. to min.",
            )
            high = low
        self._binning.setRange(low, high)  # the value is left as it is: only setVal checks it

    def _param_range(self, low: Any, high: Any) -> None:
        """``setRange(tmin, tmax)``: ends that are functions, read whenever the range is asked
        for."""
        self._binning = self._param_binning(low, high, self._binning.numBins())

    @staticmethod
    def _param_binning(low: Any, high: Any, bins: int = 100, name: str = "") -> RooParamBinning:
        """A range whose ends are functions - numbers are made constants - of ``bins`` bins."""
        ends = [
            one if hasattr(one, "getVal") else real_constant(one)
            for one in (low, high)
        ]
        return RooParamBinning(ends[0], ends[1], bins, name)

    def _set_named_range(self, name: str, low: float, high: float, shared: bool = True) -> None:
        exists = self.hasBinning(name)
        binning = self.getBinning(name, createOnTheFly=True, shared=shared)
        binning.setRange(low, max(low, high))
        if not exists:
            log(
                self,
                INFO,
                "Eval",
                f"RooRealVar::setRange({self._name}) new range named "
                f"'{name}' created with bounds [{g(low)},{g(high)}]",
            )

    def setMin(self, *args: Any) -> None:
        name, value = (args[0], float(args[1])) if len(args) == 2 else (None, float(args[0]))
        if name:
            self._named(str(name)).setRange(value, max(value, self.getMax(name)))
            return
        if value > self.getMax():
            self._warn_end("setMin", "min. larger than max., setting min. to max.")
            value = self.getMax()
        self._binning.setRange(value, self.getMax())
        self._val = min(max(self._val, value), self.getMax())

    def setMax(self, *args: Any) -> None:
        name, value = (args[0], float(args[1])) if len(args) == 2 else (None, float(args[0]))
        if name:
            low = self.getMin(name)
            self._named(str(name)).setRange(low, max(low, value))
            return
        if value < self.getMin():
            self._warn_end("setMax", "max. smaller than min., setting max. to min.")
            value = self.getMin()
        self._binning.setRange(self.getMin(), value)
        self._val = min(max(self._val, self.getMin()), value)

    def _warn_end(self, method: str, text: str) -> None:
        log(
            self,
            WARNING,
            "InputArguments",
            f"RooRealVar::{method}({self._name}): Proposed new fit {text}",
        )

    def _named(self, name: str) -> Any:
        """``getBinning(name, true, true)``: the named range - made, and said, if it is new."""
        if not self.hasBinning(name):
            log(
                self,
                INFO,
                "Eval",
                f"RooRealVar::getBinning({self._name}) new range named '{name}' "
                "created with default bounds",
            )
        return self.getBinning(name, createOnTheFly=True)

    def removeRange(self, name: Any = None) -> None:
        """``removeMin(name); removeMax(name)``: a named range stays, its ends at infinity."""
        if name:
            self._named(str(name)).setRange(-INFINITY, INFINITY)
        else:
            self._binning.setRange(-INFINITY, INFINITY)

    def removeMin(self, name: Any = None) -> None:
        self._binning.setRange(-INFINITY, self._binning.highBound())

    def removeMax(self, name: Any = None) -> None:
        self._binning.setRange(self._binning.lowBound(), INFINITY)

    def randomize(self, rangeName: Any = None) -> None:
        """``randomize``: a value drawn uniformly over the range, from RooFit's generator."""
        from .messages import ERROR
        from .rng import generator

        low, high = self.getMin(rangeName), self.getMax(rangeName)
        if is_infinite(low) or is_infinite(high):
            log(self, ERROR, "Generation", f"{self._name}::{self.ClassName()}:randomize: fails "
                "with unbounded fit range")  # fmt: skip
            return
        self.setVal(low + generator().Rndm() * (high - low))

    def setBin(self, ibin: int, name: Any = None) -> None:
        """``setBin``: the value set to the centre of bin ``ibin`` of the binning ``name``."""
        from .messages import ERROR

        if not 0 <= int(ibin) < self.getBins(name):
            log(
                self,
                ERROR,
                "InputArguments",
                f"RooAbsRealLValue::setBin({self._name}) ERROR: bin index "
                f"{int(ibin)} is out of range (0,{self.getBins(name) - 1})",
            )
            return
        self.setVal(self.getBinning(name).binCenter(int(ibin)))

    def setBins(self, nbins: int, name: Any = None, shared: bool = True) -> None:
        if name:
            target = self._shared if shared else self._private
            target[str(name)] = RooUniformBinning(
                self.getMin(name), self.getMax(name), nbins, str(name)
            )
        else:
            self._binning = RooUniformBinning(self.getMin(), self.getMax(), nbins)

    def removeBinning(self, name: Any) -> None:
        """Forget a named binning or range, shared or private."""
        self._shared.pop(str(name), None)
        self._private.pop(str(name), None)

    def setBinning(
        self, binning: RooAbsBinning, name: Any = None, shared: bool = True
    ) -> None:
        made = binning.clone(str(name) if name else "")
        if name:
            self.removeBinning(name)
            (self._shared if shared else self._private)[str(name)] = made
        else:
            self._binning = made
            self._val = min(max(self._val, made.lowBound()), made.highBound())

    # -- errors and constancy -----------------------------------------------------

    def getError(self) -> float:
        return self._error if self._error >= 0 else 0.0

    def setError(self, value: float) -> None:
        self._error = float(value)

    def removeError(self) -> None:
        self._error = -1.0

    def hasError(self, allowZero: bool = True) -> bool:
        return self._error >= 0 if allowZero else self._error > 0

    def getAsymErrorLo(self) -> float:
        return self._asym[0] if self._asym[0] <= 0 else 0.0

    def getAsymErrorHi(self) -> float:
        return self._asym[1] if self._asym[1] >= 0 else 0.0

    def getErrorLo(self) -> float:
        return self._asym[0] if self._asym[0] <= 0 else -self._error

    def getErrorHi(self) -> float:
        return self._asym[1] if self._asym[1] >= 0 else self._error

    def setAsymError(self, low: float, high: float) -> None:
        self._asym = (float(low), float(high))

    def removeAsymError(self) -> None:
        self._asym = (1.0, -1.0)

    def hasAsymError(self, allowZero: bool = True) -> bool:
        low, high = self._asym
        return (high >= 0 and low <= 0) if allowZero else (high > 0 and low < 0)

    def setConstant(self, value: bool = True) -> None:
        self._touched += 1
        self.setAttribute("Constant", bool(value))

    def copy_value_from(self, other: Any) -> None:
        self._touched += 1
        self._val = float(other.getVal())
        if isinstance(other, RooRealVar):
            self._error = other._error
            self._asym = other._asym

    def format(self, *args: Any) -> str:
        """``format(sigDigits, options)`` or ``format(Format(...))``: the variable as text."""
        from .formatting import format_command, format_var

        if args and hasattr(args[0], "args"):
            return format_command(self, args[0])
        return format_var(self, int(args[0]) if args else 2, str(args[1]) if len(args) > 1 else "")

    # -- printing -----------------------------------------------------------------

    def defaultPrintContents(self, option: Any) -> int:
        if str(option or "") == "I":
            return kName | kClassName | kValue
        return kName | kClassName | kValue | kExtras

    def printValue(self) -> str:
        text = g(self._val)
        if self.hasError() and not self.hasAsymError():
            text += f" +/- {g(self.getError())}"
        elif self.hasAsymError():
            text += f" +/- ({g(self._asym[0])},{g(self._asym[1])})"
        return text

    def printExtras(self) -> str:
        text = "C " if self.isConstant() else ""
        text += " L(" + (g(self.getMin()) if self.hasMin() else "-INF")
        text += (" - " + g(self.getMax())) if self.hasMax() else " - +INF"
        text += ") "
        if self.getBins() != 100:
            text += f"B({self.getBins()}) "
        if self._unit:
            text += f"// [{self._unit}]"
        return text

    def printMultiline(self, contents: int, verbose: bool, indent: str) -> str:
        unit = f" {self._unit}" if self._unit else ""
        return super().printMultiline(contents, verbose, indent) + (
            f"{indent}--- RooRealVar ---\n{indent}  Error = {g(self.getError())}{unit}\n"
        )


class _LinearBinning(RooAbsBinning):
    """``RooLinTransBinning``: an input binning seen through ``slope * x + offset``.

    The slope and offset are read from the owning :class:`RooLinearVar` each time a
    boundary is asked for, so a transformation whose slope changes moves its bins
    with it, as ROOT's mutable ``_binning`` does.
    """

    def __init__(self, input: Any, owner: Any) -> None:
        super().__init__(0.0, 1.0)
        self._input = input
        self._owner = owner

    def _factors(self) -> tuple[float, float]:
        return float(self._owner._slope.getVal()), float(self._owner._offset.getVal())

    def _trans(self, value: float, slope: float, offset: float) -> float:
        return value * slope + offset

    def _inv_trans(self, value: float, slope: float, offset: float) -> float:
        if slope == 0.0:
            return 0.0
        return (value - offset) / slope

    def _bin_trans(self, index: int, slope: float, bins: int) -> int:
        return index if slope > 0 else bins - index - 1

    def lowBound(self) -> float:
        slope, offset = self._factors()
        edge = self._input.lowBound() if slope > 0 else self._input.highBound()
        return self._trans(edge, slope, offset)

    def highBound(self) -> float:
        slope, offset = self._factors()
        edge = self._input.highBound() if slope > 0 else self._input.lowBound()
        return self._trans(edge, slope, offset)

    def numBins(self) -> int:
        return int(self._input.numBins())

    def numBoundaries(self) -> int:
        return int(self._input.numBoundaries())

    def isUniform(self) -> bool:
        return False

    def binWidth(self, index: int) -> float:
        slope, _ = self._factors()
        return slope * float(self._input.binWidth(self._bin_trans(index, slope, self.numBins())))

    def averageBinWidth(self) -> float:
        slope, _ = self._factors()
        return slope * float(self._input.averageBinWidth())

    def binLow(self, index: int) -> float:
        slope, offset = self._factors()
        chosen = self._bin_trans(index, slope, self.numBins())
        edge = self._input.binLow(chosen) if slope > 0 else self._input.binHigh(chosen)
        return self._trans(edge, slope, offset)

    def binHigh(self, index: int) -> float:
        slope, offset = self._factors()
        chosen = self._bin_trans(index, slope, self.numBins())
        edge = self._input.binHigh(chosen) if slope > 0 else self._input.binLow(chosen)
        return self._trans(edge, slope, offset)

    def binCenter(self, index: int) -> float:
        slope, offset = self._factors()
        return self._trans(
            self._input.binCenter(self._bin_trans(index, slope, self.numBins())), slope, offset
        )

    def array(self) -> Any:
        slope, offset = self._factors()
        edges = np.asarray(self._input.array(), dtype=np.float64) * slope + offset
        if slope < 0:
            edges = edges[::-1]
        return edges.copy()

    def binNumbers(self, x: Any) -> Any:
        slope, offset = self._factors()
        values = np.asarray(x, dtype=np.float64)
        if slope == 0.0:
            return np.zeros(values.shape, dtype=np.int64)
        return np.asarray(self._input.binNumbers((values - offset) / slope), dtype=np.int64)

    def binNumber(self, x: float) -> int:
        slope, offset = self._factors()
        if slope == 0.0:
            return 0
        return int(self._input.binNumber((float(x) - offset) / slope))

    def setRange(self, low: float, high: float) -> None:
        slope, offset = self._factors()
        if slope == 0.0:
            return
        first, second = self._inv_trans(low, slope, offset), self._inv_trans(high, slope, offset)
        if slope > 0:
            self._input.setRange(first, second)
        else:
            self._input.setRange(second, first)

    def clone(self, name: Any = None) -> Any:
        made = _LinearBinning(self._input.clone(name), self._owner)
        if name is not None:
            made._name = str(name)
        return made


class RooLinearVar(RooAbsRealLValue):
    """``RooLinearVar``: an lvalue that is ``slope * variable + offset``.

    Setting its value inverts that relation into the underlying lvalue, and its
    binning is the underlying binning transformed by the current slope and offset.
    """

    def __init__(
        self,
        name: Any = "",
        title: Any = "",
        variable: Any = None,
        slope: Any = None,
        offset: Any = None,
        unit: str = "",
    ) -> None:
        super().__init__(name, title, unit)
        if variable is None:
            return
        self._var = self._proxy("var", variable)
        self._slope = self._proxy("slope", _as_real(1.0 if slope is None else slope))
        self._offset = self._proxy("offset", _as_real(0.0 if offset is None else offset))

    def isFundamental(self) -> bool:
        return False

    def isDerived(self) -> bool:
        return True

    def compute(self, ctx: Context) -> Any:
        if getattr(self, "_var", None) is None:
            return 0.0
        return self._slope.compute(ctx) * self._var.compute(ctx) + self._offset.compute(ctx)

    def getVal(self, nset: Any = None) -> float:
        return value_of(self.compute({}))

    def setVal(self, value: float) -> None:
        if getattr(self, "_var", None) is None:
            return
        slope, offset = float(self._slope.getVal()), float(self._offset.getVal())
        if slope == 0.0:
            log(
                self,
                ERROR,
                "Eval",
                f"RooLinearVar::setVal({self._name}): ERROR: slope is zero, cannot invert relation",
            )
            return
        self._touched += 1
        self._var.setVal((float(value) - offset) / slope)

    def setConstant(self, value: bool = True) -> None:
        self.setAttribute("Constant", bool(value))

    def getBinning(
        self,
        name: Any = None,
        verbose: bool = True,
        createOnTheFly: bool = False,
        shared: bool = True,
    ) -> Any:
        if getattr(self, "_var", None) is None:
            return self._binning
        input_binning = self._var.getBinning(str(name) if name else None, verbose,
                                             createOnTheFly, shared)
        return _LinearBinning(input_binning, self)

    def hasBinning(self, name: str) -> bool:
        return getattr(self, "_var", None) is not None and self._var.hasBinning(str(name))

    def getBinningNames(self) -> list[str]:
        if getattr(self, "_var", None) is None:
            return [""]
        return list(self._var.getBinningNames())

    def jacobian(self) -> float:
        return float(self._slope.getVal()) if getattr(self, "_slope", None) is not None else 1.0

    def isJacobianOK(self, depList: Any = None) -> bool:
        return self.jacobian() != 0.0

    def printValue(self) -> str:
        return g(self.getVal())


def _as_real(value: Any) -> Any:
    """A coefficient argument: a RooAbsReal as it is, or a number made a constant."""
    return value if hasattr(value, "getVal") else real_constant(float(value))


def _middle(low: float, high: float) -> float:
    """Where a variable made from a range starts: its middle, or its one finite end."""
    if is_infinite(low):
        return 0.0 if is_infinite(high) else high
    return low if is_infinite(high) else 0.5 * (low + high)


class RooConstVar(RooAbsReal):
    """A constant: a value that never changes, named after it if made without a name."""

    def __init__(self, name: Any = "", title: Any = "", value: float = 0.0) -> None:
        super().__init__(name, title)
        self._val = float(value)
        self.setAttribute("Constant", True)

    def isFundamental(self) -> bool:
        return True

    def isDerived(self) -> bool:
        return False

    def isConstant(self) -> bool:
        return True

    def compute(self, ctx: Context) -> Any:
        return self._val

    def getVal(self, nset: Any = None) -> float:
        return self._val

    def printValue(self) -> str:
        return g(self._val)

    def copy_value_from(self, other: Any) -> None:
        """A constant keeps its value."""


def real_constant(value: float) -> RooConstVar:
    """``RooRealConstant::value``: a constant named after its value, marked as that factory's."""
    made = RooConstVar(g(float(value)), g(float(value)), float(value))
    made.setAttribute("RooRealConstant_Factory_Object", True)
    return made
