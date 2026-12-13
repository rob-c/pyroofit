"""RooFit's binnings: how a variable is cut into bins, and a named range's two ends.

A variable has a default binning - 100 uniform bins over its range - and
may have others by name: a range ``"signal"`` is a binning with only its two
ends, and ``setBins(50, "cache")`` a second uniform binning. All are
:class:`RooBinning`\\ s here, a list of boundaries, with
:class:`RooUniformBinning` and :class:`RooRangeBinning` as ROOT's ways of
making one.

A uniform binning's edges and centres are ``xlo + i w`` and ``xlo + (i + 0.5) w``, and all
its bins are of one width ``w``: not the differences and the means of the edges, which are
not quite equal. Binned data are made at those centres with those widths, so a fit of them
sees the difference; and the sums are rounded as the machine's compiler rounds them.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from pymaths import contraction

__all__ = ["RooAbsBinning", "RooBinning", "RooRangeBinning", "RooUniformBinning"]


@lru_cache(maxsize=256)
def _kept_edges(low: float, high: float, bins: int) -> np.ndarray[Any, Any]:
    """:func:`_uniform_edges`, kept for the next time: a binned density asks for the same few
    axes' at every one of its evaluations."""
    edges = _uniform_edges(low, high, bins)
    edges.flags.writeable = False
    return edges


def _uniform_edges(low: float, high: float, bins: int) -> np.ndarray[Any, Any]:
    """``RooUniformBinning::array``, its last edge the range's end and no other number: what is
    at the end is then in the last bin."""
    edges = np.asarray(contraction.fmuladd(np.arange(bins + 1.0), (high - low) / bins, low))
    edges[-1] = high
    return edges


class RooAbsBinning:
    """Boundaries, in order: ``numBins()`` bins between ``lowBound()`` and ``highBound()``."""

    def __init__(self, low: float = -math.inf, high: float = math.inf, name: str = "") -> None:
        self._name = str(name)
        self._low = float(low)
        self._high = float(high)
        self._bins = 1
        self._uniform = True
        self._edges: list[float] = []

    def GetName(self) -> str:
        return self._name

    def SetName(self, name: str) -> None:
        self._name = str(name)

    def lowBound(self) -> float:
        return self._low

    def highBound(self) -> float:
        return self._high

    def setRange(self, low: float, high: float) -> None:
        self._low, self._high = float(low), float(high)
        if not self._uniform:
            self._edges = [e for e in self._edges if self._low <= e <= self._high]

    def setMin(self, low: float) -> None:
        self.setRange(low, self._high)

    def setMax(self, high: float) -> None:
        self.setRange(self._low, high)

    def numBins(self) -> int:
        return self._bins if self._uniform else max(len(self.array()) - 1, 0)

    def numBoundaries(self) -> int:
        return self.numBins() + 1

    def isUniform(self) -> bool:
        return self._uniform

    def array(self) -> np.ndarray[Any, Any]:
        """Every boundary, from the lowest to the highest."""
        if self._uniform:
            return _kept_edges(self._low, self._high, self._bins).copy()
        inside = sorted({self._low, self._high, *self._edges})
        return np.asarray(inside, dtype=np.float64)

    def binLow(self, index: int) -> float:
        return float(self.array()[index])

    def binHigh(self, index: int) -> float:
        return float(self.array()[index + 1])

    def binCenter(self, index: int) -> float:
        edges = self.array()
        return float(0.5 * (edges[index] + edges[index + 1]))

    def centres(self) -> np.ndarray[Any, Any]:
        """Every bin's centre, each worked out as :meth:`binCenter` works out one."""
        edges = self.array()
        return np.asarray(0.5 * (edges[1:] + edges[:-1]))

    def binWidth(self, index: int) -> float:
        edges = self.array()
        return float(edges[index + 1] - edges[index])

    def widths(self) -> np.ndarray[Any, Any]:
        """Every bin's width."""
        return np.diff(self.array())

    def averageBinWidth(self) -> float:
        return (self._high - self._low) / self.numBins()

    def binNumber(self, x: float) -> int:
        return int(self.binNumbers(x))

    def binNumbers(self, x: Any) -> Any:
        """The bin of each value, the first or the last for one outside the range.

        RooFit finds it among boundaries of any spacing by looking, and among evenly spaced ones
        by arithmetic, which can round a value on a boundary into the bin on its other side. A
        class with boundaries of its own, whatever it says of them, has them looked at.
        """
        values = np.asarray(x, dtype=np.float64)
        if self.isUniform() and type(self).array in (RooAbsBinning.array, RooParamBinning.array):
            low, high = float(self.lowBound()), float(self.highBound())
            with np.errstate(divide="ignore", invalid="ignore"):
                found = np.trunc((values - low) * np.divide(1.0, (high - low) / self._bins))
            found = np.where(values >= high, self._bins - 1.0, np.nan_to_num(found))
        else:
            found = np.searchsorted(self.array(), values, side="right") - 1
        return np.clip(found, 0, self.numBins() - 1).astype(np.int64)

    def clone(self, name: Any = None) -> Any:
        import copy

        made = copy.deepcopy(self)
        if name is not None:
            made._name = str(name)
        return made

    def isParameterized(self) -> bool:
        return False

    def servers(self) -> list[Any]:
        """The functions its ends are - none, for fixed ends."""
        return []


class RooUniformBinning(RooAbsBinning):
    """``n`` equal bins from ``low`` to ``high``."""

    def __init__(
        self, low: float = 0.0, high: float = 1.0, nbins: int = 100, name: str = ""
    ) -> None:
        super().__init__(low, high, name)
        self._bins = int(nbins)

    def setBins(self, nbins: int) -> None:
        self._bins = int(nbins)

    def binCenter(self, index: int) -> float:
        """``xlo + (i + 0.5) w``, as ``RooUniformBinning`` works it out - not the edges' mean."""
        low = float(self.lowBound())
        return contraction.fmuladd(index + 0.5, self.binWidth(index), low)

    def binWidth(self, index: int) -> float:
        return float((self.highBound() - self.lowBound()) / self._bins)

    def centres(self) -> np.ndarray[Any, Any]:
        low = float(self.lowBound())
        return np.asarray(contraction.fmuladd(np.arange(self._bins) + 0.5, self.binWidth(0), low))

    def widths(self) -> np.ndarray[Any, Any]:
        return np.full(self._bins, self.binWidth(0))


class RooRangeBinning(RooUniformBinning):
    """A named range: one bin, its two ends."""

    def __init__(self, low: float = -math.inf, high: float = math.inf, name: str = "") -> None:
        super().__init__(low, high, 1, name)

    def isUniform(self) -> bool:
        """A range is no uniform binning to RooFit, for all that one bin is."""
        return False


def _boundaries(numbers: list[Any]) -> list[float]:
    """The boundaries ``RooBinning(nbins, boundaries)`` is given, or the two ends - the whole
    line's, for want of them."""
    if len(numbers) == 2 and hasattr(numbers[1], "__getitem__"):
        return [float(numbers[1][i]) for i in range(int(numbers[0]) + 1)]
    return (numbers + [-math.inf, math.inf][len(numbers) :])[:2]


class RooBinning(RooAbsBinning):
    """Boundaries of any spacing, added one at a time or a uniform run at a time."""

    #: Ownership of the end boundaries in a native file, retained during file-to-file copies.
    _streamed_bounds: tuple[bool, bool]

    def __init__(self, *args: Any) -> None:
        name = str(args[-1]) if args and isinstance(args[-1], str) else ""
        numbers = [a for a in args if not isinstance(a, str)]
        if len(numbers) == 3:  # RooBinning(nbins, xlo, xhi)
            super().__init__(numbers[1], numbers[2], name)
            self._uniform = False
            self.addUniform(*numbers)
            return
        given = _boundaries(numbers)
        low, high = given[:: len(given) - 1]
        super().__init__(low, high, name)
        self._uniform = False
        for edge in given[-2:0:-1]:
            self.addBoundary(edge)

    def addBoundary(self, boundary: float) -> bool:
        self._edges.append(float(boundary))
        return True

    def addBoundaryPair(self, boundary: float, mirrorPoint: float = 0.0) -> None:
        self.addBoundary(boundary)
        self.addBoundary(2 * mirrorPoint - boundary)

    def addUniform(self, nbins: int, low: float, high: float) -> None:
        """``nbins`` equal bins' boundaries, each the mean of the ends weighed by its distances."""
        count = int(nbins)
        for i in range(count + 1):
            end = i / count * float(high)
            self.addBoundary(contraction.fmuladd((count - i) / count, float(low), end))

    def removeBoundary(self, boundary: float) -> bool:
        """ROOT's answer, the other way round from what one expects: ``False`` if it was there."""
        before = len(self._edges)
        self._edges = [e for e in self._edges if e != boundary]
        return len(self._edges) == before


#: The values being evaluated - a dataset's columns, say - that a parameterised
#: range reads its ends from, innermost last: ``RooParamBinning`` in an event loop.
EVALUATING: list[Any] = []


class evaluating:
    """``with evaluating(ctx):``: parameterised ranges read their ends from ``ctx`` meanwhile."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx

    def __enter__(self) -> None:
        EVALUATING.append(self.ctx)

    def __exit__(self, *exc: Any) -> None:
        EVALUATING.pop()


def _end(function: Any) -> Any:
    """An end's value: from the values being evaluated if they have it - a column, perhaps.

    An end that is a function of variables being evaluated - ``0.1*x`` while
    an integral runs over ``x`` - is computed from their values there.
    """
    if EVALUATING:
        ctx = EVALUATING[-1]
        if function.GetName() in ctx or not function.dependents().isdisjoint(ctx):
            return function.compute(ctx)
    return function.getVal()


class RooParamBinning(RooUniformBinning):
    """``setRange(tmin, tmax)`` with functions as its ends: a range that moves with them.

    The ends are read whenever asked for, so a range whose low end is a
    variable of the data is a different range for every event.
    """

    def __init__(self, low: Any, high: Any, nbins: int = 100, name: str = "") -> None:
        super().__init__(0.0, 1.0, nbins, name)
        self.xlo, self.xhi = low, high

    def lowBound(self) -> Any:
        return _end(self.xlo)

    def highBound(self) -> Any:
        return _end(self.xhi)

    def setRange(self, low: float, high: float) -> None:
        raise ValueError(
            "RooParamBinning::setRange: a range whose ends are functions cannot be moved: "
            "set the functions instead."
        )

    def array(self) -> np.ndarray[Any, Any]:
        return _kept_edges(float(self.lowBound()), float(self.highBound()), self._bins).copy()

    def clone(self, name: Any = None) -> Any:
        return RooParamBinning(
            self.xlo, self.xhi, self._bins, self._name if name is None else str(name)
        )

    def isParameterized(self) -> bool:
        return True

    def servers(self) -> list[Any]:
        return [self.xlo, self.xhi]
