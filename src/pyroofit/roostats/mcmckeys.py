"""A Markov chain's shortest interval from a smooth density of its points, not a histogram.

``MCMCInterval::SetUseKeys`` estimates the posterior by kernels (``RooNDKeysPdf``, its widths
adapted) and looks for the height above which the density holds the confidence level: it
doubles or halves a first guess - the average density - until two heights bracket the level,
and then bisects. Each try is an integral of the density times a step at that height
(:class:`Heaviside`), made anew and said as RooFit says it. The interval's ends are read off a
grid of the product, in one parameter a hundred points to each unit of it.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgSet
from pyroofit.functions import RooProduct
from pyroofit.integration import short_of_precision
from pyroofit.messages import ERROR, INFO, WARNING, log
from pyroofit.pdfs.ndkeys import RooNDKeysPdf
from pyroofit.printing import g
from pyroofit.real import Context, RooAbsReal
from pyroofit.variables import RooRealVar

__all__ = ["ChainDensity", "Heaviside"]

#: What is said of the burn-in when a chain has no point after it.
CHECK = (
    "check that the number of burn in steps < number of total steps in the Markov chain.  Returning"
)


class Heaviside(RooAbsReal):
    """``RooStats::Heaviside``: one where a function is at least ``c``, and zero elsewhere."""

    def __init__(self, name: Any, title: Any, x: Any, c: Any) -> None:
        super().__init__(name, title)
        self.x = self._proxy("x", x)
        self.c = self._proxy("c", c)

    def compute(self, ctx: Context) -> Any:
        return self.value(ctx)

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The step for the function's value over ``nset``: a density is normalised first."""
        return np.where(self.x.value(ctx, nset) >= self.c.value(ctx, nset), 1.0, 0.0)


class _Points:
    """A chain's points after its burn-in, as a density is estimated from a dataset."""

    def __init__(self, chain: Any, start: int) -> None:
        self._chain, self._start = chain, start

    def numEntries(self) -> int:
        return int(self._chain.Size() - self._start)

    def column(self, name: str) -> Any:
        return self._chain.values(name, self._start)

    def weights(self) -> Any:
        return self._chain.weights(self._start)


class ChainDensity:
    """The keys density of one interval's chain, the height its interval is above, and the
    interval's ends: each made when first asked for, and kept, as ``MCMCInterval`` keeps them."""

    def __init__(self, interval: Any) -> None:
        self._interval = interval
        self.cutoff, self.level, self.full = -1.0, 0.0, 0.0
        self.pdf: Any = None
        self.product: Any = None
        self._height: Any = None
        self._grid: Any = None

    # -- the density and its cut ------------------------------------------------------

    def make(self) -> Any:
        """``CreateKeysPdf``: the density, and its product with the step - or neither, and why."""
        chain, start = self._interval.GetChain(), self._interval.GetNumBurnInSteps()
        if start >= chain.Size():
            log(None, ERROR, "InputArguments", "MCMCInterval::CreateKeysPdf: creation of Keys "
                "PDF failed: Number of burn-in steps (num steps to ignore) >= number of steps in "
                "Markov chain.")  # fmt: skip
            self.pdf = self.product = None
            return None
        points: Any = _Points(chain, start)
        self.pdf = RooNDKeysPdf("keysPDF", "Keys PDF", self._interval.GetAxes(), points, "a")
        self._height = RooRealVar("cutoff", "cutoff", 0)
        step = Heaviside("heaviside", "Heaviside", self.pdf, self._height)
        self.product = RooProduct("product", "Keys PDF & Heaviside Product", [self.pdf, step])
        return self.pdf

    def _integral(self, height: float) -> float:
        """The part of the density where it is at least ``height``."""
        over = self._interval.GetParameters()
        self._height.setVal(height)
        return float(self.product.createIntegral(over, RooCmdArg("NormSet", over)).getVal(over))

    def _holds(self, height: float) -> float:
        """``CalcConfLevel``: the level an interval above ``height`` has."""
        with short_of_precision():  # the integral goes only when its value has been said
            level = self._integral(height) / self.full
            log(None, INFO, "Eval", f"cutoff = {g(height)}, conf = {g(level)}")
        self.cutoff, self.level = height, level
        return level

    def _accepted(self, level: float) -> bool:
        return bool(abs(level - self._interval.ConfidenceLevel()) < self._interval.epsilon)

    def determine(self) -> None:
        """``DetermineByKeys``: the height above which the density holds the level asked for."""
        if self.pdf is None and self.make() is None:
            self.cutoff, self.level, self.full = -1.0, 0.0, 0.0
            return
        with short_of_precision():
            self.full = self._integral(0.0)
        if self.full < 0.98:
            log(None, WARNING, "Eval", f"Warning: Integral of Keys PDF came out to {g(self.full)} "
                "instead of expected value 1.  Will continue using this factor to normalize "
                "further integrals of this PDF.")  # fmt: skip
        volume = 1.0
        for one in self._interval.GetParameters():
            volume *= one.getMax() - one.getMin()
        bracket = self._bracket(self.full / volume)
        if bracket is not None:
            self._bisect(*bracket)

    def _bracket(self, first: float) -> tuple[float, float] | None:
        """Two heights, one twice the other, with the level between them - or nothing, when a
        height on the way there has it."""
        wanted = self._interval.ConfidenceLevel()
        level = self._holds(first)
        factor = 2.0 if level > wanted else 0.5
        height = first
        while not self._accepted(level):
            height *= factor
            level = self._holds(height)
            if not self._accepted(level) and (level > wanted) != (factor > 1.0):
                return (height / 2.0, height) if factor > 1.0 else (height, height * 2.0)
        return None

    def _bisect(self, low: float, high: float) -> None:
        log(None, INFO, "Eval", f"range set: [{g(low)}, {g(high)}]")
        height = (high + low) / 2.0
        level = self._holds(height)
        while not self._accepted(level) and not self._narrow(high, low):
            if level > self._interval.ConfidenceLevel():
                low = height
            else:
                high = height
            height = (high + low) / 2.0
            log(None, INFO, "Eval", f"cutoff range: [{g(low)}, {g(high)}]")
            level = self._holds(height)

    def _narrow(self, high: float, low: float) -> bool:
        """``WithinDeltaFraction``: whether the two are as good as one, where the integral is too
        coarse to have the level at any height."""
        return bool(abs(high - low) < abs(self._interval.delta * (high + low) / 2))

    # -- what is read off it ------------------------------------------------------------

    def _on_grid(self) -> Any:
        """``CreateKeysDataHist``: the parameters at their bins' centres, and the product there.

        One parameter's bins, if they are even, are as narrow as the error the level may have;
        two parameters' are their own.
        """
        if self._grid is None:
            if self.product is None:
                self.determine()
            if self.product is None:
                return None
            self._grid = self._evaluated()
        return self._grid

    def _evaluated(self) -> tuple[dict[str, Any], Any]:
        params = list(self._interval.GetParameters())
        centres = [self._centres(one, len(params)) for one in params]
        points = np.array(list(itertools.product(*centres)), dtype=np.float64)
        at = {one.GetName(): points[:, i] for i, one in enumerate(params)}
        return at, np.asarray(self.product.value(dict(at), frozenset(at)))

    def _centres(self, param: Any, dimension: int) -> list[float]:
        binning = param.getBinning()
        if dimension == 1 and binning.isUniform():
            from pyroofit.binning import RooUniformBinning

            low, high = param.getMin(), param.getMax()
            binning = RooUniformBinning(low, high, int((high - low) / self._interval.epsilon))
        return [binning.binCenter(i) for i in range(binning.numBins())]

    def highest(self) -> float:
        """``GetKeysMax``: the density's highest value on the grid."""
        if self.cutoff < 0:
            self.determine()
        grid = self._on_grid()
        if grid is None:
            log(None, ERROR, "Eval", "in MCMCInterval::KeysMax(): couldn't find Keys max value, "
                f"{CHECK} 0")  # fmt: skip
            return 0.0
        return max(0.0, float(np.max(grid[1])))

    def limit(self, param: Any, upper: bool) -> float:
        """``LowerLimitByKeys`` and ``UpperLimitByKeys``: the parameter's farthest value on the
        grid where the density is at least the cutoff."""
        if self.cutoff < 0:
            self.determine()
        grid = self._on_grid()
        side, end = ("Upper", "getMax") if upper else ("Lower", "getMin")
        edge = float(getattr(param, end)())
        if self.cutoff < 0 or grid is None:
            log(None, ERROR, "Eval", f"in MCMCInterval::{side}LimitByKeys(): couldn't find "
                f"{side.lower()} limit, {CHECK} param.{end}()")  # fmt: skip
            return edge
        at, values = grid
        if param.GetName() not in at:
            return edge
        inside = at[param.GetName()][values >= self.cutoff]
        if upper:
            return float(np.max(inside, initial=param.getMin()))
        return float(np.min(inside, initial=param.getMax()))

    def relative_cutoff(self) -> float:
        """``GetKeysPdfCutoff``: the cutoff in the units of the density itself: minus infinity,
        ``-1 / 0``, where there is none."""
        if self.cutoff < 0:
            self.determine()
        return self.cutoff / self.full if self.full else -math.inf

    def contains(self, point: RooArgSet) -> bool:
        """Whether the density at a point is the cutoff's height or more."""
        if self.pdf is None:
            return False
        params = self._interval.GetParameters()
        for one in params:
            one.setVal(point.getRealValue(one.GetName(), one.getVal()))
        return bool(self.pdf.getVal(params) >= self.cutoff)
