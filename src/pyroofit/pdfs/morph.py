"""``RooIntegralMorph``: the density between two densities, as a parameter moves from 0 to 1.

ROOT morphs by A. Read's linear interpolation of distributions: where the two
cumulative distributions reach the same ``y`` - at ``x1`` in the first and ``x2``
in the second - the morphed one reaches it at ``alpha x1 + (1 - alpha) x2``,
which is what makes a morph of a peak's position look like the peak moving
rather than two peaks fading past each other. ``alpha`` at 1 is the first
density and at 0 the second.

The shape is worked out in the bins of the observable's "cache" binning, step
for step as ``RooIntegralMorph::MorphCacheElem::calculate`` does, and kept as a
histogram of densities (:mod:`.cached`); with ``setCacheAlpha`` the histogram has
``alpha``'s "cache" bins too, so that a fit moves between shapes already made.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..binning import RooRangeBinning
from ..messages import ERROR, PROGRESS, WARNING, log
from ..pdf import RooAbsPdf, normalized
from ..real import Context
from .cached import CacheHistogram, Caches, RooAbsCachedPdf

__all__ = ["MorphCache", "RooIntegralMorph", "brent_decker"]

#: How closely a cumulative distribution is inverted: ``RooBrentRootFinder::setTol``.
TOLERANCE = 1e-12
#: The least fraction of either distribution the range is looked for at.
LEAST = 1e-7
#: ``RooBrentRootFinder::MaxIterations``.
MOST_STEPS = 512


def _same_side(fb: float, fc: float) -> bool:
    return (fb < 0 and fc < 0) or (fb > 0 and fc > 0)


class _Bracket:
    """The interval a root is in: the best guess ``b``, the one before it and the other side."""

    def __init__(self, a: float, b: float, fa: float, fb: float) -> None:
        self.a, self.b, self.c = a, b, 0.0
        self.fa, self.fb, self.fc = fa, fb, fb
        self.d = self.e = 0.0

    def order(self) -> None:
        """Put the ends either side of the root again, and the better of them in ``b``."""
        if _same_side(self.fb, self.fc):
            self.c, self.fc = self.a, self.fa
            self.d = self.e = self.b - self.a
        if abs(self.fc) < abs(self.fb):
            self.a, self.b, self.c = self.b, self.c, self.b
            self.fa, self.fb, self.fc = self.fb, self.fc, self.fb

    def _choose(self, m: float, tol: float) -> None:
        """The next step: the secant's, if it is inside the interval and shrinking, or half."""
        if abs(self.e) >= tol and abs(self.fa) > abs(self.fb):
            s = self.fb / self.fa
            p, q = 2 * m * s, 1 - s
            p, q = (p, -q) if p > 0 else (-p, q)
            if 2 * p < min(3 * m * q - abs(tol * q), abs(self.e * q)):
                self.e, self.d = self.d, p / q
                return
        self.d = self.e = m

    def step(self, m: float, tol: float) -> float:
        """Move to the next guess, which is returned."""
        self._choose(m, tol)
        self.a, self.fa = self.b, self.fb
        self.b += self.d if abs(self.d) > tol else math.copysign(tol, m)
        return self.b


def brent_decker(function: Any, low: float, high: float, value: float) -> float | None:
    """``RooBrentRootFinder::findRoot``: where ``function`` is ``value``, if the ends surround it.

    ROOT's loop as it runs: its ``ac_equal`` is set on the first step and never
    cleared, so the inverse quadratic interpolation it has is never reached and
    every step is the secant's or a bisection.
    """
    fa, fb = function(low) - value, function(high) - value
    if fb * fa > 0:
        return None
    at = _Bracket(low, high, fa, fb)
    for _ in range(MOST_STEPS + 1):
        at.order()
        tol = 0.5 * TOLERANCE * abs(at.b)
        m = 0.5 * (at.c - at.b)
        if at.fb == 0 or abs(m) <= tol:
            return at.b
        at.fb = function(at.step(m, tol)) - value
    log(None, ERROR, "Eval", "RooBrentRootFinder::findRoot: maximum iterations exceeded.")
    return None


def _plain(pdf: Any) -> bool:
    """Whether a density's value and fractions are its formula's, over one integral."""
    mine = type(pdf)
    return mine.value is RooAbsPdf.value and mine.fraction is RooAbsPdf.fraction


class _Shape:
    """One end of the morph: its density, normalised in ``x``, and its distribution."""

    def __init__(self, pdf: Any, x: Any, ctx: Context) -> None:
        self.pdf, self.x, self.ctx = pdf, x, dict(ctx)
        self.over = frozenset([x.GetName()])
        self.low, self.high = float(x.getMin("cache")), float(x.getMax("cache"))
        self.start = float(x.getMin())
        self.cut = RooRangeBinning(self.start, self.start, "_cdf_")
        #: The integral a density divides by, kept - unless it has a way of its own to do so -
        #: since a shape asks for tens of thousands of fractions of it.
        self.whole = float(pdf.norm(self.ctx, self.over)) if _plain(pdf) else None

    def density(self, at: float) -> float:
        self.ctx[self.x.GetName()] = at
        if self.whole is None:
            return float(self.pdf.value(self.ctx, self.over))
        return float(normalized(self.pdf.compute(self.ctx), self.whole))

    def below(self, at: float) -> float:
        """``createCdf``: the fraction of the density from the lower end up to ``at``."""
        self.cut.setRange(self.start, at)
        self.x._shared["_cdf_"] = self.cut  # the other shape's was there
        if self.whole is None:
            return float(self.pdf.fraction(self.over, self.ctx, self.over, "_cdf_"))
        return float(self.pdf.integrate(self.over, self.ctx, "_cdf_")) / self.whole

    def reaches(self, y: float, low: float | None = None) -> float | None:
        """Where the distribution is ``y``, looked for from ``low`` up."""
        return brent_decker(self.below, self.low if low is None else low, self.high, y)

    def forget(self) -> None:
        self.x._shared.pop("_cdf_", None)


class _Morphed:
    """``MorphCacheElem::calculate``: the morph at one ``alpha``, bin by bin of the observable."""

    def __init__(self, owner: Any, shapes: tuple[_Shape, _Shape], alpha: float, count: int) -> None:
        self.owner, self.shapes, self.alpha, self.count = owner, shapes, alpha, count
        self.low, self.high = shapes[0].low, shapes[0].high
        self.width = (self.high - self.low) / count
        #: The cumulative distribution in each bin - less than nought where not known - and the
        #: point it is known at.
        self.y = [-1.0] * count + [0.0]
        self.at = [0.0] * (count + 1)

    def _mixed(self, x1: float, x2: float) -> float:
        return self.alpha * x1 + (1 - self.alpha) * x2

    def _reached(self, y: float) -> float | None:
        """``calcX``: where the morphed distribution is ``y``."""
        if y < 0 or y > 1:
            log(self.owner, WARNING, "Eval", "RooIntegralMorph::MorphCacheElem::calcX() WARNING: "
                f"requested root finding for unphysical CDF value {y:g}")  # fmt: skip
        ends = [shape.reaches(y) for shape in self.shapes]
        return None if ends[0] is None or ends[1] is None else self._mixed(ends[0], ends[1])

    def _bin(self, x: float) -> int:
        return int(self.count * (x - self.low) / (self.high - self.low))

    def _centre(self, index: int) -> float:
        return self.low + (index + 0.5) * self.width

    def _keep(self, index: int, y: float, x: float) -> None:
        self.y[index], self.at[index] = y, x

    def _end(self, start: float, rising: bool) -> int:
        """``findRange``: the bin of the furthest fraction - from a tenth out, by a factor of the
        root of ten at a time - whose point still moves by a ten-thousandth of the range."""
        off, last, index = 0.1, start, 0
        while True:
            y = 1 - off if rising else off
            x = self._reached(y)
            if x is None or abs(x - last) / (self.high - self.low) < 0.0001:
                break
            last, index = x, self._bin(x)
            self._keep(index, y, x)
            off /= math.sqrt(10.0)
            if off < LEAST:
                break
        return index

    def _fill_gap(self, low: int, high: int, split: float = 0.5) -> None:
        """``fillGap``: the bins between two known, from the point half-way up between them -
        a straight line if that is close to half-way along too, or else each half again."""
        y = self.y[low] * split + self.y[high] * (1 - split)
        x = self._reached(y)
        if x is None:
            log(self.owner, WARNING, "Eval", "RooIntegralMorph::MorphCacheElem::fillGap("
                f"{self.owner.GetName()}) unable to calculate midpoint in gap [{low},{high}], "
                "resorting to interpolation")  # fmt: skip
            self._line(low, high)
            return
        index = self._bin(x)
        off = (x - self.at[low]) / (self.at[high] - self.at[low]) - 0.5
        self._keep(index, y, x)
        if abs(off) < 0.01 or abs(off * (high - low)) < 0.1 or y < LEAST:
            self._each_side(self._line, low, index, high)
        elif index == low:  # on an end's bin: split elsewhere, and again
            self._again(low, high, split + 0.5 * (1 - split), split < 0.95)
        elif index == high:
            self._again(low, high, split / 2, split > 0.05)
        else:
            self._each_side(self._fill_gap, low, index, high)

    def _again(self, low: int, high: int, split: float, hopeful: bool) -> None:
        if hopeful:
            self._fill_gap(low, high, split)
        else:
            self._line(low, high)

    @staticmethod
    def _each_side(fill: Any, low: int, index: int, high: int) -> None:
        if index - low > 1:
            fill(low, index)
        if high - index > 1:
            fill(index, high)

    def _line(self, low: int, high: int) -> None:
        """``interpolateGap``: the bins between at their centres, along a straight line."""
        slope = (self.y[high] - self.y[low]) / ((self.at[high] - self.at[low]) / self.width)
        off = self._centre(low) - self.at[low]
        for index in range(low + 1, high):
            self._keep(index, self.y[low] + (off + (index - low)) * slope, self._centre(index))

    def _fill_gaps(self, first: int, last: int) -> None:
        low = first + 1
        while True:
            high = low + 1
            while high < last and self.y[high] < 0:
                high += 1
            self._fill_gap(low - 1, high)
            if high >= last - 1:
                return
            low = high + 1

    def _centred(self, first: int, last: int) -> None:
        """Each bin's fraction moved to its centre, by the slope between its neighbours."""
        for index in range(first + 1, last - 1):
            off = self._centre(index) - self.at[index]
            if abs(off / self.width) > 1e-3:
                rise = self.y[index + 1] - self.y[index - 1]
                self.y[index] += rise / (self.at[index + 1] - self.at[index - 1]) * off

    def _densities(self, first: int, last: int) -> np.ndarray[Any, Any]:
        """The morphed density in each bin known, each point looked for from the one before."""
        one, two = self.shapes
        found = np.zeros(self.count)
        x1 = x2 = self.low
        for index in range(first, last):
            reached = one.reaches(self.y[index], x1), two.reaches(self.y[index], x2)
            x1 = x1 if reached[0] is None else reached[0]
            x2 = x2 if reached[1] is None else reached[1]
            f1, f2 = one.density(x1), two.density(x2)
            found[index] = f1 * f2 / (self.alpha * f2 + (1 - self.alpha) * f1)
        return found

    def shape(self) -> np.ndarray[Any, Any]:
        first, last = self._end(self.high, False), self._end(self.low, True)
        self.y[:first] = [-2.0] * first
        self.y[last + 1 : self.count] = [-2.0] * len(self.y[last + 1 : self.count])
        offset, delta = self.y[first], (self.y[last] - self.y[first]) / 10
        for index in range(10):
            y = offset + index * delta
            x = self._reached(y)
            if x is not None:
                self._keep(self._bin(x), y, x)
        self._fill_gaps(first, last)
        self._centred(first, last)
        found = self._densities(first, last)
        for one in self.shapes:
            one.forget()
        return found


class MorphCache(CacheHistogram):
    """The morphed density in the observable's bins - and ``alpha``'s, if those are kept."""

    unit = True

    def _filled(self, ctx: Context) -> np.ndarray[Any, Any]:
        owner = self.owner
        key = (tuple(ctx.items()), tuple((a.count, a.low, a.high) for a in self.axes))
        if owner.cacheAlpha():
            alphas = self.axes[0].centres(np.arange(self.axes[0].count)).tolist()
            log(owner, PROGRESS, "Eval", f"RooIntegralMorph::fillCacheObject({owner.GetName()}) "
                f"filling multi-dimensional cache{'.' * len(alphas)}")  # fmt: skip
        else:
            alphas = [float(ctx[owner.alpha.GetName()])]
        if owner.made is None or owner.made[0] != key:  # a copy's is the same: made once
            owner.made = (key, np.array([self._at(ctx, alpha) for alpha in alphas]))
        grid = owner.made[1]
        return grid if owner.cacheAlpha() else grid[0]

    def _at(self, ctx: Context, alpha: float) -> np.ndarray[Any, Any]:
        owner = self.owner
        first, second = (_Shape(pdf, owner.x, ctx) for pdf in (owner.pdf1, owner.pdf2))
        return _Morphed(owner, (first, second), alpha, self.axes[-1].count).shape()


class RooIntegralMorph(RooAbsCachedPdf):
    """``pdf1`` at ``alpha`` one, ``pdf2`` at nought, and between them in between."""

    joined = "MORPH"

    def __init__(
        self,
        name: Any,
        title: Any,
        pdf1: Any,
        pdf2: Any,
        x: Any,
        alpha: Any,
        cacheAlpha: bool = False,
    ) -> None:
        super().__init__(name, title)
        self.pdf1 = self._proxy("pdf1", pdf1)
        self.pdf2 = self._proxy("pdf2", pdf2)
        self.x = self._proxy("x", x)
        self.alpha = self._proxy("alpha", alpha)
        self._cache_alpha = bool(cacheAlpha)
        self._order = 2
        self._caches = Caches(self, [], "original")
        #: The last shapes made, and what they were made for.
        self.made: tuple[Any, np.ndarray[Any, Any]] | None = None

    def setCacheAlpha(self, flag: bool = True) -> None:
        """``setCacheAlpha``: keep the shape for every bin of ``alpha``, not its value's alone."""
        self._cache_alpha = bool(flag)
        self._caches.sterilize()

    def cacheAlpha(self) -> bool:
        return self._cache_alpha

    def actual_observables(self, nset: frozenset[str]) -> list[Any]:
        """``actualObservables``: the observable, whatever it is normalised over, scanned last."""
        return [self.alpha, self.x] if self._cache_alpha else [self.x]

    def make_cache(self, hist_obs: list[Any], nset: frozenset[str]) -> MorphCache:
        return MorphCache(self, hist_obs)

    def __repr__(self) -> str:
        return (
            f"<RooIntegralMorph {self.GetName()!r} of "
            f"{self.pdf1.GetName()}/{self.pdf2.GetName()}>"
        )
