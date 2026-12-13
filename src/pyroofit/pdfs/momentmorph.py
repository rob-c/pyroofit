"""``RooMomentMorphFuncND``: the function between functions given at the points of a grid.

Each input is moved and stretched in the observables until its mean and width are the ones
interpolated between the inputs' own, and the moved inputs are then added with the same
fractions: a peak travels from one grid point to the next rather than fading out at one while
another grows. The fractions are those of the corners of the grid cell the parameters are in
(``Linear``), or of a polynomial through every grid point (``NonLinear``).

What RooFit puts together out of ``RooLinearVar``, ``RooCustomizer`` and ``RooAddPdf`` is done
here by :class:`_Moved`, one input in stretched coordinates, which integrates over the stretched
range in closed form whenever the input can, as ``RooRealIntegral`` does through the Jacobian.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from pyroofit import errors as _errors

from ..binning import RooBinning
from ..collections import RooArgList, as_list
from ..customizer import RooCustomizer
from ..funcmoments import make_moment
from ..functions import RooFormulaVar
from ..numintconfig import bin_integrated
from ..real import Context, RooAbsReal
from ..variables import RooRealVar

__all__ = ["RooMomentMorphFuncND"]

Point = tuple[float, ...]


def _product(lists: Sequence[Iterable[Any]]) -> list[tuple[Any, ...]]:
    """``RooFit::Detail::cartesianProduct``: every combination, the first list running fastest."""
    return [tuple(reversed(one)) for one in itertools.product(*reversed(list(lists)))]


def _terms(point: Point, origin: Point) -> list[float]:
    """1, each distance from ``origin``, each product of two of them, and so on up to all."""
    found = [1.0]
    for count in range(1, len(point) + 1):
        for chosen in itertools.combinations(range(len(point)), count):
            term = point[chosen[0]] - origin[chosen[0]]
            for index in chosen[1:]:
                term *= point[index] - origin[index]
            found.append(term)
    return found


class Grid:
    """``RooMomentMorphFuncND::Grid2``: the inputs, each at a point of one binning per parameter."""

    def __init__(self, *binnings: Any) -> None:
        self.binnings: list[Any] = []
        for one in binnings:
            for binning in as_list(one) if isinstance(one, (list, tuple)) else [one]:
                self.addBinning(binning)
        self.pdfs: list[Any] = []
        self.points: list[Point] = []

    def addBinning(self, binning: Any) -> None:
        self.binnings.append(binning)

    def addPdf(self, pdf: Any, *bins: Any) -> None:
        """``pdf`` is the function at these boundaries, one of each binning."""
        where = list(bins[0]) if len(bins) == 1 and not isinstance(bins[0], int) else list(bins)
        self.pdfs.append(pdf)
        self.points.append(
            tuple(
                float(binning.array()[int(index)])
                for binning, index in zip(self.binnings, where, strict=False)
            )
        )

    def corners(self, at: Point) -> list[Point]:
        """The corners of the cell ``at`` is in, the first parameter's ends running fastest."""
        ends = []
        for binning, value in zip(self.binnings, at, strict=True):
            index = binning.binNumber(value)
            ends.append((float(binning.binLow(index)), float(binning.binHigh(index))))
        return _product(ends)


class _Stretched(RooRealVar):
    """An input's observable in stretched coordinates, its range set before each integral.

    A histogram integrates over part of its range in closed form when the observable is such a
    derived one, where RooFit integrates a plain sub-range numerically.
    """

    derived = True


class _Moved:
    """One input, as a function of the observables through ``slope * x + offset``."""

    def __init__(self, index: int, pdf: Any, observables: list[Any]) -> None:
        self.observables = observables
        customizer = RooCustomizer(pdf, f"pdf_{index}")
        self.stretched = []
        for one in observables:
            new = _Stretched(f"{one.GetName()}_stretched", one.GetTitle(), one.getMin(),
                             one.getMax())  # fmt: skip
            customizer.replaceArg(one, new)
            self.stretched.append(new)
        self.pdf = customizer.build(False)

    def value(self, ctx: Context, lines: list[tuple[float, float]]) -> Any:
        c = dict(ctx)
        for one, new, (slope, offset) in zip(self.observables, self.stretched, lines, strict=True):
            c[new.GetName()] = one.compute(ctx) * slope + offset
        return self.pdf.compute(c)

    def norm(
        self, names: frozenset[str], ctx: Context, lines: list[tuple[float, float]], rng: Any
    ) -> Any:
        """The integral over the observables in ``names``, the rest left where ``ctx`` has them."""
        from ..integration import closed_names

        c = dict(ctx)
        inner, jacobian = [], 1.0
        for one, new, (slope, offset) in zip(self.observables, self.stretched, lines, strict=True):
            c[new.GetName()] = one.compute(ctx) * slope + offset
            if one.GetName() in names:
                ends = sorted(end * slope + offset for end in (one.getMin(rng), one.getMax(rng)))
                new.setRange(*ends)
                inner.append(new.GetName())
                jacobian *= abs(slope)
        wanted = frozenset(inner)
        if closed_names(self.pdf, wanted, None) == wanted:
            return self.pdf.analytic(wanted, c, None) / jacobian
        return _Slice(self, lines).integrate(names, ctx, rng)


class _Slice(RooAbsReal):
    """A moved input at fixed slopes, as the function of the observables RooFit integrates."""

    def __init__(self, moved: _Moved, lines: list[tuple[float, float]]) -> None:
        super().__init__(moved.pdf.GetName(), moved.pdf.GetTitle())
        self._moved, self._lines = moved, lines
        self._list_proxy("!observables", moved.observables)

    def compute(self, ctx: Context) -> Any:
        return self._moved.value(ctx, self._lines)


class RooMomentMorphFuncND(RooAbsReal):
    """A function morphed between the grid's: ``(name, title, parameters, observables, grid,
    setting)``, or for one parameter ``(name, title, m, observables, functions, points,
    setting)``."""

    Grid = Grid2 = Grid
    Linear, SineLinear, NonLinear, NonLinearPosFractions, NonLinearLinFractions = range(5)

    def __init__(
        self, name: Any, title: Any, parameters: Any, observables: Any, *rest: Any
    ) -> None:
        super().__init__(name, title)
        grid = rest[0] if isinstance(rest[0], Grid) else _line(rest[0], rest[1])
        self._setting = int(rest[-1])
        self.parameters = self._list_proxy("parList", parameters)
        self.observables = self._list_proxy("obsList", observables)
        self.pdfs = self._list_proxy("pdfList", RooArgList(grid.pdfs))
        self.grid = grid
        if len(self.parameters) != len(grid.binnings):
            raise ValueError(
                f"RooMomentMorphFuncND::initialize({name}) ERROR: nPar != nDim: "
                f"{len(self.parameters)} != {len(grid.binnings)}"
            )
        self._horizontal, self._pdf_mode = True, False
        self._inputs: Any = None
        self._morphs: dict[Any, Any] = {}
        self._corners = self._no_corners()

    def _copy_constructed(self) -> None:
        """A copy makes its own cache: its inputs may have been given other observables."""
        self._inputs, self._morphs = None, {}
        self._corners = self._no_corners()

    def _no_corners(self) -> list[int]:
        """The function at each corner of a cell before any was looked for: the first one."""
        return [0] * 2 ** len(self.grid.binnings)

    # -- how it morphs ------------------------------------------------------------

    def setMode(self, setting: int) -> None:
        self._setting, self._morphs = int(setting), {}

    def setPdfMode(self, flag: bool = True) -> None:
        """Normalise every moved input, and so the sum: what makes a density of it."""
        self._pdf_mode = bool(flag)

    def useHorizontalMorphing(self, flag: bool) -> None:
        """Whether the inputs are moved, or only added where they are."""
        self._horizontal, self._inputs, self._morphs = bool(flag), None, {}

    def setBinIntegrator(self, allVars: Any) -> bool:
        """Integrate over the one observable given by its own bins."""
        return bin_integrated(self, allVars)

    # -- fractions ----------------------------------------------------------------

    def _look(self, ctx: Context) -> None:
        """Find the functions at the corners of the cell the parameters are in.

        RooFit keeps the last one found for a corner, and one the grid has no function for stays
        as it was: what is morphed there then depends on where the parameters have been.
        """
        if self._setting not in (self.Linear, self.NonLinearLinFractions):
            return
        at = tuple(float(one.compute(ctx)) for one in self.parameters)
        for number, corner in enumerate(self.grid.corners(at)):
            if corner in self.grid.points:
                self._corners[number] = self.grid.points.index(corner)

    def _linear(self, at: Point) -> list[float]:
        """The fractions of the cell's corners, by a product of distances from the first."""
        corners = self.grid.corners(at)
        inverse = np.linalg.inv([_terms(one, corners[0]) for one in corners])
        distances = _terms(at, corners[0])
        found = [0.0] * len(self.grid.pdfs)
        for index, function in enumerate(self._corners):
            fraction = 0.0
            for row, distance in enumerate(distances):
                fraction += float(inverse[row][index]) * distance
            found[function] += fraction
        return found

    def _polynomial(self, at: Point) -> list[float]:
        """The fractions of every input, by the powers of the distances from the first."""
        origin = self.grid.points[0]
        powers = _product([range(len(one.array())) for one in self.grid.binnings])

        def row(point: Point) -> list[float]:
            return [
                float(np.prod([(p - o) ** n for p, o, n in zip(point, origin, one, strict=True)]))
                for one in powers
            ]

        inverse = np.linalg.inv([row(one) for one in self.grid.points])
        distances = row(at)
        found = []
        for index in range(len(self.grid.pdfs)):
            fraction = 0.0
            for number, distance in enumerate(distances):
                fraction += float(inverse[number][index]) * distance
            found.append(fraction)
        return found

    def _fractions(self, at: Point) -> tuple[list[float], list[float]]:
        """What the moved inputs are multiplied by, and what their means and widths are."""
        if self._setting == self.SineLinear:  # RooFit has the setting, and no fractions for it
            start = 1.0 if self._pdf_mode else 0.0
            return [start] * len(self.grid.pdfs), [start] * len(self.grid.pdfs)
        if self._setting == self.Linear:
            return (self._linear(at),) * 2
        if self._setting == self.NonLinearLinFractions:  # RooFit clears the others, and leaves them
            return self._linear(at), [0.0] * len(self.grid.pdfs)
        found = self._polynomial(at)
        if self._setting == self.NonLinearPosFractions:
            total = sum(one for one in found if one >= 0)
            return [max(one, 0.0) / total for one in found], found
        return found, found

    # -- values -------------------------------------------------------------------

    def _moments(self, ctx: Context) -> list[list[tuple[float, float]]]:
        """Each input's mean and width in each observable."""
        found = []
        for _, sigmas in self._prepared():
            found.append([(float(one.mean().compute(ctx)), float(one.compute(ctx)))
                          for one in sigmas])  # fmt: skip
        return found

    def _prepared(self) -> Any:
        """The moved inputs and their widths' functions, made the first time they are asked for."""
        if self._inputs is None:
            observables = list(self.observables)
            over, moved = observables if len(observables) > 1 else None, self._horizontal
            self._inputs = [
                (
                    _Moved(index, pdf, observables),
                    [make_moment(pdf, x, over, 2, True, True) for x in observables if moved],
                )
                for index, pdf in enumerate(self.pdfs)
            ]
            if moved and not self._pdf_mode:
                self._unset([sigmas for _, sigmas in self._inputs])
        return self._inputs

    def _unset(self, sigmas: list[list[Any]]) -> None:
        """RooFit works each input's offset out once before it has set any fraction: with a
        width of zero to stretch to, where it is moved to is no number, and it says so."""
        for index, across in enumerate(sigmas):
            for at, sigma in enumerate(across):
                if index == 0:  # the sum of the widths, which is all of them, for the first slope
                    for one in sigmas:
                        one[at].getVal()
                name = self.GetName()
                given = [sigma.mean(), RooRealVar(f"{name}_pos_{at}", "", 0.0),
                         RooRealVar(f"{name}_slope_{index}_{at}", "", math.inf)]  # fmt: skip
                offset = RooFormulaVar(f"{name}_offset_{index}_{at}", "@0-(@1*@2)", given)
                offset.logEvalError("function value is NAN")

    def made_for_fit(self) -> None:
        """A likelihood's copy is made of the moved inputs, which are made for it first."""
        self._prepared()

    def _lines(self, ctx: Context, shares: list[float]) -> list[list[tuple[float, float]]]:
        """The slope and the offset of each input in each observable."""
        if not self._horizontal:
            return [[(1.0, 0.0)] * len(self.observables) for _ in self._prepared()]
        moments = self._moments(ctx)
        middle = [_shared(shares, across) for across in zip(*moments, strict=True)]
        if not all(width for _, width in middle):
            raise _errors.unsupported_error(
                f"{self.GetName()} cannot be moved with this setting, which gives no fractions to "
                "the inputs' means and widths (ROOT divides by zero here): use NonLinear or "
                "NonLinearPosFractions, or useHorizontalMorphing(False)"
            )
        return [
            [
                (width / total, mean - centre * (width / total))
                for (mean, width), (centre, total) in zip(one, middle, strict=True)
            ]
            for one in moments
        ]

    def _morph(self, ctx: Context, names: frozenset[str], rng: Any) -> list[tuple[Any, ...]]:
        """What the sum is made of at these parameters. A fit asks for the same ones again and
        again, so the last few are kept - unless the integrals are at one value of an
        observable."""
        self._look(ctx)
        observables = {one.GetName() for one in self.observables}
        if names and not names >= observables:
            return self._built(ctx, names, rng)
        others = sorted(self.dependents() - observables)
        values = (float(self.variable(one).compute(ctx)) for one in others)
        key = (names, rng, *self._corners, *values)
        if key not in self._morphs:
            if len(self._morphs) >= KEPT:
                self._morphs.clear()
            self._morphs[key] = self._built(ctx, names, rng)
        return self._morphs[key]

    def _built(self, ctx: Context, names: frozenset[str], rng: Any) -> list[tuple[Any, ...]]:
        """Each input moved, with its fraction, its lines and its integral over ``names``."""
        fractions, shares = self._fractions(
            tuple(float(one.compute(ctx)) for one in self.parameters)
        )
        if self._pdf_mode:
            total = _added(fractions, [1.0] * len(fractions))
            fractions = [one / total for one in fractions]
        lines = self._lines(ctx, shares)
        return [
            (moved, fraction, line, moved.norm(names, ctx, line, rng) if names else 1.0)
            for (moved, _), fraction, line in zip(self._inputs, fractions, lines, strict=True)
        ]

    def _summed(self, ctx: Context, names: frozenset[str], rng: Any) -> Any:
        total: Any = 0.0
        for moved, fraction, line, norm in self._morph(ctx, names, rng):
            total = total + fraction * (moved.value(ctx, line) / norm)
        return total

    def _each(self, ctx: Context, names: frozenset[str], rng: Any) -> Any:
        """The sum, once for each value of the parameters if the context has columns of them."""
        fixed = self.dependents() - {one.GetName() for one in self.observables}
        columns = [k for k, v in ctx.items() if k in fixed and np.ndim(v)]
        return self._rows(ctx, columns, names, rng) if columns else self._summed(ctx, names, rng)

    def _rows(self, ctx: Context, columns: list[str], names: frozenset[str], rng: Any) -> Any:
        shape = np.broadcast_shapes(*(np.shape(v) for v in ctx.values()))
        wide = {k: np.broadcast_to(v, shape).reshape(-1) for k, v in ctx.items()}
        rows = np.stack([wide[k] for k in columns], axis=-1)
        found = np.empty(len(rows))
        for row in np.unique(rows, axis=0):
            mine = np.all(rows == row, axis=-1)
            here = {k: v[mine] for k, v in wide.items()}
            here.update(zip(columns, map(float, row), strict=True))
            found[mine] = self._summed(here, names, rng)
        return found.reshape(shape)

    def compute(self, ctx: Context) -> Any:
        return self._each(ctx, frozenset(), None)

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """Its inputs each normalised over ``nset``, as a density's, in the mode for that."""
        return self.value_over(ctx, nset, rng)

    def value_over(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        names = frozenset(nset or ()) & {one.GetName() for one in self.observables}
        return self._each(ctx, names if self._pdf_mode else frozenset(), rng)


#: How many parameter points' sums are kept: more than the steps of one gradient and line search.
KEPT = 64


def _shared(shares: list[float], moments: Iterable[tuple[float, float]]) -> tuple[float, float]:
    """The mean and the width interpolated between the inputs' own."""
    means, widths = zip(*moments, strict=True)
    return _added(shares, means), _added(shares, widths)


def _added(left: Sequence[float], right: Sequence[float]) -> float:
    """``RooAddition`` of the products of two lists, added in order."""
    total = 0.0
    for a, b in zip(left, right, strict=True):
        total += a * b
    return total


def _line(pdfs: Any, points: Any) -> Grid:
    """The grid of one parameter: a function at each of the points, in any order."""
    values = [float(one.getVal() if hasattr(one, "getVal") else one) for one in points]
    binning = RooBinning(min(values), max(values))
    for value in values:
        binning.addBoundary(value)
    grid = Grid(binning)
    edges = [float(one) for one in binning.array()]
    for pdf, value in zip(as_list(pdfs), values, strict=True):
        grid.addPdf(pdf, edges.index(value))
    return grid
