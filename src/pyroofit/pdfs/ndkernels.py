"""The events a ``RooNDKeysPdf`` puts its kernels on, and the sums of those kernels.

This is ROOT's algorithm step by step - which events are mirrored, which are near enough a
point to count, how the widths adapt - because an estimate from few events is mostly these
choices: another rule of thumb for any of them is another density.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from pyroofit._random import libm

from .. import mathsfuncs as mf

__all__ = ["Box", "Kernels", "Shape"]

Array = np.ndarray[Any, Any]
#: How many kernels are worked out at once, to keep the arrays of every pair small.
CHUNK = 1 << 20


def _in_order(terms: Array) -> Any:
    """The sum down the first axis, one term after another as ROOT's loops add them."""
    return np.cumsum(terms, axis=0)[-1] if len(terms) else np.zeros(terms.shape[1:])


def _turned(matrix: Array, vectors: Array) -> Array:
    """``v *= matrix`` for each row of ``vectors``, its products summed in ROOT's order."""
    columns = []
    for row in matrix:
        total = np.zeros(len(vectors))
        for factor, column in zip(row, vectors.T, strict=True):
            total = total + factor * column
        columns.append(total)
    return np.column_stack(columns)


def _decorrelated(cov: Array) -> tuple[Array, Array]:
    """``TMatrixDSymEigen``: the eigenvalues, the largest first, and the turn onto their axes.

    An axis may point either way; nothing here depends on which.
    """
    values, vectors = np.linalg.eigh(cov)
    return values[::-1], vectors[:, ::-1].T


@dataclass
class Box:
    """What a ``BoxInfo`` is right for: a range of the variables, and the widths' factors."""

    low: list[float]
    high: list[float]
    rho: list[float]


@dataclass(frozen=True)
class Shape:
    """What of an estimate its ``rho`` and its last integral decide: a copy has its own."""

    #: The spread along each axis, ``rho`` and all.
    along: Array
    #: Each event's width along each axis.
    widths: Array
    #: The points that are summed over.
    used: Array


@dataclass
class Kernels:
    """The events, mirrored or not, and the axes their kernels lie along."""

    points: Array
    weights: Array
    low: Array
    high: Array
    sigmas: float
    rotate: bool
    sort: bool
    #: The event each point is, or is a mirror image of.
    event: Array = field(init=False)

    def __post_init__(self) -> None:
        self.event = np.arange(len(self.points))
        self.low = np.minimum(self.low, self.points.min(axis=0))
        self.high = np.maximum(self.high, self.points.max(axis=0))
        self.events, self.dimension = self.points.shape
        self._moments()
        self.turned = self._turn(self.points)

    def _moments(self) -> None:
        """``loadDataSet``: the spread of the events, and the axes they are uncorrelated along."""
        weights, points = self.weights, self.points
        self.total = float(_in_order(weights))
        size = self.dimension
        mean = _in_order(points * weights[:, None]) / self.total
        square = _in_order(points * points * weights[:, None]) / self.total
        self.sigma = np.sqrt(square - mean * mean)
        self.scale = math.pow(4.0 / (self.total * (size + 2.0)), 1.0 / (size + 4.0))
        self.cov = np.empty((size, size))
        for j in range(size):
            for k in range(size):
                product = _in_order(points[:, j] * points[:, k] * weights) / self.total
                self.cov[j, k] = product - mean[j] * mean[k]
        values, axes = _decorrelated(self.cov)
        self.average = math.pow(float(np.prod(np.sqrt(values))), 1.0 / size)
        self.rotate = self.rotate and size > 1
        self.axes = axes if self.rotate else np.eye(size)

    def _turn(self, vectors: Array) -> Array:
        return _turned(self.axes, vectors) if self.rotate else vectors

    # -- mirroring --------------------------------------------------------------

    def mirror(self) -> None:
        """``mirrorDataSet``: each event near a boundary again beyond it, and one near several
        beyond each, and beyond them together."""
        reach = self.sigmas * (self.scale * self.sigma)
        middle = (self.low + self.high) / 2.0
        points = self.points
        below = (points > self.low) & (points < self.low + reach) & (points < middle)
        above = (points < self.high) & (points > self.high - reach) & (points > middle)
        images = np.where(below, 2.0 * self.low - points, 2.0 * self.high - points)
        made, event = [points], [self.event]
        for index in np.flatnonzero((below | above).any(axis=1)):
            some = _images(points[index], images[index], np.flatnonzero((below | above)[index]))
            made.append(some)
            event.append(np.full(len(some), index))
        self.points, self.event = np.vstack(made), np.concatenate(event)
        self.turned = self._turn(self.points)

    # -- widths -----------------------------------------------------------------

    def _along(self, rho: list[float]) -> Array:
        """``updateRho``: the spread along each axis, each variable's scaled by its ``rho``."""
        if not self.rotate:
            return self.sigma * np.asarray(rho)
        scaled = self.cov * np.asarray(rho)[:, None] * np.asarray(rho)[None, :]
        return np.asarray(np.sqrt(_decorrelated(scaled)[0]))

    def shape(self, rho: list[float], rounds: int, used: Array | None = None) -> Shape:
        """``calculateBandWidth``: one width along each axis for every event, and then in each
        of ``rounds`` wider where the estimate of the one before is thinner."""
        along = self._along(rho)
        every = np.ones(len(self.points), dtype=bool) if used is None else used
        made = Shape(along, np.tile(self.scale * along, (self.events, 1)), every)
        norm = (self.scale * along) / math.sqrt(self.average)
        power = -1.0 / (2.0 * self.dimension)
        for _ in range(rounds):
            density = self.sums(self.points[: self.events], made) / self.total
            widths = norm * libm.power(density, power)[:, None] / math.sqrt(12.0)
            made = replace(made, widths=widths)
        return made

    # -- sums -------------------------------------------------------------------

    def sums(self, at: Array, shape: Shape) -> Array:
        """``gauss``: the kernels' sum at each row of ``at``, of the events near enough it."""
        rows = max(CHUNK // len(self.points), 1)
        parts = [self._sums(at[i : i + rows], shape) for i in range(0, len(at), rows)]
        return np.concatenate(parts)

    def _sums(self, at: Array, shape: Shape) -> Array:
        near = self._near(at, shape)
        points, rows = np.nonzero(near)
        apart = self._turn(at[rows] - self.points[points])
        width = shape.widths[self.event[points]]
        kernel = np.ones(len(points))
        for r, w in zip(apart.T, width.T, strict=True):
            kernel = kernel * libm.exp(-(1.0 / (2.0 * w * w)) * r * r)
            kernel = kernel * (1.0 / (math.sqrt(2.0 * math.pi) * w))
        terms = np.zeros(near.shape)
        terms[points, rows] = kernel * self.weights[self.event[points]]
        return np.asarray(_in_order(terms))

    def _near(self, at: Array, shape: Shape) -> Array:
        """``loopRange``: for each point and each row of ``at``, whether it is within ``nSigma``
        of the fixed widths along every axis. Without sorted events, all of them always are."""
        if not self.sort:
            return np.ones((len(self.points), len(at)), dtype=bool)
        centre = self._turn(at)
        reach = self.sigmas * (self.scale * shape.along)
        near = np.repeat(shape.used[:, None], len(at), axis=1)
        for j in range(self.dimension):
            here = self.turned[:, j][:, None]
            near &= (here >= centre[:, j] - reach[j]) & (here <= centre[:, j] + reach[j])
        return near

    # -- integrals --------------------------------------------------------------

    def around(self, box: Box) -> Array:
        """The points in or near ``box``: once it has been integrated over, ROOT sums these."""
        reach = self.sigmas * (self.scale * self.sigma)
        x = self.points
        return ((x > np.asarray(box.low) - reach) & (x < np.asarray(box.high) + reach)).all(axis=1)

    def _at_edges(self, low: Array, high: Array) -> tuple[Array, Array]:
        """Along each axis, whether a point is near the low edge, and whether the high one."""
        reach = self.sigmas * (self.scale * self.sigma)
        x, middle = self.points, (low + high) / 2.0
        return (
            (x > low - reach) & (x < low + reach) & (x < middle),
            (x > high - reach) & (x < high + reach) & (x > middle),
        )

    def weight_in(self, box: Box, widths: Array, mirrored: bool) -> float:
        """``analyticalIntegral``: the weight in ``box``, and what leaks over its edges.

        Events mirrored about the box's own edges leak in what they leak out, and so count
        whole.
        """
        low, high = np.asarray(box.low), np.asarray(box.high)
        x, weights = self.points, self.weights[self.event]
        if mirrored and np.array_equal(low, self.low) and np.array_equal(high, self.high):
            inside = ((x > low) & (x < high)).all(axis=1)
            return float(_in_order(weights[inside]))
        at_low, at_high = self._at_edges(low, high)
        around = self.around(box)
        shell = around & (at_low | at_high).any(axis=1)
        within = max(float(_in_order(weights[around & ~shell])), 0.0)
        width = widths[self.event]
        out = np.where(at_low, (x - low) / width, np.where(at_high, (high - x) / width, 100.0))
        part = np.prod(_share(out[shell]), axis=1)
        return float(_in_order(np.concatenate([[within], part * weights[shell]])))


def _share(chi: Array) -> Array:
    """The part of a kernel on the inner side of an edge ``chi`` widths away."""
    half = mf.erf(np.abs(chi) / math.sqrt(2.0)) / 2.0
    return np.where(chi > 0, 0.5 + half, 0.5 - half)


def _images(point: Array, image: Array, axes: Array) -> Array:
    """``point`` mirrored along each of ``axes`` and all their combinations, the last first."""
    made = [point]
    for axis in axes[::-1]:
        copies = [one.copy() for one in made]
        for one in copies:
            one[axis] = image[axis]
        made.extend(copies)
    return np.asarray(made[1:])
