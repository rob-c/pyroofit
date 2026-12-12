"""The adaptive cubature of one integrand again and again, its boxes evaluated ahead of time.

A likelihood integrates the same density at every step of a fit, with its parameters a little
moved, and :func:`~.cubature.adaptive_integral` asks the density for one box's seventeen points
at a time: a call of NumPy for each is most of the time the fit takes. Which boxes there are to
ask for is known before they are: a cut halves a box, so every box is a node of one tree that
no parameter changes, and the boxes the last integral measured are nearly all the next one will.

So an :class:`Ahead` measures the last integral's boxes in one call, and follows ROOT's
algorithm - its heap, its sums, its stopping tests, in its order - through what they gave. A box
that was not foreseen is measured with the halves of every box then waiting whose error is too
big to be left, and with the smaller boxes any integral before made of those. A box's value does
not depend on when it is asked for, so every result is ``adaptive_integral``'s to the bit; only
the integrand is asked for more than is used.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from . import cubature as c

__all__ = ["Ahead"]

#: The part of the error an integral may stop at that the boxes it looks ahead to are to leave:
#: below one, so that the last few cuts, each chosen by the one before, are foreseen together.
MARGIN = 0.5
#: How many boxes the tree may hold before it is planted again: a fit's integrals share far fewer.
MOST = 50_000


#: One box under the rule: its value, its error, its axis to cut (0: none) and whether every sum
#: is zero.
Measured = tuple[float, float, int, bool]


def _running(values: Any) -> Any:
    """Columns added one at a time from zero, as ROOT's ``+=`` loops add a box's values."""
    total = np.zeros(len(values))
    for column in values.T:
        total = total + column
    return total


def _measures(values: Any, widths: Any) -> list[Measured]:
    """:func:`~.cubature._sums` and ``_estimates`` of many boxes: the same sums in the same order,
    each of them a column of NumPy's."""
    n = widths.shape[1]
    sum1 = values[:, 0]
    sum2, sum3, axis = _along_axes(values, sum1, n)
    pairs = 1 + 4 * n + 2 * n * (n - 1)
    sum4, sum5 = _running(values[:, 1 + 4 * n : pairs]), _running(values[:, pairs:])
    value, error = _estimates((sum1, sum2, sum3, sum4, sum5), n, widths)
    zero = (sum1 == 0) & (sum2 == 0) & (sum3 == 0) & (sum4 == 0) & (sum5 == 0)
    columns = (value.tolist(), error.tolist(), axis.tolist(), zero.tolist())
    return list(zip(*columns, strict=True))


def _along_axes(values: Any, sum1: Any, n: int) -> tuple[Any, Any, Any]:
    """The sums of the points on the axes, near and far, and the axis that differs the most."""
    sum2, sum3, difmax = (np.zeros(len(values)) for _ in range(3))
    axis = np.zeros(len(values), dtype=np.int64)
    for j in range(n):
        f2 = values[:, 1 + 4 * j] + values[:, 2 + 4 * j]
        f3 = values[:, 3 + 4 * j] + values[:, 4 + 4 * j]
        sum2, sum3 = sum2 + f2, sum3 + f3
        dif = np.abs(c.fourth_difference(sum1, f2, f3))
        worst = dif >= difmax
        difmax, axis = np.where(worst, dif, difmax), np.where(worst, j + 1, axis)
    return sum2, sum3, axis


def _estimates(sums: tuple[Any, ...], n: int, widths: Any) -> tuple[Any, Any]:
    volume: Any = 2.0**n
    for half in widths.T:
        volume = volume * half
    i = n - 2
    lower = volume * c.weighted((c.WPN1[i], c.WP2, c.WPN3[i], c.WP4), sums[:4])
    value = c.weighted((c.WN1[i], c.W2, c.WN3[i], c.W4, c.WN5[i]), sums) * volume
    return value, np.abs(value - lower)


def _roomier(array: Any, rows: int) -> Any:
    """The array with room for more rows."""
    return np.concatenate([array, np.empty((rows - len(array), *array.shape[1:]))])


class _Tree:
    """Every box cut so far from one box, by number: the rule's points in it, and its halves."""

    def __init__(self, ctr: list[float], width: list[float]) -> None:
        self.boxes: list[tuple[list[float], list[float]]] = [(ctr, width)]
        #: By axis, from one, and box: the number of its lower half, the upper's being the next;
        #: nought for a box not cut across it.
        self.halves = [[0] for _ in range(len(ctr) + 1)]
        #: The rule's nodes in units of the half-widths, in the order ROOT visits them.
        self.nodes = c.rule_points([0.0] * len(ctr), [1.0] * len(ctr))
        self._placed = 0  # how many boxes' points are worked out
        self._points, self._widths = np.empty((0, *self.nodes.shape)), np.empty((0, len(ctr)))

    def cut(self, box: int, axis: int) -> int:
        """The lower half of ``box`` across ``axis``: ``_Run.divide``'s arithmetic."""
        ctr, width = (list(one) for one in self.boxes[box])
        width[axis - 1] = 0.5 * width[axis - 1]
        for shift in (-width[axis - 1], 2 * width[axis - 1]):
            ctr[axis - 1] += shift
            self.boxes.append((list(ctr), width))
            for by_axis in self.halves:
                by_axis.append(0)
        lower = self.halves[axis][box] = len(self.boxes) - 2
        return lower

    def points(self, boxes: list[int]) -> tuple[Any, Any]:
        """The rule's points in each of ``boxes``, one after another, and their half-widths."""
        new = self.boxes[self._placed :]
        if new:
            first, self._placed = self._placed, len(self.boxes)
            if self._placed > len(self._points):
                self._points = _roomier(self._points, 2 * self._placed)
                self._widths = _roomier(self._widths, 2 * self._placed)
            centres, widths = (np.array(column) for column in zip(*new, strict=True))
            self._points[first : self._placed] = self._placed_nodes(centres, widths)
            self._widths[first : self._placed] = widths
        return self._points[boxes].reshape(-1, self._widths.shape[1]), self._widths[boxes]

    def _placed_nodes(self, centres: Any, widths: Any) -> Any:
        """The nodes in each box: the two nearest the centre along an axis are one step from
        it, which is fused, and the others a step worked out before it is taken."""
        placed = centres[:, None, :] + self.nodes[None, :, :] * widths[:, None, :]
        for j in range(widths.shape[1]):
            near = [1 + 4 * j, 2 + 4 * j]
            placed[:, near, j] = fmuladd(self.nodes[None, near, j], widths[:, j, None],
                                         centres[:, j, None])  # fmt: skip
        return placed

    def within(self, lowers: list[int]) -> list[int]:
        """These halves and their other halves, and every smaller box made of them so far."""
        found = []
        while lowers:
            level = [half for lower in lowers for half in (lower, lower + 1)]
            found += level
            lowers = [by_axis[box] for by_axis in self.halves for box in level if by_axis[box]]
        return found


class _Waiting:
    """ROOT's heap of boxes by error, as their numbers: its sifting, with its ties."""

    def __init__(self, error: float) -> None:
        self.boxes, self.errors = [-1, 0], [np.inf, error]  # ROOT counts from one

    def worst(self) -> int:
        return self.boxes[1]

    def waiting(self) -> tuple[list[int], list[float]]:
        return self.boxes[1:], self.errors[1:]

    def replace(self, lower: int, error: float, other: float) -> None:
        """The halves of the worst box put back: the lower in its place, carried down past each
        box with a bigger error, and the other at the end, carried up past each with a smaller."""
        errors, boxes, at, last = self.errors, self.boxes, 1, len(self.errors) - 1
        while (child := 2 * at) <= last:
            if child < last and errors[child] < errors[child + 1]:
                child += 1
            if error >= errors[child]:
                break
            errors[at], boxes[at] = errors[child], boxes[child]
            at = child
        errors[at], boxes[at] = error, lower
        at = last + 1
        errors.append(other)
        boxes.append(lower + 1)
        while other > errors[at // 2]:
            errors[at], boxes[at] = errors[at // 2], boxes[at // 2]
            at //= 2
        errors[at], boxes[at] = other, lower + 1


class _Tied(Exception):
    """Two boxes of one error are the worst, or an error is no number: ROOT's heap has its way."""


class _Untied:
    """The boxes by error in Python's own heap, several times as quick: the same order as ROOT's
    until two are equally bad."""

    def __init__(self, error: float) -> None:
        self.heap = [(-error, 0)]

    def worst(self) -> int:
        heap = self.heap
        if len(heap) > 1 and (
            heap[1][0] == heap[0][0] or heap[min(2, len(heap) - 1)][0] == heap[0][0]
        ):
            raise _Tied
        return heap[0][1]

    def waiting(self) -> tuple[list[int], list[float]]:
        return [box for _, box in self.heap], [-error for error, _ in self.heap]

    def replace(self, lower: int, error: float, other: float) -> None:
        if not error + other < np.inf:
            raise _Tied
        heapq.heapreplace(self.heap, (-error, lower))
        heapq.heappush(self.heap, (-other, lower + 1))


class _Uncut(Exception):
    """A box with no axis to cut, which only a NaN makes: ROOT then cuts the box before's."""


class _Replay:
    """One integral: ``adaptive_integral``'s steps, through boxes measured many at a time."""

    def __init__(self, tree: _Tree, func: c.Integrand, limits: c._Limits, eps_rel: float) -> None:
        self.tree, self.func, self.limits, self.eps_rel = tree, func, limits, eps_rel
        self.known: dict[int, Measured] = {}
        #: How many boxes may be cut before the evaluations run out, or the work space does.
        self.evaluations = (limits.maxpts - limits.irlcls) // (2 * limits.irlcls)
        self.room = min(self.evaluations, limits.iwk // limits.irgnst - 1)

    def measure(self, boxes: list[int]) -> None:
        points, widths = self.tree.points(boxes)
        values = np.asarray(self.func(points), dtype=np.float64).reshape(len(boxes), -1)
        with np.errstate(all="ignore"):  # C++ adds infinities and NaNs without a word
            self.known.update(zip(boxes, _measures(values, widths), strict=True))

    def _halves(self, box: int) -> int:
        axis = self.known[box][2]
        if not axis:
            raise _Uncut
        return self.tree.halves[axis][box] or self.tree.cut(box, axis)

    def _next(self, waiting: _Waiting | _Untied, enough: float) -> list[int]:
        """The lower halves of the boxes sure to be cut that are yet to be measured: the halves of
        the worst box waiting, and of those whose errors, with every smaller one's, add up to more
        than is ``enough`` to stop at - and of the halves that are measured, if as bad."""
        boxes, held = waiting.waiting()
        errors = np.array(held)
        order = np.argsort(-errors, kind="stable")
        left = np.cumsum(errors[order][::-1])[::-1]
        count = max(1, int(np.count_nonzero(left >= MARGIN * enough)))
        least, due = held[order[count - 1]], [boxes[at] for at in order[:count].tolist()]
        found = []
        while due:
            lower = self._halves(due.pop())
            if lower in self.known:
                due += [half for half in (lower, lower + 1) if self.known[half][1] >= least]
            else:
                found.append(lower)
        return found

    def _cut(self, waiting: _Waiting | _Untied, result: float) -> tuple[int, int]:
        """The worst box and its lower half, measured with what is sure to be asked for next."""
        box = waiting.worst()
        lower = self._halves(box)
        if lower not in self.known:
            self.measure(self.tree.within(self._next(waiting, self.eps_rel * abs(result))))
        return box, lower

    def follow(self, waiting: _Waiting | _Untied) -> tuple[c.CubatureResult, list[int]]:
        """The result, and the boxes it took with those that would have been next."""
        known, trail = self.known, [0]
        result, abserr, _, zero = known[0]
        cuts = 0
        while True:
            relerr = abserr / abs(result) if result != 0 else abserr
            met = relerr < self.eps_rel or abserr < 0.0
            if met or cuts == self.room:
                break
            box, lower = self._cut(waiting, result)
            worst, one, other = known[box], known[lower], known[lower + 1]
            abserr = abserr - worst[1] + one[1] + other[1]
            result = result - worst[0] + one[0] + other[0]
            zero = other[3]
            waiting.replace(lower, one[1], other[1])
            trail += (lower, lower + 1)
            cuts += 1
        for lower in self._next(waiting, self.eps_rel * abs(result)):
            trail += (lower, lower + 1)
        status, result = self._ending(met, cuts, zero, result)
        calls = (1 + 2 * cuts) * self.limits.irlcls
        return c.CubatureResult(result, relerr, status, calls), trail

    def _ending(self, met: bool, cuts: int, zero: bool, result: float) -> tuple[int, float]:
        """ROOT's status, and the integral: nothing, if the evaluations ran out on zeros."""
        status = 0 if met else 2
        if cuts < self.evaluations:
            return status, result
        return (0, 0.0) if zero else (min(status, 1), result)


class Ahead:
    """Integrals over one box of one integrand after another, each following the last's cuts."""

    def __init__(self, lows: Any, highs: Any) -> None:
        self._ends = (lows, highs)
        self._box = c._box(lows, highs)
        self._plant()

    def _plant(self) -> None:
        self.tree, self.trail, self._tied = _Tree(*self._box), [0], False

    def integral(self, func: c.Integrand, eps_rel: float, max_pts: int) -> c.CubatureResult:
        """``adaptive_integral(func, lows, highs, 0.0, eps_rel, max_pts, vectorized=True)``."""
        if min(self._box[1]) > 0:  # the corners of an empty or a reversed box go another way
            limits, _, tolerance = c._start(len(self._box[0]), (0.0, eps_rel, max_pts, 0, 0))
            try:
                return self._replayed(_Replay(self.tree, func, limits, tolerance))
            except _Uncut:
                pass
        return c.adaptive_integral(
            func, *self._ends, 0.0, eps_rel, max_pts=max_pts, vectorized=True
        )

    def _replayed(self, replay: _Replay) -> c.CubatureResult:
        replay.measure(self.trail)
        error = replay.known[0][1]
        try:
            found, trail = replay.follow((_Waiting if self._tied else _Untied)(error))
        except _Tied:  # as it will be the next time: a function's symmetry is not its parameters'
            self._tied = True
            found, trail = replay.follow(_Waiting(error))
        self.trail = trail
        if len(self.tree.boxes) > MOST:
            self._plant()
        return found
