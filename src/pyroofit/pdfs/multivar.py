"""``RooMultiVarGaussian``: a Gaussian in several variables, with a covariance matrix.

It is what a fit result becomes as a density (``createHessePdf``) - and so
what an error band is sampled from - its events drawn as RooFit draws them:
a standard normal draw for each variable, times the transpose of the
covariance's Cholesky factor, plus the means, drawn again if any value is
outside its variable's range. Integrated over some of its variables it is a
Gaussian in the others, with their own block of the covariance.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyroofit._random import libm

from ..collections import as_list
from ..pdf import RooAbsPdf
from ..real import Context

__all__ = ["RooMultiVarGaussian"]

#: ``RooMultiVarGaussian.cxx``'s pi: right to eight figures, and in every integral it gives.
PI = 3.14159268
#: ``_z``: how many sigma either side of the mean a range has for an integral to be as if over all.
SIGMAS = 4


def _cholesky_upper(cov: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """``TDecompChol``'s ``U``, with ``cov = U^T U``, row by row as ROOT computes it."""
    n = len(cov)
    u = np.zeros((n, n))
    for i in range(n):
        total = cov[i, i]
        for k in range(i):
            total -= u[k, i] * u[k, i]
        u[i, i] = np.sqrt(total)
        for j in range(i + 1, n):
            value = cov[i, j]
            for k in range(i):
                value -= u[k, i] * u[k, j]
            u[i, j] = value / u[i, i]
    return u


def _quadratic(matrix: np.ndarray[Any, Any], diffs: list[Any]) -> Any:
    """``d * (M * d)``, summed as ROOT's vectors sum it."""
    alpha: Any = 0.0
    for row, one in zip(matrix, diffs, strict=True):
        inner: Any = 0.0
        for element, other in zip(row, diffs, strict=True):
            inner = inner + element * other
        alpha = alpha + one * inner
    return alpha


def _along(row: Any, z: list[float]) -> float:
    """``row . z``, one term after another."""
    total = 0.0
    for factor, one in zip(row, z, strict=True):
        total += factor * one
    return total


def _split(code: int, size: int) -> tuple[list[int], list[int]]:
    """``decodeCode``: the dimensions whose bits are in ``code``, and the rest."""
    inside = [i for i in range(size) if code >> i & 1]
    return inside, [i for i in range(size) if i not in inside]


class RooMultiVarGaussian(RooAbsPdf):
    """``exp(-(x-mu)^T V^-1 (x-mu) / 2)`` over the variables ``x``."""

    def __init__(self, name: Any, title: Any, xs: Any, mus: Any, cov: Any) -> None:
        super().__init__(name, title)
        self.xs = self._list_proxy("x", as_list(xs))
        self.mus = self._list_proxy("mu", as_list(mus))
        self.cov = np.array(getattr(cov, "values", cov), dtype=np.float64)
        self.inverse = np.linalg.inv(self.cov)
        self.lower = _cholesky_upper(self.cov).T

    def xVec(self) -> Any:
        return self.xs

    def muVec(self) -> Any:
        return self.mus

    def compute(self, ctx: Context) -> Any:
        diffs = [x.compute(ctx) - mu.compute(ctx) for x, mu in zip(self.xs, self.mus, strict=False)]
        return libm.exp(-0.5 * _quadratic(self.inverse, diffs))

    def _indices(self, names: frozenset[str]) -> list[int]:
        """Which of its dimensions ``names`` has: by the variable, or by the mean it is about."""
        return [
            i for i, (x, mu) in enumerate(zip(self.xs, self.mus, strict=False))
            if x.GetName() in names or mu.GetName() in names
        ]  # fmt: skip

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """Over all its variables as over the whole real line, ranges aside; over some of them,
        those whose range has the mean and four sigma either side of it inside."""
        wanted = [(i, self._in(i, names)) for i in self._indices(names)]
        if len(wanted) == len(self.xs) and not rng:
            return frozenset(one.GetName() for _, one in wanted)
        return frozenset(one.GetName() for i, one in wanted if self._wide(i, one, rng))

    def _in(self, i: int, names: frozenset[str]) -> Any:
        """The ``i``-th variable if ``names`` has it, else its mean."""
        return self.xs[i] if self.xs[i].GetName() in names else self.mus[i]

    def _wide(self, i: int, var: Any, rng: Any) -> bool:
        centre, reach = self.mus[i].getVal(), SIGMAS * math.sqrt(self.cov[i, i])
        return bool(var.getMin(rng) < centre - reach and var.getMax(rng) > centre + reach)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """The whole's constant - or, over some dimensions, the Gaussian left in the others."""
        gone = self._indices(names)
        left = [i for i in range(len(self.xs)) if i not in gone]
        if not left:
            return float((2 * PI) ** (len(gone) / 2.0) * math.sqrt(abs(np.linalg.det(self.cov))))
        block = self.inverse[np.ix_(gone, gone)]
        cross = self.inverse[np.ix_(left, gone)]
        bar = self.inverse[np.ix_(left, left)] - cross @ np.linalg.inv(block) @ cross.T
        diffs = [self.xs[i].compute(ctx) - self.mus[i].compute(ctx) for i in left]
        scale = float((2 * PI) ** (len(gone) / 2.0) / math.sqrt(abs(np.linalg.det(block))))
        return scale * libm.exp(-0.5 * _quadratic(bar, diffs))

    def generator_code(self, names: frozenset[str]) -> int:
        """Minus one for all its variables, or a bit for each of those it is to draw given the
        others' values."""
        known = [x.GetName() for x in self.xs]
        if not names <= frozenset(known):
            return 0
        if len(names) == len(known):
            return -1
        return sum(1 << i for i, one in enumerate(known) if one in names)

    def _drawing(self, code: int) -> tuple[list[int], Any, list[float]]:
        """``genData``: the dimensions to draw, their Cholesky factor, and the centre to draw
        about - the means, moved as far as the other variables' values say."""
        means = [one.getVal() for one in self.mus]
        if code == -1:
            return list(range(len(means))), self.lower, means
        drawn, given = _split(code, len(means))
        cross = self.cov[np.ix_(drawn, given)]
        weights = cross @ np.linalg.inv(self.cov[np.ix_(given, given)])
        left = self.cov[np.ix_(drawn, drawn)] - weights @ cross.T
        away = np.array([self.xs[i].getVal() - means[i] for i in given])
        centre = np.array([means[i] for i in drawn]) + weights @ away
        return drawn, _cholesky_upper(left).T, centre.tolist()

    def generate_event(self, code: int, rng: Any) -> dict[str, float]:
        """``generateEvent``: ``L z + mu`` - summed as ``TVectorD *= TMatrixD`` sums - until
        inside."""
        indices, lower, centre = self._drawing(code)
        xs = [self.xs[i] for i in indices]
        while True:
            z = [rng.Gaus(0.0, 1.0) for _ in xs]
            drawn = [_along(row, z) + middle for row, middle in zip(lower, centre, strict=True)]
            if all(x.getMin() <= v <= x.getMax() for x, v in zip(xs, drawn, strict=True)):
                return {x.GetName(): v for x, v in zip(xs, drawn, strict=True)}
