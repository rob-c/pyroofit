"""``RooMultiVarGaussian``: a Gaussian in several variables, with a covariance matrix.

It is what a fit result becomes as a density (``createHessePdf``) - and so
what an error band is sampled from - its events drawn as RooFit draws them:
a standard normal draw for each variable, times the transpose of the
covariance's Cholesky factor, plus the means, drawn again if any value is
outside its variable's range.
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

#: Twice ROOT's pi: nine figures of it, in the integrals alone.
TWO_PI = 2 * 3.14159268
#: ``_z``: how many standard deviations either side make a range wide enough for a closed integral.
WIDE = 4.0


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
        return libm.exp(-0.5 * self._quadratic(list(range(len(self.xs))), self.inverse, ctx))

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """Over all its variables - as RooFit, over the whole real line, ranges aside - or those
        whose range is as good as that."""
        mine = [x.GetName() for x in self.xs]
        if rng is None and names.issuperset(mine):
            return frozenset(mine)
        return frozenset(name for at, name in enumerate(mine) if name in names
                         and self._wide(at, name, rng))  # fmt: skip

    def _wide(self, at: int, name: str, rng: Any) -> bool:
        low, high = self.bounds(name, rng)
        centre, reach = self.mus[at].getVal(), WIDE * math.sqrt(self.cov[at, at])
        return bool(low < centre - reach and high > centre + reach)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """``analyticalIntegral``: of some of the variables, a Gaussian in the rest whose inverse
        covariance is the Schur complement of theirs."""
        out = [at for at, x in enumerate(self.xs) if x.GetName() in names]
        rest = [at for at in range(len(self.xs)) if at not in out]
        if not rest:
            return TWO_PI ** (len(out) / 2.0) * math.sqrt(abs(float(np.linalg.det(self.cov))))
        inner = self.inverse[np.ix_(out, out)]
        across = self.inverse[np.ix_(rest, out)]
        left = self.inverse[np.ix_(rest, rest)] - across @ np.linalg.inv(inner) @ across.T
        scale = TWO_PI ** (len(out) / 2.0) / math.sqrt(abs(float(np.linalg.det(inner))))
        return scale * libm.exp(-0.5 * self._quadratic(rest, left, ctx))

    def _quadratic(self, which: list[int], matrix: Any, ctx: Context) -> Any:
        """``u^T M u``, of how far each of some variables is from its mean."""
        away = [self.xs[at].compute(ctx) - self.mus[at].compute(ctx) for at in which]
        total: Any = 0.0
        for i, one in enumerate(away):
            for j, other in enumerate(away):
                total = total + one * matrix[i, j] * other
        return total

    def generator_code(self, names: frozenset[str]) -> int:
        return -1 if names == frozenset(x.GetName() for x in self.xs) else 0

    def generate_event(self, code: int, rng: Any) -> dict[str, float]:
        """``generateEvent``: ``L z + mu`` - summed as ``TVectorD *= TMatrixD`` sums - until
        inside."""
        n = len(self.xs)
        while True:
            z = [rng.Gaus(0.0, 1.0) for _ in range(n)]
            drawn = []
            for i in range(n):
                total = 0.0
                for k in range(n):
                    total += self.lower[i, k] * z[k]
                drawn.append(total + self.mus[i].getVal())
            if all(x.getMin() <= v <= x.getMax() for x, v in zip(self.xs, drawn, strict=False)):
                return {x.GetName(): v for x, v in zip(self.xs, drawn, strict=False)}
