"""``RooRealSumPdf``: a density that is a sum of functions times coefficients, normalised as a
whole.

Unlike a :class:`~.addpdf.RooAddPdf` of densities, the terms are functions -
amplitudes, histograms - that need not be positive nor normalised; the
sum is normalised by its integral, each term's integrated its own way.
``RooRealSumFunc`` is the same sum as a function, which nothing normalises.
"""

from __future__ import annotations

from typing import Any

from pymaths.contraction import fmuladd

from ..collections import alternated, as_list
from ..pdf import CAN_BE_EXTENDED, CAN_NOT_BE_EXTENDED, RooAbsPdf
from ..real import Context, RooAbsReal
from ..selection import active

__all__ = ["RooRealSumFunc", "RooRealSumPdf"]


class _Sum(RooAbsReal):
    """The functions, their coefficients, and the sum of them: what both classes are."""

    def _sum_of(self, funcs: Any, coefs: Any) -> None:
        self.funcs = self._list_proxy("!funcList", as_list(funcs))
        self.coefs = self._list_proxy("!coefList", as_list(coefs))

    def servers(self) -> list[Any]:
        """The functions and their coefficients in turn, as RooFit adds them to the list."""
        return alternated(self.funcs, list(self.coefs))

    def _coefficients(self, ctx: Context) -> list[Any]:
        values = [c.compute(ctx) for c in self.coefs]
        if len(values) < len(self.funcs):
            values.append(1.0 - sum(values))
        return values

    def compute(self, ctx: Context) -> Any:
        total: Any = 0.0
        for coef, func in zip(self._coefficients(ctx), self.funcs, strict=False):
            if active(func):  # RooRealSumPdf::evaluate adds only the components selected
                total = fmuladd(func.compute(ctx), coef, total)
        return total

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: a sum jumps wherever any of its terms does."""
        from ..real import merge_hints

        return merge_hints(one.plot_sampling_hint(name, xlo, xhi) for one in self.funcs)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return names

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        total: Any = 0.0
        for coef, func in zip(self._coefficients(ctx), self.funcs, strict=False):
            if not active(func):
                continue
            part = names & func.dependents()
            term = func.integrate(part, ctx, rng) if part else func.compute(ctx)
            if part != names:
                term = term * self._left_out(names - part, rng)
            total = fmuladd(term, coef, total)
        return total

    def _left_out(self, names: frozenset[str], rng: Any) -> float:
        """The volume of integration variables a term leaves out: a constant's integral over them.

        ``RooRealSumPdf`` integrates each term over the requested variables with
        ``func->createIntegral(analVars, rangeName)``. A term such as ``one`` in a polynomial
        does not depend on the observable, and its integral is its value times that variable's
        range width - not its value, which would shorten the polynomial's normalisation.
        """
        width = 1.0
        for name in names:
            var = self.variable(name)
            if hasattr(var, "getMin"):
                width *= float(var.getMax(rng) - var.getMin(rng))
            else:
                width *= float(len(var.states()))
        return width

    def announce_inner(self, names: frozenset[str], rng: Any) -> None:
        """Each term's integral, made - and, where numerical, said - as the sum's is made: of
        the terms a plot of some components draws, when it is that plot's projection. A sum
        told to be integrated numerically - HistFactory's - is as a whole, and makes none."""
        from ..channelnames import made_before
        from ..integration import announce

        if self.getForceNumInt():
            return
        with made_before():
            for func in self.funcs:
                part = frozenset(names) & func.dependents()
                if part and active(func):
                    announce(func, part, rng)

    def bin_boundaries(self, name: str) -> Any:
        """``binBoundaries``: every term's boundaries, merged."""
        found: set[float] = set()
        for func in self.funcs:
            edges = getattr(func, "bin_boundaries", lambda _n: None)(name)
            found |= set(edges or ())
        return sorted(found) or None

    def isBinnedDistribution(self, obs: Any = None) -> bool:
        from .histfactory import _binned

        return _binned(self.funcs, obs)

    def printMetaArgs(self) -> str:
        parts = [
            f"{c.GetName()} * {f.GetName()}" for c, f in zip(self.coefs, self.funcs, strict=False)
        ]
        if len(self.funcs) > len(self.coefs):
            parts.append(f"[%] * {self.funcs[len(self.coefs)].GetName()}")
        return " + ".join(parts) + " "


class RooRealSumFunc(_Sum):
    """``c1 f1 + c2 f2 + ...``, or with one coefficient fewer, the last ``1 - sum``."""

    def __init__(self, name: Any, title: Any, funcs: Any, coefs: Any) -> None:
        super().__init__(name, title)
        self._sum_of(funcs, coefs)


class RooRealSumPdf(_Sum, RooAbsPdf):
    """The sum as a density, normalised as a whole."""

    def __init__(
        self, name: Any, title: Any, funcs: Any, coefs: Any, extended: bool = False
    ) -> None:
        super().__init__(name, title)
        self._sum_of(funcs, coefs)
        self._extended = bool(extended)

    def extendMode(self) -> int:
        return CAN_BE_EXTENDED if self._extended else CAN_NOT_BE_EXTENDED

    def expected(self, nset: Any, rng: Any = None, fit: bool = False) -> float:
        """``getNorm(nset)``: the integral a normalised value divides by - made, and said, the
        first time, as the normalisation cache makes it."""
        names = frozenset(nset or ())
        if names and not fit and not rng:
            self._announce_norm(names & self.dependents())
        return float(self.norm({}, names, rng))
