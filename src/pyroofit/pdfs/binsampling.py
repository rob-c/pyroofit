"""``RooBinSamplingPdf``: a density averaged over its observable's bin, not taken at a point.

A fit to a histogram that takes the density at each bin's centre is biased wherever the density
curves inside a bin. ``IntegrateBins(precision)`` wraps the density in this one, whose value is
the density's integral over the bin divided by the bin's width. ROOT integrates with GSL's
adaptive 21-point Gauss-Kronrod rule; the rule is applied here to every bin at once, and only
the bins it did not settle are bisected one by one.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..kronrod import integrate, rules
from ..messages import ERROR, log
from ..pdf import RooAbsPdf
from ..real import Context

__all__ = ["RooBinSamplingPdf", "bin_sampled"]

#: ``ROOT::Math::IntegratorOneDimOptions``' default absolute tolerance and workspace.
ABSOLUTE, WORKSPACE = 1e-9, 1000


class RooBinSamplingPdf(RooAbsPdf):
    """``inputPdf`` averaged over ``observable``'s bins, to a relative precision ``epsilon``.

    Everything but the value is the input density's: its integrals, its expected events, its
    generator. It calls itself normalised because the density inside it is.
    """

    def __init__(
        self, name: Any, title: Any, observable: Any, inputPdf: Any, epsilon: float = 1e-4
    ) -> None:
        super().__init__(name, title)
        self.inner = self._proxy("inputPdf", inputPdf)
        self.binned = self._proxy("observable", observable)
        self._epsilon = float(epsilon)
        if not inputPdf.dependsOn(observable):
            raise ValueError(
                f"RooBinSamplingPDF({name}): The PDF {inputPdf.GetName()} needs to depend on "
                f"the observable {observable.GetName()}"
            )

    def pdf(self) -> Any:
        return self.inner

    def observable(self) -> Any:
        return self.binned

    def epsilon(self) -> float:
        return self._epsilon

    def compute(self, ctx: Context) -> Any:
        return self.value(ctx)

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The input density, normalised over ``nset``, averaged over each value's bin."""
        name = self.binned.GetName()
        here = np.asarray(ctx[name] if name in ctx else self.binned.getVal(), dtype=np.float64)
        edges = np.asarray(self.binned.getBinning().array(), dtype=np.float64)
        at = np.clip(np.searchsorted(edges, here, side="right") - 1, 0, len(edges) - 2)
        low, high = edges[at], edges[at + 1]

        def along(points: Any) -> Any:
            around = {k: v[..., None] if np.ndim(v) else v for k, v in ctx.items()}
            return self.inner.value({**around, name: points}, nset, rng)

        found, settled = rules(along, low, high, ABSOLUTE, self._epsilon)
        for index in np.argwhere(~settled):
            one = tuple(index)
            found[one] = self._bisected(ctx, one, (low[one], high[one]), (nset, rng))
        found = found / (high - low)
        return found if found.ndim else float(found)

    def _bisected(self, ctx: Context, at: Any, ends: Any, normal: Any) -> float:
        """The integral over one bin that the first rule was not enough for."""
        name = self.binned.GetName()
        given = {k: v[at] if np.ndim(v) else v for k, v in ctx.items()}
        return integrate(
            lambda x: self.inner.value({**given, name: x}, *normal),
            float(ends[0]), float(ends[1]), ABSOLUTE, self._epsilon, WORKSPACE,
        ).value  # fmt: skip

    def selfNormalized(self) -> bool:
        return True

    def isBinnedDistribution(self, obs: Any = None) -> bool:
        return True

    def bin_boundaries(self, name: str) -> Any:
        """The bins' edges, for a curve to be drawn - and a sum made - bin by bin."""
        if name != self.binned.GetName():
            return None
        return [float(edge) for edge in self.binned.getBinning().array()]

    # -- the input density's ------------------------------------------------------

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        return self.inner.fraction(names, ctx, nset, rng, norm_rng)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return frozenset(self.inner.analytic_names(names, rng))

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        return self.inner.analytic(names, ctx, rng)

    def createIntegral(self, iset: Any, *args: Any, **kwargs: Any) -> Any:
        return self.inner.createIntegral(iset, *args, **kwargs)

    def extendMode(self) -> int:
        return int(self.inner.extendMode())

    def expected(self, nset: Any, rng: Any = None, fit: bool = False) -> float:
        return float(self.inner.expected(nset, rng, fit))


def bin_sampled(pdf: Any, data: Any, precision: float) -> Any:
    """``RooBinSamplingPdf::create``: ``pdf`` averaged over the bins of ``data``'s variable, or
    ``pdf`` itself where it should not be - a negative ``precision``, a fit in more than one
    binned variable, or, with a precision of nought, data or a density that is no case for it."""
    if precision < 0:
        return pdf
    reals = [one for one in pdf.getObservables(data) if hasattr(one, "getBinning")]
    if not _wants_sampling(pdf, data, reals, precision):
        return pdf
    return RooBinSamplingPdf(
        f"{pdf.GetName()}_binSampling", pdf.GetTitle(), reals[0], pdf, precision or 1e-4
    )


def _wants_sampling(pdf: Any, data: Any, reals: list[Any], precision: float) -> bool:
    """Whether to average: in one binned variable, when asked to; and, left to RooFit, in the
    fit to a histogram of a density that is not one itself."""
    alone = sum(one.numBins() > 1 for one in reals) == 1
    if precision > 0:
        if not alone:
            log(pdf, ERROR, "Fitting", "Integration over bins was requested, but this is "
                "currently only implemented for 1-D fits.")  # fmt: skip
        return alone
    names = frozenset(one.GetName() for one in data.get())
    return alone and data.InheritsFrom("RooDataHist") and not pdf.isBinnedDistribution(names)
