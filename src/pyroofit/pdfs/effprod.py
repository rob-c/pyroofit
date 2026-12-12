"""``RooEffProd``: a density times an efficiency, normalised again.

``RooEffProd("m", "m", pdf, eff)`` is ``eff(x) * pdf(x)``, normalised
numerically, as RooFit has no closed form for it. Its events are the
density's own, each kept with the efficiency's probability, as
``RooEffGenContext`` keeps them: the density draws an event, a uniform
number below the efficiency keeps it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..generation.contexts import Context, context_for
from ..pdf import RooAbsPdf
from ..real import Context as Values
from ..rng import generator

__all__ = ["RooEffProd"]


class RooEffProd(RooAbsPdf):
    """A density times an efficiency function."""

    #: ``RooEffGenContext`` draws the density's own events: no copy of the product is
    #: normalised to generate it, nor announced.
    generated_unnormalised = True

    def __init__(self, name: Any, title: Any, inPdf: Any, inEff: Any) -> None:
        super().__init__(name, title)
        self.pdf = self._proxy("pdf", inPdf)
        self.eff = self._proxy("eff", inEff)
        #: The normalisation set in force, and its range: see :meth:`_normalising`.
        self._over: tuple[frozenset[str], Any] = (frozenset(), None)

    def compute(self, ctx: Values) -> Any:
        """The efficiency times the density, each density among them normalised over what the
        product is being normalised over, if it is."""
        over, rng = self._over
        return self.eff.value(ctx, over, rng) * self.pdf.value(ctx, over, rng)

    def value(self, ctx: Values, nset: Any = None, rng: Any = None) -> Any:
        with self._normalising(nset, rng):
            return super().value(ctx, nset, rng)

    def norm(self, ctx: Values, nset: Any, rng: Any = None) -> Any:
        with self._normalising(nset, rng):
            return super().norm(ctx, nset, rng)

    def fraction(self, names: frozenset[str], ctx: Values, nset: Any, rng: Any,
                 norm_rng: Any = None) -> Any:  # fmt: skip
        with self._normalising(nset, norm_rng):
            return super().fraction(names, ctx, nset, rng, norm_rng)

    @contextmanager
    def _normalising(self, nset: Any, rng: Any) -> Iterator[None]:
        """RooFit's proxies hand the density over normalised, when the product has a normalisation
        set, and the efficiency too when it is a density itself, as ``BernsteinCorrection``'s is.
        That is a constant, which the product's own integral takes out again - but that
        integral is numerical, and stops when it has changed by less than a fixed amount: an
        integrand of another scale stops it at another step, and a fit follows."""
        before, self._over = self._over, (frozenset(nset or ()), rng)
        try:
            yield
        finally:
            self._over = before

    def gen_context(self, names: frozenset[str]) -> Any:
        return EfficiencyContext(self, names)


class EfficiencyContext(Context):
    """``RooEffGenContext``: the density's events, each kept with the efficiency's chance."""

    def __init__(self, pdf: RooEffProd, names: frozenset[str]) -> None:
        super().__init__(pdf, names)
        self.inner = context_for(pdf.pdf, names)

    def event(self, remaining: int) -> dict[str, float]:
        while True:
            found = self.inner.event(remaining)
            for name, value in found.items():
                self.pdf.variable(name).load_value(value)
            if float(self.pdf.eff.getVal()) > generator().Rndm():
                return found
