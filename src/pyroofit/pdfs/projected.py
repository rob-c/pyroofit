"""``RooProjectedPdf``: a density integrated over some of its observables, a density of the rest.

``pdf.createProjection(y)`` is ``RooProjectedPdf("pdf_Proj[y]", ..., pdf,
y)``: at each point, the integral of ``pdf`` over ``y`` - normalised, as
RooFit normalises it, over ``y`` and the observables it is asked of, each
factor of a product its own way - so the projection of ``f(x, y)`` onto
``x`` is ``Int f dy / Int f dx dy``, a density of ``x`` already.
"""

from __future__ import annotations

from typing import Any

from ..collections import RooArgSet, as_list
from ..integration import announce, integral_name
from ..pdf import RooAbsPdf
from ..real import Context

__all__ = ["RooProjectedPdf", "projection"]


def _listed(names: frozenset[str]) -> str:
    return ",".join(sorted(names))


class RooProjectedPdf(RooAbsPdf):
    """``pdf`` integrated over ``intobs``."""

    def __init__(self, name: Any, title: Any, pdf: Any, intobs: Any) -> None:
        super().__init__(name, title)
        self.intpdf = self._proxy("!IntegratedPdf", pdf)
        self.projected_out = frozenset(one.GetName() for one in as_list(intobs))

    def dependents(self) -> frozenset[str]:
        """What the projection is a function of: the density's variables but those integrated."""
        return frozenset(self.intpdf.dependents()) - self.projected_out

    def getVariables(self, stripDisconnected: bool = True) -> RooArgSet:
        """The variables its value depends on: those integrated over only shape it, and a fit
        does not float them."""
        found = super().getVariables(stripDisconnected)
        return found.without(self.projected_out) if stripDisconnected else found

    def normalized_name(self, observables: Any, rng: Any = None) -> str:
        """``compileForNormSet``'s: a likelihood wraps the integral itself as a density."""
        over = self.projected_out | {one.GetName() for one in as_list(observables)}
        return (f"{integral_name(self.intpdf, self.projected_out, None)}_Norm"
                f"[{_listed(over)}]_wrapped_pdf")  # fmt: skip

    def announce_inner(self, names: frozenset[str], rng: Any) -> None:
        """The integrals its projection is made of, said as each is: a product's, joint or its
        factors' own, or the density's normalisation and then the projection itself."""
        whole = frozenset(names) | self.projected_out
        label = f"{integral_name(self.intpdf, self.projected_out, None)}_Norm[{_listed(whole)}]"
        self._announce_projection(whole, rng, label)

    def announce_compiled(self, names: frozenset[str], rng: Any) -> None:
        """A likelihood's copy is a ratio of two integrals, neither of them normalised."""
        whole = frozenset(names) | self.projected_out
        self._announce_projection(whole, rng, integral_name(self.intpdf, self.projected_out, None))

    def _announce_projection(self, whole: frozenset[str], rng: Any, label: str) -> None:
        if self.intpdf.InheritsFrom("RooProdPdf"):
            if not self.intpdf.announce_projection(self.projected_out, whole):
                factors = sorted(self.intpdf.pdfList(), key=self._stays)
                for factor in factors:  # those projected out first
                    announce(factor, whole & factor.dependents(), rng)
            return
        announce(self.intpdf, whole, rng)
        announce(self.intpdf, self.projected_out, rng, label=label, inner=False)

    def _stays(self, factor: Any) -> bool:
        return not self.projected_out & factor.dependents()

    def compute(self, ctx: Context) -> Any:
        """Its value of no observables, which is normalised too: over those projected out."""
        return self.value(ctx)

    def selfNormalized(self) -> bool:
        return True

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The density integrated over the variables projected out, normalised over them and
        ``nset`` - each factor of a product its own way, a conditional one over its own."""
        whole = (frozenset(nset or ()) & self.intpdf.dependents()) | self.projected_out
        return self.intpdf.fraction(self.projected_out, ctx, whole, None)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        """The projection's integral over ``names`` in ``rng``: the density's over them and
        the variables projected out together."""
        whole = frozenset(nset or ()) | self.projected_out
        over = frozenset(names) | self.projected_out
        return self.intpdf.fraction(over, ctx, whole, rng, norm_rng)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return frozenset(names) & self.dependents()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        over = frozenset(names) | self.projected_out
        return self.intpdf.fraction(over, ctx, over, rng)

    def printMetaArgs(self) -> str:
        return ""


def projection(pdf: Any, iset: Any) -> RooProjectedPdf:
    """``createProjection(iset)``: named ``pdf_Proj[y,z]``, as RooFit names it, and made from
    the integral its inputs are found with - said, if it is a numerical one."""
    over = frozenset(one.GetName() for one in as_list(iset))
    prepare = getattr(pdf, "prepare_projection", None)
    if prepare is not None:
        prepare(over)
    elif not pdf.InheritsFrom("RooProdPdf"):
        announce(pdf, over, inner=False)
    label = f"{pdf.GetName()}_Proj[{_listed(over)}]"
    return RooProjectedPdf(label, label, pdf, iset)
