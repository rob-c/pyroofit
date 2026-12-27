"""``RooFit::Detail::compileForNormSet``: a model made ready for one normalisation set.

RooFit's likelihoods, and a script that asks, work with a copy of a model in which every density
is already divided by its integral over the observables: whatever set the copy is then asked for,
its densities have the one it was made with. A density becomes the normalised one, a product of
densities a *fixed* one, and a function a copy whose products are fixed.

The two are not alike in RooFit, and are not here: a function finds its inputs by their names,
which a fixed product has kept and another normalised density has not, so the latter stays in it
as it was and is normalised over whatever set it is asked for; and asked for none, a function
takes both as they are, divided by nothing.
"""

from __future__ import annotations

from typing import Any

from .collections import as_list
from .customizer import redirect_by
from .pdf import RooAbsPdf
from .pdfs.prodpdf import RooProdPdf
from .real import Context, RooAbsReal

__all__ = ["RooNormalizedPdf", "compileForNormSet"]


class RooNormalizedPdf(RooAbsPdf):
    """A density divided by its integral over one set of variables, once and for all."""

    def __init__(self, pdf: Any, observables: Any, inside: bool = False) -> None:
        self._fixed = isinstance(pdf, RooProdPdf)
        items = as_list(observables)
        names = frozenset(one.GetName() for one in items)
        label = f"{pdf.GetName()}_over_{pdf.GetName()}_Int[{','.join(sorted(names))}]"
        name, title = (pdf.GetName(), pdf.GetTitle()) if self._fixed else (label, label)
        super().__init__(name, title)
        self.numerator = self._proxy("numerator", pdf)
        self._over = names & pdf.dependents()
        #: What the density does not depend on is integrated over all the same: its width.
        self._others = [one for one in items if one.GetName() not in self._over]
        #: Whether it is a function's input, which asked for no set takes it as it is.
        self._inside = inside

    def ClassName(self) -> str:
        return f"RooFit::Detail::Roo{'FixedProd' if self._fixed else 'Normalized'}Pdf"

    def compute(self, ctx: Context) -> Any:
        return self.numerator.compute(ctx) if self._inside else self._normalised(ctx)

    def _normalised(self, ctx: Context) -> Any:
        found = self.numerator.value(ctx, self._over)
        for one in () if self._fixed else self._others:
            found = found / (one.getMax() - one.getMin())
        return found

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The one value, whichever set is asked for."""
        return self._normalised(ctx) if nset else self.compute(ctx)


def compileForNormSet(arg: Any, normSet: Any) -> Any:
    """``arg`` for the observables ``normSet``: the original where there is nothing to make."""
    observables = as_list(normSet)
    if isinstance(arg, RooAbsPdf):
        return RooNormalizedPdf(arg, observables)
    return _function(arg, observables)


def _function(arg: Any, observables: list[Any]) -> Any:
    """A copy of the function ``arg`` whose products of densities are fixed ones."""
    if not isinstance(arg, RooAbsReal) or arg.isFundamental():
        return arg
    made = {
        id(one): RooNormalizedPdf(one, observables, inside=True)
        if isinstance(one, RooProdPdf)
        else one
        if isinstance(one, RooAbsPdf)
        else _function(one, observables)
        for one in arg.servers()
    }
    copied = arg.clone(arg.GetName())
    redirect_by(copied, lambda one: made.get(id(one), one))
    return copied
