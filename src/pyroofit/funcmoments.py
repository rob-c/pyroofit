"""``RooAbsMoment``: the moments of a function over one of its variables, each a function itself.

``gauss.mean(x)`` and ``gauss.sigma(x)`` are functions of ``gauss``'s parameters: the integral
over ``x`` of ``x`` - or of its squared distance from the mean - times the function, over the
function's own integral. The integrals are the ones RooFit makes, from the same product nodes,
because what is built on a moment (:mod:`.pdfs.momentmorph`) prints digits their rounding
reaches.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .arg import integral_key
from .collections import as_list
from .functions import NormalisedOver, RooFormulaVar, RooProduct
from .numintconfig import by_bins
from .printing import g
from .real import Context, RooAbsReal, names_in

__all__ = ["RooAbsMoment", "RooFirstMoment", "RooMoment", "RooSecondMoment", "make_moment"]


class RooAbsMoment(RooAbsReal):
    """What the moments share: a function, the variable, and those integrated along with it."""

    def __init__(
        self, name: Any, title: Any, func: Any, x: Any, nset: Any, order: int, root: bool
    ) -> None:
        super().__init__(name, title)
        self.func = self._proxy("function", func)
        self.x = self._proxy("x", x)
        self.order, self.root = int(order), bool(root)
        self._nset = as_list(nset)
        self._mean: Any = None
        self._begin()
        self._names = frozenset([x.GetName(), *(one.GetName() for one in self._nset)])

    def mean(self, *_: Any) -> Any:
        """The moment a central one is taken about, or none."""
        return self._mean

    def _about_mean(self) -> Any:
        self._mean = make_moment(self.func, self.x, self._nset or None, 1)
        return self._mean

    def _begin(self) -> None:
        """Nothing integrated yet, as of a moment just made or just copied."""
        self._last: tuple[Any, Any] = (None, None)
        self._announced = False
        self._scaled: Any = None

    def _copy_constructed(self) -> None:
        self._begin()

    def _ratio(self, weighted: Any, ctx: Context) -> Any:
        """The integral of ``weighted`` over the function's own, made again only when something
        it depends on has moved: a morph of fixed shapes asks for it at every step of a fit."""
        if self.func.isBinnedDistribution(self._names):
            by_bins(weighted, 1, 2, 3)
        key = integral_key(self.func, self._names, ctx, None)
        if key is not None and key == self._last[0]:
            return self._last[1]
        found = self._integral(self._normalised(weighted), ctx) / self._own(weighted, ctx)
        self._last, self._announced = (key, found), True
        return found

    def _normalised(self, weighted: Any) -> Any:
        """``weighted`` with the density in it normalised, as ``RooRealIntegral`` has it given a
        set - if it is integrated numerically, and the scale can tell: a cubature that runs out
        of evaluations does so in other places when its errors, mere rounding, are others."""
        from .integration import closed_names

        if not self._nset or closed_names(weighted, self._names, None):
            return weighted
        if self._scaled is None:
            self._scaled = NormalisedOver(weighted, names_in(self._nset))
        return self._scaled

    def _own(self, weighted: Any, ctx: Context) -> Any:
        """The function's own integral, on the scale of the other."""
        self._announce(self.func)
        if self._normalised(weighted) is weighted:
            return self.func.integrate(self._names, ctx)
        return self.func.fraction(self._names, ctx, names_in(self._nset), None)

    def _integral(self, func: Any, ctx: Context) -> Any:
        self._announce(func)
        return func.integrate(self._names, ctx)

    def _announce(self, func: Any) -> None:
        """``RooRealIntegral``'s word on one of the two, the first time it is made."""
        from .integration import announce

        if not self._announced:
            over = ",".join(one.GetName() for one in self._nset)
            label = f"{func.GetName()}_Int[{over}]_Norm[{over}]" if over else None
            announce(func, self._names, label=label)


class RooFirstMoment(RooAbsMoment):
    """The mean."""

    def __init__(self, name: Any, title: Any, func: Any, x: Any, nset: Any = None) -> None:
        super().__init__(name, title, func, x, nset, 1, False)
        self._weighted = RooProduct(f"{name}_product", f"{name}_product", [x, func])

    def compute(self, ctx: Context) -> Any:
        return self._ratio(self._weighted, ctx)


class RooSecondMoment(RooAbsMoment):
    """The mean square, or - ``central`` - the variance, or its root.

    The variance is taken about the mean as it was when this was made, to the six digits RooFit
    writes it in a formula with, and what the mean has moved since is taken off afterwards.
    """

    def __init__(
        self, name: Any, title: Any, func: Any, x: Any, nset: Any = None,
        central: bool = False, root: bool = False,
    ) -> None:  # fmt: skip
        super().__init__(name, title, func, x, nset, 2, root)
        product = f"{name}_product"
        self._offset = 0.0
        if central:
            self._offset = float(self._about_mean().getVal())
            formula = f"std::pow((@0-{g(self._offset)}),2) * @1"
            self._weighted: Any = RooFormulaVar(product, formula, [x, func])
        else:
            self._weighted = RooProduct(product, product, [x, x, func])

    def compute(self, ctx: Context) -> Any:
        found = self._ratio(self._weighted, ctx)
        if self._mean is not None:
            moved = self._mean.compute(ctx) - self._offset
            found = found - moved * moved
        return np.sqrt(found) if self.root else found


class RooMoment(RooAbsMoment):
    """A moment of any order."""

    def __init__(
        self, name: Any, title: Any, func: Any, x: Any, nset: Any, order: int,
        central: bool = False, root: bool = False,
    ) -> None:  # fmt: skip
        super().__init__(name, title, func, x, nset, order, root)
        product = f"{name}_product"
        if central:
            self._weighted = RooFormulaVar(
                product, f"pow((@0-@1),{self.order})*@2", [x, self._about_mean(), func]
            )
        else:
            self._weighted = RooFormulaVar(product, f"pow(@0,{self.order})*@1", [x, func])

    def compute(self, ctx: Context) -> Any:
        found = self._ratio(self._weighted, ctx)
        return np.power(found, 1.0 / self.order) if self.root else found


def make_moment(
    func: Any, x: Any, nset: Any, order: int, central: bool = False, root: bool = False
) -> Any:
    """``RooAbsReal::moment``: the class for the order, named as RooFit names it."""
    kind = f"{order}{'C' if central else ''}"
    name = f"{func.GetName()}_MOMENT_{kind}_{x.GetName()}"
    title = (f"{'Central ' if central else ''}Moment of order {order} of {func.GetName()} w.r.t "
             f"{x.GetName()} ")  # fmt: skip
    if order == 1:
        return RooFirstMoment(name, title, func, x, nset)
    if order == 2:
        return RooSecondMoment(name, title, func, x, nset, central, root)
    return RooMoment(name, title, func, x, nset, order, central, root)
