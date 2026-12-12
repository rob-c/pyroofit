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

from .collections import as_list
from .functions import RooFormulaVar, RooProduct
from .printing import g
from .real import Context, RooAbsReal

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
        self._names = frozenset([x.GetName(), *(one.GetName() for one in self._nset)])

    def mean(self, *_: Any) -> Any:
        """The moment a central one is taken about, or none."""
        return self._mean

    def _about_mean(self) -> Any:
        self._mean = make_moment(self.func, self.x, self._nset or None, 1)
        return self._mean

    def _ratio(self, weighted: Any, ctx: Context) -> Any:
        """The integral of ``weighted`` over the function's own."""
        if self.func.isBinnedDistribution(self._names):
            config = weighted.specialIntegratorConfig(True)
            for method in (config.method1D(), config.method2D(), config.methodND()):
                method.setLabel("RooBinIntegrator")
        own = self.func.integrate(self._names, ctx)
        return weighted.integrate(self._names, ctx) / own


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
