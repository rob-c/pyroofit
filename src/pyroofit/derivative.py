"""``RooDerivative``: a function's first, second or third derivative by one of its variables.

RooFit takes it numerically, with ``ROOT::Math::RichardsonDerivator`` and a
step of ``eps``: central differences of the step and of half of it,
combined so their leading errors cancel - ROOT 6.40's to the bit. Within a step
of an end of the variable's range a first derivative is taken from the other
side alone, and a higher one refused. ``getVal`` leaves the variable at the last
point: half a step below where it was, or a whole one from the end.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyroofit._numeric import richardson, richardson2, richardson3, richardson_forward

from .collections import as_list
from .messages import ERROR, log
from .real import Context, RooAbsReal

__all__ = ["Differences", "RooDerivative", "make_derivative"]

#: The higher orders' Richardson combinations.
ORDERS = {2: richardson2, 3: richardson3}


class Differences:
    """Finite differences by a variable, in steps that stay inside its range."""

    def __init__(self, var: Any, eps: float) -> None:
        self.eps = float(eps)
        self._low, self._high = float(var.getMin()), float(var.getMax())

    def sides(self, at: Any) -> tuple[Any, Any]:
        """Whether a step would pass the range's lower end, and its upper."""
        low, high = at - self._low < self.eps, self._high - at < self.eps
        if np.any(low & high):
            raise RuntimeError(
                "error in numerical derivator: 2 * epsilon is larger than the variable range!"
            )
        return low, high

    def first(self, values: Any, at: Any) -> Any:
        """The first derivative at ``at`` of what ``values`` gives for each step from there."""
        low, high = self.sides(np.asarray(at, dtype=np.float64))
        found = richardson(values, self.eps)
        if np.any(low):
            found = np.where(low, richardson_forward(values, self.eps), found)
        if np.any(high):
            found = np.where(high, richardson_forward(values, -self.eps), found)
        return found

    def higher(self, order: int, values: Any, at: Any) -> Any:
        """The second or third, which need both sides unless the function is constant there."""
        low, high = self.sides(np.asarray(at, dtype=np.float64))
        ended = low | high
        if not np.any(ended):
            return ORDERS[order](values, self.eps)
        moved = np.where(low, values(self.eps), values(-self.eps))
        if np.any(ended & (np.abs(moved - values(0.0)) > np.finfo(np.float64).eps)):
            raise RuntimeError(
                "error in numerical derivator: variable value is to close to limits to compute "
                "finite differences"
            )
        return np.where(ended, 0.0, ORDERS[order](values, self.eps))


class RooDerivative(RooAbsReal):
    """``d^n func / dx^n`` at the variables' values: ``(func, x, order, eps)``, or with the set
    ``func`` is normalised over before the order."""

    def __init__(self, name: Any, title: Any, func: Any, x: Any, nset: Any = None,
                 order: Any = None, eps: float = 0.001) -> None:  # fmt: skip
        super().__init__(name, title)
        if isinstance(nset, int):
            nset, order, eps = None, nset, eps if order is None else order
        order = 1 if order is None else order
        if int(order) not in (1, 2, 3):
            raise ValueError(f"RooDerivative::ctor({name}) ERROR, derivation order must be 1, 2 "
                             f"or 3")  # fmt: skip
        self._normalising = self._list_proxy("nset", as_list(nset or []))
        self.func = self._proxy("function", func)
        self.x = self._proxy("x", x)
        self._order, self._eps = int(order), float(eps)

    def order(self) -> int:
        return self._order

    def eps(self) -> float:
        return self._eps

    def setEps(self, eps: float) -> None:
        self._eps = float(eps)

    def compute(self, ctx: Context) -> Any:
        name = self.x.GetName()
        at = np.asarray(ctx.get(name, self.x.getVal()), dtype=np.float64)
        nset = frozenset(one.GetName() for one in self._normalising) or None

        def values(step: float) -> Any:
            moved = dict(ctx)
            moved[name] = at + step
            return np.asarray(self.func.value(moved, nset), dtype=np.float64)

        steps = Differences(self.x, self._eps)
        try:
            if self._order == 1:
                return steps.first(values, at)
            return steps.higher(self._order, values, at)
        except RuntimeError as error:
            log(self, ERROR, "Eval", str(error))
            raise

    def getVal(self, nset: Any = None) -> float:
        found = super().getVal(nset)
        here = self.x.getVal()  # and then where the differences looked last
        low, high = Differences(self.x, self._eps).sides(np.float64(here))
        last = self._eps if low else -self._eps if high else -self._eps / 2
        self.x.setVal(here + last)
        return found


def make_derivative(func: Any, obs: Any, args: tuple[Any, ...]) -> RooDerivative:
    """``derivative(obs, [normSet], order=1, eps=0.001)``, named as ROOT 6.40 names it."""
    nset = args[0] if args and not isinstance(args[0], (int, float)) else None
    numbers = [float(a) for a in args if isinstance(a, (int, float))]
    order, eps = (int(numbers[0]) if numbers else 1), (numbers[1] if len(numbers) > 1 else 0.001)
    name = f"{func.GetName()}_DERIV_{order}{obs.GetName()}"  # ROOT 6.40's, the order in it
    title = f"{order}Derivative of {func.GetName()} w.r.t {obs.GetName()} "
    return RooDerivative(name, title, func, obs, nset, order, eps)
