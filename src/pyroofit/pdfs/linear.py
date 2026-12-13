"""``RooLinearCombination``: functions added with fixed numbers for coefficients.

It is what a morphing function's sample weights are: each a row of an inverted
matrix times the polynomials of the couplings. Those terms can be large and
nearly cancel, so RooFit adds them from the smallest to the largest with a
compensated sum, and the last digits of a weight are that sum's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..collections import as_list
from ..printing import g
from ..real import Context, RooAbsReal, merge_hints

__all__ = ["RooLinearCombination"]


def _compensated(terms: Any) -> Any:
    """``KahanSum::Accumulate`` over the first axis, of the terms sorted by magnitude."""
    rows = np.take_along_axis(terms, np.argsort(np.abs(terms), axis=0, kind="stable"), axis=0)
    total = np.zeros(rows.shape[1:])
    carry = np.zeros(rows.shape[1:])
    for row in rows:
        corrected = row - carry
        added = total + corrected
        carry = (added - total) - corrected
        total = added
    return total


class RooLinearCombination(RooAbsReal):
    """``c1 f1 + c2 f2 + ...``, the coefficients plain numbers."""

    def __init__(self, name: Any, coefficients: Any = (), funcs: Any = ()) -> None:
        super().__init__(name, name)
        self._given = [float(one) for one in coefficients]
        self.terms = self._list_proxy("actualVars", as_list(funcs))

    def getCoefficient(self, idx: int) -> float:
        return self._given[int(idx)]

    def setCoefficient(self, idx: int, c: float) -> None:
        self._given[int(idx)] = float(c)

    def compute(self, ctx: Context) -> Any:
        if not self._given:
            return 0.0
        each = [c * np.asarray(one.compute(ctx), dtype=np.float64)
                for c, one in zip(self._given, self.terms, strict=True)]  # fmt: skip
        return _compensated(np.stack(np.broadcast_arrays(*each)))

    def printArgs(self) -> str:
        words = [f"{'+' if c > 0 and i > 0 else ''}{g(c)}*{one.GetTitle()}"
                 for i, (c, one) in enumerate(zip(self._given, self.terms, strict=True))]
        return f"[{''.join(words)}]"

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: where its terms jump."""
        return merge_hints(one.plot_sampling_hint(name, xlo, xhi) for one in self.terms)
