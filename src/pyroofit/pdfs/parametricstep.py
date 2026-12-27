"""``RooParametricStepFunction``: a binned density whose bin heights are parameters.

The first ``nBins - 1`` heights are its coefficients, and the last bin's height
is what remains of unit total area - ``(1 - sum_i coef_i * width_i) / width_last``
- so the shape minus its last step integrates to one.  Like ROOT's class, the
density is not normalised over the observable: its analytical integral answers
1 without a range name, and integrates the steps when a range is named.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..collections import as_list
from ..pdf import RooAbsPdf
from ..real import Context
from .basic import ref

__all__ = ["RooParametricStepFunction"]

#: ``RooCurve::relativeXEpsilon()``: how far either side of a step edge it is sampled.
SAMPLE_EPSILON = 1e-9


class RooParametricStepFunction(RooAbsPdf):
    """``RooParametricStepFunction``: a step density with free heights in its first bins."""

    def __init__(
        self,
        name: Any,
        title: Any,
        x: Any,
        coefList: Any,
        limits: Any,
        nBins: int = 1,
    ) -> None:
        super().__init__(name, title)
        self.x = self._proxy("x", ref(x))
        self.coefs = self._list_proxy("coefList", [ref(c) for c in as_list(coefList)])
        self._limits = [float(v) for v in np.asarray(limits, dtype=np.float64).ravel()]
        self._n_bins = int(nBins)
        if self._n_bins < 0:
            from .. import cout

            cout.line(
                f"RooParametricStepFunction::ctor({self.GetName()}) WARNING: nBins must be >=0, "
                "setting value to 0"
            )
            self._n_bins = 0

    def getnBins(self) -> int:
        """``getnBins()``: the number of bins the limits describe."""
        return self._n_bins

    def getLimits(self) -> Any:
        """``getLimits()``: the bin boundaries, in order."""
        return np.array(self._limits, dtype=np.float64)

    def _last_bin(self, coefs: list[Any]) -> Any:
        """``lastBinValue()``: the height of the last bin that makes the total area one."""
        total: Any = 0.0
        for j in range(1, self._n_bins):
            width = self._limits[j] - self._limits[j - 1]
            total = total + coefs[j - 1] * width
        width = self._limits[self._n_bins] - self._limits[self._n_bins - 1]
        return (1.0 - total) / width

    def compute(self, ctx: Context) -> Any:
        """``evaluate()``: the height of the bin ``x`` falls in, zero outside the limits."""
        if self._n_bins <= 0:
            values = np.asarray(self.x.compute(ctx), dtype=np.float64)
            if values.ndim == 0:
                return 0.0
            return np.zeros_like(values)
        coefs = [np.asarray(one.compute(ctx), dtype=np.float64) for one in self.coefs]
        values = np.asarray(self.x.compute(ctx), dtype=np.float64)
        scalar = values.ndim == 0
        xs = np.atleast_1d(values)
        inside = (xs >= self._limits[0]) & (xs < self._limits[self._n_bins])
        upper = np.asarray(self._limits[1 : self._n_bins + 1], dtype=np.float64)
        which = np.searchsorted(upper, xs, side="right")
        out = np.zeros(xs.shape, dtype=np.float64)
        for index in range(self._n_bins - 1):
            mask = inside & (which == index)
            if np.any(mask):
                out = np.where(mask, coefs[index], out)
        last_mask = inside & (which == self._n_bins - 1)
        if np.any(last_mask):
            last = self._last_bin(coefs)
            last = np.where(np.asarray(last) <= 0.0, 0.000001, last)
            out = np.where(last_mask, last, out)
        return float(out.reshape(-1)[0]) if scalar and out.size == 1 else out

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return frozenset([self.x.GetName()]) & names

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """``analyticalIntegral``: one without a range, the steps' area with one."""
        if self.x.GetName() not in names:
            return 0.0
        if not rng:
            return 1.0
        xmin = np.asarray(self.x.getMin(rng), dtype=np.float64)
        xmax = np.asarray(self.x.getMax(rng), dtype=np.float64)
        coefs = [np.asarray(one.compute(ctx), dtype=np.float64) for one in self.coefs]
        total: Any = 0.0
        for i in range(1, self._n_bins + 1):
            bin_value = coefs[i - 1] if i < self._n_bins else self._last_bin(coefs)
            low = self._limits[i - 1]
            high = self._limits[i]
            full = (low >= xmin) & (high <= xmax)
            inside = (low < xmin) & (high > xmax)
            lower = (low < xmin) & (high <= xmax) & (high > xmin)
            upper = (low >= xmin) & (high > xmax) & (low < xmax)
            width = (
                np.where(full, high - low, 0.0)
                + np.where(inside, xmax - xmin, 0.0)
                + np.where(lower, high - xmin, 0.0)
                + np.where(upper, xmax - low, 0.0)
            )
            total = total + bin_value * width
        return total

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: either side of every bin boundary, and the plot's ends."""
        if name != self.x.GetName():
            return None
        delta = (xhi - xlo) * SAMPLE_EPSILON
        hint = [xlo + delta, xhi - delta]
        for edge in self._limits:
            if edge - xlo > delta and xhi - edge > delta:
                hint += [edge - delta, edge + delta]
        return sorted(hint)
