"""A Markov chain's points binned as ROOT's sparse histogram bins them: only the bins it visits.

``MCMCInterval::SetUseSparseHist`` is for chains in more parameters than a full histogram has
room for. Its bins are numbered in the order the chain first comes to them, which is what
decides between bins of one weight; each bin's weight is single precision, as ``THnSparseF``'s
is; and the bins are even, whatever the parameters' own binnings are.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["SparseBins"]


class SparseBins:
    """The bins a chain has visited since its burn-in: their centres, and their weights."""

    def __init__(self, axes: list[Any], chain: Any, start: int) -> None:
        self._names = [one.GetName() for one in axes]
        self._shape = [(one.numBins(), one.getMin(), one.getMax()) for one in axes]
        self._at: dict[tuple[int, ...], int] = {}
        self.weights: list[float] = []
        self.total = 0.0
        columns = [chain.values(name, start) for name in self._names]
        for point, weight in zip(zip(*columns, strict=True), chain.weights(start), strict=True):
            self._fill(point, float(weight))
        self.centres = [self._centre(cell) for cell in self._at]

    def _fill(self, point: Any, weight: float) -> None:
        at = self._at.setdefault(self._cell(point), len(self.weights))
        if at == len(self.weights):
            self.weights.append(0.0)
        self.weights[at] = float(np.float32(self.weights[at] + weight))
        self.total += weight

    def _cell(self, point: Any) -> tuple[int, ...]:
        """``TAxis::FindBin`` along each axis: 0 and one past the last are outside of it."""
        found = []
        for x, (bins, low, high) in zip(point, self._shape, strict=True):
            inside = 1 + int(bins * (x - low) / (high - low))
            found.append(0 if x < low else inside if x < high else bins + 1)
        return tuple(found)

    def _centre(self, cell: tuple[int, ...]) -> tuple[float, ...]:
        centre = []
        for at, (bins, low, high) in zip(cell, self._shape, strict=True):
            width = (high - low) / bins
            centre.append(low + (at - 1) * width + 0.5 * width)
        return tuple(centre)

    def weight_at(self, point: Any) -> float:
        """What is in the bin a point - a set of the parameters - is in: nothing, if the chain
        never was."""
        at = self._at.get(self._cell([point.getRealValue(name) for name in self._names]))
        return 0.0 if at is None else self.weights[at]
