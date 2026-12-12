"""``TGraph``'s accessors for RooFit's curves and points: ``GetPointX(i)``, ``GetErrorYlow(i)``.

A ``RooCurve`` and a ``RooHist`` are graphs in ROOT, and scripts read their points back as
a graph's; these are the few calls they make, over the engine's own graph.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["GraphAccess"]


def _getter(core: str, key: str) -> Any:
    def get(self: Any) -> Any:
        return self._core[core][key]

    return get


def _setter(core: str, key: str) -> Any:
    def put(self: Any, value: Any) -> None:
        self._core[core][key] = value

    return put


#: The line, fill and marker attributes a graph has, by the words its accessors end in.
ATTRIBUTES = {
    f"{what}{one}": (f"TAtt{what}", f"f{what}{one}")
    for what, every in (
        ("Line", ("Color", "Style", "Width")),
        ("Fill", ("Color", "Style")),
        ("Marker", ("Color", "Style", "Size")),
    )
    for one in every
}


class GraphAccess:
    """``GetN``, ``GetX``/``Y``, ``GetPointX``/``Y``, the four error accessors, and the
    attributes' - ``GetLineColor()``, ``SetMarkerSize(0.5)``."""

    x: Any
    y: Any
    members: Any

    def GetN(self) -> int:
        return len(self.x)

    def GetX(self) -> Any:
        """``GetX()``: every point's place, as an array."""
        return np.asarray(self.x)

    def GetY(self) -> Any:
        return np.asarray(self.y)

    def GetPointX(self, i: int) -> float:
        return float(self.x[i])

    def GetPointY(self, i: int) -> float:
        return float(self.y[i])

    def _error(self, key: str, i: int) -> float:
        found = self.members.get(key)
        return float(np.asarray(found)[i]) if found is not None else 0.0

    def GetErrorXlow(self, i: int) -> float:
        return self._error("fEXlow", i)

    def GetErrorXhigh(self, i: int) -> float:
        return self._error("fEXhigh", i)

    def GetErrorYlow(self, i: int) -> float:
        return self._error("fEYlow", i)

    def GetErrorYhigh(self, i: int) -> float:
        return self._error("fEYhigh", i)


for _word, _where in ATTRIBUTES.items():
    setattr(GraphAccess, f"Get{_word}", _getter(*_where))
    setattr(GraphAccess, f"Set{_word}", _setter(*_where))
