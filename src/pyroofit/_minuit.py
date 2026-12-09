"""Minuit2 interface and contour helper for ``pyroofit``."""

from __future__ import annotations

import sys
from typing import Any

__all__ = ["contour", "iminuit"]


def iminuit() -> Any:
    """Return the pure-Python ``pyminuit`` facade module."""
    import pyminuit as module

    return module


def contour(minuit: Any, ix: int, iy: int, npoints: int) -> list[Any] | None:
    """``Minuit2Minimizer::Contour``: ``MnContours`` at the minimum's own error level."""
    from pyminuit.core import MnContours

    if not minuit.fmin.is_valid:
        sys.stderr.write(
            "Error in <Minuit2>: Minuit2Minimizer::Contour Invalid function minimum\n"
        )
        return None
    found = MnContours(minuit._fcn, minuit._fmin._src, minuit.strategy)(ix, iy, npoints)
    if len(found[2]) != npoints:
        sys.stderr.write(
            "Error in <Minuit2>: Minuit2Minimizer::Contour Invalid result from MnContours\n"
        )
        return None
    return list(found[2])
