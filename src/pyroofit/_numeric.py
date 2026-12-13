"""Quiet NumPy error-state guards and Richardson numerical derivatives."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = ["arithmetic_quiet", "quiet_arithmetic", "richardson", "richardson2", "richardson3"]

_QUIET = [False]
Array = Any


@contextlib.contextmanager
def quiet_arithmetic() -> Any:
    """One ``errstate`` around a whole minimisation."""
    was = _QUIET[0]
    _QUIET[0] = True
    try:
        with np.errstate(all="ignore"):
            yield
    finally:
        _QUIET[0] = was


def arithmetic_quiet(**how: str) -> Any:
    """The ``errstate`` guard for arithmetic that may raise."""
    return contextlib.nullcontext() if _QUIET[0] else np.errstate(**how)


def richardson(values: Callable[[float], Array], h: float) -> Array:
    """First derivative via Richardson extrapolation of steps ``h`` and ``h/2``."""
    d0 = values(h) - values(-h)
    d2 = values(h / 2) - values(-h / 2)
    return (1 / (2.0 * h)) * (8 * d2 - d0) / 3.0


def richardson_forward(values: Callable[[float], Array], h: float) -> Array:
    """First derivative from one side only: steps of ``h``'s quarters, backwards if negative."""
    f1, f2, f3, f4 = values(h / 4.0), values(h / 2.0), values((3.0 / 4.0) * h), values(h)
    return (
        (22.0 / 3.0) * (f4 - f3) - (62.0 / 3.0) * (f3 - f2) + (52.0 / 3.0) * (f2 - f1)
    ) / h


def richardson2(values: Callable[[float], Array], h: float) -> Array:
    """Second derivative via Richardson extrapolation."""
    f1, f2, f3 = values(h), values(0.0), values(-h)
    g1, g3 = values(h / 2), values(-h / 2)
    d0 = f3 - 2 * f2 + f1
    d2 = 4 * g3 - 8 * f2 + 4 * g1
    return (1 / (h * h)) * (4 * d2 - d0) / 3.0


def richardson3(values: Callable[[float], Array], h: float) -> Array:
    """Third derivative via Richardson extrapolation."""
    f1, f2, f3, f4 = values(2 * h), values(h), values(-h), values(-2 * h)
    g2, g3 = values(h / 2), values(-h / 2)
    d0 = 0.5 * f1 - f2 + f3 - 0.5 * f4
    d2 = 4 * f2 - 8 * g2 + 8 * g3 - 4 * f3
    return (1 / (h * h * h)) * (4 * d2 - d0) / 3.0
