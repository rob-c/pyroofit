"""1-D minimisation, root-finding, and adaptive quadrature over ``pymaths.quad``."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from pymaths.quad.kronrod import DBL_MIN
from pymaths.quad.minimize1d import BrentMinimizer
from pymaths.quad.qags import qags
from pymaths.quad.rootfinder import root_by_scan
from pymaths.quad.roots import brent_root

__all__ = [
    "DBL_MIN",
    "BrentMinimizer1D",
    "brent_root",
    "brent_root_finder",
    "qags",
    "use_rootfinder_module",
]

_ROOTFINDER_MOD: Any = None


def use_rootfinder_module(module: Any) -> None:
    """Install host rootfinder module so host monkeypatches apply seamlessly."""
    global _ROOTFINDER_MOD
    _ROOTFINDER_MOD = module


class BrentMinimizer1D:
    """``ROOT::Math::BrentMinimizer1D`` over :class:`pymaths.quad.minimize1d.BrentMinimizer`."""

    def __init__(self) -> None:
        self._inner = BrentMinimizer()

    def SetFunction(self, f: Callable[[float], float], xlow: float, xup: float) -> None:
        self._inner.set_function(f, xlow, xup)

    def SetNpx(self, npx: int) -> None:
        self._inner.set_npx(int(npx))

    def Minimize(self, maxIter: int, absTol: float = 1e-8, relTol: float = 1e-10) -> bool:
        return bool(self._inner.minimize(maxIter, absTol, relTol))

    def XMinimum(self) -> float:
        return float(self._inner.x_minimum())

    def FValMinimum(self) -> float:
        return float(self._inner.f_value_minimum())

    def Status(self) -> int:
        return int(self._inner.status())


def brent_root_finder(
    fn: Callable[[float], float],
    low: float,
    high: float,
    npx: int = 100,
    max_iter: int = 100,
    abs_tol: float = 1e-8,
    rel_tol: float = 1e-10,
) -> tuple[bool, float]:
    """``BrentRootFinder::Solve`` over :func:`pymaths.quad.rootfinder.root_by_scan`."""
    if _ROOTFINDER_MOD is not None:
        ok, root = _ROOTFINDER_MOD.brent_root_finder(fn, low, high, npx, max_iter, abs_tol, rel_tol)
        return bool(ok), float(root)
    found = root_by_scan(fn, low, high, npx, max_iter, abs_tol, rel_tol)
    if found.ok:
        return True, float(found.root)
    missing = found.missing
    if missing is not None and missing.where in ("grid", "interval"):
        if missing.where == "grid":
            where = "Info in <ROOT::Math::BrentMethods::MinimStep>: "
            sys.stderr.write(
                f"{where}Grid search failed to find a root in the  interval \n{where}xmin = "
                f"{missing.low:.6g} xmax = {missing.high:.6g} npts = {missing.npx}\n"
            )
        sys.stderr.write(
            "Error in <ROOT::Math::BrentRootFinder>: Interval does not contain a root\n"
        )
        return False, 0.0
    sys.stderr.write("Error in <ROOT::Math::BrentRootFinder::Solve>: Search didn't converge\n")
    return False, float(found.root)
