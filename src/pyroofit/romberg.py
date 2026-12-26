"""``RooRombergIntegrator``: Romberg integration over a ``RooRealBinding``.

The refinement, the Wynn-epsilon extrapolation and the convergence test follow
``RooRombergIntegrator.cxx`` step for step, so a ``RooRombergIntegrator`` made
over a binding gives the same numbers as ROOT's.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

import numpy as np

from .messages import WARNING, log

__all__ = ["RooRombergIntegrator"]

#: How many refinements the extrapolation looks back over.
N_POINTS = 5


def _extrapolate(n: int, h: list[float], s: list[float]) -> tuple[float, float]:
    """Neville's extrapolation of the last five refinements to a step of zero."""
    xa = h[n - N_POINTS : n + 1]
    ya = s[n - N_POINTS : n + 1]
    ns = 1
    dif = abs(xa[1])
    c = [0.0] * (N_POINTS + 1)
    d = [0.0] * (N_POINTS + 1)
    for i in range(1, N_POINTS + 1):
        dift = abs(xa[i])
        if dift < dif:
            ns = i
            dif = dift
        c[i] = ya[i]
        d[i] = ya[i]
    extrap_value = ya[ns]
    ns -= 1
    extrap_error = 0.0
    for m in range(1, N_POINTS):
        for i in range(1, N_POINTS - m + 1):
            ho = xa[i]
            hp = xa[i + m]
            w = c[i + 1] - d[i]
            den = ho - hp
            if den == 0.0:
                raise RuntimeError("RooRombergIntegrator::extrapolate: internal error")
            den = w / den
            d[i] = hp * den
            c[i] = ho * den
        if 2 * ns < (N_POINTS - m):
            extrap_error = c[ns + 1]
        else:
            extrap_error = d[ns]
            ns -= 1
        extrap_value += extrap_error
    return extrap_value, extrap_error


def _sum_in_order(values: Any) -> float:
    """The values added left to right, as C++'s ``for`` loop adds them."""
    if len(values) < 8:
        total = 0.0
        for one in values:
            total += float(one)
        return total
    return float(np.cumsum(values, dtype=np.float64)[-1])


def _add_trapezoids(
    func: Any, saved: float, n: int, xmin: float, xmax: float
) -> float:
    width = xmax - xmin
    if n == 1:
        values = func(np.array([xmin, xmax]))
        return 0.5 * width * (float(values[0]) + float(values[1]))
    count = 1 << (n - 2)
    step = width / count
    points = xmin + (0.5 + np.arange(count, dtype=np.float64)) * step
    total = _sum_in_order(func(points))
    return 0.5 * (saved + width * total / count)


def _add_midpoints(
    func: Any, saved: float, n: int, xmin: float, xmax: float
) -> float:
    width = xmax - xmin
    if n == 1:
        values = func(np.array([0.5 * (xmin + xmax)]))
        return width * float(values[0])
    count = 1
    for _ in range(1, n - 1):
        count *= 3
    tnm = float(count)
    step = width / (3.0 * tnm)
    ddel = step + step
    x = xmin + 0.5 * step
    points = np.empty(2 * count, dtype=np.float64)
    for j in range(count):
        points[2 * j] = x
        x += ddel
        points[2 * j + 1] = x
        x += step
    total = _sum_in_order(func(points))
    return (saved + width * total / tnm) / 3.0


def _integrate1d(
    func: Any,
    trapezoid: bool,
    max_steps: int,
    min_steps_zero: int,
    fix_steps: int,
    eps_abs: float,
    eps_rel: float,
    extrapolate: bool,
    xmin: float,
    xmax: float,
) -> tuple[float, int, list[float], list[float]]:
    width = xmax - xmin
    h = [0.0] * (max_steps + 2)
    s = [0.0] * (max_steps + 2)
    h[1] = 1.0
    zero_thresh = eps_abs / width if width else 0.0
    for j in range(1, max_steps + 1):
        add = _add_trapezoids if trapezoid else _add_midpoints
        s[j] = add(func, s[j - 1], j, xmin, xmax)
        if j >= min_steps_zero and s[j] < zero_thresh:
            return 0.0, j, h, s
        if fix_steps > 0:
            if j == fix_steps:
                return s[j], j, h, s
        elif j >= N_POINTS:
            if extrapolate:
                extrap_value, extrap_error = _extrapolate(j, h, s)
            else:
                extrap_value = s[j]
                extrap_error = s[j] - s[j - 1]
            if abs(extrap_error) <= eps_rel * abs(extrap_value):
                return extrap_value, j, h, s
            if abs(extrap_error) <= eps_abs:
                return extrap_value, j, h, s
        h[j + 1] = h[j] / 4.0 if trapezoid else h[j] / 9.0
    return s[max_steps], max_steps, h, s


class RooRombergIntegrator:
    """Adaptive Romberg integration over a binding's first variable."""

    class SummationRule(IntEnum):
        Trapezoid = 0
        Midpoint = 1

    Trapezoid = SummationRule.Trapezoid
    Midpoint = SummationRule.Midpoint

    def __init__(self, function: Any, *args: Any) -> None:
        self._function = function
        self._useIntegrandLimits = True
        self._nDim = 1
        self._minStepsZero = 999
        self._fixSteps = 0
        self._doExtrap = True
        self._nSeg = 1
        self._valid = bool(function.isValid()) if hasattr(function, "isValid") else True
        if not args:
            self._rule = self.SummationRule.Trapezoid
            self._maxSteps = 0
            self._epsAbs = self._epsRel = 0.0
        elif isinstance(args[0], self.SummationRule) or (
            args[0] in (0, 1) and len(args) in (2, 3) and isinstance(args[1], int)
        ):
            self._rule = self.SummationRule(args[0])
            self._maxSteps = int(args[1]) if len(args) >= 2 else 0
            self._epsAbs = self._epsRel = float(args[2]) if len(args) >= 3 else 0.0
        else:
            self._useIntegrandLimits = False
            self._xmin = [float(args[0])]
            self._xmax = [float(args[1])]
            self._rule = self.SummationRule.Trapezoid
            self._maxSteps = 0
            self._epsAbs = self._epsRel = 0.0
            if len(args) >= 3:
                self._rule = self.SummationRule(args[2])
            if len(args) >= 4:
                self._maxSteps = int(args[3])
            if len(args) >= 5:
                self._epsAbs = self._epsRel = float(args[4])
        self._epsAbs = self._epsAbs if self._epsAbs > 0 else 1e-6
        self._epsRel = self._epsRel if self._epsRel > 0 else 1e-6
        if self._maxSteps <= 0:
            self._maxSteps = 20 if self._rule == self.SummationRule.Trapezoid else 14
        self._xmin: list[float] = getattr(self, "_xmin", [0.0])
        self._xmax: list[float] = getattr(self, "_xmax", [0.0])
        self._valid = self._valid and self.checkLimits()

    def checkLimits(self) -> bool:
        if self._useIntegrandLimits:
            self._xmin = []
            self._xmax = []
            for index in range(self._nDim):
                self._xmin.append(float(self._function.getMinLimit(index)))
                self._xmax.append(float(self._function.getMaxLimit(index)))
        for index in range(self._nDim):
            if self._xmax[index] - self._xmin[index] < 0.0:
                log(
                    None,
                    WARNING,
                    "Integration",
                    f"RooRombergIntegrator::checkLimits: bad range with min > max "
                    f"(_xmin[{index}] = {self._xmin[index]} _xmax[{index}] = {self._xmax[index]})",
                )
                return False
        return True

    def integral(self, yvec: Any = None) -> float:
        if not self._valid:
            raise RuntimeError("RooRombergIntegrator: cannot integrate an invalid function")
        xmin = self._xmin[0]
        xmax = self._xmax[0]
        width = xmax - xmin
        if width == 0.0:
            return 0.0
        xvector = [0.0] * self._function.getDimension()
        if yvec is not None:
            for index in range(self._function.getDimension() - 1):
                xvector[index + 1] = float(yvec[index])

        batch = getattr(self._function, "evaluate_many", None)
        fixed = xvector[1:]

        def evaluate(points: Any) -> Any:
            nonlocal batch
            if batch is not None:
                result = batch(points, fixed)
                if result is not None:
                    return result
                batch = None
            return np.fromiter(
                (self._function([float(one), *fixed]) for one in points),
                dtype=np.float64,
                count=len(points),
            )

        output, steps, h, s = _integrate1d(
            evaluate,
            self._rule == self.SummationRule.Trapezoid,
            self._maxSteps,
            self._minStepsZero,
            self._fixSteps,
            self._epsAbs,
            self._epsRel,
            self._doExtrap,
            xmin,
            xmax,
        )
        if steps == self._maxSteps:
            lines = [
                f"RooRombergIntegrator::integral: integral of {self._function.getName()} "
                f"over range ({xmin},{xmax}) did not converge after {self._maxSteps} steps"
            ]
            for j in range(1, self._maxSteps + 1):
                lines.append(f"   [{j}] h = {h[j]} , s = {s[j]}")
            log(None, WARNING, "Integration", "\n".join(lines))
        return output

    def setUseIntegrandLimits(self, flag: bool) -> bool:
        self._useIntegrandLimits = bool(flag)
        return True

    def setLimits(self, xmin: Any, xmax: Any) -> bool:
        if self._useIntegrandLimits:
            log(
                None,
                WARNING,
                "Integration",
                "RooRombergIntegrator::setLimits: cannot override integrand's limits",
            )
            return False
        self._xmin = [float(xmin[0])]
        self._xmax = [float(xmax[0])]
        return self.checkLimits()
