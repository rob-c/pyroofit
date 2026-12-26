"""``RooRealBinding``: a :class:`RooAbsReal` seen as a function of an array of values.

RooFit's integrators ask a function for its value at one point of the variables
it integrates over. ``RooRealBinding`` loads that point into the model's
``RooRealVar``s and evaluates the function, and reports the limits each
variable gives the integrator.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .collections import as_list
from .messages import ERROR, WARNING, log

__all__ = ["RooRealBinding"]


class RooRealBinding:
    """The variables of ``func`` that ``vars`` names, in the order given."""

    def __init__(
        self,
        func: Any,
        vars: Any,
        nset: Any = None,
        clipInvalid: bool = False,
        rangeName: Any = None,
    ) -> None:
        self._func = func
        self._nset = nset
        self._clipInvalid = bool(clipInvalid)
        self._rangeName = str(rangeName) if rangeName else None
        self._vars: list[Any] = []
        self._valid = True
        self._xvecValid = True
        self._ncall = 0
        self._xsave: list[float] = []
        self._funcSave = 0.0
        members = vars if isinstance(vars, (list, tuple)) or hasattr(vars, "__iter__") else [vars]
        for var in as_list(members):
            if not hasattr(var, "setVal") or not hasattr(var, "getVal"):
                self._valid = False
                log(
                    None,
                    ERROR,
                    "InputArguments",
                    f"RooRealBinding: cannot bind to {var.GetName()}. "
                    "Variables need to be assignable, e.g. instances of RooRealVar.",
                )
                continue
            self._vars.append(var)
            if not func.dependsOn(var):
                log(
                    None,
                    WARNING,
                    "InputArguments",
                    f"RooRealBinding: The function {func.GetName()} does not depend on the "
                    f"parameter {var.GetName()}. Note that passing copies of the parameters "
                    "is not supported.",
                )

    def getDimension(self) -> int:
        return len(self._vars)

    def isValid(self) -> bool:
        return self._valid

    def getName(self) -> str:
        return str(self._func.GetName())

    def observable(self, index: int) -> Any:
        return self._vars[index] if 0 <= index < len(self._vars) else None

    def getMinLimit(self, index: int) -> float:
        return float(self._vars[index].getMin(self._rangeName))

    def getMaxLimit(self, index: int) -> float:
        return float(self._vars[index].getMax(self._rangeName))

    def _set_value(self, var: Any, value: float) -> None:
        if self._clipInvalid and not var.can_hold(value):
            self._xvecValid = False
            return
        if self._rangeName and hasattr(var, "setRange") and not var.inRange(value, self._rangeName):
            self._xvecValid = False
            return
        bl = getattr(var, "_binning", None)
        if bl is not None and not math.isnan(value):
            low, high = bl.lowBound(), bl.highBound()
            if low <= value <= high:
                var._val = value
                var._touched += 1
                return
        var.setVal(value)

    def evaluate_many(self, xs: Any, fixed: Any = ()) -> Any:
        """The function at each ``xs``, as one array - or ``None`` when it must be scalar."""
        if self._nset is not None or not self._valid:
            return None
        ctx: dict[str, Any] = {}
        for index, var in enumerate(self._vars):
            ctx[var.GetName()] = xs if index == 0 else fixed[index - 1]
        try:
            result = self._func.value(ctx, None)
        except (TypeError, ValueError):
            return None
        values = np.asarray(result, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != len(xs):
            return None
        return values

    def __call__(self, xvector: Any) -> float:
        if not self._valid:
            raise RuntimeError("RooRealBinding: cannot evaluate an invalid binding")
        self._ncall += 1
        self._xvecValid = True
        for index, var in enumerate(self._vars):
            self._set_value(var, float(xvector[index]))
        return float(self._func.getVal(self._nset)) if self._xvecValid else 0.0

    def saveXVec(self) -> None:
        if not self._xsave:
            self._xsave = [float(var.getVal()) for var in self._vars]
        self._funcSave = float(self._func.getVal())

    def restoreXVec(self) -> None:
        if not self._xsave:
            return
        for var, value in zip(self._vars, self._xsave, strict=False):
            var.setVal(value)

    def binBoundaries(self, index: int) -> None:
        return None

    def plotSamplingHint(self, obs: Any, xlo: float, xhi: float) -> None:
        return None
