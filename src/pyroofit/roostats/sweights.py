"""``RooStats::SPlot``: an extended fit's sWeights, written beside the events they weigh.

The sPlot technique (Pivk and Le Diberder) unfolds a mixture: the yields of an extended
density are fitted to the data, every other parameter held, and the covariance of those
yields turns each species' density at an event into that event's weight for the species,

    sw_n(e) = sum_j V_nj f_j(e) / sum_k N_k f_k(e),
    (V^-1)_nj = sum_e f_n(e) f_j(e) / (sum_k N_k f_k(e))^2.

A variable the fit never saw, plotted with one species' weights, has that species'
distribution. The weights become columns of the dataset itself - ``<yield>_sw``, with the
density they came from as ``L_<yield>`` - so that everything that reads a dataset reads them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet, as_list
from pyroofit.messages import ERROR, INFO, WARNING, log
from pyroofit.printing import g
from pyroofit.variables import RooAbsRealLValue, RooRealVar

from .intervals import Named

__all__ = ["SPlot"]

Array = np.ndarray[Any, Any]


class SPlot(Named):
    """The sWeights of a dataset for the species of an extended density."""

    def __init__(self, name: Any = "", title: Any = "", data: Any = None, *args: Any,
                 **kwargs: Any) -> None:  # fmt: skip
        if isinstance(name, SPlot):
            super().__init__(name.GetName(), name.GetTitle())
            self._data = name.GetSDataSet()
            self._weights = RooArgList(name.GetSWeightVars())
            return
        super().__init__(name, title)
        self._data = data
        self._weights = RooArgList()
        if args or kwargs:
            self._made(*args, **kwargs)

    def _made(self, pdf: Any, yieldsList: Any, projDeps: Any = (),
              useWeights: bool = True, cloneData: bool = False, newName: str = "",
              *fit: Any, **options: Any) -> None:  # fmt: skip
        """The constructor that does it all: perhaps a copy of the data, then its weights."""
        if cloneData:
            self._data = self._data.reduce(RooCmdArg("Name", newName or self._data.GetName()))
        for one in as_list(yieldsList):
            self._settable(one)
        self.AddSWeight(pdf, yieldsList, projDeps, useWeights, *fit, **options)

    def _settable(self, one: Any) -> None:
        if isinstance(one, RooAbsRealLValue):
            return
        told = (
            f"SPlot::SPlot({self._name}) input argument {one.GetName()} is not of type RooRealVar"
        )
        log(self, ERROR, "InputArguments", f"{told} (or RooLinearVar).\n"
            "RooStats must be able to set it to 0 and to 1 to probe the PDF.")  # fmt: skip
        raise ValueError(f"{told}/RooLinearVar")

    # -- the dataset and its weights -----------------------------------------------------

    def SetSData(self, data: Any) -> Any:
        """The dataset to work on from now on; nothing changes without one."""
        if data:
            self._data = data
        return data or None

    def GetSDataSet(self) -> Any:
        return self._data

    def GetSWeightVars(self) -> RooArgList:
        return RooArgList(self._weights)

    def GetNumSWeightVars(self) -> int:
        return len(self._weights)

    def _column(self, variable: str) -> Array | None:
        """The weights called ``variable``, or those of the yield it names; said if neither."""
        for name in (str(variable), f"{variable}_sw"):
            if self._weights.find(name) is not None:
                return np.asarray(self._data.column(name))
        log(self, ERROR, "InputArguments", "InputVariable not in list of sWeighted variables")
        return None

    def _has(self, event: int) -> bool:
        if 0 <= int(event) < self._data.numEntries():
            return True
        log(self, ERROR, "InputArguments", "Invalid Entry Number")
        return False

    def GetSWeight(self, numEvent: int, sVariable: str) -> float:
        """One event's weight for one species, named by its yield or by the weight itself."""
        column = self._column(sVariable) if self._has(numEvent) else None
        return -1.0 if column is None else float(column[int(numEvent)])

    def GetSumOfEventSWeight(self, numEvent: int) -> float:
        """One event's weights over every species: one, wherever the fit converged."""
        if not self._has(numEvent):
            return -1.0
        return sum((self.GetSWeight(numEvent, one.GetName()) for one in self._weights), 0.0)

    def GetYieldFromSWeight(self, sVariable: str) -> float:
        """A species' weights summed over the events, which gives the fitted yield back."""
        column = self._column(sVariable)
        return -1.0 if column is None else in_order(column)

    # -- the technique -------------------------------------------------------------------

    def AddSWeight(self, pdf: Any, yieldsTmp: Any, projDeps: Any = (), includeWeights: bool = True,
                   *fit: Any, **options: Any) -> None:  # fmt: skip
        """Fit the yields with the rest held, and add each species' weights to the dataset."""
        yields = as_list(yieldsTmp)
        self._check_independent(pdf, yields)
        held = _hold_others(pdf, self._data, yields)
        _fit_yields(pdf, self._data, fit, options)
        fitted = np.array([one.getVal() for one in yields])
        for one, value in zip(yields, fitted, strict=True):
            log(self, INFO, "InputArguments", f"yield in pdf: {one.GetName()} {g(value)}")
        shapes = self._species_values(pdf, yields, projDeps)
        if self._weigh(yields, fitted, shapes, bool(includeWeights)):
            for one, value in zip(yields, fitted, strict=True):
                one.setVal(float(value))
            for one in held:
                one.setConstant(False)

    def _check_independent(self, pdf: Any, yields: list[Any]) -> None:
        """A yield that is also an observable of the fit would make the weights meaningless."""
        observables = pdf.getObservables(self._data)
        for one in yields:
            if not len(observables) or not one.dependsOn(observables):
                continue
            name = one.GetName()
            log(self, ERROR, "InputArguments",
                f'SPlot::AddSWeight({self._name}) the yield variable "{name}" is also a '
                "discriminating variable used in the fit, or depends on one. The sPlot "
                "formalism requires the yield parameters to be independent of the "
                "discriminating observables. The resulting sWeights would be invalid. Please "
                "remove this variable from either the fit observables or from the list of "
                "yields.")  # fmt: skip
            raise ValueError(f'SPlot::AddSWeight({self._name}) yield variable "{name}" is also '
                             "used as a discriminating variable in the fit.")  # fmt: skip

    def _species_values(self, pdf: Any, yields: list[Any], projected: Any) -> Array:
        """Each species' density at every event: the model with that yield one, the others none."""
        for one in yields:
            one.setVal(0.0)
            self._widen(one)
        over = RooArgSet(self._data.get())
        over.remove(projected, True, True)
        names, columns = frozenset(over.names()), self._data.columns()
        found = np.empty((self._data.numEntries(), len(yields)))
        for k, one in enumerate(yields):
            one.setVal(1.0)
            found[:, k] = pdf.value(columns, names)
            one.setVal(0.0)
        pdf.getVariables().assign(self._data.get(self._data.numEntries() - 1) or ())
        return found

    def _widen(self, one: Any) -> None:
        """A yield has to reach both none and one, so a range that does not is made to."""
        told = "Yield variables need to have a range that includes at least [0, 1]. "
        if one.getMin() > 0:
            log(self, ERROR, "InputArguments",
                f"{told}Minimum for {one.GetName()} is {g(one.getMin())}")  # fmt: skip
            log(self, ERROR, "InputArguments", "Setting min range to 0")
            one.setMin(0)
        if one.getMax() < 1:
            log(self, WARNING, "InputArguments",
                f"{told}Maximum for {one.GetName()} is {g(one.getMax())}")  # fmt: skip
            log(self, ERROR, "InputArguments", "Setting max range to 1")
            one.setMax(1)

    def _weigh(self, yields: list[Any], fitted: Array, shapes: Array, weighted: bool) -> bool:
        """The covariance of the yields and the weights it gives, merged into the dataset."""
        total = sum((shapes[:, k] * value for k, value in enumerate(fitted)), np.zeros(1))
        per_event = self._data.weights() if weighted else np.ones(len(shapes))
        inverse = np.array([[in_order(per_event * row * column / (total * total))
                             for column in shapes.T] for row in shapes.T])  # fmt: skip
        if np.linalg.det(inverse) <= 0:
            log(self, ERROR, "Eval",
                "SPlot Error: covariance matrix is singular; I can't invert it!")  # fmt: skip
            return False
        log(self, INFO, "Eval", "Calculating sWeight")
        covariance = np.linalg.inv(inverse)
        self._keep(yields, per_event[:, None] * (shapes @ covariance) / total[:, None], shapes)
        return True

    def _keep(self, yields: list[Any], weights: Array, shapes: Array) -> None:
        """The two columns of every species, beside the dataset's own."""
        from pyroofit.data.dataset import RooDataSet

        self._weights = RooArgList()
        every, columns = RooArgSet(), {}
        for k, one in enumerate(yields):
            weight, shape = (RooRealVar(name, name, 0.0)
                             for name in (f"{one.GetName()}_sw", f"L_{one.GetName()}"))  # fmt: skip
            self._weights.add(weight)
            every.add(weight)
            every.add(shape)
            columns[weight.GetName()], columns[shape.GetName()] = weights[:, k], shapes[:, k]
        made = RooDataSet("dataset", "dataset with sWeights", every)
        made.add_columns(columns)
        self._data.merge(made)


def in_order(values: Array) -> float:
    """A sum taken first to last, as a loop over the events takes it: NumPy's own goes in pairs,
    and rounds differently."""
    return float(np.add.accumulate(values)[-1]) if len(values) else 0.0


def _hold_others(pdf: Any, data: Any, yields: list[Any]) -> list[Any]:
    """Hold every parameter no yield is made of, and say which were free before."""
    held = [one for one in pdf.getParameters(data)
            if not one.isConstant() and not any(y.dependsOn(one) for y in yields)]  # fmt: skip
    for one in held:
        one.setConstant(True)
    return held


def _fit_yields(pdf: Any, data: Any, fit: tuple[Any, ...], options: dict[str, Any]) -> None:
    """The weights are only weights where the yields minimise the likelihood, so fit them."""
    given = {"Extended": True, "SumW2Error": True, "PrintLevel": -1, "PrintEvalErrors": -1}
    pdf.fitTo(data, *(RooCmdArg(name, value) for name, value in given.items()), *fit, **options)
