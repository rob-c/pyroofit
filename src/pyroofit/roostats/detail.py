"""What a test statistic found on its way, collected a toy at a time: ``DetailedOutputAggregator``.

A statistic that keeps its detailed output leaves the fits behind each value:
their parameters, with errors, their minima and how they ended. The sampler
puts those beside the statistic, toy by toy, and has a dataset of them at the
end. The first toy kept decides the columns; one that a later toy does not
fill - a conditional fit it had no need of - is not a number there.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from pyroofit.data import errorcolumns

__all__ = ["DetailedOutput", "as_row"]


class DetailedOutput:
    """The variables of one event, filled anew for each, and the events filled so far."""

    def __init__(self) -> None:
        self._held: dict[str, Any] = {}
        self._values: list[list[float]] = []
        self._errors: list[list[tuple[float, float, float]]] = []
        self._weights: list[float] = []

    def append(self, items: Iterable[Any], prefix: str = "") -> None:
        """``AppendArgSet``: the event's values of ``items``, each named with ``prefix``."""
        for one in items:
            name = f"{prefix}{one.GetName()}"
            if name not in self._held and not self._weights:
                self._held[name] = _copied(one, name)
            if name in self._held:
                _take(self._held[name], one)

    def commit(self, weight: float) -> None:
        """``CommitSet``: the event kept, and its variables unset until they are filled again."""
        held = list(self._held.values())
        self._values.append([one.getVal() for one in held])
        self._errors.append([(one._error, *one._asym) for one in held])
        self._weights.append(float(weight))
        for one in held:
            one.load_value(math.nan)
            _unmeasured(one)

    def now(self) -> list[Any]:
        """``GetAsArgList``: the variables of the event being filled."""
        return list(self._held.values())

    def data(self, name: str) -> Any:
        """``GetAsDataSet``: the events kept, weighted; its store has no name, as it was made
        before the dataset was given one."""
        from pyroofit.data.dataset import RooDataSet
        from pyroofit.variables import RooRealVar

        weight = RooRealVar("weight", "weight", 1.0)
        made = RooDataSet(name, name, [*self._held.values(), weight], WeightVar="weight")
        values = np.array(self._values, dtype=np.float64).reshape(-1, len(self._held))
        errors = np.array(self._errors, dtype=np.float64).reshape(-1, len(self._held), 3)
        made._columns = {key: values[:, i].copy() for i, key in enumerate(self._held)}
        made._errors = {key: errors[:, i].copy() for i, key in enumerate(self._held)
                        if key in made._errors}  # fmt: skip
        made._weights = np.asarray(self._weights, dtype=np.float64)
        made._store_name = made._store_title = ""
        made._leave_at_last()
        return made


def _copied(one: Any, name: str) -> Any:
    """``createFundamental``: a variable of no range, which keeps errors where ``one`` does."""
    from pyroofit.variables import RooRealVar

    made = RooRealVar(name, one.GetTitle(), float(one.getVal()), str(one.getUnit()))
    for attribute in ("StoreError", "StoreAsymError"):
        if one.getAttribute(attribute):
            made.setAttribute(attribute)
    return made


def _take(held: Any, one: Any) -> None:
    """``held`` given the value of ``one``, its constancy, and the errors it has."""
    held.load_value(one.getVal())
    held.setConstant(one.isConstant())
    _unmeasured(held)
    symmetric, asymmetric = errorcolumns.asked(held)
    held._error = one._error if symmetric else held._error
    held._asym = one._asym if asymmetric else held._asym


def _unmeasured(one: Any) -> None:
    one.removeError()
    one.removeAsymError()


def as_row(items: Any) -> Any:
    """A dataset of one event, of no name: the variables ``items`` as they are now."""
    from pyroofit.data.dataset import RooDataSet

    made = RooDataSet("", "", list(items))
    made.add(items)
    return made
