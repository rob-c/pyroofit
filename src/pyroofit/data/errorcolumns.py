"""The errors a dataset keeps beside its values: the columns ``StoreError`` asks for.

A variable with the attribute ``StoreError`` - or ``StoreAsymError`` - has its
error filled in with its value at every event, and set again with it when the
event is loaded: ``RooVectorDataStore``'s full columns. RooFit asks for them
where an event is the result of a fit. A dataset of plain observables keeps
none, and is none the wiser.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

__all__ = ["added", "asked", "cleared", "loaded", "present", "taken"]

#: What a row holds: the error, and the low and the high asymmetric one.
Rows = np.ndarray[Any, Any]


def asked(one: Any) -> tuple[bool, bool]:
    """Whether a dataset keeps the error of the variable ``one``, and its asymmetric errors."""
    return bool(one.getAttribute("StoreError")), bool(one.getAttribute("StoreAsymError"))


def _now(one: Any) -> Rows:
    """The errors ``one`` has now, as a row; a category, or a function, has none."""
    return np.array([getattr(one, "_error", -1.0), *getattr(one, "_asym", (1.0, -1.0))])


def cleared(variables: Iterable[Any]) -> dict[str, Rows]:
    """A column of no rows for each variable whose errors are asked for."""
    return {one.GetName(): np.zeros((0, 3)) for one in variables if any(asked(one))}


def present(data: Any, one: Any) -> Rows:
    """The errors of ``one`` at every event of ``data``: those kept, and where there are none
    those its variable has, as reading the events one by one finds them."""
    kept = data._errors.get(one.GetName(), np.zeros((0, 3)))
    missing = data.numEntries() - len(kept)
    return np.concatenate([kept, np.tile(_now(data.variable(one.GetName())), (missing, 1))])


def taken(variables: Iterable[Any], source: Any, keep: Any) -> dict[str, Rows]:
    """The errors asked for of ``variables``, at the events ``keep`` picks of ``source``."""
    return {one.GetName(): present(source, one)[keep] for one in variables if any(asked(one))}


def added(data: Any) -> None:
    """The errors the variables have now, kept with the event just added."""
    for name in data._errors:
        data._errors[name] = present(data, data.variable(name))


def loaded(data: Any, index: int) -> None:
    """The variables' errors set to those of event ``index``, where they were kept."""
    for name, rows in data._errors.items():
        if index < len(rows):
            one = data.variable(name)
            symmetric, asymmetric = asked(one)
            error, low, high = (float(value) for value in rows[index])
            one._error = error if symmetric else one._error
            one._asym = (low, high) if asymmetric else one._asym
