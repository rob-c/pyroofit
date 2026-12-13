"""Datasets as ROOT's vector store keeps them: a column per variable, the weight's among them.

``RooAbsData`` owns the variables - the weight's last - and everything else points at them: the
store's list of observables, its list with the weight, and each column at the variable it is of.
A binned dataset keeps its bins' centres in the same store and the bins' contents beside it, as
arrays of its own.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data import errorcolumns
from .records import named, put, record
from .stream import Streamed
from .wnodes import Nodes

#: ``_curIndex`` of a binned dataset no bin of which was asked for: ``std::size_t(-1)``.
NO_BIN = 0xFFFFFFFFFFFFFFFF


def dataset(nodes: Nodes, data: Any) -> Streamed:
    """``RooDataSet``, its weight's column the last of them."""
    variables = list(data.get())
    weight = _weight_variable(data)
    made = _shared(nodes, data, variables, weight)
    put(made, "_varsNoWgt", nodes.listed(variables))
    if weight is not None:
        put(made, "_wgtVar", nodes.node(weight))
    return made


def binned(nodes: Nodes, data: Any) -> Streamed:
    """``RooDataHist``: the centres in the store, the weights and volumes as arrays."""
    made = _shared(nodes, data, list(data.get()), None)
    weights = np.asarray(data.weights(), dtype=np.float64)
    counts = [int(count) for count in data._bins()]
    multipliers = [int(np.prod(counts[at + 1:], dtype=int)) for at in range(len(counts))]
    put(made, "_arrSize", len(weights))
    put(made, "_idxMult", multipliers)
    put(made, "_wgt", weights.tolist())
    if np.any(weights) or np.any(data._sumw2):  # kept from the first bin filled on
        put(made, "_sumw2", np.asarray(data._sumw2, dtype=np.float64).tolist())
    put(made, "_binv", np.asarray(data.binVolumes(), dtype=np.float64).tolist())
    put(made, "_curIndex", getattr(data, "_current", NO_BIN))
    return made


def _weight_variable(data: Any) -> Any:
    """The variable the weights are of: the dataset's own, or one named as ROOT names it for
    weights that came with the events."""
    found = getattr(data, "_weight_var", None)
    if found is None and data.isWeighted():
        from ..variables import RooRealVar

        found = RooRealVar("weight", "weight", data.weight())
    return found


def _shared(nodes: Nodes, data: Any, variables: list[Any], weight: Any) -> Streamed:
    """What ``RooAbsData`` holds: the variables it owns, and the store of their columns."""
    made = record(data.ClassName())
    named(made, data.GetName(), data.GetTitle())
    every = variables + ([weight] if weight is not None else [])
    put(made, "storageType", 2)
    put(made, "_vars", nodes.listed(every, "Dataset Variables", owned=True))
    put(made, "_dstore", _store(nodes, data, variables, weight))
    globs = data.getGlobalObservables()
    if globs is not None:
        put(made, "_globalObservables", nodes.listed(list(globs), owned=True))
    return made


def _store(nodes: Nodes, data: Any, variables: list[Any], weight: Any) -> Streamed:
    made = record("RooVectorDataStore")
    named(made, *data.store_names())
    columns = [(one, data.column(one.GetName())) for one in variables]
    weighs = float(data.numEntries())
    if weight is not None:
        columns.append((weight, data.weights()))
        weighs = float(np.sum(data.weights()))
        put(made, "_wgtVar", nodes.node(weight))
    put(made, "_vars", nodes.listed(variables))
    put(made, "_varsww", nodes.listed([one for one, _values in columns]))
    _vectors(nodes, made, data, columns)
    put(made, "_sumWeight", weighs)
    put(made, "_currentWeightIndex", getattr(data, "_current", 0))
    put(made, "_doDirtyProp", True)
    return made


def _vectors(nodes: Nodes, made: Streamed, data: Any, columns: list[Any]) -> None:
    """A column each, the numbers' apart from the categories' - and from those kept with their
    errors."""
    stored: dict[str, list[Streamed]] = {"_realStoreList": [], "_realfStoreList": [],
                                         "_catStoreList": []}  # fmt: skip
    for one, values in columns:
        if _category(one):
            stored["_catStoreList"].append(_states(nodes, one, values))
        elif one.GetName() in data._errors:
            rows = errorcolumns.present(data, one)
            stored["_realfStoreList"].append(_full(nodes, one, values, rows))
        else:
            stored["_realStoreList"].append(_real(nodes, one, values))
    for member, vectors in stored.items():
        put(made, member, vectors)


def _category(variable: Any) -> bool:
    return bool(variable.InheritsFrom("RooAbsCategory"))


def _full(nodes: Nodes, variable: Any, values: Any, errors: Any) -> Streamed:
    """A column with its errors, symmetric and asymmetric, as far as they are asked for."""
    made = _real(nodes, variable, values, "RooVectorDataStore::RealFullVector")
    symmetric, asymmetric = errorcolumns.asked(variable)
    put(made, "_vecE", errors[:, 0].tolist() if symmetric else [])
    put(made, "_vecEL", errors[:, 1].tolist() if asymmetric else [])
    put(made, "_vecEH", errors[:, 2].tolist() if asymmetric else [])
    return made


def _real(nodes: Nodes, variable: Any, values: Any,
          kind: str = "RooVectorDataStore::RealVector") -> Streamed:  # fmt: skip
    made = record(kind)
    put(made, "_vec", np.asarray(values, dtype=np.float64).tolist())
    put(made, "_nativeReal", nodes.node(variable))
    put(made, "_real", nodes.node(variable))
    return made


def _states(nodes: Nodes, variable: Any, values: Any) -> Streamed:
    """A category's column: the index of each event's state."""
    made = record("RooVectorDataStore::CatVector")
    put(made, "_cat", nodes.node(variable))
    put(made, "_vec", [int(value) for value in values])
    return made
