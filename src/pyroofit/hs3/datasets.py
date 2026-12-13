"""The data of an HS3 document: bins of contents and errors, or entries one by one.

A dataset of several channels is written channel by channel, with what it takes to put it
together again - its category, the labels and indices - kept beside the standard.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.variables import RooRealVar

from .document import append, error, found_internal, internal, number, text, valid_channel
from .domains import Domains, axis_of, rebinned

__all__ = ["binned_data", "combine", "export_combined", "export_data", "load", "plain", "read_axes"]


# -- reading ---------------------------------------------------------------------------


def read_axes(node: dict[str, Any]) -> list[Any]:
    """``readAxes``: a variable for each axis, with its range and bins."""
    found = []
    for axis in node["axes"]:
        name = text(axis["name"])
        if "edges" in axis:
            edges = [number(one) for one in axis["edges"]]
            var = RooRealVar(name, name, edges[0], edges[-1])
            var.setBinning(rebinned(edges))
        else:
            var = RooRealVar(name, name, number(axis["min"]), number(axis["max"]))
            var.setBins(int(number(axis["nbins"])))
        found.append(var)
    return found


def _listed(node: dict[str, Any], key: str) -> list[float]:
    if not isinstance(node[key], list):
        error(f"{key} are not in list form")
    return [number(one) for one in node[key]]


def binned_data(node: dict[str, Any], name: str, variables: list[Any]) -> RooDataHist:
    """``readBinnedData``: the contents by bin, the last variable's fastest, and their errors."""
    if "contents" not in node:
        error("no contents given")
    contents = _listed(node, "contents")
    errors = _listed(node, "errors") if "errors" in node else [-1.0] * len(contents)
    bins = math.prod(one.getBins() for one in variables)
    if len(contents) != bins:
        error(f"inconsistent bin numbers: contents={len(contents)}, bins={bins}")
    made = RooDataHist(name, name, variables)
    for index, (content, spread) in enumerate(zip(contents, errors, strict=True)):
        made.set(index, content, spread)
    return made


def _point(values: Any, index: int, variables: list[Any]) -> None:
    """One entry's values, loaded into the variables."""
    if not isinstance(values, list):
        error(f"coordinate point '{index}' is not a list!")
    if len(values) != len(variables):
        error("inconsistent number of entries and observables!")
    for var, value in zip(variables, values, strict=True):
        var.setVal(number(value))


def _unbinned(node: dict[str, Any], name: str, ws: Any) -> RooDataSet:
    variables = [ws.var(text(axis["name"])) for axis in node["axes"]]
    for axis, var in zip(node["axes"], variables, strict=True):
        if var is None:
            error(f'The observable "{text(axis["name"])}" could not be found in the workspace!')
    entries = node.get("entries")
    if not isinstance(entries, list):
        error("key 'entries' is not a list!")
    weights = node.get("weights", [1.0] * len(entries))
    if len(weights) != len(entries):
        error("inconsistent number of entries and weights!")
    made = RooDataSet(name, name, variables, RooCmdArg("WeightVar", "weight"))
    for index, (values, weight) in enumerate(zip(entries, weights, strict=True)):
        _point(values, index, variables)
        made.add(variables, number(weight))
    return made


def load(node: dict[str, Any], ws: Any) -> Any:
    """``loadData``: the dataset a node describes."""
    name = text(node["name"])
    if node["type"] == "binned":
        return binned_data(node, name, read_axes(node))
    if node["type"] == "unbinned":
        return _unbinned(node, name, ws)
    error(f"RooJSONFactoryWSTool() failed to create dataset {name}\n")


def combine(document: dict[str, Any], datasets: list[Any]) -> list[Any]:
    """``combineDatasets``: the channels of each combined dataset put together, and gone from
    the list they were in."""
    from pyroofit.categories import RooCategory

    datasets = list(datasets)
    for name, info in (found_internal(document, "combined_datasets") or {}).items():
        labels, indices = [text(one) for one in info["labels"]], info["indices"]
        if len(labels) != len(indices):
            error("mismatch in number of indices and labels!")
        index = RooCategory(text(info["index_cat"]), text(info["index_cat"]))
        variables: dict[str, Any] = {}
        table = {}
        for label, number_of in zip(labels, indices, strict=True):
            part = _taken(datasets, f"{name}_{label}")
            for var in part.get():
                variables.setdefault(var.GetName(), var)
            table[label] = part
            index.defineType(label, int(number_of))
        options = (RooCmdArg("Index", index), RooCmdArg("Import", table))
        datasets.append(RooDataSet(name, name, [index, *variables.values()], *options))
    return datasets


def _taken(datasets: list[Any], name: str) -> Any:
    found = next((one for one in datasets if one.GetName() == name), None)
    if found is None:
        error(f"unable to obtain component matching component name '{name}'")
    datasets.remove(found)
    return found


# -- writing ---------------------------------------------------------------------------


def plain(values: Any) -> list[Any]:
    """``exportArray``: whole numbers written without a fraction."""
    return [int(one) if abs(one) < 2**31 and int(one) == one else float(one) for one in values]


def _category(data: Any) -> Any:
    """The dataset's category, if it has one; two are too many to write."""
    found = [one for one in data.get() if one.InheritsFrom("RooAbsCategory")]
    if len(found) > 1:
        error(f"dataset '{data.GetName()} has several category observables!")  # ROOT's words
    return found[0] if found else None


def states_of(category: Any) -> dict[str, Any]:
    """``exportCategory``: the labels, sorted, and their indices."""
    pairs = list(category)
    return {"index_cat": category.GetName(), "labels": [valid_channel(one.first) for one in pairs],
            "indices": [one.second for one in pairs]}  # fmt: skip


def _model_of(document: dict[str, Any], ws: Any, category: Any) -> Any:
    """The simultaneous density of this category that has been written, if one has."""
    written = found_internal(document, "combined_distributions") or {}
    names = [one for one, info in written.items() if info["index_cat"] == category.GetName()]
    return ws.pdf(names[-1]) if names else None


def export_combined(document: dict[str, Any], data: Any, ws: Any,
                    domains: Domains) -> dict[str, str]:  # fmt: skip
    """``exportCombinedData``: each channel's events written as a dataset of their own - of the
    variables its density has, if there is one - and the channels' names for them."""
    category = _category(data)
    if category is None:
        return {}
    internal(document, "combined_datasets")[data.GetName()] = states_of(category)
    model = _model_of(document, ws, category)
    rest = [one for one in data.get() if one is not category]
    states = np.asarray(data.column(category.GetName()))
    names = {}
    for state in category:
        kept = states == state.second
        density = model.getPdf(state.first) if model is not None else None
        mine = rest if density is None else list(density.getObservables(rest))
        name = f"{data.GetName()}_{valid_channel(state.first)}"
        columns = [np.asarray(data.column(one.GetName()))[kept] for one in mine]
        weights = np.asarray(data.weights())[kept]
        names[state.first] = name
        _export_events(document, name, mine, columns, weights, data.isWeighted(), domains)
    return names


def export_data(document: dict[str, Any], data: Any, domains: Domains) -> None:
    """``exportData``: a dataset of one channel - the others are written by their parts."""
    if _category(data) is not None:
        return
    variables = [one for one in data.get() if one.GetName() != "weightVar"]
    if data.InheritsFrom("RooDataHist"):
        _export_bins(document, data.GetName(), variables, data.weights(), domains)
        return
    columns = [np.asarray(data.column(one.GetName())) for one in variables]
    _export_events(document, data.GetName(), variables, columns, np.asarray(data.weights()),
                   data.isWeighted(), domains)  # fmt: skip


def _named_data(document: dict[str, Any], name: str, kind: str) -> dict[str, Any]:
    made = append(document.setdefault("data", []), name)
    made["type"] = kind
    return made


def histogram(variables: Any, contents: Any) -> dict[str, Any]:
    """``exportHisto``: the axes and the contents of binned data."""
    axes = [axis_of(one.GetName(), one.getBinning()) for one in variables]
    return {"axes": axes, "contents": plain(contents)}


def _export_bins(document: dict[str, Any], name: str, variables: list[Any], contents: Any,
                 domains: Domains) -> None:  # fmt: skip
    for one in variables:
        domains.take(one)
    _named_data(document, name, "binned").update(histogram(variables, contents))


def _one_per_bin(variables: list[Any], columns: list[Any]) -> bool:
    """Whether the events are one in each bin of their one variable, in order: a histogram
    put in a dataset to be combined with others."""
    if len(variables) != 1:
        return False
    binning = variables[0].getBinning()
    if len(columns[0]) != binning.numBins():
        return False
    return [binning.binNumber(float(one)) for one in columns[0]] == list(range(len(columns[0])))


def _export_events(document: dict[str, Any], name: str, variables: list[Any], columns: list[Any],
                   weights: Any, weighted: bool, domains: Domains) -> None:  # fmt: skip
    if weighted and _one_per_bin(variables, columns):
        _export_bins(document, name, variables, weights, domains)
        return
    made = _named_data(document, name, "unbinned")
    for one in variables:
        domains.take(one)
    made["axes"] = [axis_of(one.GetName(), one.getBinning()) for one in variables]
    made["entries"] = np.column_stack(columns).astype(np.float64).tolist()
    if weighted and np.any(weights != 1.0):
        made["weights"] = np.asarray(weights, dtype=np.float64).tolist()
