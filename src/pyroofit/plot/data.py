"""``RooAbsData::plotOn``: a dataset binned on a frame, as points with error bars.

The events are counted in the frame's bins - or ``Binning(...)``'s -
after ``Cut`` and ``CutRange``, and become a :class:`~.hist.RooHist`
called ``h_<data>``, its bars Poisson intervals unless the weights are not
whole numbers, when they are the square root of the summed squared
weights (``DataError`` chooses outright).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..binning import RooAbsBinning
from ..cmdargs import Commands, commands
from ..messages import ERROR, INFO, log
from ..printing import g
from .curves import style
from .hist import AUTO, POISSON, SUMW2, from_counts

__all__ = ["plot_data"]


def _frame_edges(frame: Any, var: Any) -> np.ndarray[Any, Any]:
    """The variable's own binning if it is not uniform, else the frame's bins."""
    if not var.getBinning().isUniform():
        return var.getBinning().array()
    return np.linspace(frame.GetXmin(), frame.GetXmax(), frame.GetNbinsX() + 1)


def _edges(frame: Any, options: Commands, data: Any = None) -> tuple[np.ndarray[Any, Any], bool]:
    """The bin edges, and whether the options chose them rather than the frame."""
    var = frame.getPlotVar()
    given = options.args("Binning")
    own = getattr(data, "default_binning", None)
    if not given and own is not None and own(var) is not None:
        return own(var).array(), True
    if not given:
        return _frame_edges(frame, var), False
    first = given[0]
    if isinstance(first, RooAbsBinning):
        return first.array(), True
    if isinstance(first, str):
        return var.getBinning(first).array(), True
    low, high = (
        (given[1], given[2])
        if len(given) > 2 and given[1] != given[2]
        else (var.getMin(), var.getMax())
    )
    return np.linspace(low, high, int(first) + 1), True


def _error_type(data: Any, options: Commands) -> int:
    etype = int(options.get("DataError", 0, AUTO))
    if etype != AUTO:
        return etype
    if data.isNonPoissonWeighted():
        log(
            data,
            INFO,
            "InputArguments",
            f"RooAbsData::plotOn({data.GetName()}) INFO: dataset has "
            "non-integer weights, auto-selecting SumW2 errors instead of Poisson errors",
        )
        return SUMW2
    return POISSON


def _label(var: Any, edges: np.ndarray[Any, Any]) -> str:
    width = (edges[-1] - edges[0]) / (len(edges) - 1)
    unit = f" {var.getUnit()}" if var.getUnit() else ""
    return f"Events / ( {g(width)}{unit} )"


def plot_data(data: Any, frame: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """``data.plotOn(frame, options...)``."""
    options = commands(args, kwargs)
    if _refused(data, options):
        return frame
    var = frame.getPlotVar()
    edges, chosen = _edges(frame, options, data)
    cut, rng = options.get("Cut"), options.get("CutRange")
    if "Efficiency" in options or "Asymmetry" in options:
        return _plot_ratio(data, frame, options, edges)
    keep = data.mask(cut, rng)
    values = data.column(var.GetName())[keep]
    weights = data.weights()[keep]
    counts, _ = np.histogram(values, bins=edges, weights=weights)
    sumw2, _ = np.histogram(values, bins=edges, weights=data.weights_squared()[keep])
    nominal = 0.0
    if chosen:
        nominal = (
            frame.getFitRangeBinW() if frame.getFitRangeNEvt() else float(np.mean(np.diff(edges)))
        )
    etype = _error_type(data, options)
    name = str(options.get("Name", 0, "")) or _name(data, options)
    hist = from_counts(
        name,
        edges,
        counts,
        sumw2,
        etype,
        nominal,
        float(options.get("XErrorSize", 0, 1.0)),
        float(options.get("Rescale", 0, 1.0)),
    )
    hist.y_label = _label(var, edges)
    hist.SetTitle(f"Histogram of {data.GetName()}_plot__{var.GetName()}")  # the TH1 filled
    if cut or rng:
        total = data.sumEntries()
        log(
            data,
            INFO,
            "Plotting",
            f"RooTreeData::plotOn: plotting {g(float(np.sum(counts)))} events "
            f"out of {g(total)} total events",
        )
        hist.raw_entries = total
    hist.data_values, hist.data_weights = values, weights
    style(hist, options)
    frame.update_norm_vars(list(data.get()))
    frame.add_plotable(
        hist,
        str(options.get("DrawOption", 0, "P")),
        bool(options.get("Invisible", 0, False)),
        bool(options.get("RefreshNorm", 0, True)),
    )
    return frame


def _refused(data: Any, options: Commands) -> bool:
    """``defineMutex``: errors of a kind are not to be asked for with a ratio of two counts."""
    if "DataError" not in options or not any(
        one in options for one in ("Asymmetry", "Efficiency")
    ):
        return False
    for what in (
        "argument DataError not allowed in this context",
        "illegal combination of arguments and/or missing arguments",
    ):
        log(data, ERROR, "InputArguments",
            f"RooAbsData::plotOn({data.GetName()}) ERROR: {what}")  # fmt: skip
    return True


def _plot_ratio(data: Any, frame: Any, options: Commands, edges: Any) -> Any:
    """``plotAsymOn`` and ``plotEffOn``: each bin's events in two kinds of state, as a ratio."""
    from .efficiency import from_asymmetry, from_efficiency

    asymmetry = "Asymmetry" in options
    cat, var = options.get("Asymmetry" if asymmetry else "Efficiency"), frame.getPlotVar()
    keep = data.mask(options.get("Cut"), options.get("CutRange"))
    values, states = data.column(var.GetName())[keep], data.column(cat.GetName())[keep]
    sides = (states > 0, states < 0) if asymmetry else (states == 1, states == 0)

    def filled(weights: Any) -> list[Any]:
        return [np.histogram(values[at], bins=edges, weights=weights[at])[0] for at in sides]

    weighted = _error_type(data, options) == SUMW2
    variances = filled(data.weights_squared()[keep]) if weighted else None
    kind = "Asym" if asymmetry else "Eff"
    name = str(options.get("Name", 0, "")) or (
        f"h_{data.GetName()}_{kind}[{cat.GetName()}]" + _chosen(options)
    )
    counts, size = filled(data.weights()[keep]), float(options.get("XErrorSize", 0, 1.0))
    if asymmetry:
        scale = float(options.get("Rescale", 0, 1.0))
        hist = from_asymmetry(name, edges, *counts, size, variances, scale)
        hist.y_label = f"Asymmetry in {cat.GetName()}"
    else:
        hist = from_efficiency(name, edges, *counts, size, variances)
        hist.y_label = f"Efficiency of {cat.GetName()}={cat.lookupName(1)}"
    style(hist, options)
    frame.update_norm_vars(list(data.get()))
    frame.add_plotable(hist, str(options.get("DrawOption", 0, "P")),
                       bool(options.get("Invisible", 0, False)), False)  # fmt: skip
    return frame


def _chosen(options: Commands) -> str:
    """What a plot's name says of the events it is of: those of a range, or passing a cut."""
    cut, rng = options.get("Cut"), options.get("CutRange")
    return (f"_CutRange[{rng}]" if rng else "") + (f"_Cut[{cut}]" if cut else "")


def _name(data: Any, options: Commands) -> str:
    return f"h_{data.GetName()}" + _chosen(options)
