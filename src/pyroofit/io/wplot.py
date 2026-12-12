"""``RooPlot`` as ROOT writes it: the axes' histogram, and each thing drawn with its option.

What RooFit draws - a :class:`RooHist`, a :class:`RooCurve` - is a graph with the members of
``RooPlotable`` after it. The histogram, the graphs inside those two, and whatever else was put
on the frame are ROOT's own classes, whose bytes the host's writer makes: the provider
``roofit.drawn_record`` hands them over as they stand.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .records import named, object_list, put, record
from .stream import Streamed
from .wnodes import Nodes
from .wstream import Foreign

#: ``kMustCleanup``: a frame is on its directory's list of objects.
MUST_CLEANUP = 8


#: ``TGraph::kClipFrame``, which every graph is made with, and ``kIsSortedX``, which a curve
#: has from being sorted.
CLIP_FRAME, SORTED = 1 << 10, 1 << 19


def foreign(obj: Any) -> Foreign:
    """``obj``'s record, by the host's writer."""
    from pyroofit.hooks import require

    return Foreign(*require("roofit.drawn_record")(obj))


def frame(nodes: Nodes, value: Any) -> Streamed:
    """``RooPlot``: the variable plotted and those normalised over are beside what is drawn."""
    made = record("RooPlot")
    named(made, value.GetName(), value.GetTitle())
    made.m["TNamed"]["TObject"] = {"fBits": MUST_CLEANUP}
    made.m.update(
        _hist=foreign(value.hist),
        _items=[(_drawn(obj), option + "I" * hidden) for obj, option, hidden in value.items],
        _padFactor=value.pad_factor, _normNumEvts=value.norm_events,
        _normBinWidth=value.norm_bin_width,
        _defYmin=value.default_limits[0], _defYmax=value.default_limits[1],
    )
    if value.var is not None:
        made.m["_plotVar"] = nodes.node(value.var)
    if value.norm_vars is not None:
        copies = [one.clone(one.GetName()) for one in value.norm_vars]
        for one in copies:
            one.setAttribute("SnapShot_ExtRefClone")
        made.m["_normVars"] = nodes.listed(copies, owned=True)
    return made


def _drawn(obj: Any) -> Streamed:
    """One thing on the frame: RooFit's own graphs by their members, the rest by the host."""
    from ..plot.curve import RooCurve
    from ..plot.hist import RooHist

    if isinstance(obj, RooHist):
        made = _plotable(obj, "RooHist", "TGraphAsymmErrors")
        weights = obj.y if obj.original is None else obj.original
        made.m.update(_nominalBinWidth=obj.nominal_width, _nSigma=1.0, _entries=obj.entries,
                      _rawEntries=obj.raw_entries, _originalWeights=list(map(float, weights)))
        return made
    if isinstance(obj, RooCurve):
        return _plotable(obj, "RooCurve", "TGraph")
    return foreign(obj)


def _graph(made: Streamed, obj: Any, bits: int) -> None:
    """A ``TGraph``'s members, into the base a plotted thing has of one: its look, its points,
    the bars of one that has them, and the empty list of functions each is made with."""
    held = obj.members
    core = held.get("TGraph", held)
    put(made, "TNamed", {"fName": obj.GetName(), "fTitle": obj.GetTitle(),
                         "TObject": {"fBits": CLIP_FRAME | bits}})
    for look in ("TAttLine", "TAttFill", "TAttMarker"):
        for name, value in core[look].items():
            put(made, name, value)
    put(made, "fNpoints", len(obj.x))
    for name in ("fX", "fY"):
        put(made, name, np.asarray(core[name], dtype=np.float64).tolist())
    for name in ("fEXlow", "fEXhigh", "fEYlow", "fEYhigh"):
        if name in held:
            put(made, name, np.asarray(held[name], dtype=np.float64).tolist())
    put(made, "fFunctions", object_list([]))
    put(made, "fMinimum", core["fMinimum"])
    put(made, "fMaximum", core["fMaximum"])


def _plotable(obj: Any, classname: str, graph: str) -> Streamed:
    """A graph and what ``RooPlotable`` adds: the axis's label, and the heights its points
    and their bars reach, nought among them."""
    from ..plot.frame import _bars

    made = record(classname)
    _graph(made.m[graph], obj, SORTED if classname == "RooCurve" else 0)
    low, high = _bars(obj)
    put(made, "_yAxisLabel", obj.y_label)
    put(made, "_ymin", float(np.min(obj.y - low, initial=0.0)))
    put(made, "_ymax", float(np.max(obj.y + high, initial=0.0)))
    return made
