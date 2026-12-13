"""The domains of an HS3 document: each variable's range and bins, by the name of the domain.

A variable's own range is its axis in ``default_domain``, and each named range of it an axis in
the domain of that name.
"""

from __future__ import annotations

from typing import Any

from pyroofit.binning import RooBinning
from pyroofit.variables import INFINITY, RooRealVar, is_infinite

from .document import append, error, named, number, text

__all__ = ["Domains", "axis_of", "product_domain"]

#: The domain of the variables' own ranges.
DEFAULT = "default_domain"


def bin_edges(binning: Any) -> list[float]:
    """The boundaries of uneven bins, from the lowest bin's lower one."""
    return [float(one) for one in binning.array()]


def rebinned(edges: list[float]) -> RooBinning:
    """Bins of these boundaries, as ROOT adds them one at a time."""
    made = RooBinning(edges[0], edges[-1])
    for edge in edges[1:-1]:
        made.addBoundary(edge)
    return made


def axis_of(name: str, binning: Any) -> dict[str, Any]:
    """``writeAxisBinning``: a dataset's axis - its range and number of bins, or its edges."""
    if not binning.isUniform():
        return {"name": name, "edges": bin_edges(binning)}
    return {"name": name, "min": float(binning.lowBound()), "max": float(binning.highBound()),
            "nbins": int(binning.numBins())}  # fmt: skip


def _domain_axis(name: str, binning: Any) -> dict[str, Any]:
    """A domain's axis: its ends, ``null`` where it has none, and its bins."""
    low, high = float(binning.lowBound()), float(binning.highBound())
    made: dict[str, Any] = {
        "name": name,
        "min": None if is_infinite(low) else low,
        "max": None if is_infinite(high) else high,
    }
    if not binning.isUniform():
        made["edges"] = bin_edges(binning)
    else:
        made["nbins"] = int(binning.numBins())
    return made


def product_domain(axes: dict[str, Any]) -> dict[str, Any]:
    """A domain of these axes, which are written by name."""
    return {"type": "product_domain", "axes": [axes[name] for name in sorted(axes)]}


def domain_of(variables: Any) -> dict[str, Any]:
    """The domain of these variables' own ranges."""
    names = {one.GetName(): _domain_axis(one.GetName(), one.getBinning()) for one in variables}
    return product_domain(names)


def _end(axis: dict[str, Any], key: str, infinite: float) -> float:
    """An end of the axis: the first or last of its edges if only those are given."""
    if key in axis:
        return infinite if axis[key] is None else number(axis[key])
    edges = axis.get("edges") or [infinite]
    return number(edges[0 if infinite < 0 else -1])


def _apply_bins(var: Any, axis: dict[str, Any], name: str | None = None) -> None:
    edges = [number(one) for one in axis.get("edges") or []]
    if edges:
        var.setBinning(rebinned(edges), name)
    elif axis.get("nbins"):
        var.setBins(int(number(axis["nbins"])), name)


class Domains:
    """Every domain, by name, and in each every variable's axis by the variable's."""

    def __init__(self) -> None:
        self._axes: dict[str, dict[str, dict[str, Any]]] = {}

    # -- from a document ----------------------------------------------------------------

    def read(self, domains: Any) -> None:
        if named(domains, DEFAULT) is None:
            error(f'"domains" do not contain "{DEFAULT}"')
        for domain in domains or []:
            if domain.get("type") != "product_domain":
                error('only domains of type "product_domain" are currently supported!')
            axes = self._axes.setdefault(text(domain["name"]), {})
            for axis in domain["axes"]:
                axes.setdefault(text(axis["name"]), {}).update(axis)

    def has(self, name: str) -> bool:
        return any(name in axes for axes in self._axes.values())

    def populate(self, ws: Any) -> None:
        """A variable for each axis of the default domain the workspace has none for - and a
        range for each of the other domains."""
        for name, axis in sorted(self._axes.get(DEFAULT, {}).items()):
            if ws.arg(name) is None:
                ends = _end(axis, "min", -INFINITY), _end(axis, "max", INFINITY)
                var = RooRealVar(name, name, *ends)
                _apply_bins(var, axis)
                ws.Import(var)
        for domain in sorted(set(self._axes) - {DEFAULT}):
            for name, axis in sorted(self._axes[domain].items()):
                var = ws.var(name)
                if var is not None:
                    var.setRange(domain, _end(axis, "min", -INFINITY), _end(axis, "max", INFINITY))
                    _apply_bins(var, axis, domain)

    def configure(self, var: Any) -> None:
        """``writeVariable``: the variable given its axis of the default domain."""
        axis = self._axes.get(DEFAULT, {}).get(var.GetName())
        if axis is None:
            return
        for key, infinite, unset, move in (
            ("min", -INFINITY, var.removeMin, var.setMin),
            ("max", INFINITY, var.removeMax, var.setMax),
        ):
            end = _end(axis, key, infinite)
            if is_infinite(end):
                unset()
            else:
                move(end)
        _apply_bins(var, axis)

    # -- to a document ------------------------------------------------------------------

    def take(self, var: Any) -> None:
        """``readVariable``: the variable's own range, and each it has a name for."""
        for name in var.getBinningNames():
            axes = self._axes.setdefault(name or DEFAULT, {})
            axes[var.GetName()] = _domain_axis(var.GetName(), var.getBinning(name))

    def write(self, domains: list[Any]) -> None:
        """Each domain the document has not got yet, by name."""
        for name in sorted(self._axes):
            if named(domains, name) is None:
                append(domains, name).update(product_domain(self._axes[name]))
