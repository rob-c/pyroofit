"""A HistFactory channel written as the standard's ``histfactory_dist``: samples and modifiers."""

from __future__ import annotations

from typing import Any

from .datasets import plain
from .document import append, error, warning
from .domains import axis_of
from .interpolation import EXPONENTIAL, Interpolation
from .samples import Channel, Modifier, PerBin, Sample, read_channel, settle

__all__ = ["write_channel"]


def write_channel(tool: Any, density: Any, node: dict[str, Any]) -> bool:
    """``tryExportHistFactory``: the node filled with the channel ``density`` is - a sum of
    samples, or that times its constraints - or ``False`` for what is not one."""
    total, constraints = _parts(density)
    if total is None or not all(_is_sample(one) for one in total.funcs):
        return False
    channel = read_channel(tool, density.GetName(), total)
    if not channel.samples or not all(one.contents for one in channel.samples):
        return False
    settle(channel)
    _warn_of_lost(tool, channel, constraints)
    _queue(tool, channel, total)
    _write(channel, node)
    return True


def _parts(density: Any) -> tuple[Any, list[Any]]:
    """The one sum of samples in the density, and the other factors."""
    if density.InheritsFrom("RooRealSumPdf"):
        return density, []
    factors = list(density.pdfs)
    sums = [one for one in factors if one.InheritsFrom("RooRealSumPdf")]
    return (sums[0] if len(sums) == 1 else None), [one for one in factors if one not in sums]


def _is_sample(one: Any) -> bool:
    return bool(one.InheritsFrom("RooProduct") or one.InheritsFrom("RooRealSumPdf"))


def _systematics(sample: Sample) -> list[Modifier]:
    return [*sample.factors, *sample.overall, *sample.varied]


def _warn_of_lost(tool: Any, channel: Channel, constraints: list[Any]) -> None:
    """A constraint of none of the channel's parameters is written, and not read back with it."""
    params = []
    for sample in channel.samples:
        params += [one.param for one in _systematics(sample)]
        params += [param for one in sample.per_bin for param in one.params]
        params += sample.gammas
    for constraint in constraints:
        if not params or not constraint.dependsOn(params):
            warning(f"losing constraint term '{constraint.GetName()}', implicit constraints are "
                    "not supported by HS3 yet! The term will appear in the HS3 file, but will "
                    "not be picked up when creating a likelihood from it! You will have to add "
                    "it manually as an external constraint.")  # fmt: skip
            tool.queueExport(constraint)


def _is_there(term: Any) -> bool:
    return term is not None


def _queue(tool: Any, channel: Channel, total: Any) -> None:
    """What the channel's node only names, to be written after it: the constraints, the custom
    functions, and the parameters but for the global observables."""
    for sample in channel.samples:
        named = [one.constraint for one in _systematics(sample)]
        for by_bin in sample.per_bin:
            named += by_bin.constraints
        for one in filter(_is_there, [*named, *sample.custom]):
            tool.queueExport(one)
    for param in total.getParameters(channel.observables):
        if not param.GetName().startswith("nom_"):
            tool.queueExport(param)


def _usual(channel: Channel) -> Interpolation | None:
    """``defaultInterpolation``: the one most systematics have, HistFactory's own among equals."""
    counts: dict[Interpolation, int] = {}
    for sample in channel.samples:
        for one in (*sample.overall, *sample.varied):
            assert one.interpolation is not None
            counts[one.interpolation] = counts.get(one.interpolation, 0) + 1
    if not counts:
        return None
    order = sorted(counts, key=lambda one: (one.type, one.inside, one.outside or ""))
    return max(order, key=lambda one: (counts[one], one == EXPONENTIAL))


def _write(channel: Channel, node: dict[str, Any]) -> None:
    usual = _usual(channel)
    node["type"] = "histfactory_dist"
    if usual is not None:
        node["default_interpolation"] = usual.node()
    node["axes"] = [axis_of(one.GetName(), one.getBinning()) for one in channel.observables]
    node["samples"] = []
    for sample in channel.samples:
        made = append(node["samples"], sample.name)
        made["modifiers"] = _modifiers(channel, sample, usual)
        made["data"] = {"contents": _binned(channel, sample.contents, "")}
        if sample.errors:
            made["data"]["errors"] = _binned(channel, sample.errors, " errors")


def _binned(channel: Channel, values: list[float], what: str) -> list[Any]:
    if len(values) != channel.bins:
        error(f"inconsistent binning: {channel.bins} bins expected, but {len(values)} found in "
              f"nominal histogram{what}!")  # fmt: skip
    return plain(values)


def _modifiers(channel: Channel, sample: Sample, usual: Any) -> list[dict[str, Any]]:
    """The sample's modifiers, kind by kind."""
    found = [_modifier(one, "normfactor") for one in sample.factors]
    for one in sample.overall:
        sides = {"lo": float(one.low), "hi": float(one.high)}
        found.append({**_modifier(one, "normsys", usual), "data": sides})
    found += [_varied(channel, one, usual) for one in sample.varied]
    found += [_by_bin(by_bin) for by_bin in sample.per_bin]
    found += [{"name": one.GetName(), "type": "custom"} for one in sample.custom]
    if sample.gammas:
        names = [one.GetName() for one in sample.gammas]
        found.append({"name": "staterror", "type": "staterror", "parameters": names})
    return found


def _varied(channel: Channel, one: Modifier, usual: Any) -> dict[str, Any]:
    made = _modifier(one, "histosys", usual)
    made["data"] = {"lo": {"contents": _binned(channel, one.low, "")},
                    "hi": {"contents": _binned(channel, one.high, "")}}  # fmt: skip
    return made


def _modifier(one: Modifier, kind: str, usual: Any = None) -> dict[str, Any]:
    made = {"name": one.name, "parameter": one.param.GetName(), "type": kind}
    if one.constraint is not None:
        made["constraint"] = one.constraint.GetName()
    if one.interpolation is not None and one.interpolation != usual:
        made["interpolation"] = one.interpolation.node()
    return made


def _by_bin(one: PerBin) -> dict[str, Any]:
    made = {"name": one.name, "type": "shapesys", "data": {"vals": one.errors},
            "parameters": [param.GetName() for param in one.params]}  # fmt: skip
    if any(map(_is_there, one.constraints)):
        made["constraints"] = [None if term is None else term.GetName() for term in one.constraints]
    return made
