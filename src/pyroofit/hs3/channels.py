"""A HistFactory channel of an HS3 document made into its density, as ROOT's importer makes it.

Each sample becomes a histogram, the functions its modifiers move it by, and their products -
``<channel>_<sample>_shapes`` of what varies bin by bin and ``_scaleFactors`` of what does not -
and the channel the sum of the samples, times a constraint for each uncertain parameter.
"""

from __future__ import annotations

import math
import sys
from typing import Any

from pyroofit.cmdargs import RooCmdArg
from pyroofit.histfactory.stat import configured, gamma_constraints
from pyroofit.histfactory.systematics import Constraint

from .datasets import binned_data, read_axes
from .document import DependencyMissingError, error, number, text
from .interpolation import FLEXIBLE, PIECEWISE, Interpolation, modifier_code
from .interpolation import read as read_interpolation

__all__ = ["import_channel"]

#: ``HistFactoryImplHelpers``' range of a gamma before it is ranged by its uncertainty.
GAMMA_MIN, GAMMA_MAX = 0.0, 10.0
#: The constraints an earlier version named by their kind, not by the density's name.
LEGACY = ("Gauss", "Poisson", "Const", "Lognormal")


class Channel:
    """What the samples of one channel share while they are imported."""

    def __init__(self, tool: Any, node: dict[str, Any]) -> None:
        self.tool, self.ws = tool, tool.workspace()
        self.full = text(node["name"])
        self.name = self.full.removeprefix("model_")
        self.observables = read_axes(node)
        self.default: Interpolation | None = None
        if "default_interpolation" in node:
            self.default = read_interpolation(
                node["default_interpolation"], f"default_interpolation of channel '{self.full}'"
            )
        self.statistics = node.get("staterror") or {}
        self.gammas: Any = None
        self.constraints: list[Any] = []

    def constrain(self, term: Any) -> None:
        """One more constraint, unless it is there: a parameter of several samples has one."""
        if all(term is not one for one in self.constraints):
            self.constraints.append(term)


def import_channel(tool: Any, node: dict[str, Any]) -> None:
    """``HistFactoryImporter::importArg``."""
    channel = Channel(tool, node)
    if "samples" not in node:
        error(f"no samples in '{channel.full}', skipping.")
    samples = node["samples"]
    data = [binned_data(one.get("data", {}), f"{channel.full}_{text(one['name'])}_dataHist",
                        channel.observables) for one in samples]  # fmt: skip
    _statistics(channel, samples, data)
    shapes, scales = [], []
    for sample, hist in zip(samples, data, strict=True):
        prefix = _Sample(channel, sample, hist).make()
        shapes.append(tool.request(f"{prefix}_shapes", channel.full))
        scales.append(tool.request(f"{prefix}_scaleFactors", channel.full))
    if not channel.constraints:
        tool.emplace("RooRealSumPdf", channel.full, shapes, scales, True)
        return
    total = tool.emplace("RooRealSumPdf", f"{channel.full}_model".removeprefix("model_"), shapes,
                         scales, True)  # fmt: skip
    total.SetTitle(channel.full)
    tool.emplace("RooProdPdf", channel.full, channel.constraints,
                 RooCmdArg("Conditional", [total], channel.observables))  # fmt: skip


# -- the gammas ------------------------------------------------------------------------


def _staterror(sample: dict[str, Any]) -> Any:
    """The sample's ``staterror`` modifier, or ``None``."""
    return next((one for one in sample.get("modifiers", []) if one["type"] == "staterror"), None)


def _statistics(channel: Channel, samples: list[Any], data: list[Any]) -> None:
    """The channel's gammas, constrained by the summed uncertainty of the samples that have a
    share in it."""
    modifiers = [_staterror(one) for one in samples]
    taking = [hist for one, hist in zip(modifiers, data, strict=True) if one]
    if not taking:
        return
    lists = (one["parameters"] for one in modifiers if one and one.get("parameters"))
    channel.gammas = _by_bin(channel, f"mc_stat_{channel.name}", f"stat_{channel.name}",
                             [text(one) for one in next(lists, [])], _relative_errors(taking),
                             text(channel.statistics.get("constraint_type", "Poisson")),
                             number(channel.statistics.get("relThreshold", 0.0)))  # fmt: skip


def _relative_errors(hists: list[Any]) -> list[float]:
    """Each bin's uncertainty, of the histograms together, as a share of what is in it."""
    contents = [sum(column) for column in zip(*(h.weights().tolist() for h in hists), strict=True)]
    squares = [sum(column) for column in
               zip(*(h.weights_squared().tolist() for h in hists), strict=True)]  # fmt: skip
    return [0.0 if total == 0.0 else max(math.sqrt(square) / total, 0.0)
            for total, square in zip(contents, squares, strict=True)]  # fmt: skip


def _by_bin(channel: Channel, name: str, systematic: str, parameters: list[str],
            errors: list[float], kind: str, threshold: float,
            constrained: bool = True) -> Any:  # fmt: skip
    """``createPHF``: a parameter per bin, made where there is none, and - of uncertainties - the
    constraints of them."""
    count = max(len(errors), len(parameters))
    names = parameters or [f"gamma_{systematic}_bin_{i}" for i in range(count)]
    gammas = [channel.ws.arg(one) or channel.tool.variable(one, 1.0, GAMMA_MIN, GAMMA_MAX)
              for one in names]  # fmt: skip
    made = channel.tool.emplace("ParamHistFunc", name, channel.observables, gammas)
    if errors and constrained:
        _constrain_gammas(channel, gammas, errors, kind, threshold)
    elif errors:
        configured(gammas, errors, threshold)
    return made


def _constrain_gammas(channel: Channel, gammas: list[Any], errors: list[float], kind: str,
                      threshold: float) -> None:  # fmt: skip
    if kind == "Const":
        for gamma in gammas:
            gamma.setConstant(True)
        return
    shape = Constraint.Poisson if kind == "Poisson" else Constraint.Gaussian
    for term in gamma_constraints(gammas, errors, threshold, shape)[0]:
        channel.ws.Import(term, RooCmdArg("RecycleConflictNodes"))
        channel.constrain(channel.ws.pdf(term.GetName()))


# -- constraints -----------------------------------------------------------------------


def _named_constraint(channel: Channel, name: str, sample: str) -> Any:
    """``findNamedConstraint``: the density of that name, in the workspace or the document."""
    found = channel.ws.pdf(name)
    if found is None:
        try:
            found = channel.tool.request(name, sample, "RooAbsPdf")
        except DependencyMissingError as missing:
            if missing.child() != name:
                raise
    return found


def _legacy_constraint(channel: Channel, modifier: dict[str, Any], param: Any, kind: str) -> Any:
    """``<parameter>Constraint``: a Gaussian of unit width about the parameter's nominal."""
    if kind != "Gauss":
        error(f"legacy constraint value '{kind}' for modifier '{_title(modifier)}' is a known "
              "constraint type, but it cannot be resolved in this context")  # fmt: skip
    param.setError(1.0)
    name = param.GetName()
    made = channel.ws.arg(f"{name}Constraint")
    if made is None:
        made = channel.tool.emplace("RooGaussian", f"{name}Constraint", param,
                                    channel.ws.var(f"nom_{name}"), 1.0)  # fmt: skip
    return made


def _title(modifier: dict[str, Any]) -> str:
    return text(modifier.get("name", ""))


def _kind(modifier: dict[str, Any], listed: bool) -> str:
    """The kind of constraint the bins of a ``shapesys`` are to have."""
    if "constraint_type" in modifier:
        return text(modifier["constraint_type"])
    kind = text(modifier.get("constraint", "unknown"))
    if not listed and kind not in (*LEGACY, "unknown"):
        error(f"unable to resolve constraint value '{kind}' for modifier '{_title(modifier)}': "
              "this looks like a legacy workspace where the 'constraint' field is not a "
              "supported legacy constraint type")  # fmt: skip
    return kind


def _constraint(channel: Channel, modifier: dict[str, Any], param: Any, sample: str) -> Any:
    """``getOrCreateConstraint``: the one the modifier names - whose width is then the
    parameter's error - or one made for it."""
    named = modifier.get("constraint_name", modifier.get("constraint"))
    if named is None:
        kind = text(modifier.get("constraint_type", "Gauss"))
        if kind not in LEGACY:
            error(f"unknown or invalid constraint for modifier '{_title(modifier)}'")
        return _legacy_constraint(channel, modifier, param, kind)
    found = _named_constraint(channel, text(named), sample)
    if found is not None:
        if found.InheritsFrom("RooGaussian"):
            param.setError(found.sigma.getVal())
        return found
    if "constraint_name" in modifier:
        error(f"unable to find definition of of constraint '{named}' for modifier "
              f"'{_title(modifier)}'")  # fmt: skip
    if named not in LEGACY:
        error(f"unable to resolve constraint value '{named}' for modifier '{_title(modifier)}': "
              "this looks like a legacy workspace where the 'constraint' field is neither a "
              "constraint pdf name nor a supported legacy constraint type")  # fmt: skip
    return _legacy_constraint(channel, modifier, param, text(named))


# -- a sample --------------------------------------------------------------------------


class _Sample:
    """``importHistSample``: one sample's functions, gathered modifier by modifier."""

    def __init__(self, channel: Channel, node: dict[str, Any], data: Any) -> None:
        self.channel, self.node, self.tool = channel, node, channel.tool
        self.name = text(node["name"])
        self.prefix = f"{channel.full}_{self.name}"
        self.hist = self.tool.emplace("RooHistFunc", f"hist_{self.prefix}", channel.observables,
                                      data)  # fmt: skip
        self.hist.SetTitle(self.name)
        self.shapes = [self.tool.emplace("RooBinWidthFunction", f"{self.prefix}_binWidth",
                                         self.hist, True)]  # fmt: skip
        self.norms: list[Any] = []
        #: Of each normalisation systematic: its parameter, low and high values, and code.
        self.overall: list[tuple[Any, float, float, int]] = []
        #: Of each shape systematic: its low and high histograms, parameter, and code.
        self.varied: list[tuple[Any, Any, Any, int]] = []

    def make(self) -> str:
        """The two products, in the workspace; what their names start with."""
        if _staterror(self.node):
            self.shapes.append(self.channel.gammas)
        if "modifiers" in self.node:
            for index, modifier in enumerate(self.node["modifiers"]):
                self._modify(modifier, index)
            self._interpolated()
        self.tool.emplace("RooProduct", f"{self.prefix}_shapes", self.shapes)
        if self.norms:
            self.tool.emplace("RooProduct", f"{self.prefix}_scaleFactors", self.norms)
        else:
            self.tool.emplace("RooConstVar", f"{self.prefix}_scaleFactors", 1.0)
        return self.prefix

    def _interpolated(self) -> None:
        if self.overall:
            params, lows, highs, codes = (list(one) for one in zip(*self.overall, strict=True))
            name = f"{self.name}_{self.channel.name}_epsilon"
            self.norms.append(self.tool.emplace("FlexibleInterpVar", name, params, 1.0, lows,
                                                highs, codes))  # fmt: skip
        if not self.varied:
            self.shapes.append(self.hist)
            return
        low, high, params, codes = (list(one) for one in zip(*self.varied, strict=True))
        made = self.tool.emplace("PiecewiseInterpolation", f"histoSys_{self.prefix}", self.hist,
                                 low, high, params, codes)  # fmt: skip
        made.setPositiveDefinite()
        self.shapes.append(made)

    def _modify(self, modifier: dict[str, Any], index: int) -> None:
        kind = text(modifier["type"])
        name = text(modifier.get("name", modifier.get("parameter", f"syst_{index}")))
        if kind == "staterror":  # the channel's, not the sample's
            return
        making = {"normfactor": self._factor, "normsys": self._overall, "histosys": self._varied,
                  "shapesys": self._per_bin, "shapefactor": self._per_bin,
                  "custom": self._custom}.get(kind)  # fmt: skip
        if making is None:
            error(f"modifier '{name}' of unknown type '{kind}'")
        making(modifier, name)

    def _factor(self, modifier: dict[str, Any], name: str) -> None:
        param = self.channel.ws.arg(name) or self.tool.variable(name, 1.0, -3, 5)
        param.setError(0.0)
        self.norms.append(param)
        if any(key in modifier for key in ("constraint", "constraint_name", "constraint_type")):
            self.channel.constrain(_constraint(self.channel, modifier, param, self.name))

    def _parameter(self, modifier: dict[str, Any], name: str) -> Any:
        """The systematic's parameter, and its nominal value - a constant."""
        called = text(modifier.get("parameter", f"alpha_{name}"))
        ws = self.channel.ws
        nominal = ws.arg(f"nom_{called}") or self.tool.variable(f"nom_{called}", 0.0, -10, 10)
        nominal.setConstant(True)
        return ws.arg(called) or self.tool.variable(called, 0.0, -5, 5)

    def _code(self, modifier: dict[str, Any], name: str, type_name: str, kind: str) -> int:
        context = (f"interpolation for {type_name} modifier '{name}' in sample '{self.name}' of "
                   f"channel '{self.channel.name}'")  # fmt: skip
        return modifier_code(modifier, self.channel.default, kind, context)

    def _overall(self, modifier: dict[str, Any], name: str) -> None:
        param = self._parameter(modifier, name)
        code = self._code(modifier, name, "normsys", FLEXIBLE)
        low, high = (number(modifier["data"][key]) for key in ("lo", "hi"))
        if code == 4:  # interpolated in the logarithm, so kept above zero
            low, high = (one if one > 0 else sys.float_info.epsilon for one in (low, high))
        self.overall.append((param, low, high, code))
        self.channel.constrain(_constraint(self.channel, modifier, param, self.name))

    def _varied(self, modifier: dict[str, Any], name: str) -> None:
        param = self._parameter(modifier, name)
        sides = []
        for key, side in (("lo", "Low"), ("hi", "High")):
            called = f"{name}{side}_{self.prefix}"
            data = binned_data(modifier["data"][key], called, self.channel.observables)
            sides.append(self.tool.emplace("RooHistFunc", called, self.channel.observables, data))
        code = self._code(modifier, name, "histosys", PIECEWISE)
        self.varied.append((*sides, param, code))
        self.channel.constrain(_constraint(self.channel, modifier, param, self.name))

    def _per_bin(self, modifier: dict[str, Any], name: str) -> None:
        """``shapesys`` and ``shapefactor``: a parameter per bin, constrained by the densities
        named or by ones made of the uncertainties."""
        errors = [number(one) for one in (modifier.get("data") or {}).get("vals", [])]
        names = [text(one) for one in modifier.get("parameters", [])]
        if not errors and not names:
            error(f"unable to instantiate shapesys '{name}' with neither values nor parameters!")
        listed = "constraints" in modifier
        terms = self._listed(modifier, max(len(errors), len(names))) if listed else []
        kind = _kind(modifier, listed)
        self.shapes.append(_by_bin(self.channel, f"{self.channel.name}_{name}_ShapeSys", name,
                                   names, errors, kind, 0.0, not listed))  # fmt: skip
        for term in terms:
            self.channel.constrain(term)

    def _listed(self, modifier: dict[str, Any], count: int) -> Any:
        """The constraints named for the bins, which are all in the list: ``null`` for none."""
        found = []
        for name in modifier["constraints"]:
            term = None if name is None else _named_constraint(self.channel, text(name), self.name)
            if name is not None and term is None:
                error(f"unable to find definition of constraint '{name}' for modifier "
                      f"'{_title(modifier)}'")  # fmt: skip
            found.append(term)
        if len(found) != count:
            error(f"modifier '{_title(modifier)}' has {len(found)} constraints, but {count} "
                  "parameters")  # fmt: skip
        return [term for term in found if term is not None]

    def _custom(self, modifier: dict[str, Any], name: str) -> None:
        """A function of the workspace's: of the observables a shape, else a factor."""
        found = self.channel.ws.function(name)
        if found is None:
            error(f"unable to find custom modifier '{name}'")
        varies = any(found.dependsOn(one) for one in self.channel.observables)
        (self.shapes if varies else self.norms).append(found)
