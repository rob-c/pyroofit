"""A channel's density taken apart into HistFactory's samples and modifiers.

The sum is of products, and each factor of a product is known by what it is and by the name
HistFactory gives it: a histogram the sample's contents, a variable a normalisation factor, a
``FlexibleInterpVar`` the normalisation systematics, a ``ParamHistFunc`` a parameter per bin.
What is none of these goes by its own name, as a ``custom`` modifier.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .document import error, warning
from .interpolation import EXPONENTIAL, FLEXIBLE, LINEAR, PIECEWISE, Interpolation, described

__all__ = ["Channel", "Modifier", "PerBin", "Sample", "read_channel"]


@dataclass
class Modifier:
    """A parameter that scales a sample, or moves its normalisation or its shape between a low
    and a high variation."""

    name: str
    param: Any
    constraint: Any = None
    low: Any = None
    high: Any = None
    interpolation: Interpolation | None = None


@dataclass
class PerBin:
    """A parameter for each bin, and each one's constraint and relative uncertainty."""

    name: str
    params: list[Any]
    constraints: list[Any] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)


@dataclass
class Sample:
    """One sample: its contents, and its modifiers by kind."""

    name: str
    contents: list[float] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    factors: list[Modifier] = field(default_factory=list)
    overall: list[Modifier] = field(default_factory=list)
    varied: list[Modifier] = field(default_factory=list)
    per_bin: list[PerBin] = field(default_factory=list)
    custom: list[Any] = field(default_factory=list)
    gammas: list[Any] = field(default_factory=list)


@dataclass
class Channel:
    """The samples of a channel, by name, and what its statistical uncertainty is made of."""

    name: str
    samples: list[Sample] = field(default_factory=list)
    observables: Any = None
    bins: int = 0
    #: Of each bin: the contents of the samples in the statistical uncertainty, their squares,
    #: and the uncertainty relative to the first.
    total: dict[int, float] = field(default_factory=dict)
    squares: dict[int, float] = field(default_factory=dict)
    relative: dict[int, float] = field(default_factory=dict)


# -- constraints -----------------------------------------------------------------------


def constraint_relative_error(constraint: Any, gamma: Any) -> float:
    """``constraintRelError``: what a gamma's constraint says its uncertainty is."""
    if constraint.InheritsFrom("RooPoisson"):
        return 1.0 / math.sqrt(_tau(constraint, gamma))
    if constraint.InheritsFrom("RooGaussian"):
        return float(constraint.sigma.getVal() / constraint.mean.getVal())
    error("currently, only RooPoisson and RooGaussian are supported as constraint types")


def _tau(constraint: Any, gamma: Any) -> float:
    """The events the Poisson constraint's mean multiplies its gamma by."""
    mean = constraint.mean
    if not mean.InheritsFrom("RooProduct"):
        error(f"Poisson gamma constraint mean is not a RooProduct: {constraint.GetName()}")
    for one in mean.servers():
        if one is not gamma and (one.isConstant() or one.GetName().endswith("_tau")):
            return float(one.getVal())
    error(f"Could not find tau component in Poisson gamma constraint mean: {constraint.GetName()}")


# -- taking a channel apart ------------------------------------------------------------


def _factors(node: Any) -> list[Any]:
    """``collectElements``: the factors of a product, and of the products among them."""
    if not node.InheritsFrom("RooProduct"):
        return [node]
    return [one for factor in node.terms for one in _factors(factor)]


class _Reader:
    """The sample being read, and the channel it is read into."""

    def __init__(self, channel: Channel, sample: Sample, tool: Any) -> None:
        self.channel, self.sample, self.tool = channel, sample, tool
        self.piecewise: Any = None
        self.by_bin: list[Any] = []

    def where(self, kind: str, name: str) -> str:
        return (f"{kind} modifier '{name}' in sample '{self.sample.name}' of channel "
                f"'{self.channel.name}'")  # fmt: skip

    def contents(self, histogram: Any) -> None:
        """``updateObservables``: the first histogram's axes are the channel's, and the first of
        the sample its contents."""
        data = histogram.dataHist()
        if self.channel.observables is None:
            self.channel.observables = list(data.get())
            self.channel.bins = data.numEntries()
        if not self.sample.contents:
            self.sample.contents = [float(one) for one in data.weights()]

    def take(self, elements: list[Any]) -> None:
        for one in elements:
            if "binWidth" not in one.GetName():  # written by the axes
                self._kinds().get(type(one).__name__, self._custom)(one)

    def _kinds(self) -> dict[str, Callable[[Any], None]]:
        return {"RooConstVar": self._constant, "RooRealVar": self._factor,
                "RooHistFunc": self.contents, "ParamHistFunc": self._per_bin,
                "FlexibleInterpVar": self._overall, "PiecewiseInterpolation": self._piecewise,
                "RooFormulaVar": self._formula}  # fmt: skip

    def _custom(self, one: Any) -> None:
        self.sample.custom.append(one)

    def _constant(self, one: Any) -> None:
        if one.getVal() != 1.0:
            self.sample.factors.append(Modifier(one.GetName(), one))

    def _factor(self, one: Any) -> None:
        """A normalisation factor - once for each Gaussian the workspace has of it."""
        name = one.GetName()
        found = [pdf for pdf in self.tool.workspace().allPdfs()
                 if pdf.InheritsFrom("RooGaussian") and pdf.x.GetName() == name]  # fmt: skip
        self.sample.factors += [Modifier(name, one, pdf) for pdf in found or [None]]

    def _per_bin(self, one: Any) -> None:
        plain = all(gamma.InheritsFrom("RooRealVar") for gamma in one.gammas)
        (self.by_bin if plain else self.sample.custom).append(one)

    def _piecewise(self, one: Any) -> None:
        if self.piecewise is None:
            self.piecewise = one
        else:
            self._custom(one)

    def _constrained(self, param: Any) -> Any:
        """The constraint of a systematic's parameter: one that has none must be constant."""
        found = self.tool.constraint_of(param)
        if found is None and not param.isConstant():
            error(f"cannot find constraint for {param.GetName()}")
        return found

    def _overall(self, one: Any) -> None:
        """The systematics of a ``FlexibleInterpVar``, of which there may be several."""
        for param, low, high, code in zip(one.params, one.low(), one.high(),
                                          one.interpolationCodes(), strict=True):  # fmt: skip
            name = param.GetName().removeprefix("alpha_")
            constraint = self._constrained(param)
            way = described(code, FLEXIBLE, self.where("normsys", name))
            self.sample.overall.append(Modifier(name, param, constraint, low, high, way))

    def _formula(self, one: Any) -> None:
        """A formula that is a product, factor by factor: a variable is one, and ``1 + 0.1*a`` a
        systematic; anything else is a formula of its own."""
        from .formulae import factors_of, systematic_of

        parts = factors_of(one)
        if not parts:
            self._custom(one)
            return
        by_name = {arg.GetName(): arg for arg in one.actual}
        plain = []
        made = 0
        for part in parts:
            systematic = None
            if part in by_name:
                plain.append(by_name[part])
            elif (systematic := systematic_of(part, by_name, self.tool)) is not None:
                self.sample.overall.append(systematic)
            else:
                self._custom(type(one)(f"{one.GetName()}_part{made}", part, list(one.actual)))
                made += 1
        self.take(plain)

    def finish(self) -> Sample:
        """The modifiers that wait for the sample's contents, and each kind by name."""
        if self.piecewise is not None:
            if self.piecewise.nominal.InheritsFrom("RooHistFunc"):
                self.contents(self.piecewise.nominal)
            self._shapes(self.piecewise)
        for one in self.by_bin:
            if one.GetName().startswith("mc_stat_"):
                self._statistics(one)
            else:
                self.sample.per_bin.append(self._systematic_by_bin(one))
        for group in (self.sample.factors, self.sample.overall, self.sample.varied,
                      self.sample.per_bin):  # fmt: skip
            group.sort(key=lambda found: found.name)  # type: ignore[attr-defined]
        return self.sample

    def _shapes(self, one: Any) -> None:
        for param, low, high, code in zip(one.params, one.lows, one.highs,
                                          one.interpolationCodes(), strict=True):  # fmt: skip
            if not (low.InheritsFrom("RooHistFunc") and high.InheritsFrom("RooHistFunc")):
                continue
            name = param.GetName().removeprefix("alpha_")
            constraint = self._constrained(param)
            way = described(code, PIECEWISE, self.where("histosys", name))
            sides = ([float(v) for v in side.dataHist().weights()] for side in (low, high))
            self.sample.varied.append(Modifier(name, param, constraint, *sides, way))

    def _statistics(self, one: Any) -> None:
        """The channel's gammas: this sample's share of each bin, and the bin's uncertainty."""
        channel = self.channel
        for index, gamma in enumerate(one.gammas):
            content = self.sample.contents[index]
            channel.total[index] = channel.total.get(index, 0.0) + content
            channel.squares[index] = channel.squares.get(index, 0.0) + content * content
            constraint = self.tool.constraint_of(gamma)
            if constraint is not None:
                channel.relative[index] = constraint_relative_error(constraint, gamma)
        self.sample.gammas = list(one.gammas)

    def _systematic_by_bin(self, one: Any) -> PerBin:
        """``shapesys``, each parameter with its constraint - or ``shapefactor``, without."""
        full = one.GetName()
        name = full.removeprefix(f"{self.channel.name}_")
        named = re.fullmatch(r"(.*?)_([sS]hape(?:Sys|Factor))", name)
        if named is None:
            error(f"unknown type of shapesys {full}")
        found = PerBin(named[1], list(one.gammas))
        for gamma in one.gammas:
            constraint = None
            if named[2].endswith("Sys"):
                constraint = self.tool.constraint_of(gamma) or self._constrained_by_name(gamma)
            relative = 0.0 if constraint is None else constraint_relative_error(constraint, gamma)
            found.constraints.append(constraint)
            found.errors.append(relative)
        return found

    def _constrained_by_name(self, gamma: Any) -> Any:
        found = self.tool.workspace().pdf(f"{gamma.GetName()}Constraint")
        return found if found is not None else self._constrained(gamma)


def _sample_name(function: str, channel: str, density: str) -> str:
    """What is left of a sample's function's name without what HistFactory puts about it."""
    name = function.removeprefix("L_x_").removesuffix("_shapes")
    return name.removesuffix(f"_{channel}").removeprefix(f"{density}_")


def read_channel(tool: Any, density: str, total: Any) -> Channel:
    """``readChannel``: the sum ``total`` taken apart, its samples by name."""
    channel = Channel(density.removeprefix("model_").removesuffix("_model"))
    for function, scale in zip(total.funcs, total.coefs, strict=True):
        name = _sample_name(function.GetName(), channel.name, density)
        reader = _Reader(channel, Sample(name), tool)
        reader.take([*_factors(function), *_factors(scale)])
        channel.samples.append(reader.finish())
    channel.samples.sort(key=lambda sample: sample.name)
    return channel


# -- modifiers met twice ---------------------------------------------------------------


def settle(channel: Channel) -> None:
    """``canonicalizeModifiers``: two systematics of one name made one where that means the same,
    and any other modifier met twice refused; then each sample's share of the statistical
    uncertainty."""
    for sample in channel.samples:
        sample.overall = _merged(channel, sample, sample.overall, "normsys", _multiplied)
        sample.varied = _merged(channel, sample, sample.varied, "histosys", _added)
        _once_each(channel, sample)
        if sample.gammas:
            sample.errors = [0.0] * len(sample.contents)
            for index, relative in channel.relative.items():
                share = relative * channel.total[index] / math.sqrt(channel.squares[index])
                sample.errors[index] = _rounded(share * sample.contents[index], 7)


def _rounded(value: float, digits: int) -> float:
    """``round_prec``: so many significant digits, so that what a contents' uncertainty was comes
    back without the rounding of having been worked out again."""
    if value == 0.0:
        return 0.0
    scale = math.pow(10, math.floor(math.log10(abs(value))) + 1 - digits)
    return scale * _half_away(value / scale)


def _half_away(value: float) -> float:
    """``std::round``: halves away from zero, where Python's go to the even neighbour."""
    return math.copysign(math.floor(abs(value) + 0.5), value)


def _twice(channel: Channel, sample: Sample, kind: str, name: str, why: str) -> None:
    error(f"cannot combine duplicate modifier '{name}' of type '{kind}' in sample '{sample.name}' "
          f"of channel '{channel.name}': {why}")  # fmt: skip


def _merged(channel: Channel, sample: Sample, given: list[Modifier], kind: str,
            combine: Callable[[Sample, Modifier, Modifier], str]) -> list[Modifier]:  # fmt: skip
    """Those of one name - which are next to each other - combined, with a warning."""
    found: list[Modifier] = []
    counts: dict[str, int] = {}
    for one in given:
        counts[one.name] = counts.get(one.name, 0) + 1
        if counts[one.name] == 1:
            found.append(one)
            continue
        why = _unlike(found[-1], one) or combine(sample, found[-1], one)
        if why:
            _twice(channel, sample, kind, one.name, why)
    for name, count in counts.items():
        if count > 1:
            warning(f"combined {count} duplicate modifiers named '{name}' of type '{kind}' in "
                    f"sample '{sample.name}' of channel '{channel.name}'")  # fmt: skip
    return found


def _unlike(one: Modifier, other: Modifier) -> str:
    """Why two modifiers are not of one kind, or nothing."""
    if one.constraint is not other.constraint:
        return "constraint metadata differs"
    if one.param is not other.param:
        return "parameter metadata differs"
    return "" if one.interpolation == other.interpolation else "interpolation behaviours differ"


def _multiplied(sample: Sample, one: Modifier, other: Modifier) -> str:
    if one.interpolation not in (EXPONENTIAL, Interpolation("mult", "exp")):
        return "multiplicative combination is only valid for log-space interpolation"
    one.low, one.high = one.low * other.low, one.high * other.high
    return ""


def _added(sample: Sample, one: Modifier, other: Modifier) -> str:
    if one.interpolation != LINEAR:
        return "this interpolation cannot currently be combined for duplicate histosys modifiers"
    sides = (one.low, one.high, other.low, other.high)
    if any(len(side) != len(sample.contents) for side in sides):
        return "histogram binning differs"
    for mine, theirs in ((one.low, other.low), (one.high, other.high)):
        for index, nominal in enumerate(sample.contents):
            mine[index] += theirs[index] - nominal
    return ""


def _once_each(channel: Channel, sample: Sample) -> None:
    """``ensureUniqueModifiers``."""
    groups = {"normfactor": [one.name for one in sample.factors],
              "shapesys": [one.name for one in sample.per_bin],
              "custom": [one.GetName() for one in sample.custom]}  # fmt: skip
    why = "this modifier type cannot be combined without changing its meaning"
    for kind, names in groups.items():
        for index, name in enumerate(names):
            if name in names[:index]:
                _twice(channel, sample, kind, name, why)
