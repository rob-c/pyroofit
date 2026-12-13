"""``RooLagrangianMorphFunc``: a distribution as the couplings of a Lagrangian change it.

Simulating a distribution at every value of an effective field theory's
couplings is too much; it is simulated at a few, and any other point is the
sum of those samples with weights that are polynomials of the couplings
(:mod:`.formulas`). The samples are read from a file's folders as the function
is made (:mod:`.inputs`); the weights, and the ``RooRealSumFunc`` that adds the
samples with them, the first time a value is asked for - and afresh by every
copy RooFit makes of the function to fit or to generate with, which is why the
lines that say so are printed more than once.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from pyhist.hist import Histogram

from ... import cout
from ...collections import RooArgList, as_list
from ...histograms import WRAP
from ...messages import PROGRESS, log
from ...printing import address, g
from ...real import Context, RooAbsReal
from ...variables import RooRealVar
from ..realsum import RooRealSumFunc
from ..wrapper import RooWrapperPdf
from . import inputs
from .cache import Cache, samples_needed
from .formulas import operators_of, set_parameter, set_parameters, valid_name
from .inputs import Config

__all__ = ["RooLagrangianMorphFunc"]


def _constant(name: str, value: float, low: float, high: float) -> Any:
    made = RooRealVar(name, name, value, low, high)
    made.setConstant(True)
    return made


def _flags() -> list[Any]:
    """``nNP0`` to ``nNP4``: what multiplies the terms of so many new-physics couplings."""
    found = []
    for order in range(5):
        found.append(_constant(f"nNP{order}", 1.0, 0.0, 1.0))
        found[-1].setStringAttribute("NewPhysics", str(order))
    return found


class RooLagrangianMorphFunc(RooAbsReal):
    """The samples a :class:`~.inputs.Config` names, morphed to its couplings' values."""

    Config = Config

    def __init__(self, name: Any, title: Any, config: Any) -> None:
        super().__init__(name, title)
        self._config = config
        self._scale = 1.0
        self._cache: Any = None
        self._folders = [str(one) for one in config.folderNames]
        self.non_interfering = [[str(one) for one in group] for group in config.nonInterfering]
        with inputs.opened(str(config.fileName)) as file:
            self._read(file)
        self.flags = self._list_proxy("flags", _flags())
        self._setup()

    def _read(self, file: Any) -> None:
        """``readParameters`` and ``collectInputs``: the couplings, the flags and the samples."""
        config = self._config
        for folder in self._folders:
            config.paramCards[folder] = inputs.parameters_of(file, folder, "param_card", True)
            config.flagValues[folder] = inputs.parameters_of(file, folder, "flags", False)
        self.samples, self.flag_values = config.paramCards, config.flagValues
        wanted = str(config.observableName)
        if config.observable is not None and not wanted:
            wanted = config.observable.GetName()
        log(self, PROGRESS, "InputArguments", "initializing physics inputs from file "
            f"{file.GetName()} with object name(s) '{wanted}'")  # fmt: skip
        example = inputs.example_of(file, self._folders, wanted)
        var = self._set_up_observable(wanted, example)
        found = inputs.histograms_of(self.GetName(), file, self.samples, var, wanted,
                                     bool(config.normalize))  # fmt: skip
        self.physics = self._list_proxy("physics", list(found.values()))

    def _set_up_observable(self, name: str, example: Any) -> Any:
        """``setupObservable``: the variable given, or one with the histogram's range; and the
        inverse of its bins' width, which makes the samples densities."""
        var = self._config.observable
        if var is None:
            axis = example.GetXaxis()
            var = RooRealVar(name, name, axis.GetXmin(), axis.GetXmax())
            var.setBins(example.GetNbinsX())
        width = f"binWidth_{valid_name(var.GetName())}"
        density = var.numBins() / (var.getMax() - var.getMin())
        self.observables = self._list_proxy("observables", [var])
        made = RooRealVar(width, width, density)
        made.setConstant(True)
        self.bin_widths = self._list_proxy("binWidths", [made])
        return var

    def _setup(self) -> None:
        """``setup``: the vertices - one of all the couplings, or the production's and the
        decay's - and the variables their couplings are made of."""
        config = self._config
        named = [("!couplings", config.couplings)]
        if not len(config.couplings):
            named = [("!production", config.prodCouplings), ("!decay", config.decCouplings)]
            log(self, PROGRESS, "InputArguments", "prod/dec couplings provided")
            log(self, PROGRESS, "InputArguments", "adding non-own operators")
        every = [one for _, given in named for one in as_list(given)]
        self.operators = self._list_proxy("operators", operators_of(every))
        self.vertices = [self._list_proxy(name, as_list(given)) for name, given in named]

    # -- the function made of the samples ---------------------------------------------------

    def _made(self) -> Cache:
        """``getCache``: the weights and the sum, worked out the first time they are needed."""
        if self._cache is None:
            self._announce_cache()
            self._cache = Cache(self)
        return self._cache

    def _announce_cache(self) -> None:
        log(self, PROGRESS, "Caching", f"creating cache from getCache function for {address(self)}")
        log(self, PROGRESS, "Caching", f"current storage has size {len(self.physics)}")
        log(None, PROGRESS, "ObjectHandling", f"observable: {self.getObservable().GetName()}")
        log(None, PROGRESS, "ObjectHandling", f"binWidth: {self.getBinWidth().GetName()}")

    def copy_for(self, purpose: str, nset: frozenset[str]) -> None:
        """A copy of this function makes its own sum; its numbers are this one's."""
        self._announce_cache()

    def sampling_copy(self) -> None:
        """What each of a generator's two copies says."""
        self._announce_cache()

    def _copy_constructed(self) -> None:
        self._cache = None

    def getFunc(self) -> RooRealSumFunc:
        return self._made().func

    def createPdf(self) -> RooWrapperPdf:
        func = self.getFunc()
        return RooWrapperPdf(f"pdf_{func.GetName()}", f"pdf of {func.GetTitle()}", func)

    def compute(self, ctx: Context) -> Any:
        return self._scale * self.getFunc().compute(ctx)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.getFunc().analytic_names(names, rng)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        return self.getFunc().analytic(names, ctx, rng)

    def announce_inner(self, names: frozenset[str], rng: Any) -> None:
        self.getFunc().announce_inner(names, rng)

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        return self.getFunc().plot_sampling_hint(name, xlo, xhi)

    def bin_boundaries(self, name: str) -> Any:
        return self.getFunc().bin_boundaries(name)

    def isBinnedDistribution(self, obs: Any = None) -> bool:
        return self.getFunc().isBinnedDistribution(obs)

    def printMetaArgs(self) -> str:
        return self.getFunc().printMetaArgs()

    def setScale(self, val: float) -> None:
        self._scale = float(val)

    def getScale(self) -> float:
        return self._scale

    # -- its couplings ------------------------------------------------------------------------

    def getParameter(self, name: str) -> Any:
        return self.operators.find(name)

    def getFlag(self, name: str) -> Any:
        return self.flags.find(name)

    def hasParameter(self, name: str) -> bool:
        return self.getParameter(name) is not None

    def setParameter(self, name: str, value: float, *limits: float) -> None:
        """``setParameter(name, value, [min, max, [error]])``: the range stretched to the value,
        or the one given."""
        var = self.getParameter(name)
        if var is None:
            return
        if not limits:
            set_parameter(var, value, True)
            return
        var.setMin(limits[0])
        var.setMax(limits[1])
        var.setVal(value)
        if len(limits) > 2:
            var.setError(limits[2])

    def setFlag(self, name: str, value: float) -> None:
        var = self.getFlag(name)
        if var is not None:
            var.setVal(value)

    def setParameters(self, given: Any) -> None:
        """``setParameters``: to a sample's values, a list of variables', or a map's."""
        if isinstance(given, str):
            given = self.samples[given]
        elif not hasattr(given, "items"):
            given = {one.GetName(): one.getVal() for one in as_list(given)}
            for name, value in given.items():
                self.setParameter(name, value)
            return
        set_parameters({str(k): float(v) for k, v in given.items()}, self.operators)

    def getMorphParameters(self, folder: str | None = None) -> dict[str, float]:
        """The couplings' values now, or the ones a sample was made at."""
        if folder is not None:
            return dict(self.samples[folder])
        return {one.GetName(): one.getVal() for one in self.operators}

    def getParameterValue(self, name: str) -> float:
        var = self.getParameter(name)
        return float(var.getVal()) if var is not None else 0.0

    def isParameterConstant(self, name: str) -> bool:
        var = self.getParameter(name)
        return bool(var.isConstant()) if var is not None else True

    def setParameterConstant(self, name: str, constant: bool = True) -> None:
        var = self.getParameter(name)
        if var is not None:
            var.setConstant(constant)

    def getParameterSet(self) -> RooArgList:
        return self.operators

    def getCouplingSet(self) -> RooArgList:
        return RooArgList(self._made().couplings)

    def getCouplings(self) -> dict[str, float]:
        return {one.GetName(): one.getVal() for one in self._made().couplings}

    def isParameterUsed(self, name: str) -> bool:
        """Whether the samples were made at more than one value of the parameter but zero."""
        return _moves(self.samples[one][name] for one in sorted(self.samples))

    def nParameters(self) -> int:
        return len(self.operators)

    def nPolynomials(self) -> int:
        return len(self._made().formulas)

    def nSamples(self) -> int:
        return len(self._folders)

    def getSamples(self) -> list[str]:
        return list(self._folders)

    @staticmethod
    def countSamples(*given: Any) -> int:
        """``countSamples``: how many samples the vertices - or so many couplings of the
        production's alone, the decay's alone and both - need to be morphed."""
        return samples_needed(given)

    # -- what it comes to ---------------------------------------------------------------------

    def getObservable(self) -> Any:
        return self.observables.at(0)

    def getBinWidth(self) -> Any:
        return self.bin_widths.at(0)

    def getSampleWeight(self, sample: str) -> Any:
        return self._made().weights.get(f"w_{valid_name(sample)}_{self.GetName()}")

    def _parts(self) -> list[tuple[Any, float]]:
        """Each sample's data and its weight at the couplings' values."""
        weights = self._made().weights.values()
        return [(hist.dataHist(), weight.getVal())
                for hist, weight in zip(self.physics, weights, strict=True)]  # fmt: skip

    def createTH1(self, name: str, correlateErrors: bool = False) -> Any:
        """``createTH1``: the morphed distribution as a ``TH1F``, its errors the samples' added in
        quadrature, or outright if they are correlated."""
        parts = self._parts()
        edges = [float(one) for one in self.getObservable().getBinning().array()]
        values = sum(data.weights() * w for data, w in parts)
        squares = [data.weights_squared() for data, _ in parts]
        if correlateErrors:
            errors = sum(np.sqrt(s) * w for s, (_, w) in zip(squares, parts, strict=True))
        else:
            errors = np.sqrt(sum(s * w * w for s, (_, w) in zip(squares, parts, strict=True)))
        made = Histogram.book(str(name), edges, title=str(name), kind="F")
        made.fill(0.5 * np.add(edges[1:], edges[:-1]), weight=values)
        made._ensure_sumw2()[1:-1] = np.square(errors)
        self.getObservable().setBin(len(edges) - 2)  # where filling bin by bin leaves it
        return WRAP[0](made)

    def expectedEvents(self, nset: Any = None) -> float:
        over = self.observables if nset is None else nset
        return float(self.createPdf().expectedEvents(over))

    def expectedUncertainty(self) -> float:
        """The statistical uncertainty of the expected number of events."""
        return math.sqrt(sum(float(data.weights_squared().sum()) * w * w
                             for data, w in self._parts()))  # fmt: skip

    def countContributingFormulas(self) -> int:
        return sum(one.getVal() != 0 for one in self.getFunc().funcs)

    def getMatrix(self) -> Any:
        return self._made().root_matrix(inverse=False)

    def getInvertedMatrix(self) -> Any:
        return self._made().root_matrix(inverse=True)

    def getCondition(self) -> float:
        return self._made().condition

    # -- printing -----------------------------------------------------------------------------

    def printParameters(self, sample: str | None = None) -> None:
        """The couplings as they are, or as a sample was made at."""
        if sample is None:
            for one in self.operators:
                one.Print()
            return
        for name, value in sorted(self.samples[sample].items()):
            if self.hasParameter(name):
                fixed = " (const)" if self.isParameterConstant(name) else ""
                cout.write(f"{name} = {g(value)}{fixed}\n")

    def printSamples(self) -> None:
        cout.write("".join(f"{one}\n" for one in self._folders))

    def printPhysics(self) -> None:
        for one in self.physics:
            one.Print()

    def printFlags(self) -> None:
        for one in self.flags:
            one.Print()

    def printCouplings(self) -> None:
        cout.write("".join(f"{name}: {g(value)}\n"
                           for name, value in sorted(self.getCouplings().items())))  # fmt: skip


def _moves(values: Iterable[float]) -> bool:
    """Whether a value but zero is followed by another value."""
    last, moved = 0.0, False
    for value in values:
        moved = moved or (value != last and last != 0)
        last = value
    return moved
