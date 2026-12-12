"""``RooParamHistFunc``: a histogram whose bins are parameters, and ``RooHistConstraint``.

The Barlow-Beeston fits take a template whose contents are not fixed by the
histogram but *parameterised* by it: each bin's rate is the bin's content times a
gamma parameter of its own, ``<function>_gamma_bin_<i>``, constant until a
constraint says how well the histogram knows it. A function made with another
one's parameters - ``RooParamHistFunc(..., dh, x, other, True)`` - shares those
gammas, which is how one set of scale factors is applied to a second histogram.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .collections import RooArgList, as_list
from .fitting.kahan import Kahan
from .messages import ERROR, WARNING, log
from .pdf import RooAbsPdf
from .real import Context, RooAbsReal
from .variables import RooRealVar

__all__ = ["RooHistConstraint", "RooParamHistFunc"]


class RooParamHistFunc(RooAbsReal):
    """``RooParamHistFunc``: ``histogram.bin(x) * gamma_bin``, one gamma parameter per bin."""

    def __init__(
        self,
        name: Any,
        title: Any,
        dh: Any,
        x: Any,
        paramSource: Any = None,
        paramRelative: bool = True,
    ) -> None:
        super().__init__(name, title)
        self.data_hist = dh
        self._relative = bool(paramRelative)
        self._x = self._list_proxy("x", as_list(x))
        self._weights = np.asarray(dh._grid_weights(), dtype=np.float64).ravel().copy()
        self._gammas = self._list_proxy(
            "p", self._made() if paramSource is None else paramSource.binParameters()
        )
        if len(self._gammas) != len(self._weights):
            raise ValueError(
                f"RooParamHistFunc {name} holds {len(self._weights)} bins, and the function whose "
                f"parameters it shares holds {len(self._gammas)}; they have to match."
            )

    def _made(self) -> list[Any]:
        """A parameter a bin: how much of its content there is, or the content itself."""
        made = []
        for index, weight in enumerate(self._weights.tolist()):
            name = f"{self._name}_gamma_bin_{index}"
            gamma = RooRealVar(name, name, 0.0, 1000.0)
            gamma.setVal(1.0 if self._relative else weight)
            spread = math.sqrt(weight)
            relative = 1.0 / spread if spread else math.inf
            gamma.setError(relative if self._relative else spread)
            gamma.setConstant(True)
            made.append(gamma)
        return made

    # --- what it is made of ---------------------------------------------------

    def xList(self) -> RooArgList:
        """``xList``: the observables it is a function of."""
        return self._x

    def dataHist(self) -> Any:
        return self.data_hist

    def relParam(self) -> bool:
        """Whether a parameter scales its bin's content, not replaces it."""
        return self._relative

    def paramList(self) -> RooArgList:
        return self._gammas

    def binParameters(self) -> RooArgList:
        """The gamma parameters, one per bin, in bin order."""
        return RooArgList(self._gammas)

    def binContents(self) -> np.ndarray[Any, Any]:
        """The histogram's own contents - what the gammas scale."""
        return self._weights.copy()

    def getActual(self, ibin: int) -> float:
        return float(self._gammas[int(ibin)].getVal())

    def setActual(self, ibin: int, newVal: float) -> None:
        self._gammas[int(ibin)].setVal(newVal)

    def getNominal(self, ibin: int) -> float:
        return float(self._weights[int(ibin)])

    def getNominalError(self, ibin: int) -> float:
        self.data_hist.get(int(ibin))
        return float(self.data_hist.weightError())

    # --- its value ------------------------------------------------------------

    def _scales(self, ctx: Context) -> np.ndarray[Any, Any]:
        return np.array([float(gamma.compute(ctx)) for gamma in self._gammas], dtype=np.float64)

    def compute(self, ctx: Context) -> Any:
        """The bin's content times its gamma, for every point asked about."""
        columns = {one.GetName(): np.asarray(one.compute(ctx)) for one in self._x}
        shape = np.broadcast_shapes(*(one.shape for one in columns.values()))
        flat = {name: np.broadcast_to(one, shape).reshape(-1) for name, one in columns.items()}
        bins = self.data_hist._bin_of(flat)
        contents = self._scales(ctx) * (self._weights if self._relative else 1.0)
        found = np.where(bins < 0, 0.0, contents[np.clip(bins, 0, None)]).reshape(shape)
        return found if shape else float(found)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """Every observable at once, or none."""
        mine = frozenset(one.GetName() for one in self._x)
        return mine if mine <= names else frozenset()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> float:
        """The bins, each as wide as it is inside the range, times their parameters."""
        ranges = {one.GetName(): (one.getMin(rng), one.getMax(rng)) for one in self._x}
        volumes = self.data_hist.binVolumes() * self.data_hist.shares_in(ranges)
        terms = self._scales(ctx) * (self._weights * volumes)
        return Kahan().extend(terms[volumes != 0].tolist()).total

    # --- how it is drawn ------------------------------------------------------

    def isBinnedDistribution(self, obs: Any = None) -> bool:
        return True

    def bin_boundaries(self, name: str) -> Any:
        """``binBoundaries``: the histogram's bin edges in ``name``."""
        var = self.data_hist.get().find(name)
        return None if var is None else [float(one) for one in var.getBinning().array()]

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: either side of every edge, in a range a little wider."""
        edges = self.bin_boundaries(name)
        if edges is None:
            return None
        xlo = xlo - 0.01 * (xhi - xlo)
        xhi = xhi + 0.01 * (xhi - xlo)
        delta = (xhi - xlo) * 1e-8
        return [at for one in edges if xlo <= one <= xhi for at in (one - delta, one + delta)]

    def __repr__(self) -> str:
        return f"<RooParamHistFunc {self.GetName()!r} of {len(self._gammas)} bins>"


class RooHistConstraint(RooAbsPdf):
    """``RooHistConstraint``: the constraint that ties a histogram's gammas to its contents.

    A bin of ``n`` entries knows its gamma as a Poisson count ``n`` of mean
    ``gamma n`` does; the constraint is the product of those terms over the bins
    of fewer than ``threshold`` entries, and frees their gammas, which are
    constant otherwise. Functions given together share their gammas, and the
    count that constrains each is all of theirs.
    """

    def __init__(self, name: Any, title: Any, phfSet: Any, threshold: int = 1000000) -> None:
        super().__init__(name, title)
        functions = [one for one in as_list(phfSet) if self._taken(one)]
        if not functions:
            raise ValueError(
                "RooHistConstraint needs at least one RooParamHistFunc with bins to constrain; "
                "it was given nothing that has any."
            )
        self._refuse_strangers(functions)
        gammas = list(functions[0].binParameters())
        counts = sum(one.binContents() for one in functions)
        kept = np.flatnonzero((counts != 0.0) & (counts < int(threshold))).tolist()
        self._gammas = self._list_proxy("gamma", self._freed(gammas, kept, len(functions) == 1))
        most = 1e30 if len(functions) == 1 else 1000.0
        self._nominals = self._list_proxy(
            "nominal", [self._nominal(index, float(counts[index]), most) for index in kept]
        )

    @staticmethod
    def _freed(gammas: list[Any], kept: list[int], alone: bool) -> list[Any]:
        """The gammas it takes, those of the bins ``kept`` no longer constant. Several
        functions' are all taken, of which the first few are then read: as ROOT has it."""
        freed = [gammas[index] for index in kept]
        for gamma in freed:
            gamma.setConstant(False)
        return freed if alone else gammas

    def _taken(self, function: Any) -> bool:
        if isinstance(function, RooParamHistFunc):
            return True
        log(self, WARNING, "InputArguments", f"RooHistConstraint::ctor({self._name}) WARNING: "
            f"ignoring input argument {function.GetName()} which is not of type "
            "RooParamHistFunc")  # fmt: skip
        return False

    def _refuse_strangers(self, functions: list[Any]) -> None:
        """Functions constrained together have one set of gammas."""
        first = functions[0].binParameters()
        for one in functions[1:]:
            if one.binParameters()[0] is not first[0]:
                raise ValueError(
                    f"RooHistConstraint {self._name} was given {functions[0].GetName()} and "
                    f"{one.GetName()}, which have different bin parameters; make the second with "
                    "the first as its parameter source."
                )

    def _nominal(self, index: int, count: float, most: float) -> RooRealVar:
        name = f"{self._name}_nominal_bin_{index}"
        made = RooRealVar(name, name, 0.0, most)
        made.setVal(count)
        made.setConstant(True)
        return made

    def binParameters(self) -> Any:
        """The gamma parameters it constrains, in the order taken from the functions."""
        return RooArgList(self._gammas)

    def selfNormalized(self) -> bool:
        """It is a density of the counts, and a Poisson's is normalised."""
        return True

    def _logarithms(self, ctx: Context) -> list[float]:
        """Each bin's Poisson probability, as its logarithm."""
        from pyroofit._random import libm

        terms = []
        for gamma, nominal in zip(self._gammas, self._nominals, strict=False):
            count = int(nominal.getVal())
            mean = float(gamma.compute(ctx)) * count
            if mean > 0:
                terms.append(count * libm.log(mean) - mean - libm.lgamma(count + 1.0))
            elif count > 0:
                log(self, ERROR, "Eval", "ERROR in RooHistConstraint: gamma=0 and nom>0")
        return terms

    def compute(self, ctx: Context) -> Any:
        """The product of the bins' Poisson probabilities - which is nought far from the
        counts, and a likelihood, taking its logarithm, then sends Minuit back."""
        from pyroofit._random import libm

        return math.prod(float(libm.exp(one)) for one in self._logarithms(ctx))

    def getLogVal(self, nset: Any = None) -> float:
        """Summed as logarithms, where the product would lose digits or vanish."""
        return float(sum(self._logarithms({})))

    def __repr__(self) -> str:
        return f"<RooHistConstraint {self.GetName()!r} of {len(self._gammas)} bins>"
