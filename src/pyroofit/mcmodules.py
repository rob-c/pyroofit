"""The modules a ``RooMCStudy`` may carry: what else is done to, and measured of, every sample.

``RooMCStudy`` tells each module when the run starts, before it generates a
sample, before it fits it and after, and when the run ends - when the module
gives back a column for each of its variables, to stand beside the fitted
parameters in ``fitParDataSet()``. A sample whose fit failed has no row there,
so a module measures nothing of it either.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._special import prob as chi2_probability
from .cmdargs import RooCmdArg
from .collections import as_list
from .messages import ERROR, INFO, WARNING, log
from .printing import g
from .rng import generator
from .variables import RooRealVar

__all__ = [
    "RooAbsMCStudyModule",
    "RooChi2MCSModule",
    "RooDLLSignificanceMCSModule",
    "RooRandomizeParamMCSModule",
]

#: ``RooAbsData::SumW2``: errors from the sum of the squared weights.
SUM_W2 = 1


def _named(items: Any, name: str) -> Any:
    """The one of ``items`` called ``name``, or ``None``."""
    return next((one for one in items if one.GetName() == name), None)


class RooAbsMCStudyModule:
    """A module that does nothing: its hooks are the ones a study calls."""

    def __init__(self) -> None:
        self.study: Any = None
        self._variables: list[Any] = []
        self._rows: list[list[float]] = []

    def initializeInstance(self) -> bool:
        return True

    def initializeRun(self, numSamples: int) -> bool:
        self._rows = []
        return True

    def processBeforeGen(self, sampleNum: int) -> bool:
        return True

    def processBetweenGenAndFit(self, sampleNum: int) -> bool:
        return True

    def processAfterFit(self, fitOk: bool) -> bool:
        return True

    def variables(self) -> list[Any]:
        """What the module measures: the variables of its ``RooDataSet`` in ROOT, titles and all."""
        return self._variables

    def finalizeRun(self) -> dict[str, list[float]]:
        return {
            one.GetName(): [row[i] for row in self._rows] for i, one in enumerate(self._variables)
        }

    def _fitted(self, fitOk: bool) -> bool:
        """Whether there is a good fit of a sample to measure."""
        return fitOk and self.study is not None and self.study.last_sample is not None

    def _add(self, *values: float) -> None:
        self._rows.append([float(value) for value in values])


class RooChi2MCSModule(RooAbsMCStudyModule):
    """``RooChi2MCSModule``: each fit's chi-square against the sample it was fitted to.

    It is ``createChi2`` with the bins' ``SumW2`` errors, so a sample with an
    empty bin has none: ROOT's is not a number there, and says which bins.
    """

    def __init__(self) -> None:
        super().__init__()
        self._variables = [
            RooRealVar("chi2", "chi^2", 0),
            RooRealVar("ndof", "number of degrees of freedom", 0),
            RooRealVar("chi2red", "reduced chi^2", 0),
            RooRealVar("prob", "prob(chi2,ndof)", 0),
        ]

    def processAfterFit(self, fitOk: bool) -> bool:
        if not self._fitted(fitOk):
            return True
        study = self.study
        binned = study.last_sample if study.binned else study.last_sample.binnedClone()
        chi2 = study.fit_model.createChi2(
            binned, RooCmdArg("Extended", study.extended), RooCmdArg("DataError", SUM_W2)
        ).getVal()
        ndof = binned.numEntries() - sum(not one.isConstant() for one in study.fit_params) - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            reduced = float(np.float64(chi2) / ndof)  # infinite, with no degree left
        self._add(chi2, ndof, reduced, chi2_probability(chi2, ndof))
        return True


class _Request:
    """Parameters to draw a value for, or for the sum of, and the distribution to draw it from."""

    def __init__(self, params: list[Any], summed: bool, how: str, first: float, second: float):
        self.params, self.summed, self.how = params, summed, how
        self.first, self.second = float(first), float(second)

    def draw(self) -> float:
        rng = generator()
        if self.how == "uniform":
            return float(rng.Uniform(self.first, self.second))
        return float(rng.Gaus(self.first, self.second))

    def apply(self) -> None:
        """Set the parameter, or scale every one so that they add up to what was drawn."""
        value = self.draw()
        self._say(value)
        if not self.summed:
            self.params[0].setVal(value)
            return
        scale = value / sum(one.getVal() for one in self.params)
        for one in self.params:
            one.setVal(one.getVal() * scale)

    def _say(self, value: float) -> None:
        """ROOT's line for it: for one uniform draw, and no other, as an error."""
        names = ",".join(one.GetName() for one in self.params)
        what = (
            f"sum of set of generator parameters ({names})"
            if self.summed
            else f"generator parameter {names}"
        )
        where = (
            f"in range [{g(self.first)},{g(self.second)}]"
            if self.how == "uniform"
            else f"with a mean of {g(self.first)} and a width of {g(self.second)}"
        )
        smearing = "uniform" if self.how == "uniform" else "gaussian"
        level = ERROR if smearing == "uniform" and not self.summed else INFO
        log(None, level, "Generation", "RooRandomizeParamMCSModule::processBeforeGen: applying "
            f"{smearing} smearing to {what} {where}, chosen {'sum ' if self._sums() else ''}value "
            f"for this sample is {g(value)}")  # fmt: skip

    def _sums(self) -> bool:
        return self.summed and self.how == "uniform"


class RooRandomizeParamMCSModule(RooAbsMCStudyModule):
    """``RooRandomizeParamMCSModule``: the generator's parameters drawn afresh for each sample.

    ``sampleUniform`` and ``sampleGaussian`` ask for one parameter's value to be
    drawn; ``sampleSumUniform`` and ``sampleSumGauss`` for the sum of several,
    each then scaled by the same factor. The values each sample was generated
    with are the columns ``<parameter>_gen``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._requests: list[_Request] = []

    def sampleUniform(self, param: Any, lo: float, hi: float) -> None:
        """``sampleUniform``: this parameter drawn uniformly from ``[lo, hi]``."""
        self._ask(_Request([param], False, "uniform", lo, hi), "initializeInstance")

    def sampleGaussian(self, param: Any, mean: float, sigma: float) -> None:
        """``sampleGaussian``: this parameter drawn from a Gaussian."""
        self._ask(_Request([param], False, "gauss", mean, sigma), "initializeInstance")

    def sampleSumUniform(self, params: Any, lo: float, hi: float) -> None:
        """``sampleSumUniform``: these parameters' sum drawn uniformly from ``[lo, hi]``."""
        self._ask(_Request(as_list(params), True, "uniform", lo, hi), "sampleSumUniform")

    def sampleSumGauss(self, params: Any, mean: float, sigma: float) -> None:
        """``sampleSumGauss``: these parameters' sum drawn from a Gaussian."""
        self._ask(_Request(as_list(params), True, "gauss", mean, sigma), "sampleSumUniform")

    def _ask(self, request: _Request, where: str) -> None:
        """Keep the request: before the module is in a study as it is, and in one if it can be."""
        if self.study is None or self._checked(request, where):
            self._requests.append(request)
            self._requests.sort(key=lambda one: (one.summed, one.how != "uniform"))
        if self.study is not None:
            self._declare()

    def _checked(self, request: _Request, where: str = "initializeInstance") -> bool:
        """The request with the study's own parameters, and whether it has any of them."""
        found = []
        for param in request.params:
            own = _named(self.study.gen_params, param.GetName())
            if own is None:
                log(None, WARNING, "InputArguments", f"RooRandomizeParamMCSModule::{where}: "
                    f"variable {param.GetName()} is not a parameter of RooMCStudy model and is "
                    "ignored!")  # fmt: skip
            else:
                found.append(own)
        request.params = found
        return bool(found)

    def initializeInstance(self) -> bool:
        self._requests = [one for one in self._requests if self._checked(one)]
        self._declare()
        return True

    def _declare(self) -> None:
        """A variable for each parameter drawn, in the order ROOT draws them."""
        params = {one.GetName(): one for request in self._requests for one in request.params}
        self._drawn = list(params.values())
        self._variables = [
            RooRealVar(f"{one.GetName()}_gen", f"{one.GetTitle()} as generated", 0)
            for one in self._drawn
        ]

    def processBeforeGen(self, sampleNum: int) -> bool:
        for request in self._requests:
            request.apply()
        self._generated = [one.getVal() for one in self._drawn]
        return True

    def processAfterFit(self, fitOk: bool) -> bool:
        if fitOk:
            self._add(*self._generated)
        return True


class RooDLLSignificanceMCSModule(RooAbsMCStudyModule):
    """``RooDLLSignificanceMCSModule``: how far each fit is from a null value of one parameter.

    The sample is fitted again with the parameter held at the null value, and
    what is kept is that fit's minimum, how much higher it is than the first
    fit's, and the square root of twice that - negative for a difference that is.
    """

    def __init__(self, param: Any, nullHypoValue: float = 0.0) -> None:
        super().__init__()
        self.null = float(nullHypoValue)
        self._name = name = param if isinstance(param, str) else param.GetName()
        self._variables = [
            RooRealVar(
                f"nll_nullhypo_{name}", f"-log(L) with null hypothesis for param {name}", 0
            ),
            RooRealVar(
                f"dll_nullhypo_{name}", f"-log(L) difference w.r.t null hypo for param {name}", 0
            ),
            RooRealVar(
                f"significance_nullhypo_{name}",
                f"Gaussian signficiance of Delta(-log(L)) w.r.t null hypo for param {name}",
                -10,
                100,
            ),
        ]

    def initializeInstance(self) -> bool:
        if _named(self.study.fit_params, self._name) is not None:
            return True
        log(self, ERROR, "InputArguments", "RooDLLSignificanceMCSModule::initializeInstance:: "
            f"ERROR: No parameter named {self._name} in RooMCStudy!")  # fmt: skip
        return False

    def processAfterFit(self, fitOk: bool) -> bool:
        if not self._fitted(fitOk):
            return True
        study = self.study
        target = _named(study.fit_params, self._name)
        target.setVal(self.null)
        target.setConstant(True)
        try:
            result = study.refit()
        finally:
            target.setConstant(False)
        if result is None:  # a sample with no events
            return True
        null = float(result.minNll())
        difference = null - study.nll
        # kept through a variable, as ROOT keeps it: within its range
        significance = self._variables[-1]
        root = float((2 * abs(difference)) ** 0.5)
        significance.setVal(root if difference > 0 else -root)
        self._add(null, difference, significance.getVal())
        return True
