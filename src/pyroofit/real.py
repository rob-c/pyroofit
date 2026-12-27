"""``RooAbsReal``: a node with a real value, and how that value is computed over data.

Every function and density in a model is one of these. Its value is
computed by :meth:`RooAbsReal.compute` from a *context*, a mapping from
variable names to values: a variable the context names takes that value -
a whole column of a dataset at once, as a NumPy array - and one it does not
takes its own. So one call evaluates a model at every event of a dataset,
and the same call with an empty context is ``getVal()``.

Integrals are here too, because every density needs its own to be
normalised: a class that knows its integral over some of its variables in
closed form says which (:meth:`RooAbsReal.analytic_names`) and gives it
(:meth:`RooAbsReal.analytic`), exactly as RooFit's
``getAnalyticalIntegral``/``analyticalIntegral`` pair does, and whatever is
left is integrated numerically by :mod:`.integration`, as
``RooRealIntegral`` does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .arg import RooAbsArg
from .collections import as_list
from .printing import g

if TYPE_CHECKING:
    from .numintconfig import RooNumIntConfig

__all__ = ["Context", "RooAbsReal", "value_of"]

#: A context: variable names to their values - a number, or an array of one per event.
Context = dict[str, Any]

#: The moments with names of their own: the order, whether about the mean, and whether rooted.
MOMENTS = {"mean": (1,), "sigma": (2, True, True)}


def value_of(result: Any) -> float:
    """A computed value as a plain float."""
    return float(np.asarray(result, dtype=np.float64).reshape(-1)[0])


def merge_hints(hints: Any) -> Any:
    """``RooRealSumPdf::plotSamplingHint``: the children's hints, sorted, each point once.

    A sum or a product of them jumps wherever any one of its terms does, so it asks
    to be sampled where they all ask - and answers nothing when no term does.
    """
    found = [float(one) for hint in hints if hint for one in hint]
    return sorted(set(found)) or None


class RooAbsReal(RooAbsArg):
    """Anything with a real value: a variable, a function, a density."""

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: the points a curve of this must be sampled at, if any."""
        return None

    #: ``ScaleType``: what a plot's ``Normalization(n, type)`` means by ``n``.
    Raw, Relative, NumEvent, RelativeExpected = 0, 1, 2, 3
    #: ROOT's evaluation-error logging policies.
    PrintErrors, CollectErrors, CountErrors, Ignore = 0, 1, 2, 3

    @staticmethod
    def setEvalErrorLoggingMode(mode: Any) -> None:
        from . import evalerrors

        evalerrors.set_mode(mode)

    @staticmethod
    def evalErrorLoggingMode() -> int:
        from . import evalerrors

        return evalerrors.mode()

    @staticmethod
    def numEvalErrors() -> int:
        from . import evalerrors

        return evalerrors.number()

    @staticmethod
    def numEvalErrorItems() -> int:
        from . import evalerrors

        return evalerrors.items()

    @staticmethod
    def clearEvalErrorLog() -> None:
        from . import evalerrors

        evalerrors.clear_mode()

    @staticmethod
    def printEvalErrors(os: Any = None, maxPerNode: int = 10000000) -> None:
        import sys

        from . import evalerrors

        (sys.stdout if os is None else os).write(evalerrors.formatted(int(maxPerNode)))

    def logEvalError(self, message: str, serverValueString: str | None = None) -> None:
        from . import evalerrors

        evalerrors.report(self, message, serverValueString)


    def __init__(self, name: Any = "", title: Any = "", unit: str = "") -> None:
        super().__init__(name, title)
        self._unit = str(unit)
        self._plot_label = ""
        self._num_int_config: RooNumIntConfig | None = None

    # -- values -------------------------------------------------------------------

    def compute(self, ctx: Context) -> Any:
        """RooFit's ``evaluate()``: the value, for the values ``ctx`` gives the variables."""
        if type(self).evaluate is not RooAbsReal.evaluate:
            from . import legacy

            return legacy.evaluate(self, ctx)
        raise NotImplementedError

    def evaluate(self) -> Any:
        """The method a hand-written C++ subclass overrides instead of ``compute()``."""
        raise NotImplementedError

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The value normalised over ``nset`` in range ``rng``: a function ignores both."""
        return self.compute(ctx)

    def getVal(self, nset: Any = None) -> float:
        """The value now, normalised over the variables in ``nset`` if it is a density."""
        if nset is None:
            found = self.value({}, None)
            return found if type(found) is float else value_of(found)
        return value_of(self.value({}, names_in(nset)))

    def getPropagatedError(self, fitResult: Any, normSet: Any = None) -> float:
        """``getPropagatedError``: the fit's uncertainties propagated linearly to this value.

        The fit result's floating parameters that this object depends on are shifted
        one standard deviation either way, with the fit's correlation matrix scaling
        the shifts as ``RooAbsReal::getPropagatedError`` does.
        """
        final = list(fitResult.floatParsFinal())
        names = [one.GetName() for one in final]
        if self.GetName() in names:
            return float(final[names.index(self.GetName())].getError())
        chosen = self._uncertain_parameters(fitResult, final, normSet)
        if not chosen:
            return 0.0
        covariance = self._chosen_covariance(fitResult, chosen, len(final))
        plus, minus = [], []
        for index, (own, fitted) in enumerate(chosen):
            plus.append(self._shifted_value(own, fitted, index, covariance, normSet, 1.0))
            minus.append(self._shifted_value(own, fitted, index, covariance, normSet, -1.0))
            own.setVal(float(fitted.getVal()))
        self.getVal(normSet)
        return self._propagated_total(plus, minus, covariance)

    def _uncertain_parameters(
        self, fitResult: Any, final: list[Any], normSet: Any
    ) -> list[tuple[Any, Any]]:
        """The fit parameters this object depends on, refusing mismatched values."""
        own = {one.GetName(): one for one in self.getParameters(normSet)}
        chosen: list[tuple[Any, Any]] = []
        for fitted in final:
            if fitted.getError() <= abs(fitted.getVal()) * float(np.finfo(float).eps):
                continue
            if fitted.GetName() not in own:
                continue
            mine = own[fitted.GetName()]
            if abs(mine.getVal() - fitted.getVal()) > 0.01 * fitted.getError():
                raise RuntimeError(
                    "RooAbsReal::getPropagatedError(): the parameters of the RooAbsReal "
                    "don't have the same values as in the fit result! The logic of "
                    "getPropagatedError is broken in this case."
                )
            chosen.append((mine, fitted))
        return chosen

    def _chosen_covariance(
        self, fitResult: Any, chosen: list[tuple[Any, Any]], total: int
    ) -> np.ndarray[Any, Any]:
        """The covariance of the chosen parameters, reduced over the others if needed."""
        covariance = np.asarray(fitResult.covarianceMatrix().values, dtype=np.float64)
        names = [one.GetName() for one in fitResult.floatParsFinal()]
        if len(chosen) == total:
            return covariance
        keep = [names.index(fitted.GetName()) for _, fitted in chosen]
        return np.linalg.inv(np.linalg.inv(covariance)[np.ix_(keep, keep)])

    def _shifted_value(
        self,
        own: Any,
        fitted: Any,
        index: int,
        covariance: np.ndarray[Any, Any],
        normSet: Any,
        sign: float,
    ) -> float:
        """Evaluate once with one parameter moved one sigma, clipped into its range."""
        centre = float(own.getVal())
        spread = float(np.sqrt(covariance[index, index]))
        target = centre + sign * spread
        clipped = min(max(target, float(own.getMin())), float(own.getMax()))
        own.setVal(clipped)
        found = float(self.getVal(normSet))
        own.setVal(centre)
        return found

    def _propagated_total(
        self, plus: list[float], minus: list[float], covariance: np.ndarray[Any, Any]
    ) -> float:
        """The linear error from the central differences and the correlation matrix."""
        shifts = np.asarray([(p - m) * 0.5 for p, m in zip(plus, minus, strict=False)])
        spreads = np.sqrt(np.diag(covariance))
        scale = np.outer(spreads, spreads)
        correlations = np.zeros_like(covariance)
        np.divide(covariance, scale, out=correlations, where=scale > 0)
        return float(np.sqrt(max(0.0, shifts @ (correlations @ shifts))))

    getValV = getVal

    def __float__(self) -> float:
        return self.getVal()

    def getUnit(self) -> str:
        return self._unit

    def setUnit(self, unit: str) -> None:
        self._unit = str(unit)

    def getPlotLabel(self) -> str:
        return self._plot_label or self.GetName()

    def setPlotLabel(self, label: str) -> None:
        self._plot_label = str(label)

    def getTitle(self, appendUnit: bool = False) -> str:
        title = self.GetTitle()
        if appendUnit and self._unit:
            title += f" ({self._unit})"
        return title

    def isValueDirty(self) -> bool:
        return True

    def setForceNumInt(self, flag: bool = True) -> None:
        """Integrate numerically even over what the class has a closed form for."""
        self._force_num_int = bool(flag)

    forceNumInt = setForceNumInt

    def getForceNumInt(self) -> bool:
        return bool(getattr(self, "_force_num_int", False))

    @staticmethod
    def defaultIntegratorConfig() -> RooNumIntConfig:
        from .numintconfig import RooNumIntConfig

        return RooNumIntConfig.defaultConfig()

    def getIntegratorConfig(self) -> RooNumIntConfig:
        """The private configuration when present, otherwise the shared global default."""
        return self._num_int_config or self.defaultIntegratorConfig()

    def specialIntegratorConfig(self, createOnTheFly: bool = False) -> RooNumIntConfig | None:
        """Lazily clone the defaults so changing one function does not change another."""
        if self._num_int_config is None and createOnTheFly:
            self.setIntegratorConfig(self.defaultIntegratorConfig())
        return self._num_int_config

    def setIntegratorConfig(self, config: RooNumIntConfig | None = None) -> None:
        from .numintconfig import RooNumIntConfig

        self._num_int_config = None if config is None else RooNumIntConfig(config)

    # -- integrals ----------------------------------------------------------------

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """Which of ``names`` this class integrates over in closed form: none, by default."""
        if type(self).getAnalyticalIntegral is not RooAbsReal.getAnalyticalIntegral:
            from . import legacy

            return legacy.analytic_names(self, names, rng)
        return frozenset()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """The integral over ``names`` - a set :meth:`analytic_names` gave - in range ``rng``."""
        if type(self).getAnalyticalIntegral is not RooAbsReal.getAnalyticalIntegral:
            from . import legacy

            return legacy.analytic(self, names, ctx, rng)
        raise NotImplementedError

    def getAnalyticalIntegral(self, all_vars: Any, anal_vars: Any, range_name: Any = None) -> int:
        """The C++ virtual a hand-written subclass overrides to integrate in closed form."""
        return 0

    def analyticalIntegral(self, code: int, range_name: Any = None) -> Any:
        """The C++ virtual that evaluates the closed-form integral ``code`` names."""
        raise NotImplementedError

    def matchArgs(self, all_deps: Any, anal_deps: Any, *refs: Any) -> bool:
        """``RooAbsReal::matchArgs``: whether ``allDeps`` has every input ``refs`` name."""
        from . import legacy

        return legacy.match_args(all_deps, anal_deps, *refs)

    def integral_code(self, names: frozenset[str]) -> int:
        """The code ``getAnalyticalIntegral`` returns for ``names``, which ROOT prints."""
        return 1

    def variable(self, name: str) -> Any:
        """The variable under this node called ``name``."""
        return next(one for one in self.leaves() if one.GetName() == name)

    def bounds(self, name: str, rng: Any) -> tuple[float, float]:
        """The ends of the range ``rng`` of the variable ``name``."""
        var = self.variable(name)
        return var.getMin(rng), var.getMax(rng)

    def integrate(self, names: Any, ctx: Context, rng: Any = None) -> Any:
        """The integral over ``names`` of the value, in ``rng``, the rest as ``ctx`` has them."""
        from .integration import integral

        return integral(self, frozenset(names), ctx, rng)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        """The integral over ``names`` in ``rng`` of the value whose densities, if it is made of
        any, are normalised over ``nset``."""
        from .functions import NormalisedOver

        return NormalisedOver(self, nset, norm_rng).integrate(names, ctx, rng)

    def selectNormalization(self, depSet: Any = None, force: bool = False) -> None:
        """``RooAbsReal::selectNormalization``: a no-op for anything but a sum."""
        return None

    def selectNormalizationRange(self, rangeName: Any = None, force: bool = False) -> None:
        """``RooAbsReal::selectNormalizationRange``: a no-op on the base."""
        return None

    def fixAddCoefNormalization(self, addNormSet: Any = None, force: bool = True) -> None:
        """``RooAbsReal::fixAddCoefNormalization``: fix every sum's coefficient set."""
        from .pdf import RooAbsPdf

        given = addNormSet if addNormSet is not None and len(as_list(addNormSet)) else None
        for node in self.getComponents():
            if isinstance(node, RooAbsPdf):
                node.selectNormalization(given, force)

    def fixAddCoefRange(self, rangeName: Any = None, force: bool = True) -> None:
        """``RooAbsReal::fixAddCoefRange``: fix the coefficient range of every sum under this."""
        from .pdf import RooAbsPdf

        name = None if not rangeName else str(rangeName)
        for node in self.getComponents():
            if isinstance(node, RooAbsPdf):
                node.selectNormalizationRange(name, force)

    def isBinnedDistribution(self, obs: Any = None) -> bool:
        """Whether the value is a histogram's in the variables ``obs``: not, for most functions."""
        return False

    def moment(self, obs: Any, *args: Any) -> Any:
        """``moment(obs, [normObs], order, central, takeRoot)``: a moment over ``obs`` as a
        function of the rest (:mod:`.funcmoments`)."""
        from .funcmoments import make_moment

        if args and not isinstance(args[0], int):
            return make_moment(self, obs, *args[:4])
        return make_moment(self, obs, None, *args)

    def __getattr__(self, name: str) -> Any:
        """``mean(obs)`` and ``sigma(obs)``, the first moment and the root of the variance, for a
        class without parameters of those names: a Gaussian's hide them, as they do in C++."""
        if name in MOMENTS:
            return lambda obs, nset=None: self.moment(obs, nset, *MOMENTS[name])
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def value_over(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The value as a density that normalises itself over ``nset`` gives it: the value, for
        a function that does not."""
        return self.compute(ctx)

    def derivative(self, obs: Any, *args: Any) -> Any:
        """``derivative(obs, [normSet], order=1, eps=0.001)``: a :class:`~.derivative.RooDerivative`
        of this function by ``obs``."""
        from .derivative import make_derivative

        return make_derivative(self, obs, args)

    def createIntegral(self, iset: Any, *args: Any, **kwargs: Any) -> Any:
        """``createIntegral(iset, [nset], [range])``: the integral as a function of the rest."""
        from .integral import make_integral

        return make_integral(self, iset, args, kwargs)

    def createHistogram(self, name: str, first: Any = None, *args: Any, **kwargs: Any) -> Any:
        """``createHistogram(name, x, Binning(...), YVar(y, ...))``: a ``TH1`` of this function's
        values."""
        from .histograms import function_histogram

        return function_histogram(self, name, first, args, kwargs)

    def createProfile(self, paramsOfInterest: Any) -> Any:
        """``createProfile(poi)``: this function minimised over its other parameters, a function
        of ``poi`` - a likelihood's profile."""
        from .fitting.profile import create_profile

        return create_profile(self, paramsOfInterest)

    def createCdf(self, iset: Any, *args: Any, **kwargs: Any) -> Any:
        """``createCdf(iset)``: the integral from each variable's lower end up to its value."""
        from .integral import make_cdf

        return make_cdf(self, iset)

    def plotOn(self, frame: Any, *args: Any, **kwargs: Any) -> Any:
        """``RooAbsReal::plotOn``: this function's curve on ``frame``, as it is."""
        from .plot.curves import plot_function

        return plot_function(self, frame, args, kwargs)

    # -- printing -----------------------------------------------------------------

    def printValue(self) -> str:
        return g(self.getVal())

    def printMultiline(self, contents: int, verbose: bool, indent: str) -> str:
        return f'{indent}--- RooAbsReal ---\n\n{indent}  Plot label is "{self.getPlotLabel()}"\n'


def names_in(nset: Any) -> frozenset[str] | None:
    """The names of the variables in a normalisation set, or ``None`` for none given."""
    if nset is None:
        return None
    return frozenset(one.GetName() for one in as_list(nset))
