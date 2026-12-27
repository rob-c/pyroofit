"""``RooAbsPdf``: a probability density, normalised over whichever variables are its observables.

A density's formula - ``exp(-(x-m)^2/2s^2)`` for a Gaussian - is not
normalised; RooFit divides it by its integral over the *normalisation
set*, the variables it is a density of, at the parameters' current values,
and so does :meth:`RooAbsPdf.value`. The normalisation set is not a
property of the density but of the question: the same Gaussian is a density
of ``x`` in a fit to ``x`` and a function of ``x`` inside a product that
normalises itself.

Fitting, generating and plotting are what a density is for, and each has a
module of its own; the methods here are ROOT's names for them.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from pymaths.contraction import fmuladd

from . import evalerrors
from .arg import integral_key
from .binning import evaluating
from .collections import as_list
from .messages import WARNING, log
from .nanpack import pack
from .printing import g, kInline, kName, kValue
from .real import Context, RooAbsReal, names_in, value_of
from .selection import selecting

if TYPE_CHECKING:
    from .numgenconfig import RooNumGenConfig

__all__ = ["RooAbsPdf", "check_range"]

#: ``RooAbsPdf::ExtendMode``.
CAN_NOT_BE_EXTENDED, CAN_BE_EXTENDED, MUST_BE_EXTENDED = 0, 1, 2


class RooAbsPdf(RooAbsReal):
    """A density: its formula, normalised over the observables a question names."""

    #: ``RooAbsPdf::CanNotBeExtended`` and the rest, as ROOT's class members.
    CanNotBeExtended, CanBeExtended, MustBeExtended = (
        CAN_NOT_BE_EXTENDED,
        CAN_BE_EXTENDED,
        MUST_BE_EXTENDED,
    )

    def __init__(self, name: Any = "", title: Any = "") -> None:
        super().__init__(name, title)
        self._norm_range: str | None = None
        self._num_gen_config: RooNumGenConfig | None = None
        #: The normalisation set of the last ``getVal`` asked with one, which ``Print`` shows.
        self._last_norm: frozenset[str] | None = None

    # -- values -------------------------------------------------------------------

    @staticmethod
    def defaultGeneratorConfig() -> RooNumGenConfig:
        from .numgenconfig import RooNumGenConfig

        return RooNumGenConfig.defaultConfig()

    def getGeneratorConfig(self) -> RooNumGenConfig:
        return self._num_gen_config or self.defaultGeneratorConfig()

    def specialGeneratorConfig(self, createOnTheFly: bool = False) -> RooNumGenConfig | None:
        if self._num_gen_config is None and createOnTheFly:
            self.setGeneratorConfig(self.defaultGeneratorConfig())
        return self._num_gen_config

    def setGeneratorConfig(self, config: RooNumGenConfig | None = None) -> None:
        from .numgenconfig import RooNumGenConfig

        self._num_gen_config = RooNumGenConfig(config) if config is not None else None

    def selfNormalized(self) -> bool:
        return False

    def divided_in_fit(self) -> bool:
        """Whether a fit divides this by its integral: what normalises itself it takes as it is."""
        return not self.selfNormalized()

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The formula divided by its integral over ``nset``, in ``rng`` or the norm range."""
        raw = self.compute(ctx)
        if not nset or self.selfNormalized():
            return raw
        norm = self.norm(ctx, nset, rng)
        if evalerrors.active() and not (
            np.all(np.asarray(norm) > 0) and np.all(np.asarray(raw) >= 0)
        ):
            self._log_failures(raw, norm, frozenset(nset), rng)
        elif not evalerrors.quiet() and _unnormalisable(raw, norm):
            self.logEvalError(f"p.d.f normalization integral is zero or negative: {float(norm):f}")
        return normalized(raw, norm)

    def normalized_label(self, nset: frozenset[str], rng: Any = None) -> str:
        """``g_over_g_Int[x]``: what RooFit calls this density normalised over ``nset``."""
        return self.normalized_name(list(self._by_names(nset)), rng)

    def normalized_origin(self, nset: frozenset[str], rng: Any = None) -> str:
        from .integration import integral_name

        norm = integral_name(self, nset & self.dependents(), rng)
        return (
            f"RooFit::Detail::RooNormalizedPdf::{self.normalized_label(nset, rng)}[ numerator="
            f"{self._name} denominator={norm} ]"
        )

    def normalized_servers(self, nset: frozenset[str], rng: Any = None) -> str:
        from .integration import integral_name

        norm = integral_name(self, nset & self.dependents(), rng)
        return (
            f"numerator={self._name}={g(value_of(self.compute({})), 6)}, denominator={norm}="
            f"{g(value_of(self.norm({}, nset, rng)), 6)}"
        )

    def _log_failures(self, raw: Any, norm: Any, nset: frozenset[str], rng: Any) -> None:
        """``RooNormalizedPdf::doEval``'s messages, by kind - with its kernel's thresholds."""
        raw, norm = (
            np.asarray(raw, dtype=np.float64),
            np.broadcast_to(np.asarray(norm), np.shape(raw)),
        )
        bad_norm = (norm < 0) | ((norm == 0) & (raw != 0))
        negative = ~bad_norm & (raw < 0)
        nan = ~bad_norm & ~negative & np.isnan(raw)
        counts = (
            int(np.count_nonzero(bad_norm)),
            int(np.count_nonzero(negative)),
            int(np.count_nonzero(nan)),
        )
        messages = (
            "p.d.f normalization integral is zero or negative",
            "p.d.f value is less than zero, trying to recover",
            "p.d.f value is Not-a-Number",
        )
        for kind, (number, message) in enumerate(zip(counts, messages, strict=False)):
            if number > kind:  # the kernel reports a kind only above that many: RooFit's own quirk
                evalerrors.record(
                    ("norm", id(self)),
                    lambda: self.normalized_origin(nset, rng),
                    message,
                    lambda: self.normalized_servers(nset, rng),
                    number,
                )

    def createProjection(self, iset: Any) -> Any:
        """``createProjection(iset)``: this density integrated over ``iset``, a density of the
        rest (:mod:`.pdfs.projected`)."""
        from .pdfs.projected import projection

        return projection(self, iset)

    def norm(self, ctx: Context, nset: Any, rng: Any = None) -> Any:
        """The normalisation integral: over the observables in ``nset`` this depends on."""
        names = frozenset(nset) & self.dependents()
        if not names:  # "Unit Normalization": none of the set is the density's
            return 1.0
        if rng is None:
            rng = self._norm_range
        with evaluating(ctx):  # a range with a column for an end is one per event
            key = integral_key(self, names, ctx, rng)
            cached = self.__dict__.get("_norm_cache")
            if key is not None and cached is not None and cached[0] == key:
                return cached[1]
            with selecting(None):  # ``GlobalSelectComponentRAII``
                found = self.integrate(names, ctx, rng)
        if key is not None:
            self.__dict__["_norm_cache"] = (key, found)
        return found

    def getVal(self, nset: Any = None) -> float:
        names = names_in(nset)
        if names:
            self._last_norm = names
            self._announce_norm(names)
        return value_of(self.value({}, names))

    def _announce_norm(self, names: frozenset[str]) -> None:
        """The normalisation integral over ``names``, said the first time this density makes it."""
        from .integration import announce

        if self._first_time(names):
            announce(self, names & self.dependents())

    def _first_time(self, made: Any) -> bool:
        """Whether this density has yet to make an integral - its normalisation over a set, say:
        once each, as its cache keeps it."""
        owner, kept = self.__dict__.get("_norms_made", (None, set()))
        if owner != id(self):  # a copy's cache is its own, and starts empty, as a clone's does
            kept = set()
            self.__dict__["_norms_made"] = (id(self), kept)
        first = made not in kept
        kept.add(made)
        return first

    def announce_compiled(self, names: frozenset[str], rng: Any) -> None:
        """What a likelihood's copy of this density, compiled for ``names``, says it makes."""
        from .integration import announce

        announce(self, names, rng)

    def getNorm(self, nset: Any = None) -> float:
        names = names_in(nset)
        return 1.0 if not names else value_of(self.norm({}, names))

    def getLogVal(self, nset: Any = None) -> float:
        found = self.getVal(nset)
        return math.log(found) if found > 0 else math.nan

    def setNormRange(self, rng: Any) -> None:
        self._norm_range = str(rng) if rng else None

    def normRange(self) -> Any:
        return self._norm_range

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        """The integral over ``names`` in ``rng`` of the density normalised over ``nset``."""
        top = self.integrate(names, ctx, rng)
        return top / self.norm(ctx, nset, norm_rng)

    def whole(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """The integral over ``names`` in ``rng`` of the density normalised there: one.

        Several ranges, ``"left,right"``, are each integrated and divided by the integral over
        them all, and the sum of those is what RooFit has for one - or a bit from it.
        """
        parts = str(rng).split(",")
        if len(parts) == 1 and not self.shares_out():
            return 1.0
        total: Any = 0.0
        for part in parts:
            total = total + self.fraction(names, ctx, names, part, rng)
        return total

    def shares_out(self) -> bool:
        """Whether it is a sum of normalised densities, whose fractions are rounded to their
        sum."""
        return False

    def normalized_name(self, observables: Any, rng: Any = None) -> str:
        """``RooNormalizedPdf``'s name: ``g_over_g_Int[x]``, or ``g_over_g_Int[x|left,right]``."""
        from .integration import integral_name

        if not self.divided_in_fit():
            return self._name
        names = frozenset(one.GetName() for one in as_list(observables)) & self.dependents()
        return f"{self._name}_over_{integral_name(self, names, rng)}"

    def getCorrection(self) -> float:
        """What a likelihood adds for the density's own sake - a choice's number of parameters."""
        return 0.0

    # -- extended densities -------------------------------------------------------

    def extendMode(self) -> int:
        return CAN_NOT_BE_EXTENDED

    def canBeExtended(self) -> bool:
        return self.extendMode() != CAN_NOT_BE_EXTENDED

    def mustBeExtended(self) -> bool:
        return self.extendMode() == MUST_BE_EXTENDED

    def expected(self, nset: Any, rng: Any = None, fit: bool = False) -> float:
        """How many events the density expects, in the fit range ``rng`` if it is given.

        ``fit`` asks for the number as a likelihood computes it: RooFit's
        likelihood evaluates the expected events through compiled nodes that
        round some divisions as multiplications by a reciprocal, where
        ``expectedEvents`` divides - the same number to within a bit or two,
        and the likelihood's last bit is what Minuit steps by.
        """
        return 0.0

    def expectedEvents(self, nset: Any = None) -> float:
        return self.expected(names_in(nset) or frozenset())

    def extendedTerm(
        self, observed: float, expected: float, sumw2: float = 0.0, doOffset: bool = False
    ) -> float:
        """``RooAbsPdf::extendedTerm``: the Poisson term of an extended likelihood - with
        ``doOffset``, less what it is when the events expected are those observed."""
        if abs(expected) < 1e-10 and abs(observed) < 1e-10:
            return 0.0
        if expected <= 0:
            extra = math.nan
        elif doOffset:
            ratio = math.log(expected) - math.log(observed)
            extra = fmuladd(-observed, ratio, expected - observed)
        else:
            extra = fmuladd(-observed, math.log(expected), expected)
        if sumw2 != 0.0:
            extra *= sumw2 / observed
        return extra

    # -- what a density is for ----------------------------------------------------

    def fitTo(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        from .fitting.fit import fit_to

        return fit_to(self, data, args, kwargs)

    def createChi2(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        from .fitting.chi2 import create_chi2

        return create_chi2(self, data, args, kwargs)

    def chi2FitTo(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        from .fitting.chi2 import chi2_fit_to

        return chi2_fit_to(self, data, args, kwargs)

    def createNLL(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        from .fitting.nll import create_nll

        return create_nll(self, data, args, kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        from .generation.generate import generate

        return generate(self, args, kwargs)

    def generateSimGlobal(self, whatVars: Any, nEvents: int) -> Any:
        """Global observables, ``nEvents`` sets of them: for a single density, ``generate``."""
        return self.generate(whatVars, int(nEvents))

    def generator_code(self, names: frozenset[str]) -> int:
        """The code ``getGenerator`` returns for drawing every observable in ``names``."""
        if type(self).getGenerator is not RooAbsPdf.getGenerator:
            from . import legacy

            return legacy.generator_code(self, names)
        return 0

    def generate_event(self, code: int, rng: Any) -> dict[str, Any]:
        """The values ``generateEvent`` leaves in the observables, by name."""
        if type(self).generateEvent is not RooAbsPdf.generateEvent:
            from . import legacy

            return legacy.generate_event(self, code, rng)
        raise NotImplementedError

    def getGenerator(
        self, direct_vars: Any, generate_vars: Any, static_init_ok: bool = True
    ) -> int:
        """The C++ virtual a hand-written subclass overrides to draw its observables itself."""
        return 0

    def generateEvent(self, code: int) -> None:
        """The C++ virtual that fills the observables with one event for ``code``."""
        raise NotImplementedError

    def generateBinned(self, *args: Any, **kwargs: Any) -> Any:
        from .generation.generate import generate_binned

        return generate_binned(self, args, kwargs)

    def plotOn(self, frame: Any, *args: Any, **kwargs: Any) -> Any:
        from .plot.curves import plot_pdf

        return plot_pdf(self, frame, args, kwargs)

    def paramOn(self, frame: Any, *args: Any, **kwargs: Any) -> Any:
        from .plot.params import param_on

        return param_on(self, frame, args, kwargs)

    # -- printing -----------------------------------------------------------------

    def printValue(self) -> str:
        raw = value_of(self.compute({}))
        if self._last_norm is None:
            return g(raw)
        return f"{g(raw)}/{g(self.getNorm(list(self._by_names(self._last_norm))))}"

    def _by_names(self, names: frozenset[str]) -> list[Any]:
        return [one for one in self.leaves() if one.GetName() in names]


def normalized(raw: Any, norm: Any) -> Any:
    """``computeNormalizedPdf``: ``raw / norm``, or a NaN saying how bad it is where that is wrong.

    A normalisation below zero - or zero under a value that is not - and a
    value below zero give NaNs whose payload is how far below zero they are,
    as RooFit makes them, so that the likelihood can tell Minuit how far to
    back away; a NaN stays NaN, and nothing over nothing is nothing.
    """
    raw, norm = np.asarray(raw, dtype=np.float64), np.asarray(norm, dtype=np.float64)
    if np.all(norm > 0) and np.all(raw >= 0):  # the usual case, and nothing to pack
        found = raw / norm
        return found if found.ndim else float(found)
    bad_norm = (norm < 0) | ((norm == 0) & (raw != 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        found = np.where((raw == 0) & (norm == 0), 0.0, raw / norm)
    found = np.where(np.isnan(raw), raw, found)
    found = np.where(raw < 0, pack(-raw), found)
    found = np.where(bad_norm, pack(-norm + np.where(raw < 0, -raw, 0.0)), found)
    return found if found.ndim else float(found)


def _shown_range(low: float, high: float, closed: bool) -> str:
    """The safe range as ``RooHelpers`` prints it: ``(0, inf)``, ``[-1, 1]``."""
    lower = "-inf" if low <= -1.7976931348623157e308 else g(low)
    upper = "inf" if high >= 1.7976931348623157e308 else g(high)
    return ("[" if closed else "(") + f"{lower}, {upper}" + ("]" if closed else ")")


def _unsafe(param: Any, low: float, high: float, closed: bool) -> bool:
    """Whether a parameter's range goes past - or, for an open range, reaches - the safe one."""
    pmin, pmax = param.getMin(), param.getMax()
    if pmin < low or pmax > high:
        return True
    return not closed and (pmin == low or pmax == high)


#: Whether the range checks are off: a density read from a file is streamed, not constructed.
UNCHECKED = [False]


def check_range(
    pdf: Any, params: Any, low: float, high: float = math.inf, closed: bool = False, extra: str = ""
) -> None:
    """``RooHelpers::checkRangeOfParameters``: warn of parameters that can leave their safe
    range."""
    if UNCHECKED[0]:
        return
    shown = _shown_range(low, high, closed)
    for param in as_list(params):
        if param.InheritsFrom("RooAbsRealLValue") and _unsafe(param, low, high, closed):
            log(
                pdf,
                WARNING,
                "InputArguments",
                f"The parameter '{param.GetName()}' with range "
                f"[{g(param.getMin())}, {g(param.getMax())}] of the {pdf.ClassName()} "
                f"'{pdf.GetName()}' exceeds the safe range of {shown}. Advise to limit its range."
                + (f"\n{extra}" if extra else ""),
            )


def names(items: Any) -> frozenset[str]:
    return frozenset(one.GetName() for one in as_list(items))


def as_array(value: Any) -> np.ndarray[Any, Any]:
    return np.asarray(value, dtype=np.float64)


def _proxy_values(proxy: Any) -> str:
    """``RooAbsProxy::print(os, addContents=true)``: ``x=x=0``, or ``c=(a = 1 +/- 0,b = 2)``."""
    if proxy.many:
        inline = ",".join(one.printStream(kValue | kName, kInline) for one in proxy.target)
        return f"{proxy.name}=({inline})"
    return f"{proxy.name}={proxy.target.GetName()}={g(proxy.target.getVal())}"


def _unnormalisable(raw: Any, norm: Any) -> bool:
    """``RooAbsPdf::getValV``'s test: one normalisation, negative - or zero under a value."""
    return bool(np.ndim(norm) == 0 and (norm < 0 or (norm == 0 and np.any(np.asarray(raw) != 0))))
