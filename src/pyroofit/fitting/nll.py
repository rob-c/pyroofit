"""``RooNLLVar``: the negative log-likelihood of a density for a dataset, as RooFit sums it.

``-sum w_i log p(x_i)`` over the events in the fit range, the density
normalised over the data's observables in that range, plus - for an
extended fit - the Poisson term for the number of events, plus a
``-log`` of every constraint. The sum is taken with ``math.fsum``, as close
to RooFit's Kahan sum as a sum can be, because Minuit differences these
values and a sum that rounds differently moves where it stops.

An event where the density is not positive, or not a number, makes the
likelihood "invalid": RooFit then hands Minuit a value made worse by how
bad the events were (:mod:`..nanpack`), so that it backs out of the region.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyroofit._numeric import arithmetic_quiet
from pyroofit._random import libm

from .. import kernels
from ..cmdargs import commands
from ..collections import RooArgSet, as_list
from ..real import RooAbsReal
from .binned import binned_part, binned_terms
from .kahan import Kahan
from .tracing import IntegralTrace, announce_parts

__all__ = ["RooNLLVar", "create_nll"]


def _log_terms(probs: np.ndarray[Any, Any], weights: np.ndarray[Any, Any],
               template: Any = None) -> tuple[Kahan, float]:  # fmt: skip
    """``reduceNLL``: the sum of ``-w log p``, and the badness of the events that have none.

    A value at or below zero is as bad as it is below zero, a NaN as bad as
    its payload says (:mod:`..nanpack`) - an untagged NaN not at all, so the
    sum stays NaN - which is how ``getLog`` in ``RooBatchCompute`` scores them.
    The logarithm of each event's ``template``, if there is one, is taken off first.
    """
    from ..nanpack import unpack

    if np.all(probs > 0) and np.all(weights != 0):
        with arithmetic_quiet(divide="ignore", invalid="ignore"):
            terms = -weights * _less(libm.log(probs), template)
        return Kahan().extend(terms.ravel()), 0.0
    probs = np.broadcast_to(probs, weights.shape)
    keep = weights != 0
    probs, weights = probs[keep], weights[keep]
    template = template[keep] if template is not None else None
    badness = float(np.sum(np.where(probs <= 0, -probs, 0.0)) + np.sum(unpack(probs)))
    with arithmetic_quiet(divide="ignore", invalid="ignore"):
        terms = -weights * _less(libm.log(probs), template)
    return Kahan().extend(terms), badness


def _less(logs: Any, template: Any) -> Any:
    return logs if template is None else logs - libm.log(template)


def _template(pdf: Any, data: Any, columns: Any, weights: Any) -> Any:
    """``RooOffsetPdf``: each event's density in a histogram of the events themselves."""
    from ..data.datahist import RooDataHist
    from ..pdfs.histpdf import RooHistPdf

    over = [one for one in data.get() if one.GetName() in pdf.dependents()]
    names = frozenset(one.GetName() for one in over)
    made = RooDataHist("data", "data", over)
    at = made._bin_of({name: columns[name] for name in names})
    made._weights = np.bincount(at, weights, minlength=made.numEntries()).astype(np.float64)
    return np.asarray(RooHistPdf("offsetPdf", "offsetPdf", over, made).value(columns, names))


def _normalised_over(pdf: Any, data: Any, conditional: Any) -> frozenset[str]:
    """The observables the density is normalised over: the data's, but the conditional ones."""
    given = {one.GetName() for one in as_list(conditional)}
    observed = [one.GetName() for one in pdf.getObservables(data)]
    return frozenset(name for name in observed if name not in given)


class RooNLLVar(RooAbsReal):
    """The likelihood of ``pdf`` for ``data``, a function of the density's parameters."""

    def __init__(
        self,
        pdf: Any,
        data: Any,
        *,
        extended: bool = False,
        rng: Any = None,
        split_range: bool = False,
        conditional: Any = (),
        constraints: Any = (),
        constrained: Any = None,
        global_values: Any = None,
        name: str = "",
        offset: bool = False,
        bin_offset: bool = False,
        penalty: float = 0.0,
        copies: Any = None,
    ) -> None:
        super().__init__(name or f"nll_{pdf.GetName()}_{data.GetName()}", "-log(likelihood)")
        self.pdf = self._proxy("function", pdf)
        self.data = data
        self.extended = bool(extended)
        self.rng = rng or None
        #: ``SplitRange()``: each simultaneous channel has its own range, ``<range>_<label>``.
        self.split_range = bool(split_range)
        self._split_keeps: dict[str, Any] | None = None
        self.constraints = [self._proxy("constraint", c) for c in as_list(constraints)]
        self._constrained_over = constrained
        self._global_values = dict(global_values or {})
        self.nset = _normalised_over(pdf, data, conditional)
        #: Whether a channel is a binned likelihood, which counts its empty bins too.
        self.binned = _any_binned(pdf)
        self._compiled_integrals()
        self._attach(data)
        self.offset = offset
        self._offset_value = 0.0
        #: ``Offset("bin")``: each bin's term less what it is for a model that is the data.
        self.bin_offset = bin_offset
        self._templates: dict[int, Any] = {}
        #: What the density's ``getCorrection`` was when the likelihood was made.
        self.penalty = penalty
        #: The states of the fit's copy of the model, for the nodes that keep one (:mod:`..copies`).
        self._copies = copies
        self._announced = False
        self._trace = IntegralTrace(pdf, self.nset, self.rng)
        self._attach_normalisation_integrals()
        #: ``applyWeightSquared``: each event counts with its weight squared, for SumW2Error.
        self._weight_squared = False
        #: The sum's own name, once :meth:`wrap` has given the likelihood its wrapper's.
        self._sum_name: str | None = None

    def _compiled_integrals(self) -> None:
        """Register the integrals this likelihood's compilation freezes, as ROOT's clone does.

        The likelihood RooFit sums is a clone whose density servers are compiled for the
        data's observables; an integral with no normalisation set of its own, of a density
        whose variables are all disjoint from those, is then a constant - the ratio of the
        ranges' widths (:mod:`..normsets`) - and answers as one while this likelihood
        evaluates.
        """
        from ..integral import RooRealIntegral
        from ..normsets import register
        from ..pdf import RooAbsPdf

        leaves = {one.GetName(): one for one in self.pdf.leaves()}
        nset_vars = {name: leaves[name] for name in self.nset if name in leaves}
        for node in self.pdf._walk_value():
            if not isinstance(node, RooRealIntegral) or node.nset is not None:
                continue
            integrand = node.func
            if not isinstance(integrand, RooAbsPdf):
                continue
            if (node.integrated_names() | integrand.dependents()) & self.nset:
                continue
            register(node, self.nset, node.compiled_constant(nset_vars, self.rng))

    def _attach_normalisation_integrals(self) -> None:
        """Put the component normalisation integrals a ranged sum builds in the likelihood's tree.

        RooFit's ranged likelihood normalises each component of a sum in the fit range, and
        the integral objects it makes for that are servers of its graph, so a walk of the
        likelihood finds one per component.
        """
        from ..pdf import RooAbsPdf

        if not self.rng or not hasattr(self.pdf, "pdfs"):
            return
        for index, component in enumerate(self.pdf.pdfs):
            if not isinstance(component, RooAbsPdf):
                continue
            names = component.getObservables(self.data)
            if not len(names):
                continue
            integral = component.createIntegral(names, str(self.rng))
            self._proxy(f"norm_integral_{index}", integral, shape=True)

    def wrap(self) -> None:
        """Be the ``RooEvaluatorWrapper`` ROOT's ``createNLL`` hands out round this sum: it is
        called that, and only what is said of the sum inside it names the sum."""
        self._sum_name = self.GetName()
        self._name = self._title = "RooEvaluatorWrapper"

    def ClassName(self) -> str:
        """``RooAbsReal``: the wrapper has no dictionary, and so no name of its own."""
        return "RooAbsReal" if self._sum_name else super().ClassName()

    def printArgs(self) -> str:
        if not self._sum_name:
            return super().printArgs()
        names = ",".join(one.GetName() for one in self.getParameters(self.data))
        return f"[ topNode={self._sum_name} paramSet=({names}) ]"

    def _split_keeps_of(self, data: Any, keep: Any) -> dict[str, Any] | None:
        """Each simultaneous channel's range mask, aligned with the rows ``keep`` keeps.

        A split-range fit selects its events per channel, after ROOT split the data
        by the index category - never with the unsuffixed range on the combined data."""
        if not (
            self.split_range and self.rng and getattr(self.pdf, "channel_terms", None) is not None
        ):
            return None
        from ..data.selection import component_range

        return {
            label: data.mask(None, component_range(self.rng, True, label))[keep]
            for label in self.pdf.channels
        }

    def _attach(self, data: Any) -> None:
        """The events the likelihood sums: those in range, and weighing something - or all the
        bins, for a binned channel."""
        self.data = data
        split = bool(
            self.split_range and self.rng and getattr(self.pdf, "channel_terms", None) is not None
        )
        keep = data.mask(None, None if split else self.rng) & ((data.weights() != 0) | self.binned)
        self._split_keeps = self._split_keeps_of(data, keep)
        self.columns = {k: v[keep] for k, v in data.columns().items()}
        self.w = data.weights()[keep]
        self._squares = data.weights_squared()[keep]
        self.sumw = math.fsum(self.w.tolist())
        self._templates = {}

    def setData(self, data: Any, cloneData: bool = True) -> bool:
        """The likelihood of the same density for other data - a toy's, as RooStats reuses it."""
        self._attach(data)
        self._offset_value = 0.0
        return True

    def applyWeightSquared(self, flag: bool) -> None:
        """Count each event with its weight squared - the likelihood whose HESSE corrects
        ``SumW2Error``'s covariance - or, again, with its weight."""
        self._weight_squared = bool(flag)

    def setUseGeneratedFunctionCode(self, flag: bool) -> None:
        """``RooEvaluatorWrapper``: whether the generated evaluator is used.

        xrdroot evaluates the same expression in Python, so both settings give the same
        values and the switch only records what was asked."""
        self._use_generated_function_code = bool(flag)

    def gradient(self, out: Any) -> None:
        """``RooEvaluatorWrapper::gradient``: the value's derivative for each parameter.

        The generated code has no Python equivalent, so a central difference at ROOT's
        test step gives the same numbers as the evaluator's numerical reference."""
        params = list(self.getParameters())
        for index, par in enumerate(params):
            original = par.getVal()
            par.setVal(original + 1e-8)
            plus = self.getVal()
            par.setVal(original - 1e-8)
            minus = self.getVal()
            par.setVal(original)
            out[index] = (plus - minus) / 2e-8

    @property
    def counted(self) -> Any:
        """What each event counts with: its weight, or the square of it - which a binned
        dataset has kept of the weights that filled each bin, not made of their sum."""
        return self._squares if self._weight_squared else self.w

    def compute(self, ctx: Any) -> Any:
        """The likelihood - at the parameters ``ctx`` gives values of, each in turn, as a plot
        or an integral over a parameter asks: the others as they are."""
        given = [one for one in self.pdf.leaves() if one.GetName() in ctx]
        if not given:
            return self.getVal()
        values = np.broadcast_arrays(*(np.asarray(ctx[one.GetName()], float) for one in given))
        saved = [one.getVal() for one in given]
        found = self._scanned(given, values)
        for one, value in zip(given, saved, strict=False):
            one.setVal(value)
        return found if found.ndim else float(found)

    def _scanned(self, given: list[Any], values: list[Any]) -> Any:
        """The likelihood at each point of the broadcast ``values`` of the parameters ``given``."""
        found = np.empty(values[0].shape)
        for index in np.ndindex(found.shape):
            for one, column in zip(given, values, strict=False):
                one.setVal(float(column[index]))
            found[index] = self.getVal()
        return found

    def evaluate_nll(self) -> float:
        """The likelihood at the parameters' values now, or a NaN carrying how bad it was."""
        from ..copies import within
        from ..normsets import evaluating

        with evaluating(self.nset), within(self._copies or {}):
            if not self._announced:  # the fit's copy makes its normalisation integral on first use
                from ..integration import announce

                self._announced = True
                channels = getattr(self.pdf, "announce_channels", None)
                if channels is not None:
                    channels(self.nset, self.rng, self.extended)
                else:
                    announce_parts(self.pdf, self.nset, self.rng)
                for constraint in reversed(self.constraints):  # last first, as RooFit compiles
                    if not constraint.selfNormalized():
                        over = self._constrained(constraint) & constraint.dependents()
                        announce(constraint, over)
            self._trace.tell()
            return self._evaluate()

    def _constraint_sum(self) -> float:
        """``RooConstraintSum``: ``-log`` of each constraint, summed on its own - the kernels'
        values, as the likelihood's evaluator computes them - before it joins the rest."""
        from .hffit import constraints
        from .scalar import constraint_sum

        bound = constraints(self)
        if bound is not None:
            return bound
        fast = constraint_sum(self, self._constraint_value)
        return self._general_constraints() if fast is None else fast

    def _constraint_value(self, constraint: Any) -> float:
        nset = self._constrained(constraint)
        with kernels.likelihood():
            return float(np.asarray(constraint.value(dict(self._global_values), nset)))

    def _general_constraints(self) -> float:
        found = 0.0
        for constraint in self.constraints:
            value = self._constraint_value(constraint)
            found -= math.log(value) if value > 0 else (-math.inf if value == 0 else math.nan)
        return found

    def _evaluate(self) -> float:
        from .scalar import one_entry

        self._badness = 0.0
        total = one_entry(self)
        if total is None:
            total = self._general_sum()
        if self._badness:
            from ..nanpack import pack

            return float(pack(self._badness))
        if self.offset and self._offset_value == 0.0:
            self._offset_value = total
        return total - self._offset_value + self.penalty

    def _general_sum(self) -> float:
        from .hffit import total as native_total

        fast = None if self.bin_offset else native_total(self)
        if fast is not None:
            return fast + self._constraint_sum() if self.constraints else fast
        channels = getattr(self.pdf, "channel_terms", None)
        total = channels(self) if channels is not None else self.channel(self.pdf, None)
        return total + self._constraint_sum() if self.constraints else total

    def channel(self, pdf: Any, keep: Any, simulated: int = 0, rng: Any = None) -> float:
        """``-sum w log p`` of the events ``keep`` selects - all, for ``None`` - and their Poisson
        term. ``rng`` is the channel's own normalization range, or the likelihood's if none."""
        columns = self.columns if keep is None else {k: v[keep] for k, v in self.columns.items()}
        counted = self.counted if keep is None else self.counted[keep]
        binned = binned_part(pdf)
        if binned is not None:
            return self._binned_channel(binned, columns, counted, simulated)
        given = self.w if keep is None else self.w[keep]
        nset = self.nset & pdf.dependents() if keep is not None else self.nset
        return self._unbinned_channel(pdf, columns, (given, counted), nset, simulated, rng)

    def _unbinned_channel(
        self,
        pdf: Any,
        columns: Any,
        counts: tuple[Any, Any],
        nset: frozenset[str],
        simulated: int,
        rng: Any = None,
    ) -> float:
        """An unbinned channel: ``-sum w log p``, its Poisson term, ``N log(channels)``."""
        given, weights = counts
        chosen = self.rng if rng is None else rng
        with kernels.likelihood():
            probs = np.asarray(pdf.value(dict(columns), nset, chosen), dtype=np.float64)
        total, badness = _log_terms(probs, weights, self._template(pdf, columns, given))
        self._log_top(pdf, probs, weights, nset)
        self._badness += badness
        if self.extended and pdf.canBeExtended():
            total.total += self._extended_term(
                pdf, given, weights, nset, chosen
            )  # not onto the carry
        if simulated:
            total.add(float(math.fsum(weights.tolist())) * math.log(simulated))
        return total.total

    def _template(self, pdf: Any, columns: Any, given: Any) -> Any:
        """What ``Offset("bin")`` takes off the channel's events, worked out once."""
        if not self.bin_offset:
            return None
        if id(pdf) not in self._templates:
            self._templates[id(pdf)] = _template(pdf, self.data, columns, given)
        return self._templates[id(pdf)]

    def _binned_channel(self, binned: Any, columns: Any, weights: Any, simulated: int) -> float:
        """A binned channel: its bins' Poisson terms, and ``N log(channels)`` if simultaneous."""
        total, events, bad = binned_terms(binned, columns, weights, self.bin_offset)
        _log_binned(binned, bad, weights)
        if simulated:
            total.add(events * math.log(simulated))
        return total.total

    def _extended_term(
        self, pdf: Any, given: Any, weights: Any, nset: frozenset[str], rng: Any = None
    ) -> float:
        """The Poisson term, scaled by ``sum w^2 / sum w`` when the weights are squared."""
        sumw = math.fsum(given.tolist())
        sumw2 = math.fsum(weights.tolist()) if self._weight_squared else 0.0
        expected = pdf.expected(nset, self.rng if rng is None else rng, fit=True)
        return float(pdf.extendedTerm(sumw, expected, sumw2, self.bin_offset))

    def _log_top(self, pdf: Any, probs: Any, weights: Any, nset: frozenset[str]) -> None:
        """The likelihood's own messages: each event whose density is not positive, or NaN."""
        from .. import evalerrors

        if not evalerrors.active() or np.all(probs > 0):
            return
        probs = np.broadcast_to(probs, weights.shape)[weights != 0]
        key, origin, servers = _top_node(pdf, nset, self.rng)
        for message, number in (
            ("getLogVal() top-level p.d.f not greater than zero", probs <= 0),
            ("getLogVal() top-level p.d.f evaluates to NaN", np.isnan(probs)),
        ):
            evalerrors.record(
                key, origin, message, servers, int(np.count_nonzero(number)), top=True
            )

    def _constrained(self, constraint: Any) -> frozenset[str]:
        """What a constraint is normalised over: its variables - not its constants - among those
        the constraints are normalised over; worked out once per constraint."""
        cache = self.__dict__.setdefault("_constrained_cache", {})
        found = cache.get(id(constraint))
        if found is None:
            found = frozenset(one.GetName() for one in constraint.getVariables())
            if self._constrained_over is not None:
                found = found & self._constrained_over
            cache[id(constraint)] = found
        return frozenset(found)

    def defaultErrorLevel(self) -> float:
        """One half - which RooFit's likelihood, a sum with a RooNLLVar in it, says it takes."""
        from ..messages import INFO, log

        name = self._sum_name or self.GetName()
        log(self, INFO, "Fitting", f"RooAddition::defaultErrorLevel({name}) "
            "Summation contains a RooNLLVar, using its error level")  # fmt: skip
        return 0.5

    def value_leaves(self) -> list[Any]:
        """The parameters the likelihood computes with - not the variables of its dataset.

        ROOT's ``RooEvaluatorWrapper`` carries its parameters as a set of its own, so a
        ``RooAddition`` around a likelihood sees only them, never the observables."""
        return list(self.getParameters(None, True))

    def _chosen_or_not(self) -> list[Any]:
        """``value_leaves`` with the disconnected parameters kept, as its evaluator has them."""
        return list(self.getParameters(None, False))

    def getParameters(
        self, observables: Any = None, stripDisconnected: Any = True, *rest: Any
    ) -> Any:
        """``RooEvaluatorWrapper::getParameters``: the variables the evaluation computes with. A
        choice's parameters are among them whichever is chosen, unless they are to be stripped;
        what a projection integrates over never is, for no node of the evaluation reads it.
        A second positional ``RooArgSet`` is ROOT's output-set overload: it is filled and the
        call answers ``False``."""
        out = stripDisconnected if isinstance(stripDisconnected, RooArgSet) else None
        strip = not (rest and isinstance(rest[-1], (bool, int)) and not rest[-1])
        if out is None:
            strip = bool(stripDisconnected) and strip
        found = RooArgSet(self.pdf.getParameters(self.data, strip))
        if not strip:
            read = _read_by(self.pdf, {})
            found = RooArgSet([one for one in found if one.GetName() in read])
        for constraint in self.constraints:
            found.add(constraint.getParameters(self.data))
        found = RooArgSet(
            [one for one in found if one.GetName() not in _names(observables)]
        ).sorted_copy()
        if out is not None:
            out.add(found, True)
            out.sort()
            return False
        return found

    def getVal(self, nset: Any = None) -> float:
        """The likelihood whole: ROOT hides the offset its minimiser works with."""
        found = self.evaluate_nll()  # which works the offset out, the first time
        return float(found + self._offset_value)


def _read_by(node: Any, known: dict[int, frozenset[str]]) -> frozenset[str]:
    """The names of the variables ``node``'s value is computed from: all its inputs', less what
    a projection or an integral among them integrates over. ``known`` holds the nodes done."""
    if id(node) in known:
        return known[id(node)]
    found = frozenset([node.GetName()] if node.isFundamental() else ())
    for one in node.servers():
        found |= _read_by(one, known)
    integral = node.InheritsFrom("RooRealIntegral")
    gone = node.names if integral else getattr(node, "projected_out", frozenset())
    known[id(node)] = found - gone
    return known[id(node)]


def _any_binned(pdf: Any) -> bool:
    """Whether the density - or one of a simultaneous density's channels - is binned."""
    channels = getattr(pdf, "channels", None)
    parts = list(channels.values()) if isinstance(channels, dict) else [pdf]
    return any(binned_part(part) is not None for part in parts)


def _log_binned(binned: Any, bad: list[tuple[int, float]], weights: Any) -> None:
    """``doEvalBinnedL``'s evaluation error for each bin with events but no expectation: the
    bin is left out of the sum, and a fit told the point is not to be had."""
    from .. import evalerrors
    from ..pdfs.histfactory import binned_likelihood
    from ..printing import g

    if not bad or not evalerrors.active():
        return
    name = binned.GetName()

    def servers() -> str:
        with binned_likelihood():
            value = g(float(binned.getVal()))
        weight = g(float(weights[-1]))
        return f"func={name}={value}, weightVar=_weight={weight}, " \
            f"_weight_sumW2=_weight_sumW2={weight}"  # fmt: skip

    origin = (f"RooFit::Detail::RooNLLVarNew::RooNLLVarNew[ func={name} weightVar=_weight "
              "_weight_sumW2=_weight_sumW2 ]")  # fmt: skip
    for index, events in bad:
        message = f"Observed {events:f} events in bin {index} with zero event yield"
        evalerrors.record(("binned", id(binned)), lambda: origin, message, servers)


def _top_node(pdf: Any, nset: frozenset[str], rng: Any) -> tuple[Any, Any, Any]:
    """What RooFit calls the density a likelihood takes the logarithm of, and its inputs' values."""
    if pdf.divided_in_fit():
        return (
            ("norm", id(pdf)),
            lambda: pdf.normalized_origin(nset, rng),
            lambda: pdf.normalized_servers(nset, rng),
        )
    describe = getattr(pdf, "compiled_origin", None)
    if describe is None:
        return ("pdf", id(pdf)), lambda: f"{pdf.ClassName()}::{pdf.GetName()}", lambda: ""
    return ("pdf", id(pdf)), lambda: describe(nset, rng), lambda: pdf.compiled_servers(nset, rng)


def _names(items: Any) -> set[str]:
    if items is None:
        return set()
    if hasattr(items, "numEntries"):
        return {one.GetName() for one in items.get()}
    return {one.GetName() for one in as_list(items)}


def create_nll(pdf: Any, data: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> RooNLLVar:
    """``pdf.createNLL(data, options...)``."""
    from .fit import nll_options

    options = commands(args, kwargs)
    return nll_options(pdf, data, options)
