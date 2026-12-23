"""Cache native histogram structure only while a synchronous Minuit fit owns the model."""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from pymaths.contraction import fmuladd

from pyroofit._random import libm
from pyroofit._special import log_gamma

from ..pdfs.histfactory import binned_likelihood
from ..pdfs.simultaneous import RooSimultaneous
from . import hfdata, hfinterpolation, hfmodel, hfnative
from .binned import binned_part
from .hfinterpolation import metadata
from .hfprogram import NotCompiled, Program
from .kahan import Kahan

#: Planning more bins costs more than the array evaluator it replaces.
MAX_BINS = 8
#: A nested or concurrent fit owns its own short-lived plan.
_ACTIVE: ContextVar[Plan | None] = ContextVar("native_histogram_fit", default=None)
#: A plan per likelihood, kept while its data and model are what it was built from:
#: the second fit of a toy - and a nested HESSE - reuses the first one's program.
_PLANS: WeakKeyDictionary[Any, tuple[tuple[Any, ...], Plan]] = WeakKeyDictionary()


class Plan:
    """Fixed data and histogram geometry, with floating parameters read on every call."""

    def __init__(self, nll: Any) -> None:
        self._identity = id(nll)
        #: What the memo's identity check is good for: held alive, a plan's data and
        #: columns cannot be freed for another attach's to take the address of.
        self.kept = (nll.data, nll.columns)
        pdf = _channel(nll)
        root = binned_part(pdf)
        if root is None:
            raise NotCompiled
        if not _squarable(nll):
            raise NotCompiled
        weights = nll.counted
        self.counts = weights.tolist()
        if not all(0. <= count <= 1e100 for count in self.counts):
            raise NotCompiled
        self.factorials = [log_gamma(count + 1.) for count in self.counts]
        program = Program(nll.columns, len(weights))
        with binned_likelihood():
            self.predict, self.source = program.build(root)
        self.statically = tuple(program.statically.values())
        self.embedded = tuple(program.static[key] for key in program.statically)
        self.interpolating = tuple(program.prepared.values())
        self.interpolated = tuple(hfinterpolation.metadata(node)
                                  for node in self.interpolating)
        from .hfconstraints import prepare

        self.constraints = prepare(nll)

    def reusable(self, columns: dict[str, Any], count: int) -> bool:
        """What the program embedded still computes what it did when it was built.

        Histograms and prepared shapes are read once at build time, so either
        written in place after the build must rebuild - not keep predicting from
        the values as they were.
        """
        if not all(metadata(node) == had for node, had in
                   zip(self.interpolating, self.interpolated, strict=True)):
            return False
        return all(np.array_equal(
            np.broadcast_to(node.compute(dict(columns)), (count,)), embedded)
            for node, embedded in zip(self.statically, self.embedded, strict=True))

    def total(self) -> float | None:
        mus = self.predict()
        if not all(0. < mu < math.inf for mu in mus):
            return None
        total = Kahan()
        for mu, count, factorial in zip(mus, self.counts, self.factorials, strict=False):
            term = 0. if abs(mu) < 1e-10 and abs(count) < 1e-10 else (
                fmuladd(-count, float(libm.log(mu)), mu) + factorial)
            total.add(term)
        return total.total


def _squarable(nll: Any) -> bool:
    # A rejected plan must not emit an overflow warning before the ordinary evaluator does.
    return not nll._weight_squared or all(
        math.isfinite(weight) and abs(weight) <= 1e50 for weight in nll.w.tolist())


def _channel(nll: Any) -> Any:
    pdf = nll.pdf
    if type(pdf) is not RooSimultaneous:
        return pdf
    if len(pdf.channels) != 1:
        raise NotCompiled
    label, channel = next(iter(pdf.channels.items()))
    if not np.all(nll.columns[pdf.index.GetName()] == pdf.index.lookupIndex(label)):
        raise NotCompiled
    return channel


def _data(nll: Any) -> bool:
    return (hfnative.array(nll.w, floating=True) and 0 < len(nll.w) <= MAX_BINS
            and hfdata.mapping(nll.columns, lambda column: hfnative.array(column)
                               and len(column) == len(nll.w)))


def _minimizer(minimizer: Any, run: Any) -> bool:
    from .minimizer import RooMinimizer

    return (hfnative.instance(minimizer, (RooMinimizer,))
            and minimizer._optimizing and not minimizer.verbose and minimizer.print_level < 0
            and hfnative._function(getattr(run, "__func__", run)))


def _binned(minimizer: Any) -> bool:
    from .minimizer import RooMinimizer
    from .nll import RooNLLVar

    if type(minimizer) is not RooMinimizer:
        return False
    nll = object.__getattribute__(minimizer, "__dict__").get("function")
    return (type(nll) is RooNLLVar
            and object.__getattribute__(nll, "__dict__").get("binned") is True)


def _eligible(minimizer: Any, run: Any) -> bool:
    from .nll import RooNLLVar

    if not _binned(minimizer):
        return False
    if not _minimizer(minimizer, run) or np.geterr()["under"] != "ignore":
        return False
    nll = minimizer.function
    return (hfnative.instance(nll, (RooNLLVar,)) and _data(nll)
            and hfmodel.model(nll, minimizer.all_params))


def _state(nll: Any) -> tuple[Any, ...]:
    """What a plan was built from: the graph's version, the data the likelihood holds,
    the globals its constraints took, and the fields eligibility gates on.

    The globals are fingerprinted by value, not identity: a constraint's global
    observable is written in place between evaluations, and the plan's snapshot of
    it must not survive that. The weights are not keyed at all: they are derived
    from the data and the weight-squared flag, both of which are, and a test
    statistic re-attaching the same data hands the likelihood a fresh array every
    fit - an identity no plan could ever be reused across.
    """
    from ..arg import _GRAPH

    return (_GRAPH[0], id(nll.data), id(nll.columns), bool(nll._weight_squared),
            tuple(sorted(nll._global_values.items())), tuple(map(id, nll.constraints)),
            bool(nll._copies), bool(nll.rng))  # fmt: skip


def _prepare(minimizer: Any, run: Any) -> Plan | None:
    try:
        with hfnative.checking():
            if not _eligible(minimizer, run):
                return None
            nll = minimizer.function
            kept = _PLANS.get(nll)
            if (kept is not None and kept[0] == _state(nll)
                    and kept[1].reusable(nll.columns, len(nll.w))):
                return kept[1]
            plan = Plan(nll)
            _PLANS[nll] = (_state(nll), plan)
            return plan
    except (NotCompiled, AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return None


@contextmanager
def within(minimizer: Any, run: Any) -> Iterator[None]:
    """No model references or stale histogram values survive a fit, including a failed fit."""
    token = _ACTIVE.set(_prepare(minimizer, run))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def total(nll: Any) -> float | None:
    plan = _ACTIVE.get()
    return plan.total() if plan is not None and plan._identity == id(nll) else None


def constraints(nll: Any) -> float | None:
    plan = _ACTIVE.get()
    if plan is None or plan._identity != id(nll) or plan.constraints is None:
        return None
    return plan.constraints.total()
