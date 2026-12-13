"""What a likelihood's ``Tracing`` stream sees: each normalisation integral as a fit evaluates it.

RooFit's evaluator keeps every node's value until something the node is made of moves, and its
integrals say so - at ``DEBUG`` - each time they are worked out again. The likelihood here works
its densities out whole, so the same account is kept beside it, and only while a stream asks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..integral import RooRealIntegral
from ..integration import closed_names, integral, integral_name
from ..messages import DEBUG, TOPICS, debugging, log, service
from ..printing import g

__all__ = ["IntegralTrace", "normalised_parts"]

#: A C++ stream's own precision: a trace in a file of its own does not take after ``std::cout``,
#: which a verbose fit leaves at four digits.
FILE_DIGITS = 6


def normalised_parts(pdf: Any, names: frozenset[str]) -> list[tuple[Any, frozenset[str]]]:
    """The densities under ``pdf`` normalised by an integral of their own, and over what: a
    sum's components and a product's independent factors, not the sum or product itself."""
    if getattr(pdf, "announces_no_integral", False):
        return []
    if pdf.InheritsFrom("RooExtendPdf"):  # a number beside the density that is normalised
        return normalised_parts(pdf.pdf, names)
    if pdf.InheritsFrom("RooAddPdf"):
        parts = [(one, names) for one in pdf.pdfList()]
    elif pdf.InheritsFrom("RooProdPdf") and not pdf._conditional:
        parts = [(one, names & one.dependents()) for one in pdf.pdfList()]
    else:
        return [(pdf, names)]
    return [found for part, over in parts for found in normalised_parts(part, over)]


def announce_parts(pdf: Any, names: frozenset[str], rng: Any) -> None:
    """Each of them said as a likelihood's copy of ``pdf`` first evaluates it: last first."""
    for part, over in reversed(normalised_parts(pdf, names)):
        part.announce_compiled(over, rng)


class _Integral:
    """One normalisation integral: how its trace names it, and where it was last evaluated."""

    def __init__(self, pdf: Any, names: frozenset[str], rng: Any) -> None:
        self.pdf, self.names, self.rng = pdf, names, rng
        self.parameters = [one for one in pdf.leaves() if one.GetName() not in names]
        self.name = integral_name(pdf, names, rng)
        closed = closed_names(pdf, names, rng)
        self.mode = "Analytic" if closed else "Hybrid"
        self.sets = f"anaInt = {_shown(closed)} numInt = {_shown(names - closed)}()"
        self.last: list[float] | None = None

    def GetName(self) -> str:
        return self.name

    def ClassName(self) -> str:
        return RooRealIntegral.__name__

    def InheritsFrom(self, name: str) -> bool:
        return any(one.__name__ == name for one in RooRealIntegral.__mro__)

    def getAttribute(self, name: str) -> bool:
        return False

    def evaluate(self) -> None:
        """Say what the integral is, if anything it depends on moved."""
        here = [one.getVal() for one in self.parameters]
        if here == self.last:
            return
        self.last = here
        stream = service().activeStream(self, TOPICS["Tracing"], DEBUG)
        if stream < 0:
            return
        digits = None if service().getStream(stream).out is None else FILE_DIGITS
        value = g(float(np.asarray(integral(self.pdf, self.names, {}, self.rng))), digits)
        if self.mode == "Analytic":
            log(self, DEBUG, "Tracing", f"RooRealIntegral::evaluate_analytic({self.name})func = "
                f"{self.pdf.ClassName()}::{self.pdf.GetName()} raw = {value} "
                "_funcNormSet = ()")  # fmt: skip
        log(self, DEBUG, "Tracing", f"RooRealIntegral::evaluate({self.name}) {self.sets} "
            f"mode = {self.mode}raw*fact = {value}")  # fmt: skip


def _shown(names: frozenset[str]) -> str:
    return f"({','.join(sorted(names))})"


class IntegralTrace:
    """The integrals of one likelihood's density, evaluated last component first, which is the
    order RooFit's evaluator sorts them in."""

    def __init__(self, pdf: Any, names: frozenset[str], rng: Any) -> None:
        self._made_of = (pdf, names, rng)
        self._integrals: list[_Integral] | None = None

    def tell(self) -> None:
        """Say each integral whose variables moved since the likelihood was last evaluated."""
        if not debugging("Tracing"):
            return
        if self._integrals is None:
            pdf, names, rng = self._made_of
            self._integrals = [_Integral(one, over, rng)
                               for one, over in reversed(normalised_parts(pdf, names))]  # fmt: skip
        for one in self._integrals:
            one.evaluate()
