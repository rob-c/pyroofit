"""``RooAddPdf``: a sum of densities, each normalised, weighted by fractions or by yields.

``RooAddPdf("m", "m", [sig, bkg], [f])`` is ``f sig + (1-f) bkg``: one
fraction fewer than densities, the last taking what is left. As many
coefficients as densities are yields - numbers of events - and make the
sum extended, its fractions the yields over their total; densities that
are themselves extended need no coefficients at all. Recursive fractions
(``RooAddPdf(..., True)``) are ``f1 A + (1-f1)(f2 B + (1-f2) C)``, made -
as RooFit makes them - of ``RooRecursiveFraction`` terms.

Each component is normalised over the question's observables on its own,
so the sum of normalised densities is itself one, and needs no
normalisation of its own. One that lacks some of those observables is
uniform in them.

A fraction is of the events in the observables the sum is normalised over,
unless ``fixCoefNormalization`` names the observables it is of: normalised
over others, the fractions are then worked out anew from each component's
share.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from .. import kernels
from ..collections import RooArgList, RooArgSet, alternated, as_list
from ..messages import ERROR, WARNING, log
from ..pdf import CAN_NOT_BE_EXTENDED, MUST_BE_EXTENDED, RooAbsPdf
from ..printing import g
from ..real import Context, RooAbsReal
from ..selection import active, reference, selecting
from ..variables import real_constant


def g6(value: Any) -> str:
    """A number as a fresh ``std::ostringstream`` prints one: six figures, whatever ``cout`` is
    at."""
    return g(value, 6)


__all__ = ["RooAddPdf", "RooRecursiveFraction"]


class RooRecursiveFraction(RooAbsReal):
    """``a0 (1-a1)(1-a2)...``: one recursive fraction, from its list in reverse."""

    def __init__(self, name: Any, title: Any, fractions: Any) -> None:
        super().__init__(name, title)
        self.fractions = self._list_proxy("list", list(reversed(as_list(fractions))))

    def compute(self, ctx: Context) -> Any:
        values = [one.compute(ctx) for one in self.fractions]
        product = values[0]
        for one in values[1:]:
            product = product * (1.0 - one)
        return product

    def state_word(self) -> str:
        return "Clean"


class RooAddPdf(RooAbsPdf):
    """A weighted sum of densities."""

    def __init__(self, name: Any, title: Any = "", *args: Any) -> None:
        super().__init__(name, title)
        pdfs, coefs, recursive = _arguments(args)
        self._recursive = recursive
        #: A coefficient list given, even empty, makes fractions: one density is all of the sum.
        rest = [a for a in args if not isinstance(a, bool)]
        given = len(rest) > 1 and _is_list(rest[-1])
        self._all_extendable = not coefs and not given
        self._check(pdfs, coefs, recursive)
        made = self._recursive_coefs(pdfs, coefs) if recursive else list(coefs)
        self._have_last = recursive or (bool(coefs) and len(coefs) == len(pdfs))
        self.pdfs = self._list_proxy("!pdfs", pdfs)
        self.coefs = self._list_proxy("!coefficients", made)

    def _check(self, pdfs: list[Any], coefs: list[Any], recursive: bool) -> None:
        """RooFit's refusals: counts that do not match, or components that cannot give yields."""
        if coefs and (len(pdfs) > len(coefs) + 1 or len(pdfs) < len(coefs)):
            raise ValueError(
                f"RooAddPdf::RooAddPdf({self._name}) number of pdfs and coefficients "
                "inconsistent, must have Npdf=Ncoef or Npdf=Ncoef+1."
            )
        if recursive and len(pdfs) != len(coefs) + 1:
            raise ValueError(
                f"RooAddPdf::RooAddPdf({self._name}): Recursive fractions option can "
                "only be used if Npdf=Ncoef+1."
            )
        for pdf in pdfs if self._all_extendable else []:
            if not pdf.canBeExtended():
                said = (f"RooAddPdf::RooAddPdf({self._name}) pdf {pdf.GetName()} is not "
                        "extendable, RooAddPdf constructor call is invalid!")  # fmt: skip
                log(self, ERROR, "InputArguments", said)
                raise ValueError(said)

    def _recursive_coefs(self, pdfs: list[Any], coefs: list[Any]) -> list[Any]:
        made: list[Any] = []
        given: list[Any] = []
        for pdf, coef in zip(pdfs, [*coefs, real_constant(1.0)], strict=False):
            given.append(coef)
            if len(given) == 1:
                made.append(coef)
                continue
            name = f"{self._name}_recursive_fraction_{pdf.GetName()}_{len(given)}"
            made.append(RooRecursiveFraction(name, "Recursive Fraction", list(given)))
        return made

    def servers(self) -> list[Any]:
        """The components and their coefficients in turn: RooFit adds them to the list that way."""
        return alternated(self.pdfs, list(self.coefs))

    # -- coefficients -------------------------------------------------------------

    def fixCoefNormalization(self, refCoefNorm: Any) -> None:
        """The fractions are of the events in these variables, whatever the sum is normalised
        over; an empty set changes nothing."""
        names = [one.GetName() for one in as_list(refCoefNorm)]
        if names:
            self.setStringAttribute("ref_coef_norm", ",".join(names))

    def getCoefNormalization(self) -> RooArgSet:
        """The variables :meth:`fixCoefNormalization` named."""
        names = (self.getStringAttribute("ref_coef_norm") or "").split(",")
        found = {one.GetName(): one for one in self.leaves()}
        return RooArgSet([found[name] for name in names if name in found], "!refCoefNorm")

    def fixCoefRange(self, rangeName: Any) -> None:
        """The range the fractions refer to, whatever range the sum is normalised in."""
        name = "" if rangeName is None else str(rangeName)
        if name:
            self.setStringAttribute("ref_coef_range", name)
        else:
            self.removeStringAttribute("ref_coef_range")

    def getCoefRange(self) -> str:
        """The range :meth:`fixCoefRange` named, or the empty string."""
        return str(self.getStringAttribute("ref_coef_range") or "")

    def selectNormalization(self, depSet: Any = None, force: bool = False) -> None:
        """``RooAddPdf::selectNormalization``: fix the fractions to ``depSet``'s observables."""
        if not force and len(self.getCoefNormalization()):
            return
        if depSet is None:
            self.fixCoefNormalization(RooArgSet())
            return
        self.fixCoefNormalization(self.getObservables(depSet))

    def selectNormalizationRange(self, rangeName: Any = None, force: bool = False) -> None:
        """``RooAddPdf::selectNormalizationRange``: fix the fractions to the range named."""
        if not force and self.getCoefRange():
            return
        self.fixCoefRange(rangeName)

    def _reference(self) -> frozenset[str]:
        """The variables the fractions are of - those fixed, or those a plot selects - or none."""
        fixed = self.getStringAttribute("ref_coef_norm")
        names = frozenset(fixed.split(",")) if fixed else reference()
        return names & self.dependents() if names else names

    def _uniform(self, index: int, names: frozenset[str]) -> float:
        """The supplemental normalisation: the extent of those of ``names`` the sum has and the
        component and its coefficient have not, over which the component is uniform."""
        loose = names & self.dependents() - self.pdfs[index].dependents()
        if loose and index < len(self.coefs):
            loose -= self.coefs[index].dependents()
        size = 1.0
        for name in sorted(loose):
            size *= _extent(self.variable(name))
        return size

    def _shared_out(self, coefs: list[Any], ctx: Context, nset: frozenset[str]) -> list[Any]:
        """``updateCoefficients``' projection: each coefficient times its component's density of
        the reference variables that are not among ``nset``, and their sum one again."""
        fixed = self._reference()
        own = nset & self.dependents()
        if not fixed or own == fixed:
            return coefs
        parts = [
            coef
            * pdf.fraction(own & pdf.dependents(), ctx, fixed & pdf.dependents(), None)
            / self._uniform(index, fixed - own)
            for index, (coef, pdf) in enumerate(zip(coefs, self.pdfs, strict=True))
        ]
        total = sum(parts)
        return [one / total for one in parts]

    def coefficients(self, ctx: Context, nset: Any = None) -> list[Any]:
        """``updateCoefficients``: each component's share of the sum."""
        if self._all_extendable:
            yields = [pdf.expected(nset or frozenset()) for pdf in self.pdfs]
            total = sum(yields)
            return [one / total for one in yields]
        values = [c.compute(ctx) for c in self.coefs]
        if self._have_last:
            inverse = 1.0 / sum(values)  # RooFit multiplies by the reciprocal, not divides
            return [v * inverse for v in values]
        last = 1.0 - sum(values)
        self._warn_sum(last)
        return [*values, last]

    def _warn_sum(self, last: Any) -> None:
        """``updateCoefCache``'s warning of coefficients summing to more than one, or below 0."""
        if np.any(np.asarray(last) < 0) or np.any(np.asarray(last) > 1):
            log(
                self,
                WARNING,
                "Eval",
                f"RooAddPdf::updateCoefCache({self._name}) WARNING: sum of "
                "PDF coefficients not in range [0-1], "
                f"value={g(1 - np.asarray(last).reshape(-1)[0])}",
            )

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The sum - its coefficients those of the full range, then normalised within ``rng``."""
        nset = frozenset(nset or ()) or self._reference()
        target = self._norm_range if rng is None else rng
        coefs = self._ranged(ctx, nset, target)
        total: Any = 0.0
        for index, (coef, pdf) in enumerate(zip(coefs, self.pdfs, strict=False)):
            if active(pdf):
                total = _added(
                    total, coef, pdf.value(ctx, nset, target or ""), self._uniform(index, nset)
                )
        return total

    def _ranged(self, ctx: Context, nset: frozenset[str], rng: Any) -> list[Any]:
        """The coefficients of components normalised over ``nset`` within ``rng``.

        In a range RooFit projects the coefficients (``updateCoefficients``):
        each is multiplied by its component's share of ``rng`` (:meth:`_shares`),
        the products divided by their sum, and each component normalised over
        ``rng`` - the same density as normalising the full-range sum, but
        rounded as RooFit rounds it, which a fit's last steps depend on. When
        :meth:`fixCoefRange` names the reference range, that range takes the
        place of the default one, so an identical reference and target range
        asks for no projection at all.
        """
        coefs = self._shared_out(self.coefficients(ctx, nset), ctx, nset)
        if not nset:
            return coefs
        target = str(rng) if rng else ""
        reference = self.getCoefRange()
        if target == reference:
            return coefs
        placed = self._reference() or nset
        upper = self._shares(ctx, placed, target) if target else [1.0] * len(self.pdfs)
        lower = self._shares(ctx, placed, reference) if reference else [1.0] * len(self.pdfs)
        coefs = [
            coef * high / low
            for coef, high, low in zip(coefs, upper, lower, strict=False)
        ]
        projected: Any = 0.0
        for coef in coefs:
            projected = projected + coef
        return [coef / projected for coef in coefs]

    def _shares(self, ctx: Context, nset: Any, rng: Any) -> list[Any]:
        """Each component's share of the range ``rng``, as RooFit's projection rounds it.

        RooFit divides the integral over ``rng`` - normalised there, so one, or for a
        sum what its fractions come to (:meth:`whole`) - by the full integral normalised
        over ``rng``: one over ``I / I(rng)``, not ``I(rng) / I``, which is the same
        fraction a bit away. The two are each component's own integrals, ``rng`` taken part
        by part if it is several ranges: a product of densities over two boxes in ``x`` and
        ``y`` is no product of its factors' integrals over the union. A sum among the
        components has its own fractions of normalised densities, so it is asked for that
        ratio whole - of all its components, whichever of them a plot has selected.
        """
        shares = []
        with selecting(None):
            for pdf in self.pdfs:
                mine = frozenset(nset) & pdf.dependents()
                full = pdf.fraction(mine, ctx, mine, None, rng) if mine else 1.0
                shares.append(pdf.whole(mine, ctx, rng) / full if mine else 1.0)
        return shares

    def shares_out(self) -> bool:
        return True

    def compute(self, ctx: Context) -> Any:
        return self.value(ctx, None)

    def selfNormalized(self) -> bool:
        return True

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return names

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        fixed = self._reference()
        if fixed:
            return self.fraction(names, ctx, fixed, rng)
        total: Any = 0.0
        for coef, pdf in zip(self.coefficients(ctx), self.pdfs, strict=False):
            total = total + coef * pdf.integrate(names, ctx, rng)
        return total

    def announce_inner(self, names: frozenset[str], rng: Any) -> None:
        """A sum's components are normalised one by one: the integral of each that has one of
        its own, said as RooFit's copy makes it."""
        from ..integration import announce

        for pdf in self.pdfs:
            announce(pdf, names & pdf.dependents(), rng, normalising=True)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        """A projection of the sum: what a curve draws of it, so only the terms selected."""
        nset = frozenset(nset or ())
        target = self._norm_range if norm_rng is None else norm_rng
        coefs = self._ranged(ctx, nset, target)
        total: Any = 0.0
        for index, (coef, pdf) in enumerate(zip(coefs, self.pdfs, strict=False)):
            if active(pdf):
                part = pdf.fraction(names, ctx, nset, rng, target or "")
                total = total + part * coef / self._uniform(index, nset - names)
        return total

    def normalized_name(self, observables: Any, rng: Any = None) -> str:
        return self._name if not rng else super().normalized_name(observables, rng)

    # -- extended -----------------------------------------------------------------

    def extendMode(self) -> int:
        extendable = (self._have_last and not self._recursive) or self._all_extendable
        return MUST_BE_EXTENDED if extendable else CAN_NOT_BE_EXTENDED

    def expected(self, nset: Any, rng: Any = None, fit: bool = False) -> float:
        """The total yield - of the events inside the fit range ``rng`` if one is given.

        Each component's yield - its coefficient, or what it expects over
        everything - is scaled by its share of ``rng``: :meth:`_shares`, as RooFit's
        ``expectedEvents`` projects it, or in a likelihood one over the full integral
        normalised over ``rng``, as the sum ``createExpectedEventsFunc`` makes has it.
        """
        if self._all_extendable:
            yields = [pdf.expected(nset, None, fit) for pdf in self.pdfs]
        else:
            yields = [float(c.getVal()) for c in self.coefs]
        if not rng or not nset:
            return _in_turn(yields)
        names = frozenset(nset)
        shares = self._reciprocals(names, rng) if fit else self._shares({}, names, rng)
        total = 0.0
        for share, one in zip(shares, yields, strict=False):
            total = float(fmuladd(float(share), one, total))
        return total

    def _reciprocals(self, names: frozenset[str], rng: Any) -> list[Any]:
        """One over each component's full integral, normalised over ``rng``."""
        mine = [names & pdf.dependents() for pdf in self.pdfs]
        return [1.0 / pdf.fraction(each, {}, each, None, rng) if each else 1.0
                for pdf, each in zip(self.pdfs, mine, strict=True)]  # fmt: skip

    def gen_context(self, names: frozenset[str]) -> Any:
        from ..generation.contexts import SumContext

        return SumContext(self, names)

    def pdfList(self) -> RooArgList:
        return self.pdfs

    def coefList(self) -> RooArgList:
        return self.coefs

    # -- printing -----------------------------------------------------------------

    def printMetaArgs(self) -> str:
        """``RooRealSumPdf::printMetaArgs``: ``f * sig + [%] * bkg``."""
        parts = [
            f"{c.GetName()} * {p.GetName()}" for c, p in zip(self.coefs, self.pdfs, strict=False)
        ]
        if len(self.pdfs) > len(self.coefs):
            parts.append(f"[%] * {self.pdfs[len(self.coefs)].GetName()}")
        if not len(self.coefs):
            parts = [p.GetName() for p in self.pdfs]
        return " + ".join(parts) + " "

    def compiled_origin(self, nset: frozenset[str], rng: Any = None) -> str:
        """How RooFit describes this sum in a fit: its terms as the normalised densities they
        are."""
        labels = [
            p.normalized_label(nset & p.dependents(), rng)
            if p.divided_in_fit()
            else p.GetName()
            for p in self.pdfs
        ]
        parts = [f"{c.GetName()} * {label}" for c, label in zip(self.coefs, labels, strict=False)]
        if len(labels) > len(self.coefs):
            parts.append(f"[%] * {labels[len(self.coefs)]}")
        return f"RooAddPdf::{self._name}[ " + " + ".join(parts) + " ]"

    def compiled_servers(self, nset: frozenset[str], rng: Any = None) -> str:
        """Its inputs' values now: the observables, the normalised terms, the coefficients."""
        observables = [one for one in self.leaves() if one.GetName() in nset]
        terms = []
        for pdf in self.pdfs:
            label = (
                pdf.normalized_label(nset & pdf.dependents(), rng)
                if pdf.divided_in_fit()
                else pdf.GetName()
            )
            terms.append(
                f"{label} = {g6(float(np.asarray(pdf.value({}, nset & pdf.dependents(), rng))))}"
            )
        return (
            "!refCoefNorm=("
            + ",".join(f"{o.GetName()} = {g6(o.getVal())}" for o in observables)
            + "), !pdfs=("
            + ",".join(terms)
            + "), !coefficients=("
            + ",".join(f"{c.GetName()} = {g6(c.getVal())}" for c in self.coefs)
            + ")"
        )

    def printValue(self) -> str:
        return f"{g(np.asarray(self.compute({})).reshape(-1)[0])}/1"

    def state_word(self) -> str:
        return "Clean"


def _in_turn(values: list[float]) -> float:
    """The sum, one after another: Python's own compensates from 3.12, and C++'s does not."""
    total = 0.0
    for one in values:
        total += one
    return total


def _added(total: Any, coef: Any, value: Any, uniform: float) -> Any:
    """``total`` and one more component: its value, its coefficient and its uniform rest.

    A likelihood's kernel (``computeAddPdf``) has the coefficient divided beforehand and adds
    the product, which a compiler that fuses rounds once; ``evaluate()`` divides last.
    """
    if kernels.active():
        return fmuladd(coef / uniform, value, total)
    return total + value * coef / uniform


def _extent(var: Any) -> float:
    """The integral of one over ``var``: its range's length, or a category's number of states."""
    if hasattr(var, "numTypes"):
        return float(var.numTypes())
    return float(var.getMax() - var.getMin())


def _arguments(args: tuple[Any, ...]) -> tuple[list[Any], list[Any], bool]:
    """The components, the coefficients and the recursive flag, from either constructor."""
    recursive = next((a for a in args if isinstance(a, bool)), False)
    rest = [a for a in args if not isinstance(a, bool)]
    if len(rest) == 3 and not any(_is_list(a) for a in rest):  # (name, title, pdf1, pdf2, coef1)
        return [rest[0], rest[1]], [rest[2]], recursive
    lists = [*(as_list(a) for a in rest), []]
    return lists[0], lists[1], recursive


def _is_list(arg: Any) -> bool:
    return isinstance(arg, (list, tuple, set)) or hasattr(arg, "_list")
