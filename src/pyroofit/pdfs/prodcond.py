"""A product's value and integrals, term by term: ``RooProdPdf``'s factorisation.

``RooProdPdf("model", "model", {pdfErr}, Conditional({decay}, {dt}))`` is
``pdfErr(dterr) decay(dt | dterr)``, each factor normalised over its own
observables, so the product needs no normalisation of its own. Factors that
are normalised over a common observable are one term, normalised together
(:mod:`.genprodproj`); every other factor is a term by itself.

Integrating the product over ``dt`` is integrating ``decay`` over its own
observable - one - but over ``dterr`` it is not: ``decay`` depends on
``dterr`` without being normalised over it, so the terms that involve
``dterr`` are integrated together, numerically - the integral RooFit calls
``SPECINT[pdfErr_NORM[dterr]_X_decay_NORM[dt]]_Int[dterr]``, each term in it
integrated over what else is asked of it - and the others term by term.
"""

from __future__ import annotations

from itertools import compress
from typing import Any, NamedTuple

import numpy as np

from ..messages import INFO, log
from .genprodproj import Named, RooGenProdProj, over, own_name, term_name

__all__ = ["Term", "announce", "composite", "fraction", "joint_names", "value"]


class Term(NamedTuple):
    """Factors normalised together, and the observables they are normalised over."""

    pdfs: list[Any]
    own: frozenset[str]

    def dependents(self) -> frozenset[str]:
        return frozenset().union(*(pdf.dependents() for pdf in self.pdfs))


def terms(pdf: Any, nset: frozenset[str]) -> list[Term]:
    """``factorizeProduct``: the factors in order, each with those before it that are normalised
    over an observable it is."""
    found: list[Term] = []
    for factor in pdf.pdfs:
        found = _joined(found, Term([factor], frozenset(pdf.factor_nset(factor, nset))))
    return found


def _joined(found: list[Term], new: Term) -> list[Term]:
    """``found`` with ``new``: in the place of the first that it shares an observable with, one
    term of it and of every one that it does."""
    shares = [bool(term.own & new.own) for term in found]
    joined = [*compress(found, shares), new]
    pdfs = [pdf for term in joined for pdf in term.pdfs]
    made = Term(pdfs, frozenset().union(*(term.own for term in joined)))
    rest = [term for term, shared in zip(found, shares, strict=True) if not shared]
    at = [*shares, True].index(True)
    return [*rest[:at], made, *rest[at:]]


def _outer(split: list[Term], names: frozenset[str], nset: frozenset[str]) -> frozenset[str]:
    """``outerIntDeps``: the integrated variables that some term is conditional on."""
    return frozenset().union(*((term.dependents() & names & nset) - term.own for term in split))


def _cancels(term: Term, part: frozenset[str], rng: Any) -> bool:
    """Whether a term integrates to one: over all it is normalised over, in their whole ranges."""
    return bool(part) and part == term.own and rng is None


def joint_names(
    pdf: Any, names: frozenset[str], nset: frozenset[str], rng: Any = None
) -> frozenset[str]:
    """The integrated variables that terms which do not integrate to one are conditional on."""
    live = [one for one in _kept(pdf, nset) if not _cancels(one, one.own & names, rng)]
    return _outer(live, names, nset)


def composite(pdf: Any, nset: frozenset[str]) -> bool:
    """Whether any of the product's factors are normalised together."""
    return any(len(term.pdfs) > 1 for term in terms(pdf, nset))


# -- values -------------------------------------------------------------------


def _projection(
    pdf: Any, term: Term, part: frozenset[str], rng: Any, norm_rng: Any
) -> RooGenProdProj:
    """The term of several factors integrated over ``part``, made once for the product."""
    made = pdf.__dict__.setdefault("_projections", {})
    key = (tuple(id(one) for one in term.pdfs), term.own, part, rng, norm_rng)
    if key not in made:
        made[key] = RooGenProdProj._internal(term.pdfs, part, term.own, rng, norm_rng)
    return made[key]


def _term(
    pdf: Any, term: Term, part: frozenset[str], ctx: dict[str, Any], rng: Any, norm_rng: Any
) -> Any:
    """``processProductTerm``: a term integrated over ``part`` of its observables, or its value."""
    if len(term.pdfs) > 1:
        return _projection(pdf, term, part, rng if part else None, norm_rng).compute(ctx)
    if part:
        return term.pdfs[0].fraction(part, ctx, term.own, rng, norm_rng)
    return term.pdfs[0].value(ctx, term.own, norm_rng)


def _kept(pdf: Any, nset: frozenset[str]) -> list[Term]:
    """The terms but those of no observable - a constraint's - which RooFit drops when it is
    asked to normalise."""
    return [term for term in terms(pdf, nset) if term.own or not nset]


def value(pdf: Any, ctx: dict[str, Any], nset: frozenset[str], rng: Any) -> Any:
    """The product of its terms, each normalised over its own."""
    found: Any = 1.0
    for term in _kept(pdf, nset):
        found = found * _term(pdf, term, frozenset(), ctx, None, rng)
    return found


def fraction(
    pdf: Any,
    names: frozenset[str],
    ctx: dict[str, Any],
    nset: frozenset[str],
    rng: Any,
    norm_rng: Any = None,
) -> Any:
    """The integral over ``names`` of the product, its terms normalised each over its own."""
    split = _kept(pdf, nset)
    joint = joint_names(pdf, names, nset, rng)
    found: Any = 1.0
    for term in split:
        if not term.dependents() & joint:
            found = found * _term(pdf, term, names & term.own, ctx, rng, norm_rng)
    if not joint:
        return found
    group = [term for term in split if term.dependents() & joint]

    def inner(c: dict[str, Any]) -> Any:
        product: Any = 1.0
        for term in group:
            product = product * _term(pdf, term, (names & term.own) - joint, c, rng, norm_rng)
        return product

    from ..integration import numeric

    rest = [one.GetName() for one in pdf.leaves() if one.GetName() in joint]
    return found * np.asarray(numeric(pdf, rest, inner, ctx, rng))


# -- what is said of them -----------------------------------------------------


def _label(term: Term, part: frozenset[str], rng: Any, named: Named) -> str:
    """What RooFit calls a term in the name of a joint integral."""
    if len(term.pdfs) > 1:
        return term_name(term.pdfs, part, term.own, rng, named)
    pdf = term.pdfs[0]
    norm = over([pdf], term.own, None, named)
    if part:
        return f"{named(pdf)}_Int{over([pdf], part, rng, named)}_Norm{norm}"
    return f"{named(pdf)}_NORM{norm}"


def _say(pdf: Any, label: str, rest: list[Any], rng: Any, named: Named) -> None:
    from ..integration import _integrator

    method = _integrator(pdf, [one.GetName() for one in rest], rng)
    log(
        pdf,
        INFO,
        "NumericIntegration",
        f"RooRealIntegral::init({label}) using numeric integrator {method} to calculate "
        f"Int({','.join(map(named, rest))})",
    )


def _say_projection(pdf: Any, term: Term, part: frozenset[str], rng: Any, named: Named) -> None:
    """The lines of the numerical integrals a term of several factors is the ratio of."""
    made = _projection(pdf, term, part, rng if part else None, None)
    name = term_name(term.pdfs, part, term.own, rng, named)
    ranged = f"_Range[{rng}]" if rng else ""
    for side, which, at in (
        (made.numerator, f"numerator{ranged}", rng),
        (made.denominator, "denominator", None),
    ):
        names = getattr(side, "names", frozenset())  # none, of a product that is not integrated
        if names:
            rest = [one for one in side.leaves() if one.GetName() in names]
            _say(side.func, f"{name}_{which}_Int{over([side], names, at, named)}", rest, at, named)


def _live(
    split: list[Term], names: frozenset[str], outer: frozenset[str], rng: Any
) -> list[tuple[Term, frozenset[str]]]:
    """The terms that do not integrate to one, each with what it is integrated over itself: all
    it is asked for, less ``outer``, for the first that has any of it and every one after."""
    start = next((at for at, one in enumerate(split) if one.dependents() & outer), len(split))
    parts = [(term, (names & term.own) - (outer if at >= start else frozenset()))
             for at, term in enumerate(split)]  # fmt: skip
    return [(term, part) for term, part in parts if not _cancels(term, part, rng)]


def _say_joint(
    pdf: Any, live: list[tuple[Term, frozenset[str]]], outer: frozenset[str], rng: Any, named: Named
) -> None:
    """``SPECINT[a_NORM[x]_X_b_NORM[y]]_Int[x]``, of the terms from the first that has an
    ``outer`` variable on, as ``groupProductTerms`` merges them - or, when one of those has none,
    the name ``RooProduct`` gives the part of it that has: ``SUBPROD_``."""
    inside = [bool(term.dependents() & outer) for term, _ in live]
    if sum(inside) < 2:
        return
    labels = [_label(*one, rng, named) for one, has in zip(live, inside, strict=True) if has]
    joined = "_X_".join(labels)
    whole = f"SPECINT[{joined}]" if all(inside[inside.index(True) :]) else f"SUBPROD_{joined}"
    rest = [one for one in pdf.leaves() if one.GetName() in outer]
    _say(pdf, f"{whole}_Int{over([pdf], outer, rng, named)}", rest, rng, named)


def announce(
    pdf: Any, names: frozenset[str], nset: frozenset[str], rng: Any = None, named: Named = own_name
) -> bool:
    """``RooRealIntegral::init``'s lines for the numerical integrals that the product's terms
    over ``names`` are made of, outermost first - and whether it has any such terms."""
    split = _kept(pdf, nset)
    outer = _outer(split, names, nset)
    live = _live(split, names, outer, rng)
    _say_joint(pdf, live, outer, rng, named)
    for term, part in live:
        if len(term.pdfs) > 1:
            _say_projection(pdf, term, part, rng, named)
        elif partly(term, names - outer, rng):
            _say_part(term, part, rng)
    return bool(outer or any(len(term.pdfs) > 1 or partly(term, names, rng) for term, _ in live))


def partly(term: Term, names: frozenset[str], rng: Any) -> frozenset[str]:
    """What a factor by itself is integrated over, if that is not one."""
    part = names & term.own
    return part if len(term.pdfs) == 1 and not _cancels(term, part, rng) else frozenset()


def say_together(pdf: Any, term: Term) -> None:
    """The line of the integral that factors sharing an observable are normalised by."""
    _say_projection(pdf, term, frozenset(), None, own_name)


def _say_part(term: Term, part: frozenset[str], rng: Any) -> None:
    """``f_Int[y]_Norm[x,y]``: a factor's own integral, over a part of its observables."""
    from ..integration import announce, integral_name

    pdf = term.pdfs[0]
    special = getattr(pdf, "announce_integral", None)
    if special is None or not special(part, term.own, rng):
        label = f"{integral_name(pdf, part, rng)}_Norm[{','.join(sorted(term.own))}]"
        announce(pdf, part, rng, label, inner=False)
