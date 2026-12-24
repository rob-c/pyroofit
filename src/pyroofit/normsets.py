"""What a likelihood's compilation does to an integral with no normalisation set of its own.

``RooAbsOptTestStatistic`` does not sum the density it is handed: it clones
it (``cloneTreeWithSameParameters``) and hands every density server of the
clone the data's observables as its normalisation set
(``RooAbsPdf::compileForNormSet``, which wraps each in a
``RooFit::Detail::RooNormalizedPdf``). An integral of a density whose
observables are all disjoint from the data's then integrates the wrapper,
not the density: over the integral's own variables the wrapper is the
constant reciprocal of the density's normalisation over the data's
observables, so the integral comes out as the ratio of the two ranges'
widths, whatever the density itself says between them.

That ratio is ROOT's behaviour, not a shortcut around a hard integral: a
model whose coefficient is such an integral has one minimum as a formula on
the page and another, flatter one once RooFit has compiled it for the fit,
and RooFit's printed fit is the compiled one. ``fitting.nll`` registers
each such integral when it makes a likelihood, and answers from the
registry for as long as that likelihood is evaluating; the model outside a
likelihood still integrates its density as written.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["degenerate", "evaluating", "register"]

#: The norm sets of the likelihoods evaluating now, innermost last.
_EVALUATING: list[frozenset[str]] = []


def register(integral: Any, nset: frozenset[str], constant: float) -> None:
    """Record that a likelihood normalised over ``nset`` compiles ``integral`` to ``constant``."""
    compiled = getattr(integral, "_compiled_normsets", None)
    if compiled is None:
        compiled = {}
        integral._compiled_normsets = compiled
    compiled[nset] = constant


def degenerate(integral: Any) -> float | None:
    """The constant ``integral`` answers while a likelihood that compiled it evaluates.

    Several likelihoods - a fit's, a profile's, a toy study's - may share the
    model, so the registry holds one constant per norm set and the answer is
    the one belonging to whichever of them is evaluating.
    """
    compiled = getattr(integral, "_compiled_normsets", None)
    if not compiled:
        return None
    for nset in reversed(_EVALUATING):
        if nset in compiled:
            return compiled[nset]
    return None


@contextmanager
def evaluating(nset: frozenset[str]) -> Iterator[None]:
    """While the likelihood normalised over ``nset`` evaluates its density."""
    _EVALUATING.append(nset)
    try:
        yield
    finally:
        _EVALUATING.pop()
