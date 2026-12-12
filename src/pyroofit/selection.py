"""What a curve is sampled with: which components of a sum are drawn, and what fractions mean.

``plotOn(frame, Components("bkg"))`` evaluates the whole model with only
some terms of each sum switched on. The switch is this module's one piece
of state - the names selected, or ``None`` for all - held for as long as
the curve is being sampled, as RooFit holds its ``_selectComp`` flags.

So is what ``RooAbsReal::plotOn`` gives every sum by ``selectNormalization``: the variables its
fractions are of. A curve averaged over data is of a density normalised over the frame's
variable alone, the fractions still being those of events in every variable.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["active", "fractions_of", "held", "reference", "selecting"]

_SELECTED: list[set[str] | None] = [None]
#: The variables a sum's fractions are of, for a sum whose own are not fixed - or none.
_REFERENCE: list[frozenset[str]] = [frozenset()]


def active(obj: Any) -> bool:
    """Whether ``obj`` contributes: everything does unless a selection leaves it out."""
    chosen = _SELECTED[0]
    return chosen is None or obj.GetName() in chosen


def held() -> set[str] | None:
    """The selection in force, for a curve drawn on the way to another: an error band's."""
    return _SELECTED[0]


@contextmanager
def selecting(names: set[str] | None) -> Iterator[None]:
    before = _SELECTED[0]
    _SELECTED[0] = names
    try:
        yield
    finally:
        _SELECTED[0] = before


def reference() -> frozenset[str]:
    """The variables a sum's fractions are of, where the sum does not say."""
    return _REFERENCE[0]


@contextmanager
def fractions_of(names: frozenset[str]) -> Iterator[None]:
    """``selectNormalization``: the fractions of every sum are of ``names`` until the block ends."""
    before = _REFERENCE[0]
    _REFERENCE[0] = names
    try:
        yield
    finally:
        _REFERENCE[0] = before
