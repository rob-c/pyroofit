"""What the integrals of a simultaneous likelihood are called, channel by channel.

A simultaneous likelihood is made of a copy of each channel, with the channel's label before every
name: ``_signal_g_Int[x]`` integrates ``_signal_g`` over ``_signal_x``. An integral keeps the name
it was made with, though, and some are made before the copy is renamed and some after.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

__all__ = ["called", "in_channel", "made_before", "variable"]


@dataclass(frozen=True)
class _Naming:
    """The label before a variable's name, before the function's, and before the variables in an
    integral's name."""

    variables: str = ""
    function: str = ""
    listed: str = ""


_NOW: list[_Naming] = [_Naming()]


@contextmanager
def _naming(naming: _Naming) -> Iterator[None]:
    _NOW.append(naming)
    try:
        yield
    finally:
        _NOW.pop()


def in_channel(label: str, after: bool = False) -> AbstractContextManager[None]:
    """Integrals over a channel's variables: of functions renamed since - or, with ``after``, made
    once everything was."""
    prefix = f"_{label}_"
    return _naming(_Naming(prefix, prefix, prefix if after else ""))


def made_before() -> AbstractContextManager[None]:
    """Integrals a sum makes of its terms, which keep the names they had - unless the sum's own
    was made after the renaming."""
    now = _NOW[-1]
    return _naming(now if now.listed else _Naming(now.variables))


def called(label: str) -> str:
    """An integral's name, as the likelihood's copy has it."""
    now = _NOW[-1]
    head, opened, rest = label.partition("[")
    if now.listed and opened:
        inside, closed, tail = rest.partition("]")
        names, bar, rng = inside.partition("|")
        rest = ",".join(now.listed + one for one in names.split(",")) + bar + rng + closed + tail
    return f"{now.function}{head}{opened}{rest}"


def variable(name: str) -> str:
    """A variable's name, as the likelihood's copy has it."""
    return f"{_NOW[-1].variables}{name}"
