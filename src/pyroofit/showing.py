"""How a class, and an object of one, is shown where a program asks Python for no more than that.

``print(type(x))`` names the module a class was written in, which a host that stands in for
another library's classes has another answer for. It gives that with :func:`show_with`; until
it does, a class is shown as Python shows any other.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = ["Shown", "show_with", "shown"]

#: The host's answer for a class or an object, when it gives one.
_SHOW: list[Callable[[Any], str | None]] = []


def show_with(show: Callable[[Any], str | None]) -> None:
    """Show classes and objects as ``show`` does, or as they are where it answers ``None``."""
    _SHOW[:] = [show]


def shown(value: Any) -> str | None:
    """What the host shows of ``value``, if there is one and it has an answer."""
    return _SHOW[0](value) if _SHOW else None


class Shown(type):
    """The class of the classes a host may show in its own way."""

    def __repr__(cls) -> str:
        return shown(cls) or super().__repr__()
