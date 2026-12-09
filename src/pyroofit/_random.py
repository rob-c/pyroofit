"""``TRandom3``-compatible Mersenne Twister over ``pyrandom`` with host-class seam."""

from __future__ import annotations

from typing import Any

from pyrandom import MersenneTwister, libm
from pyrandom.libm import power

__all__ = ["TRandom3", "libm", "power", "use_random_cls"]


class _DefaultTRandom3(MersenneTwister):
    """Mersenne Twister exposing ROOT's ``rndm`` alias alongside ``random``."""

    rndm = MersenneTwister.random


_RANDOM_CLS: Any = _DefaultTRandom3


def use_random_cls(cls: Any) -> None:
    """Install the host ``TRandom3`` class."""
    global _RANDOM_CLS
    _RANDOM_CLS = cls


def TRandom3(*args: Any, **kwargs: Any) -> Any:
    """Construct an instance of the active ``TRandom3`` generator."""
    return _RANDOM_CLS(*args, **kwargs)
