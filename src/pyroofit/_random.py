"""``TRandom3``-compatible Mersenne Twister over ``pyrandom``."""

from __future__ import annotations

from pyrandom import MersenneTwister, libm
from pyrandom.libm import power

__all__ = ["TRandom3", "libm", "power"]


class TRandom3(MersenneTwister):
    """Mersenne Twister exposing ROOT's ``rndm`` alias alongside ``random``."""

    rndm = MersenneTwister.random
