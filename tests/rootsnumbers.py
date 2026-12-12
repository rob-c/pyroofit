"""ROOT's own numbers: to the last bit where they were printed, close by elsewhere.

The references these tests hold were printed by ROOT 6.40.04 on macOS arm64, whose compiler
rounds a multiply and an add written together once. :mod:`pyrandom.contraction` does the same
there and not on x86-64, as ROOT built for it does not: the last digit or two are then other
ones, in ROOT as here.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest
from pyrandom.contraction import CONTRACTS

#: Whether this is the kind of machine the references were printed on.
ROOTS_MACHINE = sys.platform == "darwin" and CONTRACTS


def roots(expected: Any, rel: float = 1e-14) -> Any:
    """``expected`` itself on ROOT's machine, else what is within ``rel`` of it."""
    return expected if ROOTS_MACHINE else pytest.approx(expected, rel=rel)
