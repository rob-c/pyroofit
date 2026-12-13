"""The adaptive cubature against ROOT 6.40.04's own answers on an arm64 Mac, bit for bit."""

from __future__ import annotations

import platform
from typing import Any

import pytest
from pymaths.contraction import contracts

from pyroofit.cubature import adaptive_integral

#: ``TF2::Integral`` and ``TF3::Integral`` of ``1/(0.02+x+y)`` and ``1/(0.02+x+y+z)``, between
#: the lower and upper ends, at the tolerance asked for.
ROOTS = [
    ([0.0, 0.1], [1.3, 2.0], 1e-6, "0x1.cfaed9330a764p+0"),
    ([0.0, 0.1], [1.3, 2.0], 1e-9, "0x1.cfaed92e13fep+0"),
    ([0.0, 0.1, 0.3], [1.3, 2.0, 0.9], 1e-6, "0x1.6c89e60683897p-1"),
]


@pytest.mark.parametrize(("lows", "highs", "eps", "value"), ROOTS)
def test_an_integral_is_roots_where_the_machine_fuses_and_next_to_it_elsewhere(
    lows: list[float], highs: list[float], eps: float, value: str
) -> None:
    def func(p: Any) -> float:
        return 1.0 / float(sum(p, 0.02))

    found = adaptive_integral(func, lows, highs, eps, eps, 100000).value
    if contracts(platform.machine()):
        assert found == float.fromhex(value)
    assert found == pytest.approx(float.fromhex(value), rel=1e-13)
