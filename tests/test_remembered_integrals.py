"""What a numerical integral depends on, and so when it is made again: ROOT's dirty flags."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit import integration
from pyroofit.collections import RooArgSet
from pyroofit.functions import RooFormulaVar
from pyroofit.variables import RooRealVar


class Counted(RooFormulaVar):
    """A formula that counts how often it is evaluated."""

    calls = 0

    def compute(self, ctx: Any) -> Any:
        Counted.calls += 1
        return super().compute(ctx)


def counted(made: Any) -> tuple[Any, int]:
    Counted.calls = 0
    found = made()
    return found, Counted.calls


@pytest.fixture
def plane() -> tuple[Any, Any, Any, Any]:
    x, y = RooRealVar("x", "x", 0, 1), RooRealVar("y", "y", 0, 2)
    slope = RooRealVar("slope", "slope", 2.0, 0, 5)
    return Counted("f", "slope*x*y + 1", [slope, x, y]), x, y, slope


@pytest.mark.parametrize("over", ["x", "xy"])
def test_an_integral_is_made_again_only_when_what_it_depends_on_has_moved(
    plane: Any, over: str
) -> None:
    func, x, y, slope = plane
    whole = func.createIntegral(RooArgSet(*([x] if over == "x" else [x, y])))
    y.setVal(1.0)
    expected = {"x": lambda s: s / 2 + 1, "xy": lambda s: s + 2}[over]
    assert whole.getVal() == pytest.approx(expected(2.0))
    assert counted(whole.getVal) == (whole.getVal(), 0)
    slope.setVal(3.0)
    again, calls = counted(whole.getVal)
    assert again == pytest.approx(expected(3.0)) and calls > 0
    x.setRange(0, 0.5)  # a limit it goes to is a thing it depends on
    assert whole.getVal() < again


def test_an_integral_for_a_column_is_not_kept_and_each_row_has_its_own(plane: Any) -> None:
    func, x, _, _ = plane
    whole = func.createIntegral(RooArgSet(x))
    ys = np.array([0.0, 1.0, 2.0])
    for _ in range(2):
        found, calls = counted(lambda: whole.compute({"y": ys}))
        assert found == pytest.approx([1.0, 2.0, 3.0]) and calls > 0


def test_a_cubature_is_made_once_for_events_its_function_does_not_see(plane: Any) -> None:
    func, x, y, _ = plane
    whole = func.createIntegral(RooArgSet(x, y))
    alone, one = counted(lambda: whole.compute({}))
    events = {"other": np.arange(50.0)}
    integration.AHEAD.clear()
    many, fifty = counted(lambda: func.integrate(frozenset({"x", "y"}), events, None))
    assert np.all(many == alone) and fifty <= one


def test_only_the_cuts_over_the_last_limits_are_kept(plane: Any) -> None:
    func, x, _, _ = plane
    both = frozenset({"x", "y"})
    for high in (1.0, 2.0, 3.0):
        x.setRange(0, high)
        assert func.integrate(both, {}, None) == pytest.approx(2 * high**2 / 2 * 2 + 2 * high)
    assert [ends for _, ends in integration.AHEAD[func]] == [((0.0, 3.0), (0.0, 2.0))]
