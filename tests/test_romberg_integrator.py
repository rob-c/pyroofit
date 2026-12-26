"""``RooRealBinding`` and ``RooRombergIntegrator`` over formulas, as ROOT's tests use them."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyroofit.binding import RooRealBinding
from pyroofit.functions import RooFormulaVar
from pyroofit.romberg import RooRombergIntegrator
from pyroofit.variables import RooRealVar


def test_a_binding_evaluates_at_a_point_and_reports_the_variables_limits() -> None:
    x = RooRealVar("x", "x", 0.0, -2.0, 5.0)
    a = RooRealVar("a", "a", 0.5, 0.1, 1.0)
    formula = RooFormulaVar("formula", "a*x*x + 1", [x, a])
    binding = RooRealBinding(formula, [x, a])
    assert binding.getDimension() == 2
    assert binding.getName() == "formula"
    assert binding.isValid()
    assert binding.getMinLimit(0) == -2.0
    assert binding.getMaxLimit(0) == 5.0
    assert binding.getMinLimit(1) == 0.1
    assert binding.getMaxLimit(1) == 1.0
    assert binding.observable(0) is x
    assert binding.observable(2) is None
    assert binding.binBoundaries(0) is None
    assert binding.plotSamplingHint(x, -2.0, 5.0) is None
    assert binding([3.0, 0.5]) == pytest.approx(5.5)
    assert (x.getVal(), a.getVal()) == (3.0, 0.5)
    assert binding.evaluate_many(np.array([1.0, 2.0]), [0.5]) == pytest.approx([1.5, 3.0])


def test_a_binding_keeps_an_invalid_point_out_when_it_clips() -> None:
    x = RooRealVar("x", "x", 0.5, 0.0, 1.0)
    formula = RooFormulaVar("formula", "x", [x])
    binding = RooRealBinding(formula, [x], clipInvalid=True)
    assert binding([2.0]) == 0.0
    assert x.getVal() == 0.5


def test_a_binding_saves_and_restores_its_variables() -> None:
    x = RooRealVar("x", "x", 1.0, -5.0, 5.0)
    formula = RooFormulaVar("formula", "2*x", [x])
    binding = RooRealBinding(formula, [x])
    binding.saveXVec()
    x.setVal(4.0)
    binding.restoreXVec()
    assert x.getVal() == 1.0


def test_romberg_one_and_two_steps_are_the_anchors() -> None:
    x = RooRealVar("x", "x", 0.0, -100.0, 100.0)
    a = RooRealVar("a", "a", 0.2, -100.0, 100.0)
    b = RooRealVar("b", "b", 0.3, -100.0, 100.0)
    formula = RooFormulaVar("formula", "0.1 + x*(a + b*x)", [x, a, b])
    binding = RooRealBinding(formula, [x, a, b])
    yvals = [a.getVal(), b.getVal()]
    one = RooRombergIntegrator(binding, RooRombergIntegrator.Trapezoid, 1, 1e-15)
    expected_one = 0.5 * 200.0 * (2 * 0.1 + 2.0 * 0.3 * 10000.0)
    assert one.integral(yvals) == pytest.approx(expected_one, rel=1e-15)
    left = 0.1 + (-100.0) * (0.2 + 0.3 * (-100.0))
    right = 0.1 + 100.0 * (0.2 + 0.3 * 100.0)
    assert one.integral(yvals) == pytest.approx(0.5 * 200.0 * (left + right), rel=1e-15)
    middle = 0.1
    two = RooRombergIntegrator(binding, RooRombergIntegrator.Trapezoid, 2, 1e-15)
    assert two.integral(yvals) == pytest.approx(
        0.25 * 200.0 * (left + right) + 0.5 * 200.0 * middle, rel=1e-15
    )


def test_a_romberg_integral_converges_on_a_polynomial() -> None:
    x = RooRealVar("x", "x", 0.0, -50.0, 50.0)
    a = RooRealVar("a", "a", 0.2, -100.0, 100.0)
    b = RooRealVar("b", "b", 0.3, -100.0, 100.0)
    c = RooRealVar("c", "c", 0.4, -100.0, 100.0)
    d = RooRealVar("d", "d", 0.5, -100.0, 100.0)
    formula = RooFormulaVar("formula", "0.1 + x*(a + x*(b + x*(c + d*x)))", [x, a, b, c, d])
    binding = RooRealBinding(formula, [x])
    integrator = RooRombergIntegrator(binding, RooRombergIntegrator.Trapezoid, 25, 1e-16)
    def indefinite(y: float) -> float:
        return y * (
            0.1
            + y
            * (
                0.2 / 2
                + y * (0.3 / 3 + y * (0.4 / 4 + 0.5 / 5 * y))
            )
        )

    expected = indefinite(50.0) - indefinite(-50.0)
    assert integrator.integral() == pytest.approx(expected, rel=1e-13)


def test_a_midpoint_romberg_integrates_a_smooth_function() -> None:
    x = RooRealVar("x", "x", 0.0, 0.0, 1.0)
    formula = RooFormulaVar("formula", "exp(x)", [x])
    binding = RooRealBinding(formula, [x])
    integrator = RooRombergIntegrator(binding, RooRombergIntegrator.Midpoint, 14, 1e-15)
    assert integrator.integral() == pytest.approx(math.e - 1.0, rel=1e-12)


def test_a_zero_width_range_integrates_to_zero() -> None:
    x = RooRealVar("x", "x", 3.0, 3.0, 3.0)
    formula = RooFormulaVar("formula", "x*x", [x])
    binding = RooRealBinding(formula, [x])
    integrator = RooRombergIntegrator(binding, RooRombergIntegrator.Trapezoid, 4, 1e-8)
    assert integrator.integral() == 0.0


def test_a_manual_range_overrides_the_bindings_limits() -> None:
    x = RooRealVar("x", "x", 0.0, -10.0, 10.0)
    formula = RooFormulaVar("formula", "x*x", [x])
    binding = RooRealBinding(formula, [x])
    integrator = RooRombergIntegrator(binding, 0.0, 2.0)
    assert integrator.integral() == pytest.approx(8.0 / 3.0, rel=1e-5)
