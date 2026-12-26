"""The linear error propagation of a fit result into a real value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.collections import RooArgList
from pyroofit.fitting.result import RooFitResult
from pyroofit.functions import RooAddition
from pyroofit.variables import RooRealVar


def _result(names: tuple[str, ...], cov: Any) -> RooFitResult:
    made = RooFitResult("result", "")
    initial, final = [], []
    for name in names:
        initial.append(RooRealVar(name, name, 1.0))
        par = RooRealVar(name, name, 1.0)
        par.setError(float(np.sqrt(np.asarray(cov)[names.index(name), names.index(name)])))
        final.append(par)
    made._const = RooArgList()
    made._init = RooArgList(initial)
    made._final = RooArgList(final)
    made._cov = np.asarray(cov, dtype=float)
    return made


def test_a_variable_in_the_fit_returns_the_fits_own_error() -> None:
    x = RooRealVar("x", "x", 1.0, 0.0, 2.0)
    result = _result(("x",), [[0.04]])
    assert x.getPropagatedError(result) == 0.2


def test_a_variable_outside_the_fit_propagates_no_error() -> None:
    y = RooRealVar("y", "y", 1.0, 0.0, 2.0)
    y.setError(0.5)
    assert y.getPropagatedError(_result(("x",), [[0.04]])) == 0.0


def test_a_sum_propagates_both_parameters_with_the_covariance() -> None:
    x = RooRealVar("x", "x", 1.0, 0.0, 2.0)
    y = RooRealVar("y", "y", 1.0, 0.0, 2.0)
    total = RooAddition("total", "total", [x, y])
    cov = [[0.04, 0.012], [0.012, 0.09]]
    assert total.getPropagatedError(_result(("x", "y"), cov)) == pytest.approx(np.sqrt(0.154))


def test_a_parameter_that_moved_away_from_the_fit_result_is_refused() -> None:
    x = RooRealVar("x", "x", 0.5, 0.0, 2.0)
    total = RooAddition("total", "total", [x])
    with pytest.raises(RuntimeError, match="same values as in the fit result"):
        total.getPropagatedError(_result(("x",), [[0.04]]))
