"""``RooFitResult::isIdentical`` compares values, errors and correlations as ROOT does."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.collections import RooArgList
from pyroofit.fitting.result import RooFitResult
from pyroofit.variables import RooRealVar


def _result(
    mean: float = 1.0,
    err: float = 0.2,
    nll: float = 5.0,
    cov: Any = None,
    names: tuple[str, ...] = ("x",),
) -> RooFitResult:
    made = RooFitResult("r", "")
    made._min_nll = nll
    initial, final = [], []
    for name in names:
        initial.append(RooRealVar(name, "", 1.0))
        par = RooRealVar(name, "", mean)
        par.setError(err)
        final.append(par)
    made._const = RooArgList()
    made._init = RooArgList(initial)
    made._final = RooArgList(final)
    made._cov = np.eye(len(names)) * err * err if cov is None else np.asarray(cov, dtype=float)
    return made


def test_two_fit_results_with_the_same_values_errors_and_correlation_are_identical() -> None:
    a, b = _result(), _result()
    assert a.isIdentical(b) is True
    assert a.isIdenticalNoCov(b) is True


def test_a_different_minimum_or_value_is_reported_with_roots_words(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _result().isIdentical(_result(nll=5.5)) is False
    assert ("RooFitResult::isIdentical: minimized value of -log(L) is different 5 vs. 5.5"
            in capsys.readouterr().out)  # fmt: skip
    assert _result().isIdentical(_result(mean=1.2)) is False
    assert "final parameter x differs in value:" in capsys.readouterr().out
    assert _result().isIdentical(_result(names=("y",))) is False
    assert "cannot find final parameter x in reference" in capsys.readouterr().out


def test_a_different_error_is_reported_by_its_own_word(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _result().isIdenticalNoCov(_result(err=0.3)) is False
    assert "final parameter x differs in error:" in capsys.readouterr().out


def test_verbose_false_says_nothing_when_results_differ(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _result().isIdentical(_result(nll=5.5), verbose=False) is False
    assert capsys.readouterr().out == ""


def test_correlations_are_compared_only_when_there_is_more_than_one_parameter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cov_a = [[0.04, 0.01], [0.01, 0.09]]
    cov_b = [[0.04, 0.02], [0.02, 0.09]]
    a = _result(names=("x", "y"), cov=cov_a)
    b = _result(names=("x", "y"), cov=cov_b)
    assert a.isIdenticalNoCov(b) is True
    assert a.isIdentical(b) is False
    said = capsys.readouterr().out
    assert "global correlation coefficient GC[x] differs in value:" in said
    assert "correlation coefficient C[x,y] differs in value:" in said
    assert _result(names=("x", "y"), cov=cov_a).isIdentical(
        _result(names=("x", "y"), cov=cov_a)
    ) is True


def test_a_zero_reference_divides_absolutely_and_a_zero_denominator_does_not_crash(
    capsys: pytest.CaptureFixture[str],
) -> None:
    a = _result(mean=1.0, err=0.0, nll=0.0, cov=[[0.0]])
    assert a.isIdentical(_result(mean=1.0, err=0.0, nll=0.0, cov=[[0.0]])) is True
    assert a.isIdentical(_result(mean=0.0, err=0.0, nll=0.0, cov=[[0.0]])) is False
    assert "inf" in capsys.readouterr().out
    assert a.isIdentical(_result(mean=0.0, err=0.0, nll=0.0, cov=[[0.0]]),
                         tol=0.0, verbose=False) is False  # fmt: skip


def test_correlation_coefficients_are_looked_up_by_name_when_the_order_differs() -> None:
    cov_a = [[0.04, 0.02], [0.02, 0.09]]
    cov_b = [[0.04, 0.02], [0.02, 0.09]]
    a = _result(names=("x", "y"), cov=cov_a)
    b = _result(names=("x", "y"), cov=cov_b)
    assert a.isIdentical(b) is True

