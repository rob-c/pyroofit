"""``RooFitResult``'s setters build a reference result by hand, as ``testRooMinimizer`` does."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from pyroofit.collections import RooArgList
from pyroofit.fitting.result import RooFitResult
from pyroofit.matrix import TMatrixDSym
from pyroofit.variables import RooRealVar


def test_parameter_setters_keep_their_own_copies_in_the_results_order() -> None:
    frac, sigma = RooRealVar("frac", "", 0.5), RooRealVar("sigma", "", 3.0)
    sigma.setError(0.1)
    made = RooFitResult("r", "")
    made.setInitParList([sigma, frac])
    made.setConstParList(frac)
    made.setFinalParList(RooArgList([frac, sigma]))
    assert made.floatParsInit().names() == ["sigma", "frac"]
    assert made.constPars().names() == ["frac"]
    assert made.floatParsFinal().names() == ["frac", "sigma"]
    sigma.setVal(9.0)
    assert made.floatParsFinal()[1].getVal() == 3.0


def test_set_min_nll_changes_only_the_minimum() -> None:
    made = RooFitResult("r", "")
    made.setMinNLL(2690.25)
    assert made.minNll() == 2690.25


def test_fill_corr_matrix_installs_all_three_matrices() -> None:
    made = RooFitResult("r", "")
    made.setFinalParList([RooRealVar("x", "", 1.0), RooRealVar("y", "", 2.0)])
    corrs = np.array([[1.0, 0.8], [0.8, 1.0]])
    covs = np.array([[0.04, 0.016], [0.016, 0.09]])
    made.fillCorrMatrix([0.7, 0.6], TMatrixDSym(2, corrs), TMatrixDSym(2, covs))
    assert np.array_equal(made.correlations(), corrs)
    assert np.array_equal(made.global_correlations(), np.array([0.7, 0.6]))
    assert np.array_equal(made.covarianceMatrix().values, covs)
    assert made.correlation("x", "y") == 0.8
    assert made.globalCorr("y") == 0.6


def test_a_refilled_result_drops_a_previous_correlation_override() -> None:
    made = RooFitResult("r", "")
    made.fillCorrMatrix([0.7], TMatrixDSym(1, [[1.0]]), TMatrixDSym(1, [[0.04]]))
    minimizer = SimpleNamespace(
        status=0,
        invalid=0,
        history=[],
        minuit=SimpleNamespace(
            fval=1.5,
            fmin=SimpleNamespace(
                edm=0.25,
                has_accurate_covar=True,
                has_made_posdef_covar=False,
                has_posdef_covar=False,
                has_covariance=True,
            ),
            covariance=None,
        ),
        params=[],
        all_params=[],
        categories=[],
        init_params=[],
        external_covariance=None,
        offset=lambda: 0.0,
    )
    made.fill(minimizer)
    assert made.minNll() == 1.5
    assert made.global_correlations().shape == (0,)
    assert made.correlations().shape == (0, 0)
