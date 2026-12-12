"""``AsymptoticError(true)``: errors of a fit to weighted events that hold for many of them.

The covariance is ``V D V`` - ``V`` the weighted likelihood's, ``D`` the sum over
the events of their squared weights times the products of ``log p``'s derivatives
by the parameters (C. Langenbruch, https://arxiv.org/abs/1911.01303) - with RooFit's
derivatives: Richardson's, in steps of a ten-thousandth of each parameter's error.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyroofit._random import libm

from ..derivative import Differences
from ..messages import INFO, WARNING, log

__all__ = ["corrected"]

#: The step of the derivatives, as a fraction of a parameter's error.
STEP = 1.0e-4


def corrected(pdf: Any, minimizer: Any, data: Any) -> int:
    """``calcAsymptoticCorrectedCovariance``: given to the minimiser; the quality is HESSE's."""
    if data.InheritsFrom("RooDataHist"):
        log(pdf, WARNING, "InputArguments", f"RooAbsPdf::fitTo({pdf.GetName()}) WARNING: "
            "Asymptotic error correction is requested for a binned data set. This method is not "
            "designed to handle binned data. A standard chi2 fit will likely be more "
            "suitable.")  # fmt: skip
    found = minimizer.save()
    log(pdf, INFO, "Fitting", f"RooAbsPdf::fitTo({pdf.GetName()}) Calculating covariance matrix "
        "according to the asymptotically correct approach. If you find this method useful "
        "please consider citing https://arxiv.org/abs/1911.01303.")  # fmt: skip
    slopes = _slopes(pdf, minimizer.params, data)
    spread = (slopes * np.asarray(data.weights_squared())) @ slopes.T
    minimizer.applyCovarianceMatrix(found._cov @ spread @ found._cov.T)
    return int(found.covQual())


def _slopes(pdf: Any, params: list[Any], data: Any) -> Any:
    """``d log p / d parameter`` of each event, a parameter a row - with that of the number of
    events expected, if the density expects any."""
    observables = pdf.getObservables(data)
    names = frozenset(one.GetName() for one in observables)
    pdf.getVal(observables)  # which announces the integral it is normalised by
    columns = {name: data.column(name) for name in names}
    extended = pdf.expectedEvents(observables) != 0.0
    rows = []
    for par in params:
        step = STEP * par.getError()
        name, at = par.GetName(), float(par.getVal())
        differences = Differences(par, step)

        def logarithm(by: float, name: str = name, at: float = at) -> Any:
            return libm.log(np.asarray(pdf.value({**columns, name: at + by}, names)))

        row = np.broadcast_to(differences.first(logarithm, at), data.numEntries())
        rows.append(row + (_expected_slope(pdf, par, step, names) if extended else 0.0))
    return np.array(rows)


def _expected_slope(pdf: Any, par: Any, step: float, names: frozenset[str]) -> float:
    """The central difference of the logarithm of the number of events expected."""
    at = par.getVal()
    found = []
    for value in (at + step, at - step):
        par.setVal(value)
        found.append(float(libm.log(pdf.expected(names))))
    par.setVal(at)
    return (found[0] - found[1]) / (2.0 * step)
