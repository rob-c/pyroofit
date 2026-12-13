"""The binned likelihood RooFit computes for a HistFactory channel: Poisson counts, bin by bin.

A ``RooRealSumPdf`` with the ``BinnedLikelihood`` attribute - alone, or the
factor of a product that the rest of constrains - is not normalised in a
likelihood: with its bin-width functions switched off its value at a bin's
centre is the bin's expected count ``mu``, and the likelihood of the bin's
``n`` events is ``mu - n log(mu) + log(n!)``, Kahan-summed as
``RooNLLVarNew::doEvalBinnedL`` sums it, with no extended term of its own.
Its empty bins count too.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from pyroofit._random import libm
from pyroofit._special import log_gamma

from .kahan import Kahan

__all__ = ["binned_part", "binned_terms"]


def binned_part(pdf: Any) -> Any:
    """``RooHelpers::getBinnedL``: the binned sum a channel's likelihood counts, or ``None``."""
    if pdf.getAttribute("BinnedLikelihood") and pdf.InheritsFrom("RooRealSumPdf"):
        return pdf
    if pdf.InheritsFrom("RooProdPdf"):
        for part in pdf.pdfList():
            if part.getAttribute("BinnedLikelihood") and part.InheritsFrom("RooRealSumPdf"):
                return part
            if part.getAttribute("MAIN_MEASUREMENT"):
                return None
    return None


def _poisson(expected: float, count: float, offset: bool) -> float:
    """``MathFuncs::nll``: a bin's ``-log(Poisson)`` - less, with ``Offset("bin")``, what it is
    for an expectation of exactly ``count``, which for an empty bin ROOT works out as NaN."""
    if abs(expected) < 1e-10 and abs(count) < 1e-10:
        return 0.0
    if not offset:
        return fmuladd(-count, float(libm.log(expected)), expected) + log_gamma(count + 1.0)
    if count == 0:
        return math.nan
    ratio = float(libm.log(expected)) - float(libm.log(count))
    return fmuladd(-count, ratio, expected - count)


def binned_terms(
    binned: Any, columns: dict[str, Any], weights: Any, offset: bool = False
) -> tuple[Kahan, float, list[tuple[int, float]]]:
    """The bins' Poisson terms and their events: the sum, the events, and the bins - with their
    events - that had events but no expectation, which RooFit leaves out of the sum and logs as
    an evaluation error."""
    from ..pdfs.histfactory import binned_likelihood

    with binned_likelihood():
        mu = np.broadcast_to(np.asarray(binned.compute(dict(columns)), dtype=np.float64),
                             weights.shape)  # fmt: skip
    total, events = Kahan(), Kahan()
    bad: list[tuple[int, float]] = []
    for index, (m, n) in enumerate(zip(mu.tolist(), weights.tolist(), strict=False)):
        if m <= 0 and n > 0:
            bad.append((index, n))
            continue
        total.add(_poisson(m, n, offset))  # Poisson(0|0) is nothing, added all the same
        events.add(n)
    return total, events.total, bad
