"""``RooBatchCompute``'s formulas for the standard shapes: what a likelihood has at its events.

Each is the kernel of its name in ROOT's ``ComputeFunctions.cxx``, operation for operation:
VDT's ``fast_exp`` and ``fast_log`` in place of the C library's, the logarithm of a power
summed where ``evaluate()`` takes the power, and a product added in one expression rounded
once where ROOT's compiler fuses the two. A fit follows the last digit of these, and a value
asked for alone is ``evaluate()``'s, which the densities keep for themselves.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from pyroofit._random import libm

from .kernels import fast_exp, fast_log

__all__ = ["argus", "bifur_gauss", "cb_shape", "chi_square", "landau", "lognormal", "poisson",
           "polynomial"]  # fmt: skip

#: ``sqrt(2 pi)`` and ``ln 2``, as the kernels spell them.
ROOT_OF_2PI = 2.506628274631000502415765284811
LN2 = 0.693147180559945309417232121458


def argus(m: Any, m0: Any, c: Any, p: Any) -> Any:
    """``computeArgusBG``: the power of ``u`` as an exponent beside the exponential's."""
    t = m / m0
    u = fmuladd(-t, t, 1.0)
    with np.errstate(all="ignore"):
        found = m * fast_exp(fmuladd(c, u, p * fast_log(u)))
    return np.where(m >= m0, 0.0, found)


def bifur_gauss(x: Any, mean: Any, left: Any, right: Any) -> Any:
    """``computeBifurGauss``: the distance in units of its own side's width, then squared."""
    arg = x - mean
    arg = np.where(arg < 0, arg / left, arg / right)
    return fast_exp(-0.5 * arg * arg)


def cb_shape(m: Any, m0: Any, sigma: Any, alpha: Any, n: Any) -> Any:
    """``computeCBShape``: core and tail as one exponent."""
    t = (m - m0) / sigma
    core = (alpha > 0) & (t >= -alpha) | (alpha < 0) & (-t >= alpha)
    with np.errstate(all="ignore"):
        tail = n * fast_log(n / fmuladd(-alpha, t, fmuladd(-alpha, alpha, n)))
        tail = fmuladd(-(0.5 * alpha), alpha, tail)
    return fast_exp(np.where(core, -0.5 * t * t, tail))


def chi_square(x: Any, ndof: float) -> Any:
    """``computeChiSquare``, its normalisation the gamma function's and the powers' logarithm."""
    values = np.asarray(x, dtype=np.float64)
    arg = fmuladd(-ndof, LN2, fmuladd(ndof - 2, fast_log(x), -values))
    return (1.0 / math.gamma(ndof / 2.0)) * fast_exp(0.5 * arg)


def lognormal(x: Any, m0: Any, k: Any, standard: bool) -> Any:
    """``computeLognormal``, and ``computeLognormalStandard`` of the logarithms themselves."""
    distance = fast_log(x) - m0 if standard else fast_log(x / m0)
    width = np.abs(k if standard else fast_log(k))
    arg = distance / width
    arg = arg * (-0.5 * arg)
    return fast_exp(arg) / (x * width * ROOT_OF_2PI)


def polynomial(coefs: list[Any], lowest: int, x: Any, pdf_mode: bool) -> Any:
    """``computePolynomial``: Horner's rule down to the constant, the orders below the lowest
    being terms of nought - but for a density's constant, which is one."""
    below = [1.0 if pdf_mode else 0.0, *[0.0] * (lowest - 1)] if lowest else []
    total, *rest = reversed([*below, *coefs])
    for coefficient in rest:
        total = fmuladd(x, total, coefficient)
    return total


def poisson(k: Any, mean: Any) -> Any:
    """``computePoisson`` of a count already rounded, or meant not to be."""
    with np.errstate(all="ignore"):
        log_p = fmuladd(k, fast_log(mean), -np.asarray(mean)) - libm.lgamma(k + 1.0)
        return np.where(k == 0, 1 / fast_exp(mean), fast_exp(log_p))


#: ``computeLandau``'s rational functions, each a numerator and a denominator from the constant
#: up: those of ``x`` itself between -5.5 and 5, and those of ``1/x`` from 5 to 300.
_OF_X = (
    ((0.4259894875, -0.1249762550, 0.03984243700, -0.006298287635, 0.001511162253),
     (1.0, -0.3388260629, 0.09594393323, -0.01608042283, 0.003778942063)),
    ((0.1788541609, 0.1173957403, 0.01488850518, -0.001394989411, 0.0001283617211),
     (1.0, 0.7428795082, 0.3153932961, 0.06694219548, 0.008790609714)),
    ((0.1788544503, 0.09359161662, 0.006325387654, 0.00006611667319, -0.000002031049101),
     (1.0, 0.6097809921, 0.2560616665, 0.04746722384, 0.006957301675)),
)  # fmt: skip
_OF_INVERSE = (
    ((0.9874054407, 118.6723273, 849.2794360, -743.7792444, 427.0262186),
     (1.0, 106.8615961, 337.6496214, 2016.712389, 1597.063511)),
    ((1.003675074, 167.5702434, 4789.711289, 21217.86767, -22324.94910),
     (1.0, 156.9424537, 3745.310488, 9834.698876, 66924.28357)),
    ((1.000827619, 664.9143136, 62972.92665, 475554.6998, -5743609.109),
     (1.0, 651.4101098, 56974.73333, 165917.4725, -2815759.939)),
)  # fmt: skip


def _series(coefficients: tuple[float, ...], x: Any) -> Any:
    """The polynomial by Horner's rule, each step one fused multiply-add where they are."""
    total: Any = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        total = fmuladd(total, x, coefficient)
    return total


def _lowest(x: Any) -> Any:
    u = fast_exp(x + 1.0)
    series = _series((1.0, 0.04166666667, -0.01996527778, 0.02709538966), u)
    return 0.3989422803 * fast_exp(fmuladd(-0.5, x + 1, -1 / u)) * series


def _low(x: Any) -> Any:
    top, bottom = _OF_X[0]
    factor = fast_exp(fmuladd(-0.5, x + 1, -fast_exp(-x - 1)))
    return factor * _series(top, x) / _series(bottom, x)


def _middle(which: int) -> Callable[[Any], Any]:
    top, bottom = _OF_X[which]
    return lambda x: _series(top, x) / _series(bottom, x)


def _high(which: int) -> Callable[[Any], Any]:
    top, bottom = _OF_INVERSE[which]

    def of(x: Any) -> Any:
        u = 1 / x
        return u * u * _series(top, u) / _series(bottom, u)

    return of


def _highest(x: Any) -> Any:
    u = 1 / (x - x * fast_log(x) / (x + 1))
    return u * u * _series((1.0, -1.845568670, -4.284640743), u)


#: Where each of ``computeLandau``'s cases ends, and the case.
_CASES: tuple[tuple[float, Callable[[Any], Any]], ...] = (
    (-5.5, _lowest), (-1.0, _low), (1.0, _middle(1)), (5.0, _middle(2)), (12.0, _high(0)),
    (50.0, _high(1)), (300.0, _high(2)), (math.inf, _highest),
)  # fmt: skip


def landau(x: Any, mean: Any, sigma: Any) -> Any:
    """``computeLandau``: CERNLIB's eight ranges, nothing for a width that is not positive."""
    width = np.asarray(sigma, dtype=np.float64)
    with np.errstate(all="ignore"):
        v = np.atleast_1d(np.asarray((x - mean) / width, dtype=np.float64))
        found = np.full_like(v, np.nan)
        low = -math.inf
        for high, case in _CASES:
            inside = (v >= low) & (v < high)
            if inside.any():  # a fit's events are in two or three of them
                found[inside] = case(v[inside])
            low = high
        found = np.where(width <= 0, 0.0, found.reshape(np.shape((x - mean) / width)))
    return found
