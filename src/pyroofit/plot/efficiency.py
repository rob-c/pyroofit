"""``data.plotOn(frame, Efficiency(cat))``, or ``Asymmetry(cat)``: two states' events, bin by bin.

Two histograms of the frame's variable - the events in the category's state
of index 1, and those in the state of index 0 - give a point per bin at
``n1 / (n1 + n0)``, with ``RooHistError::getBinomialIntervalEff``'s bar: the
exact binomial interval, each end where the binomial probability of the
count or more - or of it or fewer - is that of a normal variable more than
half a sigma out, as ROOT 6.40 finds them (its "one sigma" bar is that
wide); its low edge held at the estimate itself when the interval would not
contain it, as RooHistError holds it, and both ends of the empty bin at
minus and plus one. An asymmetry is the same two histograms' ``(n1 - n2) / (n1 + n2)``, of
the states above nought and below it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyroofit._special import beta_quantile, regularized_beta

from .hist import RooHist, bins_of

__all__ = ["asymmetry_interval", "binomial_interval", "from_asymmetry", "from_efficiency"]


def _at_most(k: int, total: int, p: float) -> float:
    """The binomial probability of ``k`` or fewer of ``total``, for ``0 <= k < total``, at
    probability ``p``."""
    return regularized_beta(1.0 - p, total - k, k + 1)


def _ordered(n: int, m: int, sigmas: float) -> tuple[float, float]:
    """The interval for ``n <= m``: central, or with its low edge at the estimate."""
    beta = math.erf(0.5 * sigmas / math.sqrt(2.0))
    alpha = 0.5 * (1.0 - beta)
    total, eff = n + m, n / (n + m)
    below = _at_most(n - 1, total, eff) if n > 0 else 1.0
    if below > alpha + beta:
        return eff, beta_quantile(1.0 - (below - beta), n + 1, m)
    return beta_quantile(alpha, n, m + 1), beta_quantile(1.0 - alpha, n + 1, m)


def binomial_interval(n: int, m: int, sigmas: float = 1.0) -> tuple[float, float]:
    """``getBinomialIntervalEff(n, m)``: the efficiency's interval for ``n`` of ``n + m``."""
    if n == 0 and m == 0:
        return -1.0, 1.0
    if n > m:
        low, high = _ordered(m, n, sigmas)
        return 1.0 - high, 1.0 - low
    return _ordered(n, m, sigmas)


def asymmetry_interval(n: int, m: int, sigmas: float = 1.0) -> tuple[float, float]:
    """``getBinomialIntervalAsym(n, m)``: the interval of ``(n - m) / (n + m)``.

    It is the same interval of a binomial probability, of the full width asked
    for, until both counts are past a hundred - and then the normal one.
    """
    if n == 0 and m == 0:
        return -1.0, 1.0
    total = n + m
    if n > 100 and m > 100:
        asymmetry, part = (n - m) / total, n / total
        error = math.sqrt(4.0 * n / total * (1 - part) / total)
        return asymmetry - sigmas * error, asymmetry + sigmas * error
    low, high = _ordered(min(n, m), max(n, m), 2.0 * sigmas)
    low, high = 2.0 * low - 1.0, 2.0 * high - 1.0
    return (-high, -low) if n > m else (low, high)


def _weighted_error(n: float, m: float, n_var: float, m_var: float) -> float:
    """The error the sums of squared weights give ``n / (n + m)``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.sqrt(np.float64(n_var * m**2 + m_var * n**2)) / (n + m) ** 2
    return float(error)


def _over(top: float, bottom: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(top) / bottom)


def _counted(edges: Any, rows: Any, x_error: float) -> tuple[Any, ...]:
    """The points' centres and the halves of their bins, and each ``y, low, high`` a column."""
    edges = np.asarray(edges, dtype=np.float64)
    centres, widths = bins_of(edges)
    return centres, 0.5 * widths * x_error, *np.array(rows, dtype=np.float64).T


def _made(name: str, edges: Any, rows: Any, x_error: float, scale: float = 1.0) -> RooHist:
    """A point per bin at ``y``, its bar from ``low`` to ``high``, with no number of events."""
    centres, half, ys, lows, highs = _counted(edges, rows, x_error)
    made = RooHist(name, "", centres, ys * scale, half, half,
                   (ys - lows) * scale, (highs - ys) * scale)  # fmt: skip
    made.entries = -1.0  # "we do not have a meaningful number of entries"
    return made


def from_efficiency(name: str, edges: Any, accepted: Any, rejected: Any,
                    x_error: float = 1.0, variances: Any = None) -> RooHist:  # fmt: skip
    """``RooHist(h1, h2, ..., efficiency=true)``: a point per bin, its efficiency and bar - from
    the ``variances`` of weighted events, if there are any. An empty bin's is not a number."""
    rows = []
    for i, (n, m) in enumerate(zip(accepted, rejected, strict=True)):
        eff = _over(n, n + m)
        if variances is None:
            low, high = binomial_interval(int(n), int(m))
        else:
            error = _weighted_error(n, m, variances[0][i], variances[1][i])
            low, high = eff - error, eff + error
        rows.append((eff, low, high))
    return _made(name, edges, rows, x_error)


def from_asymmetry(name: str, edges: Any, plus: Any, minus: Any, x_error: float = 1.0,
                   variances: Any = None, scale: float = 1.0) -> RooHist:  # fmt: skip
    """``RooHist(h1, h2, ..., efficiency=false)``: a point per bin at ``(n1 - n2) / (n1 + n2)``,
    an empty bin's at nought with a bar over everything it could be."""
    rows = []
    for i, (n, m) in enumerate(zip(plus, minus, strict=True)):
        if variances is None:
            asymmetry = _over(n - m, n + m) if n + m else 0.0
            low, high = asymmetry_interval(int(n), int(m))
        else:
            asymmetry = _over(n - m, n + m)
            error = 2.0 * _weighted_error(n, m, variances[0][i], variances[1][i])
            low, high = asymmetry - error, asymmetry + error
        rows.append((asymmetry, low, high))
    return _made(name, edges, rows, x_error, scale)
