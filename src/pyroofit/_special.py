"""Special statistical functions and distributions for ``pyroofit``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pycppstd.contraction import fmuladd
from pymaths import (
    beta_quantile,
    chisquare_quantile,
    incomplete_gamma,
    incomplete_gamma_c,
    log_gamma,
    prob,
    regularized_beta,
)
from pymaths.rootmath import (
    chisquared_cdf,
    chisquared_pdf,
    gamma_cdf,
    gamma_pdf,
)
from pymaths.shapes import landau_pdf

__all__ = [
    "beta_quantile",
    "chisquare_quantile",
    "chisquared_cdf",
    "chisquared_pdf",
    "gamma_cdf",
    "gamma_pdf",
    "gaussian_cdf",
    "incomplete_gamma",
    "incomplete_gamma_c",
    "landau_cdf",
    "landau_pdf",
    "log_gamma",
    "ndtri",
    "normal_cdf_c",
    "normal_quantile_c",
    "prob",
    "regularized_beta",
]

#: ``sqrt(2 pi)``.
S2PI = 2.50662827463100050242e0
#: ``exp(-2)``: below it, and above one less it, the tails' expansions.
TAIL = 0.13533528323661269189

P0 = (
    -5.99633501014107895267e1,
    9.80010754185999661536e1,
    -5.66762857469070293439e1,
    1.39312609387279679503e1,
    -1.23916583867381258016e0,
)
Q0 = (
    1.95448858338141759834e0,
    4.67627912898881538453e0,
    8.63602421390890590575e1,
    -2.25462687854119370527e2,
    2.00260212380060660359e2,
    -8.20372256168333339912e1,
    1.59056225126211695515e1,
    -1.18331621121330003142e0,
)
P1 = (
    4.05544892305962419923e0,
    3.15251094599893866154e1,
    5.71628192246421288162e1,
    4.40805073893200834700e1,
    1.46849561928858024014e1,
    2.18663306850790267539e0,
    -1.40256079171354495875e-1,
    -3.50424626827848203418e-2,
    -8.57456785154685413611e-4,
)
Q1 = (
    1.57799883256466749731e1,
    4.53907635128879210584e1,
    4.13172038254672030440e1,
    1.50425385692907503408e1,
    2.50464946208309415979e0,
    -1.42182922854787788574e-1,
    -3.80806407691578277194e-2,
    -9.33259480895457427372e-4,
)
P2 = (
    3.23774891776946035970e0,
    6.91522889068984211695e0,
    3.93881025292474443415e0,
    1.33303460815807542389e0,
    2.01485389549179081538e-1,
    1.23716634817820021358e-2,
    3.01581553508235416007e-4,
    2.65806974686737550832e-6,
    6.23974539184983293730e-9,
)
Q2 = (
    6.02427039364742014255e0,
    3.67983563856160859403e0,
    1.37702099489081330271e0,
    2.16236993594496635890e-1,
    1.34204006088543189037e-2,
    3.28014464682127739104e-4,
    2.89247864745380683936e-6,
    6.79019408009981274425e-9,
)

DISLAN = (
    (
        1.0,
        (0.2868328584e0, 0.3564363231e0, 0.1523518695e0, 0.2251304883e-1),
        (1.0, 0.6191136137e0, 0.1720721448e0, 0.2278594771e-1),
    ),
    (
        4.0,
        (0.2868329066e0, 0.3003828436e0, 0.9950951941e-1, 0.8733827185e-2),
        (1.0, 0.4237190502e0, 0.1095631512e0, 0.8693851567e-2),
    ),
)
DISLAN_INVERSE = (
    (
        12.0,
        (0.1000351630e1, 0.4503592498e1, 0.1085883880e2, 0.7536052269e1),
        (1.0, 0.5539969678e1, 0.1933581111e2, 0.2721321508e2),
    ),
    (
        50.0,
        (0.1000006517e1, 0.4909414111e2, 0.8505544753e2, 0.1532153455e3),
        (1.0, 0.5009928881e2, 0.1399819104e3, 0.4200002909e3),
    ),
    (
        300.0,
        (0.1000000983e1, 0.1329868456e3, 0.9162149244e3, -0.9605054274e3),
        (1.0, 0.1339887843e3, 0.1055990413e4, 0.5532224619e3),
    ),
)
DISLAN_LEFT = (
    (0.2514091491e0, -0.6250580444e-1, 0.1458381230e-1, -0.2108817737e-2, 0.7411247290e-3),
    (1.0, -0.5571175625e-2, 0.6225310236e-1, -0.3137378427e-2, 0.1931496439e-2),
)
DISLAN_A1 = (-0.4583333333e0, 0.6675347222e0, -0.1641741416e1)
DISLAN_A2 = (1.0, -0.4227843351e0, -0.2043403138e1)


def _polevl(x: float, coefficients: Sequence[float]) -> float:
    total = coefficients[0]
    for coefficient in coefficients[1:]:
        total = fmuladd(total, x, coefficient)
    return total


def _p1evl(x: float, coefficients: Sequence[float]) -> float:
    total = x + coefficients[0]
    for coefficient in coefficients[1:]:
        total = fmuladd(total, x, coefficient)
    return total


def ndtri(y0: float) -> float:
    """The ``x`` below which a standard normal falls with chance ``y0``."""
    if y0 <= 0.0:
        return -math.inf
    if y0 >= 1.0:
        return math.inf
    upper = y0 > 1.0 - TAIL
    y = 1.0 - y0 if upper else y0
    if y > TAIL:
        y -= 0.5
        y2 = y * y
        return (y + y * (y2 * _polevl(y2, P0) / _p1evl(y2, Q0))) * S2PI
    x = math.sqrt(-2.0 * math.log(y))
    x0 = x - math.log(x) / x
    z = 1.0 / x
    far = x >= 8.0
    x1 = z * _polevl(z, P2 if far else P1) / _p1evl(z, Q2 if far else Q1)
    x = x0 - x1
    return x if upper else -x


#: Cephes's ``MAXLOG``, past which ``exp(-x*x)`` underflows and ``erfc`` is its limit.
MAXLOG = 709.782712893383973096206318587
SQRT2 = 1.41421356237309504880
ERF_P = (
    2.46196981473530512524e-10,
    5.64189564831068821977e-1,
    7.46321056442269912687e0,
    4.86371970985681366614e1,
    1.96520832956077098242e2,
    5.26445194995477358631e2,
    9.34528527171957607540e2,
    1.02755188689515710272e3,
    5.57535335369399327526e2,
)
ERF_Q = (
    1.32281951154744992508e1,
    8.67072140885989742329e1,
    3.54937778887819891062e2,
    9.75708501743205489753e2,
    1.82390916687909736289e3,
    2.24633760818710981792e3,
    1.65666309194161350182e3,
    5.57535340817727675546e2,
)
ERF_R = (
    5.64189583547755073984e-1,
    1.27536670759978104416e0,
    5.01905042251180477414e0,
    6.16021097993053585195e0,
    7.40974269950448939160e0,
    2.97886665372100240670e0,
)
ERF_S = (
    2.26052863220117276590e0,
    9.39603524938001434673e0,
    1.20489539808096656605e1,
    1.70814450747565897222e1,
    9.60896809063285878198e0,
    3.36907645100081516050e0,
)
ERF_T = (
    9.60497373987051638749e0,
    9.00260197203842689217e1,
    2.23200534594684319226e3,
    7.00332514112805075473e3,
    5.55923013010394962768e4,
)
ERF_U = (
    3.35617141647503099647e1,
    5.21357949780152679795e2,
    4.59432382970980127987e3,
    2.26290000613890934246e4,
    4.92673942608635921086e4,
)


def erfc(a: float) -> float:
    """``ROOT::Math::erfc`` (Cephes)."""
    x = abs(a)
    if x < 1.0:
        return 1.0 - erf(a)
    z = -a * a
    if z < -MAXLOG:
        return 2.0 if a < 0 else 0.0
    z = math.exp(z)
    if x < 8.0:
        y = (z * _polevl(x, ERF_P)) / _p1evl(x, ERF_Q)
    else:
        y = (z * _polevl(x, ERF_R)) / _p1evl(x, ERF_S)
    return 2.0 - y if a < 0 else y


def erf(x: float) -> float:
    """``ROOT::Math::erf`` (Cephes)."""
    if abs(x) > 1.0:
        return 1.0 - erfc(x)
    z = x * x
    return x * _polevl(z, ERF_T) / _p1evl(z, ERF_U)


def gaussian_cdf(x: float, sigma: float = 1.0, x0: float = 0.0) -> float:
    """``ROOT::Math::normal_cdf`` (Cephes)."""
    z = (x - x0) / (sigma * SQRT2)
    if z < -1.0:
        return 0.5 * erfc(-z)
    return 0.5 * (1.0 + erf(z))


def normal_quantile_c(z: float, sigma: float = 1.0) -> float:
    return -sigma * ndtri(z)


def normal_cdf_c(x: float, sigma: float = 1.0, x0: float = 0.0) -> float:
    z = (x - x0) / (sigma * SQRT2)
    return 0.5 * erfc(z) if z > 1.0 else 0.5 * (1.0 - erf(z))


def _nested(coefficients: Sequence[float], v: float) -> float:
    total = coefficients[-1]
    for c in reversed(coefficients[:-1]):
        total = c + total * v
    return total


def _far_left(v: float) -> float:
    u = math.exp(v + 1)
    series = 1 + (DISLAN_A1[0] + (DISLAN_A1[1] + DISLAN_A1[2] * u) * u) * u
    return 0.3989422803 * math.exp(-1.0 / u) * math.sqrt(u) * series


def _left(v: float) -> float:
    u = math.exp(-v - 1)
    return (math.exp(-u) / math.sqrt(u)) * (_nested(DISLAN_LEFT[0], v) / _nested(DISLAN_LEFT[1], v))


def _far_right(v: float) -> float:
    u = 1.0 / (v - v * math.log(v) / (v + 1))
    return 1 - (DISLAN_A2[0] + (DISLAN_A2[1] + DISLAN_A2[2] * u) * u) * u


def _dislan_tails(v: float) -> float | None:
    if v < -5.5:
        return _far_left(v)
    if v < -1:
        return _left(v)
    return _far_right(v) if v >= 300 else None


def landau_cdf(x: float, xi: float = 1.0, x0: float = 0.0) -> float:
    """``ROOT::Math::landau_cdf``: CERNLIB's ``DISLAN``, region by region."""
    v = (x - x0) / xi
    tail = _dislan_tails(v)
    if tail is not None:
        return tail
    for end, top, bottom in DISLAN:
        if v < end:
            return _nested(top, v) / _nested(bottom, v)
    u = 1.0 / v
    for end, top, bottom in DISLAN_INVERSE[:-1]:
        if v < end:
            return _nested(top, u) / _nested(bottom, u)
    _end, top, bottom = DISLAN_INVERSE[-1]
    return _nested(top, u) / _nested(bottom, u)
