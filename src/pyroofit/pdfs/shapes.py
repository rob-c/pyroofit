"""The rest of RooFit's standard shapes: ARGUS, Crystal Ball, Breit-Wigner, Landau and friends.

Each value is computed as RooFit's batch kernel computes it
(``RooBatchCompute``'s ``compute*`` functions), because that is what a
fit evaluates in ROOT, and each integral in closed form is RooFit's own.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from pyroofit._random import libm
from pyroofit._special import landau_cdf, landau_pdf

from .. import batchforms, kernels
from .. import mathsfuncs as mf
from ..mathsfuncs import Array
from ..messages import ERROR, log
from ..pdf import RooAbsPdf, check_range
from ..printing import g
from ..real import Context, RooAbsReal
from .basic import ref

__all__ = [
    "RooArgusBG",
    "RooBifurGauss",
    "RooBreitWigner",
    "RooBukinPdf",
    "RooCBShape",
    "RooDstD0BG",
    "RooJohnson",
    "RooLandau",
    "RooLegendre",
    "RooLognormal",
    "RooNovosibirsk",
    "RooPoisson",
    "RooVoigtian",
]

#: ``sqrt(2)`` as ROOT's sources spell it.
_SQRT2 = 1.4142135623730951


class _Shape(RooAbsPdf):
    """A density of named inputs, declared in the order ROOT's class declares its proxies."""

    #: The inputs' names, in order.
    inputs: tuple[str, ...] = ()

    def __init__(self, name: Any, title: Any, *args: Any) -> None:
        super().__init__(name, title)
        for key, arg in zip(self.inputs, args, strict=False):
            setattr(self, key, self._proxy(key, ref(arg)))

    def __getattr__(self, key: str) -> Any:
        """Only for what is not there - the inputs are set by name - so, always a refusal."""
        raise AttributeError(f"{type(self).__name__} has no input or member called {key!r}.")

    def v(self, key: str, ctx: Context) -> Any:
        return getattr(self, key).compute(ctx)

    def over(self, key: str, names: frozenset[str]) -> frozenset[str]:
        arg = getattr(self, key)
        return (
            frozenset([arg.GetName()])
            if arg.isFundamental() and arg.GetName() in names
            else frozenset()
        )


class RooArgusBG(_Shape):
    """``m (1 - (m/m0)^2)^p exp(c (1 - (m/m0)^2))`` below ``m0``: the ARGUS background."""

    inputs = ("m", "m0", "c", "p")

    def __init__(self, name: Any, title: Any, m: Any, m0: Any, c: Any, p: Any = 0.5) -> None:
        super().__init__(name, title, m, m0, c, p)

    def compute(self, ctx: Context) -> Any:
        m, m0, c, p = (self.v(k, ctx) for k in self.inputs)
        if kernels.active():
            return batchforms.argus(m, m0, c, p)
        t = m / m0
        u = fmuladd(-t, t, 1.0)
        with np.errstate(all="ignore"):
            found = m * libm.power(u, p) * libm.exp(c * u)
        return np.where(t >= 1, 0.0, found)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return (
            self.over("m", names) if self.p.isConstant() and self.p.getVal() == 0.5 else frozenset()
        )

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        m0, c = self.v("m0", ctx), self.v("c", ctx)
        low, high = min(self.m.getMin(rng), m0), min(self.m.getMax(rng), m0)
        f1, f2 = 1.0 - (low / m0) ** 2, 1.0 - (high / m0) ** 2
        return _argus_part(m0, c, f2) - _argus_part(m0, c, f1)


def _argus_negative(c: float, f: float) -> Any:
    """The primitive's bracket for a falling exponential, ``c < 0``: with the error function."""
    root = math.sqrt(-c * f)
    return math.exp(c * f) * math.sqrt(f) / c + 0.5 / (-c) ** 1.5 * math.sqrt(math.pi) * math.erf(
        root
    )


def _argus_part(m0: float, c: float, f: float) -> Any:
    if c < 0:
        return -0.5 * m0 * m0 * _argus_negative(c, f)
    if c == 0:
        return -m0 * m0 / 3.0 * f * math.sqrt(f)
    dawson = _dawson(math.sqrt(c * f))
    return 0.5 * m0 * m0 * math.exp(c * f) / (c * math.sqrt(c)) * (dawson - math.sqrt(c * f))


def _dawson(x: float) -> float:
    """Dawson's function, ``exp(-x^2) * integral_0^x exp(t^2) dt``: ``sqrt(pi)/2 Im w(x)``."""
    ts = np.linspace(0.0, x, 2001)
    if not x:
        return 0.0
    values = libm.exp(ts * ts - x * x)
    return float((np.diff(ts) * (values[1:] + values[:-1]) / 2.0).sum(axis=-1))


class RooCBShape(_Shape):
    """``RooCBShape``: the Crystal Ball, a Gaussian with a power-law tail."""

    inputs = ("m", "m0", "sigma", "alpha", "n")

    def __init__(self, name: Any, title: Any, *args: Any) -> None:
        super().__init__(name, title, *args)
        check_range(self, [self.sigma], 0.0)
        check_range(self, [self.n], 0.0)

    def compute(self, ctx: Context) -> Any:
        formula = batchforms.cb_shape if kernels.active() else mf.cb_shape
        return formula(*(self.v(k, ctx) for k in self.inputs))

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.over("m", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        values = [float(np.asarray(self.v(k, ctx))) for k in self.inputs[1:]]
        return mf.cb_shape_integral(self.m.getMin(rng), self.m.getMax(rng), *values)


class RooBifurGauss(_Shape):
    """A Gaussian of one width left of the mean and another right of it."""

    inputs = ("x", "mean", "sigmaL", "sigmaR")

    def compute(self, ctx: Context) -> Any:
        x, mean, left, right = (self.v(k, ctx) for k in self.inputs)
        if kernels.active():
            return batchforms.bifur_gauss(x, mean, left, right)
        arg, width = x - mean, np.where(x < mean, left, right)
        return libm.exp(-0.5 * arg * arg / (width * width))

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.over("x", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        mean, left, right = (float(np.asarray(self.v(k, ctx))) for k in self.inputs[1:])
        return mf.bifurgauss_integral(self.x.getMin(rng), self.x.getMax(rng), mean, left, right)


class RooBreitWigner(_Shape):
    """The non-relativistic Breit-Wigner: ``1 / ((x-mean)^2 + width^2/4)``."""

    inputs = ("x", "mean", "width")

    def compute(self, ctx: Context) -> Any:
        x, mean, width = (self.v(k, ctx) for k in self.inputs)
        arg = x - mean
        return 1 / fmuladd(arg, arg, 0.25 * width * width)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.over("x", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        mean, width = self.v("mean", ctx), self.v("width", ctx)
        c = 2.0 / width
        return c * (
            libm.atan(c * (self.x.getMax(rng) - mean)) - libm.atan(c * (self.x.getMin(rng) - mean))
        )


class RooLandau(_Shape):
    """The Landau distribution, ``landau_pdf((x-mean)/sigma)``."""

    inputs = ("x", "mean", "sigma")

    def __init__(self, name: Any, title: Any, *args: Any) -> None:
        super().__init__(name, title, *args)
        check_range(self, [self.sigma], 0.0)

    def compute(self, ctx: Context) -> Any:
        x, mean, sigma = (self.v(k, ctx) for k in self.inputs)
        if kernels.active():
            return batchforms.landau(x, mean, sigma)
        return np.where(np.asarray(sigma) <= 0, 0.0, landau_pdf((x - mean) / sigma))

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.over("x", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        mean, sigma = (
            float(np.asarray(self.v("mean", ctx))),
            float(np.asarray(self.v("sigma", ctx))),
        )
        high = landau_cdf(self.x.getMax(rng), sigma, mean)
        return sigma * (high - landau_cdf(self.x.getMin(rng), sigma, mean))

    def generator_code(self, names: frozenset[str]) -> int:
        return 1 if names == self.over("x", names) and names else 0

    def generate_event(self, code: int, rng: Any) -> dict[str, float]:
        low, high = self.x.getMin(), self.x.getMax()
        while True:
            value = rng.Landau(self.mean.getVal(), self.sigma.getVal())
            if low < value < high:
                return {self.x.GetName(): value}


def _log_or_neginf(value: Any) -> Any:
    """``log(value)`` of a bound, or minus infinity where the bound reaches no positive number."""
    values = np.asarray(value, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(values)
    return np.where(values > 0, logs, -np.inf)


class RooLognormal(_Shape):
    """The log-normal distribution of median ``m0`` and shape ``k`` - or, in the standard
    parametrisation, of their logarithms: the mean and width of the normal ``log(x)`` is."""

    inputs = ("x", "m0", "k")

    def __init__(self, name: Any, title: Any, x: Any, m0: Any, k: Any,
                 useStandardParametrization: bool = False) -> None:  # fmt: skip
        super().__init__(name, title, x, m0, k)
        self._standard = bool(useStandardParametrization)
        check_range(self, [self.x, self.m0, self.k], 0.0)
        self._check_width()

    def _check_width(self) -> None:
        """A word about a width that can be zero, for there is no density at that."""
        unsafe = 0 if self._standard else 1
        k = self.k
        if k.InheritsFrom("RooAbsRealLValue") and k.getMin() <= unsafe <= k.getMax():
            log(self, ERROR, "InputArguments", f"The parameter '{k.GetName()}' with range "
                f"[{g(k.getMin())}, {g(k.getMax())}] of the {self.ClassName()} '{self.GetName()}' "
                f"can reach the unsafe value {unsafe} . Advise to limit its range.")  # fmt: skip

    def useStandardParametrization(self) -> bool:
        return self._standard

    def compute(self, ctx: Context) -> Any:
        """``computeLognormal`` in a likelihood, ``lognormal_pdf`` of the logarithms elsewhere."""
        x, m0, k = (self.v(key, ctx) for key in self.inputs)
        if kernels.active():
            return batchforms.lognormal(x, m0, k, self._standard)
        width = np.abs(k if self._standard else libm.log(k))
        with np.errstate(all="ignore"):
            arg = (libm.log(x) - (m0 if self._standard else libm.log(m0))) / width
            found = 1.0 / (x * width * math.sqrt(2 * math.pi)) * libm.exp(-(arg * arg) / 2)
        return np.where(np.asarray(x) <= 0, 0.0, found)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.over("x", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        m0, k = self.v("m0", ctx), self.v("k", ctx)
        high, low = self.x.getMax(rng), self.x.getMin(rng)
        root2 = math.sqrt(2.0)
        if self._standard:
            width = np.abs(k) * root2
            ends = [_log_or_neginf(one) - m0 for one in (high, low)]
            return 0.5 * (mf.erf(ends[0] / width) - mf.erf(ends[1] / width))
        lnk = np.abs(np.log(k)) * root2
        return 0.5 * (
            mf.erf(np.log(high / m0) / lnk) - mf.erf(np.log(low / m0) / lnk)
        )


class RooPoisson(_Shape):
    """The Poisson probability of ``x`` events - rounded down unless asked not to - for ``mean``."""

    inputs = ("x", "mean")

    def __init__(self, name: Any, title: Any, x: Any, mean: Any, noRounding: bool = False) -> None:
        super().__init__(name, title, x, mean)
        self._no_rounding = bool(noRounding)
        self._protect = True
        check_range(self, [self.x, self.mean], 0.0, math.inf, closed=True)

    def setNoRounding(self, flag: bool = True) -> None:
        """Take ``x`` as it is, not rounded down to a count - an Asimov global observable."""
        self._no_rounding = bool(flag)

    def getNoRounding(self) -> bool:
        return self._no_rounding

    def protectNegativeMean(self, flag: bool = True) -> None:
        self._protect = bool(flag)

    def compute(self, ctx: Context) -> Any:
        """``computePoisson`` in a likelihood - ``std::lgamma`` and VDT's ``fast_log`` and
        ``fast_exp`` - and ``MathFuncs::poisson`` elsewhere, Cephes' ``lgam`` between."""
        x, mean = self.v("x", ctx), self.v("mean", ctx)
        k = np.asarray(x if self._no_rounding else np.floor(x), dtype=np.float64)
        if kernels.active() and k.size == 1 and np.size(mean) == 1:
            single = _poisson_single(float(k.item()), float(np.asarray(mean).item()))
            if single is not None:
                return np.asarray(single).reshape(np.broadcast_shapes(k.shape, np.shape(mean)))
        with np.errstate(all="ignore"):
            if kernels.active():
                found = batchforms.poisson(k, mean)
            else:
                log_p = fmuladd(k, libm.log(mean), -_cephes_lgamma(k + 1.0)) - mean
                found = np.where(k == 0, libm.exp(-np.asarray(mean)), libm.exp(log_p))
        found = np.where(k < 0, 0.0, found)
        return np.where(self._protect & (np.asarray(mean) < 0), 1e-3, found)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return self.over("x", names) or self.over("mean", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """The integral over the count - or the mean - at each point asked about."""
        if self.x.GetName() in names:
            low, high = max(0.0, self.x.getMin(rng)), self.x.getMax(rng)
            means = np.asarray(self.v("mean", ctx), dtype=np.float64)
            found = [self._over_count(m, low, high) for m in means.ravel().tolist()]
            return np.array(found).reshape(means.shape)[()]
        xs = np.asarray(self.v("x", ctx), dtype=np.float64)
        found = [self._over_mean(x, rng) for x in xs.ravel().tolist()]
        return np.array(found).reshape(xs.shape)[()]

    @staticmethod
    def _over_count(mean: float, low: float, high: float) -> float:
        """``poissonIntegral`` over the count, from ``low`` to ``high``, for one mean."""
        from pyroofit._special import incomplete_gamma, incomplete_gamma_c

        if high < 0 or high < low:
            return 0.0
        delta = 100.0 * math.sqrt(mean)
        if low < max(mean - delta, 0.0) and high > mean + delta:
            return 1.0
        first, last = int(low), int(min(high + 1, 4294967295.0))
        if first == 0:
            return incomplete_gamma_c(last, mean)
        if first <= mean:
            return incomplete_gamma_c(last, mean) - incomplete_gamma_c(first, mean)
        return incomplete_gamma(first, mean) - incomplete_gamma(last, mean)

    def _over_mean(self, x: float, rng: Any) -> float:
        from pyroofit._special import incomplete_gamma

        ix = 1 + (x if self._no_rounding else math.floor(x))
        return incomplete_gamma(ix, self.mean.getMax(rng)) - incomplete_gamma(
            ix, self.mean.getMin(rng)
        )

    def generator_code(self, names: frozenset[str]) -> int:
        return 1 if names and names == self.over("x", names) else 0

    def generate_event(self, code: int, rng: Any) -> dict[str, float]:
        low, high = self.x.getMin(), self.x.getMax()
        while True:
            value = float(rng.Poisson(self.mean.getVal()))
            if low <= value <= high:
                return {self.x.GetName(): value}


@lru_cache(maxsize=1024)
def _poisson_log_factorial(count: float) -> float:
    """An observed count's contribution is constant while Minuit varies its expectation."""
    return float(libm.lgamma(count + 1.0))


def _poisson_single(count: float, mean: float) -> float | None:
    """Counting studies evaluate one event repeatedly; keep the batch kernel's arithmetic
    in plain floats, with array evaluation handling invalid points as before."""
    if not (count >= 0 and mean > 0 and math.isfinite(count) and math.isfinite(mean)):
        return None
    exponent = fmuladd(count, kernels.fast_log(mean), -mean) - _poisson_log_factorial(count)
    if not math.isfinite(exponent):
        return None
    return float(1.0 / kernels.fast_exp(mean) if count == 0 else kernels.fast_exp(exponent))


def _cephes_lgamma(values: Any) -> Any:
    """``TMath::LnGamma`` - Cephes' ``lgam`` - of every element; the C library's at and below
    zero, where only the poles are asked for."""
    from pyroofit._special import log_gamma

    flat = np.asarray(values, dtype=np.float64)
    found = [log_gamma(v) if v > 0 else float(libm.lgamma(v)) for v in flat.ravel().tolist()]
    return np.array(found, dtype=np.float64).reshape(flat.shape)[()]


class RooBukinPdf(_Shape):
    """``RooBukinPdf``: Bukin's asymmetric peak - a Gaussian top with shaped tails."""

    inputs = ("x", "Xp", "sigp", "xi", "rho1", "rho2")

    def __init__(self, name: Any, title: Any, *args: Any) -> None:
        super().__init__(name, title, *args)
        check_range(self, [self.sigp], 0.0)
        check_range(self, [self.rho1], -1.0, 0.0)
        check_range(self, [self.rho2], 0.0, 1.0)
        check_range(self, [self.xi], -1.0, 1.0)

    def compute(self, ctx: Context) -> Any:
        x, Xp, sigp, xi, rho1, rho2 = (self.v(k, ctx) for k in self.inputs)
        with np.errstate(all="ignore"):
            consts = 2.0 * np.sqrt(2.0 * math.log(2.0))
            hp = sigp * consts
            log_two = math.log(2.0)
            r4 = np.sqrt(xi * xi + 1.0)
            r1 = xi / r4
            r5 = np.where(np.abs(xi) > math.exp(-6.0), xi / libm.log(r4 + xi), 1.0)
            x1 = Xp + (hp / 2.0) * (r1 - 1.0)
            x2 = Xp + (hp / 2.0) * (r1 + 1.0)
            left = rho1 * (x - x1) * (x - x1) / (Xp - x1) / (Xp - x1) - log_two
            left = left + 4.0 * log_two * (x - x1) / hp * r5 * r4 / (r4 - xi) / (r4 - xi)
            center = np.where(
                np.abs(xi) > math.exp(-6.0),
                -log_two
                * (
                    libm.log(1.0 + 4.0 * xi * r4 * (x - Xp) / hp)
                    / libm.log(1.0 + 2.0 * xi * (xi - r4))
                )
                ** 2,
                -4.0 * log_two * (x - Xp) * (x - Xp) / hp / hp,
            )
            right = rho2 * (x - x2) * (x - x2) / (Xp - x2) / (Xp - x2) - log_two
            right = right - 4.0 * log_two * (x - x2) / hp * r5 * r4 / (r4 + xi) / (r4 + xi)
            r2 = np.where(x < x1, left, np.where(x < x2, center, right))
            return np.where(np.abs(r2) > 100.0, 0.0, libm.exp(r2))


class RooDstD0BG(_Shape):
    """``RooDstD0BG``: the D* - D0 background shape, zero below the threshold ``dm0``."""

    inputs = ("dm", "dm0", "C", "A", "B")

    def compute(self, ctx: Context) -> Any:
        dm, dm0, C, A, B = (self.v(k, ctx) for k in self.inputs)
        arg = dm - dm0
        with np.errstate(all="ignore"):
            ratio = dm / dm0
            value = np.where(
                arg > 0.0,
                (1.0 - libm.exp(-arg / C)) * libm.power(ratio, A) + B * (ratio - 1.0),
                0.0,
            )
        return np.where(value > 0.0, value, 0.0)


class RooJohnson(_Shape):
    """``RooJohnson``: the Johnson SU distribution, a Gaussian under a sinh transform."""

    inputs = ("_mass", "_mu", "_lambda", "_gamma", "_delta")

    def __init__(
        self,
        name: Any,
        title: Any,
        mass: Any,
        mu: Any,
        lam: Any,
        gamma: Any,
        delta: Any,
        massThreshold: float = -1e300,
    ) -> None:
        super().__init__(name, title, mass, mu, lam, gamma, delta)
        check_range(self, [self._lambda], 0.0)
        check_range(self, [self._delta], 0.0)
        self._massThreshold = float(massThreshold)

    def compute(self, ctx: Context) -> Any:
        mass, mu, lam, gamma, delta = (self.v(k, ctx) for k in self.inputs)
        arg = (mass - mu) / lam
        with np.errstate(all="ignore"):
            expo = gamma + delta * mf.asinh(arg)
            value = delta / np.sqrt(2.0 * math.pi) / (lam * np.sqrt(1.0 + arg * arg))
            value = value * libm.exp(-0.5 * expo * expo)
        return np.where(mass < self._massThreshold, 0.0, value)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        for key in self.inputs:
            found = self.over(key, names)
            if found:
                return found
        return frozenset()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        mass, mu, lam = (self.v(k, ctx) for k in ("_mass", "_mu", "_lambda"))
        gamma, delta = self.v("_gamma", ctx), self.v("_delta", ctx)
        if self.over("_mass", names):
            arg_min = (self._mass.getMin(rng) - mu) / lam
            arg_max = (self._mass.getMax(rng) - mu) / lam
            low = gamma + delta * mf.asinh(arg_min)
            high = gamma + delta * mf.asinh(arg_max)
        elif self.over("_mu", names):
            arg_min = (mass - self._mu.getMin(rng)) / lam
            arg_max = (mass - self._mu.getMax(rng)) / lam
            low = gamma + delta * mf.asinh(arg_min)
            high = gamma + delta * mf.asinh(arg_max)
        elif self.over("_lambda", names):
            arg_min = (mass - mu) / self._lambda.getMin(rng)
            arg_max = (mass - mu) / self._lambda.getMax(rng)
            low = gamma + delta * mf.asinh(arg_min)
            high = gamma + delta * mf.asinh(arg_max)
        elif self.over("_gamma", names):
            asinh_arg = mf.asinh((mass - mu) / lam)
            low = self._gamma.getMin(rng) + delta * asinh_arg
            high = self._gamma.getMax(rng) + delta * asinh_arg
        else:
            asinh_arg = mf.asinh((mass - mu) / lam)
            low = gamma + self._delta.getMin(rng) * asinh_arg
            high = gamma + self._delta.getMax(rng) * asinh_arg
        return _erfc_difference(low, high)

    def generator_code(self, names: frozenset[str]) -> int:
        return 1 if names and names == self.over("_mass", names) else 0

    def generate_event(self, code: int, rng: Any) -> dict[str, float]:
        if code != 1:
            raise RuntimeError("Generation in other variables not yet implemented.")
        while True:
            gauss = rng.Gaus(0.0, 1.0)
            value = (
                self._lambda.getVal()
                * math.sinh((gauss - self._gamma.getVal()) / self._delta.getVal())
                + self._mu.getVal()
            )
            if self._mass.getMin() <= value <= self._mass.getMax() and value >= self._massThreshold:
                return {self._mass.GetName(): value}


def _erfc_difference(low: Array, high: Array) -> Array:
    """The standard normal's mass between the exponent values ``low`` and ``high``."""
    low, high = (np.asarray(one, dtype=float) for one in (low, high))
    ecmin = mf.erfc(np.abs(low / _SQRT2))
    ecmax = mf.erfc(np.abs(high / _SQRT2))
    found = 0.5 * np.where(
        low * high < 0.0, 2.0 - (ecmin + ecmax), np.where(high <= 0.0, ecmax - ecmin, ecmin - ecmax)
    )
    found = np.where(found != 0.0, found, 1e-300)
    return found if found.ndim else float(found)


class RooNovosibirsk(_Shape):
    """``RooNovosibirsk``: the Novosibirsk peak, whose tail parameter skews a Gaussian."""

    inputs = ("x", "peak", "width", "tail")

    def compute(self, ctx: Context) -> Any:
        x, peak, width, tail = (self.v(k, ctx) for k in self.inputs)
        with np.errstate(all="ignore"):
            arg = 1.0 - (x - peak) * tail / width
            xi = 2.3548200450309494
            width_zero = (2.0 / xi) * mf.asinh(tail * xi * 0.5)
            safe_zero = np.where(np.abs(tail) < 1e-7, 1.0, width_zero)
            exponent = -0.5 / (safe_zero * safe_zero) * libm.log(arg) ** 2
            exponent = exponent - safe_zero * safe_zero * 0.5
            gaussian = libm.exp(-0.5 * ((x - peak) / width) ** 2)
            value = np.where(arg < 1e-7, 0.0, libm.exp(exponent))
        return np.where(np.abs(tail) < 1e-7, gaussian, value)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        found = self.over("x", names)
        return found if found else self.over("peak", names)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        tail, width = self.v("tail", ctx), self.v("width", ctx)
        if self.over("x", names):
            low, high = self.x.getMin(rng), self.x.getMax(rng)
            return _novosibirsk_integral(low, high, self.v("peak", ctx), width, tail, True)
        return _novosibirsk_integral(
            self.x.getMin(rng), self.x.getMax(rng), self.v("x", ctx), width, tail, False
        )


def _novosibirsk_integral(
    low: Any, high: Any, other: Any, width: Any, tail: Any, by_peak: bool
) -> Any:
    """``RooNovosibirsk::analyticalIntegral``: code 1 integrating ``x``, code 2 ``peak``."""
    sqrt2 = 1.4142135623730950
    sqlog2 = 0.832554611157697756
    sqlog4 = 1.17741002251547469
    log4 = 1.38629436111989062
    rootpiby2 = 1.2533141373155003
    sqpibylog2 = 2.12893403886245236
    xscale = sqrt2 * width
    gaussian = (
        rootpiby2 * width * (mf.erf((high - other) / xscale) - mf.erf((low - other) / xscale))
    )
    with np.errstate(all="ignore"):
        if by_peak:
            log_low = ((other - low) * tail + width) / width
            log_high = ((other - high) * tail + width) / width
        else:
            log_low = ((low - other) * tail + width) / width
            log_high = ((high - other) * tail + width) / width
        log_low = np.where(np.asarray(log_low) < 1e-7, 1e-7, log_low)
        log_high = np.where(np.asarray(log_high) < 1e-7, 1e-7, log_high)
        term = mf.asinh(tail * sqlog4)
        denominator = 2.0 * term * sqlog2
        erf_low = (term * term - log4 * libm.log(log_low)) / denominator
        erf_high = (term * term - log4 * libm.log(log_high)) / denominator
        safe_tail = np.where(np.abs(tail) < 1e-7, 1.0, tail)
        value = 0.5 / safe_tail * width * term * (mf.erf(erf_high) - mf.erf(erf_low)) * sqpibylog2
    return np.where(np.abs(tail) < 1e-7, gaussian, value)


class RooVoigtian(_Shape):
    """``RooVoigtian``: a Breit-Wigner convolved with a Gaussian resolution."""

    inputs = ("x", "mean", "width", "sigma")

    def __init__(
        self,
        name: Any,
        title: Any,
        x: Any,
        mean: Any,
        width: Any,
        sigma: Any,
        doFast: bool = False,
    ) -> None:
        super().__init__(name, title, x, mean, width, sigma)
        self._do_fast = bool(doFast)

    def selectFastAlgorithm(self) -> None:
        """Use the faster Faddeeva approximation."""
        self._do_fast = True

    def selectDefaultAlgorithm(self) -> None:
        """Use the default, more precise Faddeeva function."""
        self._do_fast = False

    def compute(self, ctx: Context) -> Any:
        from pyroofit.cerf import faddeeva, faddeeva_fast

        x, mean, width, sigma = (self.v(k, ctx) for k in self.inputs)
        s, w = np.abs(sigma), np.abs(width)
        dif = x - mean
        with np.errstate(all="ignore"):
            c = 1.0 / (_SQRT2 * s)
            zre, zim = np.broadcast_arrays(
                np.asarray(c * dif, dtype=float), np.asarray(0.5 * c * w, dtype=float)
            )
            found = np.empty(zre.shape, dtype=np.complex128)
            found.real, found.imag = zre, zim
            value = faddeeva_fast(found) if self._do_fast else faddeeva(found)
            voigt = c * np.real(value)
            breit = 1.0 / (dif * dif + 0.25 * w * w)
            gauss = libm.exp(-0.5 / (s * s) * dif * dif)
            found = np.where((s == 0.0) & (w == 0.0), 1.0, voigt)
            found = np.where((s == 0.0) & (w != 0.0), breit, found)
            found = np.where((s != 0.0) & (w == 0.0), gauss, found)
        return found if np.ndim(found) else float(found)


class RooLegendre(RooAbsReal):
    """``RooLegendre``: a product of two associated Legendre polynomials of ``ctheta``."""

    def __init__(
        self,
        name: Any = "",
        title: Any = "",
        ctheta: Any = None,
        l1: int = 1,
        m1: int = 1,
        l2: int = 0,
        m2: int = 0,
    ) -> None:
        super().__init__(name, title)
        if m1 < 0 or m2 < 0:
            raise ValueError("RooLegendre: m coefficients need to be >= 0.")
        if l1 < m1 or l2 < m2:
            raise ValueError("RooLegendre: m coefficients need to be smaller than corresponding l.")
        self._l1, self._m1, self._l2, self._m2 = int(l1), int(m1), int(l2), int(m2)
        self._ctheta = self._proxy("ctheta", ref(ctheta)) if ctheta is not None else None

    def compute(self, ctx: Context) -> Any:
        if self._ctheta is None:
            raise AttributeError("RooLegendre has no ctheta.")
        ctheta = np.clip(np.asarray(self._ctheta.compute(ctx), dtype=float), -1.0, 1.0)
        found: Any = np.ones_like(ctheta) if ctheta.ndim else 1.0
        if self._l1 != 0 or self._m1 != 0:
            found = found * _assoc_legendre(self._l1, self._m1, ctheta)
        if self._l2 != 0 or self._m2 != 0:
            found = found * _assoc_legendre(self._l2, self._m2, ctheta)
        if (self._m1 + self._m2) % 2 == 1:
            found = -found
        return found if np.ndim(found) else float(found)

    def _full_range(self, rng: Any) -> bool:
        return (
            abs(self._ctheta.getMin(rng) + 1.0) < 1e-8
            and abs(self._ctheta.getMax(rng) - 1.0) < 1e-8
        )

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        name = self._ctheta.GetName()
        if name in names and self._full_range(rng):
            return frozenset([name])
        return frozenset()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        l1, m1, l2, m2 = self._l1, self._m1, self._l2, self._m2
        if m1 == m2:
            if l1 != l2:
                return 0.0
            return float(math.factorial(l1 + m2)) / math.factorial(l1 - m1) * 2.0 / (2 * l1 + 1)
        if (l1 + l2 - m1 - m2) % 2 != 0:
            return 0.0
        total = 0.0
        for p1 in range(0, (l1 - m1) // 2 + 1):
            a1 = _legendre_coefficient(p1, l1, m1)
            for p2 in range(0, (l2 - m2) // 2 + 1):
                a2 = _legendre_coefficient(p2, l2, m2)
                total += (
                    a1
                    * a2
                    * math.gamma((l1 + l2 - m1 - m2 - 2 * p1 - 2 * p2 + 1) / 2.0)
                    * math.gamma((m1 + m2 + 2 * p1 + 2 * p2 + 2) / 2.0)
                )
        total /= math.gamma((l1 + l2 + 3) / 2.0)
        return -total if (m1 + m2) % 2 == 1 else total

    def getMaxVal(self, vars: Any = None) -> int:
        if self._m1 == 0 and self._m2 == 0:
            return 1
        if self._l1 < 3 and self._l2 < 3:
            return 1
        return 0

    def maxVal(self, code: int = 1) -> float:
        return _legendre_max_single(self._l1, self._m1) * _legendre_max_single(self._l2, self._m2)


def _assoc_legendre(l: int, m: int, x: Any) -> Any:
    """``ROOT::Math::assoc_legendre(l, m, x)``, C++17's recurrence with no Condon-Shortley phase."""
    values = np.asarray(x, dtype=float)
    if m > l:
        return np.full_like(values, math.nan) if values.ndim else math.nan
    start = math.prod(range(1, 2 * m, 2)) * libm.power(1.0 - values * values, m / 2.0)
    if l == m:
        return start if values.ndim else float(start)
    previous, current = start, values * (2 * m + 1) * start
    for degree in range(m + 1, l):
        following = (2 * degree + 1) * values * current - (degree + m) * previous
        previous, current = current, following / (degree - m + 1)
    return current if values.ndim else float(current)


def _legendre_max_single(l: int, m: int) -> float:
    """``maxSingle(l, m)``: ROOT's largest value for one Legendre polynomial it tabulates."""
    if m == 0:
        return 1.0
    if l < 2:
        return 1.0
    return 3.0


def _legendre_coefficient(p: int, l: int, m: int) -> float:
    """``a(p, l, m)``: one coefficient of the Legendre product's nomial expansion."""
    found = (
        float(math.factorial(l + m))
        / math.factorial(m + p)
        / math.factorial(p)
        / math.factorial(l - m - 2 * p)
    )
    found /= 2.0 ** (m + 2 * p)
    return -found if p % 2 == 1 else found
