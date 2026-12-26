"""Integrals over a model's variables: in closed form where the class has one, else RooFit's way.

``RooRealIntegral`` integrates what a class can do in closed form
analytically and the rest numerically, and so does :func:`integral`. The
numerical part is RooFit's own algorithms, step for step, because a fit
normalises its model with them at every call and a different integrator,
however accurate, would move the minimum Minuit finds by more than ROOT
prints: :func:`romberg` is ``RooRombergIntegrator`` - ``RooIntegrator1D``,
the trapezoid rule refined until the Wynn-epsilon extrapolation of the last
five agrees to 1e-7 - and :func:`improper` is ``RooImproperIntegrator1D``,
which maps an open end onto a finite one with ``x -> 1/x``.

The integrand is evaluated at every point of a refinement at once, as an
array along a new last axis, so a context whose variables are columns of
events integrates for every event at the same time.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any

import numpy as np
from pymaths import contraction

from .binning import evaluating
from .channelnames import called, variable
from .integratorconfig import DEFAULT_ROMBERG, RombergSettings
from .messages import INFO, WARNING, log

__all__ = ["EPS", "announce", "integral", "improper", "integrate_1d", "numeric_names", "romberg"]

#: ``RooNumIntConfig``'s default absolute and relative tolerances.
EPS = 1e-7
#: ``RooIntegrator1D``'s most refinements, and how many points it extrapolates from.
MAX_STEPS = 20
N_POINTS = 5

#: Who is counting the cubatures that stop short of their precision: see :func:`short_of_precision`.
COUNTING: list[dict[str, int]] = []

Integrand = Callable[[np.ndarray[Any, Any]], Any]


def _trapezoids(func: Integrand, saved: Any, n: int, low: Any, high: Any) -> Any:
    """One refinement of the trapezoid rule; ends may be arrays - a range per outer point."""
    width = high - low
    if n == 1:
        values = func(np.stack(np.broadcast_arrays(low, high), axis=-1))
        return 0.5 * width * (values[..., 0] + values[..., 1])
    count = 1 << (n - 2)
    step = np.asarray(width / count)[..., None]
    points = np.asarray(low)[..., None] + (0.5 + np.arange(count)) * step
    return 0.5 * (saved + width * _in_order(func(points)) / count)


def _in_order(values: Any) -> Any:
    """The sum over the last axis, one term after another as the C++ loop adds them - not
    NumPy's pairwise sum, which rounds differently."""
    return np.cumsum(values, axis=-1)[..., -1]


def _midpoints(func: Integrand, saved: Any, n: int, low: float, high: float) -> Any:
    width = high - low
    if n == 1:
        return width * func(np.array([0.5 * (low + high)]))[..., 0]
    it = 3 ** (n - 2)
    step = width / (3.0 * it)
    moves = np.tile([step + step, step], it)  # x += ddel, x += del: accumulated, as C++ does
    points = np.cumsum(np.concatenate([[low + 0.5 * step], moves[:-1]]))
    return (saved + width * _in_order(func(points)) / it) / 3.0


def _extrapolate(h: list[float], s: list[Any]) -> tuple[Any, Any]:
    """Neville's extrapolation of the last five refinements to a step of zero."""
    xa = h[-N_POINTS:]
    c = [np.asarray(one, dtype=np.float64) for one in s[-N_POINTS:]]
    d = list(c)
    ns = int(np.argmin(np.abs(xa)))
    value = c[ns]
    ns -= 1
    error: Any = 0.0
    for m in range(1, N_POINTS):
        for i in range(N_POINTS - m):
            w = c[i + 1] - d[i]
            den = w / (xa[i] - xa[i + m])
            d[i] = xa[i + m] * den
            c[i] = xa[i] * den
        error = d[ns]  # the steps shrink, so the tableau is always walked up from its last row
        ns -= 1
        value = value + error
    return value, error


def romberg(
    func: Integrand,
    low: float,
    high: float,
    trapezoid: bool = True,
    eps_abs: float = EPS,
    eps_rel: float = EPS,
    name: str = "",
    *,
    settings: RombergSettings = DEFAULT_ROMBERG,
) -> Any:
    """``RooFit::Detail::integrate1d``: the integral of ``func`` from ``low`` to ``high``."""
    if np.ndim(low) == np.ndim(high) == 0 and high - low == 0.0:
        return 0.0 * func(np.array([low]))[..., 0]
    h = [1.0]
    s: list[Any] = []
    saved: Any = 0.0
    done = _Settled()
    for j in range(1, settings.max_steps + 1):
        saved = (_trapezoids if trapezoid else _midpoints)(func, saved, j, low, high)
        s.append(saved)
        if done.all_by(*_romberg_stop(j, h, s, settings, eps_abs, eps_rel, high - low)):
            return done.values
        h.append(h[-1] / 4.0 if trapezoid else h[-1] / 9.0)
    log(
        None,
        WARNING,
        "Integration",
        f"RooRombergIntegrator::integral: integral of {name} over "
        f"range ({low:g},{high:g}) did not converge after {settings.max_steps} steps",
    )
    done.all_by(s[-1], True)
    return done.values


class _Settled:
    """The integrals made side by side that have converged, each with its value when it did.

    ROOT integrates for one event at a time and stops when that integral has converged; a
    refinement made for the sake of another event's would change its last digits.
    """

    def __init__(self) -> None:
        self.values: Any = None
        self._done: Any = False

    def all_by(self, values: Any, stops: Any) -> bool:
        """Take the ``values`` of those that stop now; whether every one has."""
        if not np.any(stops):
            return False
        self.values = values if self.values is None else np.where(self._done, self.values, values)
        self._done = self._done | stops
        return bool(np.all(self._done))


def _romberg_stop(
    step: int,
    h: list[float],
    s: list[Any],
    settings: RombergSettings,
    eps_abs: float,
    eps_rel: float,
    width: Any,
) -> tuple[Any, Any]:
    """The estimate after ``step`` refinements, and whether - for each integral - it will do."""
    if settings.fix_steps > 0:
        value, stops = s[-1], step == settings.fix_steps
    elif step < N_POINTS:
        value, stops = s[-1], False
    else:
        value, error = _extrapolate(h, s) if settings.extrapolate else (s[-1], s[-1] - s[-2])
        stops = np.abs(error) <= np.maximum(eps_rel * np.abs(value), eps_abs)
    # ROOT checks the current estimate against this signed threshold, even
    # though its source loops over all earlier refinements.
    if step >= settings.min_steps:
        nothing = s[-1] < eps_abs / width
        if np.any(nothing):
            return np.where(nothing, 0.0, value), nothing | stops
    return value, stops


def _inverted(func: Integrand) -> Integrand:
    """``RooInvTransform``: ``f(1/x) / x^2``, what an open end is integrated as."""
    return lambda x: func(1.0 / x) / (x * x)


def improper(
    func: Integrand, low: float, high: float, name: str = "", *, runner: Any = None
) -> Any:
    """``RooImproperIntegrator1D``: an integral with one end or both at infinity."""
    inv = _inverted(func)
    run = runner if runner is not None else romberg
    open_low, open_high = np.isinf(low), np.isinf(high)
    if open_low and open_high:
        return (
            run(func, -1.0, 1.0, name=name)
            + run(inv, -1.0, 0.0, False, name=name)
            + run(inv, 0.0, 1.0, False, name=name)
        )
    if open_low:
        if high >= 0:
            return run(inv, -1.0, 0.0, False, name=name) + run(func, -1.0, high, name=name)
        return run(inv, 1.0 / high, 0.0, False, name=name)
    if low <= 0:
        return run(inv, 0.0, 1.0, False, name=name) + run(func, low, 1.0, name=name)
    return run(inv, 0.0, 1.0 / low, False, name=name)


def integrate_1d(
    func: Integrand,
    low: float,
    high: float,
    name: str = "",
    *,
    trapezoid: bool = True,
    eps_abs: float = EPS,
    eps_rel: float = EPS,
    settings: RombergSettings = DEFAULT_ROMBERG,
) -> Any:
    """``RooIntegrator1D`` over a closed range, ``RooImproperIntegrator1D`` over an open one."""
    run = partial(romberg, eps_abs=eps_abs, eps_rel=eps_rel, settings=settings)
    if np.any(np.isinf(low)) or np.any(np.isinf(high)):
        return improper(func, low, high, name, runner=run)
    return run(func, low, high, trapezoid, name=name)


# -- integrals of a model's functions ----------------------------------------------


def _expanded(ctx: dict[str, Any]) -> dict[str, Any]:
    """``ctx`` with a new last axis on every array, for the points to integrate at."""
    return {
        k: (v[..., None] if isinstance(v, np.ndarray) and v.ndim else v) for k, v in ctx.items()
    }


def integral_name(func: Any, names: frozenset[str], rng: Any) -> str:
    """``g_Int[x]``, or ``g_Int[x|signal]`` over a named range: what ROOT calls an integral,
    the variables sorted by name as ``integralNameSuffix`` sorts them."""
    found = {one.GetName() for one in func.leaves() if one.GetName() in names}
    found.update(one.GetName() for one in func.servers() if one.GetName() in names)
    order = sorted(found)
    suffix = f"|{rng}" if rng else ""
    return f"{func.GetName()}_Int[{','.join(order)}{suffix}]"


def closed_names(func: Any, names: frozenset[str], rng: Any) -> frozenset[str]:
    """What ``func`` integrates over in closed form - nothing, if it is told to integrate
    numerically (``setForceNumInt``)."""
    if getattr(func, "_force_num_int", False):
        return frozenset()
    return frozenset(func.analytic_names(names, rng) & names)


def numeric_names(func: Any, names: frozenset[str], rng: Any = None) -> list[str]:
    """The variables of ``names`` that ``func`` has no closed form for, in its order."""
    names = frozenset(names) & func.dependents()
    closed = closed_names(func, names, rng)
    return [one.GetName() for one in func.leaves() if one.GetName() in names - closed]


def announce(func: Any, names: frozenset[str], rng: Any = None, label: str | None = None,
             normalising: bool = False, inner: bool = True) -> None:  # fmt: skip
    """``RooRealIntegral::init``'s line for a numerical integral, as RooFit prints it on making one.

    RooFit makes - and so announces - its integral objects at moments of its
    own: twice when it sets up to generate, once when it plots a curve, once
    when a fit first evaluates its likelihood. The callers here say when;
    this says what. A density that normalises itself through a cache of its
    own (``normalised_by_cache``) makes no integral to normalise a copy for
    generating or plotting - ``normalising`` - and says nothing then; one whose
    value is already a density (``announces_no_integral``) makes none at all.
    ``inner`` is for a caller that knows the integrals the copy is made of are
    announced elsewhere: a product's generation context announces each
    factor's own.
    """
    if normalising and getattr(func, "normalised_by_cache", False):
        return
    if getattr(func, "announces_no_integral", False):
        return
    told = getattr(func, "announce_inner", None)
    if told is not None and inner and told(frozenset(names), rng):
        return  # the integrals a closed form is made of are said with it, and may be all of it
    numeric = numeric_names(func, names, rng)
    if not numeric:
        return
    _say_numeric(func, numeric, rng, label or integral_name(func, names, rng))


def _say_numeric(func: Any, numeric: list[str], rng: Any, label: str) -> None:
    """The integrator's constructor's word, if it has one, and then ``init``'s own."""
    integrator = _integrator(func, numeric, rng)
    if integrator == "RooBinIntegrator" and _has_no_bins(func, numeric[0]):
        _say_no_bins(func, numeric[0])
    over = ",".join(map(variable, numeric))
    log(func, INFO, "NumericIntegration", f"RooRealIntegral::init({called(label)}) using numeric "
        f"integrator {integrator} to calculate Int({over})")  # fmt: skip


def _integrator(func: Any, numeric: list[str], rng: Any) -> str:
    """The integrator RooFit picks: by the number of variables, and for one, by open ends."""
    if _binned(func, numeric, rng):
        return "RooBinIntegrator"
    from .integratorconfig import method

    continuous = [name for name in numeric if hasattr(func.variable(name), "getMin")]
    opened = any(np.any(np.isinf(func.bounds(name, rng))) for name in continuous)
    return method(func, len(numeric), opened)


def integral(func: Any, names: frozenset[str], ctx: dict[str, Any], rng: Any = None) -> Any:
    """The integral of ``func`` over the variables ``names``, over each part of a range ``a,b``."""
    closed = closed_names(func, names, rng)
    names = (frozenset(names) & func.dependents()) | closed
    if not names:
        return func.compute(ctx)
    parts = [one for one in str(rng).split(",") if one] if rng else [None]
    total: Any = 0.0
    for part in parts:
        total = total + _over(func, names, ctx, part)
    return total


def _over(func: Any, names: frozenset[str], ctx: dict[str, Any], rng: Any) -> Any:
    """Closed form over what the class can do, numerically over the rest."""
    closed = closed_names(func, names, rng)
    rest = [one.GetName() for one in func.leaves() if one.GetName() in names - closed]
    if not rest:
        return func.analytic(closed, ctx, rng)

    def inner(c: dict[str, Any]) -> Any:
        return func.analytic(closed, c, rng) if closed else func.compute(c)

    return numeric(func, rest, inner, ctx, rng)


def numeric(
    func: Any,
    rest: list[str],
    inner: Callable[[dict[str, Any]], Any],
    ctx: dict[str, Any],
    rng: Any,
) -> Any:
    """``inner`` integrated over the variables ``rest``: in one dimension by Romberg, in more
    by ROOT's adaptive cubature, as ``RooRealIntegral`` picks them - evaluating the density
    one point at a time, as ``evaluate()`` does, even inside a likelihood (:mod:`.kernels`)."""
    from .kernels import scalar

    bounds = [func.bounds(name, rng) for name in rest]
    selected = _integrator(func, rest, rng)
    if selected == "RooBinIntegrator":
        return _bins(func, rest, inner, ctx, bounds)
    with scalar():
        if selected == "RooAdaptiveIntegratorND":
            return _cubature(func, rest, inner, ctx, bounds)
        if selected == "RooAdaptiveGaussKronrodIntegrator1D":
            return _adaptive_events(func, rest, inner, ctx, rng)
        selection = {
            "RooIntegrator2D": "RooIntegrator1D",
            "RooSegmentedIntegrator2D": "RooSegmentedIntegrator1D",
            "N/A": None,
        }.get(selected, selected)
        if selected in ("RooIntegrator2D", "RooSegmentedIntegrator2D"):
            rest = list(reversed(rest))
        return _nested(func, rest, inner, ctx, rng, selection)


def _adaptive_events(func: Any, rest: Any, inner: Any, ctx: Any, rng: Any) -> Any:
    """Each event needs its own error estimate and independent subdivision history."""
    shape, events = _events(_outside(func, rest, ctx))
    found = np.empty(shape)
    for index, event in events:
        found[index] = _nested(func, rest, inner, event, rng)
    return found if shape else float(found)


def _binned(func: Any, names: Any, rng: Any) -> bool:
    """``RooNumIntFactory``'s override: a binned distribution over a closed range is summed bin by
    bin, whatever integrator was configured."""
    test = getattr(func, "isBinnedDistribution", None)
    if test is None or not test(frozenset(names)):
        return False
    return not any(np.any(np.isinf(func.bounds(name, rng))) for name in names)


def _has_no_bins(func: Any, name: str) -> bool:
    return getattr(func, "bin_boundaries", lambda _n: None)(name) is None


def _default_bins(func: Any) -> int:
    from .integratorconfig import configuration

    return int(configuration(func).getConfigSection("RooBinIntegrator").getRealValue("numBins"))


def _say_no_bins(func: Any, name: str) -> None:
    """``RooBinIntegrator``'s word that it makes up its bins."""
    func.__dict__.setdefault("_said_no_binning", set()).add(name)
    log(None, WARNING, "Integration", "RooBinIntegrator::RooBinIntegrator WARNING: "
        "integrand provide no binning definition observable #0 substituting default "
        f"binning of {_default_bins(func)} bins")  # fmt: skip


def _edges(func: Any, name: str, low: float, high: float) -> list[float]:
    """``RooBinIntegrator``'s bins in ``name``: the function's boundaries inside the range, the
    range's ends added where they are not one - or 100 even bins, if it has none."""
    found = getattr(func, "bin_boundaries", lambda _n: None)(name)
    if found is None:
        count = _default_bins(func)
        if name not in func.__dict__.get("_said_no_binning", ()):  # an integral not announced
            _say_no_bins(func, name)
        found = [low + j * (high - low) / count for j in range(count + 1)]
    edges = [e for e in found if low <= e <= high]
    if not edges or edges[0] > low:
        edges.insert(0, low)
    if edges[-1] < high:
        edges.append(high)
    return edges


def _bins(
    func: Any,
    rest: list[str],
    inner: Callable[[dict[str, Any]], Any],
    ctx: dict[str, Any],
    bounds: list[tuple[float, float]],
) -> Any:
    """``RooBinIntegrator``: the integrand at the middle of every bin times its size, Kahan-summed
    with the last variable's bins innermost."""
    import itertools

    grids = [
        _edges(func, name, float(low), float(high))
        for name, (low, high) in zip(rest, bounds, strict=False)
    ]
    total: Any = 0.0
    carry: Any = 0.0
    for cell in itertools.product(*(range(len(edges) - 1) for edges in grids)):
        c = dict(ctx)
        delta, width = 1.0, 1.0
        for number, (name, edges, index) in enumerate(zip(rest, grids, cell, strict=False)):
            lo, hi = edges[index], edges[index + 1]
            c[name] = (hi + lo) / 2.0
            if number < len(rest) - 1:
                delta = (hi - lo) * delta
            else:
                width = hi - lo
        term = inner(c) * width * delta  # ROOT's order: the last width first, then the rest
        y = term - carry
        t = total + y
        carry, total = (t - total) - y, t
    return total


def _nested(
    func: Any,
    rest: list[str],
    inner: Callable[[dict[str, Any]], Any],
    ctx: dict[str, Any],
    rng: Any,
    selected: str | None = None,
) -> Any:
    name, *others = rest
    with evaluating(ctx):  # a range whose ends are functions of the variables outside
        low, high = func.bounds(name, rng)

    def along(points: np.ndarray[Any, Any]) -> Any:
        c = _expanded(ctx)
        c[name] = points
        with evaluating(c):
            values = _nested(func, others, inner, c, rng, selected) if others else inner(c)
        return np.broadcast_to(values, np.broadcast(values, points).shape)

    from .configuredintegral import integrate

    return integrate(func, along, low, high, selected)


@contextmanager
def short_of_precision() -> Iterator[None]:
    """The life of what makes its integrals inside: at its end ``RooAdaptiveIntegratorND``'s
    destructor says how many of each function's stopped at the limit of evaluations short of
    their precision. It says so then and not at each, its allowance of warnings being zero."""
    from .cubature import suppressed_warnings_summary

    COUNTING.append({})
    try:
        yield
    finally:
        for name, count in COUNTING.pop().items():
            log(None, WARNING, "NumericIntegration", suppressed_warnings_summary(name, count))


#: The last few cubatures of formulas, by the formula and all they depend on.
ANONYMOUS: OrderedDict[Any, Any] = OrderedDict()
#: How many of them are kept: a likelihood's copies of one formula ask for it one after another.
KEPT = 16


def _shared(func: Any, rest: list[str], ctx: dict[str, Any], limits: Any, made: Any) -> Any:
    """``made()``, a cubature of ``func`` - or the one already made of the same formula, between
    the same limits, of variables by other names. A likelihood with a density that it normalises
    and whose integral is also its number of events has two copies of one integral, which is all
    the time it takes when that does not converge. How this machine rounds is part of what one
    depends on: its last digit is that."""
    formula = getattr(func, "formula", None)
    form = formula.anonymous(rest, ctx, func.actual) if formula is not None else None
    if form is None:
        return made()
    key = (type(func), form, limits, contraction.CONTRACTS)
    if key not in ANONYMOUS:
        ANONYMOUS[key] = made()
        if len(ANONYMOUS) > KEPT:
            ANONYMOUS.popitem(last=False)
    return ANONYMOUS[key]


def _precise(name: str, result: Any) -> Any:
    """A cubature's value, counted if it stopped short of its precision."""
    if result.status == 1 and COUNTING:
        COUNTING[-1][name] = COUNTING[-1].get(name, 0) + 1
    return result.value


def _cubature(
    func: Any,
    rest: list[str],
    inner: Callable[[dict[str, Any]], Any],
    ctx: dict[str, Any],
    bounds: list[tuple[float, float]],
) -> Any:
    """``RooAdaptiveIntegratorND``, once for each event if the context has events: ROOT's numbers,
    each integral's boxes measured where the last one's were (:mod:`.cubature_ahead`)."""
    from .integratorconfig import configuration

    config = configuration(func)
    dimension = len(rest)
    key = f"maxEval{dimension}D" if dimension < 4 else "maxEvalND"
    maximum = int(config.getConfigSection("RooAdaptiveIntegratorND").getRealValue(key))
    shape, events = _events(_outside(func, rest, ctx))
    ends = tuple((float(low), float(high)) for low, high in bounds)
    ahead, tolerance = _ahead(func, tuple(rest), ends), config.epsRel()
    found = np.empty(shape)
    for index, c in events:
        made = partial(ahead.integral, _integrand(inner, c, rest), tolerance, maximum)
        found[index] = _precise(
            func.GetName(), _shared(func, rest, c, (ends, tolerance, maximum), made))  # fmt: skip
    return found if shape else float(found)


#: The cuts of each function's cubatures, while it lasts: not its state, which a copy takes.
AHEAD: weakref.WeakKeyDictionary[Any, dict[Any, Any]] = weakref.WeakKeyDictionary()


def _ahead(func: Any, rest: tuple[str, ...], ends: tuple[tuple[float, float], ...]) -> Any:
    """The cuts the last integrals of ``func`` over these variables and limits made, kept with it
    for the next: what a fit asks for a thousand times over."""
    from .cubature_ahead import Ahead

    kept = AHEAD.setdefault(func, {})
    if (rest, ends) not in kept:
        for old in [key for key in kept if key[0] == rest]:
            del kept[old]  # a range that moves is not to keep the cuts of every one it was
        kept[rest, ends] = Ahead([low for low, _ in ends], [high for _, high in ends])
    return kept[rest, ends]


def _outside(func: Any, rest: list[str], ctx: dict[str, Any]) -> dict[str, Any]:
    """What an integral over ``rest`` depends on: the values of its other variables. One of a
    function that does not see the events' observable is one number, not one for each event."""
    seen = func.dependents() - set(rest)
    return {name: value for name, value in ctx.items() if name in seen}


def _events(ctx: dict[str, Any]) -> tuple[Any, list[tuple[Any, dict[str, Any]]]]:
    """The shape of the context's columns, and each event's own context - one, if it has none."""
    arrays = {k: v for k, v in ctx.items() if isinstance(v, np.ndarray) and v.ndim}
    if not arrays:
        return (), [((), dict(ctx))]
    shape = np.broadcast_shapes(*(v.shape for v in arrays.values()))
    events = []
    for index in np.ndindex(*shape):
        c = dict(ctx)
        c.update({k: np.broadcast_to(v, shape)[index] for k, v in arrays.items()})
        events.append((index, c))
    return shape, events


def _integrand(inner: Callable[[dict[str, Any]], Any], ctx: dict[str, Any], rest: list[str]) -> Any:
    """``inner`` at points of the variables ``rest``, the rest of one event's values as ``ctx``."""

    def at(points: np.ndarray[Any, Any]) -> Any:
        cc = dict(ctx)
        cc.update({name: points[:, i] for i, name in enumerate(rest)})
        found = inner(cc)
        if np.shape(found) == (len(points),):
            return found
        return np.broadcast_to(found, (len(points),))

    return at
