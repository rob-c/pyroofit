"""``RooAbsCachedPdf``: a density kept as a histogram, made anew when its parameters move.

A cache is made for each set of observables the density is asked to be
normalised over, the first time it is asked - and by each copy RooFit makes of
the density to fit, plot or generate with, each announcing itself
(:mod:`..copies`); the numbers are the same for every copy. The histogram is
read as ``RooHistPdf`` reads it - weight over bin volume, interpolated to the
order asked for (:mod:`..data.interpolate`), nothing outside its range - and
integrated as ``RooHistPdf`` integrates: a sum of weights over the observables
it holds, when those are the density's own. One whose contents are densities
already (``setUnitNorm``) is read as it stands.

What fills it is the density's own: two convolved (:mod:`.fftconv`), or one
morphed into another (:mod:`.morph`).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from .. import copies
from ..data.interpolate import Axis, clone_rows, weights_interpolated
from ..integration import numeric as numeric_integral
from ..messages import INFO, log
from ..pdf import RooAbsPdf, normalized
from ..printing import address, g
from ..real import Context, value_of

__all__ = ["CacheHistogram", "Caches", "RooAbsCachedPdf", "cache_binning", "sums_over"]


def cache_binning(var: Any) -> Any:
    """The binning a cache histogram has for ``var``: its "cache" binning, or its default."""
    return var.getBinning("cache") if var.hasBinning("cache") else var.getBinning()


def sums_over(observables: list[Any], names: frozenset[str]) -> bool:
    """``RooHistPdf::getAnalyticalIntegral``: whether the integral over ``names`` is a sum.

    It is when each observable ``names`` touch is the histogram's own
    variable - not a function of one - and the histogram holds every one.
    """
    touched = [obs for obs in observables if obs.dependents() & names]
    held = {obs.GetName() for obs in observables}
    return (
        bool(touched)
        and all(obs.isFundamental() and obs.GetName() in names for obs in touched)
        and names <= held
    )


def said_numeric(owner: Any, names: list[str], label: str) -> None:
    """``RooRealIntegral::init``'s line for an integral over ``names`` - a finite range's."""
    method = "RooIntegrator1D" if len(names) == 1 else "RooAdaptiveIntegratorND"
    log(owner, INFO, "NumericIntegration", f"RooRealIntegral::init({label}) using numeric "
        "integrator "
        f"{method} to calculate Int({','.join(names)})")  # fmt: skip


class CacheHistogram:
    """One cache: a histogram of its density in ``hist_obs``, filled for given parameters."""

    #: Whether the contents are densities, not weights: ``RooHistPdf::setUnitNorm``.
    unit = False

    def __init__(self, owner: Any, hist_obs: list[Any]) -> None:
        self.owner = owner
        self.hist_obs = hist_obs
        self.names = [one.GetName() for one in hist_obs]
        self.binnings = [cache_binning(one) for one in hist_obs]
        self.axes = [Axis.of(b) for b in self.binnings]
        self.axis = self.names.index(owner.x.GetName())
        self._key: Any = None
        self._grid: Any = None
        #: The variables a change of which refills the cache, worked out once: they are the
        #: density's own structure, and an evaluation asks for them a hundred thousand
        #: times over an integration.
        self._watched: list[Any] | None = None
        #: The binning an interpolated read takes its rows from, made once the same way.
        self._rows: Any = None

    def _filled(self, ctx: Context) -> np.ndarray[Any, Any]:
        """``fillCacheObject``: the histogram's weights, one axis per observable."""
        raise NotImplementedError

    # -- reading it ---------------------------------------------------------------

    def _parameters(self) -> list[Any]:
        """What RooFit's change tracker watches: the variables, less the observables of a cache
        of the density's observables - so a cache observable of a cache that does not hold it
        is not watched, and the cache is not refilled when it changes, as in RooFit."""
        if self._watched is None:
            final = self.owner.pdf_observable_names(self.names)
            held = self.owner.actual_observables(frozenset(final))
            mine = final | {one.GetName() for one in held}
            self._watched = [one for one in self.owner.leaves() if one.GetName() not in mine]
        return self._watched

    def weights(self, ctx: Context) -> np.ndarray[Any, Any]:
        """The weights for the parameters' values in ``ctx`` - refilled only when they change."""
        params = self._parameters()
        key = tuple(float(np.asarray(one.compute(ctx)).reshape(-1)[0]) for one in params)
        if key != self._key:
            self._key = key
            self._grid = self._filled(
                {one.GetName(): v for one, v in zip(params, key, strict=False)}
            )
        return self._grid

    def _groups(self, ctx: Context) -> Iterator[tuple[Any, Context]]:
        """The events of ``ctx`` by the parameters' values: one histogram for each set of values."""
        params = [one for one in self._parameters() if np.ndim(ctx.get(one.GetName(), 0.0))]
        if not params:
            yield None, ctx
            return
        flat = _flattened(ctx)
        table = np.stack([flat[one.GetName()] for one in params], axis=1)
        values, inverse = np.unique(table, axis=0, return_inverse=True)
        for row, found in enumerate(values):
            keep = inverse.reshape(-1) == row
            one = {k: v[keep] if np.ndim(v) else v for k, v in flat.items()}
            one.update({p.GetName(): float(v) for p, v in zip(params, found, strict=False)})
            yield keep, one

    def per_event(self, ctx: Context, read: Any) -> Any:
        """``read(weights, ctx)`` for every event, each with the histogram of its parameters."""
        groups = list(self._groups(ctx))
        if len(groups) == 1 and groups[0][0] is None:
            return read(self.weights(ctx), ctx)
        shape = np.broadcast_shapes(*(np.shape(v) for v in ctx.values()))
        found = np.empty(int(np.prod(shape)))
        for keep, one in groups:
            found[keep] = np.broadcast_to(
                read(self.weights(one), one), (int(np.count_nonzero(keep)),)
            )
        return found.reshape(shape)

    def raw(self, ctx: Context) -> Any:
        """``RooHistPdf::evaluate``: the weight - over the bin volume, unless it is a density
        already - at the observables' values."""
        return self.per_event(ctx, self._read)

    def _points(self, ctx: Context) -> tuple[list[np.ndarray[Any, Any]], tuple[int, ...]]:
        """The density's observables at ``ctx``, as flat arrays of one shape - and that shape."""
        observables = self.owner.pdf_observables(self.hist_obs)
        points = [np.asarray(obs.compute(ctx), dtype=np.float64) for obs in observables]
        shape = np.broadcast_shapes(*(p.shape for p in points))
        return [np.broadcast_to(p, shape).reshape(-1) for p in points], shape

    def _read(self, weights: np.ndarray[Any, Any], ctx: Context) -> Any:
        points, shape = self._points(ctx)
        if not self.unit:
            widths = np.meshgrid(*(a.widths() for a in self.axes), indexing="ij")
            weights = weights / np.prod(widths, axis=0)
        found = self._looked_up(weights, points)
        inside = np.all(
            [(p >= a.low) & (p <= a.high) for a, p in zip(self.axes, points, strict=False)], axis=0
        )
        found = np.maximum(np.where(inside, found, 0.0), 0.0).reshape(shape)
        return found if found.ndim else float(found)

    def _looked_up(self, density: np.ndarray[Any, Any], points: list[Any]) -> Any:
        """``weightFast``: the bin's density, or - with an order - the interpolation of it."""
        order = self.owner.getInterpolationOrder()
        if order > 0 and len(points) <= 2:
            if self._rows is None:
                last = self.axes[-1]
                self._rows = clone_rows(self.hist_obs[-1], last.low, last.high)
            return weights_interpolated(self.axes, density, points, order, rows=self._rows)
        return density[tuple(a.numbers(p) for a, p in zip(self.axes, points, strict=False))]

    def analytic_over(self, names: frozenset[str]) -> bool:
        return sums_over(self.owner.pdf_observables(self.hist_obs), names)

    def summed(self, names: frozenset[str], ctx: Context) -> Any:
        """``RooDataHist::sum``: the weights summed over ``names``, in the rest's bins."""
        return self.per_event(ctx, lambda weights, one: self._sum(weights, names, one))

    def _sum(self, weights: np.ndarray[Any, Any], names: frozenset[str], ctx: Context) -> Any:
        summed = tuple(i for i, name in enumerate(self.names) if name in names)
        kept = [i for i in range(len(self.names)) if i not in summed]
        total = np.sum(weights, axis=summed)
        if not kept:
            return float(total)
        widths = np.meshgrid(*(self.axes[i].widths() for i in kept), indexing="ij")
        points, shape = self._points(ctx)
        index = tuple(self.axes[i].numbers(points[i]) for i in kept)
        return (total / np.prod(widths, axis=0))[index].reshape(shape)


def _flattened(ctx: Context) -> Context:
    """``ctx`` with every array broadcast to one flat length - and its numbers as they are."""
    shape = np.broadcast_shapes(*(np.shape(v) for v in ctx.values()))
    return {k: np.broadcast_to(v, shape).reshape(-1) if np.ndim(v) else v for k, v in ctx.items()}


class Caches:
    """``RooObjCacheManager``: one copy's caches, and the normalisation sets it has slots for.

    A copy starts with the slots of the density it was made from and none
    of its caches; a cache's code is the number of its slot.
    """

    def __init__(self, owner: Any, slots: list[frozenset[str]], purpose: str) -> None:
        self.owner = owner
        self.slots = list(slots)
        self.purpose = purpose
        self.made: dict[frozenset[str], CacheHistogram] = {}

    def cache(self, nset: frozenset[str]) -> CacheHistogram:
        found = self.made.get(nset)
        return found if found is not None else self._make(nset)

    def _make(self, nset: frozenset[str]) -> CacheHistogram:
        """``getCache``: make and fill the cache, and say so - with RooFit's name for it."""
        owner = self.owner
        made = owner.make_cache(owner.actual_observables(nset), nset)
        made.weights({})
        self.reserve(nset)
        self.made[nset] = made
        ordered = owner.ordered(nset)
        name = owner.cache_name(made.hist_obs, ordered)
        code = self.slots.index(nset)
        log(owner, INFO, "Caching", f"RooAbsCachedPdf::getCache({owner.GetName()}) creating new "
            f"cache {address(made)} with pdf {name} for nset ({','.join(ordered)}) "
            f"with code {code}")  # fmt: skip
        numeric = not made.unit and not made.analytic_over(nset)
        if nset and self.purpose != "fit" and numeric:
            said_numeric(owner, ordered, f"{name}_Int[{','.join(ordered)}]")
        return made

    def reserve(self, nset: frozenset[str]) -> None:
        """A slot for ``nset``, if it has none: what decides the code a later cache announces."""
        if nset not in self.slots:
            self.slots.append(nset)

    def sterilize(self) -> None:
        self.made.clear()


class RooAbsCachedPdf(RooAbsPdf):
    """A density of two others, ``pdf1`` and ``pdf2``, read from its caches."""

    #: A cached density normalises itself: it makes no integral for a copy to plot or generate with.
    normalised_by_cache = True
    #: What stands between the two densities' names in a cache's.
    joined = ""

    pdf1: Any
    pdf2: Any
    x: Any
    _caches: Caches
    _order: int

    def actual_observables(self, nset: frozenset[str]) -> list[Any]:
        """``actualObservables``: the variables a cache for ``nset`` holds."""
        raise NotImplementedError

    def make_cache(self, hist_obs: list[Any], nset: frozenset[str]) -> CacheHistogram:
        """``createCache``: the cache of those, not filled yet."""
        raise NotImplementedError

    def selfNormalized(self) -> bool:
        return True

    def divided_in_fit(self) -> bool:
        """``compileForNormSet``: a fit wraps a cached density as it does any other."""
        return True

    def gen_context(self, names: frozenset[str]) -> Any:
        """``genContext``: the copy's cache sampled."""
        from .fftgen import SampledContext

        return SampledContext(self, names)

    def setInterpolationOrder(self, order: int) -> None:
        self._order = int(order)

    def getInterpolationOrder(self) -> int:
        return self._order

    def printValue(self) -> str:
        """``getVal()`` - a cached density's forgets its last normalisation: no ``/norm``."""
        return g(value_of(self.compute({})))

    def pdf_observables(self, hist_obs: list[Any]) -> list[Any]:
        """``pdfObservable``: each histogram observable as the density reads it."""
        return hist_obs

    def pdf_observable_names(self, names: list[str]) -> set[str]:
        """The variables the density's observables are made of, for the histogram of ``names``."""
        found: set[str] = set()
        for obs in self.pdf_observables([self.variable(name) for name in names]):
            found |= {obs.GetName()} if obs.isFundamental() else obs.dependents()
        return found

    def ordered(self, nset: frozenset[str]) -> list[str]:
        """``nset``'s names as RooFit keeps the set: the first density's variables first."""
        order = [
            one.GetName() for one in (*self.pdf1.leaves(), *self.pdf2.leaves(), *self.leaves())
        ]
        return sorted(nset, key=lambda name: order.index(name) if name in order else len(order))

    def cache_name(self, hist_obs: list[Any], ordered: list[str]) -> str:
        """``lx_CONV_gauss_CACHE_Obs[t]_NORM_t``: RooFit's name for a cache's density."""
        final: list[str] = []
        for obs in self.pdf_observables(hist_obs):
            names = [obs.GetName()] if obs.isFundamental() else sorted(obs.dependents())
            final += [name for name in names if name not in final]
        base = f"{self.pdf1.GetName()}_{self.joined}_{self.pdf2.GetName()}"
        name = f"{base}_CACHE_Obs[{','.join(final)}]"
        return name + ("_NORM_" + "_".join(ordered) if ordered else "")

    def _active(self) -> Caches:
        found = copies.state_of(self)
        return found if found is not None else self._caches

    def copy_for(self, purpose: str, nset: frozenset[str]) -> Caches:
        """The caches of a copy made to ``purpose``: a fit's and a generator's make the one they
        normalise with at once, a plot's when it first needs one."""
        made = Caches(self, self._caches.slots, purpose)
        names = frozenset(nset) & self.dependents()
        if purpose in ("fit", "generate") and names:
            made.cache(names)
        return made

    # -- values and integrals -----------------------------------------------------

    def compute(self, ctx: Context) -> Any:
        """``getVal()``: the histogram of the cache for no normalisation set, as it reads."""
        return self._active().cache(frozenset()).raw(ctx)

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The cache for ``nset``, over its integral: RooFit's cached density normalised.

        A cache of densities is one already - but for a fit, which divides
        every density by the integral it makes of it.
        """
        names = frozenset(nset or ()) & self.dependents()
        if not names:
            return self.compute(ctx)
        caches = self._active()
        cache = caches.cache(names)
        return normalized(cache.raw(ctx), self._norm(caches, cache, names, ctx, rng))

    def norm(self, ctx: Context, nset: Any, rng: Any = None) -> Any:
        names = frozenset(nset or ()) & self.dependents()
        if not names:
            return self.compute(ctx)
        caches = self._active()
        return self._norm(caches, caches.cache(names), names, ctx, rng)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        """``analyticalIntegralWN``: a projection sums the cache made for the whole of ``nset``,
        not one of the projected observables alone - which would hold, at each value of the
        rest, densities normalised there."""
        over = frozenset(nset or ()) & self.dependents()
        caches = self._active()
        narrowed = self._narrowed(names, rng) or self._narrowed(over, norm_rng)
        cache = None if narrowed else caches.cache(over)
        if cache is None or not cache.analytic_over(names):
            return super().fraction(names, ctx, nset, rng, norm_rng)
        if caches.purpose == "fit":
            # The fit evaluates the density its integral is made of too - which is no copy of the
            # density but the density itself, whose later copies have a slot for that cache.
            caches.cache(frozenset())
            self._caches.reserve(frozenset())
        return cache.summed(names, ctx) / self.norm(ctx, over)

    def _narrowed(self, names: frozenset[str], rng: Any) -> bool:
        """Whether ``rng`` is less than the whole of any of ``names``."""
        return bool(rng) and any(
            "," in str(rng) or self.bounds(name, rng) != self.bounds(name, None)
            for name in names & self.dependents()
        )

    def prepare_projection(self, names: frozenset[str]) -> None:
        """What finding how to integrate over ``names`` makes: a cache for those alone."""
        self._caches.cache(names)

    def _norm(
        self, caches: Caches, cache: CacheHistogram, names: frozenset[str], ctx: Context, rng: Any
    ) -> Any:
        """The integral over ``names`` a fit or the cache's own density divides by.

        A sum of weights when the histogram's observables are the density's;
        otherwise a numerical integral - in a fit, of the density itself,
        whose value is that of a cache for no normalisation set, which the
        fit's copy then makes.
        """
        if cache.unit and caches.purpose != "fit":
            return 1.0
        if cache.analytic_over(names):
            return cache.summed(names, ctx)
        if caches.purpose == "fit":
            cache = caches.cache(frozenset())
        order = [one.GetName() for one in self.leaves() if one.GetName() in names]
        return numeric_integral(self, order, cache.raw, ctx, rng)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """``getAnalyticalIntegralWN``: every observable, if the cache's density sums over them.

        When it cannot - the density of a function of the observable - RooFit
        integrates the convolution itself numerically, and so does this.
        """
        names = frozenset(names) & self.dependents()
        observables = self.pdf_observables(self.actual_observables(names))
        return names if names and not rng and sums_over(observables, names) else frozenset()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        """The integral of the cache for ``names``: its sum of weights."""
        names = frozenset(names)
        return self._active().cache(names).summed(names, ctx)
