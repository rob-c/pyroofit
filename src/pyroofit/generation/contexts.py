"""RooFit's generator contexts: how each kind of density draws one event.

``pdf.generate(x, 1000)`` asks the density for a *context* and the context
for an event a thousand times. The context is RooFit's choice, made the way
RooFit makes it, because it decides which random numbers are drawn in what
order:

* a density that samples its own observables - a Gaussian - draws them
  itself (``RooGenContext`` with the density's ``generateEvent``);
* a sum draws a uniform number to pick a component, then an event of that
  component (``RooAddGenContext``);
* a product draws each factor's observables from that factor
  (``RooProdGenContext``);
* anything else is sampled numerically, by TFoam as ``RooFoamGenerator``
  drives it (:mod:`.foam`).

Every context is made - and every numerical sampler initialised, which
draws numbers too - before the first event is drawn, as in RooFit.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import partial
from typing import Any

import numpy as np

from ..pdfs.prodcond import terms
from ..rng import generator

__all__ = ["Asked", "Context", "DirectContext", "context_for", "sampled"]


class Asked(frozenset[str]):
    """The names of the observables to generate, and the order they were asked for in.

    The order is whose random number is whose when they are sampled together. It is lost, as
    it is in RooFit, once a product has shared the observables out among its factors.
    """

    order: tuple[str, ...]

    def __new__(cls, names: Iterable[str]) -> Asked:
        listed = tuple(names)
        made = super().__new__(cls, listed)
        made.order = listed
        return made


def sampled(pdf: Any, names: frozenset[str], direct: frozenset[str] = frozenset()) -> list[Any]:
    """``RooGenContext``'s ``_otherVars``: the observables sampled, not drawn by the density.

    Those it could not have drawn safely are first and those it might have but cannot are
    after them, each lot in the order asked for - or the density's own, for want of one.
    """
    found = {one.GetName(): one for one in pdf.leaves() if one.GetName() in names}
    order = [one for one in getattr(names, "order", ()) if one in found] or list(found)
    safe = {one: _direct_safe(pdf, one) for one in order if one not in direct}
    return [found[one] for one in sorted(safe, key=safe.__getitem__)]


class Context:
    """How one density draws its observables ``names``, an event at a time."""

    def __init__(self, pdf: Any, names: frozenset[str]) -> None:
        self.pdf = pdf
        self.names = names

    def event(self, remaining: int) -> dict[str, float]:
        raise NotImplementedError


class DirectContext(Context):
    """``RooGenContext`` with the density's own generator for every observable."""

    def __init__(self, pdf: Any, names: frozenset[str], code: int) -> None:
        super().__init__(pdf, names)
        self.code = code

    def event(self, remaining: int) -> dict[str, float]:
        return dict(self.pdf.generate_event(self.code, generator()))


class NumericContext(Context):
    """``RooGenContext`` with the default sampler: TFoam over the observables' ranges."""

    def __init__(self, pdf: Any, names: frozenset[str], last: frozenset[str] = frozenset()) -> None:
        from .samplerconfig import sampler

        super().__init__(pdf, names)
        self.order = sorted(sampled(pdf, names), key=lambda one: one.GetName() in last)
        keys = [one.GetName() for one in self.order]

        norm = pdf.norm({}, names)  # constant while the parameters are: RooFit caches it too
        # what normalises itself has a value of its own for the variables it is a density of
        value = partial(pdf.value, nset=names) if pdf.selfNormalized() else pdf.compute

        def density(points: Any) -> Any:
            ctx = {key: points[:, i] for i, key in enumerate(keys)}
            return np.broadcast_to(value(ctx) / norm, (len(points),))

        self.sampler = sampler(pdf, names, density, self.order, generator())

    def event(self, remaining: int) -> dict[str, float]:
        point = self.sampler.generate(remaining)
        return {one.GetName(): float(v) for one, v in zip(self.order, point, strict=False)}

    def events(self, count: int) -> dict[str, Any] | None:
        """All ``count`` events, a column for each observable, from a sampler that can make
        them together - ``None`` from one whose events each depend on how the last went."""
        many = getattr(self.sampler, "generate_many", None)
        if many is None:
            return None
        points = many(count)
        return {one.GetName(): points[:, i] for i, one in enumerate(self.order)}

    @property
    def resample_ratio(self) -> float:
        return float(getattr(self.sampler, "resample_ratio", 1.0))


def context_for(
    pdf: Any, names: frozenset[str], conditional: frozenset[str] | None = None
) -> Context:
    """The context RooFit would make for ``pdf`` to generate ``names``, given ``conditional``
    ones."""
    make = getattr(pdf, "gen_context", None)
    if make is not None:
        return make(names)  # type: ignore[no-any-return]
    code = pdf.generator_code(names) if hasattr(pdf, "generator_code") else 0
    if code:
        return DirectContext(pdf, names, code)
    if conditional is not None:
        from .acceptreject import AcceptRejectContext

        return AcceptRejectContext(pdf, names, conditional)
    direct = _direct_part(pdf, names)
    if direct is not None:
        return MixedContext(pdf, names, *direct)
    return NumericContext(pdf, names)


def _direct_part(pdf: Any, names: frozenset[str]) -> tuple[frozenset[str], int] | None:
    """``getGenerator`` over the observables safe to draw directly: the first the density can
    draw itself - ``x`` of a Gaussian whose mean is a function of ``y`` - and its code."""
    return _direct_among(pdf, names) if len(names) > 1 else None


def _direct_among(pdf: Any, names: frozenset[str]) -> tuple[frozenset[str], int] | None:
    if not hasattr(pdf, "generator_code"):
        return None
    for one in pdf.leaves():
        own = frozenset([one.GetName()])
        if one.GetName() in names and _direct_safe(pdf, one.GetName()):
            code = pdf.generator_code(own)
            if code:
                return own, code
    return None


def _direct_safe(pdf: Any, name: str) -> bool:
    """``isDirectGenSafe``: a server of the density itself, and of nothing else it serves."""
    servers = pdf.servers()
    mine = [one for one in servers if one.GetName() == name]
    return bool(mine) and not any(
        name in one.dependents() for one in servers if one.GetName() != name
    )


class MixedContext(Context):
    """``RooGenContext`` drawing some observables itself and the rest numerically: TFoam over
    the rest, by the density integrated over the direct ones, then the density's own draw."""

    def __init__(self, pdf: Any, names: frozenset[str], direct: frozenset[str], code: int) -> None:
        from ..integration import announce
        from .samplerconfig import sampler

        super().__init__(pdf, names)
        self.code, self.direct = code, direct
        self.order = sampled(pdf, names, direct)
        keys = [one.GetName() for one in self.order]
        announce(pdf, names, normalising=True)  # the accept-reject function's own integral

        def density(points: Any) -> Any:
            ctx = {key: points[:, i] for i, key in enumerate(keys)}
            return np.broadcast_to(pdf.fraction(direct, ctx, names, None), (len(points),))

        self.sampler = sampler(pdf, names - direct, density, self.order, generator())

    def event(self, remaining: int) -> dict[str, float]:
        found = {
            one.GetName(): float(v)
            for one, v in zip(self.order, self.sampler.generate(remaining), strict=False)
        }
        for one in self.order:
            one.load_value(found[one.GetName()])
        found.update(self.pdf.generate_event(self.code, generator()))
        return found

    @property
    def resample_ratio(self) -> float:
        return float(getattr(self.sampler, "resample_ratio", 1.0))


def _factor_context(factor: Any, own: frozenset[str], given: frozenset[str]) -> Context:
    """A factor's own ``RooGenContext``, which normalises its copy of the factor as the top
    context does its density: twice. A factor of categories alone, conditional on what other
    factors draw, is sampled by accept/reject over its own and those - at each event's."""
    from ..integration import announce

    for _ in range(2):
        announce(factor, own, normalising=True)
    variables = [one for one in factor.leaves() if one.GetName() in own]
    if given and all(hasattr(one, "lookupIndex") for one in variables):
        from .acceptreject import AcceptRejectContext

        label = f"{factor.GetName()}_Int[]_Norm[{','.join(sorted(own))}]"
        return AcceptRejectContext(factor, own, given, label)
    return context_for(factor, own)


def _alone(product: Any, factor: Any, own: frozenset[str]) -> frozenset[str]:
    """``RooProdPdf::isDirectGenSafe``: what no other factor depends on, nor any part of this."""
    others = [one.dependents() for one in product.pdfs if one is not factor]
    alone = own.difference(*others)
    return frozenset(name for name in alone if _direct_safe(factor, name))


def _drawn_alone(safe: list[tuple[Any, frozenset[str]]]) -> Iterator[tuple[Any, Any, int]]:
    """Each factor that can draw some of what is safe to ask of it: what, and by which code."""
    for factor, names in safe:
        part = _direct_among(factor, names)
        if part is not None:
            yield factor, *part


def _together_context(product: Any, own: frozenset[str]) -> Context:
    """``RooGenContext`` of the factors that share an observable, as a product by themselves:
    what one factor alone depends on and can draw is drawn by it, the rest numerically first."""
    safe = [(factor, _alone(product, factor, own)) for factor in product.pdfs]
    parts = list(_drawn_alone(safe))
    product.drawing = tuple((factor, code) for factor, _, code in parts)
    drawn = frozenset().union(*(names for _, names, _ in parts))
    made = _by_parts(product, own, drawn, [names for _, names in safe])
    for _ in range(2):  # the accept-reject function, and the sampler's copy of it
        product.announce_integral(drawn, own)
    return made


def _by_parts(
    product: Any, own: frozenset[str], drawn: frozenset[str], safe: list[frozenset[str]]
) -> Context:
    """The context that has ``drawn`` drawn by the factors - or, with nothing drawn so, what a
    factor was asked for and could not draw after the rest."""
    if drawn:
        return MixedContext(product, own, drawn, 1)
    return NumericContext(product, own, frozenset().union(*safe))


def _in_turn(pdf: Any, names: frozenset[str]) -> Iterator[tuple[Any, frozenset[str]]]:
    """The product's terms, each after those that draw what it is conditional on, and what it
    is given of them."""
    done: frozenset[str] = frozenset()
    waiting = [(term, (term.dependents() & names) - term.own) for term in terms(pdf, names)]
    while waiting:
        ready = [one for one in waiting if not one[1] - done] or waiting[:]
        for term, imports in ready:
            yield term, imports & done
            done |= term.own
        waiting = [one for one in waiting if all(one is not made for made in ready)]


class ProductContext(Context):
    """``RooProdGenContext``: each factor draws its own observables, those it is conditional on
    first."""

    def __init__(self, pdf: Any, names: frozenset[str]) -> None:
        super().__init__(pdf, names)
        self.parts: list[Context] = []
        for term, given in _in_turn(pdf, names):
            if len(term.pdfs) > 1:
                self.parts.append(_together_context(pdf.of_factors(term.pdfs), term.own))
            elif term.own:
                self.parts.append(_factor_context(term.pdfs[0], term.own, given))

    def event(self, remaining: int) -> dict[str, float]:
        found: dict[str, float] = {}
        for part in self.parts:
            drawn = part.event(remaining)
            for name, value in drawn.items():
                self.pdf.variable(name).load_value(value)
            found.update(drawn)
        return found


class SumContext(Context):
    """``RooAddGenContext``: a uniform draw picks the component, which draws the event."""

    def __init__(self, pdf: Any, names: frozenset[str]) -> None:
        super().__init__(pdf, names)
        ordered = list(getattr(names, "order", names))
        self.parts: list[tuple[Context | None, list[Any]]] = []
        for component in pdf.pdfs:
            known = component.dependents()
            own = Asked(one for one in ordered if one in known)
            missing = [self.pdf.variable(one) for one in ordered if one not in known]
            self.parts.append((context_for(component, own) if own else None, missing))

    def event(self, remaining: int) -> dict[str, float]:
        shares = [
            float(np.asarray(c).reshape(-1)[0]) for c in self.pdf.coefficients({}, self.names)
        ]
        draw = generator().Rndm()
        low = 0.0
        for share, (part, missing) in zip(shares, self.parts, strict=False):
            if low < draw < low + share:
                found = {} if part is None else part.event(remaining)
                if missing:
                    from .generate import _uniform

                    found.update({one.GetName(): _uniform(one) for one in missing})
                return found
            low += share
        return self.event(remaining)  # pragma: no cover - a draw exactly on a threshold: redrawn
