"""``RooProdPdf``: a product of densities - of independent observables, or conditional ones.

``RooProdPdf("p", "p", [gx, gy])`` is ``gx(x) gy(y)``, each factor
normalised over its own observables, so the product needs no normalisation
of its own. ``Conditional(model, y)`` makes a factor a density of ``y``
only, given the others: normalised over ``y`` alone. Factors that share an
observable are normalised together, numerically, as RooFit must.

Generating from a product draws each factor's observables from that
factor, the factors a conditional one depends on first
(``RooProdGenContext``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..cmdargs import RooCmdArg
from ..collections import as_list
from ..pdf import CAN_BE_EXTENDED, CAN_NOT_BE_EXTENDED, RooAbsPdf
from ..real import Context
from . import prodcond
from .genprodproj import own_name

__all__ = ["RooProdPdf"]


def _factors(args: tuple[Any, ...]) -> tuple[list[Any], dict[str, tuple[frozenset[str], bool]]]:
    """The factors, and for each conditional one its normalised observables and which way round."""
    pdfs: list[Any] = []
    conditional: dict[str, tuple[frozenset[str], bool]] = {}
    for arg in args:
        if not isinstance(arg, RooCmdArg):
            _add_new(pdfs, as_list(arg))
        elif arg.name == "Conditional":
            chosen = as_list(arg.value(0))
            observables = frozenset(one.GetName() for one in as_list(arg.value(1)))
            conditional.update(
                {p.GetName(): (observables, bool(arg.value(2, False))) for p in chosen}
            )
            _add_new(pdfs, chosen)
    return pdfs, conditional


def _add_new(pdfs: list[Any], more: list[Any]) -> None:
    """``more`` added to ``pdfs``, but those already in it."""
    pdfs.extend(p for p in more if all(p is not q for q in pdfs))


def _ordered(args: tuple[Any, ...]) -> dict[str, tuple[str, ...]]:
    """Each ``Conditional`` factor's observables, by the factor's name, in the order given."""
    conditional = [a for a in args if isinstance(a, RooCmdArg) and a.name == "Conditional"]
    return {p.GetName(): tuple(one.GetName() for one in as_list(a.value(1)))
            for a in conditional for p in as_list(a.value(0))}  # fmt: skip


#: Whether evaluating a product marks its factors: not while a file is being written, whose
#: values ROOT takes as they are and these are worked out for.
MARKING = [True]


@contextmanager
def unmarked() -> Iterator[None]:
    """Evaluate products without marking their factors as terms."""
    before, MARKING[0] = MARKING[0], False
    try:
        yield
    finally:
        MARKING[0] = before


def _part_of(
    pdf: Any, part: frozenset[str], ctx: Context, nset: frozenset[str], ranges: tuple[Any, Any]
) -> Any:
    """A factor integrated over its ``part`` of the variables, or its value if it has none."""
    rng, norm_rng = ranges
    if part:
        return pdf.fraction(part, ctx, nset, rng, norm_rng)
    return pdf.value(ctx, nset, norm_rng)


class RooProdPdf(RooAbsPdf):
    """A product of densities."""

    #: A product generates each factor in a context of its own, which announces the integral it
    #: normalises that factor through - so the copy a generator makes of the product itself has
    #: none to announce, as RooFit's own product is silent while it sets up to generate.
    factors_announce_themselves = True

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: the product jumps wherever one of its factors does."""
        from ..real import merge_hints

        return merge_hints(one.plot_sampling_hint(name, xlo, xhi) for one in self.pdfs)

    def __init__(self, name: Any, title: Any = "", *args: Any, **kwargs: Any) -> None:
        from ..cmdargs import make

        super().__init__(name, title)
        args = args + tuple(make(key, value) for key, value in kwargs.items())  # Conditional=(...)
        numbers = [a for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)]
        pdfs, self._conditional = _factors(
            tuple(a for a in args if a not in numbers or isinstance(a, bool))
        )
        #: Each conditional factor's observables in the order they were given, for printing.
        self._ordered = _ordered(args)
        self._cutoff = float(numbers[0]) if numbers else 0.0
        self.pdfs = self._list_proxy("!pdfs", pdfs)

    def factor_nset(self, pdf: Any, nset: frozenset[str]) -> frozenset[str]:
        """What ``pdf`` is normalised over within ``nset``: all of it, or its conditional part -
        but all of it again for one given ``|y`` of which ``nset`` has nothing but ``y``."""
        mine = frozenset(nset & pdf.dependents())
        found = self._conditional.get(pdf.GetName())
        if found is None:
            return mine
        observables, reverse = found
        return frozenset((mine - observables or mine) if reverse else mine & observables)

    def _factorizes(self, nset: frozenset[str]) -> bool:
        seen: set[str] = set()
        for pdf in self.pdfs:
            mine = self.factor_nset(pdf, nset)
            if seen & mine:
                return False
            seen |= mine
        return True

    def compute(self, ctx: Context) -> Any:
        found: Any = 1.0
        for pdf in self.pdfs:
            found = found * self._single(pdf).compute(ctx)
        return found

    @staticmethod
    def _single(pdf: Any) -> Any:
        """``processProductTerm``'s case IVb, a density that is a term by itself and is not
        integrated: marked as one, which a workspace written afterwards carries."""
        if MARKING[0]:
            pdf._strings["PROD_TERM_TYPE"] = "IVb"
        return pdf

    def _boxes(self, nset: frozenset[str], rng: Any) -> bool:
        """Whether ``rng`` is several ranges over more than one factor's observables.

        Two boxes in ``x`` and ``y`` - rf312's side bands - are no range in
        ``x`` times one in ``y``: the product is normalised over their union
        as a whole, not factor by factor.
        """
        if rng is None or "," not in str(rng):
            return False
        return sum(1 for pdf in self.pdfs if self.factor_nset(pdf, nset)) > 1

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        if not nset:
            return self.compute(ctx)
        nset = frozenset(nset)
        if self._boxes(nset, rng):
            return super().value(ctx, nset, rng)
        if not self._factorizes(nset):
            return prodcond.value(self, ctx, nset, rng)
        found: Any = 1.0
        for pdf in self.pdfs:
            mine = self.factor_nset(pdf, nset)
            if mine:  # a factor of none of the observables - a constraint - is left out
                found = found * self._single(pdf).value(ctx, mine, rng)
        return found

    def constraint_terms(
        self, observables: frozenset[str], params: list[Any], strip: bool
    ) -> list[Any]:
        """``getConstraints``: the factors of none of the observables, but of the parameters -
        of those the other factors have too, unless the parameters were named."""
        names = {one.GetName() for one in params}
        found = []
        for pdf in self.pdfs:
            mine = pdf.dependents()
            if not mine & observables and mine & names:
                others = frozenset().union(*(q.dependents() for q in self.pdfs if q is not pdf))
                if not strip or mine & names & others:
                    found.append(pdf)
        return found

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        nset = frozenset(nset or ())
        if self._boxes(nset, norm_rng):
            return super().fraction(names, ctx, nset, rng, norm_rng)
        if rng and "," in str(rng):  # a product of sums is not a sum of products: part by part
            return sum(
                self.fraction(names, ctx, nset, part, norm_rng)
                for part in str(rng).split(",")
                if part
            )
        if self._conditional or not self._factorizes(nset):
            return prodcond.fraction(self, frozenset(names), ctx, nset, rng, norm_rng)
        return self._apart(names, ctx, nset, (rng, norm_rng))

    def _apart(
        self, names: frozenset[str], ctx: Context, nset: frozenset[str], ranges: tuple[Any, Any]
    ) -> Any:
        """The factors each integrated by itself, multiplied."""
        found: Any = 1.0
        for pdf, mine in self._taking_part(nset):
            found = found * _part_of(pdf, names & mine, ctx, mine, ranges)
        return found

    def _taking_part(self, nset: frozenset[str]) -> list[tuple[Any, frozenset[str]]]:
        """The factors and what each is normalised over, less - as the value leaves them out -
        those of none of ``nset``; every factor, if there is no ``nset``."""
        mine = [(pdf, self.factor_nset(pdf, nset)) for pdf in self.pdfs]
        return [one for one in mine if one[1] or not nset]

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """A product of factors of separate observables integrates factor by factor - with
        conditional
        factors, all but the variables some factor is conditional on and must be integrated with."""
        names = frozenset(names)
        if self._conditional and self._factorizes(names):
            return names - prodcond.joint_names(self, names, names)
        if self._conditional or not self._factorizes(names):
            return frozenset()
        return names

    def _announce_norm(self, names: frozenset[str]) -> None:
        """A product normalises term by term: each factor's integral over its part of ``names``,
        said as the factor makes it, and that of the factors normalised together."""
        self._say_normalised(prodcond.terms(self, frozenset(names)), None)

    def _say_normalised(self, split: list[prodcond.Term], rng: Any, copied: bool = False) -> None:
        """Say the normalisation of each term: those not made before, unless this is ``copied``,
        whose copy has none."""
        from ..integration import announce

        for term in split:
            if len(term.pdfs) > 1:
                if copied or self._first_time((tuple(id(one) for one in term.pdfs), term.own)):
                    prodcond.say_together(self, term)
            elif copied and term.own:
                announce(term.pdfs[0], term.own, rng)
            elif term.own:
                term.pdfs[0]._announce_norm(term.own)

    def announce_made(
        self, names: frozenset[str], nset: frozenset[str], rng: Any = None, copied: bool = False
    ) -> None:
        """Say what making the integral over ``names``, normalised over ``nset``, evaluates - the
        density, normalised - and first the factors integrated over a part of their own alone,
        for whose own integrals they are evaluated before."""
        split = prodcond.terms(self, frozenset(nset))
        partly = [bool(prodcond.partly(term, names, rng)) for term in split]
        early = [term for term, has in zip(split, partly, strict=True) if has]
        rest = [term for term, has in zip(split, partly, strict=True) if not has]
        self._say_normalised([*early, *rest], None, copied)

    def announce_inner(self, names: frozenset[str], rng: Any) -> bool:
        """A product's integral is its terms': each factor's integral over its part, said as
        each is made - by a plot's copy of the product, say. Whether that is all there is to
        say, as it is where factors are normalised together."""
        self._say_normalised(prodcond.terms(self, frozenset(names)), rng, copied=True)
        return prodcond.composite(self, names)

    def announce_projection(self, names: frozenset[str], nset: frozenset[str]) -> bool:
        """Say the integrals a plot projection over ``names`` makes of the terms together, if it
        makes any."""
        return self.announce_integral(names, nset)

    def announce_integral(
        self, names: frozenset[str], nset: frozenset[str], rng: Any = None, named: Any = own_name
    ) -> bool:
        """Say the numerical integrals that the product's over ``names``, normalised over
        ``nset``, is made of, if it is not made factor by factor."""
        return prodcond.announce(self, frozenset(names), frozenset(nset), rng, named)

    def announce_once(self, names: frozenset[str], nset: frozenset[str], rng: Any = None) -> bool:
        """:meth:`announce_integral`, of integrals made of this product itself and not of a copy:
        it keeps them, and says them the first time alone."""
        if self._first_time((frozenset(names), frozenset(nset), rng)):
            return self.announce_integral(names, nset, rng)
        return True

    def announce_cdf(self, names: frozenset[str], named: Any) -> None:
        """Say the integral that making ``createCdf``'s copy of the product makes."""
        self.announce_integral(frozenset(), names, None, named)

    def announce_compiled(self, names: frozenset[str], rng: Any) -> None:
        """Say what a likelihood's copy of the product makes: where factors share an observable,
        each is normalised by itself first, and those that do then together."""
        from ..integration import announce

        if rng is not None or not prodcond.composite(self, names):
            super().announce_compiled(names, rng)
            return
        own = {id(pdf): self.factor_nset(pdf, names) for pdf in self.pdfs}
        for pdf in reversed(self.pdfs):
            announce(pdf, own[id(pdf)])

        def named(one: Any) -> str:
            if id(one) not in own:
                return own_name(one)
            return str(one.normalized_name([self.variable(name) for name in own[id(one)]]))

        prodcond.announce(self, frozenset(), names, None, named)

    def normalized_name(self, observables: Any, rng: Any = None) -> str:
        """A product normalises itself, factor by factor - ``selfNormalized``: its own name."""
        return self._name

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        if self._conditional:
            return prodcond.fraction(self, names, ctx, names, rng)
        found: Any = 1.0
        for pdf in self.pdfs:
            part = names & pdf.dependents()
            found = found * (pdf.integrate(part, ctx, rng) if part else pdf.compute(ctx))
        return found

    # -- extended and generation --------------------------------------------------

    def _extended(self) -> Any:
        return next((pdf for pdf in self.pdfs if pdf.canBeExtended()), None)

    def extendMode(self) -> int:
        return CAN_BE_EXTENDED if self._extended() is not None else CAN_NOT_BE_EXTENDED

    def expected(self, nset: Any, rng: Any = None, fit: bool = False) -> float:
        found = self._extended()
        return 0.0 if found is None else float(found.expected(nset, rng, fit))

    def isBinnedDistribution(self, obs: Any = None) -> bool:
        """Binned when every factor that depends on ``obs`` is."""
        from .histfactory import _binned

        return _binned(list(self.pdfs), obs)

    #: What :meth:`generate_event` draws, of factors normalised together: each with its code.
    drawing: tuple[tuple[Any, int], ...] = ()

    def of_factors(self, pdfs: list[Any]) -> RooProdPdf:
        """The product of some of the factors, each as conditional in it as it is here."""
        name = "_X_".join(pdf.GetName() for pdf in pdfs)
        made = RooProdPdf(name, name, pdfs)
        wanted = {pdf.GetName() for pdf in pdfs}
        made._conditional = {k: v for k, v in self._conditional.items() if k in wanted}
        return made

    def factor_by_factor(self, names: frozenset[str]) -> bool:
        """Whether each factor is normalised over ``names`` by itself, all of them it has."""
        return not prodcond.composite(self, names)

    def generated_by_terms(self, names: frozenset[str]) -> bool:
        """Whether no integral of the product itself is made to generate ``names``."""
        return prodcond.composite(self, names)

    def generate_event(self, code: int, rng: Any) -> dict[str, float]:
        found: dict[str, float] = {}
        for factor, own in self.drawing:
            found.update(factor.generate_event(own, rng))
        return found

    def gen_context(self, names: frozenset[str]) -> Any:
        from ..generation.contexts import ProductContext

        return ProductContext(self, names)

    def pdfList(self) -> Any:
        return self.pdfs

    def state_word(self) -> str:
        return "Dirty"

    def printMetaArgs(self) -> str:
        """``RooProdPdf::printMetaArgs``: ``a * b(x) * c|y`` - each factor, and what a
        conditional one is normalised over, ``(x)``, or conditional on, ``|y``."""
        parts = []
        for pdf in self.pdfs:
            found = self._conditional.get(pdf.GetName())
            names = self._ordered.get(pdf.GetName(), ())
            if found is None or not names:
                parts.append(pdf.GetName())
            elif found[1]:
                parts.append(f"{pdf.GetName()}|{','.join(names)}")
            else:
                parts.append(f"{pdf.GetName()}({','.join(names)})")
        return " * ".join(parts) + " "
