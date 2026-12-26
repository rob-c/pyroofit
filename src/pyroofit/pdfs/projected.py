"""``RooProjectedPdf``: a density integrated over some of its observables, a density of the rest.

``pdf.createProjection(y)`` is ``RooProjectedPdf("pdf_Proj[y]", ..., pdf,
y)``: at each point, the integral of ``pdf`` over ``y`` - normalised, as
RooFit normalises it, over ``y`` and the observables it is asked of, each
factor of a product its own way - so the projection of ``f(x, y)`` onto
``x`` is ``Int f dy / Int f dx dy``, a density of ``x`` already.
"""

from __future__ import annotations

from typing import Any

from ..arg import _ServerList
from ..collections import as_list
from ..integration import announce, integral_name
from ..pdf import RooAbsPdf
from ..real import Context
from .genprodproj import own_name

__all__ = ["RooProjectedPdf", "projection"]


def _listed(names: frozenset[str]) -> str:
    return ",".join(sorted(names))


class RooProjectedPdf(RooAbsPdf):
    """``pdf`` integrated over ``intobs``."""

    def __init__(self, name: Any, title: Any, pdf: Any, intobs: Any) -> None:
        super().__init__(name, title)
        self.intpdf = self._proxy("!IntegratedPdf", pdf)
        self.projected_out = frozenset(one.GetName() for one in as_list(intobs))

    def _projected_flags(self) -> list[tuple[Any, bool, bool]]:
        """The underlying density's servers with the projected-out ones marked as shape.

        ``RooProjectedPdf`` exposes the underlying density as a neutral server and its
        own servers with the projected variables moved from the value list to the shape
        list, so a client that walks the graph sees they shape the density but not its
        value.
        """
        shapes: list[tuple[Any, bool, bool]] = []
        values: list[tuple[Any, bool, bool]] = []
        known = self.intpdf.value_servers()
        for server in self.intpdf.servers():
            shape = (
                server.GetName() in self.projected_out
                or bool(server.dependents() & self.projected_out)
            )
            value = any(server is one for one in known) and not shape
            if shape:
                shapes.append((server, False, True))
            elif value:
                values.append((server, True, False))
        return [(self.intpdf, False, False), *shapes, *values]

    def servers(self) -> list[Any]:
        return _ServerList(one for one, _, _ in self._projected_flags())

    def value_servers(self) -> list[Any]:
        return [one for one, value, _ in self._projected_flags() if value]

    def shape_servers(self) -> list[Any]:
        return [one for one, _, shape in self._projected_flags() if shape]

    def integrated_names(self) -> frozenset[str]:
        return self.projected_out

    def normalized_name(self, observables: Any, rng: Any = None) -> str:
        """``compileForNormSet``'s: a likelihood wraps the integral itself as a density."""
        over = self.projected_out | {one.GetName() for one in as_list(observables)}
        return (f"{integral_name(self.intpdf, self.projected_out, None)}_Norm"
                f"[{_listed(over)}]_wrapped_pdf")  # fmt: skip

    def announce_inner(self, names: frozenset[str], rng: Any) -> None:
        """The integrals a copy made to plot or to generate from is made of, said as each is: a
        product's over everything and then its projection, each joint or its factors' own - or
        the density's normalisation and then the projection itself."""
        self._announce_parts(frozenset(names) | self.projected_out, rng, copied=True)

    def _label(self, whole: frozenset[str]) -> str:
        return f"{integral_name(self.intpdf, self.projected_out, None)}_Norm[{_listed(whole)}]"

    def announce_compiled(self, names: frozenset[str], rng: Any) -> None:
        """A likelihood's copy is a ratio of two integrals, neither of them normalised."""
        whole = frozenset(names) | self.projected_out
        self._announce_projection(whole, rng, integral_name(self.intpdf, self.projected_out, None))

    def _announce_parts(self, whole: frozenset[str], rng: Any, copied: bool) -> None:
        """Of a product, what making the projection evaluates and then what it is made of - all
        of it, when a copy is ``copied``, which keeps none of the product's own."""
        pdf, out = self.intpdf, self.projected_out
        if not pdf.InheritsFrom("RooProdPdf"):
            self._announce_projection(whole, rng, self._label(whole))
            return
        pdf.announce_made(out, whole, rng, copied)
        (pdf.announce_integral if copied else pdf.announce_once)(out, whole, rng)

    def _announce_projection(self, whole: frozenset[str], rng: Any, label: str) -> None:
        if self.intpdf.InheritsFrom("RooProdPdf"):
            if not self.intpdf.announce_projection(self.projected_out, whole):
                factors = sorted(self.intpdf.pdfList(), key=self._stays)
                for factor in factors:  # those projected out first
                    announce(factor, whole & factor.dependents(), rng)
            return
        announce(self.intpdf, whole, rng)
        announce(self.intpdf, self.projected_out, rng, label=label, inner=False)

    def _stays(self, factor: Any) -> bool:
        return not self.projected_out & factor.dependents()

    def compute(self, ctx: Context) -> Any:
        """Its value of no observables, which is normalised too: over those projected out."""
        return self.value(ctx)

    def selfNormalized(self) -> bool:
        return True

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The density integrated over the variables projected out, normalised over them and
        ``nset`` - each factor of a product its own way, a conditional one over its own."""
        from .. import kernels

        whole = (frozenset(nset or ()) & self.intpdf.dependents()) | self.projected_out
        if kernels.active():
            # A likelihood's copy of a projection is a ratio of two integral nodes, and
            # the batch evaluator has no kernel for either: it fills their batches with
            # one evaluate() each, which reads the variables' own values, and the
            # observables' columns never reach the quadrature. What the ratio is at the
            # observables' own values is what every event of the batch sees.
            ctx = {}
        return self.intpdf.fraction(self.projected_out, ctx, whole, None)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        """The projection's integral over ``names`` in ``rng``: the density's over them and
        the variables projected out together."""
        whole = frozenset(nset or ()) | self.projected_out
        over = frozenset(names) | self.projected_out
        return self.intpdf.fraction(over, ctx, whole, rng, norm_rng)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return frozenset(names) & self.dependents()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        over = frozenset(names) | self.projected_out
        return self.intpdf.fraction(over, ctx, over, rng)

    def _told(
        self, names: frozenset[str], nset: Any, rng: Any = None, named: Any = own_name
    ) -> bool:
        """Say the integrals that the projection's over ``names`` are, if the density says its
        own: a product, whose integral is its terms'."""
        special = getattr(self.intpdf, "announce_integral", None)
        whole = (frozenset(nset) & self.intpdf.dependents()) | self.projected_out
        return special is not None and special(names | self.projected_out, whole, rng, named)

    def _announce_norm(self, names: frozenset[str]) -> None:
        """Its first evaluation's: the projection's own, of the density itself and not a copy -
        so of a product, which keeps its integrals, those it has not made before."""
        if self._first_time(names):
            whole = (names & self.intpdf.dependents()) | self.projected_out
            self._announce_parts(whole, None, copied=False)

    def announce_projection(self, names: frozenset[str], nset: frozenset[str]) -> bool:
        return self._told(names, nset)

    def announce_integral(
        self, names: frozenset[str], nset: frozenset[str], rng: Any = None, named: Any = own_name
    ) -> bool:
        return self._told(names, nset, rng, named)

    def announce_cdf(self, names: frozenset[str], named: Any) -> None:
        """``createCdf``'s copy: its integral over everything, twice, and the projection."""
        for _ in range(2):
            self._told(names, names, None, named)
        self._told(frozenset(), names, None, named)

    def printMetaArgs(self) -> str:
        return ""


def projection(pdf: Any, iset: Any) -> RooProjectedPdf:
    """``createProjection(iset)``: named ``pdf_Proj[y,z]``, as RooFit names it. What it is a
    function of is found by evaluating the density normalised over them, so that integral is
    made - and said, if it is a numerical one."""
    made = _named(pdf, iset)
    prepare = getattr(pdf, "prepare_projection", None)
    if prepare is not None:
        prepare(made.projected_out)
    elif pdf.InheritsFrom("RooProdPdf"):
        pdf._announce_norm(made.projected_out)
    else:
        announce(pdf, made.projected_out, inner=False)
    return made


def _named(pdf: Any, iset: Any) -> RooProjectedPdf:
    label = f"{pdf.GetName()}_Proj[{_listed(frozenset(one.GetName() for one in as_list(iset)))}]"
    return RooProjectedPdf(label, label, pdf, iset)
