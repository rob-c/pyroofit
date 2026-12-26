"""Factors of a product that share an observable, normalised together: ``RooGenProdProj``.

``PROD::m(f, g)`` of ``f(x, y)`` and ``g(y)`` is not ``f g`` normalised factor by factor: the two
share ``y``, so what is a density is ``f g`` over the integral of ``f g``. RooFit writes that term
of the product as ``GENPROJ_[f_X_g]_Norm[x,y]``, a ratio of two integrals of the factors as they
are, each made the same way: an observable only one factor depends on is integrated by that factor
if it has a closed form, and the product of what that leaves is integrated over the rest.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..collections import as_list
from ..functions import RooProduct
from ..integral import RooRealIntegral
from ..integration import closed_names
from ..real import Context, RooAbsReal

__all__ = ["Named", "RooGenProdProj", "over", "own_name", "term_name"]

#: What an object is called in a name made of it: its own name, or ``createCdf``'s for its copy.
Named = Callable[[Any], str]


def own_name(one: Any) -> str:
    return str(one.GetName())


def over(pdfs: list[Any], names: frozenset[str], rng: Any = None, named: Named = own_name) -> str:
    """``[x,y|signal]``: the variables ``names`` of ``pdfs`` sorted by name, as
    ``integralNameSuffix`` writes a set."""
    variables = {one.GetName(): one for pdf in pdfs for one in pdf.leaves()}
    order = ",".join(named(variables[name]) for name in sorted(names))
    return f"[{order}{f'|{rng}' if rng else ''}]"


def term_name(
    pdfs: list[Any], iset: frozenset[str], nset: frozenset[str], rng: Any, named: Named
) -> str:
    """``makeRGPPName``: ``GENPROJ_[f_X_g]_Int[y|signal]_Norm[x,y]``."""
    whole = f"_Int{over(pdfs, iset, rng, named)}" if iset else ""
    return f"GENPROJ_[{'_X_'.join(map(named, pdfs))}]{whole}_Norm{over(pdfs, nset, None, named)}"


class RooGenProdProj(RooAbsReal):
    """The integral over ``iset`` of the product of ``pdfs``, over its integral over ``nset``."""

    def __init__(
        self,
        name: Any = "",
        title: Any = "",
        pdfs: Any = None,
        iset: Any = None,
        nset: Any = None,
        config: Any = None,
        rangeName: Any = None,
    ) -> None:
        del config, rangeName
        items = as_list(pdfs)
        iset_names = frozenset(one.GetName() for one in as_list(iset))
        nset_names = frozenset(one.GetName() for one in as_list(nset))
        self._setup(str(name), str(title), items, iset_names, nset_names, None, None)

    @classmethod
    def _internal(
        cls,
        pdfs: list[Any],
        iset: frozenset[str],
        nset: frozenset[str],
        rng: Any,
        norm_rng: Any,
    ) -> RooGenProdProj:
        """The constructor the product-projection cache uses, with RooFit's own name."""
        name = term_name(pdfs, iset, nset, rng, own_name)
        made = cls.__new__(cls)
        made._setup(name, name, pdfs, iset, nset, rng, norm_rng)
        return made

    def _setup(
        self,
        name: str,
        title: str,
        pdfs: list[Any],
        iset: frozenset[str],
        nset: frozenset[str],
        rng: Any,
        norm_rng: Any,
    ) -> None:
        super().__init__(name, title)
        self.pdfs = self._list_proxy("compSetN", pdfs)
        self.numerator = _made(f"{name}_numerator", pdfs, iset, rng)
        self.denominator = _made(f"{name}_denominator", pdfs, nset, norm_rng)

    def compute(self, ctx: Context) -> Any:
        return self.numerator.compute(ctx) / self.denominator.compute(ctx)


def _made(name: str, pdfs: list[Any], names: frozenset[str], rng: Any) -> Any:
    """``makeIntegral``: what the factors give in closed form, and the rest of it numerically."""
    alone = frozenset(one for one in names if sum(one in pdf.dependents() for pdf in pdfs) == 1)
    parts, left = [], names
    for pdf in pdfs:
        mine = alone & pdf.dependents()
        closed = closed_names(pdf, mine, rng) if mine else mine
        parts.append(RooRealIntegral._internal(pdf, closed, None, rng) if closed else pdf)
        left -= closed
    product = RooProduct(f"{name}_Range[{rng}]" if rng else name, "product", parts)
    return RooRealIntegral._internal(product, left, None, rng) if left else product
