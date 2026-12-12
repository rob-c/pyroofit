"""``RooMultiPdf``: one of several densities, chosen by a category's index.

The tutorial that needs it (``rf619_discrete_profiling``) fits a model whose
shape is one of two, then the other, and asks for a profile over which one it
was - so the density has to *be* the selected one, not a mixture: its value,
its normalisation and its parameters are the selected density's own, and the
index category is what says which.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

from ..pdf import RooAbsPdf
from ..real import Context
from ..variables import RooConstVar

__all__ = ["RooMultiPdf"]


class PenaltyScheme(IntEnum):
    """How a density's free parameters are charged for."""

    PVAL = 0
    AIC = 1


class RooMultiPdf(RooAbsPdf):
    """``RooMultiPdf``: the density the index category selects, from a list of them."""

    #: ``RooMultiPdf::PVAL`` and ``AIC``.
    PenaltyScheme = PenaltyScheme
    PVAL, AIC = PenaltyScheme.PVAL, PenaltyScheme.AIC

    def __init__(self, name: Any, title: Any, index: Any, pdfList: Any) -> None:
        super().__init__(name, title)
        from ..collections import as_list

        self._pdfs = list(as_list(pdfList))
        if not self._pdfs:
            raise ValueError(
                "RooMultiPdf needs at least one density to choose between; "
                "an empty list has nothing to be the selected one."
            )
        # ROOT gives the index category one state per density, numbered in the order given,
        # so `pdfIndex.setIndex(i)` selects the i-th.
        for position in range(len(self._pdfs)):
            index.defineType(f"_pdf{position}", position)
        self._list_proxy("_pdfs", self._pdfs)
        self._corrections = self._list_proxy("_corrs", [_free_number(pdf) for pdf in self._pdfs])
        self._index = self._proxy("_index", index)
        self._factor = 0.5

    # --- which one is selected ----------------------------------------------

    def getCurrentIndex(self) -> int:
        """``getCurrentIndex``: the index category's state, as ROOT's ``int`` cast gives it."""
        return int(self._index.getIndex())

    def setCurrentIndex(self, index: int) -> bool:
        """``setCurrentIndex``: select another density by its index.

        Returns what ROOT's ``RooCategory::setIndex`` returns, which is its own
        backwards convention: ``False`` when the state was set, ``True`` when the
        index was not one of the category's states.
        """
        return bool(self._index.setIndex(int(index)))

    def getCurrentPdf(self) -> Any:
        """``getCurrentPdf``: the selected density itself."""
        return self._pdfs[self.getCurrentIndex()]

    def pdfList(self) -> list[Any]:
        """``pdfList``: every density it may be, in the order given."""
        return list(self._pdfs)

    getPdfList = pdfList

    def getNumPdfs(self) -> int:
        return len(self._pdfs)

    def getPdf(self, index: int) -> Any:
        return self._pdfs[int(index)]

    def indexCategory(self) -> Any:
        return self._index

    def servers(self) -> list[Any]:
        """The index first, as ROOT's client-server links have it: its proxy is made last, but
        the densities are only added once there is one."""
        return [self._index, *self._pdfs, *self._corrections]

    def connected_servers(self) -> list[Any]:
        """The selected density, and the index that says which one it is.

        Generation and normalisation walk a density's leaves to find what it depends
        on, so a density that *is* another has to answer with that one's - and with
        the index, which is a discrete parameter the model fits.
        """
        return [self.getCurrentPdf(), self._index]

    # --- a likelihood's penalty ----------------------------------------------

    def setCorrectionFactor(self, penalty: Any) -> None:
        """What each free parameter costs: a number, or Akaike's 1 or the p-value's 0.5."""
        if isinstance(penalty, PenaltyScheme):
            self._factor = 1.0 if penalty is PenaltyScheme.AIC else 0.5
        else:
            self._factor = float(penalty)

    def getCorrection(self) -> float:
        """``getCorrection``: the selected density's number of free parameters, when this was
        made, times the factor - so that the one with more has to earn them."""
        return self._factor * float(self._corrections[self.getCurrentIndex()].getVal())

    # --- being a density -----------------------------------------------------

    #: It makes no integral to normalise itself: the density selected is normalised.
    normalised_by_cache = True

    def _announce_norm(self, names: frozenset[str]) -> None:
        self.getCurrentPdf()._announce_norm(names)

    def announce_compiled(self, names: frozenset[str], rng: Any) -> None:
        for pdf in reversed(self._pdfs):
            pdf.announce_compiled(names, rng)

    def selfNormalized(self) -> bool:
        return True

    def compute(self, ctx: Context) -> Any:
        """The selected density's value."""
        return self.getCurrentPdf().compute(ctx)

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The selected density, which normalises itself."""
        return self.getCurrentPdf().value(ctx, nset, rng)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        return self.getCurrentPdf().fraction(names, ctx, nset, rng, norm_rng)

    def __repr__(self) -> str:
        return (f"<RooMultiPdf {self.GetName()!r} of {len(self._pdfs)} "
                f"at index {self.getCurrentIndex()}>")


def _free_number(pdf: Any) -> Any:
    """``conste = 2``: how many of the density's variables are not constant."""
    free = sum(not one.isConstant() for one in pdf.getVariables())
    return RooConstVar(f"const{pdf.GetName()}", "", free)
