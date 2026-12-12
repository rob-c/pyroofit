"""``RooStats::BernsteinCorrection``: a density bent to the data by as few polynomials as do it.

A nominal model that does not quite describe the data is multiplied by a polynomial in the
Bernstein basis, whose coefficients are fitted with it; each round adds a degree, and the
rounds end when the likelihood gains no more from another than chance would give. Twice the
gain follows a chi-square of one degree of freedom when the term was not needed (Wilks), so
the tolerance given is the probability of adding one term too many.

:meth:`BernsteinCorrection.CreateQSamplingDist` checks that claim with toys: what the gain
from the last degree, and from one more, is distributed as when the data are the model's.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from pymaths.tails import prob

from pyroofit.messages import ERROR, FATAL, INFO, PROGRESS, SERVICE, log
from pyroofit.pdfs.basic import RooBernstein
from pyroofit.pdfs.effprod import RooEffProd
from pyroofit.printing import g
from pyroofit.variables import RooRealVar

from .calculators import _default_print_level

__all__ = ["BernsteinCorrection"]


class _Model(NamedTuple):
    """What a correction works on: the observable, the density to correct, and the events."""

    x: Any
    nominal: Any
    data: Any


class BernsteinCorrection:
    """Multiplies a density by Bernstein polynomials until the data ask for no more."""

    def __init__(self, tolerance: float = 0.05) -> None:
        self._tolerance = float(tolerance)
        self._max_degree = 10
        self._max_correction = 100.0

    def SetMaxCorrection(self, maxCorr: float) -> None:
        """The largest any coefficient may become, the first being fixed at one."""
        self._max_correction = float(maxCorr)

    def SetMaxDegree(self, maxDegree: int) -> None:
        """The degree to stop at whatever the data ask for."""
        self._max_degree = int(maxDegree)

    # -- the correction ------------------------------------------------------------------

    def ImportCorrectedPdf(self, wks: Any, nominalName: str, varName: str, dataName: str) -> int:
        """Put the corrected density, ``corrected``, in the workspace: the degree it took, or -1."""
        model = self._model(wks, nominalName, varName, dataName, "or dataset - return -1 ")
        if model is None:
            return -1
        told = "BernsteinCorrection::ImportCorrectedPdf -  Doing initial Fit with nominal model "
        log(None, PROGRESS, "Eval", told)
        fitted = _fit(model.nominal, model.data)
        if fitted.status() != 0:
            _failed("nominal model failed - exit")
            return -1
        corrected, steps = self._climb(model, fitted.minNll())
        if corrected is None:
            _failed("corrected model failed")
            return -1
        wks.Import(corrected)
        title = "Bernstein Correction Log --------"
        log(None, INFO, "Eval", f"------ Begin {title}\n{''.join(steps)}------ End {title}",
            flush=False)  # fmt: skip
        return len(steps)

    def _climb(self, model: _Model, last: float) -> tuple[Any, list[str]]:
        """Add degrees while each is worth it: the last correction, and a line for every fit."""
        coefficients = [self._coefficient(0)]
        # The density is normalised, so the polynomial's scale is nobody's: the first sets it.
        coefficients[0].setConstant(True)
        steps: list[str] = []
        while True:
            coefficients.append(self._coefficient(len(coefficients)))
            corrected = _corrected(model, coefficients)
            fitted = _fit(corrected, model.data)
            if fitted.status() != 0:
                return None, steps
            degree, best = len(coefficients) - 1, fitted.minNll()
            q = 2 * (last - best)
            chance = prob(q, 1)
            steps.append(f"degree = {degree} -log L({degree - 1}) = {g(last)} "
                         f"-log L({degree}) = {g(best)} q = {g(q)} "
                         f"P(chi^2_1 > q) = {g(chance)}\n")  # fmt: skip
            if chance >= self._tolerance or degree >= self._max_degree:
                return corrected, steps
            last = best

    def _coefficient(self, degree: int) -> RooRealVar:
        return RooRealVar(f"c_{degree}", "Bernstein basis poly coefficient", 1.0, 0.0,
                          self._max_correction)  # fmt: skip

    def _model(self, wks: Any, nominal: str, var: str, data: str, told: str) -> _Model | None:
        found = _Model(wks.var(var), wks.pdf(nominal), wks.data(data))
        if None in found:
            log(None, ERROR, "InputArguments", f"Error:  wrong name for pdf or variable {told}")
            return None
        return found

    # -- what chance gives ---------------------------------------------------------------

    def CreateQSamplingDist(self, wks: Any, nominalName: str, varName: str, dataName: str,
                            samplingDist: Any, samplingDistExtra: Any, degree: int,
                            nToys: int = 500) -> None:  # fmt: skip
        """Fill two histograms with twice the likelihood's gain in each of ``nToys`` toys: from
        the last degree of a correction of ``degree``, and from one more."""
        from pyroofit.data.datahist import RooDataHist
        from pyroofit.pdfs.histpdf import RooHistPdf

        model = self._model(wks, nominalName, varName, dataName, "or dataset ! ")
        if model is None:
            return
        every = [self._coefficient(i) for i in range(int(degree) + 2)]
        corrections = [_corrected(model, every[:count], ending)
                       for count, ending in ((int(degree), "Null"), (int(degree) + 1, ""),
                                             (int(degree) + 2, "Extra"))]  # fmt: skip
        log(None, INFO, "Generation", "made pdfs, make toy generator")
        binned = RooDataHist("dataHist", "", [model.x], model.data)
        source = RooHistPdf("toyGen", "", [model.x], binned)
        level, before = _default_print_level() - 1, SERVICE.globalKillBelow()
        if level < 0:
            SERVICE.setGlobalKillBelow(FATAL)
        for toy in range(int(nToys)):
            log(None, PROGRESS, "Generation", f"on toy {toy}")
            events = source.generate([model.x], model.data.numEntries())
            # ROOT fits the correction first and those either side of it after: each starts
            # where the one before left the coefficients they share.
            this, fewer, more = (_fit(corrections[i], events).minNll() for i in (1, 0, 2))
            samplingDist.Fill(2 * (fewer - this))
            samplingDistExtra.Fill(2 * (this - more))
            if level > 0:
                log(None, INFO, "Eval",
                    f"NLL Results: null {g(fewer)} ref = {g(this)} extra{g(more)}")  # fmt: skip
        SERVICE.setGlobalKillBelow(before)


def _corrected(model: _Model, coefficients: list[Any], ending: str = "") -> RooEffProd:
    """The nominal density times the polynomial of these coefficients."""
    poly = RooBernstein(f"poly{ending}", "Bernstein poly", model.x, list(coefficients))
    return RooEffProd(f"corrected{ending}", "", model.nominal, poly)


def _fit(pdf: Any, data: Any) -> Any:
    return pdf.fitTo(data, Save=True, Minos=False, Hesse=False,
                     PrintLevel=_default_print_level() - 1)  # fmt: skip


def _failed(what: str) -> None:
    log(None, ERROR, "Fitting",
        f"BernsteinCorrection::ImportCorrectedPdf  - Error fit with {what}")  # fmt: skip
