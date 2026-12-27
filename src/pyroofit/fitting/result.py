"""``RooFitResult``: what a fit found - parameters before and after, errors, correlations, status.

``fitTo(data, Save())`` hands one back, and ``Print()`` prints it in
RooFit's table, ``Print("v")`` with the constant parameters and the
initial values beside the final ones, in ROOT's column widths and
``%12.4e`` numbers. The global correlations appear only once something has
asked for a correlation, as in ROOT, where they are made on first use.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..collections import RooArgList, RooArgSet, as_list
from ..matrix import TMatrixDSym
from ..messages import ERROR, log
from ..persisting import Written
from ..printing import RooPrintable, g, kClassName, kName, kValue
from ..variables import RooRealVar

__all__ = ["RooFitResult"]


#: ``kRed``, the colour of the error bars and the bounding box.
RED = 632
#: ``kBlue``, the colour of the correlation lines and their axes.
BLUE = 600
#: ``kDashed``, the style of the bounding box and the correlation lines.
DASHED = 2


#: ``covQual``'s words, as the table says them.
QUALITY = {
    -1: "Unknown, matrix was externally provided",
    0: "Not calculated at all",
    1: "Approximation only, not accurate",
    2: "Full matrix, but forced positive-definite",
    3: "Full, accurate covariance matrix",
}


def _global_cc(cov: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Minuit's global correlation coefficients: ``sqrt(1 - 1/(V_ii (V^-1)_ii))``."""
    if cov.size == 0:
        return np.zeros(0)
    try:
        inverse = np.linalg.inv(cov)
    except np.linalg.LinAlgError:  # a fit with no covariance: its matrix is all zeros
        return np.zeros(len(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        found = 1.0 - 1.0 / (np.diag(cov) * np.diag(inverse))
    return np.sqrt(np.clip(np.nan_to_num(found), 0.0, None))


def _constants(minimizer: Any) -> RooArgList:
    """Copies of the parameters held constant in the fit - as Minuit holds any category."""
    held = [p for p in minimizer.all_params if p.isConstant()] + minimizer.categories
    return RooArgList([p.clone(p.GetName()) for p in sorted(held, key=lambda p: p.GetName())])


def _floating_covariance(minimizer: Any) -> np.ndarray[Any, Any]:
    """Minuit's covariance of the floating parameters - zeros, if it has none."""
    minuit = minimizer.minuit
    index = [i for i, p in enumerate(minimizer.params) if not p.isConstant()]
    if minuit.covariance is None:
        return np.zeros((len(index), len(index)))
    return np.array(minuit.covariance, dtype=np.float64)[np.ix_(index, index)]


def _correlation_axis(start: tuple[float, float], end: tuple[float, float]) -> Any:
    """The ``TGaxis`` the ``A`` option puts beside a correlation line: -1 to +1, 502 ticks."""
    from pyroofit.hooks import require

    axis = require("root.class", "TGaxis")(
        start[0], start[1], end[0], end[1], -1.0, +1.0, 502, "-=")
    axis.SetLineColor(BLUE)
    return axis


def _deviation(left: float, right: float, tolerance: float) -> bool:
    """ROOT's relative deviation: a non-zero reference divides, zero compares absolutely."""
    return abs((left - right) / right) >= tolerance if right != 0.0 else abs(left) >= tolerance


def _absolute(left: float, right: float, tolerance: float) -> bool:
    return abs(left - right) >= tolerance


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(message)


def _difference(prefix: str, name: str, itself: float, theirs: float, what: str) -> str:
    """ROOT's isIdentical mismatch line for one value or error."""
    return (
        f"RooFitResult::isIdentical: {prefix} {name} differs in {what}:\t"
        f"{_number(itself)} vs.\t{_number(theirs)}\t({_number(_ratio(itself, theirs))})"
    )


def _number(value: float) -> str:
    """A double as C++'s default stream prints it: six significant digits."""
    return f"{value:g}"


def _copied(items: Any) -> RooArgList:
    """A fit result's own copy of a parameter list, as ROOT's copy constructor makes it."""
    return RooArgList([one.clone(one.GetName()) for one in as_list(items)])


def _ratio(left: float, right: float) -> float:
    """``(left - right) / right`` as C++ divides it, including a zero denominator."""
    if right != 0.0:
        return (left - right) / right
    if left == right:
        return float("nan")
    return float("inf") if left > right else -float("inf")


class RooFitResult(RooPrintable, Written):
    """The outcome of one fit."""

    def __init__(self, name: str = "", title: str = "") -> None:
        self._name = str(name)
        self._title = str(title)
        self._status = 0
        self._cov_qual = -1
        self._min_nll = 0.0
        self._edm = 0.0
        self._invalid = 0
        self._const = RooArgList()
        self._init = RooArgList()
        self._final = RooArgList()
        self._cov = np.zeros((0, 0))
        self._corr: np.ndarray[Any, Any] | None = None
        self._global_corr: np.ndarray[Any, Any] | None = None
        self._history: list[tuple[str, int]] = []
        self._show_global = False

    def fill(self, minimizer: Any) -> None:
        """Take everything from a minimizer that has run."""
        from .minimizer import cov_quality

        minuit = minimizer.minuit
        self._status = minimizer.status
        self._cov_qual = cov_quality(minuit.fmin)
        self._min_nll = float(minuit.fval) - minimizer.offset()
        self._edm = float(minuit.fmin.edm)
        self._invalid = minimizer.invalid
        self._fill_parameters(minimizer)
        external = minimizer.external_covariance
        self._cov = _floating_covariance(minimizer) if external is None else external.copy()
        self._corr = None
        self._global_corr = None
        self._history = list(minimizer.history)

    def _fill_parameters(self, minimizer: Any) -> None:
        """The constant parameters, and the floating ones as they started and as they ended."""
        self._const = _constants(minimizer)
        floating = [p for p in minimizer.params if not p.isConstant()]
        floating_names = {p.GetName() for p in floating}
        self._init = RooArgList([p for p in minimizer.init_params if p.GetName() in floating_names])
        self._final = RooArgList([p.clone(p.GetName()) for p in floating])

    # -- what it holds ------------------------------------------------------------

    def GetName(self) -> str:
        return self._name

    def GetTitle(self) -> str:
        return self._title

    def SetName(self, name: str) -> None:
        self._name = str(name)

    def ClassName(self) -> str:
        return "RooFitResult"

    def status(self) -> int:
        return self._status

    def covQual(self) -> int:
        return self._cov_qual

    def setCovQual(self, quality: int) -> None:
        self._cov_qual = int(quality)

    def setMinNLL(self, value: float) -> None:
        """Set the minimum of the negative log-likelihood, as a reference result does."""
        self._min_nll = float(value)

    def setConstParList(self, items: Any) -> None:
        """Replace the constant parameters by a copy of ``items``."""
        self._const = _copied(items)

    def setInitParList(self, items: Any) -> None:
        """Replace the initial floating parameters by a copy of ``items``."""
        self._init = _copied(items)

    def setFinalParList(self, items: Any) -> None:
        """Replace the final floating parameters by a copy of ``items``."""
        self._final = _copied(items)

    def fillCorrMatrix(self, global_cc: Any, corrs: Any, covs: Any) -> None:
        """Install a fit's global correlations, correlation matrix and covariance matrix."""
        self._global_corr = np.array(
            getattr(global_cc, "values", global_cc), dtype=np.float64
        )
        self._corr = np.array(getattr(corrs, "values", corrs), dtype=np.float64)
        self._cov = np.array(getattr(covs, "values", covs), dtype=np.float64)

    def minNll(self) -> float:
        return self._min_nll

    def edm(self) -> float:
        return self._edm

    def numInvalidNLL(self) -> int:
        return self._invalid

    def numStatusHistory(self) -> int:
        return len(self._history)

    def statusCodeHistory(self, index: int) -> int:
        return self._history[index][1]

    def statusLabelHistory(self, index: int) -> str:
        return self._history[index][0]

    def constPars(self) -> RooArgList:
        return self._const

    def floatParsInit(self) -> RooArgList:
        return self._init

    def floatParsFinal(self) -> RooArgList:
        return self._final


    def plotOn(self, frame: Any, parName1: Any, parName2: Any, options: str = "ME") -> Any:
        """``plotOn(frame, par1, par2, options)``: the two parameters' correlation picture.

        The frame is the two-variable one of a fit's ``RooPlot(par1, par2, ...)``, and
        the options, not case sensitive, each add one piece: ``E`` the 39% error ellipse
        of the covariance at the minimum, ``1``/``2`` the 1-sigma error bars of each
        parameter, ``B`` their bounding box, ``H``/``V`` a line for reading the
        correlation coefficient off either axis, ``A`` an axis for the ``H`` or ``V``
        line, and ``M`` a marker at the fit - each with ROOT's own colour and style,
        put on the frame and the frame returned, or ``None`` if either parameter was
        not floated in the fit.
        """
        from pyroofit.hooks import require

        found = self._correlation_pair(parName1, parName2)
        if found is None:
            return None
        first, second = found
        said = str(options).upper()
        x1, x2 = float(first.getVal()), float(second.getVal())
        s1, s2 = float(first.getError()), float(second.getError())
        rho = float(self.correlation(parName1, parName2))
        self._shapes_on(frame, said, x1, x2, s1, s2, rho)
        self._lines_on(frame, said, x1, x2, s1, s2, rho)
        if "M" in said:
            marker = require("root.class", "TMarker")(x1, x2, 20)
            marker.SetMarkerColor(1)
            frame.addObject(marker)
        return frame

    def _correlation_pair(self, parName1: Any, parName2: Any) -> tuple[Any, Any] | None:
        """The two parameters as the fit floated them, or ``None`` with ROOT's word for one
        it did not."""
        first = self.floatParsFinal().find(parName1)
        second = self.floatParsFinal().find(parName2)
        for name, found in ((parName1, first), (parName2, second)):
            if found is None:
                log(self, ERROR, "InputArguments",
                    f"RooFitResult::correlationPlot: parameter not floated in fit: {name}")
                return None
        return first, second

    def _shapes_on(
        self, frame: Any, said: str, x1: float, x2: float, s1: float, s2: float, rho: float
    ) -> None:
        """The ``E`` ellipse, the ``1``/``2`` error bars and the ``B`` bounding box."""
        from pyroofit.hooks import require

        if "E" in said:
            from ..plot.ellipse import RooEllipse

            contour = RooEllipse("contour", x1, x2, s1, s2, rho, 100, 1)
            contour.SetLineWidth(2)
            frame.addPlotable(contour)
        if "1" in said:
            bar = require("root.class", "TLine")(x1 - s1, x2, x1 + s1, x2)
            bar.SetLineColor(RED)
            frame.addObject(bar)
        if "2" in said:
            bar = require("root.class", "TLine")(x1, x2 - s2, x1, x2 + s2)
            bar.SetLineColor(RED)
            frame.addObject(bar)
        if "B" in said:
            box = require("root.class", "TBox")(x1 - s1, x2 - s2, x1 + s1, x2 + s2)
            box.SetLineStyle(DASHED)
            box.SetLineColor(RED)
            box.SetFillStyle(0)
            frame.addObject(box)

    def _lines_on(
        self, frame: Any, said: str, x1: float, x2: float, s1: float, s2: float, rho: float
    ) -> None:
        """The ``H`` and ``V`` correlation lines, each with the ``A`` axis when asked."""
        if "H" in said:
            self._line_on(frame, said, (x1 - rho * s1, x2 - s2), (x1 + rho * s1, x2 + s2),
                          (x1 - s1, x2 - s2), (x1 + s1, x2 - s2))
        if "V" in said:
            self._line_on(frame, said, (x1 - s1, x2 - rho * s2), (x1 + s1, x2 + rho * s2),
                          (x1 - s1, x2 - s2), (x1 - s1, x2 + s2))

    def _line_on(
        self, frame: Any, said: str, start: tuple[float, float], end: tuple[float, float],
        axis_start: tuple[float, float], axis_end: tuple[float, float],
    ) -> None:  # fmt: skip
        """One dashed blue correlation line for reading ``rho`` off an axis, with its ``A`` axis."""
        from pyroofit.hooks import require

        line = require("root.class", "TLine")(start[0], start[1], end[0], end[1])
        line.SetLineStyle(DASHED)
        line.SetLineColor(BLUE)
        line.SetLineWidth(2)
        frame.addObject(line)
        if "A" in said:
            frame.addObject(_correlation_axis(axis_start, axis_end))

    def isIdenticalNoCov(
        self, other: Any, tol: float = 1e-6, tolErr: float = 1e-3, verbose: bool = True
    ) -> bool:
        """``isIdenticalNoCov``: whether results agree in values and errors, not covariances."""
        identical = not _deviation(self._min_nll, other._min_nll, tol)
        if not identical:
            _say(
                verbose,
                "RooFitResult::isIdentical: minimized value of -log(L) is different "
                f"{_number(self._min_nll)} vs. {_number(other._min_nll)}",
            )
        sections = (
            (self._const, other._const, "constant parameter"),
            (self._init, other._init, "initial parameter"),
            (self._final, other._final, "final parameter"),
        )
        for pars, otherpars, prefix in sections:
            compared = self._compare_parameters(pars, otherpars, prefix, tol, tolErr, verbose)
            identical = compared and identical
        return identical

    def _compare_parameters(
        self, pars: Any, otherpars: Any, prefix: str, tol: float, tolErr: float, verbose: bool
    ) -> bool:
        """ROOT's value-and-error comparison of one fit-result parameter list."""
        out = True
        for tv in pars:
            name = tv.GetName()
            ov = otherpars.find(name)
            if ov is None:
                _say(verbose, f"RooFitResult::isIdentical: cannot find {prefix} "
                              f"{name} in reference")  # fmt: skip
                out = False
                continue
            ours, theirs = float(tv.getVal()), float(ov.getVal())
            if _deviation(ours, theirs, tol):
                _say(verbose, _difference(prefix, name, ours, theirs, "value"))
                out = False
            if isinstance(tv, RooRealVar) and isinstance(ov, RooRealVar):
                ours, theirs = float(tv.getError()), float(ov.getError())
                if _deviation(ours, theirs, tolErr):
                    _say(verbose, _difference(prefix, name, ours, theirs, "error"))
                    out = False
        return out

    def isIdentical(
        self, other: Any, tol: float = 1e-6, tolCorr: float = 1e-4, verbose: bool = True
    ) -> bool:
        """``isIdentical``: values, errors and correlations agree, as ROOT compares them."""
        identical = self.isIdenticalNoCov(other, tol, 1e-3, verbose)
        if len(self._final) <= 1:
            return identical
        global_corr = self._compare_global_correlations(other, tolCorr, verbose)
        corr = self._compare_correlations(other, tolCorr, verbose)
        return identical and global_corr and corr

    def _compare_global_correlations(self, other: Any, tolCorr: float, verbose: bool) -> bool:
        """ROOT's comparison of each global correlation coefficient, by parameter name."""
        names = self._final.names()
        other_names = other._final.names()
        own, theirs = self.global_correlations(), other.global_correlations()
        out = True
        for index, name in enumerate(names):
            label = f"GC[{name}]"
            if name not in other_names:
                _say(verbose, "RooFitResult::isIdentical: cannot find global correlation "
                              f"coefficient {label} in reference")  # fmt: skip
                out = False
                continue
            ours, their_value = float(own[index]), float(theirs[other_names.index(name)])
            if _absolute(ours, their_value, tolCorr):
                _say(verbose, _difference("global correlation coefficient", label, ours,
                                         their_value, "value"))  # fmt: skip
                out = False
        return out

    def _compare_correlations(self, other: Any, tolCorr: float, verbose: bool) -> bool:
        """ROOT's comparison of each correlation coefficient, by the pair's parameter names."""
        names = self._final.names()
        other_names = other._final.names()
        own, theirs = self.correlations(), other.correlations()
        out = True
        for row, first in enumerate(names):
            for col, second in enumerate(names):
                label = f"C[{first},{second}]"
                if first not in other_names or second not in other_names:
                    _say(verbose, "RooFitResult::isIdentical: cannot find correlation coefficient "
                                  f"{label} in reference")  # fmt: skip
                    out = False
                    continue
                ours = float(own[row, col])
                their_value = float(theirs[other_names.index(first), other_names.index(second)])
                if _absolute(ours, their_value, tolCorr):
                    _say(verbose, _difference("correlation coefficient", label, ours,
                                             their_value, "value"))  # fmt: skip
                    out = False
        return out

    def covarianceMatrix(self) -> TMatrixDSym:
        return TMatrixDSym(len(self._cov), self._cov)

    def correlationMatrix(self) -> TMatrixDSym:
        self._show_global = True
        return TMatrixDSym(len(self._cov), self.correlations())

    def correlations(self) -> np.ndarray[Any, Any]:
        """The correlation coefficients, asking for which shows nothing more when printed."""
        if self._corr is not None:
            return self._corr
        variances = np.diag(self._cov)
        products = np.outer(variances, variances)
        found = np.zeros_like(self._cov)
        np.divide(self._cov, np.sqrt(np.abs(products)), out=found, where=products > 0)
        return found

    def global_correlations(self) -> np.ndarray[Any, Any]:
        """Each parameter's correlation with the best combination of the others."""
        if self._global_corr is not None:
            return self._global_corr
        return _global_cc(self._cov)

    def correlationHist(self, name: Any = "correlation_matrix") -> Any:
        """``correlationHist``: the correlation matrix as a ``TH2D`` - a parameter's column left
        to right, its row top to bottom, each labelled by name - from -1 to +1, as ROOT
        makes it."""
        from pyhist.hist import Histogram

        from ..histograms import WRAP

        corr = self.correlationMatrix().values
        size = len(corr)
        axis = (size, 0.0, float(size))
        made = Histogram.book(str(name), axis, axis, title=str(name))
        columns, rows = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        made.fill(columns.ravel() + 0.5, size - rows.ravel() - 0.5, weight=corr.ravel())
        hist = WRAP[0](made)
        for at, par in enumerate(self._final.names()):
            hist.GetXaxis().SetBinLabel(at + 1, par)
            hist.GetYaxis().SetBinLabel(size - at, par)
        hist.SetMinimum(-1)
        hist.SetMaximum(+1)
        return hist

    def correlation(self, one: Any, two: Any = None) -> Any:
        """The correlation of two parameters, by name or by variable; of one, its row as
        variables."""
        self._show_global = True
        names = self._final.names()
        first = names.index(one if isinstance(one, str) else one.GetName())
        if two is None:
            return RooArgList(
                [
                    RooRealVar(
                        f"C[{names[first]},{n}]", "", float(self.correlationMatrix()(first, j))
                    )
                    for j, n in enumerate(names)
                ]
            )
        second = names.index(two if isinstance(two, str) else two.GetName())
        return float(self.correlationMatrix()(first, second))

    def globalCorr(self, par: Any = None) -> Any:
        self._show_global = True
        values = self.global_correlations()
        if par is None:
            return RooArgList(
                [
                    RooRealVar(f"GC[{n}]", "", float(v))
                    for n, v in zip(self._final.names(), values, strict=False)
                ]
            )
        return float(
            values[self._final.names().index(par if isinstance(par, str) else par.GetName())]
        )

    def reducedCovarianceMatrix(self, params: Any) -> TMatrixDSym:
        """The covariance of ``params`` alone - the others taken as fixed at their values."""
        names = self._final.names()
        keep = [names.index(one.GetName()) for one in as_list(params)]
        inverse = np.linalg.inv(self._cov)[np.ix_(keep, keep)]
        return TMatrixDSym(len(keep), np.linalg.inv(inverse))

    def conditionalCovarianceMatrix(self, params: Any) -> TMatrixDSym:
        return self.reducedCovarianceMatrix(params)

    def randomizePars(self) -> RooArgList:
        """The final parameters drawn anew from their Gaussian covariance, with RooFit's
        generator."""
        from ..rng import generator

        chol = np.linalg.cholesky(self._cov)
        draws = np.array([generator().Gaus() for _ in range(len(self._cov))])
        shifted = np.array([p.getVal() for p in self._final]) + chol @ draws
        made = RooArgList([p.clone(p.GetName()) for p in self._final])
        for par, value in zip(made, shifted, strict=False):
            par.setVal(float(value))
        return made

    def createHessePdf(self, params: Any) -> Any:
        """``createHessePdf``: the fit as a Gaussian in ``params``, centred on the fitted values."""
        from ..pdfs.multivar import RooMultiVarGaussian

        names = self._final.names()
        chosen = sorted(
            (p for p in as_list(params) if p.GetName() in names),
            key=lambda p: names.index(p.GetName()),
        )
        index = [names.index(p.GetName()) for p in chosen]
        centres = []
        for i in index:
            made = self._final[i].clone(f"{names[i]}_centralvalue")
            made.setConstant(True)
            centres.append(made)
        cov = self._cov[np.ix_(index, index)]
        if len(index) < len(names):
            cov = np.linalg.inv(np.linalg.inv(self._cov)[np.ix_(index, index)])
        return RooMultiVarGaussian(
            f"pdf_{self._name}", f"P.d.f of {self._title}", chosen, centres, cov
        )

    def params(self) -> RooArgSet:
        return RooArgSet(self._final)

    # -- printing -----------------------------------------------------------------

    def printName(self) -> str:
        return self._name

    def printTitle(self) -> str:
        return self._title

    def printClassName(self) -> str:
        return "RooFitResult"

    def printValue(self) -> str:
        return f"{self._status}"

    def defaultPrintContents(self, option: Any) -> int:
        return kName | kClassName | kValue

    def defaultPrintStyle(self, option: Any) -> int:
        from ..printing import kStandard, kVerbose

        return kVerbose if "v" in str(option or "").lower() else kStandard

    def printMultiline(self, contents: int, verbose: bool, indent: str) -> str:
        """``RooFitResult::printMultiline``: the minimum, the matrix quality, the status, the
        table."""
        text = (
            f"\n{indent}  RooFitResult: minimized FCN value: {g(self._min_nll)}, estimated "
            "distance "
            f"to minimum: {g(self._edm)}\n{indent}                covariance matrix quality: "
            f"{QUALITY.get(self._cov_qual, '')}\n{indent}                Status : "
        )
        text += "".join(f"{label}={code} " for label, code in self._history) + "\n\n"
        text += self._verbose_table(indent) if verbose else self._table(indent)
        return text + "\n"

    def _table(self, indent: str) -> str:
        text = (
            f"{indent}    Floating Parameter    FinalValue +/-  Error   \n"
            f"{indent}  --------------------  --------------------------\n"
        )
        for par in self._final:
            text += (
                f"{indent}  {par.GetName():>20}  {par.getVal():12.4e} +/- {par.getError():9.2e}\n"
            )
        return text

    def _verbose_table(self, indent: str) -> str:
        text = self._constants(indent)
        asym = any(par.hasAsymError() for par in self._final)
        if asym:
            text += (
                f"{indent}    Floating Parameter  InitialValue    FinalValue (+HiError,-LoError)   "
                " "
                f"GblCorr.\n{indent}  --------------------  ------------  "
                "----------------------------------  --------\n"
            )
        else:
            text += (
                f"{indent}    Floating Parameter  InitialValue    FinalValue +/-  Error     "
                "GblCorr.\n"
                f"{indent}  --------------------  ------------  --------------------------  "
                "--------\n"
            )
        correlations = _global_cc(self._cov) if self._show_global else None
        for index, (start, par) in enumerate(zip(self._init, self._final, strict=False)):
            text += f"{indent}  {par.GetName():>20}{indent}  {start.getVal():12.4e}"
            text += f"{indent}  {par.getVal():12.4e}"
            if par.hasAsymError():
                text += f" (+{par.getAsymErrorHi():8.2e},-{-par.getAsymErrorLo():8.2e})".rjust(21)
            else:
                text += ("        " if asym else "") + f" +/- {par.getError():9.2e}"
            text += f"  {correlations[index]:8.6f}" if correlations is not None else "  <none>"
            text += "\n"
        return text

    def _constants(self, indent: str) -> str:
        if not len(self._const):
            return ""
        text = (
            f"{indent}    Constant Parameter    Value     \n"
            f"{indent}  --------------------  ------------\n"
        )
        for par in self._const:
            if par.InheritsFrom("RooRealVar"):
                value = f"{par.getVal():12.4e}"
            else:  # the column's width pads the first thing printed, which is the state's name
                value = par.printValue().replace(par.getLabel(), f"{par.getLabel():>12}", 1)
            text += f"{indent}  {par.GetName():>20}  {value}\n"
        return text + "\n"
