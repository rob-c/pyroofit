"""Every RooFit class this package has, by ROOT's name - for the factory and for ``import ROOT``.

The workspace factory makes a ``Gaussian::g(...)`` by finding ``RooGaussian``
here, and :mod:`xrdroot.pyroot.roofit` gives ``ROOT`` the same names, so
the two never disagree about what exists.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["MODULES", "classes", "find"]

#: Each module of the engine, and the names of ROOT's classes it defines.
MODULES = {
    "arg": ["RooAbsArg", "RooCategoryProxy", "RooRealProxy", "RooTemplateProxy"],
    "binding": ["RooRealBinding"],
    "binning": ["RooAbsBinning", "RooBinning", "RooRangeBinning", "RooUniformBinning"],
    "categories": [
        "RooAbsCategory",
        "RooBinningCategory",
        "RooCategory",
        "RooMappedCategory",
        "RooMultiCategory",
        "RooSuperCategory",
        "RooThresholdCategory",
    ],
    "cmdargs": ["RooCmdArg", "RooLinkedList"],
    "collections": ["RooAbsCollection", "RooArgList", "RooArgSet"],
    "customizer": ["RooCustomizer"],
    "data.datahist": ["RooDataHist"],
    "data.dataset": ["RooDataSet"],
    "data.store": ["RooAbsData", "RooAbsDataStore", "RooVectorDataStore"],
    "derivative": ["RooDerivative"],
    "fitting.minimizer": ["RooMinimizer"],
    "fitting.nll": ["RooNLLVar"],
    "fitting.profile": ["RooProfileLL"],
    "fitting.result": ["RooFitResult"],
    "formula": ["RooFormula"],
    "functions": ["RooAddition", "RooFormulaVar", "RooFracRemainder", "RooPolyVar",
                  "RooProduct"],
    "integral": ["RooRealIntegral"],
    "matrix": ["TMatrixDSym", "TVectorD"],
    "mcstudy": ["RooMCStudy"],
    "numintconfig": ["RooNumIntConfig"],
    "numgenconfig": ["RooNumGenConfig"],
    "messages": ["RooMsgService"],
    "hs3": ["RooJSONFactoryWSTool"],
    "pdf": ["RooAbsPdf"],
    "pdfs.addmodel": ["RooAddModel"],
    "pdfs.addpdf": ["RooAddPdf", "RooRecursiveFraction"],
    "pdfs.anaconv": ["RooAbsAnaConvPdf"],
    "pdfs.momentmorph": ["RooMomentMorphFuncND"],
    "pdfs.morph": ["RooIntegralMorph"],
    "pdfs.ndkeys": ["RooNDKeysPdf"],
    "paramhist": ["RooHistConstraint", "RooParamHistFunc"],
    "mcmodules": ["RooChi2MCSModule", "RooDLLSignificanceMCSModule",
                   "RooRandomizeParamMCSModule"],
    "pdfs.multipdf": ["RooMultiPdf", "RooMultiReal"],
    "pdfs.basic": ["RooBernstein", "RooChebychev", "RooExponential", "RooGaussian",
                   "RooPolynomial", "RooPowerSum", "RooUniform"],
    "pdfs.parametricstep": ["RooParametricStepFunction"],
    "pdfs.chisquare": ["RooChiSquarePdf", "RooNonCentralChiSquare"],
    "pdfs.gamma": ["RooGamma"],
    "pdfs.bdecays": ["RooBCPEffDecay", "RooBCPGenDecay", "RooBDecay"],
    "pdfs.decays": ["RooBMixDecay", "RooDecay"],
    "pdfs.hypatia": ["RooHypatia2"],
    "pdfs.efficiency": ["RooEfficiency"],
    "pdfs.effprod": ["RooEffProd"],
    "pdfs.binsampling": ["RooBinSamplingPdf"],
    "pdfs.extend": ["RooExtendPdf", "RooExtendedBinding"],
    "pdfs.fftconv": ["RooFFTConvPdf"],
    "pdfs.gaussmodel": ["RooGaussModel"],
    "pdfs.generic": ["RooGenericPdf"],
    "pdfs.wrapper": ["RooWrapperPdf"],
    "pdfs.histpdf": ["RooHistFunc", "RooHistPdf"],
    "pdfs.jeffreys": ["RooJeffreysPrior"],
    "pdfs.keys": ["RooKeysPdf"],
    "pdfs.lagrangian": ["RooLagrangianMorphFunc"],
    "pdfs.linear": ["RooLinearCombination"],
    "pdfs.realsum": ["RooRealSumFunc", "RooRealSumPdf"],
    "pdfs.projected": ["RooProjectedPdf"],
    "pdfs.multivar": ["RooMultiVarGaussian"],
    "pdfs.histfactory": [
        "FlexibleInterpVar",
        "ParamHistFunc",
        "PiecewiseInterpolation",
        "RooBinWidthFunction",
    ],
    "pdfs.resolution": ["RooResolutionModel", "RooTruthModel"],
    "pdfs.genprodproj": ["RooGenProdProj"],
    "pdfs.prodpdf": ["RooProdPdf"],
    "pdfs.simultaneous": ["RooSimultaneous"],
    "pdfs.shapes": [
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
    ],
    "plot.curve": ["RooCurve"],
    "plot.ellipse": ["RooEllipse"],
    "plot.frame": ["RooPlot"],
    "plot.hist": ["RooHist"],
    "polyfunc": ["RooPolyFunc"],
    "printing": ["RooPrintable"],
    "real": ["RooAbsReal"],
    "rng": ["RooRandom"],
    "romberg": ["RooRombergIntegrator"],
    "simwstool": ["RooSimWSTool"],
    "variables": ["RooAbsRealLValue", "RooConstVar", "RooLinearVar", "RooRealVar", "RooStringVar"],
    "workspace": ["RooWorkspace"],
}


def classes() -> dict[str, Any]:
    """Every class, by name."""
    found: dict[str, Any] = {}
    for module, names in MODULES.items():
        loaded = importlib.import_module(f"pyroofit.{module}")
        for name in names:
            found[name] = getattr(loaded, name)
    return found


def find(name: str) -> Any:
    """The class ``name`` - or ``Roo<name>``, as the factory lets it be spelt - or ``None``."""
    table = classes()
    return table.get(name) or table.get(f"Roo{name}")
