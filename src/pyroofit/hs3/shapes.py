"""How each class is written in an HS3 document: the reverse of :mod:`.forms`.

A class whose inputs are the standard's under other names is a table entry (``wsexportkeys``);
the rest say what else they are - an order, a formula, the bins of their data - in a function
each, which is given the tool, the object and the node it is to fill.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pyroofit.pdf import CAN_NOT_BE_EXTENDED

from .datasets import histogram
from .document import is_number
from .domains import axis_of
from .interpolation import FLEXIBLE, PIECEWISE, readings

__all__ = ["KEYS", "SHAPES", "by_keys", "reference", "references"]

#: Each class written by its inputs alone: the standard's type, and the key of each input.
KEYS: dict[str, tuple[str, dict[str, str]]] = {
    "RooAddition": ("sum", {"set": "summands"}),
    "RooArgusBG": ("ARGUS_dist", {"m": "mass", "m0": "resonance", "c": "slope", "p": "power"}),
    "RooBernstein": ("bernstein_poly_dist", {"coefList": "coefficients", "x": "x"}),
    "RooBifurGauss": ("bifurkated_gaussian_dist",
                      {"x": "x", "mean": "mean", "sigmaL": "sigmaL", "sigmaR": "sigmaR"}),
    "RooCBShape": ("crystalball_dist",
                   {"alpha": "alpha", "m": "m", "m0": "m0", "n": "n", "sigma": "sigma"}),
    "RooChebychev": ("chebychev_dist", {"x": "x", "coefList": "coefficients"}),
    "RooEffProd": ("efficiency_product_pdf_dist", {"pdf": "pdf", "eff": "eff"}),
    "RooGamma": ("gamma_dist", {"x": "x", "gamma": "gamma", "beta": "beta", "mu": "mu"}),
    "RooGaussian": ("gaussian_dist", {"x": "x", "mean": "mean", "sigma": "sigma"}),
    "RooLandau": ("landau_dist", {"x": "x", "mean": "mean", "sigma": "sigma"}),
    "RooProdPdf": ("product_dist", {"pdfs": "factors"}),
    "RooProduct": ("product", {"compRSet": "factors"}),
    "RooUniform": ("uniform_dist", {"x": "x"}),
}  # fmt: skip

#: ``TMath``'s functions as a formula of the standard has them; any other is left as it is.
MATHS = {"Exp": "exp", "Min": "min", "Max": "max", "Log": "log", "Log10": "log10", "Cos": "cos",
         "CosH": "cosh", "Sin": "sin", "SinH": "sinh", "Sqrt": "sqrt", "Power": "pow",
         "Erf": "erf", "Erfc": "erfc", "Floor": "floor", "Ceil": "ceil", "Abs": "abs",
         "Tan": "tan", "TanH": "tanh", "ASin": "asin", "ACos": "acos", "ATan": "atan",
         "ATan2": "atan2"}  # fmt: skip


def is_literal(one: Any) -> bool:
    """Whether this is a constant known only by its value, so written as the number."""
    return bool(one.InheritsFrom("RooConstVar")) and is_number(one.GetName())


def reference(one: Any) -> Any:
    """An object by its name - or a literal constant by its value."""
    return float(one.getVal()) if is_literal(one) else one.GetName()


def references(many: Any) -> list[Any]:
    """``fillSeq``: each of a list, so."""
    return [reference(one) for one in many]


# -- sums ------------------------------------------------------------------------------


def _mixture(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="mixture_dist", summands=references(obj.pdfs),
                coefficients=references(obj.coefs),
                extended=obj.extendMode() != CAN_NOT_BE_EXTENDED)  # fmt: skip


def _weighted(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    density = obj.InheritsFrom("RooAbsPdf")
    node.update(type="weighted_sum_dist" if density else "weighted_sum",
                samples=references(obj.funcs), coefficients=references(obj.coefs))  # fmt: skip
    if density:
        node["extended"] = obj.extendMode() != CAN_NOT_BE_EXTENDED


# -- shapes ----------------------------------------------------------------------------


def _polynomial(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    """With the coefficients its lowest order implies: one, and zeros."""
    implied = [1.0 if order == 0 else 0.0 for order in range(obj._lowest)]
    node.update(type="polynomial_dist" if obj.InheritsFrom("RooAbsPdf") else "polynomial",
                x=obj.x.GetName(),
                coefficients=[*implied, *(one.GetName() for one in obj.coefs)])  # fmt: skip


def _power_sum(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="power_sum_dist", x=reference(obj.x), coefficients=references(obj._coefs),
                exponents=references(obj._exps))  # fmt: skip


def _exponential(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    """``exp(-c x)`` is the standard's: ours of ``c`` is that of ``-c``, a function of its own."""
    rate = obj.c.GetName()
    if not obj._negate:
        rate = tool.exportTransformed(obj.c, "_exponential_inverted", "-{}")
    node.update(type="exponential_dist", x=obj.x.GetName(), c=rate)


def _lognormal(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    middle, width = obj.m0.GetName(), obj.k.GetName()
    if not obj.useStandardParametrization():
        middle = tool.exportTransformed(obj.m0, "_lognormal_log", "log({})")
        width = tool.exportTransformed(obj.k, "_lognormal_log", "log({})")
    node.update(type="lognormal_dist", x=obj.x.GetName(), mu=middle, sigma=width)


def _poisson(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="poisson_dist", x=obj.x.GetName(), mean=obj.mean.GetName(),
                integer=not obj.getNoRounding())  # fmt: skip


def _multivariate(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="multivariate_normal_dist", x=references(obj.xs), mean=references(obj.mus),
                covariances=[[float(one) for one in row] for row in obj.cov])  # fmt: skip


# -- densities of others ---------------------------------------------------------------


def _extended(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="rate_extended_dist", pdf=obj.pdf.GetName(), norm=obj.n.GetName())
    if obj._range:
        node["range"] = obj._range


def _wrapper(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="density_function_dist", function=obj.func.GetName())
    if obj.selfNormalized():
        node["self_normalized"] = True


def _bin_sampling(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    """ROOT writes ``binsampling`` and reads ``binsampling_dist``: so do we."""
    node.update(type="binsampling", pdf=obj.inner.GetName(), observable=obj.binned.GetName(),
                epsilon=float(obj.epsilon()))  # fmt: skip


def _derivative(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="derivative", x=obj.x.GetName(), function=obj.func.GetName(),
                order=obj.order(), eps=float(obj.eps()))  # fmt: skip
    if len(obj._normalising):
        node["normalization"] = references(obj._normalising)


def _convolution(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="fft_convolution_dist", conv_var=obj.x.GetName(), pdf1=obj.pdf1.GetName(),
                pdf2=obj.pdf2.GetName(), ipOrder=obj._order)  # fmt: skip
    if obj.xprime is not None:
        node["conv_func"] = obj.xprime.GetName()


def _decay(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="decay_dist", t=obj.t.GetName(), tau=obj.tau.GetName(),
                resolutionModel=obj.model.GetName(), decayType=int(obj._type))  # fmt: skip


def _truth_model(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="delta_resolution_model", x=obj.x.GetName())


def _gauss_model(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="gauss_resolution_model", x=obj.x.GetName(), mean=obj.mean.GetName(),
                sigma=obj.sigma.GetName())  # fmt: skip


def _models(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    _mixture(tool, obj, node)
    node["type"] = "mixture_resolution_model"


# -- formulas --------------------------------------------------------------------------


def _formula(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    """The formula by its variables' names, in the standard's functions."""
    expression = re.sub(r"\bTMath::Pi\(\)", "PI", obj.expression())
    expression = re.sub(r"\bTMath::E\(\)", "EULER", expression)
    expression = re.sub(r"\bTMath::(\w+)", lambda m: MATHS.get(m[1], m[0]), expression)
    inputs = list(obj.actual)
    for index in reversed(range(len(inputs))):  # @10 before @1, which it starts with
        name = inputs[index].GetName()
        expression = expression.replace(f"x[{index}]", name).replace(f"@{index}", name)
    density = obj.InheritsFrom("RooAbsPdf")
    node.update(type="generic_dist" if density else "generic", expression=expression)


# -- binned functions ------------------------------------------------------------------


def _histogram(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    data = obj.dataHist()
    node.update(type="histogram_dist" if obj.InheritsFrom("RooAbsPdf") else "step",
                data=histogram(list(data.get()), data.weights()))  # fmt: skip


def _parameters_by_bin(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="step", variables=references(obj.vars), parameters=references(obj.gammas),
                axes=[axis_of(one.GetName(), one.getBinning()) for one in obj.vars])  # fmt: skip


def _bin_width(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    node.update(type="inverse_binvolume" if obj.divideByBinWidth() else "binvolume",
                histogram=obj.histFunc().GetName())  # fmt: skip


def _flexible(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    codes = readings(obj.interpolationCodes(), FLEXIBLE, f"{FLEXIBLE} '{obj.GetName()}'")
    node.update(type="interpolation0d", interpolations=codes, vars=references(obj.params),
                nom=obj.nominal(), high=obj.high(), low=obj.low())  # fmt: skip


def _piecewise(tool: Any, obj: Any, node: dict[str, Any]) -> None:
    codes = readings(obj.interpolationCodes(), PIECEWISE, f"{PIECEWISE} '{obj.GetName()}'")
    node.update(type="interpolation", interpolations=codes, vars=references(obj.params),
                positiveDefinite=obj.positiveDefinite(), nom=obj.nominal.GetName(),
                high=references(obj.highs), low=references(obj.lows))  # fmt: skip


#: Each class with an exporter of its own.
SHAPES: dict[str, Callable[[Any, Any, dict[str, Any]], None]] = {
    "FlexibleInterpVar": _flexible,
    "ParamHistFunc": _parameters_by_bin,
    "PiecewiseInterpolation": _piecewise,
    "RooAddModel": _models,
    "RooAddPdf": _mixture,
    "RooBinSamplingPdf": _bin_sampling,
    "RooBinWidthFunction": _bin_width,
    "RooDecay": _decay,
    "RooDerivative": _derivative,
    "RooExponential": _exponential,
    "RooExtendPdf": _extended,
    "RooFFTConvPdf": _convolution,
    "RooFormulaVar": _formula,
    "RooGaussModel": _gauss_model,
    "RooGenericPdf": _formula,
    "RooHistFunc": _histogram,
    "RooHistPdf": _histogram,
    "RooLognormal": _lognormal,
    "RooMultiVarGaussian": _multivariate,
    "RooPoisson": _poisson,
    "RooPolyVar": _polynomial,
    "RooPolynomial": _polynomial,
    "RooPowerSum": _power_sum,
    "RooRealSumFunc": _weighted,
    "RooRealSumPdf": _weighted,
    "RooTruthModel": _truth_model,
    "RooWrapperPdf": _wrapper,
}


def by_keys(obj: Any, node: dict[str, Any], kind: str, keys: dict[str, str]) -> None:
    """The node filled with each input of ``obj`` under the key the table gives it - an empty
    one for an input not to be written."""
    node["type"] = kind
    for proxy in obj._proxies:
        key = keys[proxy.name.removeprefix("!")]
        if key:
            node[key] = references(proxy.args()) if proxy.many else reference(proxy.target)
