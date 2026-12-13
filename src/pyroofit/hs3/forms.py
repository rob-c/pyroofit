"""The objects an HS3 document can describe, and how each is made of its node.

Most are a class and the keys of its arguments in order, which RooFit's factory puts together
(``wsfactoryexpressions``); the rest have an importer of their own, for an argument that is not
another object, a formula to read, or a parameter transformed on its way out.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pyroofit import errors as _errors
from pyroofit.data.datahist import RooDataHist
from pyroofit.registry import find

from .channels import import_channel
from .datasets import binned_data, read_axes
from .document import error, number, text, warning
from .interpolation import FLEXIBLE, PIECEWISE, codes_of

__all__ = ["EXPRESSIONS", "FORMS", "expression_of"]

#: Each type RooFit's factory makes: its class, and the keys of its arguments.
EXPRESSIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "ARGUS_dist": ("RooArgusBG", ("mass", "resonance", "slope", "power")),
    "bernstein_poly_dist": ("RooBernstein", ("x", "coefficients")),
    "bifurkated_gaussian_dist": ("RooBifurGauss", ("x", "mean", "sigmaL", "sigmaR")),
    "crystalball_dist": ("RooCBShape", ("m", "m0", "sigma", "alpha", "n")),
    "chebychev_dist": ("RooChebychev", ("x", "coefficients")),
    "efficiency_product_pdf_dist": ("RooEffProd", ("pdf", "eff")),
    "gamma_dist": ("RooGamma", ("x", "gamma", "beta", "mu")),
    "gaussian_dist": ("RooGaussian", ("x", "mean", "sigma")),
    "normal_dist": ("RooGaussian", ("x", "mean", "sigma")),
    "landau_dist": ("RooLandau", ("x", "mean", "sigma")),
    "power_sum_dist": ("RooPowerSum", ("x", "coefficients", "exponents")),
    "uniform_dist": ("RooUniform", ("x",)),
}


def expression_of(node: dict[str, Any], expression: Any, tool: Any) -> str:
    """``generate``: the factory's expression for a node - its arguments imported first."""
    classname, keys = expression.tclass, expression.arguments
    name = text(node["name"])
    arguments = []
    for key in keys:
        if key in ("true", "false"):
            arguments.append(str(int(key == "true")))
        elif key not in node:
            error(f"node '{name}' is missing key '{key}'")
        elif isinstance(node[key], list):
            inside = [one.GetName() for one in tool.requestArgList(node, key)]
            arguments.append("{" + ",".join(inside) + "}")
        else:
            tool.requestArg(node, key)
            arguments.append(text(node[key]))
    return f"{classname}::{name}({','.join(arguments)})"


# -- sums and products -----------------------------------------------------------------


def _listing(classname: str, key: str, kind: str = "RooAbsReal") -> Callable[[Any, Any], None]:
    """A class made of one list of objects."""

    def made(tool: Any, node: dict[str, Any]) -> None:
        tool.emplace(classname, text(node["name"]), tool.requestArgList(node, key, kind))

    return made


def _mixture(tool: Any, node: dict[str, Any]) -> None:
    coefficients = tool.requestArgList(node, "coefficients")
    densities = tool.requestArgList(node, "summands", "RooAbsPdf")
    lists = [densities, coefficients] if coefficients else [densities]
    tool.emplace("RooAddPdf", text(node["name"]), *lists)


def _weighted(classname: str) -> Callable[[Any, Any], None]:
    def made(tool: Any, node: dict[str, Any]) -> None:
        extended = [True] if node.get("extended") is True else []
        tool.emplace(classname, text(node["name"]), tool.requestArgList(node, "samples"),
                     tool.requestArgList(node, "coefficients"), *extended)  # fmt: skip

    return made


# -- shapes with something of their own ------------------------------------------------


def _polynomial(classname: str) -> Callable[[Any, Any], None]:
    """A polynomial: the one and the zeros its order starts with are no objects, only where
    its own coefficients begin."""

    def made(tool: Any, node: dict[str, Any]) -> None:
        name = text(node["name"])
        if "coefficients" not in node:
            error(f"no coefficients given in '{name}'")
        x, lowest, own = tool.requestArg(node, "x"), 0, []
        for order, given in enumerate(text(one) for one in node["coefficients"]):
            implied = ("1.0", "1", "0.0", "0") if order == 0 else ("0.0", "0")
            if not own and given in implied:
                lowest += 1
            else:
                own.append(tool.request(given, name))
        tool.emplace(classname, name, x, own, lowest)

    return made


def _transformed(classname: str, keys: tuple[str, ...], suffix: str) -> Callable[[Any, Any], None]:
    """A shape RooFit parameterises in another way than the standard: ``exp(c x)`` and not
    ``exp(-c x)``. A parameter whose name ends as our own export ends it is RooFit's already,
    so is taken without; any other is taken as the standard has it, with a flag."""

    def made(tool: Any, node: dict[str, Any]) -> None:
        name = text(node["name"])
        x = tool.requestArg(node, "x")
        given = [text(node[key]) for key in keys]
        ours = given[0].endswith(suffix)
        own = [tool.request(one[: -len(suffix)] if ours else one, name) for one in given]
        tool.emplace(classname, name, x, *own, not ours)

    return made


def _poisson(tool: Any, node: dict[str, Any]) -> None:
    tool.emplace("RooPoisson", text(node["name"]), tool.requestArg(node, "x"),
                 tool.requestArg(node, "mean"), node.get("integer") is not True)  # fmt: skip


def _extended(tool: Any, node: dict[str, Any]) -> None:
    over = [text(node["range"])] if "range" in node else []
    tool.emplace("RooExtendPdf", text(node["name"]), tool.requestArg(node, "pdf", "RooAbsPdf"),
                 tool.requestArg(node, "norm"), *over)  # fmt: skip


def _wrapper(tool: Any, node: dict[str, Any]) -> None:
    own = node.get("self_normalized", node.get("selfnormalized")) is True
    tool.emplace("RooWrapperPdf", text(node["name"]), tool.requestArg(node, "function"), own)


def _multivariate(tool: Any, node: dict[str, Any]) -> None:
    """Covariances as they are, or of correlations and standard deviations."""
    import numpy as np

    name = text(node["name"])
    if "covariances" in node:
        covariances = np.array(node["covariances"], dtype=np.float64)
    elif "correlations" in node and "standard_deviations" in node:
        spreads = np.array(node["standard_deviations"], dtype=np.float64)
        covariances = np.array(node["correlations"]) * spreads[:, None] * spreads[None, :]
    else:
        error(f"no covariances or correlations+standard_deviations given in '{name}'")
    tool.emplace("RooMultiVarGaussian", name, tool.requestArgList(node, "x"),
                 tool.requestArgList(node, "mean"), covariances)  # fmt: skip


def _bin_sampling(tool: Any, node: dict[str, Any]) -> None:
    name = text(node["name"])
    density = tool.requestArg(node, "pdf", "RooAbsPdf")
    observable = tool.requestArg(node, "observable", "RooRealVar")
    if not density.dependsOn(observable):
        error(f"pdf '{density.GetName()}' does not depend on observable '{observable.GetName()}' "
              f"as indicated by parent RooBinSamplingPdf '{name}', please check!")  # fmt: skip
    if "epsilon" not in node:
        error(f"no epsilon given in '{name}'")
    tool.emplace("RooBinSamplingPdf", name, observable, density, number(node["epsilon"]))


def _derivative(tool: Any, node: dict[str, Any]) -> None:
    given = [tool.requestArgList(node, "normalization")] if "normalization" in node else []
    tool.emplace("RooDerivative", text(node["name"]), tool.requestArg(node, "function"),
                 tool.requestArg(node, "x", "RooRealVar"), *given, int(number(node["order"])),
                 number(node["eps"]))  # fmt: skip


def _convolution(tool: Any, node: dict[str, Any]) -> None:
    over = [tool.requestArg(node, "conv_func")] if "conv_func" in node else []
    tool.emplace("RooFFTConvPdf", text(node["name"]), *over,
                 tool.requestArg(node, "conv_var", "RooRealVar"),
                 tool.requestArg(node, "pdf1", "RooAbsPdf"),
                 tool.requestArg(node, "pdf2", "RooAbsPdf"),
                 int(number(node["ipOrder"])))  # fmt: skip


# -- decays and resolutions -------------------------------------------------------------


def _decay(tool: Any, node: dict[str, Any]) -> None:
    name = text(node["name"])
    model = tool.requestArg(node, "resolutionModel", "RooAbsPdf")
    if not model.InheritsFrom("RooResolutionModel"):
        error(f"resolutionModel of '{name}' is not a RooResolutionModel")
    tool.emplace("RooDecay", name, tool.requestArg(node, "t", "RooRealVar"),
                 tool.requestArg(node, "tau"), model, int(number(node["decayType"])))  # fmt: skip


def _resolution(classname: str, keys: tuple[str, ...]) -> Callable[[Any, Any], None]:
    """A resolution model of these variables."""

    def made(tool: Any, node: dict[str, Any]) -> None:
        inputs = [tool.requestArg(node, key, "RooRealVar") for key in keys]
        tool.emplace(classname, text(node["name"]), *inputs)

    return made


def _models(tool: Any, node: dict[str, Any]) -> None:
    tool.emplace("RooAddModel", text(node["name"]), tool.requestArgList(node, "summands"),
                 tool.requestArgList(node, "coefficients"))  # fmt: skip


# -- formulas --------------------------------------------------------------------------


def arguments_of(expression: str) -> list[str]:
    """``extractArguments``: the names in a formula that are no function's, sorted - nor the
    exponent's letter of a number, nor the standard's constants."""
    plain = re.sub(r"\s", "", expression)
    names = re.findall(r"(?<![A-Za-z0-9_.:])([A-Za-z][A-Za-z0-9_]*)(?![A-Za-z0-9_(:])", plain)
    return sorted(set(names) - {"PI", "EULER", "TMath"})


def _formula(classname: str) -> Callable[[Any, Any], None]:
    def made(tool: Any, node: dict[str, Any]) -> None:
        name = text(node["name"])
        if "expression" not in node:
            error(f"no expression given for '{name}'")
        if "axes" in node:
            raise _errors.unsupported_error(
                f"the formula '{name}' has 'axes', bins of its own for a variable, which is not "
                "supported of a formula: leave them out, or give the variable those bins"
            )
        expression = re.sub(r"\bPI\b", "TMath::Pi()", text(node["expression"]))
        expression = re.sub(r"\bEULER\b", "TMath::E()", expression)
        inputs = [tool.request(one, name) for one in arguments_of(expression)]
        tool.import_object(find(classname)(name, expression, inputs))

    return made


# -- binned functions ------------------------------------------------------------------


def _histogram(classname: str) -> Callable[[Any, Any], None]:
    def made(tool: Any, node: dict[str, Any]) -> None:
        name = text(node["name"])
        data: RooDataHist = binned_data(node["data"], name, read_axes(node["data"]))
        tool.emplace(classname, name, data.get(), data)

    return made


def _step(tool: Any, node: dict[str, Any]) -> None:
    """``step``: a histogram's contents, or a parameter for each bin."""
    if "data" in node:
        _histogram("RooHistFunc")(tool, node)
        return
    name = text(node["name"])
    variables = tool.requestArgList(node, "variables", "RooRealVar")
    if "axes" in node:  # ``readBinning``: those of the variables that have an axis, so binned
        axes = {one.GetName(): one for one in read_axes(node)}
        variables = [axes[one.GetName()] for one in variables if one.GetName() in axes]
    else:
        warning(f"No axes given in '{name}'. Using default binning (uniform; nbins=100). If "
                "needed, export the Workspace to JSON with a newer Root version that supports "
                "custom ParamHistFunc binnings(>=6.38.00).\n")  # fmt: skip
    tool.emplace("ParamHistFunc", name, variables, tool.requestArgList(node, "parameters"))


def _of_one_length(what: str, *lists: Any, end: str = "") -> None:
    if len({len(one) for one in lists}) != 1:
        error(f"{what} has non-matching lengths of 'vars', 'high' and 'low'{end}")


def _piecewise(tool: Any, node: dict[str, Any]) -> None:
    """``interpolation``: a function moved between its low and its high variations."""
    name = text(node["name"])
    what = f"{PIECEWISE} '{name}'"
    params, low, high = (tool.requestArgList(node, key) for key in ("vars", "low", "high"))
    _of_one_length(what, params, low, high)
    codes = codes_of(node, len(params), PIECEWISE, what)
    made = tool.emplace(PIECEWISE, name, tool.requestArg(node, "nom"), low, high, params, codes)
    made.setPositiveDefinite(bool(node["positiveDefinite"]))


def _flexible(tool: Any, node: dict[str, Any]) -> None:
    """``interpolation0d``: a number moved so."""
    name = text(node["name"])
    what = f"{FLEXIBLE} '{name}'"
    for key, called in (("high", "high variations"), ("low", "low variations"),
                        ("nom", "nominal variation")):  # fmt: skip
        if key not in node:
            error(f"no {called} of '{name}'")
    params = tool.requestArgList(node, "vars", "RooRealVar")
    low, high = ([number(one) for one in node[key]] for key in ("low", "high"))
    _of_one_length(what, params, low, high, end="!")
    codes = codes_of(node, len(params), FLEXIBLE, what)
    tool.emplace(FLEXIBLE, name, params, number(node["nom"]), low, high, codes)


def _bin_width(divided: bool) -> Callable[[Any, Any], None]:
    def made(tool: Any, node: dict[str, Any]) -> None:
        name = text(node["name"])
        histogram = tool.request(text(node["histogram"]), name)
        if not histogram.InheritsFrom("RooHistFunc"):
            error(f"histogram '{text(node['histogram'])}' of '{name}' is not a RooHistFunc")
        tool.emplace("RooBinWidthFunction", name, histogram, divided)

    return made


#: Each type with an importer of its own.
FORMS: dict[str, Callable[[Any, Any], None]] = {
    "binsampling_dist": _bin_sampling,
    "binvolume": _bin_width(False),
    "decay_dist": _decay,
    "delta_resolution_model": _resolution("RooTruthModel", ("x",)),
    "density_function_dist": _wrapper,
    "derivative": _derivative,
    "exponential_dist": _transformed("RooExponential", ("c",), "_exponential_inverted"),
    "extend_pdf": _extended,
    "fft_convolution_dist": _convolution,
    "gauss_resolution_model": _resolution("RooGaussModel", ("x", "mean", "sigma")),
    "generic": _formula("RooFormulaVar"),
    "generic_dist": _formula("RooGenericPdf"),
    "generic_function": _formula("RooFormulaVar"),
    "histfactory_dist": import_channel,
    "histogram": _histogram("RooHistFunc"),
    "histogram_dist": _histogram("RooHistPdf"),
    "interpolation": _piecewise,
    "interpolation0d": _flexible,
    "inverse_binvolume": _bin_width(True),
    "lognormal_dist": _transformed("RooLognormal", ("mu", "sigma"), "_lognormal_log"),
    "mixture_dist": _mixture,
    "mixture_resolution_model": _models,
    "multivariate_normal_dist": _multivariate,
    "poisson_dist": _poisson,
    "polynomial": _polynomial("RooPolyVar"),
    "polynomial_dist": _polynomial("RooPolynomial"),
    "product": _listing("RooProduct", "factors"),
    "product_dist": _listing("RooProdPdf", "factors", "RooAbsPdf"),
    "rate_extended_dist": _extended,
    "step": _step,
    "sum": _listing("RooAddition", "summands"),
    "weighted_sum": _weighted("RooRealSumFunc"),
    "weighted_sum_dist": _weighted("RooRealSumPdf"),
}
