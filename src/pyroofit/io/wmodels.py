"""The model classes a HistFactory workspace is made of, and the products and sums beside them.

Each function fills in the members its class adds to ``RooAbsReal`` or ``RooAbsPdf``, whose own
:mod:`.wnodes` has filled in already: :data:`WRITERS` finds it by ROOT's name for the class.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .records import collection, object_list, put, record
from .stream import Streamed
from .wdata import binned

if TYPE_CHECKING:
    from .wnodes import Nodes

REAL = "RooTemplateProxy<RooAbsReal>"
LIST = "RooCollectionProxy<RooArgList>"
SET = "RooCollectionProxy<RooArgSet>"


def product(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``RooProduct``: its real terms, and apart from them its categories."""
    terms = list(obj.terms)
    states = [one for one in terms if one.InheritsFrom("RooAbsCategory")]
    reals = [one for one in terms if one not in states]
    put(made, "_compRSet", nodes.proxy(made, LIST, "!compRSet", reals, True))
    put(made, "_compCSet", nodes.proxy(made, LIST, "!compCSet", states, True))


def product_pdf(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``RooProdPdf``: the factors, and a set beside each - empty, or the observables a
    conditional one is normalised over (``nset``) or conditional on (``cset``)."""
    pdfs = list(obj.pdfs)
    put(made, "_cutOff", obj._cutoff)
    put(made, "_pdfList", nodes.proxy(made, LIST, "!pdfs", pdfs, True))
    put(made, "_pdfNSetList", [_factor_set(nodes, obj, one) for one in pdfs])
    extended = [at for at, one in enumerate(pdfs) if one.canBeExtended()]
    put(made, "_extendedIndex", extended[0] if len(extended) == 1 else -1)
    put(made, "_selfNorm", True)


def _factor_set(nodes: Nodes, obj: Any, pdf: Any) -> Streamed:
    found = obj._conditional.get(pdf.GetName())
    if found is None:
        return collection("RooArgSet", [], "nset")
    under = {one.GetName(): one for one in pdf._walk()}
    chosen = [under[name] for name in obj._ordered[pdf.GetName()] if name in under]
    return nodes.listed(chosen, "cset" if found[1] else "nset")


def real_sum(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``RooRealSumPdf``: the functions and what each is multiplied by."""
    put(made, "_funcList", nodes.proxy(made, LIST, "!funcList", obj.funcs, True))
    put(made, "_coefList", nodes.proxy(made, LIST, "!coefList", obj.coefs, True))
    put(made, "_extended", obj._extended)


def poisson(nodes: Nodes, obj: Any, made: Streamed) -> None:
    for name in ("x", "mean"):
        put(made, name, nodes.proxy(made, REAL, name, getattr(obj, name)))
    put(made, "_noRounding", obj._no_rounding)
    put(made, "_protectNegative", obj._protect)


def simultaneous(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``RooSimultaneous``: the index, and a list of a proxy for each state, named after it."""
    put(made, "_plotCoefNormSet",
        nodes.proxy(made, SET, "!plotCoefNormSet", [], True, value_server=False))
    put(made, "_indexCat",
        nodes.proxy(made, "RooTemplateProxy<RooAbsCategory>", "indexCat", obj.index))
    put(made, "_pdfProxyList", object_list(
        [nodes.proxy(made, REAL, label, pdf) for label, pdf in obj.channels.items()]))
    put(made, "_numPdf", len(obj.channels))


def hist_func(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``RooHistFunc``: its dataset is the workspace's embedded one, the same record."""
    variables = [one.clone(one.GetName()) for one in obj._hist_vars]
    put(made, "_histObsList", nodes.listed(variables, owned=True))
    put(made, "_depList", nodes.proxy(made, SET, "depList", obj.observables, True))
    put(made, "_dataHist", nodes.embedded(obj.data, binned))
    put(made, "_intOrder", obj.order)
    put(made, "_cdfBoundaries", obj._cdf)


def bin_width(nodes: Nodes, obj: Any, made: Streamed) -> None:
    put(made, "_histFunc", nodes.proxy(made, "RooTemplateProxy<const RooHistFunc>",
                                       "HistFuncForBinWidth", obj.hist, value_server=False))
    put(made, "_divideByBinWidth", obj._divide)


def param_hist(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``ParamHistFunc``: its bins are those of a binned dataset of its variables, empty."""
    from ..data.datahist import RooDataHist

    put(made, "_dataVars", nodes.proxy(made, LIST, "!dataVars", obj.vars, True))
    put(made, "_paramSet", nodes.proxy(made, LIST, "!paramSet", obj.gammas, True))
    put(made, "_numBins", obj.numBins())
    grid = RooDataHist(f"{obj.GetName()}_dataSet", "", list(obj.vars))
    made.m["_dataSet"] = binned(nodes, grid)


def piecewise(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``PiecewiseInterpolation``: the nominal function, its variations either side for each
    parameter, and how to go between them."""
    put(made, "_nominal", nodes.proxy(made, REAL, "!nominal", obj.nominal))
    for kind, held in (("lowSet", obj.lows), ("highSet", obj.highs), ("paramSet", obj.params)):
        put(made, f"_{kind}", nodes.proxy(made, LIST, f"!{kind}", held, True))
    put(made, "_positiveDefinite", obj.positiveDefinite())
    put(made, "_interpCode", obj.interpolationCodes())


def addition(nodes: Nodes, obj: Any, made: Streamed) -> None:
    put(made, "_set", nodes.proxy(made, LIST, "!set", obj.terms, True))


def poly_var(nodes: Nodes, obj: Any, made: Streamed) -> None:
    put(made, "_x", nodes.proxy(made, REAL, "x", obj.x))
    put(made, "_coefList", nodes.proxy(made, LIST, "coefList", obj.coefs, True))
    put(made, "_lowestOrder", obj._lowest)


def gamma(nodes: Nodes, obj: Any, made: Streamed) -> None:
    for name in ("x", "gamma", "beta", "mu"):
        put(made, name, nodes.proxy(made, REAL, name, getattr(obj, name)))


def flexible(nodes: Nodes, obj: Any, made: Streamed) -> None:
    """``FlexibleInterpVar``: each parameter's low and high values, and how to go between."""
    put(made, "_paramList", nodes.proxy(made, LIST, "paramList", obj.params, True))
    made.m.update(_nominal=obj._nominal, _low=obj._low, _high=obj._high,
                  _interpCode=obj._codes, _interpBoundary=obj._boundary)


def model_config(config: Any) -> Streamed:
    """``RooTObjWrap`` round a ``ModelConfig``, which names the workspace's members it is of."""
    from ..roostats.workspaceio import CONFIG_MEMBERS

    held = record("RooStats::ModelConfig")
    _name(held, config)
    for key, member in CONFIG_MEMBERS:
        put(held, member, config._names[key])
    made = record("RooTObjWrap")
    _name(made, config)
    put(made, "_owning", True)
    made.m["_list"].m["items"] = [held]
    return made


def _name(made: Streamed, obj: Any) -> None:
    put(made, "TNamed", {"fName": obj.GetName(), "fTitle": obj.GetTitle(), "TObject": {}})


#: What fills in each class's own members, by ROOT's name for the class.
WRITERS: dict[str, Callable[[Any, Any, Streamed], None]] = {
    "ParamHistFunc": param_hist,
    "PiecewiseInterpolation": piecewise,
    "RooAddition": addition,
    "RooBinWidthFunction": bin_width,
    "RooGamma": gamma,
    "RooHistFunc": hist_func,
    "RooPolyVar": poly_var,
    "RooPoisson": poisson,
    "RooProdPdf": product_pdf,
    "RooProduct": product,
    "RooRealSumPdf": real_sum,
    "RooSimultaneous": simultaneous,
    "RooStats::HistFactory::FlexibleInterpVar": flexible,
}
