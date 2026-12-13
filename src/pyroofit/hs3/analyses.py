"""The analyses of an HS3 document: a ``ModelConfig``, its likelihood and its domains.

The standard's likelihood pairs each channel's density with its dataset, and the analysis names
the parameters of interest and the domains; which density and which ``ModelConfig`` they came
from is kept beside it, as the standard has neither.
"""

from __future__ import annotations

from typing import Any

from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.pdfs.simultaneous import RooSimultaneous
from pyroofit.roostats.modelconfig import ModelConfig

from .document import append, error, found_internal, internal, named, text
from .domains import domain_of

__all__ = ["combine_densities", "export_model", "import_analysis"]


# -- reading ---------------------------------------------------------------------------


def _simultaneous(ws: Any, name: str, index: RooCategory, densities: dict[str, Any]) -> None:
    """The densities of an index's states as one, brought into the workspace without a word."""
    made = RooSimultaneous(name, name, dict(sorted(densities.items())), index)
    ws.Import(made, RooCmdArg("RecycleConflictNodes"), RooCmdArg("Silence"))


def combine_densities(document: dict[str, Any], ws: Any) -> None:
    """``combinePdfs``: each simultaneous density made again of its channels'."""
    for name, info in (found_internal(document, "combined_distributions") or {}).items():
        index = RooCategory(text(info["index_cat"]), text(info["index_cat"]))
        densities = {}
        for label, number, one in zip(info["labels"], info["indices"], info["distributions"],
                                      strict=True):  # fmt: skip
            index.defineType(text(label), int(number))
            densities[text(label)] = ws.pdf(text(one))
        _simultaneous(ws, name, index, densities)


def _likelihood(document: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    found = named(document.get("likelihoods"), text(analysis["likelihood"]))
    if found is None:
        error("likelihood node not found!")
    for key, what in (("distributions", "distributions"), ("data", "data")):
        if key not in found:
            error(f"likelihood node has no {what} attached!")
    likelihood: dict[str, Any] = found
    return likelihood


def _observables(likelihood: dict[str, Any], datasets: list[Any]) -> list[Any]:
    """The variables of the likelihood's datasets, ``0`` standing for none."""
    found: dict[str, Any] = {}
    for name in (text(one) for one in likelihood["data"]):
        data = next((one for one in datasets if one.GetName() == name), None)
        if data is None and name != "0":
            error(f"dataset '{name}' cannot be found!")
        for var in data.get() if data is not None else ():
            found.setdefault(var.GetName(), var)
    return list(found.values())


def _density(ws: Any, auxiliary: dict[str, Any], likelihood: dict[str, Any], name: str) -> Any:
    """The analysis's density: the one it is said to have, the likelihood's only one, or its
    several made one, in their order."""
    found = ws.pdf(text(auxiliary.get("pdfName", "simPdf")))
    names = [text(one) for one in likelihood["distributions"]]
    if found is None and len(names) == 1:
        found = ws.pdf(names[0])
    elif found is None:
        index = RooCategory(f"{name}_categoryIndex", f"{name}_categoryIndex")
        for number, one in enumerate(names):
            index.defineType(one, number)
        _simultaneous(ws, f"{name}_simPdf", index, {one: ws.pdf(one) for one in names})
        found = ws.pdf(f"{name}_simPdf")
    return found


def _main_parameters(density: Any, observables: set[str]) -> set[str]:
    """The parameters a factor of the observables has: those that are not a constraint's alone,
    so no global observable's."""
    if density.InheritsFrom("RooSimultaneous"):
        parts = list(density.channels.values())
    elif density.InheritsFrom("RooProdPdf"):
        parts = list(density.pdfs)
    else:
        return set(density.dependents())
    found: set[str] = set()
    for part in parts:
        if part.InheritsFrom("RooProdPdf"):
            found |= _main_parameters(part, observables)
        elif part.dependents() & observables:
            found |= part.dependents()
    return found


def _in_domains(document: dict[str, Any], analysis: dict[str, Any]) -> set[str]:
    """The variables of the analysis's domains."""
    domains = [named(document.get("domains"), text(one)) for one in analysis.get("domains", [])]
    return {text(axis["name"]) for one in domains if one for axis in one.get("axes", [])}


def import_analysis(document: dict[str, Any], analysis: dict[str, Any], ws: Any,
                    datasets: list[Any]) -> None:  # fmt: skip
    """``importAnalysis``: the analysis as a ``ModelConfig`` in the workspace."""
    name = text(analysis["name"])
    auxiliary = found_internal(document, "ModelConfigs", name) or {}
    called = text(auxiliary.get("mcName", name))
    if ws.obj(called) is not None:
        return
    ws.Import(ModelConfig(called, called))
    config = ws.obj(called)
    config.SetWS(ws)
    likelihood = _likelihood(document, analysis)
    observables = _observables(likelihood, datasets)
    density = _density(ws, auxiliary, likelihood, name)
    config.SetPdf(density)
    _external(ws, config, likelihood)
    _sort_parameters(document, analysis, ws, config, observables)
    if "combined_data_name" in auxiliary:
        density.setStringAttribute("combined_data_name", text(auxiliary["combined_data_name"]))
    start = text(analysis.get("init", ""))
    if start and len(ws.getSnapshot(start)):
        config.SetSnapshot(ws.getSnapshot(start))


def _external(ws: Any, config: Any, likelihood: dict[str, Any]) -> None:
    """The likelihood's auxiliary densities, those that the workspace has."""
    named_ones = [ws.arg(text(one)) for one in likelihood.get("aux_distributions", [])]
    found = [one for one in named_ones if one is not None]
    if found:
        config.SetExternalConstraints(found)


def _sort_parameters(document: dict[str, Any], analysis: dict[str, Any], ws: Any, config: Any,
                     observables: list[Any]) -> None:  # fmt: skip
    """Which variable is what: of those in the analysis's domains, a constant that is only a
    constraint's is a global observable, and any other a nuisance parameter."""
    interest = [text(one) for one in analysis.get("parameters_of_interest", [])]
    config.SetParametersOfInterest([ws.arg(one) for one in interest])
    config.SetObservables(observables)
    density = config.GetPdf()
    main = _main_parameters(density, {one.GetName() for one in observables})
    inside = _in_domains(document, analysis) - set(interest)
    globs, nuisances = [], []
    for one in density.getParameters(observables):
        if one.GetName() in inside:
            auxiliary = one.isConstant() and one.GetName() not in main
            (globs if auxiliary else nuisances).append(one)
    config.SetGlobalObservables(globs)
    config.SetNuisanceParameters(nuisances)


# -- writing ---------------------------------------------------------------------------


def export_model(document: dict[str, Any], config: Any, combined: dict[str, dict[str, str]],
                 single: list[Any]) -> None:  # fmt: skip
    """``exportModelConfig``: an analysis for each dataset the configuration's density fits."""
    density = config.GetPdf()
    name = density.GetName()
    if density.InheritsFrom("RooSimultaneous"):
        fitting = _by_channel(density, combined)
        unfitted = not combined  # nothing is said of a density whose datasets lack a channel
    else:
        wanted = {one.GetName() for one in config.GetObservables() or ()}
        fitting = {one.GetName(): [(name, one.GetName())] for one in single
                   if {v.GetName() for v in one.get()} == wanted}  # fmt: skip
        unfitted = not fitting
    for data, pairs in fitting.items():
        _export_one(document, config, f"{name}_{data}", pairs)
    if unfitted:
        _export_one(document, config, name, [(name, 0)])


def _by_channel(density: Any, combined: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Each channel's density and its part of the data, for the data that has all of them."""
    states = [state.first for state in density.indexCat()]
    return {
        data: [(density.getPdf(one).GetName(), parts[one]) for one in states]
        for data, parts in combined.items()
        if len(parts) == len(states)
    }


def _export_one(document: dict[str, Any], config: Any, name: str,
                pairs: list[tuple[str, Any]]) -> None:  # fmt: skip
    """``exportSingleModelConfig``: one analysis and its likelihood, of densities and data."""
    analysis = append(document.setdefault("analyses", []), name)
    likelihood = append(document.setdefault("likelihoods", []), name)
    analysis.update(likelihood=name, domains=[])
    likelihood["distributions"] = [one for one, _ in pairs]
    likelihood["data"] = [data for _, data in pairs]
    external = config.GetExternalConstraints()
    if external is not None:
        likelihood["aux_distributions"] = [one.GetName() for one in external]
    interest = config.GetParametersOfInterest() or []
    if len(interest):
        analysis["parameters_of_interest"] = sorted(one.GetName() for one in interest)
    _export_domain(document, analysis, "_nuisance_parameters", config.GetNuisanceParameters())
    _export_domain(document, analysis, "_global_observables", config.GetGlobalObservables())
    _export_domain(document, analysis, "_parameters_of_interest", interest)
    internal(document, "ModelConfigs")[name] = {"pdfName": config.GetPdf().GetName(),
                                                "mcName": config.GetName()}  # fmt: skip


def _export_domain(document: dict[str, Any], analysis: dict[str, Any], suffix: str,
                   variables: Any) -> None:  # fmt: skip
    """The domain of one of the analysis's kinds of variables, if it has any of them."""
    if variables is None or not len(variables):
        return
    name = analysis["name"] + suffix
    analysis["domains"].append(name)
    append(document.setdefault("domains", []), name).update(domain_of(variables))
