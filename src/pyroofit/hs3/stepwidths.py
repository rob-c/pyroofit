"""The steps a minimiser is to begin with, which RooFit keeps as its parameters' errors.

The standard has no word for them, so they are in a document's ``misc``.
"""

from __future__ import annotations

from typing import Any

from .document import number, text, warning

__all__ = ["export_step_widths", "import_step_widths"]


# -- reading ---------------------------------------------------------------------------


def import_step_widths(document: dict[str, Any], ws: Any) -> None:
    """``importParameterStepWidths``: what cannot be one is warned of, and left out."""
    widths = document.get("misc", {}).get("minimization", {}).get("parameter_stepwidths", [])
    if not isinstance(widths, list):
        warning("RooFitHS3: misc.minimization.parameter_stepwidths is not a sequence, skipping.")
        return
    for node in widths:
        if not isinstance(node, dict) or "name" not in node or "step_width" not in node:
            warning("RooFitHS3: skipping malformed parameter_stepwidths entry.")
            continue
        name = text(node["name"])
        var = ws.var(name)
        if var is None:
            warning("RooFitHS3: skipping parameter_stepwidths entry for unknown or non-real "
                    f"variable '{name}'.")  # fmt: skip
        else:
            var.setError(number(node["step_width"]))


# -- writing ---------------------------------------------------------------------------


def _of_a_model(config: Any, found: dict[str, Any], excluded: set[str]) -> None:
    """The parameters an analysis names, and what it names that is none."""
    for several in (config.GetParametersOfInterest(), config.GetNuisanceParameters()):
        for one in several or ():
            found.setdefault(one.GetName(), one)
    for several in (config.GetObservables(), config.GetGlobalObservables(),
                    config.GetConditionalObservables()):  # fmt: skip
        excluded |= {one.GetName() for one in several or ()}


def _of_a_density(density: Any, data: list[Any], found: dict[str, Any],
                  excluded: set[str]) -> None:  # fmt: skip
    """The parameters a density has with the datasets for its observables."""
    observed = {v.GetName(): v for one in data for v in density.getObservables(one.get())}
    if not observed:
        return
    for one in density.getParameters(list(observed.values())):
        found.setdefault(one.GetName(), one)
    excluded |= set(observed)


def _has_error(var: Any) -> bool:
    return bool(var.InheritsFrom("RooRealVar") and var.hasError())


def export_step_widths(document: dict[str, Any], models: list[Any], densities: list[Any],
                       data: list[Any]) -> None:  # fmt: skip
    """``exportParameterStepWidths``: of the parameters that have an error, by name."""
    found: dict[str, Any] = {}
    excluded: set[str] = set()
    for config in models:
        _of_a_model(config, found, excluded)
    for density in densities:
        _of_a_density(density, data, found, excluded)
    widths = [{"name": name, "step_width": float(found[name].getError())}
              for name in sorted(found.keys() - excluded) if _has_error(found[name])]  # fmt: skip
    if widths:
        minimization = document.setdefault("misc", {}).setdefault("minimization", {})
        minimization["parameter_stepwidths"] = widths
