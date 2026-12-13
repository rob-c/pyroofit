"""What a :class:`~.mcstudy.RooMCStudy` found, as a dataset, and its plots.

The dataset has a column per fitted parameter, ``NLL``, ``ngen``, what each
sample was generated with when the model constrains a parameter, and
``<p>err`` for a parameter's error and ``<p>pull`` for
``(fitted - generated) / error`` (``RooPullVar``). A plot of one column is
framed round its values - ``AutoRange(data, 0.2)``, symmetric about the mean
for a pull - and a pull plot may carry a Gaussian fitted to it, as
``fitGaussToPulls`` does.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .cmdargs import RooCmdArg, commands
from .variables import RooRealVar

__all__ = ["parameter_data", "plot_column", "plot_pull"]


def _pull(value: float, error: float, generated: float) -> float:
    return (value - generated) / error if error > 0 else 0.0


def _variables(study: Any, pulled: list[Any]) -> list[Any]:
    """The dataset's variables, in ROOT's order: each parameter, ``NLL``, ``ngen``, what the
    modules measured, what each sample was generated with when the model constrains a parameter,
    then each parameter's error and pull."""
    found = [
        *[
            RooRealVar(p.GetName(), p.GetTitle(), p.getMin(), p.getMax())
            for p in study.fit_params
        ],
        RooRealVar("NLL", "-log(Likelihood)", -1e30, 1e30),
        RooRealVar("ngen", "number of generated events", -1e30, 1e30),
        *study.module_variables,
        *[
            RooRealVar(name, p.GetTitle(), p.getMin(), p.getMax())
            for name, p in _generated(study)
            if name not in study.module_columns  # a module may measure a column of the same name
        ],
    ]
    for par in study.fit_params:
        found.append(RooRealVar(f"{par.GetName()}err", f"{par.GetTitle()} Error", -1e30, 1e30))
        if par in pulled:
            found.append(
                RooRealVar(f"{par.GetName()}pull", f"{par.GetTitle()} Pull", -1e30, 1e30)
            )
    return found


def _generated(study: Any) -> list[tuple[str, Any]]:
    """The ``<p>_gen`` columns, and the parameter each is drawn from: ROOT keeps what each
    sample was generated with only when the model carries a constraint to draw it from - and
    every sample's fit gave a row to stand beside."""
    if not study.constraints or len(study.gen_values) != len(study.rows):
        return []
    return [(f"{p.GetName()}_gen", p) for p in study.gen_params]


def _truth(study: Any, name: str, columns: dict[str, Any]) -> Any:
    """What a parameter's pulls are against: each sample's own value if those were kept, or the
    one the generator's parameter had at the start."""
    own = columns.get(f"{name}_gen") if study.constraints else None
    return study.gen_initial[study.truths[name]] if own is None else own


def _columns(study: Any, pulled: list[Any]) -> dict[str, Any]:
    """Each fit's row, what the modules measured, the values its sample was generated with, and
    the pulls of the parameters that have errors, as ``RooPullVar`` has them."""
    keys = study.rows[0] if study.rows else ()
    columns: dict[str, Any] = {key: np.array([row[key] for row in study.rows]) for key in keys}
    columns.update({k: np.array(v, dtype=np.float64) for k, v in study.module_columns.items()})
    for name, par in _generated(study):
        values = [generated[par.GetName()] for generated in study.gen_values]
        columns.setdefault(name, np.array(values))
    if study.rows:
        columns.update({f"{p.GetName()}pull": _pulls(study, p.GetName(), columns) for p in pulled})
    return columns


def _pulls(study: Any, name: str, columns: dict[str, Any]) -> Any:
    values, errors = columns[name], columns[f"{name}err"]
    truth = np.broadcast_to(_truth(study, name, columns), values.shape)
    return np.array([_pull(*one) for one in zip(values, errors, truth, strict=True)])


def parameter_data(study: Any) -> Any:
    from .data.dataset import RooDataSet

    pulled = [par for par in study.fit_params if par.GetName() in study.truths]
    variables = _variables(study, pulled)
    data = RooDataSet(
        f"fitParData_{study.fit_model.GetName()}", "Fit Parameters DataSet", variables
    )
    columns = _columns(study, pulled)
    empty = np.array([], dtype=np.float64)
    data.add_columns({v.GetName(): columns.get(v.GetName(), empty) for v in variables})
    return data


def _frame_range(values: Any, var: Any, margin: float, symmetric: bool) -> tuple[float, float]:
    """``RooAbsRealLValue::frame``'s ``Auto(Sym)Range``: the values' extent widened by ``margin``.

    It widens differently from ``RooAbsData::getRange``, the one ``AutoBinning`` uses: ROOT
    computes this margin after the extent, and holds only the lower end within the variable's
    own range - its test of the higher end tests the lower one again - so a frame's axis runs
    past the variable's maximum rather than stopping at it.
    """
    low, high = float(values.min()), float(values.max())
    if symmetric:
        mean = float(values.mean())
        delta = max(high - mean, mean - low) * (1 + margin)
        low, high = mean - delta, mean + delta
    else:
        delta = margin * (high - low)
        low, high = low - delta, high + delta
    return max(low, var.getMin()), high


def plot_column(
    study: Any, name: str, args: tuple[Any, ...], kwargs: dict[str, Any], symmetric: bool
) -> Any:
    """A frame of one column of the study's dataset, and that column plotted on it."""
    data = study.fitParDataSet()
    options = commands([a for a in args if isinstance(a, RooCmdArg)], kwargs)
    var = data.variable(name)
    if symmetric:
        var = RooRealVar(name, var.GetTitle(), -100, 100)
        var.setBins(100)
    if "Range" in options:
        low, high = float(options.get("Range", 0)), float(options.get("Range", 1))
    else:
        low, high = _frame_range(data.column(name), var, 0.2, symmetric)
    bins = int(options.get("Bins", 0, var.getBins()))
    frame = var.frame(low, high, bins)
    rest = [one for one in options.given if one.name not in ("Bins", "Range", "FitGauss")]
    data.plotOn(frame, *rest)
    return frame


def _plain_pull(lo: float = -3.0, hi: float = 3.0, nbins: int = 25,
                fit: bool = False) -> tuple[RooCmdArg, ...]:  # fmt: skip
    return RooCmdArg("Range", lo, hi), RooCmdArg("Bins", nbins), RooCmdArg("FitGauss", fit)


def plot_pull(study: Any, param: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """``plotPull``: the pulls, framed symmetrically, with a Gaussian fitted if ``FitGauss``.

    Without options it is ROOT's other form, ``plotPull(param, lo, hi, nbins, fitGauss)``,
    whose own frame is [-3, 3] in 25 bins.
    """
    if not kwargs and not any(isinstance(a, RooCmdArg) for a in args):
        args = _plain_pull(*args)
    options = commands([a for a in args if isinstance(a, RooCmdArg)], kwargs)
    frame = plot_column(study, f"{param.GetName()}pull", args, kwargs, symmetric=True)
    if options.get("FitGauss", 0, False):
        _fit_gauss(frame, study.fitParDataSet())
    return frame


def _fit_gauss(frame: Any, data: Any) -> None:
    from .formatting import format_var
    from .workspace import RooWorkspace

    w = RooWorkspace("")
    w.Import(frame.getPlotVar())
    name = frame.getPlotVar().GetName()
    w.factory(f"Gaussian::pullGauss({name}, pullMean[0.0, -10.0, 10.0], pullSigma[1.0, 0.1, 5.0])")
    mean, sigma, gauss = w.var("pullMean"), w.var("pullSigma"), w.pdf("pullGauss")
    gauss.fitTo(data, RooCmdArg("Minos", False), RooCmdArg("PrintLevel", -1))
    gauss.plotOn(frame)
    label = (
        f"Fit parameters:\n#mu: {format_var(mean, 2, 'ELU')}\n#sigma: {format_var(sigma, 2, 'ELU')}"
    )
    mean.setConstant(True)
    sigma.setConstant(True)
    gauss.paramOn(frame, RooCmdArg("Label", label), RooCmdArg("Layout", 0.60, 0.9, 0.9))
