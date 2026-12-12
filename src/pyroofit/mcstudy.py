"""``RooMCStudy``: generate many samples from a model, fit each, and collect what the fits found.

``RooMCStudy(model, {x}, Extended=True, FitOptions=...)`` makes the model's
generator once - so its numerical sampler is set up once, as RooFit's is -
and ``generateAndFit(n)`` draws, for each of ``n`` samples counting down, a
Poisson number of events (if extended) and the events, fits the model to
them starting from the parameters it started with, and keeps each fit's
parameters, errors, pulls and minimum in ``fitParDataSet()``.
"""

from __future__ import annotations

from typing import Any

from .cmdargs import RooCmdArg, commands
from .collections import RooArgSet, as_list
from .messages import ERROR, PROGRESS, SERVICE, WARNING, log
from .printing import g
from .rng import generator
from .variables import RooRealVar

__all__ = ["RooMCStudy"]


class RooMCStudy:
    """A study of a model by repeated generation and fitting."""

    def __init__(self, model: Any, observables: Any, *args: Any, **kwargs: Any) -> None:
        options = commands([a for a in args if isinstance(a, RooCmdArg)], kwargs)
        self.gen_model = model
        self.fit_model = options.get("FitModel") or model
        self.observables = as_list(observables)
        self.silence = bool(options.get("Silence", 0, False))
        self.extended = bool(options.get("Extended", 0, False))
        self.binned = bool(options.get("Binned", 0, False))
        self.fit_options = _fit_options(options)
        self.gen_params = list(model.getParameters(self.observables))
        self.gen_init = [(p, p.getVal()) for p in self.gen_params]
        self.gen_initial = {p.GetName(): v for p, v in self.gen_init}
        self.constrained, self.constraints, self.constraint_generator = _constrained_by(
            model, self.observables, options
        )
        self.gen_values: list[dict[str, float]] = []
        self.fit_params = list(self.fit_model.getParameters(self.observables))
        self.fit_init = [p.clone(p.GetName()) for p in self.fit_params]
        self._generator = None if self.binned else _generator(model, self.observables)
        self.modules: list[Any] = []
        #: The minimum the last good fit reached, as the modules are to compare theirs with.
        self.nll = 0.0
        self.module_variables: list[Any] = []
        self.module_columns: dict[str, list[float]] = {}
        #: The generator's parameter each fitted one is compared to for its pull, by name.
        self.truths: dict[str, str] | None = None
        self.last_sample: Any = None
        self.results: list[Any] = []
        self.samples: list[Any] = []
        self.rows: list[dict[str, float]] = []
        self._data: Any = None

    # -- modules ------------------------------------------------------------------

    def addModule(self, module: Any) -> Any:
        """``addModule``: a module that watches (or steers) every sample of the study.

        ROOT's MC-study modules are told when the study starts, before every
        generation, after every fit and when it ends - which is how ``chi2`` and the
        parameter randomisation get their hooks. The module is handed the study so
        it can read the sample that was just generated.
        """
        module.study = self
        if module.initializeInstance():
            self.modules.append(module)
        return module

    def _tell_modules(self, hook: str, *arguments: Any) -> None:
        for module in self.modules:
            told = getattr(module, hook, None)
            if told is not None:
                told(*arguments)

    # -- running ------------------------------------------------------------------

    def generateAndFit(
        self,
        nSamples: int,
        nEvtPerSample: int = 0,
        keepGenData: bool = False,
        asciiFilePat: Any = None,
    ) -> bool:
        return self._run(True, True, int(nSamples), int(nEvtPerSample), keepGenData)

    def generate(
        self,
        nSamples: int,
        nEvtPerSample: int = 0,
        keepGenData: bool = False,
        asciiFilePat: Any = None,
    ) -> bool:
        return self._run(True, False, int(nSamples), int(nEvtPerSample), True)

    def fit(self, nSamples: int, *args: Any) -> bool:
        for sample in list(self.samples)[:nSamples]:
            self._fit_sample(sample)
        return False

    def _run(self, generate: bool, fit: bool, samples: int, events: int, keep: bool) -> bool:
        before = SERVICE.globalKillBelow()
        if self.silence:
            SERVICE.setGlobalKillBelow(PROGRESS)
        prescale = int(samples / 100) if samples > 100 else 1
        self.rows, self.results, self.gen_values = [], [], []
        self.module_variables, self.module_columns = [], {}
        self._tell_modules("initializeRun", samples)
        try:
            while samples:
                samples -= 1
                if samples % prescale == 0:
                    log(
                        self.fit_model, PROGRESS, "Generation", f"RooMCStudy::run: sample {samples}"
                    )
                self._one(self._sample(events, samples), samples, keep, fit)
            self._collect_modules()
            if fit:
                self._check_pulls()
        finally:
            SERVICE.setGlobalKillBelow(before)
        self._data = None
        return False

    def _one(self, sample: Any, number: int, keep: bool, fit: bool) -> None:
        """One sample kept, if it is to be, and fitted, if it is to be."""
        if keep:
            self.samples.append(sample)
        self.last_sample = sample
        self._tell_modules("processBetweenGenAndFit", number)
        if fit:
            self._fit_sample(sample)
        else:
            self._tell_modules("processAfterFit", True)

    def _collect_modules(self) -> None:
        """What the modules found, a column for each of their variables - if there is a value for
        every row: ``RooDataSet::merge`` refuses what is of another length."""
        for module in self.modules:
            found = getattr(module, "finalizeRun", dict)() or {}
            if any(len(values) != len(self.rows) for values in found.values()):
                log(self, ERROR, "InputArguments", "RooDataSet::merge(fitParData_"
                    f"{self.fit_model.GetName()}) ERROR: datasets have different "
                    "size")  # fmt: skip
                continue
            self.module_columns.update(found)
            known = {one.GetName(): one for one in getattr(module, "variables", list)()}
            self.module_variables += [
                known[name] if name in known else RooRealVar(name, name, 0) for name in found
            ]

    def _sample(self, events: int, number: int) -> Any:
        """One sample: the generator's parameters reset, the constrained ones drawn from the model's
        constraints, the modules' changes to them, a Poisson number of events if extended."""
        for par, value in self.gen_init:
            par.setVal(value)
        drawn = self._draw_constraints()
        for par in self.gen_params:
            if par.GetName() in drawn:
                par.setVal(drawn[par.GetName()])
        self.gen_values.append({**self.gen_initial, **drawn})
        self._tell_modules("processBeforeGen", number)
        count = events
        if self.extended:
            expected = self.gen_model.expected(frozenset(o.GetName() for o in self.observables))
            count = int(generator().Poisson(events or expected))
        if self.binned:
            return self.gen_model.generateBinned(self.observables, count)
        assert self._generator is not None  # made for every unbinned study
        return self._generator.sample(count, f"{self.gen_model.GetName()}Data")

    def _draw_constraints(self) -> dict[str, float]:
        """``_constrGenContext->generate(1)``: the values this experiment's constrained parameters
        are drawn at, one event of the constraint p.d.f."""
        if self.constraint_generator is None:
            return {}
        drawn = self.constraint_generator.sample(1, "mcs_constr_prodData")
        return {
            one.GetName(): float(drawn.column(one.GetName())[0])
            for one in self.constraint_generator.variables
        }

    def _fit_sample(self, sample: Any) -> None:
        """``fitSample``: the fit parameters reset to their start, the fit, and its row if good."""
        for par, start in zip(self.fit_params, self.fit_init, strict=False):
            par.copy_value_from(start)
        self.last_sample = sample
        result = self.refit(sample)
        if result is None:
            self._tell_modules("processAfterFit", False)
            return
        self.results.append(result)
        if result.status() == 0:
            row = {p.GetName(): p.getVal() for p in self.fit_params}
            row.update({f"{p.GetName()}err": p.getError() for p in self.fit_params})
            self.nll = float(result.minNll())
            row.update({"NLL": self.nll, "ngen": sample.sumEntries()})
            self.rows.append(row)
        self._tell_modules("processAfterFit", result.status() == 0)

    def refit(self, sample: Any = None) -> Any:
        """``refit``: the sample - the last, if none is given - fitted from the parameters as they
        are, unless it has no events."""
        sample = self.last_sample if sample is None else sample
        if sample.sumEntries() <= 0:
            return None
        return self.fit_model.fitTo(
            sample,
            *self.fit_options,
            RooCmdArg("Save", True),
            RooCmdArg("PrintLevel", -1 if self.silence else 1),
        )

    def _check_pulls(self) -> None:
        """``calcPulls``: what each parameter's pulls are against, and a word where there is
        nothing, or nothing of its name."""
        self.truths = {}
        for index, par in enumerate(self.fit_params):
            if par.hasError(False):
                self._find_truth(index, par)
            else:
                warn(
                    self,
                    f"Fit parameter '{par.GetName()}' does not have an error. A pull "
                    "distribution cannot be generated. This might be caused by the parameter being "
                    "constant or because the fits were not run.",
                )

    def _find_truth(self, index: int, par: Any) -> None:
        """The value generated with that a fitted parameter is to be compared to: that of the
        generator's parameter of its name, or else - with a warning - of its position."""
        name = par.GetName()
        if name in self.gen_initial:
            self.truths[name] = name
        elif index < len(self.gen_init):
            other, value = self.gen_init[index]
            self.truths[name] = other.GetName()
            warn(
                self,
                f"The fit parameter '{name}' is not in the model that was used to generate toy "
                f"data. The parameter '{other.GetName()}'={g(value)} was found at the same "
                "position in the generator model. It will be used to compute pulls.\nIf this is "
                "not desired, the parameters of the generator model need to be renamed or "
                "reordered.",
            )
        else:
            log(self, ERROR, "Generation", "Cannot generate pull distribution for the "
                f"fit parameter '{name}'.\nNo similar parameter was found in the set of "
                "parameters that were used to generate toy data.")  # fmt: skip

    # -- what was found -----------------------------------------------------------

    def fitResult(self, index: int) -> Any:
        return self.results[int(index)]

    def genData(self, index: int) -> Any:
        return self.samples[int(index)]

    def generated(self, index: int) -> dict[str, float]:
        """What sample ``index`` was generated with, parameter by parameter: the values the
        model's constraints drew for it, and each other parameter's value when generation
        started. ``calcPulls`` compares a fit with these, and the ``<p>_gen`` columns hold them.
        """
        return self.gen_values[index]

    def fitParams(self, index: int) -> RooArgSet:
        row = self.rows[int(index)]
        return RooArgSet(
            [RooRealVar(p.GetName(), p.GetTitle(), row[p.GetName()]) for p in self.fit_params]
        )

    def fitParDataSet(self) -> Any:
        """``fitParDataSet``: every good fit's parameters, errors, pulls, minimum and event
        count."""
        if self.truths is None:
            self._check_pulls()
        if self._data is None:
            from .mcstudydata import parameter_data

            self._data = parameter_data(self)
        return self._data

    def plotParam(self, param: Any, *args: Any, **kwargs: Any) -> Any:
        from .mcstudydata import plot_column

        return plot_column(self, param.GetName(), args, kwargs, symmetric=False)

    def plotError(self, param: Any, *args: Any, **kwargs: Any) -> Any:
        from .mcstudydata import plot_column

        return plot_column(self, f"{param.GetName()}err", args, kwargs, symmetric=False)

    def plotPull(self, param: Any, *args: Any, **kwargs: Any) -> Any:
        from .mcstudydata import plot_pull

        return plot_pull(self, param, args, kwargs)

    def plotNLL(self, *args: Any, **kwargs: Any) -> Any:
        from .mcstudydata import plot_column

        return plot_column(self, "NLL", args, kwargs, symmetric=False)


def _fit_options(options: Any) -> list[RooCmdArg]:
    """The options of ``FitOptions(...)``: its arguments, or a keyword dictionary of them."""
    from .cmdargs import make

    found: list[RooCmdArg] = []
    for arg in options.args("FitOptions"):
        if isinstance(arg, dict):
            found.extend(make(key, value) for key, value in arg.items())
        elif isinstance(arg, RooCmdArg):
            found.append(arg)
    return found


def _generator(model: Any, observables: list[Any]) -> Any:
    from .generation.generate import Generator

    return Generator(model, observables)


def _constrained_by(
    model: Any, observables: list[Any], options: Any
) -> tuple[list[Any], list[Any], Any]:
    """What ``Constrain`` names, the model's constraints on it, and what draws each experiment's
    values from them."""
    constrained = [one for arg in options.args("Constrain") for one in as_list(arg)]
    constraints = _constraints(model, observables, constrained)
    drawn = _constraint_generator(model, observables, constrained, constraints)
    return constrained, constraints, drawn


def _constraints(model: Any, observables: list[Any], constrained: list[Any]) -> list[Any]:
    """``getAllConstraints``: the model's factors of the parameters ``Constrain`` names - or of any
    of its parameters - that none of the observables depends on."""
    carried = getattr(model, "constraint_terms", None)
    if carried is None:
        return []
    names = frozenset(one.GetName() for one in observables)
    params = list(constrained) or list(model.getParameters(observables))
    return list(carried(names, params, not constrained))


def _drawn_parameters(
    model: Any, observables: list[Any], constrained: list[Any], constraints: list[Any]
) -> list[Any]:
    """``consPars``: the parameters each experiment's values are drawn over - those ``Constrain``
    names, or else the model's parameters the constraints are made of."""
    if constrained:
        return list(constrained)
    return [
        par
        for par in model.getParameters(observables)
        if any(par.GetName() in one.dependents() for one in constraints)
    ]


def _constraint_generator(
    model: Any, observables: list[Any], constrained: list[Any], constraints: list[Any]
) -> Any:
    """``_constrGenContext``: what draws each experiment's parameter values, or ``None`` when the
    model carries no constraint to draw them from.

    ROOT wraps its constraints in one ``RooProdPdf``; a product of one factor is not the factor
    - it draws a different value from the same stream - so a lone constraint is used as it is.
    """
    if not constraints:
        return None
    pdf = constraints[0] if len(constraints) == 1 else _constraint_product(constraints)
    return _generator(pdf, _drawn_parameters(model, observables, constrained, constraints))


def _constraint_product(constraints: list[Any]) -> Any:
    """``mcs_constr_prod``: ROOT's product of every constraint the model carries."""
    from .pdfs.prodpdf import RooProdPdf

    return RooProdPdf("mcs_constr_prod", "RooMCStudy constraints product", constraints)


def warn(obj: Any, text: str) -> None:
    log(obj, WARNING, "Generation", text)
