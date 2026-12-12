"""``RooSimWSTool``: a simultaneous density built from one prototype split by categories.

``RooSimWSTool(w).build("model_sim", "model", SplitParam("m", "c"))`` gives the parameter ``m``
of the workspace's ``model`` one copy for each state of ``c`` - ``m_run1``, ``m_run2`` - clones
of ``model`` that use them, and the :class:`RooSimultaneous` over ``c`` of those clones, all put
in the workspace. Several prototypes are built into one density by a ``MultiBuildConfig``, whose
master category says which prototype each of its states has. The copies themselves are
:class:`~.customizer.RooCustomizer`'s work; what is here is which rules it is given.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from . import cout
from .categories import RooMultiCategory, RooSuperCategory
from .cmdargs import RooCmdArg, commands
from .collections import RooArgSet
from .customizer import RooCustomizer
from .messages import ERROR, INFO, log
from .printing import address

__all__ = ["RooSimWSTool"]


def _names(given: Any) -> list[str]:
    """The names in ``a,b`` or ``{a,b}``, as ``strtok(text, "{,}")`` takes them apart, or the
    name of a variable or category given itself."""
    text = given.GetName() if hasattr(given, "GetName") else str(given)
    for mark in "{}":
        text = text.replace(mark, ",")
    return [one.strip() for one in text.split(",") if one.strip()]


class _Invalid(Exception):
    """A build configuration the workspace cannot satisfy: ROOT's message, and its topic."""

    def __init__(self, text: str, topic: str = "ObjectHandling") -> None:
        super().__init__(text)
        self.topic = topic


def _refuse(where: str, text: str, topic: str = "ObjectHandling") -> _Invalid:
    return _Invalid(f"RooSimWSTool::{where}() ERROR: {text}", topic)


class SplitRule:
    """Which parameters of one prototype are split, and by which categories."""

    def __init__(self, pdfName: str = "") -> None:
        self._name = str(pdfName)
        #: ``_paramSplitMap``: the categories and the remainder state, by parameter, in name order.
        self.splits: dict[str, tuple[list[str], str]] = {}
        #: The master category's states this prototype is used for.
        self.states: list[str] = []

    def GetName(self) -> str:
        return self._name

    def splitParameter(self, paramList: str, categoryList: str) -> None:
        self.splitParameterConstrained(paramList, categoryList, "")

    def splitParameterConstrained(
        self, paramList: str, categoryList: str, remainderStateName: str
    ) -> None:
        """The same, the copy for ``remainderStateName`` being one less the sum of the others."""
        for one in _names(paramList):
            self.splits[one] = (_names(categoryList), str(remainderStateName))

    def configure(self, *args: RooCmdArg) -> None:
        options = commands(args)
        for one in options.every("SplitParam"):
            self.splitParameter(*one.args)
        for one in options.every("SplitParamConstrained"):
            self.splitParameterConstrained(*one.args)


class BuildConfig:
    """What to build: the prototypes, how each is split, and the states to keep to."""

    def __init__(self, pdfName: str, *args: Any) -> None:
        self.master = ""
        self.rules: dict[str, SplitRule] = {}
        self.restrictions: dict[str, str] = {}
        if len(args) == 1 and isinstance(args[0], SplitRule):
            self._add("", str(pdfName), args[0])
            return
        self._add("", str(pdfName), _configured(pdfName, args))
        for one in commands(args).every("Restrict"):
            self.restrictBuild(*one.args)

    def _add(self, states: str, name: str, rule: SplitRule) -> None:
        rule.states.extend(_names(states))
        self.rules[name] = rule

    def restrictBuild(self, catName: str, stateList: str) -> None:
        self.restrictions[str(catName)] = str(stateList)


def _configured(name: str, args: Iterable[Any]) -> SplitRule:
    rule = SplitRule(name)
    rule.configure(*args)
    return rule


class MultiBuildConfig(BuildConfig):
    """Several prototypes, each for some states of the master category."""

    def __init__(self, masterIndexCat: str) -> None:
        self.master = str(masterIndexCat)
        self.rules = {}
        self.restrictions = {}

    def addPdf(self, miStateList: str, pdfName: str, *args: Any) -> None:
        given = len(args) == 1 and isinstance(args[0], SplitRule)
        self._add(str(miStateList), str(pdfName), args[0] if given else _configured(pdfName, args))


class _Split:
    """One parameter's rule with the workspace's own objects in place of their names."""

    def __init__(self, parameter: Any, categories: RooArgSet, remainder: str) -> None:
        self.parameter, self.categories, self.remainder = parameter, categories, remainder

    def describe(self) -> str:
        """``ObjBuildConfig::print``'s line, which says "with constraint" of every split."""
        text = (f" parameter {self.parameter.GetName()} is split with constraint in categories "
                f"{self.categories.printValue()}")  # fmt: skip
        return text + (f" with remainder in state {self.remainder}" if self.remainder else "")


class _Checked:
    """``ObjBuildConfig``: a configuration every name of which the workspace was found to have."""

    def __init__(self, workspace: Any, config: BuildConfig) -> None:
        self.w = workspace
        self.master = self._master(config.master)
        self.rules: list[tuple[Any, SplitRule, list[_Split]]] = []
        for name in sorted(config.rules):
            self._prototype(name, config.rules[name])
        self.restrictions = [
            self._restricted(name, states) for name, states in sorted(config.restrictions.items())
        ]

    def _master(self, name: str) -> Any:
        if not name:
            return None
        found = self.w.cat(name)
        if found is None:
            raise self._lacks("category", name, " that was designated as master index category in "
                              "the build configuration")  # fmt: skip
        return found

    def _lacks(self, kind: str, name: str, why: str = "") -> _Invalid:
        return _refuse("build", f"associated workspace {self.w.GetName()} does not contain a "
                                f"{kind} named {name}{why}")  # fmt: skip

    def _prototype(self, name: str, rule: SplitRule) -> None:
        pdf = self.w.pdf(name)
        if pdf is None:
            raise self._lacks("pdf", name)
        splits = [self._split(pdf, one, *rule.splits[one]) for one in sorted(rule.splits)]
        for state in rule.states if self.master is not None else ():
            if not self.master.hasLabel(state):
                raise _refuse("build", f"master index category {self.master.GetName()} does not "
                              f"have a state named {state} which was specified as state associated "
                              f"with p.d.f {rule.GetName()}")  # fmt: skip
        self.rules.append((pdf, rule, splits))

    def _split(self, pdf: Any, name: str, by: list[str], remainder: str) -> _Split:
        parameter = self.w.arg(name)
        why = f" as specified in splitting rule of parameter {name} of p.d.f {address(pdf)}"
        if parameter is None or not parameter.isFundamental():
            raise self._lacks("variable", name, why)
        if not pdf.dependsOn(parameter):
            raise _refuse("build", f"specified parameter {name} in split is not function of p.d.f "
                                   f"{pdf.GetName()}")  # fmt: skip
        categories = RooArgSet([self._category(one, why) for one in by])
        self._independent(categories, parameter, pdf)
        if remainder and parameter.InheritsFrom("RooAbsCategory"):
            raise _refuse("build", "Constrained split specified in non real-valued parameter "
                                   f"{name}", "InputArguments")  # fmt: skip
        return _Split(parameter, categories, remainder)

    def _category(self, name: str, why: str) -> Any:
        found = self.w.catfunc(name)
        if found is None:
            raise self._lacks("category", name, why)
        return found

    @staticmethod
    def _independent(categories: RooArgSet, parameter: Any, pdf: Any) -> None:
        """Each splitting category must vary by itself, or the states would not all be reached."""
        for one in categories:
            others = [other for other in categories if other is not one]
            if others and one.dependsOn(others):
                raise _refuse(
                    "build", f"Ill defined split: splitting category function {one.GetName()} "
                    f"used in composite split {categories.printValue()} of parameter "
                    f"{parameter.GetName()} of pdf {pdf.GetName()} depends on one or more of the "
                    "other splitting categories in the composite split", "InputArguments",
                )  # fmt: skip

    def _restricted(self, name: str, states: str) -> tuple[Any, list[str]]:
        category = self.w.cat(name)
        if category is None:
            raise self._lacks("category", name, " for which build was requested to be restricted "
                                                f"to states {states}")  # fmt: skip
        for state in _names(states):
            if not category.hasLabel(state):
                raise _refuse("build", f"restricted build category {name} does not have state "
                                       f"{state} as specified in restriction list")  # fmt: skip
        return category, _names(states)

    def split_categories(self) -> RooArgSet:
        """Every category something is split by, and the master category, each once."""
        found = RooArgSet()
        for _, _, splits in self.rules:
            for one in splits:
                found.add(one.categories, True)
        if self.master is not None:
            found.add(self.master, True)
        return found

    def describe(self) -> None:
        for pdf, rule, splits in self.rules:
            states = "".join(f"{one} " for one in rule.states) if self.master is not None else ""
            cout.write(f"Splitrule for p.d.f {pdf.GetName()} with state list {states}\n")
            for one in splits:
                cout.write(one.describe() + "\n")
        for category, kept in self.restrictions:
            cout.write(
                f"Restricting build in category {category.GetName()} to states {','.join(kept)}\n"
            )


def _say(text: str) -> None:
    log(None, INFO, "ObjectHandling", text)


def _fundamental(categories: Any) -> RooArgSet:
    """The categories that can be set: a computed one gives way to those it is computed from."""
    found = RooArgSet()
    for one in categories:
        found.add(one if one.isFundamental() else one.getVariables(), True)
    return found


def _combined(name: str, title: str, categories: RooArgSet) -> Any:
    """One category over several, or the only one there is."""
    if len(categories) > 1:
        return RooSuperCategory(name, title, categories)
    return categories.first()


class _Build:
    """``executeBuild``: one checked configuration being built in a workspace."""

    def __init__(self, workspace: Any, checked: _Checked, verbose: bool) -> None:
        self.w, self.checked, self.verbose = workspace, checked, verbose
        self.customizers: dict[str, RooCustomizer] = {}

    def run(self, name: str) -> Any:
        from .pdfs.simultaneous import RooSimultaneous

        categories = self.checked.split_categories()
        self._announce(categories)
        fit = _fundamental([] if self.checked.master is None else [self.checked.master])
        fit.add(_fundamental(categories), True)
        splitting = _combined(
            "masterSplitCat", "Master splitting category", _fundamental(categories)
        )
        self._customize(splitting)
        index = _combined(f"{name}_index", f"{name}_index", fit)
        made = RooSimultaneous(name, name, index)
        for state in index:
            index.setLabel(state.first)
            customizer = self._chosen(fit)
            if customizer is None:
                continue
            self._tell(f"Customizing prototype pdf {customizer.GetName()} for mode {state.first}")
            made.addPdf(customizer.build(splitting.getCurrentLabel(), False), state.first)
        self.w.Import(made, Silence=not self.verbose)
        return self.w.pdf(name)

    def _tell(self, text: str, who: str = "RooSimWSTool") -> None:
        if self.verbose:
            _say(f"{who}::executeBuild: {text}")

    def _announce(self, categories: RooArgSet) -> None:
        prototypes = RooArgSet([pdf for pdf, _, _ in self.checked.rules])
        self._tell(f"list of prototype pdfs {prototypes.printValue()}")
        self._tell(f"list of splitting categories {categories.printValue()}")

    def _customize(self, splitting: Any) -> None:
        """A customizer for each prototype, which find one another's copies by name."""
        made, every = RooArgSet(), RooArgSet()
        for pdf, _, splits in self.checked.rules:
            self._tell(f"processing prototype pdf {pdf.GetName()}", "RooSimPdfBuilder")
            customizer = RooCustomizer(pdf, splitting, made, every)
            self.customizers[pdf.GetName()] = customizer
            for one in splits:
                customizer.splitArgs([one.parameter], self._splitting(one))
        every.add(self.w.components(), True)
        self._tell("configured customizers for all prototype pdfs")

    def _splitting(self, split: _Split) -> Any:
        """The category one parameter is split by, put in the workspace if it is a combination."""
        name = ",".join(one.GetName() for one in split.categories)
        found = self.w.catfunc(name)
        if found is None:
            self.w.Import(RooMultiCategory(name, name, split.categories), Silence=not self.verbose)
            found = self.w.catfunc(name)
        if split.remainder:
            self._constrain(split, found)
        return found

    def _constrain(self, split: _Split, category: Any) -> None:
        """Copies for every state but one, and for that one what they leave of unity."""
        from .functions import RooFracRemainder

        if not category.hasLabel(split.remainder):
            raise _refuse("executeBuild", "name of remainder state for constrained split, "
                          f"'{split.remainder}' , does not match any state name of (composite) "
                          f"split category {category.GetName()}", "InputArguments")  # fmt: skip
        base = split.parameter.GetName()
        leaves = []
        for state in category:
            if state.first == split.remainder:
                continue
            name = f"{base}_{state.first}"
            if self.w.arg(name) is None:
                self.w.Import(split.parameter.clone(name), Silence=not self.verbose)
            leaves.append(self.w.arg(name))
        self.w.Import(RooFracRemainder(f"{base}_{split.remainder}", "Remainder fraction", leaves))

    def _chosen(self, categories: RooArgSet) -> RooCustomizer | None:
        """The customizer for the state the categories are now in, or none if it is left out."""
        if self.checked.restrictions and not any(
            one.getCurrentLabel() in kept
            for one, kept in self.checked.restrictions
            if categories.find(one.GetName()) is not None
        ):
            return None
        if self.checked.master is None:
            return next(iter(self.customizers.values()))
        state = self.checked.master.getCurrentLabel()
        return next(
            (
                self.customizers[pdf.GetName()]
                for pdf, rule, _ in self.checked.rules
                if state in rule.states
            ),
            None,
        )


class RooSimWSTool:
    """Builds simultaneous densities out of a workspace's prototypes, into that workspace."""

    SplitRule = SplitRule
    BuildConfig = BuildConfig
    MultiBuildConfig = MultiBuildConfig

    def __init__(self, ws: Any) -> None:
        self._w = ws

    def build(self, simPdfName: str, config: Any, *args: Any, **kwargs: Any) -> Any:
        """The density, or none if the configuration asks for what the workspace has not.

        ``config`` is a prototype's name and the command arguments that split it, or a
        ``BuildConfig`` and whether to say what is done.
        """
        if isinstance(config, BuildConfig):
            return self._build(str(simPdfName), config, bool(args[0]) if args else True)
        given = [*args, *commands([], kwargs).given]
        return self._build(str(simPdfName), BuildConfig(str(config), *given), True)

    def _build(self, name: str, config: BuildConfig, verbose: bool) -> Any:
        try:
            checked = _Checked(self._w, config)
            if verbose:
                checked.describe()
            return _Build(self._w, checked, verbose).run(name)
        except _Invalid as problem:
            log(None, ERROR, problem.topic, str(problem))
            return None
