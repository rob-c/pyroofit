"""``RooDataSet``: unbinned events, made empty, imported from a tree or another dataset, or
generated.

``RooDataSet("d", "d", {x, y}, Import(tree), Cut("y>0"), WeightVar("w"))``
takes the tree's columns for the variables, drops the events outside a
variable's range - saying so as ``RooTreeDataStore::loadValues`` does -
then those the cut rejects. A dataset grows by ``add`` - an event of the
variables' current values - and by ``append``, and ``reduce`` makes a
smaller one: fewer variables, fewer events.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..categories import RooAbsCategory
from ..cmdargs import Commands, _warned_slices, commands
from ..collections import RooArgSet, as_list
from ..messages import ERROR, INFO, WARNING, log
from ..printing import g
from . import errorcolumns
from .store import RooAbsData, copies_of

__all__ = ["RooDataSet"]


def _by_name(row: Any) -> dict[str, Any]:
    """The variables an event is read from, by name: a set's, or a Python set's or list's.

    ``RooDataSet::add`` assigns the row's values to the dataset's own
    variables by name, so a PyROOT script's ``d.add({x, y})`` adds what ``x``
    and ``y`` hold now, as ``d.add(RooArgSet(x, y))`` does.
    """
    return {one.GetName(): one for one in as_list(row) if hasattr(one, "GetName")}


def _held_by(one: Any, source: RooAbsData) -> np.ndarray[Any, Any]:
    """A copy of the column of the dataset ``source`` that ``one`` takes its values from."""
    return np.array(_column_of(source, one.GetName()))


def _column_of(source: Any, name: str) -> np.ndarray[Any, Any]:
    """A tree's or a dataset's column ``name``, as floats."""
    if isinstance(source, RooAbsData):
        return np.asarray(source.column(name), dtype=np.float64)
    tree = getattr(source, "_xrd", source)
    return np.asarray(tree.arrays([name])[name], dtype=np.float64)


#: The leaves a ``RooRealVar`` reads through a buffer of their own type, and a ``RooCategory``.
#: A category knows no ``Bool_t``: its table spells that ``Boolt_``.
TO_DOUBLE = frozenset({"Float_t", "Int_t", "UChar_t", "Bool_t", "Char_t", "UInt_t", "Long64_t",
                       "ULong64_t", "Short_t", "UShort_t"})
TO_INT = TO_DOUBLE - {"Int_t", "Bool_t"} | {"Double_t"}


def _attached(one: Any, source: Any) -> np.ndarray[Any, Any]:
    """``attachToTree``: the column of the tree ``source`` the variable ``one`` reads, and
    ROOT's word on its type where that is not the variable's own."""
    name = one.GetName()
    find = getattr(source, "GetBranch", lambda name: None)
    if isinstance(one, RooAbsCategory):
        return _attached_category(one, source, name if find(name) else f"{name}_idx")
    kind = _leaf_type(find(name))
    if kind in TO_DOUBLE:
        log(one, INFO, "DataHandling", f"RooAbsReal::attachToTree({name}) TTree {kind} branch "
            f"{name} will be converted to double precision.")  # fmt: skip
    return _column_of(source, name)


def _attached_category(one: Any, source: Any, name: str) -> np.ndarray[Any, Any]:
    """A category's column: the branch of its name, or of that and ``_idx``."""
    if not hasattr(source, "GetBranch"):
        return np.trunc(_column_of(source, one.GetName()))
    kind = _leaf_type(source.GetBranch(name))
    if kind in TO_INT:
        log(one, INFO, "DataHandling", f"RooAbsCategory::attachToTree({one.GetName()}) TTree "
            f'{kind} branch "{name}" will be converted to int.')  # fmt: skip
    if kind == "Bool_t":
        log(one, ERROR, "InputArguments", f"RooAbsCategory::attachToTree({one.GetName()}) data "
            "type Bool_t is not supported.")  # fmt: skip
        return np.full(source.GetEntries(), float(one.getIndex()))
    return np.trunc(_column_of(source, name))


def _leaf_type(branch: Any) -> str:
    return str(branch.GetListOfLeaves().At(0).GetTypeName()) if branch else ""


def _observables_from(
    arrays: dict[str, np.ndarray[Any, Any]], observables: Any
) -> list[Any]:
    """The variables a column-built dataset keeps: those given, or one per column by its range."""
    from ..variables import RooRealVar

    if observables is None:
        return [
            RooRealVar(key, key, float(np.min(values)), float(np.max(values)))
            for key, values in arrays.items()
        ]
    return [
        one if not isinstance(one, str)
        else RooRealVar(
            one, one, float(np.min(arrays[one])), float(np.max(arrays[one]))
        )
        for one in as_list(observables)
    ]


def _held(one: Any, values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Which of ``values`` the variable can hold: in its range, or one of its states."""
    if getattr(one, "_is_string_var", False):
        return np.ones(len(values), dtype=bool)
    if isinstance(one, RooAbsCategory):
        return np.isin(values, list(one.states().values()))
    return np.asarray((values >= one.getMin()) & (values <= one.getMax()))


class RooDataSet(RooAbsData):
    """Unbinned events, each with a value of every variable and, optionally, a weight."""

    #: The weight, and the squared weight, of the event loaded last.
    _loaded: tuple[float, float] = (1.0, 1.0)

    def __init__(self, name: Any = "", title: Any = "", *args: Any, **kwargs: Any) -> None:
        if not kwargs and (isinstance(name, RooAbsData) or isinstance(title, RooAbsData)):
            other = name if isinstance(name, RooAbsData) else title
            newname = title if isinstance(title, str) else None
            self._copy_from(other, newname)
            return
        variables, rest = _split(args)
        options = commands(rest, kwargs)
        for attribute in ("StoreError", "StoreAsymError"):
            for given in options.every(attribute):
                for one in as_list(given.args):
                    for each in as_list(one):
                        if each is not None and hasattr(each, "setAttribute"):
                            each.setAttribute(attribute)
        weight = _weight_name(options)
        index = options.get("Index")
        chosen = as_list(variables) + (
            [index]
            if index is not None
            and index.GetName() not in [v.GetName() for v in as_list(variables)]
            else []
        )
        super().__init__(name, title, [v for v in chosen if v.GetName() != weight])
        self._weight_var = None
        if weight:
            self._weight_var = _weight_variable(chosen, weight)
            self._weights = np.zeros(0)
            value = float(getattr(self._weight_var, "getVal", lambda: 1.0)())
            self._loaded = (value, value * value)
        if "GlobalObservables" in options:
            self.setGlobalObservables(options.get("GlobalObservables"))
        if index is not None:
            _warned_slices("RooDataSet::ctor", name, options)
        self._fill(options, weight)

    def _copy_from(self, other: RooAbsData, newname: str | None) -> None:
        """Copy another dataset's events and variables, as ROOT's copy constructor does."""
        super().__init__(newname or other.GetName(), other.GetTitle(), list(other.get()))
        self._columns = {key: np.array(value, copy=True) for key, value in other._columns.items()}
        self._errors = {key: np.array(value, copy=True) for key, value in other._errors.items()}
        self._weights = None if other._weights is None else np.array(other._weights, copy=True)
        self._sumw2 = None if other._sumw2 is None else np.array(other._sumw2, copy=True)
        self._store_name, self._store_title = other._store_name, other._store_title
        self._weight_var = (
            None
            if other._weight_var is None
            else other._weight_var.clone(other._weight_var.GetName())
        )
        self._loaded = other._loaded
        self._leave_at_last()

    def _fill(self, options: Commands, weight: str) -> None:
        source = options.get("Import")
        mapping = (
            hasattr(source, "items") and hasattr(source, "keys") and not isinstance(source, str)
        )
        slices = isinstance(source, dict) or mapping or isinstance(source, str)
        if slices or options.every("Import")[1:]:
            from .slices import import_slices

            import_slices(self, options)
        elif source is not None:
            self._import(source, weight)
        cut, rng = options.get("Cut"), options.get("CutRange")
        if cut is not None or rng is not None:
            self._keep(self.mask(cut, rng))
        if source is not None:
            for one in (source, self):
                if isinstance(one, RooAbsData):
                    one._leave_at_last()

    def _load(self, index: int) -> None:
        super()._load(index)
        weights, squared = self._weights, self._sumw2
        if weights is None:
            weight = weight_squared = 1.0
        else:
            weight = float(weights[index])
            weight_squared = float(squared[index]) if squared is not None else weight * weight
        self._loaded = (weight, weight_squared)
        if self._weight_var is not None:
            self._weight_var.load_value(weight)

    def _titled_after(self, source: Any) -> None:
        """``RooVectorDataStore::loadValues`` names the store after the one it copied."""
        self._store_title = source.store_names()[1]

    def weight(self) -> float:
        """The weight of the event loaded last: adding one loads its values, not its weight."""
        return self._loaded[0]

    def weightSquared(self) -> float:
        return self._loaded[1]

    def weightError(self, etype: Any = 1) -> float:
        """The stored error of the event loaded last: zero when no weight error was given."""
        if self._sumw2 is None or not self.numEntries():
            return 0.0
        index = getattr(self, "_current", 0)
        return math.sqrt(float(self._sumw2[index]))

    # -- filling ------------------------------------------------------------------

    def _import(self, source: Any, weight: str) -> None:
        """Take in a tree's or a dataset's events, skipping those a variable cannot hold."""
        if isinstance(source, RooAbsData):
            self._columns = {one.GetName(): _held_by(one, source) for one in self._vars}
            self._errors = errorcolumns.taken(self._vars, source, slice(None))
            self._titled_after(source)
            keep = np.ones(source.numEntries(), dtype=bool)
        else:
            columns = {one.GetName(): _attached(one, source) for one in self._vars}
            keep = self._accommodated(columns, len(getattr(source, "_xrd", source)))
            self._columns = {k: v[keep] for k, v in columns.items()}
        if weight:
            wsource = (
                source.weights()
                if isinstance(source, RooAbsData) and source.isWeighted()
                else (_column_of(source, weight))
            )
            self._weights = np.asarray(wsource, dtype=np.float64)[keep]
        elif isinstance(source, RooAbsData) and source.isWeighted():
            self._weights = source.weights()[keep]
        if isinstance(source, RooAbsData) and source.isWeighted():
            self._sumw2 = np.asarray(source.weights_squared(), dtype=np.float64)[keep]

    def _accommodated(self, columns: dict[str, Any], n: int) -> np.ndarray[Any, Any]:
        """``RooTreeDataStore::loadValues``: which events every variable can hold, and a word for
        the rest."""
        keep = np.ones(n, dtype=bool)
        invalid = 0
        for i in range(n):
            bad = next(
                (one for one in self._vars if not one.can_hold(columns[one.GetName()][i])), None
            )
            if bad is None:
                continue
            keep[i] = False
            invalid += 1
            if invalid < 5:
                log(
                    self,
                    INFO,
                    "DataHandling",
                    f"RooTreeDataStore::loadValues({self._name}) Skipping "
                    f"event #{i} because {bad.GetName()} cannot accommodate the value "
                    f"{bad.value_text(columns[bad.GetName()][i])}",
                )
            elif invalid == 5:
                log(
                    self,
                    INFO,
                    "DataHandling",
                    f"RooTreeDataStore::loadValues({self._name}) Skipping ...",
                )
        if invalid:
            log(
                self,
                WARNING,
                "DataHandling",
                f"RooTreeDataStore::loadValues({self._name}) Ignored {invalid} out-of-range events",
            )
        return keep

    def _keep(self, keep: np.ndarray[Any, Any]) -> None:
        self._errors = errorcolumns.taken(self._vars, self, keep)
        self._columns = {k: v[keep] for k, v in self._columns.items()}
        if self._weights is not None:
            self._weights = self._weights[keep]

    @classmethod
    def from_numpy(
        cls,
        data: dict[str, Any],
        variables: Any = None,
        name: str | None = None,
        title: str | None = None,
        weight_name: str | None = None,
        weight: Any = None,
    ) -> RooDataSet:
        """``RooDataSet::from_numpy``: a dataset built from columns held as numpy arrays.

        The variables may be named (as ROOT's Python RooFit allows) or left out, in which
        case one is made per column from that column's own range. The weights are the column
        ``weight_name`` names, unless they are given apart. Events one of the variables cannot
        hold are left out, and counted in a warning.
        """
        from ..cmdargs import RooCmdArg

        arrays = {key: np.asarray(value, dtype=np.float64) for key, value in data.items()}
        chosen = [one for one in _observables_from(arrays, variables)
                  if one.GetName() != weight_name]  # fmt: skip
        extra = (RooCmdArg("WeightVar", weight_name),) if weight_name else ()
        made = cls(name or "", title or "", chosen, *extra)
        made._take_columns(arrays, arrays.get(str(weight_name)) if weight is None else weight)
        return made

    def _take_columns(self, arrays: dict[str, np.ndarray[Any, Any]], weights: Any) -> None:
        """The events every variable can hold, and their weights, as all this dataset has."""
        held = [_held(one, arrays[one.GetName()]) for one in self._vars]
        keep = np.logical_and.reduce(held)
        self._columns = {one.GetName(): arrays[one.GetName()][keep] for one in self._vars}
        if weights is not None:
            self._weights = np.asarray(weights, dtype=np.float64)[keep]
        if not np.all(keep):
            log(self, WARNING, "DataHandling", f"RooDataSet.from_numpy({self._name}) "
                f"Ignored {int(np.sum(~keep))} out-of-range events")  # fmt: skip

    @classmethod
    def from_pandas(
        cls, df: Any, variables: Any, name: str | None = None, title: str | None = None,
        weight_name: str | None = None,
    ) -> RooDataSet:  # fmt: skip
        """``RooDataSet::from_pandas``: :meth:`from_numpy` of a frame's columns."""
        columns = {str(key): df[key].to_numpy() for key in df.columns}
        return cls.from_numpy(columns, variables, name, title, weight_name)

    def add(self, row: Any, weight: float = 1.0, weightError: float = 0.0) -> None:
        """One more event: the values ``row`` holds now, weighing ``weight`` if weights are kept."""
        given = _by_name(row)
        for one in self._vars:
            found = given.get(one.GetName())
            value = (found if found is not None else one).stored_value()
            self._columns[one.GetName()] = np.append(self._columns[one.GetName()], value)
            one.load_value(value)
            if found is not None and hasattr(found, "_asym"):  # the row's errors go with it
                one._error, one._asym = found._error, found._asym
        errorcolumns.added(self)
        if self._weight_var is not None:
            before = self.weights()[: self.numEntries() - 1]
            self._weights = np.append(before, float(weight))
            square = float(weight) * float(weight)
            if weightError != 0.0:
                if self._weight_var.getAttribute("StoreError"):
                    square = float(weightError) * float(weightError)
                else:
                    log(
                        self,
                        ERROR,
                        "DataHandling",
                        f"An event weight error was passed to the RooDataSet '{self._name}', but "
                        f"the weight variable '{self._weight_var.GetName()}' does not store "
                        "errors. Check `StoreError` in the RooDataSet constructor.",
                    )
            if self._sumw2 is not None or square != float(weight) * float(weight):
                base = self._sumw2 if self._sumw2 is not None else before * before
                self._sumw2 = np.append(base[: self.numEntries() - 1], square)
        elif weight != 1.0 or weightError != 0.0:
            log(
                self,
                ERROR,
                "InputArguments",
                f"RooDataSet::add(dataset={self._name}) WARNING: You are "
                "adding a weight but no weight variable exists. The weight will be ignored.",
            )

    def split(self, indexCat: Any, createEmptyDataSets: bool = False) -> list[Any]:
        """``split(indexCat, createEmptyDataSets)``: one dataset per state of the category."""
        from ..categories import RooAbsCategory

        if not isinstance(indexCat, RooAbsCategory):
            raise TypeError("RooAbsData::split takes a category")
        name = indexCat.GetName()
        if self._vars.find(name) is None:
            raise ValueError(f"RooAbsData::split: variable {name} is not in the dataset")
        column = np.asarray(self.column(name), dtype=np.int64)
        made: list[Any] = []
        for label, state in indexCat.states().items():
            keep = column == int(state)
            if createEmptyDataSets or np.any(keep):
                made.append(self._subset(keep, f"{self._name}_{label}"))
        return made

    def _subset(self, keep: Any, name: str) -> Any:
        """A dataset of the events ``keep`` selects, under ``name``."""
        made = type(self)(name, self._title, list(self._vars))
        made._columns = {
            one.GetName(): self.column(one.GetName())[keep] for one in made._vars
        }
        made._errors = errorcolumns.taken(made._vars, self, keep)
        made._weights = None if self._weights is None else self._weights[keep]
        made._sumw2 = None if self._sumw2 is None else self._sumw2[keep]
        if self._weight_var is not None:
            made._weight_var = self._weight_var.clone(self._weight_var.GetName())
        made._store_name, made._store_title = self._store_name, self._store_title
        made._leave_at_last()
        return made

    def merge(self, *others: Any) -> bool:
        """``merge(d2, ...)``: the columns of other datasets of as many events added beside
        this one's, a variable it has already kept as it is - ``True`` when they are not of
        one length, as ROOT's says it failed.

        The events of a weighted dataset count one each from then on, the weight's name still
        printed: ROOT merges into a store made anew, which it does not tell of the weight."""
        if any(other.numEntries() != self.numEntries() for other in others):
            log(self, ERROR, "InputArguments",
                f"RooDataSet::merge({self._name}) ERROR: datasets have different size")  # fmt: skip
            return True
        for other in others:
            for one in other.get():
                if self._vars.find(one.GetName()) is None:
                    self._vars.add(one.clone(one.GetName()) if one.isFundamental() else one)
                    self._columns[one.GetName()] = other.column(one.GetName()).copy()
                    self._errors.update(errorcolumns.taken([one], other, slice(None)))
        self._weights = self._sumw2 = None
        return False

    def write(self, stream: Any) -> bool:
        """``write(ofs)``: the events as lines of text (:mod:`.ascii`)."""
        from .ascii import write

        return write(self, stream)

    @staticmethod
    def read(files: Any, variables: Any, options: Any = "", common_path: Any = "") -> Any:
        """``RooDataSet::read``: a dataset of the events in text files (:mod:`.ascii`)."""
        from .ascii import read

        return read(files, variables, options, common_path)

    def add_columns(
        self, columns: dict[str, Any], weights: Any = None, weight_squares: Any = None
    ) -> None:
        """Many events at once, a column for each variable, and their weights if weights are
        kept."""
        before = self.numEntries()
        for one in self._vars:
            kind = object if getattr(one, "_is_string_var", False) else np.float64
            self._columns[one.GetName()] = np.concatenate(
                [self._columns[one.GetName()], np.asarray(columns[one.GetName()], dtype=kind)]
            )
        if self._weights is not None or weights is not None:
            added = self.numEntries() - before
            extra = np.ones(added) if weights is None else np.asarray(weights, dtype=np.float64)
            old_squares = self._sumw2
            self._weights = np.concatenate([self.weights()[:before], extra])
            if old_squares is not None or weight_squares is not None:
                base = old_squares if old_squares is not None else self.weights()[:before] ** 2
                squares = (
                    np.ones(added) if weight_squares is None
                    else np.asarray(weight_squares, dtype=np.float64)
                )
                self._sumw2 = np.concatenate([base[:before], squares])
        if self.numEntries() > before:  # the dataset's variables hold the last event added
            for one in self._vars:
                last = self._columns[one.GetName()][-1]
                one.load_value(last if getattr(one, "_is_string_var", False) else float(last))

    def append(self, other: RooDataSet) -> None:
        errors = errorcolumns.taken(self._vars, other, slice(None))
        kept = errorcolumns.taken(self._vars, self, slice(None))
        squares = (
            other.weights_squared()
            if other.isWeighted() and (self._sumw2 is not None or other._sumw2 is not None)
            else None
        )
        self.add_columns(
            {one.GetName(): other.column(one.GetName()) for one in self._vars},
            other.weights() if self.isWeighted() else None,
            squares,
        )
        self._errors = {name: np.concatenate([rows, errors[name]]) for name, rows in kept.items()}
        for one in (other, self):
            one._leave_at_last()

    def reduce(self, *args: Any, **kwargs: Any) -> Any:
        """A new dataset of fewer variables (``SelectVars``), events (``Cut``, ``CutRange``,
        ``EventRange``)."""
        from .reducing import reduced

        return reduced(self, args, kwargs)

    def to_numpy(self) -> dict[str, Any]:
        """PyROOT's ``to_numpy``: the columns, one NumPy array per variable.

        A real variable's array is of doubles and a category's of its state
        indices as integers, as PyROOT exports them - so a variable feeds
        ``np.mean`` and a category a plain ``np.histogram``.
        """
        out: dict[str, Any] = {}
        for one in self._vars:
            column = np.asarray(self.column(one.GetName()))
            out[one.GetName()] = (
                column.astype(np.int64) if isinstance(one, RooAbsCategory) else column
            )
        return out

    def to_pandas(self) -> Any:
        """PyROOT's ``to_pandas``: the columns as a Pandas DataFrame.

        Pandas is optional; without it the refusal says the command that installs it,
        as the library loader's does.
        """
        from pyroofit.hooks import load_module as _module

        return _module("pd").DataFrame(self.to_numpy())

    def Clone(self, name: Any = None) -> Any:
        """``RooAbsData::Clone``: a copy of this dataset's events and weights, renamed if asked."""
        return RooDataSet(self, name if name is not None else self.GetName())

    def binnedClone(self, name: Any = None, title: Any = None) -> Any:
        """``binnedClone``: these events binned in their variables' binnings."""
        from .datahist import RooDataHist

        made = RooDataHist(
            name or f"{self._name}_binned", title or f"{self._title}_binned", list(self._vars), self
        )
        return made

    # -- printing -----------------------------------------------------------------

    def printArgs(self) -> str:
        text = "[" + ",".join(one.GetName() for one in self._vars)
        if self._weight_var is not None:
            text += f",weight:{self._weight_var.GetName()}"
        return text + "]"

    def printValue(self) -> str:
        text = f"{self.numEntries()} entries"
        if self.isWeighted():
            text += f" ({g(self.sumEntries())} weighted)"
        return text

    def printMultiline(self, contents: int, verbose: bool, indent: str) -> str:
        text = super().printMultiline(contents, verbose, indent)
        if self._weight_var is not None:
            text += (
                f'{indent}  Dataset variable "{self._weight_var.GetName()}" is interpreted as '
                "the event weight\n"
            )
        return text


def _split(args: tuple[Any, ...]) -> tuple[Any, list[Any]]:
    """The variables a constructor was given, and its options."""
    from ..cmdargs import RooCmdArg

    variables: list[Any] = []
    rest: list[Any] = []
    for arg in args:
        (rest if isinstance(arg, RooCmdArg) else variables).append(arg)
    return (variables[0] if len(variables) == 1 else variables), rest


def _weight_name(options: Commands) -> str:
    found = options.get("WeightVar")
    if found is None:
        return ""
    return found if isinstance(found, str) else found.GetName()


def _weight_variable(chosen: list[Any], name: str) -> Any:
    from ..variables import RooRealVar

    found = next((v for v in chosen if v.GetName() == name), None)
    return found.clone(name) if found is not None else RooRealVar(name, name, 1.0)


def as_set(items: Any) -> RooArgSet:
    return copies_of(as_list(items))
