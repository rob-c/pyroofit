"""``RooCategory``: a discrete variable - labelled states, each with an index.

A category is a variable whose values are states such as ``"Plus"`` and
``"Minus"``, each with an integer index; a dataset keeps the index in its
column, and a formula reads ``c==c::Plus`` as a comparison of indices. A
state defined without an index gets one more than the largest so far, as
``RooAbsCategory::nextAvailableStateIndex`` gives it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import cout
from .messages import ERROR, log
from .printing import kArgs, kClassName, kName, kStandard, kValue, kVerbose
from .real import Context, RooAbsReal

__all__ = ["RooAbsCategory", "RooBinningCategory", "RooCategory", "RooThresholdCategory"]

#: ``RooAbsCategory::invalidCategory``'s index, C++'s lowest ``int``: no state at all.
INVALID_INDEX = -(2**31)


class RooAbsCategory(RooAbsReal):
    """A discrete value: the index of one of its labelled states."""

    def __init__(self, name: Any = "", title: Any = "") -> None:
        super().__init__(name, title)
        self._states: dict[str, int] = {}
        self._insertion_order: list[str] = []
        self._index = 0

    def isCategory(self) -> bool:
        return True

    # -- states -------------------------------------------------------------------

    def defineType(self, label: str, index: Any = None) -> bool:
        """``defineType``: a new state; ``True`` - with an error - if its label or index is
        taken."""
        label = str(label)
        if ";" in label:
            log(
                self,
                ERROR,
                "InputArguments",
                f"RooCategory::defineType({self._name}): semicolons not allowed in label name",
            )
            return True
        number = self._next() if index is None else int(index)
        if number in self._states.values():
            log(
                self,
                ERROR,
                "InputArguments",
                f"RooAbsCategory::defineState({self._name}): index {number} already assigned",
            )
            return True
        if label in self._states:
            log(
                self,
                ERROR,
                "InputArguments",
                f"RooAbsCategory::defineState({self._name}): label "
                f"{label} already assigned or not allowed",
            )
            return True
        self._add_state(label, number)
        return False

    defineState = defineType

    def _add_state(self, label: str, number: int) -> None:
        """A state, unchecked: a multi-category's ``{a;b}`` has the semicolons users may not."""
        self._states[label] = number
        self._insertion_order.append(label)
        if len(self._states) == 1:
            self._index = number

    def _next(self) -> int:
        return 1 + max(self._states.values()) if self._states else 0

    def defineTypes(self, labels: Any) -> None:
        """``defineTypes``: labels, given an index each in turn - or labels and their indices,
        as C++'s ``{{"A", 0}, {"b", 2}}`` or a dict gives them."""
        for label in labels.items() if isinstance(labels, dict) else labels:
            if isinstance(label, (list, tuple)) and len(label) == 2:
                self.defineType(str(label[0]), int(label[1]))
            else:
                self.defineType(label)

    def __str__(self) -> str:
        """What PyROOT's ``print`` shows of a category, which to it is a range over its states:
        each label and its index, by label as a C++ map keeps them."""
        each = (f'{{"{label}" , {index}}}' for label, index in sorted(self.states().items()))
        return f"{{ {', '.join(each)} }}" if self.states() else "{}"

    def states(self) -> dict[str, int]:
        return dict(self._states)

    def hasLabel(self, label: str) -> bool:
        return str(label) in self._states

    def hasIndex(self, index: int) -> bool:
        return int(index) in self._states.values()

    def lookupIndex(self, label: str) -> int:
        return self._states.get(str(label), INVALID_INDEX)

    def lookupName(self, index: int) -> str:
        return next((label for label, number in self._states.items() if number == int(index)), "")

    def size(self) -> int:
        return len(self._states)

    numTypes = size

    def _ordered_states(self) -> list[State]:
        return [State(label, number) for label, number in sorted(self._states.items())]

    def __iter__(self) -> Any:
        """Each state, by label - in the order of ROOT's map of them, its labels sorted."""
        return iter(self._ordered_states())

    def begin(self) -> _CategoryIterator:
        """``begin()``: the iterator at the first state, which ``std::next`` can step."""
        return _CategoryIterator(self._ordered_states(), 0)

    def end(self) -> _CategoryIterator:
        return _CategoryIterator(self._ordered_states(), len(self._states))

    def __len__(self) -> int:
        return len(self._states)

    # -- the value ----------------------------------------------------------------

    def getIndex(self) -> int:
        return self._index

    getCurrentIndex = getIndex

    def getLabel(self) -> str:
        return self.lookupName(self._index)

    getCurrentLabel = getLabel

    def label(self) -> str:
        """``RooAbsCategory::label``: the label of the current state."""
        return self.getLabel()

    def compute(self, ctx: Context) -> Any:
        return ctx.get(self._name, float(self._index))

    def getVal(self, nset: Any = None) -> float:
        return float(self._index)

    def printValue(self) -> str:
        return f"{self.getLabel()}(idx = {self._index})\n"

    def printMultiline(self, contents: int, verbose: bool, indent: str) -> str:
        """``RooAbsCategory::printMultiline``: RooAbsArg's part, then the value - its closing
        quote a bracket, as ROOT 6.40 prints it - and each state, by label."""
        text = self.arg_part(indent) + f"{indent}--- RooAbsCategory ---\n"
        if not self._states:
            return text + f"{indent}  ** No values defined **\n"
        text += f'{indent}  Value = {self._index} "{self.getLabel()})\n{indent}  Possible states:\n'
        return text + "".join(
            f"{indent}    {one}\t{n}\n" for one, n in sorted(self._states.items())
        )

    def defaultPrintContents(self, option: Any) -> int:
        return kName | kClassName | kValue

    def Print(self, option: str = "") -> None:
        style = self.defaultPrintStyle(option)
        if style not in (kStandard, kVerbose) or not self._states:
            super().Print(option)
            return
        text = self.printStream(self.defaultPrintContents(option), style)
        header, states = text.split("  Possible states:\n", 1)
        cout.write(header + "  Possible states:\n")
        # ROOT ends the state rows with newlines rather than std::endl. In
        # a PyROOT pipe they follow Python's buffered prints at process exit.
        cout.write_unflushed(states)


class State(tuple):  # type: ignore[type-arg]
    """A state as C++ iterates a category: ``std::pair<std::string, int>`` - a tuple too."""

    def __new__(cls, label: str, index: int) -> State:
        return super().__new__(cls, (label, index))

    @property
    def first(self) -> str:
        return str(self[0])

    @property
    def second(self) -> int:
        return int(self[1])


class _CategoryIterator:
    """An iterator over a category's states that C++'s ``std::next(it)`` can step."""

    __slots__ = ("_items", "at")

    def __init__(self, items: list[State], at: int = 0) -> None:
        self._items = items
        self.at = at

    def __iter__(self) -> _CategoryIterator:
        return self

    def __next__(self) -> State:
        if self.at >= len(self._items):
            raise StopIteration
        found = self._items[self.at]
        self.at += 1
        return found

    def __add__(self, count: Any) -> _CategoryIterator:
        return _CategoryIterator(self._items, self.at + int(count))

    def __sub__(self, count: Any) -> _CategoryIterator | int:
        if isinstance(count, _CategoryIterator):
            return self.at - count.at
        return _CategoryIterator(self._items, self.at - int(count))

    def __getitem__(self, index: int) -> State:
        return self._items[self.at + int(index)]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _CategoryIterator):
            return self.at == other.at and self._items == other._items
        return NotImplemented

    def __getattr__(self, name: str) -> Any:
        if name in ("first", "second"):
            return getattr(self._items[self.at], name)
        raise AttributeError(name)


class RooCategory(RooAbsCategory):
    """A category a macro sets: ``setLabel``, ``setIndex``, and a dataset's column of them."""

    def __init__(self, name: Any = "", title: Any = "", states: Any = None) -> None:
        super().__init__(name, title)
        if name == "" and title == "":
            self._index = INVALID_INDEX
        #: The named ranges - sets of labels - shared with every copy, as RooFit shares them.
        self._ranges: dict[str, list[str]] = {}
        pairs = states.items() if isinstance(states, dict) else (states or [])
        for label, index in pairs:  # a map of labels to indices, or C++'s {{label, index}, ...}
            self.defineType(label, index)

    def isFundamental(self) -> bool:
        return True

    def isDerived(self) -> bool:
        return False

    def _assign(self, value: Any) -> None:
        """``c = "Plus"``, ``c = 1``: C++'s ``operator=``, which sets the state."""
        if isinstance(value, str):
            self.setLabel(value)
        else:
            self.setIndex(int(value))

    def setIndex(self, index: Any, printError: bool = True) -> bool:
        if not self.hasIndex(int(index)):
            if printError:
                log(
                    self,
                    ERROR,
                    "InputArguments",
                    f"RooCategory: Trying to set invalid state "
                    f"{int(index)} for category {self._name}",
                )
            return True
        self._index = int(index)
        return False

    def setLabel(self, label: str, printError: bool = True) -> bool:
        if str(label) not in self._states:
            if printError:
                log(
                    self,
                    ERROR,
                    "InputArguments",
                    f"Trying to set invalid state label '{label}' for category {self._name}",
                )
            return True
        self._index = self._states[str(label)]
        return False

    def __setitem__(self, label: str, index: int) -> None:
        """``operator[](label) = index``: define the state if needed, then assign its index."""
        label = str(label)
        if label not in self._states:
            self._insertion_order.append(label)
            self._states[label] = self._next()
        self._states[label] = int(index)

    def __getitem__(self, label: str) -> int:
        """``operator[](label)``: define a missing state with the next available index."""
        label = str(label)
        if label not in self._states:
            self._insertion_order.append(label)
            self._states[label] = self._next()
        return self._states[label]

    def getIndex(self) -> int:
        """``RooCategory::evaluate``: the active index, else the first state's index."""
        if self.hasIndex(self._index):
            return self._index
        if not self._insertion_order:
            return INVALID_INDEX
        return self._states.get(self._insertion_order[0], INVALID_INDEX)

    getCurrentIndex = getIndex

    def getLabel(self) -> str:
        return self.lookupName(self.getIndex())

    getCurrentLabel = getLabel

    def setConstant(self, value: bool = True) -> None:
        self.setAttribute("Constant", bool(value))

    def setRange(self, name: str, labels: Any) -> None:
        self.clearRange(name, True)
        self.addToRange(name, labels)

    def addToRange(self, name: str, labels: Any) -> None:
        if isinstance(labels, int):
            label = self.lookupName(labels)
            if not label:
                return
            labels = label
        self._ranges.setdefault(str(name), []).extend(
            one for one in str(labels).split(",") if one
        )

    def clearRange(self, name: str, silent: bool = False) -> None:
        if str(name) not in self._ranges:
            if not silent:
                log(
                    self,
                    ERROR,
                    "InputArguments",
                    f"RooCategory::clearRange({self.GetName()}) ERROR: "
                    "must specify valid range name",
                )
            return
        del self._ranges[str(name)]

    def range_indices(self, name: str) -> list[int]:
        found: list[int] = []
        for one in self._ranges.get(str(name), []):
            found.append(int(one) if isinstance(one, int) else self.lookupIndex(one))
        return found

    def isStateInRange(self, rangeName: Any, state: Any) -> bool:
        if rangeName is None or not self._ranges:
            return True
        if str(rangeName) not in self._ranges:
            return False
        if isinstance(state, str):
            return self.lookupIndex(state) in self.range_indices(str(rangeName))
        return int(state) in self.range_indices(str(rangeName))

    def inRange(self, name: str) -> bool:
        return self.isStateInRange(name, self.getIndex())

    def hasRange(self, name: Any) -> bool:
        return name is not None and str(name) in self._ranges

    # -- as a dataset keeps it ----------------------------------------------------

    def stored_value(self) -> float:
        return float(self._index)

    def load_value(self, value: Any) -> None:
        self._index = int(value)

    def can_hold(self, value: Any) -> bool:
        return int(value) in self._states.values()

    def value_text(self, value: Any) -> str:
        """The index as ROOT says which a category was given: ``RooCategory::evaluate`` takes
        one that is none of its states for the first state defined."""
        states = list(self._states.values())
        return str(int(value) if int(value) in states else [*states, INVALID_INDEX][0])

    def copy_value_from(self, other: Any) -> None:
        self._index = int(other.getIndex())

    def _copy_state(self, other: Any) -> None:
        self._states = dict(other._states)
        self._insertion_order = list(other._insertion_order)


class _Derived(RooAbsCategory):
    """A category computed from other values - not set, but worked out, event by event."""

    def isFundamental(self) -> bool:
        return False

    def as_fundamental(self) -> RooCategory:
        """The category a dataset keeps a column of: the same states, set rather than computed."""
        made = RooCategory(self._name, self._title)
        for label, index in self._states.items():
            made._add_state(label, index)
        return made

    def getIndex(self) -> int:
        return int(np.asarray(self.compute({})))

    getCurrentIndex = getIndex

    def getLabel(self) -> str:
        return self.lookupName(self.getIndex())

    getCurrentLabel = getLabel

    def printValue(self) -> str:
        return f"{self.getLabel()}(idx = {self.getIndex()})\n"

    def defaultPrintContents(self, option: Any) -> int:
        return kName | kClassName | kValue | kArgs

    def state_word(self) -> str:
        """Asked its label to print it, a computed category has just worked itself out."""
        return "Clean"


class RooThresholdCategory(_Derived):
    """``RooThresholdCategory``: the state of the first threshold a value is below, else the
    default."""

    def __init__(
        self, name: Any, title: Any, x: Any, defaultLabel: str, defaultIndex: int = 0
    ) -> None:
        super().__init__(name, title)
        self.x = self._proxy("inputVar", x)
        self.defineType(defaultLabel, defaultIndex)
        self._default = int(defaultIndex)
        self._thresholds: list[tuple[float, int]] = []

    def addThreshold(self, upperLimit: float, label: str, index: Any = None) -> bool:
        if not self.hasLabel(label):
            self.defineType(label, index)
        self._thresholds.append((float(upperLimit), self.lookupIndex(label)))
        self._thresholds.sort(key=lambda pair: pair[0])
        return False

    def compute(self, ctx: Context) -> Any:
        x = np.asarray(self.x.compute(ctx), dtype=np.float64)
        found = np.full(x.shape, float(self._default))
        for limit, index in reversed(self._thresholds):
            found = np.where(x < limit, float(index), found)
        return found if found.ndim else float(found)


class RooBinningCategory(_Derived):
    """``RooBinningCategory``: the number of the bin of a named binning a value falls in."""

    def __init__(
        self, name: Any, title: Any, x: Any, binningName: Any = None, catTypeName: str = ""
    ) -> None:
        super().__init__(name, title)
        self.x = self._proxy("inputVar", x)
        self._binning = binningName
        prefix = catTypeName or f"{x.GetName()}_{binningName or ''}_bin".replace("__", "_")
        for index in range(x.getBins(binningName)):
            self.defineType(f"{prefix}{index}", index)

    def compute(self, ctx: Context) -> Any:
        binning = self.x.getBinning(self._binning)
        found = np.asarray(binning.binNumbers(self.x.compute(ctx)), dtype=np.float64)
        return found if found.ndim else float(found)


class RooMappedCategory(_Derived):
    """``RooMappedCategory``: another category's states mapped - by wildcard - onto new ones."""

    def __init__(
        self,
        name: Any,
        title: Any,
        input: Any,
        defaultLabel: str = "NotMapped",
        defaultIndex: Any = None,
    ) -> None:
        super().__init__(name, title)
        self.input = self._proxy("input", input)
        self.defineType(defaultLabel, defaultIndex)
        self._default = self.lookupIndex(defaultLabel)
        self._rules: dict[str, int] = {}

    def map(self, pattern: str, label: str, index: Any = None) -> bool:
        """Send the states ``pattern`` matches to ``label``. Where several patterns match a
        state the first in alphabetical order has it, as RooFit keeps them in a ``std::map``."""
        if str(pattern) in self._rules:
            log(self, ERROR, "InputArguments", f"RooMappedCategory::map({self._name}): ERROR "
                f"expression {pattern} already mapped")  # fmt: skip
            return True
        if not self.hasLabel(label):
            self.defineType(label, index)
        self._rules[str(pattern)] = self.lookupIndex(label)
        self._rules = dict(sorted(self._rules.items()))
        return False

    def printMetaArgs(self) -> str:
        """``map=(1:a,b 2:c none:*)``: the patterns by the state they lead to, and the rest."""
        text, before = "", None
        for pattern, index in self._rules.items():
            text += f",{pattern}" if index == before else f" {index}:{pattern}"
            before = index
        return f"map=({text} {self.lookupName(self._default)}:*) ".replace("( ", "(")

    def _target(self, source: str) -> int:
        import fnmatch

        rules = self._rules.items()
        return next(
            (index for pattern, index in rules if fnmatch.fnmatchcase(source, pattern)),
            self._default,
        )

    def compute(self, ctx: Context) -> Any:
        values = np.asarray(self.input.compute(ctx), dtype=np.float64)
        table = {
            float(index): float(self._target(label)) for label, index in self.input.states().items()
        }
        found = np.vectorize(
            lambda v: table.get(float(v), float(self._default)), otypes=[np.float64]
        )(values)
        return found if found.ndim else float(found)


class RooMultiCategory(_Derived):
    """``RooMultiCategory``: one state for each combination of several categories' states."""

    _SERVED = "VS"

    def __init__(self, name: Any, title: Any, inputs: Any) -> None:
        from .collections import as_list

        super().__init__(name, title)
        ordered = as_list(inputs)
        if isinstance(inputs, (set, frozenset)):
            # a Python set has no order ROOT sees either: sorted by name, as ROOT's run
            # happened to take them
            ordered = sorted(ordered, key=lambda one: one.GetName())
        self.inputs = self._list_proxy("input", ordered)
        import itertools

        lists = [list(one.states().items()) for one in ordered]
        for number, combination in enumerate(itertools.product(*reversed(lists))):
            labels = [label for label, _ in reversed(combination)]
            self._add_state("{" + ";".join(labels) + "}", number)

    def compute(self, ctx: Context) -> Any:
        found: Any = 0.0
        stride = 1
        for one in self.inputs:
            position = {float(index): float(i) for i, index in enumerate(one.states().values())}
            values = np.asarray(one.compute(ctx), dtype=np.float64)
            found = found + stride * np.vectorize(position.get, otypes=[np.float64])(values)
            stride *= len(position)
        found = np.asarray(found, dtype=np.float64)
        return found if found.ndim else float(found)


class RooSuperCategory(_Derived):
    """``RooSuperCategory``: a multi-category whose state can be set, setting its inputs'.

    It is made of the :class:`RooMultiCategory` it keeps inside, ``<name>_internalMultiCat``,
    which a workspace takes in as a node of its own.
    """

    _SERVED = "VS"

    def __init__(self, name: Any, title: Any, inputs: Any) -> None:
        super().__init__(name, title)
        made = RooMultiCategory(f"{name}_internalMultiCat", title, inputs)
        self.multi = self._proxy("MultiCatProxy", made)
        self._states = made.states()
        self._is_copy = False

    @property
    def inputs(self) -> Any:
        return self.multi.inputs

    def _copy_constructed(self) -> None:
        self._is_copy = True

    def printed_servers(self) -> list[Any]:
        """A copy lists its inner category twice: RooFit's copy constructor takes the original's
        as an input and then adds its own clone of it, and both are redirected to one node."""
        return self.servers() * (2 if self._is_copy else 1)

    def compute(self, ctx: Context) -> Any:
        return self.multi.compute(ctx)

    def setLabel(self, label: str, printError: bool = True) -> bool:
        if not self.hasLabel(label):
            return True
        labels = str(label).strip("{}").split(";")
        for one, part in zip(self.inputs, labels, strict=False):
            one.setLabel(part)
        return False
