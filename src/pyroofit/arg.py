"""``RooAbsArg``: a node of a RooFit model - its name, what it is made of, and its attributes.

A model is a graph: a Gaussian is made of ``x``, ``mean`` and ``sigma``, a
sum of its components and their fractions. Each node keeps its inputs as
named *proxies* in the order its class declares them, which is what
``Print`` shows (``[ x=x mean=mean sigma=sigma ]``) and what the walks here
follow: :meth:`RooAbsArg.getVariables` for the leaves, ``getParameters`` for
those that are not the data's, ``getComponents`` for the nodes.

This is also where a node's ``TObject`` behaviour lives - ``GetName``,
``ClassName``, ``InheritsFrom`` - kept here rather than taken from
:mod:`xrdroot.pyroot.core`, so that the engine stands on xrdroot alone; a
``TObject`` of the pyroot layer can take its place as the base without
anything else changing.
"""

from __future__ import annotations

import copy
import functools
import itertools
import weakref
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any, cast

import numpy as np

from . import cout
from .collections import RooArgList, RooArgSet, _ArgIterator, as_list
from .messages import DEBUG, debugging, log
from .persisting import Written
from .printing import (
    RooPrintable,
    address,
    kArgs,
    kClassName,
    kName,
    kValue,
)
from .showing import shown

__all__ = [
    "Proxy",
    "RooAbsArg",
    "RooCategoryProxy",
    "RooRealProxy",
    "RooTemplateProxy",
    "graph_changed",
]

#: How many times any node's name or inputs have changed: what the cached walks are checked against.
_GRAPH = [0]
#: A number for each node made, in turn.
_SERIALS = itertools.count()
#: Every node alive, by its number: where the nodes a node is an input of are found.
_LIVE: weakref.WeakValueDictionary[int, RooAbsArg] = weakref.WeakValueDictionary()
#: The leaf values a legacy model's proxies read during one batched evaluation, by name.
_BOUND: ContextVar[dict[str, Any] | None] = ContextVar("_BOUND", default=None)


def graph_changed() -> None:
    """Forget every cached walk: a node was renamed, or given another input."""
    _GRAPH[0] += 1


def configuration_changed(node: RooAbsArg) -> None:
    """A configuration setter can change an integral without moving any of its variables."""
    state = node.__dict__
    state["_configuration_version"] = state.get("_configuration_version", 0) + 1


def configuration_key(node: RooAbsArg, names: frozenset[str], rng: Any) -> tuple[Any, ...]:
    """ROOT's numerical integrals retain their shape configuration; analytic factors stay live."""
    walked = node._walked()
    identities = tuple(id(arg) for arg in walked)
    configured = [arg for arg in walked if "_configuration_version" in arg.__dict__]
    if not configured:
        return identities, ()
    live = {id(arg) for arg in _integral_inputs(node, names, rng, set())}
    return identities, tuple((id(arg), arg.__dict__["_configuration_version"])
                             for arg in configured if id(arg) in live)


def integral_key(func: Any, names: frozenset[str], ctx: dict[str, Any], rng: Any) -> Any:
    """What an integral of ``func`` over ``names`` depends on - the other variables' values and
    the ranges - or ``None`` when one of them is a column, which is not worth remembering.

    RooFit caches its integrals the same way, recomputing one only when a
    parameter it depends on has changed.
    """
    values: list[tuple[Any, ...]] = []
    for leaf in func.leaves():
        found = _seen_by_integral(leaf, names, ctx, rng)
        if any(np.ndim(value) for value in found):
            return None
        values.append((leaf.GetName(), *found))
    return (names, rng, tuple(values), configuration_key(func, names, rng))


def _seen_by_integral(leaf: Any, names: frozenset[str], ctx: dict[str, Any], rng: Any) -> Any:
    """What an integral over ``names`` depends on of one variable: the ends of one it is over -
    nothing of a category, whose states are all summed - and the value of any other."""
    name = leaf.GetName()
    if name in names:
        return (leaf.getMin(rng), leaf.getMax(rng)) if hasattr(leaf, "getMin") else ()
    value = ctx.get(name)
    if value is None:
        return (float(leaf.getVal()),)
    return (value if np.ndim(value) else float(value),)


def _integral_inputs(node: RooAbsArg, names: frozenset[str], rng: Any,
                     seen: set[int]) -> list[RooAbsArg]:
    from .integration import closed_names

    if id(node) in seen:
        return []
    seen.add(id(node))
    part = names & node.dependents()
    if part and not node.isFundamental() and closed_names(node, part, rng) != part:
        return []
    found = [node]
    for server in node.servers():
        found.extend(_integral_inputs(server, names, rng, seen))
    return found


class _ServerList(list[Any]):
    """A node's servers, as a list that also has C++'s ``begin()`` and ``end()``.

    ROOT's ``servers()`` returns a collection, and a translated macro copies it
    with ``RooArgList{arg.servers().begin(), arg.servers().end()}``. A plain
    list compares equal to what existing code expects and these two methods
    let that range construction work.
    """

    def begin(self) -> _ArgIterator:
        return _ArgIterator(self, 0)

    def end(self) -> _ArgIterator:
        return _ArgIterator(self, len(self))


class Proxy:
    """One named input of a node: a single argument, or a list of them."""

    __slots__ = ("name", "target", "many", "shape")

    def __init__(self, name: str, target: Any, many: bool = False, shape: bool = False) -> None:
        self.name = name
        self.target = target
        self.many = many
        self.shape = shape

    def args(self) -> list[Any]:
        return list(self.target) if self.many else [self.target]

    def text(self) -> str:
        """``RooAbsProxy::print``: ``name=arg``, or ``name=(a,b)`` for a list."""
        if self.many:
            return f"{self.name}=(" + ",".join(one.GetName() for one in self.target) + ")"
        return f"{self.name}={self.target.GetName()}"


def _copy_constructing(init: Any) -> Any:
    """``init``, or - given only a node of the class, and perhaps a new name - C++'s copy
    constructor: ``RooAddPdf model1(model)`` a clone of ``model``, made anew."""

    @functools.wraps(init)
    def made(self: Any, *args: Any, **kwargs: Any) -> None:
        named = len(args) == 1 or (len(args) == 2 and isinstance(args[1], str))
        if kwargs or not named or not isinstance(args[0], type(self)):
            init(self, *args, **kwargs)
            return
        self.__dict__.update(args[0].clone(args[1] if len(args) == 2 else None).__dict__)
        self._alive()

    return made


class RooAbsArg(RooPrintable, Written):
    """A node of a model: named, titled, made of other nodes, with attributes."""

    #: How ``printCompactTree`` marks this node's inputs: for their value, their shape, or both.
    _SERVED = "V-"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            cls.__init__ = _copy_constructing(cls.__dict__["__init__"])  # type: ignore[method-assign]

    def __init__(self, name: Any = "", title: Any = "") -> None:
        self._alive()
        self._name = str(name)
        self._title = str(title) if title is not None else ""
        self._proxies: list[Proxy] = []
        self._attributes: set[str] = set()
        self._strings: dict[str, str] = {}
        self._myws: Any = None

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign through a proxy attribute, as C++'s ``proxy = value`` does."""
        existing = self.__dict__.get(name)
        if isinstance(existing, RooRealProxy) and not isinstance(value, RooRealProxy):
            existing._assign(value)
            return
        super().__setattr__(name, value)

    def _alive(self) -> None:
        """Number this node as the latest made, and keep where it can be found while it lives."""
        self._serial = next(_SERIALS)
        _LIVE[self._serial] = self

    def clearValueAndShapeDirty(self) -> None:
        """``RooAbsArg::clearValueAndShapeDirty``: values here are always worked out fresh."""
        return None

    def setWorkspace(self, ws: Any) -> None:
        """``setWorkspace``: remember the workspace that owns this node, as a weak link."""
        self._myws = weakref.ref(ws)

    def workspace(self) -> Any:
        """``workspace``: the workspace that last took this node in, if it is still alive."""
        found = self.__dict__.get("_myws")
        return None if found is None else found()

    # -- TObject ------------------------------------------------------------------

    def GetName(self) -> str:
        return self._name

    def GetTitle(self) -> str:
        return self._title

    def SetName(self, name: str) -> None:
        self._name = str(name)
        graph_changed()

    def SetTitle(self, title: str) -> None:
        self._title = str(title)

    def SetNameTitle(self, name: str, title: str) -> None:
        self.SetName(name)
        self.SetTitle(title)

    def ClassName(self) -> str:
        return type(self).__name__

    def InheritsFrom(self, name: Any) -> bool:
        wanted = name if isinstance(name, str) else getattr(name, "__name__", str(name))
        return any(klass.__name__ == wanted for klass in type(self).__mro__)

    def IsA(self) -> Any:
        return type(self)

    def __repr__(self) -> str:
        return shown(self) or f"<{self.ClassName()}::{self._name}>"

    def __str__(self) -> str:
        """What PyROOT's ``print`` shows of a node: what ``Print()`` prints, line end and all."""
        return self.printStream(self.defaultPrintContents(""), self.defaultPrintStyle(""))

    # -- inputs -------------------------------------------------------------------

    def _linked(self, inputs: list[Proxy], made: Any = None) -> None:
        """``RooAbsArg::addServer``'s trace: each node these ``inputs`` make one of this node's
        servers - or of a copy's, ``made`` - for who follows how a model is put together."""
        if not debugging("LinkStateMgmt"):
            return
        for proxy in inputs:
            for one in proxy.args():
                log(self, DEBUG, "LinkStateMgmt", f"RooAbsArg::addServer({address(made or self)},"
                    f"{self.GetName()}): adding server {one.GetName()}({address(one)}) for "
                    f"{'shape' if proxy.shape else 'value '}")  # fmt: skip

    def _copied_links(self, made: Any) -> None:
        """``made``, a copy, takes its servers from the list of them, and then those it has a
        proxy of their own for once more."""
        own = [proxy for proxy in self._proxies if not proxy.many]
        self._linked([Proxy("", self.servers(), many=True), *own], made)

    def _proxy(self, name: str, target: Any, shape: bool = False) -> Any:
        """Declare one input called ``name``; the argument itself is returned."""
        self._proxies.append(Proxy(name, target, False, shape))
        self._linked(self._proxies[-1:])
        graph_changed()
        return target

    def _list_proxy(self, name: str, targets: Any) -> RooArgList:
        """Declare a list of inputs called ``name``."""
        made = RooArgList(as_list(targets))
        self._proxies.append(Proxy(name, made, True))
        self._linked(self._proxies[-1:])
        graph_changed()
        return made

    def servers(self) -> list[Any]:
        """What this node is made of, each once, in the order its inputs were declared."""
        found: list[Any] = []
        for proxy in self._proxies:
            for one in proxy.args():
                if not any(one is seen for seen in found):
                    found.append(one)
        return _ServerList(found)

    def value_servers(self) -> list[Any]:
        """What this node's *value* is computed from, its shape inputs left out - ROOT's
        ``valueServerList``. A shape input says how the value is formed rather than what it is,
        so a component selection does not follow one: ``RooAbsReal::plotOnCompSelect`` walks its
        nodes with ``valueOnly`` set, which is what keeps a sample's bin width - shared by every
        sample of a channel - from making its neighbours look selected."""
        found: list[Any] = []
        for proxy in self._proxies:
            if proxy.shape:
                continue
            for one in proxy.args():
                if not any(one is seen for seen in found):
                    found.append(one)
        return found

    def shape_servers(self) -> list[Any]:
        """The inputs that only say how this node is shaped, not what its value is."""
        found: list[Any] = []
        for proxy in self._proxies:
            if not proxy.shape:
                continue
            for one in proxy.args():
                if not any(one is seen for seen in found):
                    found.append(one)
        return found

    def isValueServer(self, other: Any) -> bool:
        """Whether this node is a direct value server of ``other``, as ROOT's client list says."""
        return any(one is self for one in other.value_servers())

    def isShapeServer(self, other: Any) -> bool:
        """Whether this node is a direct shape server of ``other``."""
        return any(one is self for one in other.shape_servers())

    def _walk_value(self) -> Iterator[RooAbsArg]:
        """:meth:`_walk` over this node's value inputs only."""
        seen: list[RooAbsArg] = []
        stack: list[RooAbsArg] = [self]
        while stack:
            node = stack.pop(0)
            if any(node is one for one in seen):
                continue
            seen.append(node)
            yield node
            stack[0:0] = node.value_servers()

    def clients(self) -> list[RooAbsArg]:
        """The nodes alive that have this one among their inputs, in the order they were made -
        the order RooFit's client list has them in, each having added itself when made."""
        return [
            node
            for _, node in sorted(_LIVE.items())
            if any(one is self for proxy in node._proxies for one in proxy.args())
        ]

    def arg_part(self, indent: str) -> str:
        """``RooAbsArg::printMultiline`` of a node of no inputs, whose state is clean: its
        attributes, where it is, and each node it is an input of."""
        if self._proxies:
            from pyroofit import errors as _errors

            raise _errors.unsupported_error(
                f"the verbose print of {self._name!r}, a node made of others, is not here: "
                "RooFit prints its servers, proxies and cache states, which this does not keep"
            )
        attributes = f" [{','.join(sorted(self._attributes))}] " if self._attributes else ""
        lines = [
            "--- RooAbsArg ---",
            "  Value State: clean",
            "  Shape State: clean",
            f"  Attributes: {attributes}",
            f"  Address: {address(self)}",
            "  Clients: ",
            *(
                f'    ({address(one)},V-) {one.ClassName()}::{one.GetName()} "{one.GetTitle()}"'
                for one in self.clients()
            ),
            "  Servers: ",
            "  Proxies: ",
        ]
        return "".join(f"{indent}{line}\n" for line in lines)

    def numProxies(self) -> int:
        return len(self._proxies)

    def isFundamental(self) -> bool:
        return False

    def isDerived(self) -> bool:
        return True

    def _walk(self, connected: bool = False) -> Iterator[RooAbsArg]:
        """This node and every node under it - or only those ``connected`` - once, depth first."""
        seen: list[RooAbsArg] = []
        stack: list[RooAbsArg] = [self]
        while stack:
            node = stack.pop(0)
            if any(node is one for one in seen):
                continue
            seen.append(node)
            yield node
            stack[0:0] = node.connected_servers() if connected else node.servers()

    def _walked(self) -> list[RooAbsArg]:
        """:meth:`_walk`, remembered until the graph changes - and by this node alone: a copy
        starts with all its original holds, and its own walk begins at itself."""
        cached = self.__dict__.get("_walk_cache")
        if cached is None or cached[0] != _GRAPH[0] or cached[1][0] is not self:
            cached = (_GRAPH[0], list(self._walk()))
            self.__dict__["_walk_cache"] = cached
        return cached[1]

    def connected_servers(self) -> list[Any]:
        """The inputs this node's value comes from now: all of them, unless it is a choice."""
        return self.servers()

    def _connected(self) -> list[RooAbsArg]:
        """:meth:`_walked` without what a choice (``RooMultiPdf``) leaves out at the moment,
        remembered until the graph or a choice changes."""
        walked = self._walked()
        choices = self._choices(walked)
        if not choices:
            return walked
        chosen = (id(walked), *(id(one) for c in choices for one in c.connected_servers()))
        cached = self.__dict__.get("_connected_cache")
        if cached is None or cached[0] != chosen:
            cached = (chosen, list(self._walk(connected=True)))
            self.__dict__["_connected_cache"] = cached
        return cached[1]

    def _choices(self, walked: list[RooAbsArg]) -> list[RooAbsArg]:
        """Those of the nodes ``walked`` that have inputs their value does not come from."""
        cached = self.__dict__.get("_choices_cache")
        if cached is None or cached[0] is not walked:
            everything = RooAbsArg.connected_servers
            cached = (walked, [c for c in walked if type(c).connected_servers is not everything])
            self.__dict__["_choices_cache"] = cached
        return cast("list[RooAbsArg]", cached[1])

    def leaves(self) -> list[Any]:
        """The fundamental nodes under this one: its variables and constants - those its value
        depends on as things are, if a node under it is a choice."""
        return [node for node in self._connected() if node.isFundamental()]

    def integrated_names(self) -> frozenset[str]:
        """The variables this node integrates over: what it is made of but not a function of."""
        return frozenset()

    def value_leaves(self) -> list[Any]:
        """:meth:`leaves` but those integrated over - which RooFit has as shape servers, not value
        servers, and so as no parameter of a model."""
        cached = self.__dict__.get("_value_cache")
        walked = self._connected()
        if cached is None or cached[0] is not walked:
            hidden, servers = self.integrated_names(), self.connected_servers()
            seen = {id(one) for server in servers for one in server.value_leaves()} | {id(self)}
            cached = (walked, [one for one in self.leaves()
                               if id(one) in seen and one.GetName() not in hidden])  # fmt: skip
            self.__dict__["_value_cache"] = cached
        return list(cached[1])

    def getVariables(self, stripDisconnected: bool = True) -> RooArgSet:
        """The variables under this node, sorted by name, in a set RooFit calls "parameters" -
        the name that ``Print`` shows, as it does the "dependents" of :meth:`getObservables`
        and the "<name>_components" of :meth:`getComponents`."""
        found = self.value_leaves() if stripDisconnected else self._chosen_or_not()
        return RooArgSet(
            [one for one in found if not one.InheritsFrom("RooConstVar")], "parameters"
        ).sorted_copy()

    def _chosen_or_not(self) -> list[Any]:
        """:meth:`value_leaves` with those of what a choice leaves out."""
        walked = self._walked()
        if not self._choices(walked):
            return self.value_leaves()
        seen = {id(one) for server in self.servers() for one in server._chosen_or_not()}
        hidden = self.integrated_names()
        return [one for one in walked if id(one) in seen and one.GetName() not in hidden]

    def getParameters(self, observables: Any = None, *rest: Any) -> Any:
        """The variables that are not ``observables`` - a set, or a dataset's columns.

        ROOT has a second overload, ``getParameters(observables, outputSet)``,
        which adds the parameters to a set the caller holds - kept sorted by
        name, as ROOT sorts it - and returns ``false`` for no error. A macro
        that snapshots that set to restore its parameters between fits relies
        on it being filled. A last argument ``false`` - ``stripDisconnected`` - asks for the
        parameters of what is not chosen too.
        """
        strip = not (rest and isinstance(rest[-1], (bool, int)) and not rest[-1])
        found = self._parameters(observables, strip)
        if rest and isinstance(rest[0], RooArgSet):
            rest[0].add(found, True)
            rest[0].sort()
            return False
        return found

    def _parameters(self, observables: Any, strip: bool = True) -> RooArgSet:
        """``getParameters``' set: what a node that is not a plain function overrides."""
        exclude = set(_observable_names(observables))
        return RooArgSet(
            [one for one in self.getVariables(strip) if one.GetName() not in exclude], "parameters"
        ).sorted_copy()

    def getObservables(self, observables: Any = None, valueOnly: bool = True) -> RooArgSet:
        """The variables that are among ``observables``."""
        wanted = set(_observable_names(observables))
        return RooArgSet(
            [
                one
                for one in (self.value_leaves() if valueOnly else self.leaves())
                if one.GetName() in wanted and not one.InheritsFrom("RooConstVar")
            ],
            "dependents",
        )

    def getComponents(self) -> RooArgSet:
        return RooArgSet(
            [node for node in self._walk() if not node.isFundamental()],
            f"{self.GetName()}_components",
        )

    def dependsOn(self, other: Any, ignoreArg: Any = None, valueOnly: bool = False) -> bool:
        names = {one.GetName() for one in as_list(other)}
        walk = self._walk_value() if valueOnly else self._walk()
        return any(node.GetName() in names for node in walk if node is not ignoreArg)

    dependsOnValue = dependsOn

    def dependents(self) -> frozenset[str]:
        """The names of every variable this node is a function of."""
        cached = self.__dict__.get("_dependents_cache")
        walked = self._connected()
        if cached is None or cached[0] is not walked:
            cached = (walked, frozenset(one.GetName() for one in self.value_leaves()))
            self.__dict__["_dependents_cache"] = cached
        return cached[1]

    def findServer(self, name: Any) -> Any:
        wanted = name if isinstance(name, str) else name.GetName()
        return next((one for one in self.servers() if one.GetName() == wanted), None)

    def redirectServers(
        self, given: Any, mustReplaceAll: bool = False, nameChange: bool = False
    ) -> bool:
        """Take for each input the argument of its name in ``given`` - or, with ``nameChange``,
        the one made to stand for it - and say whether one that had to be replaced was not."""
        from .customizer import redirect, redirect_by

        named = {one.GetName(): one for one in as_list(given)}
        before = self.servers()
        if nameChange:
            redirect(self, list(named.values()))
        else:
            redirect_by(self, lambda one: named.get(one.GetName(), one))
        after = {id(one) for one in self.servers()}
        left = [one for one in before if id(one) in after and one is not named.get(one.GetName())]
        return bool(mustReplaceAll and left)

    def recursiveRedirectServers(
        self, given: Any, mustReplaceAll: bool = False, nameChange: bool = False
    ) -> bool:
        """:meth:`redirectServers` of this node and of everything it is made of."""
        nodes = [node for node in self._walk() if not node.isFundamental()]
        found = [node.redirectServers(given, mustReplaceAll, nameChange) for node in nodes]
        return any(found)

    # -- attributes ---------------------------------------------------------------

    def setAttribute(self, name: str, value: bool = True) -> None:
        if value:
            self._attributes.add(str(name))
        else:
            self._attributes.discard(str(name))

    def getAttribute(self, name: str) -> bool:
        return str(name) in self._attributes

    def attributes(self) -> set[str]:
        return set(self._attributes)

    def setStringAttribute(self, key: str, value: Any) -> None:
        if value is None:
            self._strings.pop(str(key), None)
        else:
            self._strings[str(key)] = str(value)

    def getStringAttribute(self, key: str) -> Any:
        return self._strings.get(str(key))

    def stringAttributes(self) -> dict[str, str]:
        return dict(self._strings)

    def removeStringAttribute(self, key: str) -> None:
        self._strings.pop(str(key), None)

    def isConstant(self) -> bool:
        return self.getAttribute("Constant")

    def addOwnedComponents(self, comps: Any) -> bool:
        """``RooAbsArg::addOwnedComponents``: keep components alive with this node."""
        owned = self.__dict__.setdefault("_owned_components", [])
        if isinstance(comps, (RooArgList, RooArgSet, list, tuple)):
            owned.extend(as_list(comps))
        elif comps is not None:
            owned.append(comps)
        return True

    # -- values -------------------------------------------------------------------

    def copy_value_from(self, other: Any) -> None:
        """Take ``other``'s value, as ``copyCache`` is run over a collection's members.

        ``RooAbsCollection::assign`` (``RooAbsCollection.cxx:282-294``) runs ``copyCache``
        over every member of a set, and a set holds nodes with no number of their own - a
        pdf, an integral - as readily as variables. Those copy nothing, and the nodes that
        do keep a value override this.
        """

    # -- copies -------------------------------------------------------------------

    def treeNodeServerList(
        self, nodes: Any = None, valueOnly: bool = False, recurse: bool = True
    ) -> None:
        """``treeNodeServerList``: append this node's server tree, each node once, to ``nodes``."""
        from .graphviz import _nodes

        if nodes is None:
            return
        found = _nodes(self)
        if not recurse:
            found = found[:1]
        for one in found:
            nodes.add(one)

    def compileForNormSet(self, normSet: Any, ctx: Any = None) -> Any:
        """``RooAbsArg::compileForNormSet``: a copy ready for the observables ``normSet``."""
        from .normset import compileForNormSet

        return compileForNormSet(self, normSet)

    def clone(self, newname: Any = None) -> Any:
        """A copy of this node sharing its inputs, as ``RooAbsArg::clone`` makes one."""
        made = copy.copy(self)
        made._alive()  # a client of the inputs it shares, in its own right
        made._proxies = [Proxy(p.name, p.target, p.many, p.shape) for p in self._proxies]
        made._attributes = set(self._attributes)
        made._strings = dict(self._strings)
        self._copied_links(made)
        made._copy_state(self)
        made._copy_constructed()
        if newname:
            made._name = str(newname)
        return made

    def Clone(self, newname: Any = None) -> Any:
        return self.clone(newname)

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        made = self.__class__.__new__(self.__class__)
        memo[id(self)] = made  # before its inputs: a node may be reached again through them
        self._copied_links(made)
        made.__dict__.update(copy.deepcopy(self.__dict__, memo))
        made._alive()
        made._copy_constructed()
        return made

    def _copy_constructed(self) -> None:
        """What a class's C++ copy constructor leaves different in a copy: nothing, for most."""

    def _copy_state(self, other: Any) -> None:
        """Give a fresh copy its own copies of whatever state its class keeps."""

    def cloneTree(self, newname: Any = None) -> Any:
        """A deep copy of this node and everything under it, the top renamed if asked."""
        memo: dict[int, Any] = {}
        made = copy.deepcopy(self, memo)
        if newname:
            made._name = str(newname)
        return made

    # -- printing -----------------------------------------------------------------

    def printName(self) -> str:
        return self._name

    def printTitle(self) -> str:
        return self._title

    def printClassName(self) -> str:
        return self.ClassName()

    def printArgs(self) -> str:
        shown = [proxy.text() for proxy in self._proxies if not proxy.name.startswith("!")]
        meta = self.printMetaArgs()
        if not shown and not meta:
            return "" if not self._proxies else "[ " + meta + "]"
        return "[ " + "".join(one + " " for one in shown) + meta + "]"

    def printMetaArgs(self) -> str:
        return ""

    def defaultPrintContents(self, option: Any) -> int:
        return kName | kClassName | kValue | kArgs

    def printTree(self, indent: str) -> str:
        return self.compact_tree("", None)

    def compact_tree(self, indent: str, client: Any) -> str:
        """``printCompactTree``: this node and, indented, everything it is made of."""
        text = indent + address(self)
        if client is not None:
            text += "/" + client._SERVED
        text += f" {self.ClassName()}::{self._name} = {self.printValue()}"
        if self._proxies:
            text += f" [Auto,{self.state_word()}] "
        text += "\n"
        for server in self.printed_servers():
            text += server.compact_tree(indent + "  ", self)
        return text

    def printed_servers(self) -> list[Any]:
        """What ``printCompactTree`` lists under this node: RooFit's own server list."""
        return self.servers()

    def state_word(self) -> str:
        """``Dirty`` or ``Clean``, as ROOT's value cache is when the tree is printed."""
        return "Dirty"

    def printCompactTree(
        self, indent: str = "", filename: Any = None, namePat: Any = None, client: Any = None
    ) -> None:
        """The tree, to the screen - or to the file ``filename`` names, made afresh."""
        text = self.compact_tree(str(indent), None)
        if filename:
            with open(str(filename), "w", encoding="utf-8") as out:
                out.write(text)
            return
        cout.write(text)

    def graphVizTree(
        self, target: Any, delimiter: str = "\n", useTitle: bool = False, useLatex: bool = False
    ) -> None:
        """The graph of this node and what it is made of, as GraphViz DOT (:mod:`.graphviz`):
        into the file ``target`` names, or written to ``target``, a stream."""
        from .graphviz import graphviz

        text = graphviz(self, str(delimiter), bool(useTitle))
        if isinstance(target, str) or hasattr(target, "__fspath__"):
            with open(target, "w", encoding="utf-8") as out:
                out.write(text)
            return
        target << text

    def printComponentTree(self, indent: str = "", namePat: Any = None, nLevel: int = 999) -> None:
        if nLevel == 0 or self.isFundamental() or self.InheritsFrom("RooConstVar"):
            return
        if not namePat or str(namePat) in self._name:
            cout.write(str(indent))
            self.Print()
        for server in self.printed_servers():
            server.printComponentTree(str(indent) + "  ", namePat, nLevel - 1)


class RooRealProxy:
    """``RooTemplateProxy<RooAbsReal>``: one real-valued input a hand-written model holds.

    A model translated from C++ reads a proxy as the value itself: it adds and multiplies
    them, asks their range, assigns through them to store a generated value, and calls
    methods the argument has.  The proxy forwards to that argument and registers it as its
    owner's input, as ROOT's proxy does when it is constructed.
    """

    def __init__(self, *args: Any) -> None:
        self._name = ""
        self._title = ""
        self._owner: Any = None
        self._arg: Any = None
        self._entry: Any = None
        self._value_server = True
        self._shape_server = False
        if not args:
            return
        self._name = str(args[0])
        if len(args) >= 2 and isinstance(args[1], str):
            self._title = args[1]
            if len(args) >= 3:
                self._owner = args[2]
            if len(args) >= 4 and not isinstance(args[3], bool):
                self._value_server = bool(args[4]) if len(args) > 4 else True
                self._shape_server = bool(args[5]) if len(args) > 5 else False
                self._attach(args[3])
            elif len(args) > 3:
                self._value_server = bool(args[3])
                if len(args) > 4:
                    self._shape_server = bool(args[4])
        elif len(args) >= 3:
            self._owner = args[1]
            other = args[2]
            self._attach(other.absArg() if hasattr(other, "absArg") else other)
        elif len(args) == 2 and not isinstance(args[1], bool):
            self._owner = args[1]
        elif len(args) == 2:
            self._value_server = bool(args[1])

    def _attach(self, target: Any) -> None:
        if hasattr(target, "absArg"):
            target = target.absArg()
        self._arg = target
        owner = self._owner
        if owner is None or target is None or not hasattr(owner, "_proxy"):
            return
        if self._entry is None:
            owner._proxy(self._name, target)
            self._entry = owner._proxies[-1]
        else:
            self._entry.target = target
            graph_changed()

    def absArg(self) -> Any:
        """``RooAbsProxy::absArg``: the argument this proxy stands for."""
        return self._arg

    def arg(self) -> Any:
        """``RooTemplateProxy::arg``: the argument this proxy stands for."""
        return self._arg

    def setArg(self, new_ref: Any) -> None:
        """Point this proxy at ``new_ref`` and tell the owner its input changed."""
        self._attach(new_ref)

    def GetName(self) -> str:
        return self._name

    def GetTitle(self) -> str:
        return self._title

    def GetValueServer(self) -> bool:
        return self._value_server

    def GetShapeServer(self) -> bool:
        return self._shape_server

    def getVal(self, nset: Any = None) -> Any:
        target = self._arg
        values = _BOUND.get()
        if target is not None and values is not None:
            name = target.GetName()
            if name in values:
                return values[name]
            if nset is None and hasattr(target, "compute"):
                return target.compute(values)
        if target is None:
            raise AttributeError(f"RooRealProxy {self._name!r} has no argument")
        return target.getVal(nset) if nset is not None else target.getVal()

    def _value(self) -> Any:
        """The argument's value at this evaluation, an array when a context binds one."""
        return self.getVal()

    def getMin(self, name: Any = None) -> Any:
        target = self._arg
        if target is None:
            raise AttributeError(f"RooRealProxy {self._name!r} has no argument")
        return target.getMin(name)

    def getMax(self, name: Any = None) -> Any:
        target = self._arg
        if target is None:
            raise AttributeError(f"RooRealProxy {self._name!r} has no argument")
        return target.getMax(name)

    def min(self, name: Any = None) -> Any:
        return self.getMin(name)

    def max(self, name: Any = None) -> Any:
        return self.getMax(name)

    def setVal(self, value: Any) -> None:
        target = self._arg
        if target is None:
            raise AttributeError(f"RooRealProxy {self._name!r} has no argument")
        target.setVal(float(value))

    def _assign(self, value: Any) -> None:
        target = self._arg
        if target is None:
            raise AttributeError(f"RooRealProxy {self._name!r} has no argument")
        if hasattr(target, "_assign"):
            target._assign(value)
        else:
            target.setVal(float(value))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        target = self.__dict__.get("_arg")
        if target is not None and hasattr(target, name):
            return getattr(target, name)
        raise AttributeError(name)

    def __float__(self) -> float:
        return float(self._value())

    def __int__(self) -> int:
        return int(float(self._value()))

    def __bool__(self) -> bool:
        return bool(self._value())

    def __neg__(self) -> Any:
        return -self._value()

    def __pos__(self) -> Any:
        return +self._value()

    def __add__(self, other: Any) -> Any:
        return self._value() + _proxy_value(other)

    def __radd__(self, other: Any) -> Any:
        return _proxy_value(other) + self._value()

    def __sub__(self, other: Any) -> Any:
        return self._value() - _proxy_value(other)

    def __rsub__(self, other: Any) -> Any:
        return _proxy_value(other) - self._value()

    def __mul__(self, other: Any) -> Any:
        return self._value() * _proxy_value(other)

    def __rmul__(self, other: Any) -> Any:
        return _proxy_value(other) * self._value()

    def __truediv__(self, other: Any) -> Any:
        return self._value() / _proxy_value(other)

    def __rtruediv__(self, other: Any) -> Any:
        return _proxy_value(other) / self._value()

    def __pow__(self, other: Any) -> Any:
        return self._value() ** _proxy_value(other)

    def __rpow__(self, other: Any) -> Any:
        return _proxy_value(other) ** self._value()

    def __eq__(self, other: object) -> Any:
        if isinstance(other, RooRealProxy):
            return self._arg is other._arg
        if isinstance(other, (int, float)):
            return self._value() == other
        return NotImplemented

    def __lt__(self, other: Any) -> Any:
        return self._value() < _proxy_value(other)

    def __le__(self, other: Any) -> Any:
        return self._value() <= _proxy_value(other)

    def __gt__(self, other: Any) -> Any:
        return self._value() > _proxy_value(other)

    def __ge__(self, other: Any) -> Any:
        return self._value() >= _proxy_value(other)

    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        target = self._arg
        return f"<RooRealProxy {self._name}={target.GetName() if target is not None else None}>"


class RooTemplateProxy(RooRealProxy):
    """``RooTemplateProxy<T>``: the proxy spelling a hand-written C++ model uses."""

    def __class_getitem__(cls, _arg: Any) -> type[RooTemplateProxy]:
        return cls


class RooCategoryProxy(RooTemplateProxy):
    """``RooCategoryProxy``: ROOT's alias for ``RooTemplateProxy<RooAbsCategory>``."""


def _proxy_value(value: Any) -> Any:
    if isinstance(value, RooRealProxy):
        return value._value()
    return value


def _observable_names(observables: Any) -> list[str]:
    """The names in ``observables``: a set of variables, one variable, or a dataset."""
    if observables is None:
        return []
    columns = getattr(observables, "get", None)
    if callable(columns) and hasattr(observables, "numEntries"):
        return [one.GetName() for one in columns()]
    return [one.GetName() for one in as_list(observables)]
