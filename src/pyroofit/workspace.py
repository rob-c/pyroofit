"""``RooWorkspace``: a named collection of a model's pieces, its datasets, and the factory.

``w.Import(model)`` takes in the model and every node it is made of, each
once by name - saying so for each, as RooFit does - and ``w["x"]``,
``w.pdf("model")``, ``w.var("x")``, ``w.data("d")`` hand them back.
``w.factory("Gaussian::g(x[-10,10],m[0],s[1])")`` builds pieces from
RooFit's factory language (:mod:`.factory`) and imports them.

The workspace holds clones, as ROOT's does: a variable changed outside
after the import is not changed inside - rf510 fixes a fraction of its model
after importing it, and fits the workspace's copy free. A node the
workspace already has by name is not copied again: the clone uses it.
"""

from __future__ import annotations

from typing import Any

from .cmdargs import commands
from .collections import RooArgSet, as_list
from .messages import ERROR, INFO, log
from .persisting import Written
from .printing import RooPrintable
from .workspaceprint import is_function, print_workspace

__all__ = ["RooWorkspace"]


class RooWorkspace(RooPrintable, Written):
    """A workspace: nodes by name, datasets, named sets, snapshots."""

    def __init__(self, name: Any = "", title: Any = "", *args: Any) -> None:
        if isinstance(name, RooWorkspace):
            from copy import deepcopy

            self.__dict__ = deepcopy(name.__dict__, {id(name): self})
            self._adopt_workspace()
            return
        self._name = str(name)
        self._title = str(title) if isinstance(title, str) and title else str(name)
        self._nodes: dict[str, Any] = {}
        self._data: dict[str, Any] = {}
        self._sets: dict[str, RooArgSet] = {}
        self._snapshots: dict[str, list[Any]] = {}
        self._generic: dict[str, Any] = {}
        #: The datasets the workspace's nodes hold - a ``RooHistFunc``'s - read from a file.
        self._embedded: dict[str, Any] = {}
        #: The factory's ``$Typedef`` names for classes.
        self._aliases: dict[str, str] = {}

    # -- TObject ------------------------------------------------------------------

    def GetName(self) -> str:
        return self._name

    def GetTitle(self) -> str:
        return self._title

    def ClassName(self) -> str:
        return "RooWorkspace"

    def SetName(self, name: str) -> None:
        self._name = str(name)

    def SetTitle(self, title: str) -> None:
        self._title = str(title)

    def _adopt_workspace(self) -> None:
        """Point every node and generic object of this copy back at this workspace."""
        for node in self._nodes.values():
            if hasattr(node, "setWorkspace"):
                node.setWorkspace(self)
        for obj in self._generic.values():
            replace = getattr(obj, "ReplaceWS", None)
            if callable(replace):
                replace(self)

    def useFindsWithHashLookup(self, flag: bool) -> None:
        """Toggle ROOT's lookup strategy; this engine's dictionaries always look up by name."""
        self._hash_lookup = bool(flag)

    def writeToFile(self, fileName: str, recreate: bool = True) -> bool:
        """Save native ROOT records without relying on a ROOT runtime installation."""
        from pyroofit import errors as _errors

        from .io.wworkspace import output, workspace, write_workspace

        workspace(self, 0)  # Refuse unsupported payloads before truncating an existing file.
        try:
            with output(fileName, recreate) as target:
                write_workspace(target, self.GetName(), self)
        except (OSError, _errors.format_error_type()):
            return False
        return True

    # -- importing ----------------------------------------------------------------

    def Import(self, obj: Any, *args: Any, **kwargs: Any) -> bool:
        """``import``: a node and all it is made of, a dataset, or each of a collection."""
        if isinstance(obj, str):
            return self._import_file(obj, args, kwargs)
        options = commands([a for a in args if not isinstance(a, str)], kwargs)
        if hasattr(obj, "numEntries"):
            return self._import_data(obj, options)
        if isinstance(obj, (list, tuple, set)) or hasattr(obj, "_list"):
            return any([self.Import(one, *args, **kwargs) for one in as_list(obj)])  # noqa: C419
        if not hasattr(obj, "servers"):
            return self._import_generic(obj)
        return self._import_node(obj, options)

    def _import_file(self, spec: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """``import("filename:wsname:objname")``, each object from a workspace in a file."""
        from . import errors as _errors

        tokens = spec.split(":")
        if len(tokens) != 3:
            lines = "".join(f"\n\t{token}" for token in tokens)
            log(self, ERROR, "InputArguments",
                f"RooWorkspace({self.GetName()}) ERROR in file specification, expecting "
                f"'filename:wsname:objname', but '{spec}' given.\n"
                f"Tokens read are:{lines}")  # fmt: skip
            return True
        filename, wsname, objname = tokens
        try:
            from pyrootfile.container import open_file
        except ImportError:
            raise _errors.unsupported_error(
                "Importing from a ROOT file needs pyrootfile; install the 'root' extra of pyroofit."
            ) from None
        try:
            handle = open_file(filename)
        except OSError:
            log(self, ERROR, "InputArguments",
                f"RooWorkspace({self.GetName()}) ERROR opening file {filename}")  # fmt: skip
            return False
        with handle:
            try:
                key = handle.key(wsname)
            except KeyError:
                key = None
            if key is None or key.classname != "RooWorkspace":
                log(self, ERROR, "InputArguments",
                    f"RooWorkspace({self.GetName()}) ERROR: No object named {wsname} in file "
                    f"{filename} or object is not a RooWorkspace")  # fmt: skip
                return False
            from .io.workspace import read_workspace

            source = read_workspace(key.buffer(handle._source), handle.streamers())
        warg = source.arg(objname)
        if warg is not None:
            return self.Import(warg, *args, **kwargs)
        wdata = source.data(objname)
        if wdata is not None:
            return self.Import(wdata, *args, **kwargs)
        log(self, ERROR, "InputArguments",
            f"RooWorkspace({self.GetName()}) ERROR: No RooAbsArg or RooAbsData object named "
            f"{objname} in workspace {wsname} in file {filename}")  # fmt: skip
        return True

    def _import_generic(self, obj: Any) -> bool:
        """``import(TObject&)``: a copy of anything else - a ModelConfig, a histogram - by name."""
        clone = getattr(obj, "Clone", None)
        made = clone() if callable(clone) else obj
        self._generic[obj.GetName()] = made
        return False

    def _import_node(self, top: Any, options: Any) -> bool:
        silent = bool(options.get("Silence", 0, False))
        suffix = options.get("RenameAllNodes")
        order: list[str] = []
        if suffix:
            top = self._renamed_clone(top, str(suffix), None)
        elif options.get("RecycleConflictNodes", 0, False):
            incoming = list(top._walk())
            order = self._recycling(top, silent)
            top = self._cloned(top)
            self._take_dropped(incoming, {one.GetName() for one in top._walk()}, silent)
        else:
            beside = options.get("RenameConflictNodes")
            conflicts = self._conflicts(top)
            if conflicts and not beside:
                return self._refuse_import(top, conflicts, silent)
            top = self._resolved(top, conflicts, options) if conflicts else self._cloned(top)
        mapping = self._variable_mapping(top, options)
        if mapping:
            self._rename_variables(top, mapping)
        self._take_in(top, silent, order)
        return False

    @staticmethod
    def _variable_mapping(top: Any, options: Any) -> dict[str, str]:
        """``RenameVariable`` and ``RenameAllVariables``: imported variables' new names."""
        found: dict[str, str] = {}
        single = options.args("RenameVar") or options.args("RenameVariable")
        if single:
            found[str(single[0])] = str(single[1])
        suffix = options.get("RenameAllVariables")
        except_names: Any = options.args("RenameAllVariables")[1:] or ()
        if "RenameAllVariablesExcept" in options:
            suffix = options.get("RenameAllVariablesExcept")
            except_names = options.args("RenameAllVariablesExcept")[1:]
        if suffix:
            excluded: set[str] = set()
            for item in except_names:
                if isinstance(item, str):
                    excluded.update(part for part in item.replace(",", " ").split() if part)
                else:
                    excluded.update(one.GetName() for one in as_list(item))
            for node in top._walk():
                if node.isFundamental() and node.GetName() not in excluded:
                    found.setdefault(node.GetName(), f"{node.GetName()}_{suffix}")
        return found

    @staticmethod
    def _rename_variables(top: Any, mapping: dict[str, str]) -> None:
        """Give the imported fundamental nodes the names the variable map chose."""
        for node in top._walk():
            new = mapping.get(node.GetName())
            if new is None:
                continue
            old = node.GetName()
            if not node.getStringAttribute("origName"):
                node.setStringAttribute("origName", old)
            node.setAttribute(f"ORIGNAME:{old}")
            node.SetName(new)

    def _conflicts(self, top: Any) -> list[str]:
        """The nodes under ``top`` - it, if it is a variable, and else those made of others -
        whose names the workspace has given to nodes that are not these."""
        mine = [top] if top.isFundamental() else [one for one in top._walk() if one.isDerived()]
        return [
            one.GetName()
            for one in mine
            if self._nodes.get(one.GetName(), one) is not one
            or (one is top and one.GetName() in self._nodes)
        ]

    def _refuse_import(self, top: Any, conflicts: list[str], silent: bool) -> bool:
        """ROOT's reason why ``top`` cannot come in beside what is here already."""
        found = self._nodes.get(top.GetName())
        where = f"RooWorkSpace::import({self._name})"
        unsettled = "already in the workspace and no conflict resolution protocol specified"
        if found is top:
            if not silent:
                log(self, INFO, "ObjectHandling",
                    f"{where} Object {top.GetName()} is already in workspace!")  # fmt: skip
        elif found is not None:
            log(self, ERROR, "ObjectHandling", f"{where} ERROR importing object named "
                f"{top.GetName()}: another instance with same name {unsettled}")  # fmt: skip
        else:
            log(self, ERROR, "ObjectHandling", f"{where} ERROR object named {top.GetName()}: "
                f"component(s) ({','.join(conflicts)}) {unsettled}")  # fmt: skip
        return True

    def _resolved(self, top: Any, conflicts: list[str], options: Any) -> Any:
        """``RenameConflictNodes(suffix[, true])``: ``top`` copied, with its clashing nodes given
        the suffix - or those in the workspace given it, and ``top`` as it is."""
        suffix = str(options.get("RenameConflictNodes"))
        if not options.get("RenameConflictNodes", 1, False):
            return self._renamed_clone(top, suffix, conflicts)
        self.step_aside(conflicts, suffix)
        return self._cloned(top)

    def _renamed_clone(self, top: Any, suffix: str, only: list[str] | None) -> Any:
        from .editing import rename_all

        top = self._cloned(top, only)
        rename_all(top, suffix, self._nodes, only, self._name)
        return top

    def _take_in(self, top: Any, silent: bool, order: list[str]) -> None:
        """The nodes under ``top`` the workspace has none of by name, made its own: in the order
        of the names given, or as a walk meets them."""
        walked = list(top._walk())
        made = {node.GetName(): node for node in reversed(walked)}
        for node in [made[name] for name in order if name in made] if order else walked:
            if node.GetName() not in self._nodes:
                self._keep(node, silent)

    def _keep(self, node: Any, silent: bool) -> None:
        """One node of an imported model, the workspace's from now on."""
        node.setAttribute("SnapShot_ExtRefClone")
        if hasattr(node, "setWorkspace"):
            node.setWorkspace(self)
        self._nodes[node.GetName()] = node
        if hasattr(node, "formula"):
            _named_originals(node.actual)
        for basis in getattr(node, "_basis_list", ()):
            _named_originals(basis.actual)
        if hasattr(node, "use_data"):
            self._embed(node)
        if not silent:
            self._say_import(f"importing {_class_and_name(node)}")

    def _embed(self, node: Any) -> None:
        """``importWorkspaceHook``: the histogram a ``RooHistFunc`` reads its values from, kept
        beside the model - the one there is, if it is the same, and under the name of both if
        another has its name. ROOT says so even of an import it was asked to be silent of."""
        data = node.dataHist()
        name = data.GetName()
        there = self._embedded.get(name)
        if there is not None and _same_contents(there, data):
            node.use_data(there)
            return
        self._say_import(f"importing dataset {name}")
        if there is not None:
            beside = f"{name}_{node.GetName()}"
            log(self, INFO, "ObjectHandling", f"RooWorkSpace::import({self._name}) changing name "
                f"of dataset from  {name} to {beside}")  # fmt: skip
            data = _renamed(data, beside)
            node.use_data(data)
        self._embedded[data.GetName()] = data

    def _take_dropped(self, incoming: list[Any], kept_names: set[str], silent: bool) -> None:
        """Import nodes new below a recycled conflict that the clone no longer reaches."""
        import copy

        maps = {id(node): self._nodes[node.GetName()] for node in incoming
                if node.GetName() in self._nodes}  # fmt: skip
        for node in incoming:
            name = node.GetName()
            if name in self._nodes or name in kept_names:
                continue
            self._take_in(copy.deepcopy(node, maps), silent, [])

    def _recycling(self, top: Any, silent: bool) -> list[str]:
        """The nodes of an import that uses the workspace's own where it has them, in ROOT's
        order, and each of those named as the copy of it that is used instead."""
        order = _popped(top)
        for name in order:
            if name in self._nodes and not silent:
                self._say_import(f"using existing copy of {_class_and_name(self._nodes[name])} "
                                 f"for import of {_class_and_name(top)}")  # fmt: skip
        return order

    def _say_import(self, text: str) -> None:
        log(self, INFO, "ObjectHandling", f"RooWorkspace::import({self._name}) {text}")

    def _cloned(self, top: Any, fresh: Any = ()) -> Any:
        """``top`` and what it is made of, copied - but for the nodes the workspace has by name
        already, which the copy uses. Those about to be renamed are copied even so: the ones
        named in ``fresh``, or for ``None`` all but the variables."""
        import copy

        kept = {
            id(node): self._nodes[node.GetName()]
            for node in top._walk()
            if node.GetName() in self._nodes
            and (node.isFundamental() or (fresh is not None and node.GetName() not in fresh))
        }
        for node in top._walk():  # a histogram's variables are its own, and so are their bins
            if hasattr(node, "use_data"):
                data = node.dataHist()
                kept.setdefault(id(data), _copied_data(data))
        _one_of_each_name(top, kept)
        return copy.deepcopy(top, kept)

    def step_aside(self, names: list[str], suffix: str) -> None:
        """``RenameConflictNodes(suffix, true)``: the workspace's own nodes of these names renamed
        ``<name>_<suffix>`` - and numbered, if that is taken too - so others can have the names."""
        for name in names:
            if name not in self._nodes:
                continue
            taken, number = f"{name}_{suffix}", 0
            while taken in self._nodes:
                number += 1
                taken = f"{name}_{suffix}_{number}"
            node = self._nodes[name]
            node.SetTitle(f"{node.GetTitle()} ({suffix}{f' {number}' if number else ''})")
            if not node.getStringAttribute("origName"):
                node.setStringAttribute("origName", name)
            node.SetName(taken)
            self._nodes = {one.GetName(): one for one in self._nodes.values()}

    def _import_data(self, data: Any, options: Any) -> bool:
        """A copy of ``data``, kept by its name or the one given it, and the variables it has
        that the workspace has not - which are imported in their own right, so said even when
        the data's own import is silent."""
        silent = bool(options.get("Silence", 0, False))
        new = str(options.get("Rename") or "")
        if not silent:
            self._say_import(f"importing dataset {data.GetName()}")
        kept = new or data.GetName()
        if kept in self._data:
            log(self, ERROR, "ObjectHandling", f"RooWorkspace::import({self._name}) ERROR dataset "
                f"with name {kept} already exists in workspace, import aborted")  # fmt: skip
            return True
        if new:
            if not silent:
                log(self, INFO, "ObjectHandling", f"RooWorkSpace::import({self._name}) changing "
                    f"name of dataset from  {data.GetName()} to {new}")  # fmt: skip
            data = _renamed(data, new)
        data = _copied_data(data)
        self._data[data.GetName()] = data
        for var in data.get():
            self._take_in(var.clone(var.GetName()), False, [])
        return False

    # -- the factory --------------------------------------------------------------

    def factory(self, spec: str) -> Any:
        from .factory import Factory

        return Factory(self).build(str(spec))

    # -- getting ------------------------------------------------------------------

    def arg(self, name: str) -> Any:
        return self._nodes.get(str(name))

    def _of_class(self, name: str, kind: str) -> Any:
        """``dynamic_cast``: the node called ``name`` if it is of ``kind``, and else nothing."""
        found = self.arg(name)
        return found if found is not None and found.InheritsFrom(kind) else None

    def var(self, name: str) -> Any:
        return self._of_class(name, "RooRealVar")

    def function(self, name: str) -> Any:
        return self._of_class(name, "RooAbsReal")

    def pdf(self, name: str) -> Any:
        return self._of_class(name, "RooAbsPdf")

    def cat(self, name: str) -> Any:
        return self._of_class(name, "RooCategory")

    def catfunc(self, name: str) -> Any:
        return self._of_class(name, "RooAbsCategory")

    def data(self, name: str) -> Any:
        return self._data.get(str(name))

    def embeddedData(self, name: str) -> Any:
        return self._embedded.get(str(name))

    def obj(self, name: str) -> Any:
        return (
            self._nodes.get(str(name)) or self._data.get(str(name)) or self._generic.get(str(name))
        )

    genobj = obj

    def __getitem__(self, name: str) -> Any:
        found = self.obj(name)
        if found is None:
            raise KeyError(f"workspace {self._name} has no object called {name!r}")
        return found

    def _kind(self, cls: str) -> RooArgSet:
        return RooArgSet([n for n in self._nodes.values() if n.InheritsFrom(cls)])

    def allVars(self) -> RooArgSet:
        return self._kind("RooRealVar")

    def allCats(self) -> RooArgSet:
        return self._kind("RooCategory")

    def allPdfs(self) -> RooArgSet:
        """Every density but the resolution models, which have a list of their own."""
        return RooArgSet([one for one in self._kind("RooAbsPdf")
                          if not one.InheritsFrom("RooResolutionModel")])  # fmt: skip

    def allResolutionModels(self) -> RooArgSet:
        """Those as they were made, and not what a decay convolved with a basis of its own."""
        return RooArgSet([one for one in self._kind("RooResolutionModel") if one._basis is None])

    def allFunctions(self) -> RooArgSet:
        return RooArgSet([n for n in self._nodes.values() if is_function(n)])

    def allData(self) -> list[Any]:
        return list(self._data.values())

    def allEmbeddedData(self) -> list[Any]:
        return list(self._embedded.values())

    def allGenericObjects(self) -> list[Any]:
        """What was imported that is neither a node nor data: a ``ModelConfig``, a histogram."""
        return list(self._generic.values())

    def components(self) -> RooArgSet:
        return RooArgSet(list(self._nodes.values()))

    # -- named sets and snapshots -------------------------------------------------

    def defineSet(self, name: str, content: Any, importMissing: bool = False) -> bool:
        """A named set of the workspace's nodes - those named in ``content`` - importing any it
        lacks when ``importMissing`` says to."""
        if not isinstance(content, str) and importMissing:
            for one in as_list(content):
                if one.GetName() not in self._nodes:
                    self.Import(one)
        items = (
            [self._nodes.get(n) for n in str(content).split(",")]
            if isinstance(content, str)
            else ([self._nodes.get(one.GetName(), one) for one in as_list(content)])
        )
        self._sets[str(name)] = RooArgSet([one for one in items if one is not None])
        return False

    def removeSet(self, name: str) -> bool:
        """Forget the named set ``name``; ``True``, and an error said, if there was none."""
        if self._sets.pop(str(name), None) is not None:
            return False
        log(self, ERROR, "InputArguments", f"RooWorkspace::removeSet({self._name}) ERROR a set "
            f"with name {name} does not exist")  # fmt: skip
        return True

    def argSet(self, names: str) -> RooArgSet:
        """The workspace's nodes named in the comma-separated ``names``."""
        return RooArgSet([self._nodes[n] for n in str(names).split(",") if n in self._nodes])

    def extendSet(self, name: str, names: str) -> bool:
        found = self._sets.setdefault(str(name), RooArgSet())
        for one in str(names).split(","):
            if one in self._nodes:
                found.add(self._nodes[one])
        return False

    def set(self, name: str) -> Any:
        return self._sets.get(str(name))

    def saveSnapshot(self, name: str, params: Any, importValues: bool = False) -> bool:
        """Copies of the parameters - value, error and whether constant - in the workspace's
        order of its nodes.

        The copies are of the workspace's own nodes; with ``importValues`` they
        then take the values of the ``params`` given, as ROOT's ``assign``
        does - how ``rf510_wsnamedsets.C`` saves the fit of the model it
        imported, whose own parameters the workspace holds copies of.
        """
        given = {one.GetName(): one for one in self._resolve(params)}
        chosen = [one for key, one in self._nodes.items() if key in given]
        copies = [_snapshot_clone(one) for one in chosen]
        for copy in copies if importValues else ():
            theirs = given[copy.GetName()]
            copy.copy_value_from(theirs)
            copy.setConstant(theirs.isConstant())
        if str(name) in self._snapshots:
            log(self, INFO, "ObjectHandling", f"RooWorkspace::saveSnapshot({self.GetName()}) "
                f"replacing previous snapshot with name {name}")  # fmt: skip
            del self._snapshots[str(name)]
        self._snapshots[str(name)] = copies
        return True

    def loadSnapshot(self, name: str) -> bool:
        for saved in self._snapshots.get(str(name), []):
            node = self._nodes[saved.GetName()]
            node.copy_value_from(saved)
            node.setConstant(saved.isConstant())
        return str(name) in self._snapshots

    def getSnapshot(self, name: str) -> Any:
        return RooArgSet(list(self._snapshots.get(str(name), [])), str(name))

    def getSnapshots(self) -> list[RooArgSet]:
        """Every snapshot, as a set of its name."""
        return [RooArgSet(list(saved), name) for name, saved in self._snapshots.items()]

    def _resolve(self, params: Any) -> list[Any]:
        if isinstance(params, str):
            return [self._nodes[n] for n in params.split(",") if n in self._nodes]
        return as_list(params)

    # -- printing -----------------------------------------------------------------

    def Print(self, option: str = "") -> None:
        """``RooWorkspace::Print``: each kind of content under its heading, sorted by name."""
        print_workspace(self, option)


def _class_and_name(node: Any) -> str:
    return f"{node.ClassName()}::{node.GetName()}"


def _popped(top: Any) -> list[str]:
    """The names under ``top`` in the order ``import`` with ``RecycleConflictNodes`` takes them.

    ROOT walks this import with a stack of its own, which counts a name as met when it is put
    on the stack and not when it is taken off: a node two others share comes where the one
    nearer the top has it, not where a depth-first walk first reaches it.
    """
    met, stack, found = {top.GetName()}, [top], []
    while stack:
        node = stack.pop()
        found.append(node.GetName())
        for server in reversed(node.servers()):
            if server.GetName() not in met:
                met.add(server.GetName())
                stack.append(server)
    return found


def _renamed(data: Any, name: str) -> Any:
    """A copy of ``data`` called ``name``: the caller's own dataset keeps its name."""
    import copy

    made = copy.copy(data)
    made.SetName(name)
    return made


def _one_of_each_name(top: Any, copies: dict[int, Any]) -> None:
    """The copies of nodes that share a name made one, as a deep clone finds each node it has by
    name: channels made apart each with a parameter of their own called ``alpha`` share it once
    they are in a workspace."""
    import copy

    walked = list(top._walk())
    first: dict[str, Any] = {}
    for node in walked:
        first.setdefault(node.GetName(), node)
    others = [node for node in walked if first[node.GetName()] is not node]
    shared = {node.GetName() for node in others if id(node) not in copies}
    settled: set[str] = set()

    def settle(name: str) -> None:  # what a node is made of before the node itself
        if name in settled:
            return
        settled.add(name)
        for server in first[name].servers():
            settle(server.GetName())
        if name in shared:
            made = copy.deepcopy(first[name], copies)
            copies.update({id(node): made for node in others if node.GetName() == name})

    if shared:
        settle(top.GetName())


def _same_contents(one: Any, other: Any) -> bool:
    """``RooHistFunc::areIdentical``: the same bins of the same variables, to 1e-8."""
    return (
        [v.GetName() for v in one.get()] == [v.GetName() for v in other.get()]
        and one.numEntries() == other.numEntries()
        and bool((abs(one.weights() - other.weights()) <= 1e-8).all())
    )


def _copied_data(data: Any) -> Any:
    """Workspace imports own their rows and cloned observables, as RooAbsData::Clone does."""
    import copy

    return copy.deepcopy(data)


def _snapshot_clone(node: Any) -> Any:
    made = node.clone(node.GetName())
    made.setAttribute("SnapShot_ExtRefClone")
    return made


#: ``w->import(...)``: C++ spells ``Import`` as ROOT does; Python cannot name a method ``import``.
setattr(RooWorkspace, "import", RooWorkspace.Import)


def _named_originals(variables: Any) -> None:
    """``RooFormula::changeDependents``: what a formula's variables are replaced with, when it is
    copied, remember by what name it knew them."""
    for one in variables:
        one.setStringAttribute("origName", one.getStringAttribute("origName") or one.GetName())
