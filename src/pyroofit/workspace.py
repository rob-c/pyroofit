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
from .printing import RooPrintable
from .workspaceprint import is_function, print_workspace

__all__ = ["RooWorkspace"]


class RooWorkspace(RooPrintable):
    """A workspace: nodes by name, datasets, named sets, snapshots."""

    def __init__(self, name: Any = "", title: Any = "", *args: Any) -> None:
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

    def _write_into(self, directory: Any, name: str) -> int:
        """The actual file key supplies both ROOT's return count and visible metadata."""
        from .io.wworkspace import write_workspace, written_key

        writer = directory._writable()
        identity = write_workspace(writer, name, self)
        key = directory._note_key(name, self.GetTitle(), self.ClassName())
        key._key = written_key(writer, name, self.ClassName())
        if identity is not None:
            process = directory.GetFile()._note_key(*identity, "TProcessID")
            process._key = written_key(writer._file, identity[0], "TProcessID")
        return int(key.GetNbytes())

    def Write(self, name: str = "", option: int = 0, bufsize: int = 0) -> int:
        """``Write``: into whatever directory is current, through the provider that names it.

        A workspace is written by the ROOT layer, which owns the directories; this asks it for
        the current one rather than importing the layer above.
        """
        from pyroofit import hooks as plugins

        current = plugins.lookup("roofit.current_directory")
        write = getattr(current(), "WriteTObject", None) if current is not None else None
        return int(write(self, name or self.GetName())) if write is not None else 0

    # -- importing ----------------------------------------------------------------

    def Import(self, obj: Any, *args: Any, **kwargs: Any) -> bool:
        """``import``: a node and all it is made of, a dataset, or each of a collection."""
        options = commands([a for a in args if not isinstance(a, str)], kwargs)
        if hasattr(obj, "numEntries"):
            return self._import_data(obj, options)
        if isinstance(obj, (list, tuple, set)) or hasattr(obj, "_list"):
            return any([self.Import(one, *args, **kwargs) for one in as_list(obj)])  # noqa: C419
        if not hasattr(obj, "servers"):
            return self._import_generic(obj)
        return self._import_node(obj, options)

    def _import_generic(self, obj: Any) -> bool:
        """``import(TObject&)``: a copy of anything else - a ModelConfig, a histogram - by name."""
        clone = getattr(obj, "Clone", None)
        self._generic[obj.GetName()] = clone() if callable(clone) else obj
        return False

    def _import_node(self, top: Any, options: Any) -> bool:
        silent = bool(options.get("Silence", 0, False))
        suffix = options.get("RenameAllNodes")
        if suffix:
            top = self._renamed_clone(top, str(suffix), None)
        elif options.get("RecycleConflictNodes", 0, False):
            top = self._cloned(top)
        else:
            beside = options.get("RenameConflictNodes")
            conflicts = self._conflicts(top)
            if conflicts and not beside:
                return self._refuse_import(top, conflicts, silent)
            top = self._resolved(top, conflicts, options) if conflicts else self._cloned(top)
        self._take_in(top, silent)
        return False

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

    def _take_in(self, top: Any, silent: bool) -> None:
        """The nodes under ``top`` the workspace has none of by name, made its own."""
        for node in top._walk():
            if node.GetName() in self._nodes:
                continue
            node.setAttribute("SnapShot_ExtRefClone")
            self._nodes[node.GetName()] = node
            held = getattr(node, "dataHist", None)
            if callable(held) and held() is not None:  # a RooHistFunc's data: embedded here
                self._embedded.setdefault(held().GetName(), held())
            if not silent and not node.InheritsFrom("RooConstVar"):
                log(
                    self,
                    INFO,
                    "ObjectHandling",
                    f"RooWorkspace::import({self._name}) importing "
                    f"{node.ClassName()}::{node.GetName()}",
                )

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
        log(
            self,
            INFO,
            "ObjectHandling",
            f"RooWorkspace::import({self._name}) importing dataset {data.GetName()}",
        )
        new = options.get("Rename")
        if new:
            log(
                self,
                INFO,
                "ObjectHandling",
                f"RooWorkSpace::import({self._name}) changing name of "
                f"dataset from  {data.GetName()} to {new}",
            )
            data = _renamed(data, str(new))
        data = _copied_data(data)
        self._data[data.GetName()] = data
        for var in data.get():
            if var.GetName() not in self._nodes:
                owned = var.clone(var.GetName())
                owned.setAttribute("SnapShot_ExtRefClone")
                self._nodes[var.GetName()] = owned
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
        return self._kind("RooAbsPdf")

    def allFunctions(self) -> RooArgSet:
        return RooArgSet([n for n in self._nodes.values() if is_function(n)])

    def allData(self) -> list[Any]:
        return list(self._data.values())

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
        return RooArgSet(list(self._snapshots.get(str(name), [])))

    def _resolve(self, params: Any) -> list[Any]:
        if isinstance(params, str):
            return [self._nodes[n] for n in params.split(",") if n in self._nodes]
        return as_list(params)

    # -- printing -----------------------------------------------------------------

    def Print(self, option: str = "") -> None:
        """``RooWorkspace::Print``: each kind of content under its heading, sorted by name."""
        print_workspace(self, option)


def _renamed(data: Any, name: str) -> Any:
    """A copy of ``data`` called ``name``: the caller's own dataset keeps its name."""
    import copy

    made = copy.copy(data)
    made.SetName(name)
    return made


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
