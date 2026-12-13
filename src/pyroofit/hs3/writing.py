"""A workspace written as an HS3 document, as ``RooJSONFactoryWSTool::exportAllObjects`` does.

The objects nothing else in the workspace is made of come first, by name, and after each whatever
it is made of; then what is told of them, the data, the analyses and the parameters' values.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pyroofit import errors as _errors
from pyroofit.printing import g
from pyroofit.roostats.modelconfig import ModelConfig

from .analyses import export_model
from .constraints import Constraints
from .datasets import export_combined, export_data, states_of
from .document import append, internal
from .domains import Domains
from .jsonio import JSONIO
from .shapes import by_keys, is_literal
from .stepwidths import export_step_widths

__all__ = ["Writing", "models_of", "top_level"]

#: What RooFit marks its own objects with, which means nothing in a document.
OWN_ATTRIBUTES = {"SnapShot_ExtRefClone", "RooRealConstant_Factory_Object"}
OWN_STRINGS = {"factory_tag", "PROD_TERM_TYPE"}


def _named(objects: Iterable[Any]) -> list[Any]:
    """``sortByName``."""
    return sorted(objects, key=lambda one: str(one.GetName()))


def unused(ws: Any, some: Any) -> list[Any]:
    """Those of ``some`` that nothing in the workspace is made of, as the workspace has them."""
    used = {id(server) for one in ws.components() for server in one.servers()}
    return [one for one in some if id(one) not in used]


def top_level(ws: Any) -> tuple[list[Any], list[Any]]:
    """The densities and the functions that nothing in the workspace is made of, by name."""
    return _named(unused(ws, ws.allPdfs())), _named(unused(ws, ws.allFunctions()))


def models_of(ws: Any) -> list[Any]:
    """The workspace's ``ModelConfig``s."""
    return [one for one in ws.allGenericObjects() if isinstance(one, ModelConfig)]


class Writing:
    """The half of the tool that writes."""

    _workspace: Any

    # -- what an exporter asks for --------------------------------------------------------

    def queueExport(self, obj: Any) -> None:
        """An object to be written after the one being written."""
        self._queue.append(obj)

    def exportTransformed(self, original: Any, suffix: str, formula: str) -> str:
        """A function of a parameter, for a shape the standard parameterises another way: only
        the document's, so not read back. Its name."""
        name = f"{original.GetName()}{suffix}"
        node = append(self._output.setdefault("functions", []), name)
        node.update(type="generic", expression=formula.format(original.GetName()))
        self.setAttribute(name, "roofit_skip")
        return name

    def constraint_of(self, param: Any) -> Any:
        """The density that constrains the parameter, or ``None``."""
        return self._constraints.of(param)

    # -- attributes -----------------------------------------------------------------------

    def _attributes_of(self, name: str) -> dict[str, Any]:
        return internal(self._output, "attributes", str(name))

    def hasAttribute(self, obj: str, attrib: str) -> bool:
        """Whether the document says the object has the attribute."""
        return str(attrib) in self._attributes_of(obj).get("tags", [])

    def setAttribute(self, obj: str, attrib: str) -> None:
        self._attributes_of(obj).setdefault("tags", []).append(str(attrib))

    def getStringAttribute(self, obj: str, attrib: str) -> str:
        return str(self._attributes_of(obj).get("dict", {}).get(str(attrib), ""))

    def setStringAttribute(self, obj: str, attrib: str, value: str) -> None:
        self._attributes_of(obj).setdefault("dict", {})[str(attrib)] = str(value)

    def _export_attributes(self, arg: Any) -> None:
        if arg.InheritsFrom("RooConstVar"):
            return
        for key, value in sorted(arg.stringAttributes().items()):
            if key not in OWN_STRINGS:
                self.setStringAttribute(arg.GetName(), key, value)
        for tag in sorted(arg.attributes() - OWN_ATTRIBUTES):
            self.setAttribute(arg.GetName(), tag)

    # -- objects --------------------------------------------------------------------------

    def _export_all(self, objects: Iterable[Any]) -> None:
        """``exportObjects``: each, by name."""
        for one in _named(objects):
            self._export(one)

    def _export(self, obj: Any) -> None:
        """``exportObject``: one object and what it is made of - once."""
        name = obj.GetName()
        if name in self._written:
            return
        self._written.add(name)
        if obj.InheritsFrom("RooSimultaneous"):
            self._export_simultaneous(obj)
        elif obj.InheritsFrom("RooRealVar") or obj.InheritsFrom("RooConstVar"):
            self._export_variable(obj, self._variables)
        elif not obj.InheritsFrom("RooAbsCategory"):  # which come with their simultaneous density
            self._export_function(obj)

    def _export_simultaneous(self, obj: Any) -> None:
        """Each channel as a density of its own, and what makes them one beside the standard."""
        self._export_all(obj.servers())
        index = obj.indexCat()
        info = internal(self._output, "combined_distributions", obj.GetName())
        info.update(states_of(index))
        info["distributions"] = [obj.getPdf(state.first).GetName() for state in index]

    def _export_function(self, obj: Any) -> None:
        density = obj.InheritsFrom("RooAbsPdf")
        nodes = self._output.setdefault("distributions" if density else "functions", [])
        node = append(nodes, obj.GetName())
        kind = type(obj).__name__
        for exporter in JSONIO.exporters().get(kind, []):
            self._queue = []
            if exporter.ask(self, obj, node):
                auto = exporter.autoExportDependants()
                self._export_all(obj.servers() if auto else self._queue)
                return
        self._export_by_keys(obj, node, kind)

    def _export_by_keys(self, obj: Any, node: dict[str, Any], kind: str) -> None:
        keys = JSONIO.exportKeys().get(kind)
        if keys is None:
            known = sorted({*JSONIO.exporters(), *JSONIO.exportKeys()})
            raise _errors.unsupported_error(
                f"the workspace's {obj.GetName()!r} is one the HS3 tool does not know how to write "
                f"a {kind} for: register an exporter of it with RooFit::JSONIO::registerExporter; "
                f"it writes {', '.join(known)}"
            )
        by_keys(obj, node, keys.type, keys.proxies)
        for server in obj.servers():
            self._export(server)

    def _export_variable(self, var: Any, nodes: list[Any]) -> None:
        """A variable's value, and its range among the domains - or a constant's, unless its
        name is its value."""
        if var.InheritsFrom("RooConstVar"):
            if var.GetName() != g(var.getVal()):
                append(nodes, var.GetName()).update(value=float(var.getVal()), const=True)
            return
        node = append(nodes, var.GetName())
        node["value"] = float(var.getVal())
        if var.isConstant() or var.getMin() >= var.getMax():
            node["const"] = True
        self._domains_out.take(var)

    # -- a whole document -----------------------------------------------------------------

    def _export_document(self, document: dict[str, Any]) -> None:
        """``exportAllObjects``."""
        ws = self._workspace
        self._output, self._domains_out = document, Domains()
        self._written: set[str] = set()
        self._queue: list[Any] = []
        self._constraints = Constraints(ws)
        point = append(document.setdefault("parameter_points", []), "default_values")
        self._variables: list[Any] = point.setdefault("parameters", [])
        densities, functions = top_level(ws)
        self._export_all(densities)
        self._export_all(functions)
        for arg in ws.components():
            if not is_literal(arg):
                self._export_attributes(arg)
        data = _named(ws.allData())
        self._export_data(data)
        export_step_widths(document, models_of(ws), densities, data)
        self._export_snapshots(densities)
        self._domains_out.write(document.setdefault("domains", []))
        for holder, key in ((point, "parameters"), (document, "domains")):
            holder[key] = holder[key] or None  # a node nothing was put in is written as null

    def _export_data(self, data: list[Any]) -> None:
        """The datasets, channel by channel, and then the analyses of them."""
        document, ws = self._output, self._workspace
        combined, single = {}, []
        for one in data:
            parts = export_combined(document, one, ws, self._domains_out)
            if parts:
                combined[one.GetName()] = parts
            else:
                single.append(one)
        for one in data:
            export_data(document, one, self._domains_out)
        for config in models_of(self._workspace):
            export_model(document, config, combined, single)

    def _export_snapshots(self, densities: list[Any]) -> None:
        """Each snapshot but that of the values just written, of the variables of the densities."""
        for saved in self._workspace.getSnapshots():
            kept = [one for one in saved if any(pdf.dependsOn(one) for pdf in densities)]
            for one in kept:
                self.testValidName(one.GetName(), True)  # type: ignore[attr-defined]
            if saved.GetName() != "default_values":
                point = append(self._output["parameter_points"], saved.GetName())
                nodes = point.setdefault("parameters", [])
                for one in _named(kept):
                    self._export_variable(one, nodes)

