"""An HS3 document read into a workspace, as ``RooJSONFactoryWSTool::importAllNodes`` does.

Objects name each other, so each is made when it is first asked for - by the document's own order
or by another object - and whatever the workspace has by a name already is what is used.
"""

from __future__ import annotations

from typing import Any

from pyroofit.cmdargs import RooCmdArg
from pyroofit.registry import find
from pyroofit.variables import RooConstVar, RooRealVar, real_constant

from .analyses import combine_densities, import_analysis
from .datasets import combine, load
from .document import (
    HS3_VERSION,
    DependencyMissingError,
    error,
    found_internal,
    is_number,
    named,
    number,
    plain_node,
    read,
    text,
)
from .domains import DEFAULT, Domains
from .forms import expression_of
from .jsonio import JSONIO

__all__ = ["Reading"]


def _parameters(document: dict[str, Any]) -> list[dict[str, Any]]:
    """The document's variables: those of its ``default_values``."""
    point = named(document.get("parameter_points"), "default_values")
    found: list[dict[str, Any]] = [] if point is None else point["parameters"]
    return found


class Reading:
    """The half of the tool that reads."""

    _workspace: Any

    def _begin(self, document: dict[str, Any]) -> None:
        """What is looked up by name while a document is read: its functions, its densities, the
        attributes of each object and the variables' domains."""
        self._attributes_in: dict[str, Any] = found_internal(document, "attributes") or {}
        self._domains_in = Domains()
        self._by_name = {
            part: {text(one["name"]): one for one in document.get(part, [])}
            for part in ("functions", "distributions")
        }

    # -- what an importer asks for --------------------------------------------------------

    def workspace(self) -> Any:
        return self._workspace

    def import_object(self, obj: Any) -> Any:
        """``wsImport``: the object brought in without a word, and the workspace's copy."""
        self._workspace.Import(obj, RooCmdArg("RecycleConflictNodes"), RooCmdArg("Silence"))
        return self._workspace.obj(obj.GetName())

    wsImport = import_object

    def emplace(self, classname: str, name: str, *args: Any) -> Any:
        """``wsEmplace``: an object of the class made and brought in."""
        return self.import_object(find(classname)(name, name, *args))

    def variable(self, name: str, *args: Any) -> Any:
        return self.import_object(RooRealVar(name, name, *args))

    def request(self, name: str, parent: str = "", kind: str = "RooAbsReal") -> Any:
        """``request``: the object of that name - made now if it is yet to be - or an error that
        says which of ``parent``'s inputs is missing."""
        finding = {"RooRealVar": self._variable, "RooAbsPdf": self._density}.get(kind, self._real)
        found = finding(name)
        if found is None:
            raise DependencyMissingError(parent, name, kind)
        return found

    def requestArg(self, node: Any, key: str, kind: str = "RooAbsReal") -> Any:
        """The object the node names under ``key``."""
        node = plain_node(node)
        author = text(node["name"])
        if key not in node:
            error(f'no "{key}" given in "{author}"')
        return self.request(text(node[key]), author, kind)

    def requestArgList(self, node: Any, key: str, kind: str = "RooAbsReal") -> list[Any]:
        """Each object the node lists under ``key``."""
        node = plain_node(node)
        author = text(node["name"])
        if key not in node:
            error(f'no "{key}" given in "{author}"')
        return [self.request(text(one), author, kind) for one in node[key]]

    requestArgSet = requestArgList

    def _variable(self, name: str) -> Any:
        return self._workspace.var(name)

    def _density(self, name: str) -> Any:
        node = self._by_name["distributions"].get(name)
        if self._workspace.pdf(name) is None and node is not None:
            self._import_function(node)
        return self._workspace.pdf(name)

    def _real(self, name: str) -> Any:
        ws = self._workspace
        if ws.function(name) is not None:
            return ws.function(name)
        if is_number(name):
            return real_constant(float(name))
        found = self._density(name) or self._variable(name)
        if found is None and name in self._by_name["functions"]:
            self._import_function(self._by_name["functions"][name])
        return found or ws.function(name)

    # -- variables and functions ----------------------------------------------------------

    def _import_variable(self, node: dict[str, Any]) -> None:
        """A variable - or, of no domain, a constant."""
        name = text(node["name"])
        self.testValidName(name, True)  # type: ignore[attr-defined]
        if self._workspace.arg(name) is not None:
            return
        as_constants = self.config().importNoDomainParametersAsRooConstVars  # type: ignore[attr-defined]
        if as_constants and not self._domains_in.has(name):
            if "value" not in node:
                error(f"cannot instantiate RooConstVar '{name}' without \"value\"!")
            self.import_object(RooConstVar(name, name, number(node["value"])))
            return
        self._configure(self.variable(name, 1.0), node)

    def _configure(self, var: Any, node: dict[str, Any]) -> None:
        """``configureVariable``: its value, range and bins, error, and whether it is constant."""
        if "value" in node:
            var.setVal(number(node["value"]))
        self._domains_in.configure(var)
        if "nbins" in node:
            var.setBins(int(number(node["nbins"])))
        if "relErr" in node:
            var.setError(var.getVal() * number(node["relErr"]))
        if "err" in node:
            var.setError(number(node["err"]))
        var.setConstant(node.get("const") is True)

    def importFunction(self, given: Any, importAllDependants: bool = True) -> None:
        """A function or density from its node, or from the text of one; with ``False``, its
        node holds the document it is of."""
        node = read(given) if isinstance(given, str) else plain_node(given)
        if importAllDependants:
            self._import_function(node)
            return
        before = self.__dict__.copy()
        self._begin(node)
        self._import_all(node)
        self._import_function(node)
        self.__dict__.update(before)

    def _import_function(self, node: dict[str, Any]) -> None:
        name = text(node["name"])
        if "roofit_skip" in self._attributes_in.get(name, {}).get("tags", []):
            return  # made by the exporter, to say in the standard's terms what RooFit has not
        self.testValidName(name, True)  # type: ignore[attr-defined]
        if self._workspace.arg(name) is not None:
            return
        if "type" not in node:
            error(f"RooJSONFactoryWSTool() no type given for function '{name}', skipping.\n")
        kind = text(node["type"])
        importers = JSONIO.importers().get(kind, [])
        if not any(one.ask(self, node) for one in importers):
            self._import_by_factory(node, kind)
        if self._workspace.function(name) is None:
            error(f"something went wrong importing function '{name}'.")

    def _import_by_factory(self, node: dict[str, Any], kind: str) -> None:
        expression = JSONIO.importExpressions().get(kind)
        if expression is None:
            error(
                f"RooJSONFactoryWSTool() no handling for type '{kind}' implemented, skipping.\n"
                "there are several possible reasons for this:\n"
                f" 1. {kind} is a custom type that is not available in RooFit.\n"
                f" 2. {kind} is a ROOT class that nobody ever bothered to write a deserialization "
                "definition for.\n"
                " 3. something is wrong with your setup, e.g. you might have called "
                "RooFit::JSONIO::clearFactoryExpressions() and/or never successfully read a file "
                "defining these expressions with RooFit::JSONIO::loadFactoryExpressions(filename)\n"
                "either way, please make sure that:\n"
                " 3: you are reading a file with factory expressions - call "
                "RooFit::JSONIO::printFactoryExpressions() to see what is available\n"
                " 2 & 1: you might need to write a deserialization definition yourself. check "
                "https://root.cern/doc/master/group__roofit__dev__docs__hs3.html to see how to do "
                "this!\n"
            )
        self._workspace.factory(expression_of(node, expression, self))

    def _import_all(self, document: dict[str, Any]) -> None:
        """``importDependants``: every variable, function and density of the document."""
        for node in _parameters(document):
            self._import_variable(node)
        for part in ("functions", "distributions"):
            for node in document.get(part, []):
                self._import_function(node)

    # -- a whole document -----------------------------------------------------------------

    def _import_document(self, document: dict[str, Any]) -> None:
        """``importAllNodes``: the model, its parameters' values, the data and the analyses."""
        if "hs3_version" not in document.get("metadata", {}):
            error("The HS3 version is missing in the JSON!\nPlease include the HS3 version in the "
                  'metadata field, e.g.:\n    "metadata" :\n    {\n        "hs3_version" : '
                  f'"{HS3_VERSION}"\n    }}')  # fmt: skip
        self._begin(document)
        if "domains" in document:
            self._domains_in.read(document["domains"])
        self._domains_in.populate(self._workspace)
        self._import_all(document)
        self._import_points(document)
        combine_densities(document, self._workspace)
        self._import_attributes()
        self._import_data(document)

    def _import_points(self, document: dict[str, Any]) -> None:
        """Each point in parameter space as a snapshot, of the variables there are."""
        ws = self._workspace
        for point in document.get("parameter_points", []):
            name = text(point["name"])
            self.testValidName(name, True)  # type: ignore[attr-defined]
            found = []
            for node in point["parameters"]:
                var = ws.var(text(node["name"]))
                if var is not None:
                    self._configure(var, node)
                    found.append(var)
            ws.saveSnapshot(name, found)

    def _import_attributes(self) -> None:
        for name, node in self._attributes_in.items():
            arg = self._workspace.arg(name)
            if arg is not None:
                for key, value in node.get("dict", {}).items():
                    arg.setStringAttribute(key, text(value))
                for tag in node.get("tags", []):
                    arg.setAttribute(text(tag))

    def _import_data(self, document: dict[str, Any]) -> None:
        """The datasets, which the analyses need before those of one model are put together."""
        ws = self._workspace
        datasets = [load(node, ws) for node in document.get("data", [])]
        for analysis in document.get("analyses", []):
            import_analysis(document, analysis, ws, datasets)
        for data in combine(document, datasets):
            ws.Import(data)
            for var in data.get():
                if var.InheritsFrom("RooRealVar"):
                    ws.var(var.GetName()).setBinning(var.getBinning())

    # -- one object -----------------------------------------------------------------------

    def importJSONElement(self, name: str, given: str) -> None:
        """One object of that name from the text of its node alone."""
        node = read(str(given))
        if "poi" in node:
            self._import_interest(node)
            return
        node["name"] = str(name)
        if "type" not in node:
            self.importVariableElement(node)
        elif node["type"] in ("binned", "unbinned"):
            self._workspace.Import(load(node, self._workspace))
        else:
            self.importFunction(node, False)

    def _import_interest(self, node: dict[str, Any]) -> None:
        from pyroofit.roostats.modelconfig import ModelConfig

        config = ModelConfig("ModelConfig")
        config.SetWS(self._workspace)
        config.SetPdf(text(node["pdfName"]))
        config.SetParametersOfInterest(self._workspace.argSet(text(node["poi"])))
        self._workspace.Import(config)

    def importVariableElement(self, node: dict[str, Any]) -> None:
        """A variable of a value, a range - whose middle it is at - or both; one of only a value
        is constant."""
        ranged = "min" in node and "max" in node
        if "value" not in node and not ranged:
            raise ValueError("Invalid Syntax: Please provide either 'value' or 'min' and 'max' or "
                             "both")  # fmt: skip
        name = text(node["name"])
        axis: dict[str, Any] = {"name": name}
        if ranged:
            axis.update(min=node["min"], max=node["max"])
        middle = (number(node["min"]) + number(node["max"])) / 2 if ranged else 0.0
        point = {"name": name, "value": node.get("value", middle), "const": not ranged}
        self._begin({})
        self._domains_in.read([{"name": DEFAULT, "type": "product_domain", "axes": [axis]}])
        self._import_variable(point)
