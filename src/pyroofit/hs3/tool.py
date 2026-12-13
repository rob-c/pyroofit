"""``RooJSONFactoryWSTool``: a workspace read from an HS3 document, and written as one."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pyroofit import errors as _errors
from pyroofit.cmdargs import RooCmdArg
from pyroofit.detail import JSONTree

from .datasets import plain
from .document import (
    DependencyMissingError,
    created,
    error,
    in_stream,
    is_valid_name,
    plain_node,
    read,
    sanitized,
    text,
    warning,
    written,
)
from .reading import Reading
from .shapes import references
from .stepwidths import import_step_widths
from .writing import Writing

__all__ = ["RooJSONFactoryWSTool"]


@dataclass
class Config:
    """``RooJSONFactoryWSTool::Config``: how strict every tool is."""

    #: Whether a name the standard does not allow is only warned of.
    allowExportInvalidNames: bool = True
    allowSanitizeNames: bool = True
    #: Whether a variable of no domain is read as a constant.
    importNoDomainParametersAsRooConstVars: bool = True


@dataclass
class CombinedData:
    """``RooJSONFactoryWSTool::CombinedData``: a dataset, and its channels' by their labels."""

    name: str = ""
    components: dict[str, str] = field(default_factory=dict)


class RooJSONFactoryWSTool(Reading, Writing):
    """The HS3 standard's reader and writer, over the workspace it is given."""

    Config, CombinedData = Config, CombinedData
    DependencyMissingError = DependencyMissingError
    #: The one configuration every tool has, as in ROOT.
    _config = Config()

    def __init__(self, workspace: Any) -> None:
        self._workspace = workspace

    @classmethod
    def config(cls) -> Config:
        return cls._config

    # -- a document -----------------------------------------------------------------------

    def importJSONfromString(self, source: str) -> bool:
        document = read(str(source))
        self._import_document(document)
        if len(self._workspace.getSnapshot("default_values")):
            self._workspace.loadSnapshot("default_values")
        import_step_widths(document, self._workspace)
        return True

    def importJSON(self, source: Any) -> bool:
        """The document in a file, or a stream of one."""
        given = in_stream(source)
        if given is not None:
            return self.importJSONfromString(given)
        try:
            found = Path(str(source)).read_text(encoding="utf-8")
        except OSError:
            error(f"RooJSONFactoryWSTool() invalid input file '{source}'.")
        return self.importJSONfromString(found)

    def exportJSONtoString(self) -> str:
        document = created()
        self._export_document(document)
        return written(document)

    def exportJSON(self, target: Any) -> bool:
        """The workspace's document put in a file, or a stream."""
        if hasattr(target, "write"):
            target.write(self.exportJSONtoString())
            return True
        if not Path(str(target)).parent.is_dir():
            error(f"RooJSONFactoryWSTool() invalid output file '{target}'.")
        Path(str(target)).write_text(self.exportJSONtoString(), encoding="utf-8")
        return True

    @staticmethod
    def createNewJSONTree() -> JSONTree:
        """A document of nothing but its version."""
        tree = JSONTree()
        tree.rootnode() << created()
        return tree

    # -- what an exporter or importer of one's own uses --------------------------------------

    @staticmethod
    def name(node: Any) -> str:
        return text(plain_node(node)["name"])

    @staticmethod
    def appendNamedChild(node: Any, name: str) -> Any:
        """A new object of that name at the end of the node's list."""
        if not node.is_seq():
            node.set_seq()
        made = node.append_child()
        made << {"name": str(name)}
        return made

    @staticmethod
    def findNamedChild(node: Any, name: str) -> Any:
        return next((one for one in node if one["name"].val() == str(name)), None)

    @staticmethod
    def fillSeq(node: Any, objects: Any) -> None:
        """The objects' names - a literal constant's value - as the node's list."""
        node << references(objects)

    @staticmethod
    def exportArray(size: int, contents: Any, node: Any) -> None:
        node << plain(list(contents)[: int(size)])

    isValidName = staticmethod(is_valid_name)
    error = staticmethod(error)
    warning = staticmethod(warning)

    @classmethod
    def testValidName(cls, name: str, forceError: bool) -> bool:
        """Whether the standard allows the name; a warning says so if not - or an error."""
        if is_valid_name(str(name)):
            return True
        said = (f"RooJSONFactoryWSTool() name '{name}' is not valid!\nSanitize names by setting "
                "RooJSONFactoryWSTool::config().allowSanitizeNames = true.\n")  # fmt: skip
        if forceError or not cls._config.allowExportInvalidNames:
            error(said)
        warning(said)
        return False

    @classmethod
    def sanitizeName(cls, name: str) -> str:
        return sanitized(str(name)) if cls._config.allowSanitizeNames else str(name)

    # -- a workspace made fit to write -------------------------------------------------------

    @staticmethod
    def cleanWS(ws: Any, onlyModelConfig: bool = False) -> Any:
        """A workspace of only what something is made of: the model of each ``ModelConfig``, or
        everything at the top - with the data, snapshots and the rest."""
        from pyroofit.workspace import RooWorkspace

        from .writing import models_of, unused

        made = RooWorkspace()
        tops = [one.GetPdf() for one in models_of(ws)]
        if not onlyModelConfig:
            tops = [*unused(ws, ws.allPdfs()), *unused(ws, ws.allFunctions())]
        for one in tops:
            made.Import(one, RooCmdArg("RecycleConflictNodes"))
        for one in (*ws.allData(), *ws.allGenericObjects(), *ws.allResolutionModels()):
            made.Import(one)
        for saved in ws.getSnapshots():
            made.saveSnapshot(saved.GetName(), saved, True)
        return made

    @staticmethod
    def sanitizeWS(ws: Any) -> Any:
        raise _errors.unsupported_error(
            "RooJSONFactoryWSTool::sanitizeWS renames every object of a workspace in place, which "
            "is not supported: give each object a name of letters, digits and underscores before "
            "importing it"
        )

