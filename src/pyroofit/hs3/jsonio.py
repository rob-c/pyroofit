"""``RooFit::JSONIO``: who writes each class to an HS3 document, and who reads each type.

A package with a class of its own registers an :class:`Exporter` and an :class:`Importer` for it;
RooFit's are registered the same way when it starts, and theirs may come before or after them. A
class or a type with neither is looked for in two tables of names - the *export keys* and the
*factory expressions* - which can be added to from a file.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pyroofit import errors as _errors
from pyroofit.arg import RooAbsArg
from pyroofit.detail import JSONNode, _node_of
from pyroofit.messages import cout
from pyroofit.registry import find

from .channelwriter import write_channel
from .document import error, in_stream, read, text
from .forms import EXPRESSIONS, FORMS
from .shapes import KEYS, SHAPES

__all__ = ["JSONIO", "ExportKeys", "Exporter", "ImportExpression", "Importer"]


class Exporter:
    """``RooFit::JSONIO::Exporter``: writes the objects of one class."""

    def autoExportDependants(self) -> bool:
        """Whether the tool writes what the object is made of, after it."""
        return True

    def exportObject(self, tool: Any, func: Any, node: JSONNode) -> bool:
        raise _errors.unsupported_error(
            "the base Exporter writes nothing: a subclass says how its objects are written, as "
            "ROOT's own do"
        )

    def ask(self, tool: Any, obj: Any, node: dict[str, Any]) -> bool:
        """Whether this wrote the object; the node is left with its name alone if not."""
        name, given = node["name"], _node_of(node)
        done = bool(self.exportObject(tool, obj, given))
        node.update(given._plain())
        return done or _emptied(node, name)


class Importer:
    """``RooFit::JSONIO::Importer``: reads the objects of one type."""

    def importArg(self, tool: Any, node: JSONNode) -> bool:
        raise _errors.unsupported_error(
            "the base Importer builds nothing: a subclass says how its objects are read, as "
            "ROOT's own do"
        )

    def ask(self, tool: Any, node: dict[str, Any]) -> bool:
        """Whether this made what the node describes; a failure of its own is the tool's."""
        try:
            return self._read(tool, node)
        except Exception as problem:  # whatever an importer throws, as ROOT catches it
            if isinstance(problem, type(_errors.unsupported_error(""))):
                raise
            error(f"RooJSONFactoryWSTool() failed. The importer {self.called()} emitted and "
                  f"error: {problem}\n")  # fmt: skip

    def called(self) -> str:
        return type(self).__name__

    def _read(self, tool: Any, node: dict[str, Any]) -> bool:
        return bool(self.importArg(tool, _node_of(node)))


def _emptied(node: dict[str, Any], name: str) -> bool:
    node.clear()
    node["name"] = name
    return False


class OwnImporter(Importer):
    """An importer of RooFit's, which reads the plain document."""

    def __init__(self, kind: str, form: Callable[[Any, dict[str, Any]], None]) -> None:
        self._kind, self._form = kind, form

    def called(self) -> str:
        return f"of {self._kind}"

    def _read(self, tool: Any, node: dict[str, Any]) -> bool:
        self._form(tool, node)
        return True


class OwnExporter(Exporter):
    """An exporter of RooFit's, which fills the plain document."""

    def __init__(self, shape: Callable[[Any, Any, dict[str, Any]], Any]) -> None:
        self._shape = shape

    def ask(self, tool: Any, obj: Any, node: dict[str, Any]) -> bool:
        name = node["name"]
        return self._shape(tool, obj, node) is not False or _emptied(node, name)


class ChannelExporter(OwnExporter):
    """HistFactory's, which puts what its channel is made of in the tool's queue - and which
    leaves a density that is no channel to the next."""

    def autoExportDependants(self) -> bool:
        return False


@dataclass
class ExportKeys:
    """``ExportKeys``: a class written by its inputs - the type, and each one's key."""

    type: str = ""
    proxies: dict[str, str] = field(default_factory=dict)


@dataclass
class ImportExpression:
    """``ImportExpression``: a type made by the factory - its class, and its arguments' keys."""

    tclass: str = ""
    arguments: list[str] = field(default_factory=list)


def _own_importers() -> dict[str, list[Importer]]:
    return {kind: [OwnImporter(kind, form)] for kind, form in FORMS.items()}


def _own_exporters() -> dict[str, list[Exporter]]:
    found: dict[str, list[Exporter]] = {name: [OwnExporter(one)] for name, one in SHAPES.items()}
    for name in ("RooProdPdf", "RooRealSumPdf"):
        found.setdefault(name, []).insert(0, ChannelExporter(write_channel))
    return found


def _lines(source: Any) -> dict[str, Any]:
    """A table from a file, or a stream; none, and a word about it, for a file that is not."""
    given = in_stream(source)
    if given is None:
        try:
            given = Path(str(source)).read_text(encoding="utf-8")
        except OSError:
            sys.stderr.write(f"unable to read file '{source}'\n")
            return {}
    found: dict[str, Any] = read(given)
    return found


def _is_known(name: str) -> bool:
    """Whether there is a class of that name: RooFit's, or one derived from its own."""
    waiting: list[Any] = [RooAbsArg]
    for kind in waiting:  # which grows as it goes
        waiting += kind.__subclasses__()
    return find(name) is not None or any(kind.__name__ == name for kind in waiting)


class JSONIO:
    """The registries, and the functions of the namespace that look after them."""

    Exporter, Importer = Exporter, Importer
    ExportKeys, ImportExpression = ExportKeys, ImportExpression

    _importers: ClassVar[dict[str, list[Importer]]] = _own_importers()
    _exporters: ClassVar[dict[str, list[Exporter]]] = _own_exporters()
    _keys: ClassVar = {name: ExportKeys(kind, dict(keys)) for name, (kind, keys) in KEYS.items()}
    _expressions: ClassVar = {kind: ImportExpression(name, list(keys))
                    for kind, (name, keys) in EXPRESSIONS.items()}  # fmt: skip

    # -- exporters and importers ----------------------------------------------------------

    @classmethod
    def importers(cls) -> dict[str, list[Importer]]:
        return cls._importers

    @classmethod
    def exporters(cls) -> dict[str, list[Exporter]]:
        return cls._exporters

    @classmethod
    def registerImporter(cls, key: Any, importer: Importer, topPriority: bool = True) -> bool:
        """An importer of the type ``key``, asked before those there are or after them."""
        found = cls._importers.setdefault(str(key), [])
        found.insert(0 if topPriority else len(found), importer)
        return True

    @classmethod
    def registerExporter(cls, key: Any, exporter: Exporter, topPriority: bool = True) -> bool:
        """An exporter of the class ``key``, given by its name or as a ``TClass``."""
        name = key if isinstance(key, str) else key.GetName()
        found = cls._exporters.setdefault(name, [])
        found.insert(0 if topPriority else len(found), exporter)
        return True

    @staticmethod
    def _removed(registry: dict[str, list[Any]], needle: str) -> int:
        count = 0
        for found in registry.values():
            kept = [one for one in found if needle not in type(one).__name__]
            count += len(found) - len(kept)
            found[:] = kept
        return count

    @classmethod
    def removeImporters(cls, needle: str) -> int:
        """Those whose class's name has ``needle`` in it taken out; how many that was."""
        return cls._removed(cls._importers, str(needle))

    @classmethod
    def removeExporters(cls, needle: str) -> int:
        return cls._removed(cls._exporters, str(needle))

    @staticmethod
    def _print(registry: dict[str, list[Any]]) -> None:
        for key in sorted(registry):
            for one in registry[key]:
                cout.line(f"{key}\t{type(one).__name__}")

    @classmethod
    def printImporters(cls) -> None:
        cls._print(cls._importers)

    @classmethod
    def printExporters(cls) -> None:
        cls._print(cls._exporters)

    # -- the factory's expressions ------------------------------------------------------

    @classmethod
    def importExpressions(cls) -> dict[str, ImportExpression]:
        return cls._expressions

    @classmethod
    def loadFactoryExpressions(cls, source: Any) -> None:
        """More types from a file: of each, ``{"class": ..., "arguments": [...]}``."""
        for key, entry in _lines(source).items():
            if "class" not in entry:
                sys.stderr.write(f"error for entry '{key}': 'class' key is required!\n")
            elif not _is_known(text(entry["class"])):
                sys.stderr.write(f"unable to find class {entry['class']}, skipping.\n")
            elif "arguments" not in entry:
                sys.stderr.write(f"class {entry['class']} seems to have no arguments attached, "
                                 "skipping\n")  # fmt: skip
            else:
                keys = [text(one) for one in entry["arguments"]]
                cls._expressions[key] = ImportExpression(text(entry["class"]), keys)

    @classmethod
    def clearFactoryExpressions(cls) -> None:
        cls._expressions.clear()

    @classmethod
    def printFactoryExpressions(cls) -> None:
        for key in sorted(cls._expressions):
            entry = cls._expressions[key]
            cout.line(" ".join([key, entry.tclass, *entry.arguments]))

    # -- the export keys ----------------------------------------------------------------

    @classmethod
    def exportKeys(cls) -> dict[str, ExportKeys]:
        return cls._keys

    @classmethod
    def loadExportKeys(cls, source: Any) -> None:
        """More classes from a file: of each, ``{"type": ..., "proxies": {...}}``."""
        for name, entry in _lines(source).items():
            if not _is_known(name):
                sys.stderr.write(f"unable to find class {name}, skipping.\n")
            elif "type" not in entry:
                sys.stderr.write(f"class {name}has not type key set, skipping\n")
            elif "proxies" not in entry:
                sys.stderr.write(f"class {name}has no proxies identified, skipping\n")
            else:
                proxies = {key: text(one) for key, one in entry["proxies"].items()}
                cls._keys[name] = ExportKeys(text(entry["type"]), proxies)

    @classmethod
    def clearExportKeys(cls) -> None:
        cls._keys.clear()

    @classmethod
    def printExportKeys(cls) -> None:
        for name in sorted(cls._keys):
            entry = cls._keys[name]
            pairs = [f"{key}={entry.proxies[key]}" for key in sorted(entry.proxies)]
            cout.line(" ".join([f"{name}: {entry.type}", *pairs]))

