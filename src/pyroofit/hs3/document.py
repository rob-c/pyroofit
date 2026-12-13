"""An HS3 document as plain dictionaries and lists: read, looked into, and written as ROOT does.

ROOT's tool builds its document as a tree of JSON nodes and lets nlohmann's library write it:
on one line, each object's keys sorted, a ``double`` always with a fraction or an exponent.
Names in a document refer to its own objects, so what is a valid one is ROOT's rule too.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, NoReturn

from pyroofit import errors as _errors
from pyroofit import hooks
from pyroofit.messages import ERROR, WARNING, log

__all__ = ["DependencyMissingError", "error", "number", "read", "text", "warning", "written"]

#: The version of the HS3 standard ROOT 6.40 writes.
HS3_VERSION = "0.2"


class DependencyMissingError(Exception):
    """An object the document names that neither it nor the workspace has."""

    def __init__(self, parent: str = "", child: str = "", classname: str = "") -> None:
        self._parent, self._child, self._class = str(parent), str(child), str(classname)
        super().__init__(f"object '{parent}' is missing dependency '{child}' of type '{classname}'")

    def parent(self) -> str:
        return self._parent

    def child(self) -> str:
        return self._child

    def classname(self) -> str:
        return self._class

    def what(self) -> str:
        return str(self)


def error(message: str) -> NoReturn:
    """``RooJSONFactoryWSTool::error``: said as an error, and thrown as one."""
    log(None, ERROR, "IO", message)
    raise _errors.cpp_runtime_error(message)


def warning(message: str) -> None:
    log(None, WARNING, "IO", message)


def read(source: str) -> Any:
    """The document in ``source``, the keys of each object in the order ROOT keeps: sorted."""
    try:
        return json.loads(source, object_pairs_hook=lambda pairs: dict(sorted(pairs)))
    except json.JSONDecodeError as problem:
        error(f"the text is not a JSON document: {problem}")


def in_stream(source: Any) -> str | None:
    """What a stream - Python's, or a host's of C++ - has left to read, or ``None`` if ``source``
    is none, but the name of a file."""
    for name in ("read", "rest", "str"):
        if callable(getattr(source, name, None)):
            return str(getattr(source, name)())
    return None


def plain_node(node: Any) -> Any:
    """A node as dictionaries and lists, where it is the tree's own kind: what an importer or
    an exporter of the user's is given."""
    return node._plain() if hasattr(node, "_plain") else node


def text(value: Any) -> str:
    """``JSONNode::val``: a string as it is, anything else as the document spells it."""
    return value if isinstance(value, str) else written(value)


def number(value: Any) -> float:
    """``val_double``: a number, or a string that is one."""
    return float(value)


def is_number(name: str) -> bool:
    """Whether the whole of ``name`` reads as a number, so stands for a constant."""
    return re.fullmatch(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", name) is not None


def written(value: Any) -> str:
    """``value`` as nlohmann's ``dump()`` writes it."""
    if isinstance(value, dict):
        inside = (f"{written(str(key))}:{written(value[key])}" for key in sorted(value))
        return "{" + ",".join(inside) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(written(one) for one in value) + "]"
    if isinstance(value, float):
        return _double(value)
    return json.dumps(value, ensure_ascii=False)


def _double(value: float) -> str:
    """The shortest digits that read back the same, with an exponent from 1e15 on - Python
    waits for 1e16 - and ``null`` for what is not finite."""
    if not math.isfinite(value):
        return "null"
    if 1e15 <= abs(value) < 1e16:
        digits = str(int(value)).lstrip("-")
        rest = digits[1:].rstrip("0")
        return f"{'-' if value < 0 else ''}{digits[0]}{'.' if rest else ''}{rest}e+15"
    return repr(value)


def created() -> dict[str, Any]:
    """``createNewJSONTree``: a document of nothing but its version, and the ROOT it is like."""
    metadata: dict[str, Any] = {"hs3_version": HS3_VERSION}
    release = hooks.lookup("root.release")
    if release is not None:
        metadata["packages"] = [{"name": "ROOT", "version": str(release())}]
    return {"metadata": metadata}


# -- named children and names ----------------------------------------------------------


def named(children: Any, name: str) -> Any:
    """``findNamedChild``: the first object of the list whose ``name`` is this, or ``None``."""
    return next((one for one in children or [] if text(one["name"]) == name), None)


def append(children: list[Any], name: str) -> dict[str, Any]:
    """``appendNamedChild``: a new object of that name at the end of the list."""
    made = {"name": name}
    children.append(made)
    return made


def internal(document: dict[str, Any], *keys: str) -> dict[str, Any]:
    """``getRooFitInternal``: what ROOT keeps for itself beside the standard, made if missing."""
    found = document
    for key in ("misc", "ROOT_internal", *keys):
        found = found.setdefault(key, {})
    return found


def found_internal(document: dict[str, Any], *keys: str) -> Any:
    """:func:`internal`, or ``None`` where there is none."""
    found: Any = document
    for key in ("misc", "ROOT_internal", *keys):
        found = found.get(key) if isinstance(found, dict) else None
    return found


def is_valid_name(name: str) -> bool:
    """A letter or an underscore, and then letters, digits and underscores."""
    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is not None


def valid_channel(name: str) -> str:
    """``makeValidNameOrError``: a state's label with every character a name cannot have an
    underscore - but for the first, which would be another name altogether."""
    if not name[:1].isalpha():
        error(f"refusing to change first character of string '{name}' to make a valid name!")
    made = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if made != name:
        warning(f"RooFitHS3: changed '{name}' to '{made}' to become a valid name")
    return made


def sanitized(name: str) -> str:
    """``sanitizeName``: a name the standard allows, its symbols spelt out."""
    spelt = {"[": "_", "|": "_", ",": "_", "(": "_", "]": "", ")": "", ".": "_dot_", "@": "at",
             "-": "minus", "/": "_div_"}  # fmt: skip
    return "".join(spelt.get(one, one) for one in name)
