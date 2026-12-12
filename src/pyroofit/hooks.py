"""Host extension hooks for plugins, stdio, plotting graphs, file writing, and modules."""

from __future__ import annotations

import importlib
from typing import Any

from pyhist.display import Displayed

from . import errors as _errors

__all__ = [
    "WBuffer",
    "create_file",
    "graph_base",
    "info_entry",
    "load_module",
    "lookup",
    "numbers",
    "object_payload",
    "require",
    "stdio_active",
    "stdio_cwrite",
    "stdio_printf",
    "update_file",
    "use_graph_cls",
    "use_module_loader",
    "use_numbers",
    "use_plugin_hooks",
    "use_stdio",
    "use_writer_hooks",
]

_LOOKUP: Any = None
_REQUIRE: Any = None
_STDIO: Any = None
_GRAPH_CLS: Any = None
_MODULE_LOADER: Any = None
_NUMBERS: Any = list
_WRITER_HOOKS: dict[str, Any] = {}

_LOCAL_PROVIDERS: dict[str, Any] = {}


def _default_provider(point: str) -> Any:
    if point in _LOCAL_PROVIDERS:
        return _LOCAL_PROVIDERS[point]
    if point == "workspace.maker":
        from .roostats.workspaceio import make_model_config

        _LOCAL_PROVIDERS[point] = make_model_config
        return make_model_config
    return None


def use_plugin_hooks(lookup_fn: Any = None, require_fn: Any = None) -> None:
    """Register host plugin lookup and require callables."""
    global _LOOKUP, _REQUIRE
    if lookup_fn is not None:
        _LOOKUP = lookup_fn
    if require_fn is not None:
        _REQUIRE = require_fn


def lookup(point: str, *args: Any, **kwargs: Any) -> Any:
    """Look up an optional provider for ``point``."""
    if _LOOKUP is not None:
        return _LOOKUP(point, *args, **kwargs)
    return _default_provider(point)


def require(point: str, *args: Any, **kwargs: Any) -> Any:
    """Require a provider for ``point``."""
    if _REQUIRE is not None:
        return _REQUIRE(point, *args, **kwargs)
    found = _default_provider(point)
    if found is not None:
        return found
    raise _errors.unsupported_error(
        f"no provider is registered for {point!r}; install xrdroot or register one via "
        "pyroofit.hooks.use_plugin_hooks()"
    )


def use_stdio(stdio_module: Any) -> None:
    """Register host C-stream stdout adapter."""
    global _STDIO
    _STDIO = stdio_module


def stdio_active() -> bool:
    return bool(_STDIO is not None and _STDIO.active())


def stdio_cwrite(text: str) -> None:
    if _STDIO is not None:
        _STDIO.cwrite(text)


def stdio_printf(text: str) -> None:
    if _STDIO is not None:
        _STDIO.printf(text)


def use_graph_cls(graph_cls: Any) -> None:
    """Register host ``Graph`` class for RooPlot curves and ellipses."""
    global _GRAPH_CLS
    _GRAPH_CLS = graph_cls


class _FallbackGraph(Displayed):
    """Minimal standalone graph base class when no host ``Graph`` class is registered."""

    def __init__(self, classname: str, members: dict[str, Any]) -> None:
        import numpy as np

        self.classname = classname
        self.members = members
        core = members.get("TGraph", members)
        self._core = core
        n = int(core.get("fNpoints", 0))
        self.x = np.asarray(core.get("fX", ()), dtype=np.float64)[:n]
        self.y = np.asarray(core.get("fY", ()), dtype=np.float64)[:n]


def graph_base() -> type[Any]:
    """Return the active ``Graph`` base class for RooPlot curves, ellipses, and histograms."""
    return _GRAPH_CLS if _GRAPH_CLS is not None else _FallbackGraph


def use_module_loader(loader: Any) -> None:
    """Register host optional-module loader."""
    global _MODULE_LOADER
    _MODULE_LOADER = loader


def load_module(name: str, *args: Any, **kwargs: Any) -> Any:
    if _MODULE_LOADER is not None:
        return _MODULE_LOADER(name, *args, **kwargs)
    if name == "pd":
        name = "pandas"
    return importlib.import_module(name)


def use_numbers(made: Any) -> None:
    """Register what a C++ ``std::vector<double>`` handed back is here: called with the values."""
    global _NUMBERS
    _NUMBERS = made


def numbers(values: Any) -> Any:
    """``values`` as a ``std::vector<double>`` by value: a list of their own, unless the host
    has that class, whose ``size()`` and ``&v[0]`` a macro asks for."""
    return _NUMBERS(values)


def use_writer_hooks(
    *,
    wbuffer: Any = None,
    create: Any = None,
    update: Any = None,
    info_entry: Any = None,
    object_payload: Any = None,
) -> None:
    """Register host ROOT-file writer hooks for workspace/HistFactory persistence."""
    if wbuffer is not None:
        _WRITER_HOOKS["WBuffer"] = wbuffer
    if create is not None:
        _WRITER_HOOKS["create"] = create
    if update is not None:
        _WRITER_HOOKS["update"] = update
    if info_entry is not None:
        _WRITER_HOOKS["info_entry"] = info_entry
    if object_payload is not None:
        _WRITER_HOOKS["object_payload"] = object_payload


def _need_writer(key: str) -> Any:
    fn = _WRITER_HOOKS.get(key)
    if fn is None:
        raise _errors.unsupported_error(
            f"ROOT file writing ({key}) needs xrdroot; install xrdroot or register writer hooks "
            "via pyroofit.hooks.use_writer_hooks()"
        )
    return fn


def WBuffer(*args: Any, **kwargs: Any) -> Any:
    return _need_writer("WBuffer")(*args, **kwargs)


def create_file(*args: Any, **kwargs: Any) -> Any:
    return _need_writer("create")(*args, **kwargs)


def update_file(*args: Any, **kwargs: Any) -> Any:
    return _need_writer("update")(*args, **kwargs)


def info_entry(*args: Any, **kwargs: Any) -> Any:
    return _need_writer("info_entry")(*args, **kwargs)


def object_payload(*args: Any, **kwargs: Any) -> Any:
    return _need_writer("object_payload")(*args, **kwargs)
