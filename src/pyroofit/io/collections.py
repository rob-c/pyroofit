"""The collections a RooFit key holds: ``RooArgSet`` and ``RooArgList``."""

from __future__ import annotations

from typing import Any

from .build import Builder, maker
from .stream import Streamed

__all__: list[str] = []


@maker("RooArgSet", "RooArgList")
def _collection(builder: Builder, record: Streamed) -> Any:
    from ..collections import RooArgList, RooArgSet

    cls = RooArgSet if record.cls == "RooArgSet" else RooArgList
    return cls(builder.nodes(record.get("_list")), str(record.get("_name") or ""))
