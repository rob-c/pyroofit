"""Reading one RooFit object from a ROOT key's bytes."""

from __future__ import annotations

from typing import Any

from .build import Builder
from .stream import Reader

__all__ = ["read_object"]


def read_object(buf: Any, infos: Any, classname: str) -> Any:
    """The engine object for a top-level RooFit key, by the file's streamer information."""
    from . import collections, configs, custom, data, models, variables  # noqa: F401

    record = Reader(buf, infos).object(classname)
    return Builder().node(record)
