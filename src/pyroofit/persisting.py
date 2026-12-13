"""``TObject::Write`` for RooFit's objects: each is written to a file as ROOT writes it.

The classes that can be written derive from :class:`Written`, which finds the file format only
when something is written: a model that is never saved does not import it.
"""

from __future__ import annotations

from typing import Any

from .showing import Shown


class Written(metaclass=Shown):
    """An object RooFit writes to a file on its own."""

    def _write_into(self, directory: Any, name: str) -> int:
        """Write a key called ``name`` in ``directory``: its size, as ROOT counts it."""
        from .io.wworkspace import write_into

        return write_into(self, directory, name)

    def Write(self, name: Any = "", option: int = 0, bufsize: int = 0) -> int:
        """``Write``: into whatever directory is current, through the provider that names it.

        The ROOT layer owns the directories; this asks it for the current one rather than
        importing the layer above, and writes nothing where there is none.
        """
        from . import hooks

        current = hooks.lookup("roofit.current_directory")
        write = getattr(current(), "WriteTObject", None) if current is not None else None
        called = str(name or "") or self.GetName()  # type: ignore[attr-defined]
        return int(write(self, called)) if write is not None else 0
