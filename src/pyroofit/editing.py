"""Renaming a model's nodes, as a workspace does when names would clash.

``Import(k, RenameAllNodes="workspace")`` gives every node of ``k`` that is
not a variable the suffix ``_workspace``, saying so for each, so that it can
sit beside nodes of the same name.
"""

from __future__ import annotations

from typing import Any

from .messages import INFO, log

__all__ = ["rename_all"]


def rename_all(
    top: Any, suffix: str, existing: Any, only: Any = None, workspace: str = "w"
) -> None:
    """Every node under ``top`` but the variables - or ``only`` the names given - suffixed."""
    for node in list(top._walk()):
        if node.isFundamental() or (only is not None and node.GetName() not in only):
            continue
        old = node.GetName()
        new = f"{old}_{suffix}"
        log(
            None,
            INFO,
            "ObjectHandling",
            f"RooWorkspace::import({workspace}) Resolving name conflict in "
            f"workspace by changing name of imported node  {old} to {new}",
        )
        node.setAttribute(f"ORIGNAME:{old}")
        if not node.getStringAttribute("origName"):
            node.setStringAttribute("origName", old)
        node.SetName(new)
