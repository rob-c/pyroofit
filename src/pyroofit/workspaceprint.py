"""What ``RooWorkspace::Print`` says: each kind of content under its heading, sorted by name.

A workspace's nodes come in the kinds RooFit sorts them into - variables, densities, resolution
models, functions, functions with states - and its datasets, snapshots and named sets follow.
With ``"t"`` only the nodes nothing else is made of are listed, each with the tree under it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from . import cout
from .collections import RooArgSet
from .messages import WARNING, RooMsgService

__all__ = ["is_function", "print_workspace"]


def is_function(node: Any) -> bool:
    """Whether a node is a real-valued function that is neither a density nor a variable."""
    kinds = ("RooAbsPdf", "RooConstVar", "RooRealVar", "RooAbsCategory")
    return node.InheritsFrom("RooAbsReal") and not any(node.InheritsFrom(k) for k in kinds)


def _is_density(node: Any) -> bool:
    return bool(node.InheritsFrom("RooAbsPdf"))


def _is_plain_density(node: Any) -> bool:
    return _is_density(node) and not node.InheritsFrom("RooResolutionModel")


def _is_resolution(node: Any) -> bool:
    """A resolution model as it was given: one already convolved is a part of a decay."""
    return bool(node.InheritsFrom("RooResolutionModel")) and node.basis() is None


def _is_category_function(node: Any) -> bool:
    return bool(node.InheritsFrom("RooAbsCategory")) and not node.InheritsFrom("RooCategory")


def print_workspace(workspace: Any, option: str = "") -> None:
    """``Print(option)``, with the messages evaluating a node gives rise to held back."""
    service = RooMsgService.instance()
    level = service.globalKillBelow()
    cout.write(f"\nRooWorkspace({workspace.GetName()}) {workspace.GetTitle()} contents\n\n")
    service.setGlobalKillBelow(WARNING)
    try:
        _print_nodes(list(workspace.components()), "t" in str(option))
        _print_rest(workspace)
    finally:
        service.setGlobalKillBelow(level)


def _print_nodes(nodes: list[Any], tree: bool) -> None:
    _variables(nodes)
    if tree:
        used = {id(server) for node in nodes for server in node.servers()}
        nodes = [node for node in nodes if id(node) not in used]
    _section("p.d.f.s\n-------\n", filter(_is_density if tree else _is_plain_density, nodes), tree)
    if not tree:
        _section(
            f"analytical resolution models\n{'-' * 28}\n", filter(_is_resolution, nodes), tree
        )
    _section("functions\n--------\n", filter(is_function, nodes), tree)
    _section(f"category functions\n{'-' * 18}\n", filter(_is_category_function, nodes), tree)


def _print_rest(workspace: Any) -> None:
    """The datasets, the snapshots, the named sets and the generic objects."""
    _lines("datasets\n--------\n", _data_lines(workspace._data))
    _lines(f"embedded datasets (in pdfs and functions)\n{'-' * 41}\n",
           _data_lines(workspace._embedded))  # fmt: skip
    _lines("parameter snapshots\n-------------------\n", _snapshot_lines(workspace._snapshots))
    sets = workspace._sets
    _lines("named sets\n----------\n", [f"{k}:{sets[k].printValue()}" for k in sorted(sets)])
    _lines(
        "generic objects\n---------------\n",
        [f"{o.ClassName()}::{o.GetName()}" for o in workspace._generic.values()],
    )


def _snapshot_lines(snapshots: dict[str, list[Any]]) -> list[str]:
    """``reference_fit = (a0=0.488363 +/- 0.0241765,sigma1=0.5[C])``: each snapshot's line."""
    return [
        f"{name} = ({','.join(_snapshot_value(one) for one in saved)})"
        for name, saved in snapshots.items()
    ]


def _snapshot_value(var: Any) -> str:
    """``a0=0.488363 +/- 0.0241765``, ``sigma1=0.5[C]``, ``Lumi=1 +/- 0.1[C]``: a saved
    parameter's value as it prints itself, and ``[C]`` for a constant one."""
    return f"{var.GetName()}={var.printValue()}" + ("[C]" if var.isConstant() else "")


def _data_lines(data: dict[str, Any]) -> list[str]:
    return [f"{d.ClassName()}::{d.GetName()}{d.get().printValue()}" for d in data.values()]


def _variables(nodes: list[Any]) -> None:
    """The variables and categories, as one set's value - or nothing, if there are none."""
    kinds = ("RooRealVar", "RooCategory")
    variables = RooArgSet([n for n in nodes if any(n.InheritsFrom(k) for k in kinds)])
    if len(variables):
        cout.write("variables\n---------\n" + variables.sorted_copy().printValue() + "\n\n")


def _lines(heading: str, lines: list[str]) -> None:
    """A heading and its lines, and a blank line - or nothing, for no lines."""
    if lines:
        cout.write(heading + "".join(line + "\n" for line in lines) + "\n")


def _section(heading: str, nodes: Iterable[Any], tree: bool) -> None:
    ordered = sorted(nodes, key=lambda n: n.GetName())
    if not ordered:
        return
    cout.write(heading)
    for node in ordered:
        if tree:
            node.printComponentTree()
        else:
            node.Print()
    cout.write("\n")
