"""Which density constrains a parameter: found from the parameter up, through what it is in."""

from __future__ import annotations

from typing import Any

__all__ = ["Constraints"]

#: The densities HistFactory constrains parameters by, in the order they are looked for.
KINDS = ("RooPoisson", "RooGaussian", "RooLognormal")


class Constraints:
    """The constraint of each parameter of a workspace.

    What a node is an input of is asked for every parameter of a model, so is worked out once,
    and the answer for each node kept: a model has thousands.
    """

    def __init__(self, ws: Any) -> None:
        self._clients: dict[int, list[Any]] = {}
        self._found: dict[tuple[int, str], Any] = {}
        self._nodes = list(ws.components())  # held, as they are known by their identity
        for node in self._nodes:
            for server in node.servers():
                self._clients.setdefault(id(server), []).append(node)

    def _above(self, node: Any, kind: str) -> Any:
        """``findClient``: the first ``kind`` made of the node, or made of what is."""
        key = (id(node), kind)
        if key not in self._found:
            found = None
            for client in self._clients.get(id(node), []):
                found = client if client.InheritsFrom(kind) else self._above(client, kind)
                if found is not None:
                    break
            self._found[key] = found
        return self._found[key]

    def of(self, param: Any) -> Any:
        """``findConstraint``: the parameter's constraint, or ``None``."""
        found = (self._above(param, kind) for kind in KINDS)
        return next((one for one in found if one is not None), None)
