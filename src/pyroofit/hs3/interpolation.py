"""How an HS3 document says a systematic is interpolated, and RooFit's codes for it.

The standard names the function within one sigma and the one beyond it; ``FlexibleInterpVar`` and
``PiecewiseInterpolation`` have numbers for some of these, and not the same ones.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .document import error, written

__all__ = ["EXPONENTIAL", "FLEXIBLE", "PIECEWISE", "Interpolation", "codes_of", "described",
           "modifier_code", "read", "readings"]  # fmt: skip


class Interpolation(NamedTuple):
    """Whether variations are added or multiplied, and the functions inside and outside."""

    type: str
    inside: str
    outside: str | None = None

    def node(self) -> dict[str, Any]:
        return {"type": self.type, "in": self.inside, "out": self.outside}


#: The one HistFactory uses for a normalisation, and the one for a shape.
EXPONENTIAL = Interpolation("mult", "poly6", "exp")
LINEAR = Interpolation("add", "poly6", "poly1")

#: The codes of ``PiecewiseInterpolation``, and those of ``FlexibleInterpVar``.
PIECEWISE = "PiecewiseInterpolation"
FLEXIBLE = "FlexibleInterpVar"
CODES: dict[str, dict[Interpolation, int]] = {
    PIECEWISE: {
        Interpolation("add", "poly1"): 0,
        Interpolation("mult", "exp"): 1,
        Interpolation("add", "poly2", "poly1"): 2,
        LINEAR: 4,
        EXPONENTIAL: 5,
        Interpolation("mult", "poly6", "poly1"): 6,
    },
    FLEXIBLE: {
        Interpolation("add", "poly1"): 0,
        Interpolation("mult", "exp"): 1,
        Interpolation("add", "poly2", "poly1"): 2,
        EXPONENTIAL: 4,
    },
}

#: The functions the standard names.
FUNCTIONS = ("poly1", "poly2", "poly6", "exp")


def read(node: Any, context: str) -> Interpolation:
    """``readInterpolation``: a structured description, checked."""
    if not isinstance(node, dict):
        error(f"{context} must be a struct with components 'type', 'in', and 'out'")
    for component in ("type", "in", "out"):
        if component not in node:
            error(f"{context} does not define the required '{component}' component")
    if node["type"] not in ("add", "mult"):
        error(f"{context} has unknown interpolation type '{node['type']}'")
    if node["in"] not in FUNCTIONS:
        error(f"{context} has unknown interpolation function '{node['in']}'")
    if node["out"] is not None and node["out"] not in FUNCTIONS:
        error(f"{context} has unknown extrapolation function '{node['out']}'")
    return Interpolation(node["type"], node["in"], node["out"])


def code_of(given: Interpolation, kind: str, context: str) -> int:
    """``codeFromInterpolation``: the class's number for it."""
    if given not in CODES[kind]:
        shown = ",".join(f'"{key}":{written(value)}' for key, value in given.node().items())
        error(f"{context} {{{shown}}} cannot be represented by {kind}")
    return CODES[kind][given]


def described(code: int, kind: str, context: str) -> Interpolation:
    """``interpolationFromCode``: what a number stands for; 3 was never anything but 2, and 5 is
    4 for a ``FlexibleInterpVar``."""
    code = 2 if code == 3 else code
    code = 4 if kind == FLEXIBLE and code == 5 else code
    for found, number in CODES[kind].items():
        if number == code:
            return found
    error(f"{context} has unsupported {kind} code {code}")


def _legacy(node: Any, kind: str, context: str) -> int:
    """A number where a description should be, as earlier versions wrote them."""
    if isinstance(node, (dict, list)) or node is None:
        error(f"{context} must be a structured interpolation or a legacy integer code")
    if isinstance(node, (bool, float)) or not str(node).lstrip("-").isdigit():
        error(f"{context} has invalid legacy interpolation code '{node}'")
    return code_of(described(int(node), kind, context), kind, context)


def modifier_code(modifier: dict[str, Any], default: Interpolation | None, kind: str,
                  context: str) -> int:  # fmt: skip
    """``interpolationCode``: a modifier's own, or the channel's, or 4 as it always was."""
    node = modifier.get("interpolation")
    if isinstance(node, dict):
        return code_of(read(node, context), kind, context)
    if "interpolation" in modifier:
        return _legacy(node, kind, context)
    return 4 if default is None else code_of(default, kind, context)


def codes_of(node: dict[str, Any], count: int, kind: str, context: str) -> list[int]:
    """``readInterpolations``: a code for each of ``count`` parameters, from one description for
    all, or one for each."""
    if "interpolations" in node:
        given = node["interpolations"]
        if not isinstance(given, list):
            error(f"{context} component 'interpolations' must be an array")
        if len(given) not in ((1, count) if count else (0,)):
            error(f"{context} component 'interpolations' must contain either one descriptor or "
                  f"one descriptor per parameter (got {len(given)} for {count} parameters)"
                  )  # fmt: skip
        where = f"{context} component 'interpolations' at index "
        codes = [code_of(read(one, f"{where}{i}"), kind, f"{where}{i}")
                 for i, one in enumerate(given)]  # fmt: skip
        return codes * count if len(codes) == 1 else codes
    return _legacy_codes(node, count, kind, context)


def _legacy_codes(node: dict[str, Any], count: int, kind: str, context: str) -> list[int]:
    given = node.get("interpolationCodes", [0] * count)
    if not isinstance(given, list):
        error(f"{context} legacy component 'interpolationCodes' must be an array")
    if len(given) != count:
        error(f"{context} legacy component 'interpolationCodes' must contain one code per "
              f"parameter (got {len(given)} for {count} parameters)")  # fmt: skip
    where = f"{context} legacy component 'interpolationCodes' at index "
    return [_legacy(one, kind, f"{where}{i}") for i, one in enumerate(given)]


def readings(codes: list[int], kind: str, context: str) -> list[dict[str, Any]]:
    """``writeInterpolations``: each parameter's, or one if they are all the same."""
    found = [described(code, kind, f"{context} at parameter index {i}")
             for i, code in enumerate(codes)]  # fmt: skip
    return [one.node() for one in (found[:1] if len(set(found)) == 1 else found)]
