"""Formulas people write into a HistFactory model by hand, read as the modifiers they stand for.

``(1+0.1*alpha_lumi)*mu`` is a product of a systematic and a factor: each of its parts is looked
at on its own, and only what is neither stays a formula.
"""

from __future__ import annotations

import re
from typing import Any

from .interpolation import Interpolation

__all__ = ["factors_of", "systematic_of"]

#: A name, or a number, of which one is the parameter and the other its effect.
_TERM = r"([a-zA-Z_][a-zA-Z0-9_]*|[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
#: ``1 + a * b``, which is a systematic's normalisation written out.
_SYSTEMATIC = re.compile(rf"\s*1(?:\.0)?\s*([+\-])\s*{_TERM}\s*\*\s*{_TERM}\s*")


def _unwrapped(expression: str) -> str:
    """``stripOuterParens``: without the parentheses that are about all of it."""
    while expression[:1] == "(" and expression[-1:] == ")":
        depth = 0
        for one in expression[:-1]:
            depth += (one == "(") - (one == ")")
            if depth == 0:
                return expression
        expression = expression[1:-1]
    return expression


def factors_of(formula: Any) -> list[str]:
    """``splitTopLevelProduct``: the factors of a formula, its variables by name - none, if it
    is not a product."""
    expression = formula.expression()
    inputs = list(formula.actual)
    for index in reversed(range(len(inputs))):
        name = inputs[index].GetName()
        expression = expression.replace(f"x[{index}]", name).replace(f"@{index}", name)
    parts = [""]
    depth = 0
    for one in expression:
        depth += (one == "(") - (one == ")")
        if one == "*" and depth == 0:
            parts.append("")
        else:
            parts[-1] += one
    return [_unwrapped(one) for one in parts] if len(parts) > 1 else []


def systematic_of(part: str, inputs: dict[str, Any], tool: Any) -> Any:
    """``parseOverallModifierFormula``: the systematic ``1 +- effect * parameter`` is, the one of
    the two with a constraint the parameter - or ``None``."""
    from .samples import Modifier

    found = _SYSTEMATIC.fullmatch(part)
    if found is None:
        return None
    sign = -1.0 if found[1] == "-" else 1.0
    terms = [(term, inputs.get(term)) for term in (found[2], found[3])]
    constrained = [one is not None and tool.constraint_of(one) is not None for _, one in terms]
    if constrained[0] == constrained[1]:
        return None
    param = terms[constrained.index(True)][1]
    text, other = terms[constrained.index(False)]
    effect = sign * (float(other.getVal()) if other is not None else float(text))
    assert param is not None
    name = param.GetName().removeprefix("alpha_")
    way = Interpolation("mult", "exp")  # as ROOT has always written what it recognises so
    return Modifier(name, param, None, -effect, effect, way)
