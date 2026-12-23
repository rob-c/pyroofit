"""A formula compiled to nested Python closures, for evaluating it a million times cheaply.

:mod:`xrdroot.formula` evaluates a tree's expression over whole columns,
and its per-call bookkeeping - which columns, what shapes, which entries
are valid - is nothing against a column of a million entries, but it is
everything against the one point a sampler asks for at a time. RooFit
evaluates its formulas at single points constantly - drawing events,
sampling curves, integrating - so a :class:`Compiled` formula is the same
parsed tree (:func:`xrdroot.formula.parser.parse`, so the language is the
same), each node made once into a closure over NumPy, evaluated with the
operators of :mod:`xrdroot.formula.ops`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from pyformula import ops
from pyformula.functions import CASTS, FUNCTIONS
from pyformula.names import Names
from pyformula.nodes import Binary, Call, Cast, Node, Number, Ref, Ternary, Unary
from pyformula.parser import parse

from pyroofit import errors as _errors

__all__ = ["Compiled"]

Values = dict[str, Any]
Closure = Callable[[Values], Any]


def _number(node: Number) -> Closure:
    value = np.float64(node.value)
    return lambda values: value


def _ref(node: Ref) -> Closure:
    column = node.column
    return lambda values: values[column]


def _unary(node: Unary) -> Closure:
    operand, op = _compile(node.operand), node.op
    return lambda values: ops.unary(op, np.asarray(operand(values)))


def _binary(node: Binary) -> Closure:
    left, right, op = _compile(node.left), _compile(node.right), node.op
    return lambda values: ops.binary(op, np.asarray(left(values)), np.asarray(right(values)))


def _ternary(node: Ternary) -> Closure:
    test, then, otherwise = _compile(node.condition), _compile(node.then), _compile(node.otherwise)
    return lambda values: np.where(
        ops.truth(np.asarray(test(values))), then(values), otherwise(values)
    )


def _call(node: Call) -> Closure:
    function = FUNCTIONS[node.name].apply
    args = [_compile(arg) for arg in node.args]
    return lambda values: function(*(np.asarray(a(values)) for a in args))


def _cast(node: Cast) -> Closure:
    dtype, operand = CASTS[node.type], _compile(node.operand)
    return lambda values: ops.cast(np.asarray(operand(values)), dtype, "a cast")[0]


#: How each kind of node is compiled.
COMPILERS: dict[type, Callable[[Any], Closure]] = {
    Number: _number,
    Ref: _ref,
    Unary: _unary,
    Binary: _binary,
    Ternary: _ternary,
    Call: _call,
    Cast: _cast,
}


def _compile(node: Node) -> Closure:
    make = COMPILERS.get(type(node))
    if make is None:
        raise _errors.unsupported_error(
            f"a RooFit formula cannot use a {type(node).__name__}: that is TTree::Draw's language, "
            "not a function of RooFit's variables"
        )
    return make(node)


class Compiled:
    """An expression over named values, made once into closures.

    For the values a RooFit formula always sees - every one a float, or a
    float array - the same tree is also flattened once into one Python
    expression, the same ufuncs with no dispatch between them: a sampler
    asking for one point at a time pays the closures' overhead per point
    otherwise. Any other value, a string or an integer column, takes the
    guarded closures, whose coercions and checks are the semantics.
    """

    def __init__(self, text: str, names: list[str]) -> None:
        tree = parse(text, Names(names))
        self._closure = _compile(tree)
        self._flat: Any = None
        self._constants: list[Any] = []
        self._functions: list[Any] = []
        self._flat, self._constants, self._functions = _flatten(tree)

    def __call__(self, values: Values) -> Any:
        if self._flat is not None and _all_floats(values):
            return self._flat(values, self._constants, self._functions)
        return self._closure(values)


def _all_floats(values: Values) -> bool:
    """Whether every value is a double or a double array: the flattening's inputs."""
    for one in values.values():
        if isinstance(one, np.ndarray):
            if one.dtype != _FLOAT64:
                return False
        elif not isinstance(one, (float, np.float64)):
            return False
    return True


class _NotFlattened(Exception):
    """This tree contains a node the flattened expression declines in favour of the closures."""


def _flatten(node: Node) -> tuple[Any, list[Any], list[Any]]:
    """The tree as one Python expression, with ``None`` where it cannot be one.

    The emitted source names three lists the call supplies: ``C`` of boxed
    number constants, ``F`` of the functions' own apply callables, and the
    ``v`` of the values themselves. Arithmetic on doubles is the same ufunc
    the guarded closures reach through their coercions; every other operator
    keeps its dispatched callable, with only the closure frames gone.
    """
    parts = _Parts()

    try:
        source = _emit(node, parts)
    except _NotFlattened:
        return None, parts.constants, parts.functions
    scope = {"B": ops.BINARY, "U": ops.UNARY, "W": np.where, "ops": ops, "np": np}
    flat: Any = eval(f"lambda v, C, F: {source}", scope)
    return flat, parts.constants, parts.functions


class _Parts:
    """The boxed constants and function callables the flattened expression indexes."""

    def __init__(self) -> None:
        self.constants: list[Any] = []
        self.functions: list[Any] = []


def _emit(at: Any, parts: _Parts) -> str:
    make = _EMITTERS.get(type(at))
    if make is None:
        raise _NotFlattened
    return make(at, parts)


def _emit_number(at: Number, parts: _Parts) -> str:
    parts.constants.append(np.float64(at.value))
    return f"C[{len(parts.constants) - 1}]"


def _emit_ref(at: Ref, parts: _Parts) -> str:
    return f"v[{at.column!r}]"


def _emit_binary(at: Binary, parts: _Parts) -> str:
    left, right = _emit(at.left, parts), _emit(at.right, parts)
    if at.op in "+-*/":
        return f"({left} {at.op} {right})"
    return f"B[{at.op!r}](np.asarray({left}), np.asarray({right}))"


def _emit_unary(at: Unary, parts: _Parts) -> str:
    operand = _emit(at.operand, parts)
    if at.op in "+-":
        return f"({at.op}{operand})"
    return f"U[{at.op!r}](np.asarray({operand}))"


def _emit_call(at: Call, parts: _Parts) -> str:
    parts.functions.append(FUNCTIONS[at.name].apply)
    index = len(parts.functions) - 1
    given = ", ".join(_emit(one, parts) for one in at.args)
    return f"F[{index}]({given})"


def _emit_ternary(at: Ternary, parts: _Parts) -> str:
    return (
        f"W(ops.truth(np.asarray({_emit(at.condition, parts)})), "
        f"{_emit(at.then, parts)}, {_emit(at.otherwise, parts)})"
    )


#: How each kind of node is emitted, as :data:`COMPILERS` compiles it.
_EMITTERS: dict[type, Callable[[Any, _Parts], str]] = {
    Number: _emit_number,
    Ref: _emit_ref,
    Binary: _emit_binary,
    Unary: _emit_unary,
    Call: _emit_call,
    Ternary: _emit_ternary,
}


_FLOAT64 = np.dtype("float64")
