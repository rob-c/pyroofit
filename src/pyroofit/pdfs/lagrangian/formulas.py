"""The algebra of a morphing function: which polynomials there are, and each sample's weight.

A Lagrangian with couplings ``g1, g2`` at one vertex gives a distribution that
is a quadratic in them, ``a g1^2 + b g1 g2 + c g2^2``; with several vertices,
a product of as many linear forms, squared. As many samples as there are terms,
each made at known couplings, determine the distributions ``a, b, c``: the
matrix of the terms' values for the samples, inverted, is how much of each
term is in each sample's weight. ``RooLagrangianMorphFunc.cxx``'s helpers, in
its order - the order names the terms and lines up the matrix.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ...functions import RooProduct
from ...hooks import require
from ...variables import RooRealVar
from ..linear import RooLinearCombination

__all__ = ["Samples", "SMALLEST_WEIGHT", "diagram_of", "formulas_of", "inverted", "matrix_of",
           "operators_of", "polynomials", "set_parameter", "set_parameters", "valid_name",
           "weights_of"]  # fmt: skip

#: Values by name - couplings, or flags - for each sample by its name.
Samples = dict[str, dict[str, float]]
#: What an element of the inverted matrix must reach not to be taken for rounding.
SMALLEST_WEIGHT = 1e-9


def valid_name(name: str) -> str:
    """``makeValidName``: a name a formula or a factory string can have."""
    for old, new in (("/", "_"), ("^", ""), ("*", "X"), ("[", ""), ("]", "")):
        name = name.replace(old, new)
    return name


def operators_of(couplings: Iterable[Any]) -> list[Any]:
    """``extractOperators``: the variables the couplings are made of, each once."""
    found: list[Any] = []

    def visit(node: Any) -> None:
        inner = node.servers()
        for one in inner:
            visit(one)
        if not inner and all(one.GetName() != node.GetName() for one in found):
            found.append(node)

    for one in couplings:
        visit(one)
    return found


# -- parameters -------------------------------------------------------------------------------


def set_parameter(var: Any, value: float, force: bool) -> None:
    """``setParam``: a value set, its range stretched to hold it if ``force`` says it may be -
    and otherwise, out of range, left alone with a word about it."""
    import sys

    past = value > var.getMax()
    if past or value < var.getMin():
        if not force:
            sign, end = (">", var.getMax()) if past else ("<", var.getMin())
            print(f": parameter {var.GetName()} out of bounds: {value:g} {sign} {end:g}",
                  file=sys.stderr)  # fmt: skip
            return
        (var.setMax if past else var.setMin)(value)
    var.setVal(value)


def set_parameters(
    point: dict[str, float], variables: Iterable[Any], force: bool = False, rest: float = 0.0
) -> None:
    """``setParams``: each free variable ``rest``, then those ``point`` names their values."""
    known = {one.GetName(): one for one in variables if isinstance(one, RooRealVar)}
    for one in known.values():
        if not one.isConstant():
            set_parameter(one, rest, force)
    for name in sorted(point):
        if name in known:
            set_parameter(known[name], point[name], force)


# -- polynomials ------------------------------------------------------------------------------


def diagram_of(vertices: Iterable[Iterable[Any]], couplings: list[Any]) -> list[list[bool]]:
    """``fillFeynmanDiagram``: for each vertex, whether each coupling is at it."""
    names = [{one.GetName() for one in vertex} for vertex in vertices]
    return [[one.GetName() in vertex for one in couplings] for vertex in names]


def polynomials(diagram: list[list[bool]]) -> list[tuple[int, ...]]:
    """``collectPolynomials``: each term's power of each coupling, in the order RooFit meets
    them: from the last vertex to the first, a coupling chosen twice at each."""
    terms = [(0,) * len(diagram[0])]
    for vertex in reversed(diagram):
        here = [i for i, present in enumerate(vertex) if present]
        for _ in range(2):
            terms = [_raised(term, i) for term in terms for i in here]
    return list(dict.fromkeys(terms))


def _raised(term: tuple[int, ...], i: int) -> tuple[int, ...]:
    return (*term[:i], term[i] + 1, *term[i + 1 :])


def _always_zero(samples: Samples, couplings: list[Any], operators: list[Any]) -> list[bool]:
    """Whether each coupling is zero for every sample."""
    zero = [True] * len(couplings)
    for name in sorted(samples):
        set_parameters(samples[name], operators, True)
        zero = [was and one.getVal() == 0 for was, one in zip(zero, couplings, strict=True)]
    return zero


def _switched_off(flags: Iterable[Any], values: Samples) -> set[str]:
    """The flags the samples give, and give as zero every time."""
    off = set()
    for flag in flags:
        given = [one[flag.GetName()] for one in values.values() if flag.GetName() in one]
        if given and not any(given):
            off.add(flag.GetName())
    return off


def _interferes(term: tuple[int, ...], couplings: list[Any], apart: list[list[str]]) -> bool:
    """Whether the term is an interference of two couplings said not to."""
    odd = [one.GetName() for one, power in zip(couplings, term, strict=True) if power % 2]
    return any(sum(name in group for name in odd) > 1 for group in apart)


def _factors(term: tuple[int, ...], couplings: list[Any], zero: list[bool]) -> list[Any] | None:
    """The couplings the term multiplies, each as often as its power - or ``None`` for a term
    that is nothing: of a zero coupling, or one leading-order only, squared."""
    found = []
    for one, power, nothing in zip(couplings, term, zero, strict=True):
        if power and (nothing or (power > 1 and one.getAttribute("LO"))):
            return None
        found += [one] * power
    return found


def _flags_of(factors: list[Any], flags: list[Any], off: set[str]) -> list[Any] | None:
    """The flags that multiply a term of so many new-physics couplings as these - or ``None``
    for a term that one of them, switched off, takes away."""
    order = sum(one.getAttribute("NewPhysics") for one in factors)
    mine = [one for one in flags if int(one.getStringAttribute("NewPhysics")) == order]
    return None if any(one.GetName() in off for one in mine) else mine


def formulas_of(name: str, terms: list[tuple[int, ...]], couplings: list[Any], flags: list[Any],
                samples: Samples, flag_values: Samples, apart: list[list[str]]) -> list[Any]:
    """``buildFormulas``: a product for each term that is not nothing, named by its number.

    A flag - ``nNP1`` and the rest - multiplies the terms of as many new-physics couplings as
    its number, and takes them away altogether if the samples switch it off.
    """
    zero = _always_zero(samples, couplings, operators_of(couplings))
    off = _switched_off(flags, flag_values)
    found = []
    for i, term in enumerate(terms):
        factors = None if _interferes(term, couplings, apart) else _factors(term, couplings, zero)
        mine = None if factors is None else _flags_of(factors, flags, off)
        if factors is None or mine is None:
            continue
        factors += mine
        title = " * ".join(one.GetName() for one in factors)
        found.append(RooProduct(f"{name}_pol{i}", title, factors))
    return found


# -- the matrix -------------------------------------------------------------------------------


def matrix_of(samples: Samples, formulas: list[Any], operators: list[Any],
              flag_values: Samples, flags: list[Any]) -> Any:  # fmt: skip
    """``buildMatrix``: every formula's value, a column each, at every sample's couplings."""
    rows = []
    for name in sorted(samples):
        set_parameters(samples[name], operators, True)
        if name in flag_values:
            set_parameters(flag_values[name], flags, True, 1.0)
        rows.append([one.getVal() for one in formulas])
    return np.array(rows, dtype=np.float64)


def inverted(matrix: Any) -> tuple[Any, float]:
    """``invertMatrix``: the inverse by ROOT's ``TDecompLU``, its rounding swept to zero, and the
    matrix's condition."""
    made: Callable[..., Any] = require("root.class", "TMatrixD")
    size = len(matrix)
    given, inverse = made(size, size), made(size, size)
    for i, j in np.ndindex(size, size):
        given[i][j] = float(matrix[i, j])
    lu = require("root.class", "TDecompLU")(given)
    lu.Invert(inverse)
    values = np.array([[float(inverse[i][j]) for j in range(size)] for i in range(size)])
    return np.where(np.abs(values) < SMALLEST_WEIGHT, 0.0, values), float(lu.GetCondition())


def weights_of(name: str, samples: Samples, formulas: list[Any], inverse: Any) -> list[Any]:
    """``buildSampleWeights``: for each sample, its column of the inverse times the formulas."""
    return [RooLinearCombination(f"w_{valid_name(sample)}_{name}", inverse[:, i], formulas)
            for i, sample in enumerate(sorted(samples))]  # fmt: skip
