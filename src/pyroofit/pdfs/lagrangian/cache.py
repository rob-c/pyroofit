"""A morphing function's weights and sum: what ``RooLagrangianMorphFunc::CacheElem`` holds."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...collections import as_list
from ...functions import RooProduct
from ...hooks import require
from ..realsum import RooRealSumFunc
from . import formulas as algebra

__all__ = ["Cache", "samples_needed"]


def _once(nodes: list[Any]) -> list[Any]:
    """Each node the first time its name is met."""
    found: dict[str, Any] = {}
    for one in nodes:
        found.setdefault(one.GetName(), one)
    return list(found.values())


class Cache:
    """The formulas, the matrix of them, its inverse, and the samples added with its weights."""

    def __init__(self, func: Any) -> None:
        was = func.getMorphParameters()
        self.couplings = _once([one for vertex in func.vertices for one in vertex])
        self.formulas = self._formulas(func)
        self._check(func.samples)
        self.matrix = algebra.matrix_of(func.samples, self.formulas,
                                        algebra.operators_of(self.couplings),
                                        func.flag_values, func.flags)  # fmt: skip
        self.inverse, self.condition = algebra.inverted(self.matrix)
        _unit(func.flags)
        self.func = self._sum(func)
        algebra.set_parameters(was, func.operators, True)
        _unit(func.flags)

    def _formulas(self, func: Any) -> list[Any]:
        terms = algebra.polynomials(algebra.diagram_of(func.vertices, self.couplings))
        found = algebra.formulas_of(func.GetName(), terms, self.couplings, func.flags,
                                    func.samples, func.flag_values,
                                    func.non_interfering)  # fmt: skip
        if not found:
            raise RuntimeError(
                "no formulas are non-zero, check if any if your couplings is floating and missing "
                "from your param_cards!\n"
            )
        return found

    def _check(self, samples: algebra.Samples) -> None:
        """``checkMatrix``: as many samples as there are terms to tell apart."""
        if len(samples) == len(self.formulas):
            return
        titles = "\n".join(one.GetTitle() for one in self.formulas)
        names = "\n".join(sorted(samples))
        raise ValueError(
            f"matrix is not square, consistency check failed: {len(samples)} samples, "
            f"{len(self.formulas)} expressions:\nformulas: \n{titles}\nsamples: \n{names}\n"
        )

    def _sum(self, func: Any) -> RooRealSumFunc:
        """``buildMorphingFunction``: each sample times its weight, added as densities."""
        name = func.GetName()
        made = algebra.weights_of(name, func.samples, self.formulas, self.inverse)
        self.weights = {one.GetName(): one for one in made}
        parts = []
        for sample, weight, hist in zip(sorted(func.samples), made, func.physics, strict=True):
            called = f"{algebra.valid_name(sample)}_{name}"
            parts.append(RooProduct(called, called, [weight, hist]))
        widths = [func.getBinWidth()] * len(parts)
        return RooRealSumFunc(f"{name}_morphfunc", name, parts, widths)

    def root_matrix(self, inverse: bool) -> Any:
        """The matrix, or its inverse, as ROOT's ``TMatrixD``."""
        values = self.inverse if inverse else self.matrix
        made = require("root.class", "TMatrixD")(*values.shape)
        for i, j in np.ndindex(*values.shape):
            made[i][j] = float(values[i, j])
        return made


def _unit(flags: Any) -> None:
    """Every flag on."""
    for one in flags:
        algebra.set_parameter(one, 1.0, True)


def samples_needed(given: tuple[Any, ...]) -> int:
    """How many terms vertices have: given as lists of couplings, or as how many couplings are
    the production's alone, the decay's alone, and both's."""
    if len(given) == 3:
        nprod, ndec, nboth = (int(one) for one in given)
        diagram = [[True] * (nboth + nprod) + [False] * ndec,
                   [True] * nboth + [False] * nprod + [True] * ndec]  # fmt: skip
    else:
        vertices = [as_list(one) for one in given[0]]
        diagram = algebra.diagram_of(vertices, _once([one for v in vertices for one in v]))
    return len(algebra.polynomials(diagram))
