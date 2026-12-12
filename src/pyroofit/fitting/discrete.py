"""Discrete profiling: a fit over the states of categories as well as the values of variables.

A ``RooMultiPdf``'s index is a parameter Minuit cannot vary. ``RooMinimizer`` fits the real
parameters with the indices at one combination of states after another - those that differ in
one index from the best so far, until none of them is better - and ends at the best. Parameters
of the densities not selected make no difference to the function; ROOT calls them disconnected
and holds them constant meanwhile.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..messages import INFO, WARNING, log
from ..printing import g

__all__ = ["fit", "frozen", "parameters"]


def parameters(minimizer: Any, function: Any) -> tuple[list[Any], list[Any]]:
    """Everything the function depends on, or would for another choice: variables, categories."""
    found = list(function.getParameters(None, False))
    categories = [one for one in found if one.InheritsFrom("RooCategory")]
    for one in categories:
        if not one.isConstant():
            log(minimizer, WARNING, "Minimization", "RooAbsMinimizerFcn::RooAbsMinimizerFcn: "
                f"removing parameter {one.GetName()} from list because it is not of type "
                "RooRealVar")  # fmt: skip
    return [one for one in found if one.InheritsFrom("RooRealVar")], categories


def _say(minimizer: Any, text: str) -> None:
    log(minimizer, INFO, "Minimization", text)


@contextmanager
def frozen(minimizer: Any) -> Iterator[None]:
    """``FreezeDisconnectedParametersRAII``: what the function does not depend on at the moment
    is constant until the block ends."""
    held = _disconnected(minimizer.function)
    if not held:
        yield
        return
    names = f"({','.join(one.GetName() for one in held)})"
    _say(minimizer, f"Freezing disconnected parameters: {names}")
    _hold(held, True)
    try:
        yield
    finally:
        _say(minimizer, f"Unfreezing disconnected parameters: {names}")
        _hold(held, False)


def _disconnected(function: Any) -> list[Any]:
    """The free parameters of what is not chosen."""
    connected = {one.GetName() for one in function.getParameters(None)}
    return [
        one
        for one in function.getParameters(None, False)
        if one.GetName() not in connected and not one.isConstant()
    ]


def _hold(parameters: list[Any], flag: bool) -> None:
    for one in parameters:
        one.setConstant(flag)


def fit(minimizer: Any, run: Any) -> bool:
    """``RooMinimizer::fitFCN``: ``run`` over the real parameters, at each combination of the
    floating categories' states that is worth trying - and whether there were any, when ROOT
    takes the result for good whatever Minuit made of it."""
    indices = [one for one in minimizer.categories if not one.isConstant()]
    if not indices:
        _say(
            minimizer, "[fitFCN] No discrete parameters, performing continuous minimization only"
        )
        with frozen(minimizer):
            minimizer.continuous(run)
        return False
    tried, best = _profiled(minimizer, run, indices)
    for one, state in zip(indices, best, strict=True):
        one.setIndex(state)
    with frozen(minimizer):
        minimizer.continuous(run)
        _tell(minimizer, tried, best)
    return True


def _profiled(
    minimizer: Any, run: Any, indices: list[Any]
) -> tuple[dict[tuple[int, ...], float], tuple[int, ...]]:
    """The function's minimum at each combination tried, and the best combination."""
    sizes = [one.size() for one in indices]
    tried: dict[tuple[int, ...], float] = {}
    best, lowest, improved = tuple(0 for _ in sizes), 1e30, True
    while improved:
        improved = False
        for states in _neighbours(sizes, best):
            if states in tried:
                continue
            tried[states] = _at(minimizer, run, indices, states)
            if tried[states] < lowest:
                lowest, best, improved = tried[states], states, True
    return tried, best


def _neighbours(sizes: list[int], best: tuple[int, ...]) -> list[tuple[int, ...]]:
    """``best``, and each combination that differs from it in one state, going round."""
    steps = [[0] * len(sizes)]
    for at, size in enumerate(sizes):
        steps += [[value if i == at else 0 for i in range(len(sizes))] for value in range(1, size)]
    return [
        tuple((step + base) % size for step, base, size in zip(one, best, sizes, strict=True))
        for one in steps
    ]


def _at(minimizer: Any, run: Any, indices: list[Any], states: tuple[int, ...]) -> float:
    """The minimum over the real parameters with the indices at ``states``."""
    for one, state in zip(indices, states, strict=True):
        one.setIndex(state)
        one.setConstant(True)
    with frozen(minimizer):
        minimizer.continuous(run)
        for one in indices:
            one.setConstant(False)
        return float(minimizer.minuit.fmin.fval)


def _tell(minimizer: Any, tried: dict[tuple[int, ...], float], best: tuple[int, ...]) -> None:
    _say(minimizer, "All NLL Values per Combination:")
    for states, value in sorted(tried.items()):
        _say(minimizer, f"Combo: [{', '.join(map(str, states))}], NLL: {g(value, 6)}")
    _say(minimizer, f"DP Best Indices: [{', '.join(map(str, best))}], NLL = {g(tried[best], 6)}")
