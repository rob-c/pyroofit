"""The C++ virtuals a hand-written RooFit model overrides.

A model written against ROOT's C++ interface overrides ``evaluate()``, the
``getAnalyticalIntegral()``/``analyticalIntegral()`` pair and the
``getGenerator()``/``generateEvent()`` pair instead of the engine's
``compute()``, ``analytic_names()``/``analytic()`` and
``generator_code()``/``generate_event()``.  These helpers bind those names to
the engine's: a legacy method reads its proxies' variables, so a context whose
values are columns is evaluated event by event with those leaves loaded and
restored afterwards.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .arg import _BOUND
from .binning import evaluating

__all__ = [
    "analytic",
    "analytic_names",
    "evaluate",
    "generate_event",
    "generator_code",
    "match_args",
]


def match_args(all_deps: Any, anal_deps: Any, *refs: Any) -> bool:
    """``RooAbsReal::matchArgs``: add ``allDeps``' members matching every reference."""
    names: list[str] = []
    for ref in refs:
        if hasattr(ref, "absArg"):
            target = ref.absArg()
            if target is None:
                return False
            names.append(target.GetName())
        elif hasattr(ref, "GetName") and not hasattr(ref, "find"):
            names.append(ref.GetName())
        else:
            names.extend(one.GetName() for one in ref)
    finder = getattr(all_deps, "find", None)
    found = []
    for name in names:
        one = (
            finder(name)
            if finder is not None
            else next((arg for arg in all_deps if arg.GetName() == name), None)
        )
        if one is None:
            return False
        found.append(one)
    if len({one.GetName() for one in found}) != len(names):
        return False
    for one in found:
        anal_deps.add(one)
    return True


def _scalar_events(
    owner: Any, ctx: dict[str, Any], call: Callable[[], Any], arrays: list[tuple[str, Any]]
) -> Any:
    """Call ``call`` event by event with the owner's leaves loaded from ``ctx``."""
    leaves = [leaf for leaf in owner.leaves() if hasattr(leaf, "load_value")]
    by_name = {leaf.GetName(): leaf for leaf in leaves}
    touched = [(by_name[name], by_name[name].getVal()) for name in ctx if name in by_name]
    try:
        if not arrays:
            for name, value in ctx.items():
                leaf = by_name.get(name)
                if leaf is not None:
                    leaf.load_value(float(np.asarray(value, dtype=np.float64)))
            with evaluating(ctx):
                return call()
        shape = np.broadcast_shapes(*(arr.shape for _, arr in arrays))
        scalars = {name: value for name, value in ctx.items() if not np.ndim(value)}
        for name, value in scalars.items():
            leaf = by_name.get(name)
            if leaf is not None:
                leaf.load_value(float(np.asarray(value, dtype=np.float64)))
        columns = [(name, np.broadcast_to(arr, shape).reshape(-1)) for name, arr in arrays]
        results: list[Any] = []
        for index in range(int(np.prod(shape))):
            one = scalars.copy()
            for name, column in columns:
                value = column[index]
                one[name] = value
                leaf = by_name.get(name)
                if leaf is not None:
                    leaf.load_value(float(value))
            with evaluating(one):
                results.append(call())
        return np.asarray(results, dtype=np.float64).reshape(shape)
    finally:
        for leaf, saved in touched:
            leaf.load_value(saved)


def _events(owner: Any, ctx: dict[str, Any], call: Callable[[], Any]) -> Any:
    """Call ``call`` once over the columns in ``ctx``, or event by event if it cannot."""
    if not ctx:
        with evaluating(ctx):
            return call()
    arrays = [(name, np.asarray(value)) for name, value in ctx.items() if np.ndim(value)]
    if arrays:
        shape = np.broadcast_shapes(*(arr.shape for _, arr in arrays))
        bindings = {leaf.GetName(): leaf.getVal() for leaf in owner.leaves()}
        bindings.update(ctx)
        token = _BOUND.set(bindings)
        try:
            with evaluating(bindings):
                result = call()
        except (TypeError, ValueError):
            pass
        else:
            return np.broadcast_to(np.asarray(result, dtype=np.float64), shape)
        finally:
            _BOUND.reset(token)
    return _scalar_events(owner, ctx, call, arrays)


def evaluate(owner: Any, ctx: dict[str, Any]) -> Any:
    """``evaluate()``: the value at every event ``ctx`` names."""
    return _events(owner, ctx, owner.evaluate)


def analytic_names(owner: Any, names: frozenset[str], rng: Any) -> frozenset[str]:
    """``getAnalyticalIntegral()``: the subset of ``names`` the class integrates itself."""
    from .collections import RooArgSet

    all_vars = RooArgSet([leaf for leaf in owner.leaves() if leaf.GetName() in names])
    anal_vars = RooArgSet()
    code = int(owner.getAnalyticalIntegral(all_vars, anal_vars, _range(rng)))
    if not code:
        return frozenset()
    return frozenset(one.GetName() for one in anal_vars)


def analytic(owner: Any, names: frozenset[str], ctx: dict[str, Any], rng: Any) -> Any:
    """``analyticalIntegral()`` over ``names`` with the rest of ``ctx`` as parameters."""
    from .collections import RooArgSet

    all_vars = RooArgSet([leaf for leaf in owner.leaves() if leaf.GetName() in names])
    anal_vars = RooArgSet()
    code = int(owner.getAnalyticalIntegral(all_vars, anal_vars, _range(rng)))
    if not code:
        return 0.0
    params = {name: value for name, value in ctx.items() if name not in names}
    return _events(owner, params, lambda: owner.analyticalIntegral(code, _range(rng)))


def generator_code(owner: Any, names: frozenset[str]) -> int:
    """``getGenerator()``: the code if the class draws every requested observable itself."""
    from .collections import RooArgSet

    direct = RooArgSet([leaf for leaf in owner.leaves() if leaf.GetName() in names])
    generated = RooArgSet()
    code = int(owner.getGenerator(direct, generated, True))
    if not code:
        return 0
    owner.__dict__.setdefault("_legacy_generates", {})[code] = frozenset(
        one.GetName() for one in generated
    )
    return code if generated.size() == len(names) else 0


def generate_event(owner: Any, code: int, rng: Any) -> dict[str, float]:
    """``generateEvent()``, answering the values it left in the observables."""
    generated = owner.__dict__.get("_legacy_generates", {}).get(code)
    if generated is None:
        generated = frozenset(one.GetName() for one in owner.leaves())
    owner.generateEvent(code)
    return {name: float(owner.variable(name).getVal()) for name in generated}


def _range(rng: Any) -> str | None:
    return str(rng) if rng else None
