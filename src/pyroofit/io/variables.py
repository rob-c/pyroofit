"""The leaves of a model read from a file: ``RooRealVar``, ``RooConstVar``, ``RooCategory``.

A variable's range is its binning's - ``RooUniformBinning`` or ``RooBinning``
- and its other named ranges and binnings are in its shared properties; its
value, error and constness are members and attributes like any other.
"""

from __future__ import annotations

from typing import Any

from pyroofit import errors as _errors

from ..shared import NULL_IDENTITY, PROPERTIES, UUID_FIELDS, SharedBinnings
from .build import Builder, maker, name_of, title_of
from .stream import Streamed

__all__: list[str] = []

#: ``RooNumber::infinity()``, as a range with no end is written.
INFINITY = 1.0e30


def _end(value: float) -> float:
    return float("inf") if value >= INFINITY else (float("-inf") if value <= -INFINITY else value)


def binning(record: Any) -> Any:
    """The engine's binning of a streamed one: uniform, variable, or a bare range."""
    from ..binning import RooBinning, RooUniformBinning

    if record is None:
        return None
    if record.cls == "RooUniformBinning":
        return RooUniformBinning(_end(record.get("_xlo")), _end(record.get("_xhi")),
                                 int(record.get("_nbins")), name_of(record))  # fmt: skip
    if record.cls == "RooBinning":
        edges = [float(e) for e in record.get("_array") or record.get("_boundaries") or ()]
        made = RooBinning(_end(record.get("_xlo")), _end(record.get("_xhi")), name_of(record))
        for edge in edges:
            made.addBoundary(edge)
        made._streamed_bounds = (bool(record.get("_ownBoundLo")),
                                 bool(record.get("_ownBoundHi")))
        return made
    if record.cls == "RooRangeBinning":
        low, high = record.get("_range")
        from ..binning import RooRangeBinning

        return RooRangeBinning(_end(low), _end(high), name_of(record))
    raise _errors.unsupported_error(f"a variable here is binned by a {record.cls}, a binning this "
                                  "RooFit engine does not read from a file")  # fmt: skip


@maker("RooRealVar")
def _real_var(builder: Builder, record: Streamed) -> Any:
    from ..variables import RooRealVar

    found = binning(record.get("_binning"))
    low, high = (found.lowBound(), found.highBound()) if found is not None else (
        float("-inf"), float("inf"))  # fmt: skip
    made = RooRealVar(name_of(record), title_of(record), float(record.get("_value")), low, high)
    if found is not None and found.numBins() and hasattr(found, "isUniform"):
        made.setBinning(found)
    made.setError(float(record.get("_error")))  # -1 for none, as RooRealVar keeps it
    made.setAsymError(float(record.get("_asymErrLo")), float(record.get("_asymErrHi")))
    shared = record.get("_sharedProp")
    if shared is not None:
        made._shared = _shared_binnings(builder, shared)
    return made


def _shared_binnings(builder: Builder, record: Streamed) -> SharedBinnings:
    identity = record.get("_uuid")
    key = tuple(tuple(identity.m[name]) if name == "fNode" else identity.m[name]
                for name in UUID_FIELDS) if identity is not None else NULL_IDENTITY
    if key == NULL_IDENTITY:
        return SharedBinnings(_named_binnings(record))
    if key not in builder.shared_binnings:
        existing = PROPERTIES.get(key)
        builder.shared_binnings[key] = (existing if existing is not None else
                                        SharedBinnings(_named_binnings(record), key))
    return builder.shared_binnings[key]


def _named_binnings(record: Streamed) -> dict[str, Any]:
    alt = record.get("_altBinning")
    if isinstance(alt, dict):
        return {str(name): binning(other) for name, other in alt.items()}
    if not isinstance(alt, Streamed):
        return {}
    return {name_of(other): binning(other) for other in alt.get("items") or ()}


@maker("RooConstVar")
def _const_var(builder: Builder, record: Streamed) -> Any:
    from ..variables import RooConstVar

    return RooConstVar(name_of(record), title_of(record), float(record.get("_value")))


def _category_label(raw: Any) -> str:
    """A ``RooCatType``'s label: a C string held as a ``char[256]`` run."""
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return ""
    end = raw.index(0) if 0 in raw else len(raw)
    return bytes(int(value) & 0xFF for value in raw[:end]).decode("utf-8", "surrogateescape")


@maker("RooCategory")
def _category(builder: Builder, record: Streamed) -> Any:
    from ..categories import RooCategory

    if record.get("_rangesPointerForIO"):
        raise _errors.unsupported_error(
            "Reading workspace category named ranges is not implemented. "
            "Use a category without named ranges instead of losing its range definitions."
        )
    made = RooCategory(name_of(record), title_of(record))
    states = record.get("_stateNames") or {}
    types = record.get("_types")
    if states:
        ordered = record.get("_insertionOrder") or sorted(
            states, key=lambda label: states[label]
        )
        for label in ordered:
            made.defineType(str(label), int(states[label]))
        made.setIndex(int(record.get("_currentIndex")))
    elif isinstance(types, Streamed):
        for item in types.get("items") or ():
            if isinstance(item, Streamed):
                made.defineType(_category_label(item.get("_label")), int(item.get("_value")))
        current = record.get("_value")
        if isinstance(current, Streamed):
            made.setIndex(int(current.get("_value")))
    return made
