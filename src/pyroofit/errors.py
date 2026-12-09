"""Exception hierarchy and host-override seam for ``pyroofit``."""

from __future__ import annotations

__all__ = [
    "RooFitError",
    "FormatError",
    "UnsupportedFeatureError",
    "use_error_types",
    "format_error",
    "format_error_type",
    "unsupported_error",
]


class RooFitError(Exception):
    """Base exception for ``pyroofit`` statistical modelling operations."""


class FormatError(RooFitError):
    """Raised when a workspace, HS3 JSON, or streamed RooFit record is malformed."""


class UnsupportedFeatureError(RooFitError):
    """Raised when an unsupported RooFit, RooStats, or HistFactory feature is requested."""


_FORMAT_ERROR: type[Exception] = FormatError
_UNSUPPORTED_ERROR: type[Exception] = UnsupportedFeatureError


def use_error_types(
    format_error_type: type[Exception] | None = None,
    unsupported_error_type: type[Exception] | None = None,
) -> None:
    """Install host exception classes raised by ``pyroofit``."""
    global _FORMAT_ERROR, _UNSUPPORTED_ERROR
    if format_error_type is not None:
        _FORMAT_ERROR = format_error_type
    if unsupported_error_type is not None:
        _UNSUPPORTED_ERROR = unsupported_error_type


def format_error_type() -> type[Exception]:
    """Return the active format-error exception class (for ``except`` clauses)."""
    return _FORMAT_ERROR


def format_error(message: str) -> Exception:
    """Construct the active format-error exception with ``message``."""
    return _FORMAT_ERROR(message)


def unsupported_error(message: str) -> Exception:
    """Construct the active unsupported-feature exception with ``message``."""
    return _UNSUPPORTED_ERROR(message)
