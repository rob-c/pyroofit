"""HS3, the High-energy physics Statistics Serialization Standard: a workspace as JSON.

``RooJSONFactoryWSTool`` reads a document into a workspace and writes a workspace as one, with
ROOT's own choices where the standard leaves them: what it has no place for is kept under
``misc.ROOT_internal``, and a document of ROOT's is read back as the workspace it was.
"""

from __future__ import annotations

from .document import DependencyMissingError
from .jsonio import JSONIO, Exporter, ExportKeys, Importer, ImportExpression
from .tool import RooJSONFactoryWSTool

__all__ = [
    "JSONIO",
    "DependencyMissingError",
    "ExportKeys",
    "Exporter",
    "ImportExpression",
    "Importer",
    "RooJSONFactoryWSTool",
]
