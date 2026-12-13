"""The XML under HistFactory's ``ConfigParser``: a document's elements, read leniently.

The documents name a DTD, ``HistFactorySchema.dtd``, but ROOT's parser does not
hold them to it: one that is missing, or an attribute the DTD requires and the
document lacks, passes there and passes here. What is wrong is found by the
parser above, element by element - and said in its words, not libxml2's.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Mapping
from typing import Any, NoReturn
from xml.dom import minidom
from xml.parsers.expat import ExpatError, errors

from pyroofit.messages import ERROR, INFO

from .model import _hf
from .systematics import HistFactoryError

__all__ = [
    "INFORMED",
    "attributes",
    "children",
    "document",
    "number",
    "refuse",
    "set_from",
    "text",
    "words",
]

#: What C++'s ``stream >> double`` takes from the front of a string.
NUMBER = re.compile(r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


class _Informed:
    """``oocoutI(nullptr, HistFactory)`` as a stream: what is printed to it is one message."""

    def write(self, text: str) -> None:
        _hf(INFO, text.removesuffix("\n"))


#: Where each object read is printed.
INFORMED = _Informed()


def refuse(message: str) -> NoReturn:
    """``cxcoutEHF << message``, then ``hf_exc``: the configuration cannot be built."""
    _hf(ERROR, message)
    raise HistFactoryError(f"HistFactory - {message.strip()}")


def document(path: str) -> Any:
    """The root element of the XML file at ``path`` - ``None``, and why on the standard error,
    for one that is not there or is not XML."""
    try:
        return minidom.parse(path).documentElement
    except OSError as why:
        reason = os.strerror(why.errno or 0)
        sys.stderr.write(f'I/O warning : failed to load "{path}": {reason}\n')
    except ExpatError as why:
        sys.stderr.write(f"{path}:{why.lineno}: parser error : {errors.messages[why.code]}\n")
    return None


def attributes(node: Any) -> list[tuple[str, str]]:
    """An element's attributes, in the order they are written: a later one sees an earlier's."""
    return [(str(name), str(value)) for name, value in node.attributes.items()]


def children(node: Any) -> list[Any]:
    """The elements inside ``node``: its text and its comments say nothing of the model."""
    return [one for one in node.childNodes if one.nodeType == one.ELEMENT_NODE]


def text(node: Any) -> str:
    """The text of an element that needs some: ``TXMLNode::GetText``, its first piece."""
    for one in node.childNodes:
        if one.nodeType == one.TEXT_NODE:
            return str(one.data)
    refuse("Error: node: TXMLNode has no text.")


def words(listed: str) -> list[str]:
    """The names in a list of them: parted by spaces - or backslashes, as ROOT has it."""
    return [one for one in re.split(r"[\\ ]+", listed) if one]


def number(written: str) -> float:
    """``RooFit::Detail::toDouble``: the number a string starts with."""
    found = NUMBER.match(written)
    if found is None:
        raise ValueError(f"Conversion to floating point failed: {written!r} is not a number")
    return float(found[1])


def set_from(node: Any, setters: Mapping[str, Callable[[str], Any]], unknown: str) -> None:
    """Each attribute of ``node`` given to the setter of its name - refused as ``unknown``, and
    the name, if it has none."""
    for name, value in attributes(node):
        setter = setters.get(name)
        if setter is None:
            refuse(unknown + name)
        setter(value)
