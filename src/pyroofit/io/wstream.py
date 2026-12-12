"""RooFit's object identities are mapped before their members can point back at them."""

from __future__ import annotations

import struct
from typing import Any

from pyroofit.hooks import WBuffer

from .layouts import LAYOUTS, descriptions
from .stream import BASIC, MEMBER_WISE, NAMED, Streamed, _clean, _template


def checksum(classname: str) -> int:
    """The checksum ROOT gives a class, from its description: the number after its name."""
    version = LAYOUTS[classname][0]
    raw = descriptions()[(classname, version)]
    at = raw.index(classname.encode()) + len(classname) + 1  # past the name and an empty title
    return int.from_bytes(raw[at:at + 4], "big")


class Foreign(Streamed):
    """An object of a class the host writes: its bytes, and the classes they describe."""

    __slots__ = ("data", "described")

    def __init__(self, cls: str, data: bytes, described: tuple[str, ...]) -> None:
        super().__init__(cls)
        self.data = data
        self.described = described


class Writer:
    """One key's object graph, counting references from the key's header."""

    def __init__(self, keylen: int) -> None:
        self.buf = WBuffer()
        self.keylen = keylen
        self.objects: dict[int, int] = {}
        #: The classes written, which the file is to describe.
        self.used: set[str] = set()
        #: Those the host's writer wrote, and describes.
        self.described: dict[str, None] = {}

    def number(self, letter: str, value: Any) -> None:
        self.buf.raw(struct.pack(">" + letter, value))

    def tobject(self, value: dict[str, int]) -> None:
        self.buf.u16(1)
        self.buf.u32(value.get("fUniqueID", 0))
        bits = value.get("fBits", 0)
        self.buf.u32(bits)
        if bits & (1 << 4):
            self.buf.u16(value.get("pid", 0))

    def tnamed(self, value: dict[str, Any]) -> None:
        at = self.buf.start(1)
        self.tobject(value.get("TObject", {}))
        self.buf.string(value["fName"])
        self.buf.string(value["fTitle"])
        self.buf.end(at)

    def pointer(self, value: Streamed | None) -> None:
        if value is None:
            self.buf.u32(0)
        elif id(value) in self.objects:
            self.buf.u32(self.objects[id(value)])
        else:
            at = self.buf.tag(value.cls)
            self.objects[id(value)] = at + self.keylen + 2
            self.object(value, value.cls)
            self.buf.end(at)

    def object(self, value: Streamed, classname: str) -> None:
        from .wcustom import CUSTOM, WHOLE

        if isinstance(value, Foreign):
            self.buf.raw(value.data)
            self.described.update(dict.fromkeys(value.described))
            return
        self.used.add(classname)
        if classname in WHOLE:
            WHOLE[classname](self, value)
            return
        at = self.buf.start(LAYOUTS[classname][0])
        custom = CUSTOM.get(classname)
        if custom is not None:
            custom(self, value)
        else:
            for name, kind, typename, _length in LAYOUTS[classname][1]:
                self.member(name, kind, typename, value.m[name])
        self.buf.end(at)

    def member(self, name: str, kind: int, typename: str, value: Any) -> None:
        if kind == 0:
            self.object(value, name)
        elif kind == 66:
            self.tobject(value)
        elif kind == 67:
            self.tnamed(value)
        elif kind in BASIC:
            self.number(BASIC[kind], value)
        elif kind - 20 in BASIC:
            for number in value:
                self.number(BASIC[kind - 20], number)
        elif kind - 40 in BASIC:  # an array its counter sizes: a marker, then any there are
            self.buf.u8(1 if len(value) else 0)
            self.buf.raw(struct.pack(f">{len(value)}{BASIC[kind - 40]}", *value))
        else:
            self._held_member(kind, typename, value)

    def _held_member(self, kind: int, typename: str, value: Any) -> None:
        if kind == 65:
            self.buf.string(value)
        elif kind in (61, 62, 63):
            self.object(value, typename.rstrip("*"))
        elif kind in (64, 69):
            self.pointer(value)
        else:
            self.container(typename, value)

    def container(self, typename: str, value: Any) -> None:
        text = _clean(typename)
        head, args = _template(text)
        pairs = head == "vector" and args[0].startswith("pair<")
        at = self.buf.start(10 | (MEMBER_WISE if pairs else 0))
        if text in ("string", "TString"):
            self.buf.string(value)
        elif pairs:
            self.fieldwise(args[0], value)
        else:
            self.buf.u32(len(value))
            if args[0] in NAMED and len(args) == 1:
                self.buf.raw(struct.pack(f">{len(value)}{NAMED[args[0]]}", *value))
            elif head in ("map", "unordered_map", "multimap"):
                for key, item in value.items():
                    self.one(args[0], key)
                    self.one(args[1], item)
            else:
                for item in value:
                    self.one(args[0], item)
        self.buf.end(at)

    def fieldwise(self, pair: str, value: Any) -> None:
        """A vector of pairs: every first and then every second, as ROOT writes one.

        A pair has no version of its own, so its checksum stands where that would be; the
        strings of a block are in a record of their own.
        """
        self.used.add(pair)
        self.buf.raw(struct.pack(">hII", 0, checksum(pair), len(value)))
        for typename, block in zip(_template(pair)[1], zip(*value, strict=True), strict=False):
            at = self.buf.start(10) if typename in ("string", "TString") else None
            for item in block:
                self.one(typename, item)
            if at is not None:
                self.buf.end(at)

    def one(self, typename: str, value: Any) -> None:
        if typename in NAMED:
            self.number(NAMED[typename], value)
        elif typename in ("string", "TString"):
            self.buf.string(value)
        elif typename.endswith("*"):
            self.pointer(value)
        else:
            self.object(value, typename)
