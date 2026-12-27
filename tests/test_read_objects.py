"""Reading a standalone RooFit key, and the older layouts ROOT wrote for it."""

from __future__ import annotations

import struct
from typing import Any

from pyroofit.categories import RooCategory
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.io import collections, custom, variables  # noqa: F401 - registers the readers
from pyroofit.io.build import Builder
from pyroofit.io.schema import members
from pyroofit.io.stream import Reader, Streamed


def _real_var(name: str, alt: Any) -> Streamed:
    record = Streamed("RooRealVar")
    record.m.update(
        TNamed={"fName": name, "fTitle": ""},
        _value=1.0,
        _error=-1.0,
        _asymErrLo=1.0,
        _asymErrHi=-1.0,
        _binning=None,
        _sharedProp=alt,
    )
    return record


def _arg_set(var: Streamed) -> Streamed:
    record = Streamed("RooArgSet")
    record.m.update(_list=[var], _name="SetWithX")
    return record


def test_a_rooargset_maker_builds_the_set_and_its_variable() -> None:
    made = Builder().node(_arg_set(_real_var("x", None)))
    assert isinstance(made, RooArgSet)
    assert made.names() == ["x"]


def test_a_rooarglist_maker_builds_the_list_and_its_variable() -> None:
    record = _arg_set(_real_var("x", None))
    record.cls = "RooArgList"
    made = Builder().node(record)
    assert isinstance(made, RooArgList)
    assert made.names() == ["x"]


def test_an_old_shared_properties_linked_list_yields_its_named_binnings() -> None:
    binning = Streamed("RooBinning")
    binning.m.update(
        TNamed={"fName": "sharedBinning", "fTitle": ""},
        _xlo=-5.0,
        _xhi=10.0,
        _ownBoundLo=True,
        _ownBoundHi=True,
        _boundaries=[-5.0, 5.0, 10.0],
    )
    linked = Streamed("RooLinkedList")
    linked.m["items"] = [binning]
    shared = Streamed("RooRealVarSharedProperties")
    shared.m.update(_uuid=None, _altBinning=linked)
    made = Builder().node(_arg_set(_real_var("x", shared)))["x"]
    assert made.getBinning("sharedBinning").lowBound() == -5.0
    assert made.getBinning("sharedBinning").binWidth(0) == 10.0


def test_a_rooabsarg_version_seven_allows_the_two_retired_cache_fields() -> None:
    record = Streamed("RooAbsArg")
    record.version = 7
    record.m.update(_cacheList=[], _eocache=None)
    members(record)


def test_a_rooabsarg_version_eight_allows_the_last_retired_cache_field() -> None:
    record = Streamed("RooAbsArg")
    record.version = 8
    record.m["_eocache"] = None
    members(record)


class _Wire:
    """The bytes of a hand-written streamer, read as ``pyrootfile.buffer.Buffer`` does."""

    def __init__(self, data: bytes) -> None:
        self.data, self.pos, self.offset, self.refs = data, 0, 0, {}

    def take(self, size: int) -> bytes:
        found = self.data[self.pos : self.pos + size]
        self.pos += size
        return found

    def u16(self) -> int:
        return int(struct.unpack(">H", self.take(2))[0])

    def u32(self) -> int:
        return int(struct.unpack(">I", self.take(4))[0])

    def i32(self) -> int:
        return int(struct.unpack(">i", self.take(4))[0])

    def string(self) -> str:
        length = self.take(1)[0]
        if length == 255:
            length = self.i32()
        return self.take(length).decode("utf-8")

    def header(self) -> tuple[int, int | None]:
        start = self.pos
        count = self.u32()
        end = self.pos + (count & ~0x40000000) if count & 0x40000000 else None
        if end is None:
            self.pos = start
        return self.u16(), end

    def resume(self, end: int | None) -> None:
        if end is not None:
            self.pos = end


def _record(version: int, body: bytes) -> bytes:
    return struct.pack(">IH", 0x40000000 | (2 + len(body)), version) + body


def test_a_tref_is_its_tobject_then_a_pid_or_a_uuid_string() -> None:
    uuid_bits = struct.pack(">HII", 1, 0, 1 << 5) + b"\x06uuid-1"
    made = Reader(_Wire(uuid_bits), {}).fill(Streamed("TRef"), "TRef")
    assert made.m["TObject"]["fBits"] == 1 << 5
    assert made.m["uuid"] == "uuid-1" and "pidf" not in made.m
    pid_bits = struct.pack(">HIIH", 1, 0, 0, 7)
    made = Reader(_Wire(pid_bits), {}).fill(Streamed("TRef"), "TRef")
    assert made.m["TObject"]["fBits"] == 0 and made.m["pidf"] == 7


def test_an_objarray_is_its_version_gated_header_name_and_pointers() -> None:
    tobject = struct.pack(">HII", 1, 0, 0)
    body3 = tobject + b"\x03arr" + struct.pack(">iiI", 1, 0, 0)
    made = Reader(_Wire(_record(3, body3)), {}).fill(Streamed("TObjArray"), "TObjArray")
    assert made.version == 3 and made.m["fName"] == "arr"
    assert made.m["fLowerBound"] == 0 and made.m["items"] == [None]
    made = Reader(_Wire(_record(1, struct.pack(">ii", 0, 0))), {}).fill(
        Streamed("TObjArray"), "TObjArray"
    )
    assert made.version == 1 and made.m["fName"] == "" and "TObject" not in made.m


def test_a_category_without_state_names_reads_its_types() -> None:
    record = Streamed("RooCategory")
    first = Streamed("RooCatType")
    first.m.update(_label=[65, 0], _value=0)
    second = Streamed("RooCatType")
    second.m.update(_label=[65, 98, 0], _value=1)
    types = Streamed("TObjArray")
    types.m["items"] = [first, second]
    current = Streamed("RooCatType")
    current.m["_value"] = 1
    record.m.update(
        TNamed={"fName": "c", "fTitle": "c"},
        _types=types,
        _value=current,
    )
    made = Builder().node(record)
    assert isinstance(made, RooCategory)
    assert (made.getLabel(), made.getIndex()) == ("Ab", 1)


def test_an_older_model_config_may_carry_its_retired_workspace_members() -> None:
    record = Streamed("RooStats::ModelConfig")
    record.version = 6
    record.m.update(fRefWS=None, fWSName="ws")
    members(record)
