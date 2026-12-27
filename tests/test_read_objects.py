"""Reading a standalone RooFit key, and the older layouts ROOT wrote for it."""

from __future__ import annotations

import struct
from typing import Any

import pytest

from pyroofit import errors as _errors
from pyroofit.categories import RooCategory
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.io import collections, custom, models, variables  # noqa: F401 - readers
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

    def _span(self, size: int) -> int:
        start = self.pos
        self.pos += size
        return start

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


def test_a_rooargset_with_a_linked_list_reads_the_linked_members() -> None:
    linked = Streamed("RooLinkedList")
    linked.m["items"] = [_real_var("x", None)]
    record = Streamed("RooArgSet")
    record.m.update(_list=linked, _name="OldSet")
    made = Builder().node(record)
    assert made.names() == ["x"]


def test_an_old_prod_pdf_reads_its_normalisation_sets_from_a_linked_list() -> None:
    from pyroofit.pdfs.basic import RooUniform
    from pyroofit.variables import RooRealVar

    x = RooRealVar("x", "x", 0.0, 1.0)
    pdf = RooUniform("u", "", x)
    factors: list[Any] = [pdf]

    class _Builder(Builder):
        def listed(self, record: Streamed, member: str) -> list[Any]:
            return factors

    record = Streamed("RooProdPdf")
    record.m.update(TNamed={"fName": "p", "fTitle": ""}, _pdfList=Streamed("RooListProxy"))
    sets = Streamed("RooLinkedList")
    nset = Streamed("RooArgSet")
    nset.m["_list"] = []
    sets.m["items"] = [nset]
    record.m["_pdfNSetList"] = sets
    made = _Builder().node(record)
    assert made.GetName() == "p"
    assert list(made.pdfs) == [pdf]


def test_a_member_wise_vector_of_roocattype_reads_its_value_column() -> None:
    body = struct.pack(">Hi", 8, 2)
    body += struct.pack(">HII", 1, 0, 0) * 2
    body += struct.pack(">ii", 0, 1)
    body += b"\0" * (256 * 2)
    made = Reader(_Wire(_record(0x400a, body)), {}).container("vector<RooCatType>")
    assert made == [0, 1]


def test_a_member_wise_vector_with_a_checksum_version_still_reads_its_values() -> None:
    body = struct.pack(">HIi", 0, 0x1234, 1) + struct.pack(">HII", 1, 0, 0)
    body += struct.pack(">i", 7) + b"\0" * 256
    made = Reader(_Wire(_record(0x400a, body)), {}).container("vector<RooCatType>")
    assert made == [7]


def test_a_member_wise_container_other_than_roocattype_is_refused() -> None:
    with pytest.raises(_errors.UnsupportedFeatureError, match="field by field"):
        Reader(_Wire(_record(0x400a, b"")), {}).container("vector<int>")


def test_an_unsupported_container_is_named_with_its_template_arguments() -> None:
    with pytest.raises(_errors.UnsupportedFeatureError, match=r"pair<int,int> is not a container"):
        Reader(_Wire(_record(1, b"")), {}).container("pair<int,int>")


@pytest.mark.parametrize(
    ("classname", "version", "retired"),
    [
        ("RooAbsArg", 6, ("_cacheList", "_eocache")),
        ("RooAbsCategory", 1, ("_types", "_value")),
        ("RooAbsCategory", 2, ("_types", "_value")),
        ("RooAbsCategory", 3, ("_treeVar",)),
        ("RooAbsPdf", 4, ("_normMgr",)),
        ("RooConstVar", 1, ("_value",)),
        ("RooDataHist", 4, ("_curSumW2", "_curVolume", "_realVars")),
        ("RooProdPdf", 4, ("_cacheMgr",)),
        ("RooProduct", 2, ("_cacheMgr",)),
        ("RooRealSumPdf", 3, ("_haveLastCoef", "_normIntMgr")),
        ("RooSimultaneous", 2, ("_partIntMgr",)),
        ("RooVectorDataStore", 2, ("_curWgt", "_nEntries")),
        ("RooVectorDataStore", 3, ("_curWgt", "_weights")),
        ("RooVectorDataStore", 4, ("_curWgt", "_weights")),
        ("RooVectorDataStore", 5, ("_weights",)),
        ("ParamHistFunc", 5, ("_binMap", "_ownedList")),
        ("RooStats::ModelConfig", 4, ("fRefWS", "fWSName")),
        ("RooStats::ModelConfig", 6, ("fRefWS", "fWSName")),
    ],
)
def test_older_layouts_allow_the_members_their_versions_retired(
    classname: str, version: int, retired: tuple[str, ...]
) -> None:
    record = Streamed(classname)
    record.version = version
    record.m.update(dict.fromkeys(retired))
    members(record)


def _category_type(label: str, value: int) -> Streamed:
    made = Streamed("RooCatType")
    made.m.update(_label=[ord(char) for char in label] + [0], _value=value)
    return made


def _category_with_ranges(name: str, shared: Streamed | None) -> Streamed:
    record = Streamed("RooCategory")
    tlist = Streamed("TList")
    tlist.m.update(fName="evens", items=[_category_type("two", 1), _category_type("four", 3)])
    linked = Streamed("RooLinkedList")
    linked.m["items"] = [tlist]
    props = Streamed("RooCategorySharedProperties")
    props.m.update(RooSharedProperties=shared, _altRanges=linked)
    record.m.update(
        TNamed={"fName": name, "fTitle": name},
        _stateNames={"one": 0, "two": 1, "three": 2, "four": 3},
        _insertionOrder=["one", "two", "three", "four"],
        _currentIndex=2,
        RooCategorySharedProperties=props,
    )
    return record


def test_a_legacy_category_prop_keeps_one_shared_range_map_by_uuid() -> None:
    identity = Streamed("TUUID")
    identity.m.update(fTimeLow=7, fTimeMid=0, fTimeHiAndVersion=0,
                      fClockSeqHiAndReserved=0, fClockSeqLow=0, fNode=[1, 2, 3, 4, 5, 6])
    shared = Streamed("RooSharedProperties")
    shared.m["_uuid"] = identity
    first = Builder().node(_category_with_ranges("cat", shared))
    second = Builder().node(_category_with_ranges("other", shared))
    assert first._ranges is second._ranges
    assert first._ranges["evens"] == ["two", "four"]
    first.addToRange("evens", "three")
    assert second.isStateInRange("evens", "three")
    assert second.hasRange("evens") and not second.hasRange("odds")


def test_a_v3_category_reads_its_range_indices_and_shares_them_by_name() -> None:
    def record() -> Streamed:
        made = Streamed("RooCategory")
        made.m.update(
            TNamed={"fName": "cat", "fTitle": "cat"},
            _stateNames={"one": 0, "two": 1},
            _insertionOrder=["one", "two"],
            _currentIndex=1,
            _rangesPointerForIO={"odds": [1]},
        )
        return made

    first = Builder().node(record())
    second = Builder().node(record())
    assert first._ranges is second._ranges
    assert first._ranges == {"odds": ["two"]}
    assert first.isStateInRange("odds", "two") and not first.isStateInRange("odds", "one")
