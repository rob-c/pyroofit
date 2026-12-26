"""Reading a standalone RooFit key, and the older layouts ROOT wrote for it."""

from __future__ import annotations

from typing import Any

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.io import collections, variables  # noqa: F401 - registers the makers
from pyroofit.io.build import Builder
from pyroofit.io.schema import members
from pyroofit.io.stream import Streamed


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
