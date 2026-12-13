"""The errors a dataset keeps where ``StoreError`` asks, against ``reference/errorcolumns.C``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.dataset import RooDataSet
from pyroofit.io import variables as _makers  # noqa: F401 - registers a variable's maker
from pyroofit.io.build import Builder, name_of
from pyroofit.io.data import _store_errors
from pyroofit.io.wworkspace import workspace as written
from pyroofit.printing import g
from pyroofit.variables import RooRealVar

REFERENCE = Path(__file__).parent / "reference" / "errorcolumns.out"


def _shown(what: str, data: Any) -> list[str]:
    """The lines ``show`` of ``errorcolumns.C`` prints."""
    lines = []
    for i in range(data.numEntries()):
        line = f"{what} {i}"
        for one in data.get(i):
            errors = ([one.getError()] if one.getAttribute("StoreError") else
                      [one.getAsymErrorLo(), one.getAsymErrorHi()])  # fmt: skip
            line += f" {one.GetName()} " + " ".join(g(v) for v in (one.getVal(), *errors))
        lines.append(line)
    return lines


def _variables() -> list[RooRealVar]:
    x, y, z = (RooRealVar(name, "", -100, 100) for name in "xyz")
    x.setAttribute("StoreError")
    y.setAttribute("StoreAsymError")
    z.setAttribute("StoreError")
    return [x, y, z]


def _filled() -> tuple[list[RooRealVar], RooDataSet, RooDataSet, RooDataSet]:
    x, y, z = held = _variables()
    data, other = RooDataSet("data", "", [x, y]), RooDataSet("other", "", [x, y])
    beside = RooDataSet("beside", "", [z])
    for i in range(4):
        for one, start in zip(held, (0, 10, 20), strict=True):
            one.setVal(i + start)
            one.setError(0.1 * (i + 1))
            one.setAsymError(-0.2 * (i + 1), 0.3 * (i + 1))
        (data if i < 3 else other).add([x, y])
        beside.add([z])
    return held, data, other, beside


def test_the_errors_asked_for_go_where_their_events_go() -> None:
    (x, y, _), data, other, beside = _filled()
    found = _shown("data", data) + _shown("cut", data.reduce("x>0"))
    found += _shown("one", data.reduce([y]))
    imported = RooDataSet("imported", "", [x, y], RooCmdArg("Import", data),
                          RooCmdArg("Cut", "x<2"))  # fmt: skip
    found += _shown("imported", imported)
    data.append(other)
    found += _shown("appended", data)
    copied = RooDataSet("copied", "", [x, y], RooCmdArg("Import", other))
    x.setError(7)
    y.setAsymError(-8, 9)
    copied.add([x, y])
    found += _shown("copied", copied)
    data.merge(beside)
    found += _shown("merged", data)
    data.changeObservableName("x", "t")
    found += _shown("renamed", data)
    assert found == REFERENCE.read_text().splitlines()


def test_events_added_by_the_column_have_the_errors_their_variables_have() -> None:
    (x, _, _), data, _, _ = _filled()
    made = RooDataSet("made", "", [x])
    made.add_columns({"x": [1.0, 2.0]})
    assert _shown("made", made) == ["made 0 x 1 0.4", "made 1 x 2 0.4"]
    plain = RooDataSet("plain", "", [RooRealVar("x", "", -100, 100)], RooCmdArg("Import", data))
    assert plain._errors == {}


def test_a_dataset_is_written_with_the_errors_it_keeps_and_read_back_with_them() -> None:
    _, data, _, _ = _filled()
    data.SetTitle("events")
    data._store_name = ""
    record = written(data, 0).value
    full = {name_of(one.get("_nativeReal")): [len(one.get(m)) for m in ("_vecE", "_vecEL")]
            for one in record.get("_dstore").get("_realfStoreList")}  # fmt: skip
    assert full == {"x": [3, 0], "y": [0, 3]}
    assert not record.get("_dstore").get("_realStoreList")
    back = Builder().node(record)
    assert back.store_names() == ("", "events")
    assert _shown("data", back) == _shown("data", data)


def test_a_full_column_of_a_variable_the_dataset_has_not_is_passed_over() -> None:
    _, data, _, _ = _filled()
    store = written(data, 0).value.get("_dstore")
    assert list(_store_errors(store, data.reduce([data.variable("y")]))) == ["y"]
