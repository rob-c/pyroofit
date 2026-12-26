"""``RooDataSet::read`` reads a category column as either its label or its state index."""

from __future__ import annotations

from pathlib import Path

from pyroofit.categories import RooCategory
from pyroofit.collections import RooArgList
from pyroofit.data.dataset import RooDataSet
from pyroofit.variables import RooRealVar


def test_a_category_column_takes_labels_and_state_indexes(tmp_path: Path) -> None:
    path = tmp_path / "datasetWithCategory.txt"
    path.write_text("1. One\n2. Two\n3. 3\n")
    x = RooRealVar("x", "x", 0.0, 10.0)
    cat = RooCategory("cat", "cat", {"One": 1, "Two": 2, "Three": 3})
    made = RooDataSet.read(str(path), RooArgList(x, cat))
    assert made.numEntries() == 3
    found = []
    for index in range(3):
        row = made.get(index)
        found.append((row.find("x").getVal(), row.find("cat").getIndex()))
    assert found == [(1.0, 1), (2.0, 2), (3.0, 3)]


def test_an_unknown_category_state_leaves_the_event_out(tmp_path: Path) -> None:
    path = tmp_path / "unknown.txt"
    path.write_text("1. One\n2. Nope\n")
    x = RooRealVar("x", "x", 0.0, 10.0)
    cat = RooCategory("cat", "cat", {"One": 1})
    assert RooDataSet.read(str(path), RooArgList(x, cat)).numEntries() == 1
