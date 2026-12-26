"""Which event a dataset's variables are left on, as a ROOT 6.40.04 macro printed it."""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.data.store import RooAbsDataStore, RooVectorDataStore
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.variables import RooRealVar, RooStringVar


def row(data: Any) -> tuple[float, float, float]:
    return (data.get()[0].getVal(), data.get()[1].getVal(), data.weight())


@pytest.fixture
def data() -> RooDataSet:
    x, y = RooRealVar("x", "x", 0.0, -10.0, 10.0), RooRealVar("y", "y", 20.0, 0.0, 40.0)
    w = RooRealVar("w", "w", 2.5, 0.0, 10.0)
    made = RooDataSet("d", "d", [x, y, w], WeightVar="w")
    assert row(made) == (0.0, 20.0, 2.5)  # an empty one's weight is its variable's value
    for index in range(1, 5):
        x.setVal(index)
        y.setVal(10 + index)
        made.add([x, y], 1.0 + index / 2)
    return made


def test_adding_an_event_loads_its_values_and_not_its_weight(data: RooDataSet) -> None:
    assert row(data) == (4.0, 14.0, 2.5)
    data.get(1)
    assert row(data) == (2.0, 12.0, 2.0)
    assert data.weightSquared() == 4.0


class _UnguardedWeights(RooDataSet):
    """A dataset that notices a row read rebuilding the weight arrays."""

    def weights(self) -> Any:
        raise AssertionError("reading a row rebuilt the weights")


def test_reading_a_row_of_an_unweighted_dataset_does_not_rebuild_its_weights() -> None:
    x = RooRealVar("x", "x", 0.0, -10.0, 10.0)
    made = _UnguardedWeights("d", "d", [x])
    for value in (1.0, 2.0):
        x.setVal(value)
        made.add([x])
    made.get(1)
    assert (made.weight(), made.weightSquared()) == (1.0, 1.0)


def test_reducing_leaves_both_datasets_on_the_last_event_each_saw(data: RooDataSet) -> None:
    assert row(data.reduce("x<3")) == (2.0, 12.0, 2.0)
    assert row(data) == (4.0, 14.0, 3.0)


def test_reducing_a_range_of_events_stops_at_its_last(data: RooDataSet) -> None:
    assert row(data.reduce(EventRange=(0, 1))) == (1.0, 11.0, 1.5)
    assert row(data) == (1.0, 11.0, 1.5)


def test_reducing_to_nothing_keeps_the_event_that_was_loaded(data: RooDataSet) -> None:
    data.get(1)
    assert row(data.reduce("x>100")) == (2.0, 12.0, 2.0)
    assert row(data) == (4.0, 14.0, 3.0)


def test_importing_and_appending_leave_both_on_their_last_events(data: RooDataSet) -> None:
    data.get(0)
    made = RooDataSet("i", "i", list(data.get()), Import=data, WeightVar="w")
    assert row(made)[:2] == (4.0, 14.0)
    assert row(data) == (4.0, 14.0, 3.0)
    data.get(0)
    made.append(data)
    assert row(made)[:2] == row(data)[:2] == (4.0, 14.0)


def test_filling_a_binned_dataset_reads_the_events_to_their_end(data: RooDataSet) -> None:
    data.get(0)
    made = RooDataHist("h", "h", [data.get()[0]], data)
    assert row(data) == (4.0, 14.0, 3.0)
    made.get(0)
    made.reduce("x>0")
    assert made.get()[0].getVal() == pytest.approx(9.9)  # the last of a hundred bins


def test_generated_variables_are_marked_as_copies_from_a_snapshot() -> None:
    x = RooRealVar("x", "x", 0.0, -10.0, 10.0)
    pdf = RooGaussian("g", "g", x, RooRealVar("m", "m", 0.0), RooRealVar("s", "s", 1.0))
    assert pdf.generate([x], 3).get()[0].getAttribute("SnapShot_ExtRefClone")
    assert not RooDataSet("d", "d", [x]).get()[0].getAttribute("SnapShot_ExtRefClone")


def test_a_bin_number_reads_its_weight_and_squared_weight_without_coordinates() -> None:
    x = RooRealVar("x", "x", 0.0, 3.0)
    x.setBins(3)
    made = RooDataHist("dh", "dh", [x])
    made.set(0, 10.0, 5.0)
    made.set(1, 20.0, 15.0)
    assert (made.weight(0), made.weight(1)) == (10.0, 20.0)
    assert (made.weightSquared(0), made.weightSquared(1)) == (25.0, 225.0)
    made.get(2)
    assert made.weight() == 0.0


def test_importing_binned_weights_keeps_each_bins_weight_square() -> None:
    x = RooRealVar("x", "x", 0.0, 3.0)
    x.setBins(3)
    hist = RooDataHist("dh", "dh", [x])
    hist.set(0, 10.0, 5.0)
    hist.set(1, 20.0, 15.0)
    made = RooDataSet("ds", "ds", [x], Import=hist)
    made.get(1)
    assert (made.weight(), made.weightSquared()) == (20.0, 225.0)


def test_appending_preserves_imported_weight_squares() -> None:
    x = RooRealVar("x", "x", 0.0, 3.0)
    x.setBins(3)
    hist = RooDataHist("dh", "dh", [x])
    hist.set(0, 10.0, 5.0)
    hist.set(1, 20.0, 15.0)
    first = RooDataSet("first", "first", [x], Import=hist)
    second = RooDataSet("second", "second", [x], Import=hist)
    first.append(second)
    first.get(4)
    assert (first.weight(), first.weightSquared()) == (20.0, 225.0)


def test_a_weight_variable_marked_store_error_keeps_the_events_weight_error() -> None:
    x, weight = RooRealVar("x", "x", 0.0, 10.0), RooRealVar("weight", "weight", 1.0)
    made = RooDataSet("d", "d", [x, weight], WeightVar=weight, StoreError=weight)
    x.setVal(3.0)
    made.add([x], 2.0, 0.3)
    made.get(0)
    assert made.weightError() == pytest.approx(0.3)
    assert made.weightError(2) == pytest.approx(0.3)
    assert made.weightSquared() == pytest.approx(0.09)


def test_a_weight_error_without_store_error_is_not_kept() -> None:
    x, weight = RooRealVar("x", "x", 0.0, 10.0), RooRealVar("weight", "weight", 1.0)
    made = RooDataSet("d", "d", [x, weight], WeightVar=weight)
    made.add([x], 2.0, 0.3)
    made.get(0)
    assert made.weightError() == 0.0
    assert made.weightSquared() == pytest.approx(4.0)


def test_splitting_keeps_each_states_weight_errors_and_names() -> None:
    from pyroofit.categories import RooCategory

    x = RooRealVar("x", "x", 0.0, 10.0)
    cat = RooCategory("cat", "cat", {"a": 0, "b": 1})
    weight = RooRealVar("weight", "weight", 1.0)
    made = RooDataSet("d", "d", [x, cat, weight], WeightVar=weight, StoreError=weight)
    cat.setLabel("a")
    made.add([x, cat], 2.0, 0.3)
    parts = made.split(cat, True)
    assert [one.GetName() for one in parts] == ["d_a", "d_b"]
    assert parts[0].numEntries() == 1 and parts[1].numEntries() == 0
    parts[0].get(0)
    assert parts[0].weightError() == pytest.approx(0.3)
    assert parts[0].weight() == pytest.approx(2.0)
    assert parts[0].get()[0].getVal() == pytest.approx(5.0)


def test_store_hands_back_the_variables_loaded_from_the_last_event() -> None:
    x = RooRealVar("x", "x", 0.0, 10.0)
    made = RooDataSet("d", "d", [x])
    x.setVal(4.0)
    made.add([x])
    x.setVal(7.0)
    made.add([x])
    view = made.store()
    made.get(0)
    assert view.get()[0].getVal() == pytest.approx(4.0)
    assert isinstance(view, RooVectorDataStore)
    assert isinstance(view, RooAbsDataStore)
    assert view.ClassName() == "RooVectorDataStore"
    assert (view.GetName(), view.GetTitle()) == ("d", "d")


def test_a_string_variable_keeps_string_events_and_is_copied_with_the_dataset() -> None:
    name = RooStringVar("str", "test string", "")
    data = RooDataSet("data", "data", name)
    data.convertToTreeStore()
    name._assign("str1")
    data.add(name)
    name._assign("str2")
    data.add(name)
    assert data.get(0).getStringValue("str") == "str1"
    assert data.get(1).getStringValue("str") == "str2"
    clone = RooDataSet(data)
    assert clone.get(0).getStringValue("str") == "str1"
    assert clone.get(1).getStringValue("str") == "str2"
    assert data.get(0).getStringValue("missing", "fallback") == "fallback"
    assert data.get(0)["str"].can_hold("x") and data.get(0)["str"].value_text("x") == "x"
    assert data.get(0)["str"].isDerived() is False


def test_a_dataset_is_only_on_the_heap_when_it_was_built_with_new() -> None:
    data = RooDataSet("d", "d")
    assert data.IsOnHeap() is False
    data._cxx_on_heap = True
    assert data.IsOnHeap() is True
