"""Attaching and resetting a dataset's buffers leaves the stored columns alone."""

from __future__ import annotations

from pyroofit.collections import RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.variables import RooRealVar


def test_the_buffers_a_batch_attaches_are_the_columns_the_dataset_already_has():
    x = RooRealVar("x", "", -5.0, 5.0)
    data = RooDataSet("d", "d", [x])
    for value in (-2.0, 1.5, 4.0):
        x.setVal(value)
        data.add([x])
    data.attachBuffers(RooArgSet(x))
    data.resetBuffers()
    assert list(data.column("x")) == [-2.0, 1.5, 4.0]
    assert data.numEntries() == 3
