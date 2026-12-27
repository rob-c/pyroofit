"""ASUM builds a weighted sum of amplitudes, and a dataset Clone owns its events."""

from __future__ import annotations

import pytest

from pyroofit.data.dataset import RooDataSet
from pyroofit.pdf import CAN_BE_EXTENDED, CAN_NOT_BE_EXTENDED
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def test_asum_builds_a_real_sum_pdf_of_amplitudes_and_coefficients() -> None:
    w = RooWorkspace("ws", "ws")
    w.factory("Gaussian::g(x[-5,5],0,1)")
    w.factory("Uniform::u(x)")
    w.factory("ASUM::model(s[2]*g,b[1]*u)")
    model = w.pdf("model")
    assert isinstance(model, RooRealSumPdf)
    assert model.extendMode() == CAN_BE_EXTENDED
    assert [one.GetName() for one in model.funcs] == ["g", "u"]
    assert [one.GetName() for one in model.coefs] == ["s", "b"]
    assert model.getVal() == pytest.approx(2.0 * w.pdf("g").getVal() + w.pdf("u").getVal())


def test_asum_with_one_amplitude_left_out_takes_the_rest_as_its_coefficient() -> None:
    w = RooWorkspace("ws", "ws")
    w.factory("Gaussian::g(x[-5,5],0,1)")
    w.factory("Uniform::u(x)")
    w.factory("ASUM::model(s[0.2]*g,u)")
    model = w.pdf("model")
    assert model.extendMode() == CAN_NOT_BE_EXTENDED
    assert [one.GetName() for one in model.coefs] == ["s"]
    expected = 0.2 * w.pdf("g").getVal() + 0.8 * w.pdf("u").getVal()
    assert model.getVal() == pytest.approx(expected)


def test_a_dataset_clone_owns_its_events_and_keeps_the_weights() -> None:
    x = RooRealVar("x", "x", 0, 10)
    weight = RooRealVar("w", "w", 1.0)
    data = RooDataSet("d", "d", [x, weight], WeightVar=weight)
    for value, mass in ((1.0, 2.0), (4.0, 3.0)):
        x.setVal(value)
        weight.setVal(mass)
        data.add([x, weight], weight=mass)
    clone = data.Clone("copy")
    assert clone.GetName() == "copy"
    assert list(clone.column("x")) == [1.0, 4.0]
    assert list(clone.weights()) == [2.0, 3.0]
    add = RooDataSet("more", "more", [x, weight], WeightVar=weight)
    x.setVal(7.0)
    weight.setVal(5.0)
    add.add([x, weight], weight=5.0)
    clone.append(add)
    assert clone.numEntries() == 3
    assert data.numEntries() == 2
    assert list(data.column("x")) == [1.0, 4.0]
    assert data.isWeighted() and clone.isWeighted()
