"""Bins' edges, centres and widths, and what is made of them, as ROOT 6.40.04 rounds them."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyroofit.binning import RooBinning, RooParamBinning, RooUniformBinning
from pyroofit.data.datahist import RooDataHist
from pyroofit.pdfs.basic import RooUniform
from pyroofit.pdfs.extend import RooExtendPdf
from pyroofit.variables import RooConstVar, RooRealVar
from rootsnumbers import roots


def hexed(*digits: str) -> list[float]:
    return [float.fromhex(one) for one in digits]


def test_a_uniform_binnings_numbers_are_roots_sums() -> None:
    """``xlo + (i + 0.5) w`` and ``xlo + i w``: 37 bins' last two, printed by ROOT."""
    bins = RooUniformBinning(-1.3, 4.7, 37)
    centres = hexed("0x1.1d3b80b11fd3cp+2", "0x1.279c5e18e879dp+2")
    assert [bins.binCenter(35), bins.binCenter(36)] == roots(centres)
    assert list(bins.centres()[-2:]) == roots(centres)
    assert bins.binLow(36) == roots(float.fromhex("0x1.226bef650426cp+2"))
    assert set(bins.widths()) == {float.fromhex("0x1.4c1bacf914c1cp-3")} == {bins.binWidth(3)}
    assert (bins.array()[0], bins.array()[-1], len(bins.array())) == (-1.3, 4.7, 38)


def test_binned_data_are_made_at_the_bins_centres_with_the_bins_one_width() -> None:
    x = RooRealVar("x", "x", -1.3, 4.7)
    x.setBins(37)
    made = RooDataHist("h", "h", [x])
    assert made.column("x")[35] == roots(float.fromhex("0x1.1d3b80b11fd3cp+2"))
    assert set(made.binVolumes()) == {float.fromhex("0x1.4c1bacf914c1cp-3")}


def test_expected_data_of_a_flat_density_weigh_the_same_in_every_bin() -> None:
    """A hundred events in a hundred bins: one each, exactly, as ROOT's Asimov data have."""
    x = RooRealVar("x", "x", 0, 1)
    model = RooExtendPdf("p", "p", RooUniform("u", "u", [x]), RooRealVar("n", "n", 100, 1, 200))
    made = model.generateBinned([x], ExpectedData=True)
    assert set(made.weights()) == {1.0} and made.sumEntries() == 100.0
    assert model.extendedTerm(100.0, 99.9) == roots(-360.51696856545078)


def test_a_run_of_boundaries_is_weighed_between_its_ends() -> None:
    bins = RooBinning(-1.3, 4.7)
    bins.addUniform(9, -1.3, 2.2)
    last = hexed("0x1.cfa4fa4fa4fa6p+0", "0x1.199999999999ap+1", "0x1.2cccccccccccdp+2")
    assert list(bins.array()[-3:]) == roots(last)
    assert bins.binWidth(9) == bins.widths()[9] == 2.5
    assert bins.binCenter(8) == bins.centres()[8] == roots(float.fromhex("0x1.00b60b60b60b6p+1"))
    assert list(RooBinning(4, 0.0, 1.0).array()) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_a_range_that_moves_takes_its_bins_with_it() -> None:
    high = RooRealVar("h", "h", 2, 0, 10)
    bins = RooParamBinning(RooConstVar("l", "l", 0.0), high, 4)
    high.setVal(8.0)
    assert list(bins.array()) == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert list(bins.centres()) == [1.0, 3.0, 5.0, 7.0] and bins.binWidth(0) == 2.0


def test_a_value_on_a_boundary_of_even_bins_falls_where_the_arithmetic_puts_it() -> None:
    """ROOT divides by the width: the third boundary of fifty bins from -5 to 15 rounds down."""
    bins = RooUniformBinning(-5, 15, 50)
    edges = [-5 + k * 0.4 for k in range(51)]
    assert [bins.binNumber(edge) for edge in edges[:5]] == [0, 1, 1, 3, 4]
    assert list(bins.binNumbers(edges)) == [0, 1, 1, *range(3, 50), 49]
    assert [bins.binNumber(outside) for outside in (-7.0, 99.0)] == [0, 49]
    uneven = RooBinning(-5, 15)
    uneven.addBoundary(edges[2])
    assert uneven.binNumber(edges[2]) == 1


def test_a_binning_with_boundaries_of_its_own_is_looked_up_in_them() -> None:
    class Mine(RooUniformBinning):
        def array(self) -> Any:
            return np.array([0.0, 0.5, 2.0])

    assert list(Mine(0.0, 2.0, 2).binNumbers([0.25, 0.75, 1.5])) == [0, 1, 1]


def test_a_private_range_is_copied_with_its_variable() -> None:
    var = RooRealVar("var", "var", -10, 10)
    var.setRange("myRange", 0, 1, False)
    copy = var.clone()
    copy.setRange("myRange", 1, 2)
    assert var.getMin("myRange") == 0 and copy.getMin("myRange") == 1
    copy.removeBinning("myRange")
    assert not copy.hasRange("myRange") and var.hasRange("myRange")


def test_replacing_a_shared_binning_replaces_it_for_copies() -> None:
    var = RooRealVar("var", "var", -10, 10)
    var.setBinning(RooUniformBinning(-9, 10, 20, "uniform"), "uniform")
    copy = var.clone()
    copy.setBinning(RooBinning(2, [-5.0, 5.0, 10.0], "custom"), "uniform")
    assert var.getBinning("uniform") is copy.getBinning("uniform")
    assert var.getMin("uniform") == -5 and var.getBins("uniform") == 2
    assert copy.getMin("uniform") == -5 and copy.getBinning("uniform").binWidth(0) == 10
    var.removeBinning("uniform")
    assert not var.hasBinning("uniform")
