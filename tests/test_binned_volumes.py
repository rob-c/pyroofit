"""A binned dataset's bins: their volumes, and edges that are the caller's to change."""

from __future__ import annotations

import itertools

import numpy as np

from pyroofit.binning import RooUniformBinning
from pyroofit.categories import RooCategory
from pyroofit.data.datahist import RooDataHist
from pyroofit.variables import RooRealVar


def test_a_bins_volume_is_the_product_of_its_widths_the_last_variable_running_fastest():
    x, y = RooRealVar("x", "x", 0, 0, 1), RooRealVar("y", "y", 0, 0, 10)
    which = RooCategory("which", "which")
    which.defineType("a", 0)
    which.defineType("b", 1)
    x.setBins(3)
    binning = y.getBinning().clone()
    y.setBins(2)
    data = RooDataHist("d", "d", [x, which, y])
    widths = (x.getBinning().widths(), [1.0, 1.0], y.getBinning().widths())
    assert data.binVolumes().tolist() == [a * b * c for a, b, c in itertools.product(*widths)]
    assert binning.numBins() == 100


def test_the_edges_a_binning_gives_are_a_copy():
    binning = RooUniformBinning(0.0, 1.0, 4)
    binning.array()[0] = 7.0
    assert np.array_equal(binning.array(), [0.0, 0.25, 0.5, 0.75, 1.0])
