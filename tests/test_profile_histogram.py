"""A profile likelihood as a histogram: of a copy, which leaves the profile as it was."""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.fitting.profile import RooProfileLL
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.variables import RooRealVar


def test_the_profile_and_its_parameters_are_as_they_were(capsys: Any) -> None:
    x = RooRealVar("x", "x", -5, 5)
    mean, width = RooRealVar("m", "m", 0.5, -2, 2), RooRealVar("s", "s", 1.5, 0.5, 3)
    data = RooDataSet("d", "d", RooArgSet(x))
    for value in (-1.0, 0.0, 0.5, 2.0):
        x.setVal(value)
        data.add(RooArgSet(x))
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    profile = RooProfileLL("p", "p", nll, RooArgSet(mean))
    made = profile.createHistogram("h", mean, RooCmdArg("Binning", 4), RooCmdArg("Scaling", False))
    state = [(one.getVal(), one.getError()) for one in (mean, width)]
    assert state == [(0.5, 0.0), (1.5, 0.0)]
    assert capsys.readouterr().out.count("Creating instance of MINUIT") == 1
    values = made.values() if hasattr(made, "values") else made
    for centre, found in zip((-1.5, -0.5, 0.5, 1.5), values, strict=True):
        mean.setVal(centre)  # each finds its own minimum, to Minuit's tolerance and no better
        assert found == pytest.approx(profile.getVal(), abs=1e-4)
    assert "Creating instance of MINUIT" in capsys.readouterr().out  # its own, and only now
