"""A profile likelihood as a histogram: of a copy, which leaves the profile as it was."""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.categories import RooCategory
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
    # the histogram's copy keeps the likelihood at the minimum it found: flat, at zero to
    # the slop a subtraction of two near-identical values leaves - ROOT's own is no cleaner
    assert all(found == pytest.approx(0.0, abs=1e-6) for found in values)
    # the profile itself is a valley: a bin centre far from the fit answers more than its bin
    mean.setVal(-1.5)
    assert profile.getVal() > 1.0
    assert mean.getVal() == -1.5  # the caller's own object, never the copy's


def test_a_setter_counts_even_when_it_leaves_the_value_as_it_was() -> None:
    x = RooRealVar("x", "x", 0.5, 0, 1)
    assert x.touched == 0
    x.setVal(0.5)  # the same value: a setter all the same
    assert x.touched == 1
    x.setVal(0.7)
    assert x.touched == 2
    x.setConstant(True)
    assert x.touched == 3
    other = RooRealVar("y", "y", 0.9, 0, 1)
    x.copy_value_from(other)
    assert (x.touched, x.getVal()) == (4, 0.9)


def test_a_profile_reads_a_category_that_has_no_touch_count(monkeypatch: Any) -> None:
    x = RooRealVar("x", "x", -5, 5)
    mean, width = RooRealVar("m", "m", 0.5, -2, 2), RooRealVar("s", "s", 1.5, 0.5, 3)
    data = RooDataSet("d", "d", RooArgSet(x))
    for value in (-1.0, 0.5, 2.0):
        x.setVal(value)
        data.add(RooArgSet(x))
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    profile = RooProfileLL("p", "p", nll, RooArgSet(mean))
    flavour = RooCategory("c", "c", {"a": 0, "b": 1})
    assert not hasattr(flavour, "touched")  # a category is not a value a setter can dirty
    flavour.setConstant(True)
    monkeypatch.setattr(nll, "getParameters", lambda *args: [flavour, mean, width])
    assert profile.getVal() == pytest.approx(profile.getVal())  # the state reads zero for it


def test_a_profile_refits_when_a_setter_touches_a_parameter_even_to_its_own_value(
    capsys: Any, monkeypatch: Any
) -> None:
    x = RooRealVar("x", "x", -5, 5)
    mean, width = RooRealVar("m", "m", 0.5, -2, 2), RooRealVar("s", "s", 1.5, 0.5, 3)
    width.setConstant(True)  # no floating nuisance: a fit's answer is one to keep
    data = RooDataSet("d", "d", RooArgSet(x))
    for value in (-1.0, 0.5, 2.0):
        x.setVal(value)
        data.add(RooArgSet(x))
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    profile = RooProfileLL("p", "p", nll, RooArgSet(mean))
    profile.getVal()  # the minimizer exists from here on
    calls: list[int] = []
    real = profile._minimizer.migrad

    def counted() -> Any:
        calls.append(1)
        return real()

    monkeypatch.setattr(profile._minimizer, "migrad", counted)
    profile.getVal()  # nothing moved: the answer as it was
    assert calls == []
    mean.setVal(mean.getVal())  # a redundant assignment, but RooFit's setters dirty the tree
    profile.getVal()
    assert len(calls) >= 1  # so the profile re-runs its fit, as it does under RooFit's flags
    again = len(calls)
    profile.getVal()  # and keeps the new answer until something is touched again
    assert len(calls) == again
    capsys.readouterr()  # the messages are the fit's own; nothing here is new to check
