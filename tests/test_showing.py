"""How RooFit's classes and categories are shown to a program that prints them."""

from __future__ import annotations

import pytest

from pyroofit import showing
from pyroofit.categories import RooCategory
from pyroofit.variables import RooRealVar


@pytest.fixture(autouse=True)
def _as_it_was(monkeypatch):
    monkeypatch.setattr(showing, "_SHOW", [])


def test_a_class_is_shown_as_python_shows_it_until_a_host_says_how():
    x = RooRealVar("x", "x", 0, 1)
    assert repr(RooRealVar) == "<class 'pyroofit.variables.RooRealVar'>"
    assert repr(x) == "<RooRealVar::x>"
    showing.show_with(lambda value: "shown" if value in (RooRealVar, x) else None)
    assert (repr(RooRealVar), repr(x)) == ("shown", "shown")
    assert repr(RooCategory) == "<class 'pyroofit.categories.RooCategory'>"


def test_a_category_prints_as_the_states_it_ranges_over():
    """What ``print(c)`` gave in ROOT 6.40.04's PyROOT, which orders the states by label."""
    c = RooCategory("c", "c")
    assert str(c) == "{}"
    for label, index in (("Plus", 1), ("Minus", -1), ("A", 5)):
        c.defineType(label, index)
    assert str(c) == '{ {"A" , 5}, {"Minus" , -1}, {"Plus" , 1} }'
