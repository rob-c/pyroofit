"""A Python function of arrays as a RooFit node, with ROOT 6.40.04's numbers for the same steps."""

from __future__ import annotations

import numpy as np
import pytest

from pyroofit.bindings import RooPyBindFunction, bind_function, bind_pdf
from pyroofit.collections import RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs.wrapper import RooWrapperPdf
from pyroofit.variables import RooRealVar


@pytest.fixture
def bound():
    """``exp(-(x - v)^2 / 2)`` of arrays, its variables, and the sizes it was called with."""
    x, v = RooRealVar("x", "x", 1.5, -3, 3), RooRealVar("v", "", 0.5, 0, 9)
    sizes = []

    def bell(a, b):
        sizes.append((len(a), len(b)))
        return np.exp(-0.5 * (a - b) ** 2)

    return bind_function("fn", bell, x, v), x, v, sizes


def test_it_is_given_arrays_of_one_where_it_is_one_number(bound, capsys):
    made, _, _, sizes = bound
    assert made.getVal() == 0.6065306597126334
    assert sizes == [(1, 1)]
    made.Print()
    assert capsys.readouterr().out == "RooFit::Detail::RooPyBind<RooAbsReal>::fn[ ] = 0.606531\n"
    assert made.GetTitle() == ""
    assert [one.GetName() for one in made.varlist()] == ["x", "v"]


def test_a_likelihood_gives_it_a_column_and_one_of_each_parameter(bound):
    made, x, _, sizes = bound
    data = RooDataSet("d", "d", RooArgSet(x))
    for at in (-1.0, 0.25, 2.0):
        x.setVal(at)
        data.add(RooArgSet(x))
    sizes.clear()
    density = RooWrapperPdf("w", "w", made, True)
    nll = density.createNLL(data)
    assert nll.getVal() == pytest.approx(0.5 * (1.5**2 + 0.25**2 + 1.5**2), rel=1e-14)
    assert sizes == [(3, 1)]


def test_a_density_already_normalised_makes_no_integral(bound, capsys):
    made, x, _, _ = bound
    data = RooDataSet("d", "d", RooArgSet(x))
    data.add(RooArgSet(x))
    RooWrapperPdf("w", "w", made, True).createNLL(data).getVal()
    assert "w_Int" not in capsys.readouterr().out
    RooWrapperPdf("w", "w", made).createNLL(data).getVal()
    assert "w_Int[x]" in capsys.readouterr().out


def test_a_grid_of_both_is_given_as_two_columns(bound):
    made, _, _, sizes = bound
    grid = np.meshgrid([0.0, 1.0], [1.0, 2.0, 3.0])
    found = made.compute({"x": grid[0], "v": grid[1]})
    assert found == pytest.approx(np.exp(-0.5 * (grid[0] - grid[1]) ** 2), rel=1e-15)
    assert sizes == [(6, 6)]


def test_any_number_of_variables_but_only_a_function_of_arrays():
    parts = [RooRealVar(f"v{i}", "", i, 0, 9) for i in range(6)]
    many = bind_function("many", lambda *given: sum(given), *parts)
    assert many.getVal() == 15
    with pytest.raises(TypeError):
        bind_function("bad", lambda a: 1.0, parts[0]).getVal()


def test_a_density_and_a_function_of_roots_own_are_of_numbers():
    x = RooRealVar("x", "x", 1.5, -3, 3)
    density = bind_pdf("h", lambda a: 2.0 * a, x)
    assert (density.ClassName(), density.getVal()) == ("RooCFunction1PdfBinding<double,double>", 3)

    def twice(value):
        return 2.0 * value

    twice.__module__ = "__cint__"  # as cling's are: gInterpreter.Declare("double twice(double)")
    made = bind_function("e", twice, x)
    assert not isinstance(made, RooPyBindFunction)
    assert made.getVal() == 3
