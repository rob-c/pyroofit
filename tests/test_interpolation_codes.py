"""HistFactory's interpolation codes, and what a node's clients are, as ROOT 6.40.04 has them."""

from __future__ import annotations

import pytest

from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.histfactory import FlexibleInterpVar, PiecewiseInterpolation
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def interpolated(low=(0.9, 0.8), high=(1.1, 1.3)):
    params = [RooRealVar("alpha_1", "", 0.5, -5, 5), RooRealVar("alpha_2", "", -0.3, -5, 5)]
    return params, FlexibleInterpVar("f", "f", params, 1.0, low, high)


@pytest.mark.parametrize(
    ("code", "value"),
    [(0, 0.99), (1, 0.980896847313766), (2, 0.9795), (3, 0.9795), (4, 0.978263513338526)],
)
def test_each_code_goes_between_the_variations_as_root_does(code, value):
    _, f = interpolated()
    f.setAllInterpCodes(code)
    assert f.getVal() == pytest.approx(value, rel=1e-14)


def test_the_codes_are_printed_a_message_a_parameter(capsys):
    (first, _), f = interpolated(low=(0.0005, 0.8))
    f.setInterpCode(first, 4)
    f.printAllInterpCodes()
    assert capsys.readouterr().out.splitlines() == [
        "[#1] INFO:InputArguments -- interp code for alpha_1 = 4",
        "[#0] ERROR:InputArguments -- f, alpha_1: low value = 0.0005",
        "[#1] INFO:InputArguments -- interp code for alpha_2 = 0",
    ]


def test_a_code_there_is_not_is_kept_out_and_three_is_two(capsys):
    (first, _), f = interpolated()
    f.setInterpCode(first, 1)
    f.setInterpCode(first, 6)
    f.setInterpCode(RooRealVar("other", "", 1.0), 1)
    assert f.interpolationCodes() == [1, 0]
    f.setInterpCode(first, 3)
    assert f.interpolationCodes() == [2, 0]
    said = "[#0] ERROR:InputArguments -- FlexibleInterpVar::setInterpCode ERROR: "
    assert capsys.readouterr().out.splitlines() == [
        said + "alpha_1 with unknown interpolation code 6, keeping current code 1",
        said + " other is not in list",
        said + "alpha_1 with unknown interpolation code 3, defaulting to code 2",
    ]


def test_a_histograms_interpolation_knows_code_six(capsys):
    params, f = interpolated()
    made = PiecewiseInterpolation("p", "p", f, [f, f], [f, f], params, [6, 4])
    made.printAllInterpCodes()
    assert made.interpolationCodes() == [6, 4]
    assert "alpha_1 = 6" in capsys.readouterr().out


def test_a_function_of_no_parameters_has_no_codes_to_set():
    made = FlexibleInterpVar("f", "f")
    made.setAllInterpCodes(4)
    assert made.interpolationCodes() == []


def test_a_copy_is_a_client_of_what_it_is_made_of():
    """``a.clients()`` after each step, in a ROOT 6.40.04 macro of the same steps."""
    a, b = RooRealVar("a", "a", 1, 0, 9), RooRealVar("b", "b", 2, 0, 9)
    f = RooFormulaVar("f", "@0*@1", [a, b])
    h = f.clone("h")
    assert [one.GetName() for one in a.clients()] == ["f", "h"]
    tree = f.cloneTree("d")
    assert [one.GetName() for one in a.clients()] == ["f", "h"]
    assert [[one.GetName() for one in held.clients()] for held in tree.servers()] == [["d"]] * 2
    held = RooWorkspace("w")
    getattr(held, "import")(f)
    assert [one.GetName() for one in held.var("a").clients()] == ["f"]
    del h
    assert [one.GetName() for one in a.clients()] == ["f"]
