"""``RooLinearVar``: a variable seen through a slope and an offset, as ROOT 6.40.04 has it."""

from __future__ import annotations

from typing import Any

from pyroofit.variables import RooLinearVar, RooRealVar


def test_a_linear_variable_is_its_slope_times_its_variable_plus_its_offset() -> None:
    x = RooRealVar("x", "x", 5.0, 0.0, 10.0)
    slope = RooRealVar("m", "m", 2.0, -4.0, 6.0)
    offset = RooRealVar("b", "b", 1.0, -3.0, 5.0)
    y = RooLinearVar("y", "y", x, slope, offset)
    assert (y.getVal(), y.getMin(), y.getMax(), y.getBins()) == (11.0, 1.0, 21.0, 100)
    assert (y.isDerived(), y.isFundamental(), y.jacobian(), y.isJacobianOK()) == (
        True,
        False,
        2.0,
        True,
    )
    y.setVal(7.0)
    assert (x.getVal(), y.getVal()) == (3.0, 7.0)
    assert y.getBinning().binWidth(0) == 0.2
    assert y.getBinning().averageBinWidth() == 0.2
    assert y.getBinning().numBins() == 100 and y.getBinning().numBoundaries() == 101
    assert y.getBinning().isUniform() is False
    assert y.getBinning().lowBound() == 1.0 and y.getBinning().highBound() == 21.0
    assert y.getBinning().binLow(0) == 1.0 and y.getBinning().binHigh(0) == 1.2
    assert y.printValue() == "7"


def test_a_negative_slope_turns_the_binning_round_with_it() -> None:
    x = RooRealVar("x", "x", 5.0, 0.0, 10.0)
    x.setBins(5)
    slope = RooRealVar("m", "m", -2.0, -4.0, 6.0)
    offset = RooRealVar("b", "b", 1.0, -3.0, 5.0)
    z = RooLinearVar("z", "z", x, slope, offset)
    assert (z.getVal(), z.getMin(), z.getMax()) == (-9.0, -19.0, 1.0)
    assert z.getBinning().binWidth(0) == -4.0
    assert z.getBinning().averageBinWidth() == -4.0
    assert (z.getBinning().binLow(0), z.getBinning().binHigh(0)) == (-19.0, -15.0)
    assert list(z.getBinning().array()) == [-19.0, -15.0, -11.0, -7.0, -3.0, 1.0]
    assert [z.getBinning().binNumber(v) for v in (-19.0, -10.0, -5.0, 1.0)] == [4, 2, 1, 0]
    assert list(z.getBinning().binNumbers([-19.0, -10.0, 1.0])) == [4, 2, 0]
    z.setVal(-7.0)
    assert (x.getVal(), z.getVal()) == (4.0, -7.0)
    z.getBinning().setRange(-6.0, -2.0)
    assert (x.getMin(), x.getMax()) == (1.5, 3.5)
    assert (z.getMin(), z.getMax()) == (-6.0, -2.0)


def test_a_zero_slope_cannot_be_inverted_and_keeps_its_bins_at_the_offset(
    capsys: Any,
) -> None:
    x = RooRealVar("x", "x", 5.0, 0.0, 10.0)
    zero = RooRealVar("m", "m", 0.0, -1.0, 1.0)
    y = RooLinearVar("y", "y", x, zero, 2.0)
    assert (y.getVal(), y.getMin(), y.getMax()) == (2.0, 2.0, 2.0)
    assert y.getBinning().binWidth(0) == 0.0
    assert y.getBinning().binNumbers([0.0, 5.0]).tolist() == [0, 0]
    assert y.getBinning().binNumber(5.0) == 0
    assert y.getBinning().array().tolist() == [2.0] * 101
    y.getBinning().setRange(0.0, 1.0)
    assert (x.getMin(), x.getMax()) == (0.0, 10.0)
    capsys.readouterr()
    y.setVal(3.0)
    said = capsys.readouterr().out
    assert "RooLinearVar::setVal(y): ERROR: slope is zero, cannot invert relation" in said
    assert y.getVal() == 2.0 and not y.isJacobianOK()


def test_a_linear_variable_without_inputs_and_one_with_named_ranges() -> None:
    empty = RooLinearVar()
    assert (empty.getVal(), empty.getBinningNames()) == (0.0, [""])
    assert empty.hasBinning("x") is False
    assert empty.getBinning() is empty._binning
    empty.setVal(3.0)
    assert empty.jacobian() == 1.0
    x = RooRealVar("x", "x", 5.0, 0.0, 10.0)
    x.setRange("signal", 1.0, 3.0)
    y = RooLinearVar("y", "y", x)
    assert y.getBinningNames() == ["", "signal"]
    assert y.hasBinning("signal") and not y.hasBinning("missing")
    assert (y.getMin("signal"), y.getMax("signal")) == (1.0, 3.0)
    assert (y.getBinning("default").lowBound(), y.getBinning("default").highBound()) == (0.0, 10.0)
    y.getBinning().setRange(-2.0, 4.0)
    assert (x.getMin(), x.getMax()) == (-2.0, 4.0)
    copied = y.getBinning().clone("renamed")
    assert copied.GetName() == "renamed"
    assert y.getBinning().clone().GetName() == ""
    y.setConstant()
    assert y.isConstant()
    copy = RooLinearVar(y, "copy")
    assert copy.GetName() == "copy"
    assert copy.getVal() == y.getVal()
