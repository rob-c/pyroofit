"""``RooRealVar::enableSilentClipping``: said once, and then a value is clipped without a word."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pyroofit.variables import RooRealVar


def test_silent_clipping_is_announced_when_it_begins_and_not_when_it_ends(capsys: Any) -> None:
    x = RooRealVar("x", "x", 0.5, 0, 1)
    RooRealVar.enableSilentClipping()
    try:
        assert capsys.readouterr().out == (
            "[#1] INFO:InputArguments -- Silent clipping of values to range in "
            "`RooRealVar::setVal()` enabled.\n"
        )
        x.setVal(3.0)
        assert x.getVal() == 1.0
    finally:
        RooRealVar.enableSilentClipping(False)
    with pytest.raises(ValueError, match="outside the default range"):
        x.setVal(3.0)
    assert (x.getVal(), capsys.readouterr().out) == (1.0, "")


def test_assigning_a_value_outside_the_range_clips_it_without_a_word(capsys: Any) -> None:
    x = RooRealVar("x", "x", 0.5, 0, 1)
    x._assign(3.0)
    assert (x.getVal(), capsys.readouterr().out) == (1.0, "")
    x._assign(-2.0)
    assert (x.getVal(), capsys.readouterr().out) == (0.0, "")
    x._assign(float("nan"))
    assert math.isnan(x.getVal())
    assert capsys.readouterr().out == ""
