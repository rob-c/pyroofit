"""Minuit2's diagnostics reach standard error in ROOT's spelling, through RooMinimizer."""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

from pyroofit.fitting.minimizer import RooMinimizer, _relayed_minuit


def test_minuit_diagnostics_are_relayed_at_the_levels_they_were_printed_at() -> None:
    """W and E lines become ROOT's warning and error lines, and ordinary output is unchanged."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        with _relayed_minuit():
            print("W VariableMetricBuilder Matrix not pos.def, gdel = -1 > 0")
            print("E VariableMetricBuilder Initial matrix not pos.def.")
            sys.stdout.write("m=4.9, \nprevFCN = 12  ")
    assert out.getvalue() == "m=4.9, \nprevFCN = 12  "
    assert err.getvalue().splitlines() == [
        "Warning in <Minuit2>: VariableMetricBuilder Matrix not pos.def, gdel = -1 > 0",
        "Error in <Minuit2>: VariableMetricBuilder Initial matrix not pos.def.",
    ]


def test_a_minimizer_run_relays_an_error_minuit_prints(capsys: Any) -> None:
    """The minimizer's MIGRAD call is wrapped, so an error appears on stderr, not stdout."""

    class _Minuit:
        def migrad(self, **options: Any) -> None:
            print("E VariableMetricBuilder Initial matrix not pos.def.")

    minimizer = object.__new__(RooMinimizer)
    minimizer.print_level = -1
    minimizer.max_calls = 10
    minimizer._migrad(_Minuit())
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "Error in <Minuit2>: VariableMetricBuilder Initial matrix not pos.def.",
    ]
