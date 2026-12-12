"""What ``RooWorkspace::import`` says of each node, in ROOT 6.40.04's words and order."""

from __future__ import annotations

from typing import Any

from pyroofit.cmdargs import RooCmdArg
from pyroofit.functions import RooProduct
from pyroofit.graphviz import graphviz
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.variables import RooConstVar, RooRealVar
from pyroofit.workspace import RooWorkspace

SAID = "[#1] INFO:ObjectHandling -- RooWorkspace::import(w) "


def shared() -> tuple[Any, Any]:
    """A Gaussian of ``x`` whose mean is made of its own width, and ``x``."""
    x, f = RooRealVar("x", "x", 0, 10), RooRealVar("f", "f", 0.5, 0.1, 1)
    mean = RooProduct("p", "p", [f, RooConstVar("k", "k", 1.0)])
    return RooGaussian("top", "top", x, mean, f), x


def test_recycling_says_what_it_uses_and_then_what_it_takes_in(capsys: Any) -> None:
    """A node two others share comes where the one nearer the top has it: ``f`` after ``k``."""
    top, x = shared()
    w = RooWorkspace("w")
    w.Import(x, RooCmdArg("Silence"))
    w.Import(top, RooCmdArg("RecycleConflictNodes"))
    assert capsys.readouterr().out.splitlines() == [
        f"{SAID}using existing copy of RooRealVar::x for import of RooGaussian::top",
        *(f"{SAID}importing {one}" for one in
          ("RooGaussian::top", "RooProduct::p", "RooConstVar::k", "RooRealVar::f")),
    ]  # fmt: skip
    assert w.pdf("top").servers()[0] is w.var("x")
    w.Import(top, RooCmdArg("RecycleConflictNodes"), RooCmdArg("Silence"))
    assert capsys.readouterr().out == ""


def test_a_constant_is_drawn_as_the_function_root_takes_it_for() -> None:
    top, _ = shared()
    colours = [line.split(",")[0] for line in graphviz(top).splitlines() if "color=" in line]
    assert colours == ['"top" [ color=red', '"x" [ color=blue', '"p" [ color=red',
                       '"f" [ color=blue', '"k" [ color=red']  # fmt: skip
