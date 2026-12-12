"""What a workspace does when a node comes in whose name it has given to another.

The messages and the names are those of ROOT's ``RooWorkspace::import``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def gaussian(width: float = 1.0) -> Any:
    x = RooRealVar("x", "x", 1.0, -10, 10)
    shifted = RooFormulaVar("shifted", "x - 1", [x])
    return RooGaussian("g", "g", shifted, 0.0, width)


@pytest.fixture
def w(capsys: Any) -> RooWorkspace:
    made = RooWorkspace("w")
    assert made.Import(gaussian()) is False
    capsys.readouterr()
    return made


def test_another_node_of_a_name_taken_is_refused(w: RooWorkspace, capsys: Any) -> None:
    kept = w.pdf("g")
    assert w.Import(gaussian(2.0)) is True
    assert capsys.readouterr().out == (
        "[#0] ERROR:ObjectHandling -- RooWorkSpace::import(w) ERROR importing object named g: "
        "another instance with same name already in the workspace and no conflict resolution "
        "protocol specified\n"
    )
    assert w.pdf("g") is kept


def test_a_node_the_workspace_has_is_said_to_be_there(w: RooWorkspace, capsys: Any) -> None:
    assert w.Import(w.pdf("g"), Silence=True) is True
    assert capsys.readouterr().out == ""
    assert w.Import(w.pdf("g")) is True
    assert "Object g is already in workspace!" in capsys.readouterr().out


def test_a_node_made_of_others_of_names_taken_is_refused(w: RooWorkspace, capsys: Any) -> None:
    top = RooFormulaVar("top", "2 * @0", [gaussian(2.0)])
    assert w.Import(top) is True
    assert "object named top: component(s) (g,shifted) already in" in capsys.readouterr().out
    assert w.function("top") is None


def test_a_node_made_of_the_workspaces_own_comes_in(w: RooWorkspace) -> None:
    assert w.Import(RooFormulaVar("top", "2 * @0", [w.pdf("g")])) is False
    assert w.function("top").servers()[0] is w.pdf("g")


def test_clashing_nodes_are_recycled_on_request(w: RooWorkspace) -> None:
    top = RooFormulaVar("top", "2 * @0", [gaussian(2.0)])
    assert w.Import(top, RecycleConflictNodes=True) is False
    assert w.function("top").servers()[0] is w.pdf("g")


def test_clashing_nodes_coming_in_are_renamed_on_request(w: RooWorkspace, capsys: Any) -> None:
    top = RooFormulaVar("top", "2 * @0", [gaussian(2.0)])
    assert w.Import(top, RenameConflictNodes="new") is False
    assert "changing name of imported node  g to g_new" in capsys.readouterr().out
    assert w.function("top").servers()[0] is w.pdf("g_new")
    assert w.pdf("g_new").getVariables().find("x") is w.var("x")
    assert w.pdf("g") is not w.pdf("g_new")


def test_clashing_nodes_here_step_aside_on_request_and_are_numbered_if_they_must_be(
    w: RooWorkspace,
) -> None:
    first = w.pdf("g")
    for width in (2.0, 3.0):
        assert w.Import(gaussian(width), RenameConflictNodes=("old", True)) is False
    assert first.GetName() == "g_old"
    assert (first.GetTitle(), first.getStringAttribute("origName")) == ("g (old)", "g")
    assert w.pdf("g_old_1").GetTitle() == "g (old 1)"
    assert w.pdf("g").sigma.getVal() == 3.0


def test_every_node_is_renamed_on_request_whether_it_clashes_or_not(w: RooWorkspace) -> None:
    assert w.Import(gaussian(), RenameAllNodes="b") is False
    assert w.pdf("g_b").servers()[0] is w.function("shifted_b")
    assert w.pdf("g_b").getVariables().find("x") is w.var("x")


def test_a_workspace_hands_back_a_node_only_as_what_it_is(w: RooWorkspace) -> None:
    w.factory("c[A,B]")
    assert [w.var("x") is None, w.pdf("x") is None, w.cat("x") is None] == [False, True, True]
    assert [w.pdf("g") is None, w.function("g") is None, w.var("g") is None] == [False, False, True]
    assert [w.cat("c") is None, w.catfunc("c") is None, w.pdf("nothing") is None] == [
        False, False, True,
    ]  # fmt: skip
