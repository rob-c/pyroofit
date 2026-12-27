"""What a workspace does when a node comes in whose name it has given to another.

The messages and the names are those of ROOT's ``RooWorkspace::import``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooExponential, RooGaussian
from pyroofit.roostats.modelconfig import ModelConfig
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


def _three_variables() -> Any:
    return (
        RooRealVar("x", "x", 1, -10, 10),
        RooRealVar("mu", "mu", 0, -10, 10),
        RooRealVar("sigma", "sigma", 1, 0.1, 10),
    )


def test_a_node_remembers_the_workspace_that_imported_it(w: RooWorkspace) -> None:
    import gc

    assert w.pdf("g").workspace() is w
    copy = RooWorkspace(w)
    assert copy.pdf("g").workspace() is copy
    fresh = RooRealVar("fresh", "fresh", 0, 1)
    assert fresh.workspace() is None
    holder = RooWorkspace("holder")
    fresh.setWorkspace(holder)
    assert fresh.workspace() is holder
    del holder
    gc.collect()
    assert fresh.workspace() is None
    config = ModelConfig("ModelConfig")
    w.Import(config)
    assert RooWorkspace(w).obj("ModelConfig").GetWS() is not None


def test_variables_are_renamed_as_they_are_imported() -> None:
    for command in ("RenameVar", "RenameVariable"):
        x, mu, sigma = _three_variables()
        w = RooWorkspace("w")
        command_arg = RooCmdArg(command, "x", "obs")
        assert w.Import(RooGaussian("g", "g", x, mu, sigma), command_arg) is False
        assert w.var("x") is None and w.var("obs") is not None
        assert w.var("obs").getStringAttribute("origName") == "x"
        assert w.var("obs").getAttribute("ORIGNAME:x") is True
        assert w.pdf("g").getVariables().find("obs") is w.var("obs")
    x, mu, sigma = _three_variables()
    w = RooWorkspace("w")
    option = RooCmdArg("RenameAllVariables", "sfx")
    assert w.Import(RooGaussian("g", "g", x, mu, sigma), option) is False
    assert [w.var("x_sfx") is None, w.var("mu_sfx") is None, w.var("sigma_sfx") is None] == [
        False,
        False,
        False,
    ]
    x, mu, sigma = _three_variables()
    w = RooWorkspace("w")
    command = RooCmdArg("RenameAllVariablesExcept", "sfx", "x,mu")
    assert w.Import(RooGaussian("g", "g", x, mu, sigma), command) is False
    assert w.var("x") is not None and w.var("mu") is not None
    assert w.var("sigma_sfx") is not None
    x, mu, sigma = _three_variables()
    w = RooWorkspace("w")
    command = RooCmdArg("RenameAllVariablesExcept", "sfx", [x])
    assert w.Import(RooGaussian("g", "g", x, mu, sigma), command) is False
    assert w.var("x") is not None and w.var("mu_sfx") is not None


def test_the_lookup_strategy_is_remembered(w: RooWorkspace) -> None:
    w.useFindsWithHashLookup(True)
    assert w._hash_lookup is True
    w.useFindsWithHashLookup(0)
    assert w._hash_lookup is False


def test_a_new_node_below_a_recycled_conflict_is_taken_in_too() -> None:
    w = RooWorkspace("w")
    x0, mean, sigma = _three_variables()
    w.Import(RooGaussian("sub", "sub", x0, mean, sigma), RooCmdArg("Silence"))
    x = RooRealVar("x", "x", 0, 10)
    theta = RooRealVar("theta", "theta", -0.1, -1.0, 0.0)
    conflict = RooExponential("sub", "sub", x, theta)
    fraction = RooRealVar("f", "f", 0.4, 0.0, 1.0)
    other = RooGaussian("other", "other", x, 1.0, 2.0)
    top = RooAddPdf("top", "top", RooArgList(conflict, other), fraction)
    assert w.Import(top, RooCmdArg("RecycleConflictNodes"), RooCmdArg("Silence")) is False
    assert w.pdf("top").servers()[0] is w.pdf("sub")
    assert w.pdf("sub").getVariables().find("mu") is not None
    assert w.var("theta") is not None


def test_renaming_nodes_on_import_marks_their_original_names(w: RooWorkspace) -> None:
    assert w.Import(gaussian(), RenameAllNodes="b") is False
    renamed = w.pdf("g_b")
    assert renamed.getStringAttribute("origName") == "g"
    assert renamed.getAttribute("ORIGNAME:g") is True


class _Key:
    def __init__(self, classname: str = "RooWorkspace", name: str = "ws") -> None:
        self.classname = classname
        self.name = name

    def buffer(self, source: Any) -> bytes:
        return b""


class _Handle:
    _source = object()

    def __init__(self, key: _Key | None) -> None:
        self._key = key

    def __enter__(self) -> _Handle:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def key(self, name: str) -> _Key:
        if self._key is None or self._key.name != name:
            raise KeyError(name)
        return self._key

    def streamers(self) -> dict[str, Any]:
        return {}


class _Source:
    def __init__(self, arg: Any = None, data: Any = None) -> None:
        self._arg, self._data = arg, data

    def arg(self, name: str) -> Any:
        return self._arg

    def data(self, name: str) -> Any:
        return self._data


def _fake_pyrootfile(monkeypatch: Any, opened: Any) -> None:
    import sys
    import types

    package = types.ModuleType("pyrootfile")
    package.__path__ = []
    container = types.ModuleType("pyrootfile.container")
    container.open_file = opened
    monkeypatch.setitem(sys.modules, "pyrootfile", package)
    monkeypatch.setitem(sys.modules, "pyrootfile.container", container)


def test_reading_a_file_specification_reports_and_imports(monkeypatch: Any, capsys: Any) -> None:
    w = RooWorkspace("ws")
    assert w.Import("bogus:abc") is True
    assert capsys.readouterr().out == (
        "[#0] ERROR:InputArguments -- RooWorkspace(ws) ERROR in file specification, expecting "
        "'filename:wsname:objname', but 'bogus:abc' given.\nTokens read are:\n\tbogus\n\tabc\n"
    )
    source = _Source(arg=RooRealVar("v", "v", 1, 0, 2))
    _fake_pyrootfile(monkeypatch, lambda filename: _Handle(_Key()))
    monkeypatch.setattr("pyroofit.io.workspace.read_workspace", lambda buffer, infos: source)
    assert w.Import("f.root:ws:v") is False
    assert w.var("v") is not None
    capsys.readouterr()
    _fake_pyrootfile(monkeypatch, lambda filename: _Handle(None))
    assert w.Import("f.root:ws:v") is False
    assert capsys.readouterr().out == (
        "[#0] ERROR:InputArguments -- RooWorkspace(ws) ERROR: No object named ws in file f.root "
        "or object is not a RooWorkspace\n"
    )
    _fake_pyrootfile(monkeypatch, lambda filename: _Handle(_Key("TH1F")))
    assert w.Import("f.root:ws:v") is False
    capsys.readouterr()
    _fake_pyrootfile(monkeypatch, lambda filename: _Handle(_Key()))
    source._arg = None
    assert w.Import("f.root:ws:v") is True
    assert capsys.readouterr().out == (
        "[#0] ERROR:InputArguments -- RooWorkspace(ws) ERROR: No RooAbsArg or RooAbsData object "
        "named v in workspace ws in file f.root\n"
    )


def test_a_missing_file_is_reported(monkeypatch: Any, capsys: Any) -> None:
    def missing(filename: str) -> Any:
        raise OSError(filename)

    _fake_pyrootfile(monkeypatch, missing)
    w = RooWorkspace("ws")
    assert w.Import("gone.root:ws:v") is False
    assert capsys.readouterr().out == (
        "[#0] ERROR:InputArguments -- RooWorkspace(ws) ERROR opening file gone.root\n"
    )
