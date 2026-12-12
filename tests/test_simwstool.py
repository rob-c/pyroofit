"""Simultaneous densities split out of a workspace's prototypes, and the factory's spelling.

``reference/simwstool.out`` is what ROOT 6.40.04 prints of ``reference/simwstool.C``, with its
addresses masked: the calls here are that macro's.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from pyroofit import errors
from pyroofit.categories import RooSuperCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.functions import RooFracRemainder
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.simwstool import RooSimWSTool
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace

REFERENCE = Path(__file__).parent / "reference" / "simwstool.out"
MODEL = (
    "SUM::model(f[0.5,0,1]*Gaussian::g(x[-10,10],m[0,-10,10],s[1,0.1,10]),"
    "Polynomial::p(x,p0[0.01]))"
)
Refusal = type(errors.unsupported_error(""))


def split(*args: Any) -> RooCmdArg:
    return RooCmdArg("SplitParam", *args)


def remainder(*args: str) -> RooCmdArg:
    return RooCmdArg("SplitParamConstrained", *args)


def restrict(*args: str) -> RooCmdArg:
    return RooCmdArg("Restrict", *args)


@pytest.fixture
def w() -> RooWorkspace:
    made = RooWorkspace("w", "w")
    made.factory(MODEL)
    made.factory("Gaussian::other(x,m,t[2,0.1,10])")
    made.factory("q[9,0,10]")
    made.factory("c[run1,run2]")
    made.factory("d[foo,bar,baz]")
    return made


def test_every_build_and_every_refusal_says_what_root_says(w: RooWorkspace, capsys: Any) -> None:
    sct = RooSimWSTool(w)
    multi = RooSimWSTool.MultiBuildConfig("c")
    multi.addPdf("run1", "model", split("s", "d"))
    multi.addPdf("run2", "other", split("m", "d"))
    multi.restrictBuild("d", "foo")
    no_state = RooSimWSTool.MultiBuildConfig("c")
    no_state.addPdf("zz", "model", split("m", "d"))
    builds = [
        ("constrained", "s1", "model", remainder("f", "d", "baz")),
        ("two", "s2", "model", split("m,s", "c,d")),
        ("restrict", "s3", "model", split("m", "d"), restrict("d", "foo,bar")),
        ("multi", "s4", multi),
        ("nopdf", "e1", "nopdf", split("m", "c")),
        ("nopar", "e2", "model", split("zz", "c")),
        ("nocat", "e3", "model", split("m", "zz")),
        ("notfun", "e4", "model", split("q", "c")),
        ("norem", "e5", "model", remainder("f", "c", "zz")),
        ("norestrcat", "e6", "model", split("m", "c"), restrict("zz", "foo")),
        ("norestrstate", "e7", "model", split("m", "c"), restrict("c", "zz")),
        ("nomaster", "e8", RooSimWSTool.MultiBuildConfig("zz")),
        ("nomasterstate", "e9", no_state),
        ("depends", "e10", "model", split("m", "c,cd")),
        ("super", "s5", "model", split("m", "cd")),
    ]
    capsys.readouterr()
    for heading, name, *given in builds:
        print(f"== {heading}")
        if heading == "depends":
            w.Import(RooSuperCategory("cd", "cd", [w.cat("c"), w.cat("d")]))
        made = sct.build(name, *given)
        assert (made is None) == (name in ("s3", "s5") or name.startswith("e"))
    w.Print()
    w.Print("t")
    printed = re.sub("0x[0-9a-f]+", "0xA", capsys.readouterr().out)
    assert printed.splitlines() == REFERENCE.read_text().splitlines()


def test_a_split_rule_takes_the_variable_and_the_category_themselves(w: RooWorkspace) -> None:
    made = RooSimWSTool(w).build("sim", "model", split(w.var("m"), w.cat("c")))
    assert {"m_run1", "m_run2"} <= {one.GetName() for one in made.getVariables()}


def test_a_quiet_build_from_a_rule_says_nothing(w: RooWorkspace, capsys: Any) -> None:
    rule = RooSimWSTool.SplitRule("model")
    rule.splitParameter("{m,s}", "c")
    capsys.readouterr()
    made = RooSimWSTool(w).build("sim", RooSimWSTool.BuildConfig("model", rule), False)
    assert (made.GetName(), capsys.readouterr().out) == ("sim", "")
    assert rule.GetName() == "model"


def test_a_parameter_split_twice_shares_the_copies_made_first(w: RooWorkspace) -> None:
    w.factory("f_run1[0.25,0,1]")
    made = RooSimWSTool(w).build("sim", "model", remainder("f", "c", "run2"))
    w.var("f_run1").setVal(0.75)
    assert made.getPdf("run1").getVariables().find("f_run1") is w.var("f_run1")
    assert w.arg("f_run2").getVal() == 0.25


def test_a_category_cannot_be_split_with_a_remainder(w: RooWorkspace, capsys: Any) -> None:
    w.factory("e[on,off]")
    w.Import(RooGenericPdf("by", "@0 + @1 + 1", [w.var("x"), w.cat("e")]))
    assert RooSimWSTool(w).build("sim", "by", remainder("e", "c", "run1")) is None
    assert "Constrained split specified in non real-valued parameter e" in capsys.readouterr().out


def test_a_state_no_prototype_has_is_left_out_of_the_model(w: RooWorkspace) -> None:
    config = RooSimWSTool.MultiBuildConfig("c")
    config.addPdf("run1", "model", RooSimWSTool.SplitRule("model"))
    made = RooSimWSTool(w).build("sim", config)
    assert made.getPdf("run1") is not None
    assert made.getPdf("run2") is None


def test_a_remainder_is_what_the_others_leave_of_unity() -> None:
    others = [RooRealVar("a", "a", 0.25), RooRealVar("b", "b", 0.5)]
    assert RooFracRemainder("r", "r", others).getVal() == 0.25


def test_the_factory_splits_restricts_and_keeps_a_remainder(w: RooWorkspace, capsys: Any) -> None:
    capsys.readouterr()
    made = w.factory("SIMCLONE::sim(model,$SplitParam({m,s},c),$SplitParamConstrained(f,d,baz),"
                     "$Restrict(d,{foo,baz}),$Verbose(1))")  # fmt: skip
    assert "executeBuild" in capsys.readouterr().out
    assert made.getPdf("{foo;run1}") is not None
    assert made.getPdf("{bar;run1}") is None
    assert w.arg("f_baz").ClassName() == "RooFracRemainder"


def test_the_factory_declares_what_a_split_names(w: RooWorkspace) -> None:
    made = w.factory("SIMCLONE::sim(model,$SplitParam(m,k[A,B]),$Verbose(0))")
    assert [state.first for state in made.indexCat()] == ["A", "B"]


def test_the_factory_builds_from_several_prototypes(w: RooWorkspace) -> None:
    made = w.factory("MSIMCLONE::sim(c,$AddPdf(run1,model,$SplitParam(s,d)),"
                     "$AddPdf(run2,other,$SplitParam(m,d)),$Restrict(d,{foo}))")  # fmt: skip
    assert made.getPdf("{run1;foo}").ClassName() == "RooAddPdf"
    assert made.getPdf("{run2;foo}").ClassName() == "RooGaussian"


@pytest.mark.parametrize(
    ("spec", "why"),
    [
        ("SIMCLONE::sim(model,$Wrong(m,c))", "SIMCLONE::sim was given"),
        ("SIMCLONE::sim(model,$SplitParam(m))", r"\$SplitParam, have 1, expect 2"),
        ("SIMCLONE::sim(model,$Restrict(c))", r"\$Restrict, have 1, expect 2"),
        ("SIMCLONE::sim(model,$SplitParam(q,c))", "RooSimWSTool could not build sim"),
        ("MSIMCLONE::sim(c,$AddPdf(run1,model,$Restrict(c,run1)))", "MSIMCLONE::sim was given"),
        ("MSIMCLONE::sim(c,$Verbose(1))", "MSIMCLONE::sim was given"),
        ("EDIT::new(model,g)", "expects original=substitute"),
        ("EDIT::new(model,g=$REMOVE(g))", "build the product again without that term"),
    ],
)
def test_the_factory_refuses_what_it_cannot_do_in_a_sentence(
    w: RooWorkspace, spec: str, why: str
) -> None:
    with pytest.raises(Refusal, match=why):
        w.factory(spec)


def test_an_edit_replaces_a_node_and_shares_the_rest(w: RooWorkspace) -> None:
    made = w.factory("EDIT::new(model,s=t,nothing=t)")
    assert made.getVariables().find("t") is not None
    assert made.getVariables().find("s") is None
    assert made.getVariables().find("m") is w.var("m")
    assert w.pdf("model").getVariables().find("s") is w.var("s")


def test_an_edit_under_its_own_name_moves_the_original_aside(w: RooWorkspace) -> None:
    original = w.pdf("model")
    made = w.factory("EDIT::model(model,s=t)")
    assert w.pdf("model") is made
    assert made.getVariables().find("t") is not None
    assert original.GetName() == "model_orig"
    assert original.getVariables().find("s") is not None
