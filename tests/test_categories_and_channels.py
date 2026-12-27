"""Categories computed from others, and the density that has a channel for each state.

The lines printed and the values are ROOT 6.40.04's, of the same objects.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from pyroofit.categories import (
    RooBinningCategory,
    RooCategory,
    RooMappedCategory,
    RooMultiCategory,
    RooSuperCategory,
    RooThresholdCategory,
)
from pyroofit.collections import RooArgSet
from pyroofit.variables import RooConstVar, RooRealVar
from pyroofit.workspace import RooWorkspace


@pytest.fixture
def pair() -> tuple[RooCategory, RooCategory]:
    return RooCategory("c", "c", {"a": 0, "b": 1}), RooCategory("d", "d", {"u": 0, "v": 1})


def test_a_computed_category_prints_what_it_is_computed_from(pair: Any, capsys: Any) -> None:
    c, d = pair
    x = RooRealVar("x", "x", 3, 0, 10)
    x.setBins(5)
    threshold = RooThresholdCategory("t", "t", x, "Bg", 0)
    threshold.addThreshold(5, "Sig", 1)
    mapped = RooMappedCategory("m", "m", c, "none")
    mapped.map("a", "A")
    for one in (c, threshold, RooBinningCategory("b", "b", x), mapped):
        one.Print()
    RooMultiCategory("u", "u", [c, d]).Print()
    RooSuperCategory("s", "s", [c, d]).printComponentTree()
    assert [line for line in capsys.readouterr().out.splitlines() if line] == [
        "RooCategory::c = a(idx = 0)",
        "RooThresholdCategory::t[ inputVar=x ] = Sig(idx = 1)",
        "RooBinningCategory::b[ inputVar=x ] = x_bin1(idx = 1)",
        "RooMappedCategory::m[ input=c map=(1:a none:*) ] = A(idx = 1)",
        "RooMultiCategory::u[ input=(c,d) ] = {a;u}(idx = 0)",
        "RooSuperCategory::s[ MultiCatProxy=s_internalMultiCat ] = {a;u}(idx = 0)",
        "  RooMultiCategory::s_internalMultiCat[ input=(c,d) ] = {a;u}(idx = 0)",
    ]


def test_the_first_pattern_in_alphabetical_order_maps_a_state(capsys: Any) -> None:
    c = RooCategory("c", "c", {"ab": 0, "b": 1, "xz": 2})
    mapped = RooMappedCategory("m", "m", c, "none", 9)
    for pattern, label, index in (("xz", "X", 1), ("a*", "A", 2), ("*b", "B", 3)):
        assert mapped.map(pattern, label, index) is False
    assert mapped.getLabel() == "B"
    assert mapped.map("a*", "Z", 4) is True
    assert capsys.readouterr().out == (
        "[#0] ERROR:InputArguments -- RooMappedCategory::map(m): ERROR expression a* already "
        "mapped\n"
    )
    assert mapped.printMetaArgs() == "map=(3:*b 2:a* 1:xz none:*) "


def test_patterns_of_one_label_are_listed_together(pair: Any) -> None:
    mapped = RooMappedCategory("m", "m", pair[0], "none")
    assert mapped.printMetaArgs() == "map=(none:*) "
    mapped.map("a", "A")
    mapped.map("b", "A")
    assert mapped.printMetaArgs() == "map=(1:a,b none:*) "


def test_a_product_category_keeps_the_order_of_its_inputs_but_for_a_sets(pair: Any) -> None:
    c, d = pair
    assert list(RooMultiCategory("m", "m", [d, c]).states())[:2] == ["{u;a}", "{v;a}"]
    assert RooMultiCategory("m", "m", {d, c}).getLabel() == "{a;u}"


def test_a_copy_of_a_super_category_lists_its_inner_one_twice(pair: Any) -> None:
    made = RooSuperCategory("s", "s", pair)
    assert len(made.printed_servers()) == 1
    for copied in (made.clone("t"), copy.deepcopy(made)):
        assert len(copied.printed_servers()) == 2
        assert len(copied.servers()) == 1
    assert "/VS RooMultiCategory::s_internalMultiCat" in made.printTree("")


def test_a_super_categorys_state_is_set_through_its_inputs(pair: Any) -> None:
    made = RooSuperCategory("s", "s", pair)
    assert made.setLabel("{b;v}") is False
    assert [one.getCurrentLabel() for one in pair] == ["b", "v"]
    assert made.compute({}) == 3.0
    assert made.setLabel("{z;v}") is True


def test_a_constant_is_not_derived_from_anything() -> None:
    assert RooConstVar("1", "1", 1.0).isDerived() is False


@pytest.fixture
def channels() -> RooWorkspace:
    w = RooWorkspace("w")
    w.factory("SUM::a(n1[30,0,1000]*Gaussian::g1(x[0,10],m1[3],2))")
    w.factory("SUM::b(n2[10,0,1000]*Gaussian::g2(x,m2[5],1),n3[60,0,1000]*Uniform::u(x))")
    w.factory("SIMUL::s(c[A,B],A=a,B=b)")
    w.var("x").setVal(4)
    return w


def test_a_channel_counts_for_its_share_of_the_events_expected(channels: RooWorkspace) -> None:
    observables = RooArgSet(channels.var("x"))
    for label, value in (("A", 0.0566045591), ("B", 0.0841970863)):
        channels.cat("c").setLabel(label)
        assert channels.pdf("s").getVal(observables) == pytest.approx(value, rel=1e-8)


def test_channels_expecting_nothing_have_no_share(channels: RooWorkspace) -> None:
    for name in ("n1", "n2", "n3"):
        channels.var(name).setVal(0.0)
    assert np.isnan(channels.pdf("s")._shares(["x"])["A"])


def test_channels_that_are_shapes_alone_count_for_one_each() -> None:
    w = RooWorkspace("w")
    w.factory("SIMUL::s(c[A,B],A=Uniform::u(x[0,10]),B=Uniform::v(x))")
    assert w.pdf("s").getVal(RooArgSet(w.var("x"))) == pytest.approx(0.1)


def test_a_copied_mixing_decay_renames_its_time() -> None:
    w = RooWorkspace("w")
    w.factory("BMixDecay::d(t[-10,10],mix[mixed=-1,unmixed=1],tag[B0=1,B0bar=-1],tau[1.5],"
              "dm[0.5],w[0.1],dw[0],TruthModel(t),DoubleSided)")  # fmt: skip
    made = w.pdf("d")
    assert "t" in [proxy.name for proxy in made.clone("e")._proxies]


def test_a_workspace_prints_its_data_its_sets_and_its_snapshots(capsys: Any) -> None:
    w = RooWorkspace("w")
    w.factory("Gaussian::g(x[0,-5,5],m[1,-2,2],s[1])")
    w.factory("GaussModel::gm(x,0,1)")
    w.Import(w.pdf("g").generate(RooArgSet(w.var("x")), 3))
    w.defineSet("obs", "x")
    w.saveSnapshot("start", "m,s")
    capsys.readouterr()
    w.Print()
    printed = capsys.readouterr().out
    for section in (
        "analytical resolution models\n----------------------------\nRooGaussModel::gm[",
        "datasets\n--------\nRooDataSet::gData(x)\n",
        "parameter snapshots\n-------------------\nstart = (m=1,s=1[C])\n",
        "named sets\n----------\nobs:(x)\n",
    ):
        assert section in printed


def test_the_bracket_operator_defines_states_and_sets_the_first_states_index() -> None:
    cat = RooCategory()
    cat["0Lep"] = 1
    cat["1Lep"] = 2
    assert (cat.getCurrentIndex(), cat.getCurrentLabel()) == (1, "0Lep")
    assert cat["2Lep"] == 3
    assert cat.states() == {"0Lep": 1, "1Lep": 2, "2Lep": 3}
    other = RooCategory()
    other["test1"] = 1
    other["test2"] = 2
    assert (other.getCurrentIndex(), other.getCurrentLabel()) == (1, "test1")


def test_a_categorys_iterator_steps_through_the_states() -> None:
    cat = RooCategory("c", "c", {"a": 0, "b": 1, "c": 2})
    stepped = cat.begin() + 1
    assert (stepped.first, stepped.second) == ("b", 1)
    assert list(cat.begin()) == [("a", 0), ("b", 1), ("c", 2)]
    assert (cat.begin() + 1) - cat.begin() == 1
    assert (cat.begin() + 2) - 1 == cat.begin() + 1
    assert cat.end() - cat.begin() == 3
    assert cat.begin()[2].first == "c"
    with pytest.raises(AttributeError):
        _ = cat.begin().missing


def test_a_categorys_ranges_are_added_by_label_or_index_and_cleared() -> None:
    cat = RooCategory("c", "c", {"one": 0, "two": 1, "three": 2, "four": 3})
    cat.addToRange("odds", "one,three")
    cat.addToRange("evens", 1)
    cat.addToRange("evens", "four")
    assert cat.range_indices("odds") == [0, 2]
    assert cat.range_indices("evens") == [1, 3]
    assert cat.isStateInRange("evens", "four")
    assert cat.isStateInRange("evens", 1)
    assert not cat.isStateInRange("evens", "one")
    assert cat.hasRange("odds") and not cat.hasRange("") and not cat.hasRange("none")
    cat.setIndex(0)
    assert cat.inRange("odds") and not cat.inRange("") and not cat.inRange("none")
    assert cat.inRange(None)
    cat.setRange("odds", "two")
    assert cat.range_indices("odds") == [1]
    cat.clearRange("odds")
    assert not cat.hasRange("odds")
    cat.clearRange("missing", True)
    cat.addToRange("empty", 99)
    assert cat.range_indices("empty") == []
    assert cat.label() == "one"
