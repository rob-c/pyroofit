"""The integrals likelihoods say they make, channel by channel and term by term.

``reference/channelintegrals.out`` is what ROOT 6.40.04 says of ``reference/channelintegrals.C``,
but for the messages that are not of an integral.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyroofit.categories import RooCategory
from pyroofit.channelnames import called, in_channel, made_before, variable
from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.extend import RooExtendPdf
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.pdfs.simultaneous import RooSimultaneous
from pyroofit.workspace import RooWorkspace

TEXT = (Path(__file__).parent / "reference" / "channelintegrals.out").read_text()
SECTIONS = dict(part.split("\n", 1) for part in TEXT.split("=== ")[1:])


MODEL = (
    *("x[0,10]", "y[0,10]", "a[2,0.1,5]", "b[3,0.1,5]", "n[50,0,1000]", "m[70,0,1000]"),
    *("expr::f1('1+a*x*x',a,x)", "expr::f2('2+b*x',b,x)", "expr::f3('1+a*y',a,y)"),
    *("EXPR::g1('1+a*x',a,x)", "EXPR::g2('1+b*y*y',b,y)", "Gaussian::k(a,2,1)"),
)


@pytest.fixture
def w():
    made = RooWorkspace("w")
    for one in MODEL:
        made.factory(one)
    return made


def _conditional(w, name, density, variable):
    return RooProdPdf(name, "", [w.pdf("k")],
                      RooCmdArg("Conditional", [density], [w.var(variable)]))  # fmt: skip


def _channels(w):
    """The macro's pairs of channels, and whether their likelihood is extended."""
    f1, f2, f3 = (w.function(name) for name in ("f1", "f2", "f3"))
    g1, g2, n, m = w.pdf("g1"), w.pdf("g2"), w.var("n"), w.var("m")
    s1 = RooRealSumPdf("s1", "", [f1, f2], [n, m], True)
    s2 = RooRealSumPdf("s2", "", [f1, f2], [n, m], False)
    s3 = RooRealSumPdf("s3", "", [f3], [n], True)
    added = RooAddPdf("ap", "", [g1, s1], [n, m])
    product = _conditional(w, "pp", s1, "x")
    return {
        "generic": (g1, g2, False),
        "sums": (s1, s3, True),
        "sums not extended": (s1, s3, False),
        "product": (product, g2, False),
        "products": (product, _conditional(w, "pq", s3, "y"), True),
        "added": (added, RooExtendPdf("ep", "", g2, n), True),
        "mixed": (s2, g2, False),
    }


def _said(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if "RealIntegral" in line]


@pytest.mark.parametrize("title", [name for name in SECTIONS if name != "alone"])
def test_a_simultaneous_likelihood_says_the_integrals_root_says(w, capsys, title):
    first, second, extended = _channels(w)[title]
    index = RooCategory("c", "c", {"A": 0, "B": 1})
    observables = [w.var("x"), w.var("y"), index]
    data = RooDataSet("d", "d", observables)
    for i in range(40):
        w.var("x").setVal(i / 4)
        w.var("y").setVal(10 - i / 4)
        index.setIndex(i % 2)
        data.add(observables)
    both = RooSimultaneous("s", "s", {"A": first, "B": second}, index)
    nll = both.createNLL(data, RooCmdArg("Extended", extended))
    assert _said(capsys) == []
    nll.getVal()
    nll.getVal()
    expected = [line for line in SECTIONS[title].splitlines() if not line.startswith("--")]
    assert _said(capsys) == expected


def test_a_likelihood_of_one_density_says_its_integrals_by_their_own_names(w, capsys):
    data = RooDataSet("e", "e", [w.var("x")])
    for i in range(40):
        w.var("x").setVal(i / 4)
        data.add([w.var("x")])
    nll = _channels(w)["sums"][0].createNLL(data, RooCmdArg("Extended", True))
    nll.getVal()
    expected = [line for line in SECTIONS["alone"].splitlines() if not line.startswith("--")]
    assert _said(capsys) == expected[:2]


def test_a_channel_counted_bin_by_bin_says_no_integral(w, capsys):
    binned, plain, _ = _channels(w)["sums"]
    binned.setAttribute("BinnedLikelihood")
    index = RooCategory("c", "c", {"A": 0, "B": 1})
    both = RooSimultaneous("s", "s", {"A": binned, "B": plain}, index)
    both.announce_channels(frozenset({"x", "y"}), None, False)
    assert all("_B_" in line for line in _said(capsys))


def test_a_sum_says_nothing_of_a_term_without_the_variable(w, capsys):
    total = RooRealSumPdf("t", "", [w.function("f1"), w.function("f3")], [w.var("n")] * 2, True)
    total.announce_inner(frozenset({"x"}), None)
    assert len(_said(capsys)) == 1


def test_a_sum_told_to_be_integrated_numerically_says_nothing_of_its_terms(w, capsys):
    one = _channels(w)["sums"][0]
    one.setForceNumInt(True)
    one.announce_inner(frozenset({"x"}), None)
    assert _said(capsys) == []


def test_an_integrals_name_is_the_one_it_was_made_with_before_or_after_the_renaming():
    assert called("f_Int[x]") == "f_Int[x]"
    with in_channel("A"):
        assert (called("f_Int[x]"), variable("x")) == ("_A_f_Int[x]", "_A_x")
        with made_before():
            assert (called("f_Int[x]"), variable("x")) == ("f_Int[x]", "_A_x")
    with in_channel("A", after=True), made_before():
        assert called("f_Int[x,y|r]") == "_A_f_Int[_A_x,_A_y|r]"
        assert called("f") == "_A_f"
