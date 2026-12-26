"""What the HS3 standard's classes needed: forms, proxies and lists of ROOT's that were missing.

The values and words are ROOT 6.40.04's, printed by ``reference/odds.C``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.derivative import RooDerivative
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooGaussian, RooPowerSum
from pyroofit.pdfs.histpdf import RooHistFunc
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.shapes import RooLognormal
from pyroofit.pdfs.simultaneous import RooSimultaneous
from pyroofit.variables import RooRealVar, real_constant
from pyroofit.workspace import RooWorkspace

#: ROOT reads the logarithms of this one from ``lognormal_pdf``, in another order of operations
#: than the batch evaluation kept here.
ROUNDING = 1e-15


@pytest.fixture
def x():
    return RooRealVar("x", "x", 2, 0.5, 10)


@pytest.fixture
def m():
    return RooRealVar("m", "m", 0.6, 0.1, 3)


def test_a_lognormals_integral_takes_a_parameter_that_is_a_batch(x, m) -> None:
    density = RooLognormal("l", "l", x, m, RooRealVar("k", "k", 0.4, 0.1, 0.9))
    values = density.analytic(frozenset({"x"}), {"m": np.array([0.5, 0.6])}, None)
    assert list(values) == pytest.approx([0.4994611444766298, 0.5777912254180604])


def test_a_lognormal_of_the_standard_is_of_the_logarithms_mean_and_width(x, m):
    density = RooLognormal("l", "l", x, m, RooRealVar("k", "k", 0.4, 0.1, 0.9), True)
    assert density.useStandardParametrization() is True
    assert density.getVal() == pytest.approx(0.48533848546937147, rel=ROUNDING)
    assert density.getVal(RooArgSet(x)) == pytest.approx(0.48564111531285897, rel=ROUNDING)
    assert density.createIntegral([x]).getVal() == pytest.approx(0.99937684468232768, rel=ROUNDING)
    x.setRange("r", 1, 3)
    part = density.createIntegral([x], "r").getVal()
    assert part == pytest.approx(0.82690798987195513, rel=ROUNDING)


def test_both_forms_of_a_lognormal_are_one_density(x, m):
    ours = RooLognormal("l", "l", x, m, real_constant(1.5))
    logs = RooLognormal("s", "s", x, math.log(0.6), math.log(1.5), True)
    assert ours.getVal() == pytest.approx(logs.getVal(), rel=1e-14)
    total = ours.createIntegral([x]).getVal()
    assert total == pytest.approx(logs.createIntegral([x]).getVal(), rel=1e-14)


def test_a_lognormal_warns_of_parameters_that_can_leave_where_it_is_one(x, m, capsys):
    RooLognormal("l2", "l2", x, m, RooRealVar("z", "z", 0.4, 0, 0.9), True)
    ours = RooLognormal("l3", "l3", x, m, RooRealVar("o", "o", 1.4, 0.5, 2))
    assert ours.useStandardParametrization() is False
    assert capsys.readouterr().out.splitlines() == [
        "[#0] WARNING:InputArguments -- The parameter 'z' with range [0, 0.9] of the RooLognormal "
        "'l2' exceeds the safe range of (0, inf). Advise to limit its range.",
        "[#0] ERROR:InputArguments -- The parameter 'z' with range [0, 0.9] of the RooLognormal "
        "'l2' can reach the unsafe value 0 . Advise to limit its range.",
        "[#0] ERROR:InputArguments -- The parameter 'o' with range [0.5, 2] of the RooLognormal "
        "'l3' can reach the unsafe value 1 . Advise to limit its range.",
    ]


def test_a_derivative_is_made_with_or_without_the_set_it_is_normalised_over(x, m, capsys):
    f = RooFormulaVar("f", "x*x*m", [x, m])
    RooDerivative("d", "d", f, x, 2, 0.01).Print()
    RooDerivative("d1", "d1", f, x, RooArgSet(m), 1, 0.01).Print()
    assert capsys.readouterr().out.splitlines() == [
        "RooDerivative::d[ nset=() function=f x=x ] = 1.2",
        "RooDerivative::d1[ nset=(m) function=f x=x ] = 2.394",
    ]
    plain = RooDerivative("d2", "d2", f, x)
    assert (plain.order(), plain.eps()) == (1, 0.001)
    with pytest.raises(ValueError, match="derivation order must be 1, 2 or 3"):
        RooDerivative("d3", "d3", f, x, 4)


def test_a_power_sum_prints_its_coefficients_and_exponents_as_lists(x, m, capsys):
    k = RooRealVar("k", "k", 0.4, 0.1, 0.9)
    RooPowerSum("p", "p", x, [m, k], [real_constant(1.0), real_constant(2.0)]).Print()
    said = "RooPowerSum::p[ x=x coefList=(m,k) expList=(1,2) ] = 2.8\n"
    assert capsys.readouterr().out == said


def test_a_named_range_is_no_uniform_binning_until_it_is_given_bins(x):
    x.setRange("r", 1, 3)
    assert not x.getBinning("r").isUniform()
    x.setBins(4, "r")
    binning = x.getBinning("r")
    assert binning.isUniform()
    assert (x.getMin("r"), x.getMax("r"), x.getBins("r")) == (1.0, 3.0, 4)


def _histogram(u, first):
    made = RooDataHist("h", "h", [u])
    made.set(0, first, -1)
    made.set(1, 2.0, -1)
    return made


def test_a_functions_histogram_is_embedded_once_or_beside_another_of_its_name(capsys):
    w = RooWorkspace("w")
    u = RooRealVar("u", "u", 0, 2)
    u.setBins(2)
    first = _histogram(u, 1.0)
    w.Import(RooHistFunc("one", "", [u], first), RooCmdArg("Silence"))
    w.Import(RooHistFunc("same", "", [u], first), RooCmdArg("Silence"))
    assert "importing dataset" in capsys.readouterr().out  # said even so, and once
    w.Import(RooHistFunc("other", "", [u], _histogram(u, 3.0)))
    said = "[#1] INFO:ObjectHandling -- RooWorkspace::import(w) importing "
    assert capsys.readouterr().out.splitlines() == [
        f"{said}dataset h",
        "[#1] INFO:ObjectHandling -- RooWorkSpace::import(w) changing name of dataset from  h "
        "to h_other",
        f"{said}RooHistFunc::other",
    ]
    assert [one.GetName() for one in w.allEmbeddedData()] == ["h", "h_other"]
    w.var("u").setVal(0.5)
    assert (w.function("other").getVal(), w.function("same").getVal()) == (3.0, 1.0)


def test_the_factory_takes_a_classs_own_enumerators_and_resolution_models_are_apart():
    w = RooWorkspace("w")
    w.factory("RooDecay::dec(t[-5,10],tau[1,0.1,3],TruthModel::tm(t),RooDecay::DoubleSided)")
    assert w.pdf("dec").getVal() == pytest.approx(0.0820849986238988, rel=1e-12)
    assert [one.GetName() for one in w.allPdfs()] == ["dec"]
    assert [one.GetName() for one in w.allResolutionModels()] == ["tm"]
    w.factory("Uniform::u(t)")
    assert w.allGenericObjects() == []


def test_the_factory_reads_a_number_for_a_parameter_that_is_one():
    w = RooWorkspace("w")
    w.factory("Lognormal::l(x[2,0.5,10],m[0.6,0.1,3],k[0.4,0.1,0.9],1)")
    assert w.pdf("l").useStandardParametrization() is True


# -- datasets and models of channels with variables of their own -----------------------


def _rows(data):
    found = []
    for index in range(data.numEntries()):
        row = data.get(index)
        values = row.getRealValue("x"), row.getRealValue("y")
        found.append((*(round(one, 5) for one in values), row.getCatLabel("c"), data.weight()))
    return found


def _combined(variables, parts, *options):
    index = RooCategory("c", "c", {"A": 0, "B": 1})
    given = RooCmdArg("Index", index), RooCmdArg("Import", parts), *options
    return RooDataSet("d", "d", variables, *given)


def test_a_variable_a_channel_has_not_stays_at_the_last_value_loaded():
    """As ROOT prints it: before any event of its own, at the value the variable had."""
    x, y = RooRealVar("x", "x", 5, 0, 10), RooRealVar("y", "y", 3, 0, 10)
    a, b = RooDataSet("a", "a", [x]), RooDataSet("b", "b", [y])
    for i in (1, 2):
        x.setVal(i)
        a.add([x])
        y.setVal(i + 5)
        b.add([y])
    x.setVal(9)
    y.setVal(8)
    assert _rows(_combined([x, y], {"A": a, "B": b})) == [
        (1.0, 8.0, "A", 1.0), (2.0, 8.0, "A", 1.0), (2.0, 6.0, "B", 1.0), (2.0, 7.0, "B", 1.0),
    ]  # fmt: skip
    nothing = RooDataSet("n", "n", [x])
    assert _rows(_combined([x, y], {"A": nothing, "B": b}))[0] == (9.0, 6.0, "B", 1.0)


def test_histograms_of_different_variables_are_combined_bin_by_bin():
    x, y = RooRealVar("x", "x", 9, 0, 10), RooRealVar("y", "y", 8, 0, 10)
    x.setBins(2)
    y.setBins(3)
    p, q = RooDataHist("p", "p", [x]), RooDataHist("q", "q", [y])
    for i in range(2):
        p.set(i, i + 1.0, -1)
    for i in range(3):
        q.set(i, i + 4.0, -1)
    both = _combined([x, y], {"A": p, "B": q}, RooCmdArg("WeightVar", "w"))
    assert _rows(both) == [
        (2.5, 8.0, "A", 1.0), (7.5, 8.0, "A", 2.0),
        (7.5, 1.66667, "B", 4.0), (7.5, 5.0, "B", 5.0), (7.5, 8.33333, "B", 6.0),
    ]  # fmt: skip


def test_channels_made_apart_share_what_has_one_name_once_in_a_workspace():
    """Each made its own ``alpha`` and its own constraint of it: the model has one of each."""
    x = RooRealVar("x", "x", 0, 10)
    parts = {}
    for label in ("A", "B"):
        alpha = RooRealVar("alpha", "alpha", 1, 0, 5)
        constraint = RooGaussian("constraint", "", alpha, 1, 1)
        own = RooGaussian(f"own_{label}", "", x, alpha, 1)
        parts[label] = RooProdPdf(f"p_{label}", "", [own, constraint])
    w = RooWorkspace("w")
    w.Import(RooSimultaneous("s", "s", parts, RooCategory("c", "c", {"A": 0, "B": 1})))
    alphas = {id(one) for node in w.components() for one in node.servers()
              if one.GetName() == "alpha"}  # fmt: skip
    constraints = {id(one) for node in w.components() for one in node.servers()
                   if one.GetName() == "constraint"}  # fmt: skip
    assert alphas == {id(w.var("alpha"))}
    assert constraints == {id(w.pdf("constraint"))}


def test_a_sum_of_densities_that_count_no_events_says_so_before_it_is_refused(x, capsys):
    g = RooGaussian("g", "g", x, 1, 1)
    with pytest.raises(ValueError, match="pdf g is not extendable"):
        RooAddPdf("a", "a", [g])
    said = "RooAddPdf::RooAddPdf(a) pdf g is not extendable, RooAddPdf constructor call is invalid!"
    assert capsys.readouterr().out == f"[#0] ERROR:InputArguments -- {said}\n"
