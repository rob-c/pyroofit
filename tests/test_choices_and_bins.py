"""Fits over a choice of densities, and fits that average a density over each bin.

The numbers and the messages are ROOT 6.40.04's, of the same objects.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.fitting.minimizer import RooMinimizer
from pyroofit.functions import RooFormulaVar
from pyroofit.kronrod import integrate, rules
from pyroofit.pdfs.basic import RooExponential, RooGaussian, RooPowerSum, RooUniform
from pyroofit.pdfs.binsampling import RooBinSamplingPdf, bin_sampled
from pyroofit.pdfs.extend import RooExtendPdf
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.pdfs.histpdf import RooHistFunc, RooHistPdf
from pyroofit.pdfs.multipdf import RooMultiPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.pdfs.simultaneous import RooSimultaneous
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar
from rootsnumbers import ROOTS_MACHINE


def _lines(capsys: Any, *without: str) -> list[str]:
    said = capsys.readouterr().out.splitlines()
    return [one.partition(" -- ")[2] for one in said if one.startswith("[#") and
            not any(word in one for word in ("NLL object", "CPU library", *without))]  # fmt: skip


class Choice:
    """An exponential or a Gaussian, and 200 events of the Gaussian."""

    def __init__(self) -> None:
        self.x = RooRealVar("x", "", 0, 10)
        self.slope = RooRealVar("l", "", -0.3, -2.0, 0.0)
        self.mean = RooRealVar("m", "", 4, 0, 10)
        self.sigma = RooRealVar("s", "", 1.5, 0.1, 5)
        self.expo = RooExponential("e", "", self.x, self.slope)
        self.gauss = RooGaussian("g", "", self.x, self.mean, self.sigma)
        self.index = RooCategory("i", "")
        both = RooArgList(self.expo, self.gauss)
        self.multi = RooMultiPdf("mu", "", self.index, both)
        generator().SetSeed(4)
        self.data = self.gauss.generate(self.x, 200)


def _named(args: Any) -> list[str]:
    return [one.GetName() for one in args]


def test_a_choice_is_normalised_by_what_it_chooses() -> None:
    made = Choice()
    made.x.setVal(3)
    on = RooArgSet(made.x)
    assert made.multi.getVal() == pytest.approx(0.406569659740599, rel=1e-13)
    assert made.multi.getVal(on) == pytest.approx(0.128361648070476, rel=1e-13)
    share = made.multi.fraction(frozenset("x"), {}, frozenset("x"), None)
    assert share == pytest.approx(1.0, rel=1e-14)


def test_a_choice_is_made_of_everything_but_depends_on_one() -> None:
    made = Choice()
    assert _named(made.multi.getVariables()) == ["i", "l", "x"]
    assert _named(made.multi.getVariables(False)) == ["i", "l", "m", "s", "x"]
    assert _named(made.multi.servers()) == ["i", "e", "g", "conste", "constg"]
    assert made.multi.dependents() == {"i", "l", "x"}
    made.index.setIndex(1)
    assert made.multi.dependents() == {"i", "m", "s", "x"}
    assert made.multi.getNumPdfs() == 2 and made.multi.getPdf(1) is made.gauss
    assert made.multi.indexCategory() is made.index


def test_a_choice_costs_its_free_parameters() -> None:
    made = Choice()
    assert made.multi.getCorrection() == 1.0
    made.index.setIndex(1)
    assert made.multi.getCorrection() == 1.5
    for penalty, cost in ((2.0, 6.0), (RooMultiPdf.AIC, 3.0), (RooMultiPdf.PVAL, 1.5)):
        made.multi.setCorrectionFactor(penalty)
        assert made.multi.getCorrection() == cost


def test_the_parameters_left_out_are_asked_for_by_not_stripping_them() -> None:
    made = Choice()
    filled = RooArgSet()
    assert made.multi.getParameters(made.data, filled, False) is False
    assert [one.GetName() for one in filled] == ["i", "l", "m", "s"]
    assert [one.GetName() for one in made.multi.getParameters(made.data, False)] == list("ilms")
    chi2 = made.multi.createChi2(made.data.binnedClone())
    assert _named(chi2.getParameters(None, False)) == list("ilms")
    profile = made.multi.createNLL(made.data).createProfile(RooArgSet(made.mean))
    assert _named(profile.getParameters(None, False)) == list("ilms")


def test_minimising_tries_each_choice_and_ends_at_the_best(capsys: Any) -> None:
    made = Choice()
    nll = made.multi.createNLL(made.data)
    assert nll.getVal() == pytest.approx(460.011406379284, rel=1e-13)
    made.index.setIndex(1)  # the penalty stays what it was
    assert nll.getVal() == pytest.approx(365.792371510966, rel=1e-13)
    made.index.setIndex(0)
    minimizer = RooMinimizer(nll)
    minimizer.setPrintLevel(-1)
    _lines(capsys)
    assert minimizer.minimize("Minuit2", "Migrad") == 2  # flat parameters: HESSE fails
    assert _lines(capsys) == [
        "Freezing disconnected parameters: (m,s)",
        "Unfreezing disconnected parameters: (m,s)",
        "Freezing disconnected parameters: (l)",
        "Unfreezing disconnected parameters: (l)",
        "Freezing disconnected parameters: (l)",
        "All NLL Values per Combination:",
        "Combo: [0], NLL: 444.141",
        "Combo: [1], NLL: 363.702",
        "DP Best Indices: [1], NLL = 363.702",
        "Unfreezing disconnected parameters: (l)",
    ]
    assert minimizer.hesse() == 302
    assert _lines(capsys) == [
        "Freezing disconnected parameters: (l)",
        "RooMinimizer::calculateHessErrors() Error when calculating Hessian",
        "Unfreezing disconnected parameters: (l)",
    ]
    result = minimizer.save()
    # The distance left to the minimum is a difference of nearly equal numbers: rounding each
    # product and sum twice, as x86-64 does, moves it by four parts in a thousand.
    assert result.edm() == pytest.approx(1.36693e-07, rel=1e-5 if ROOTS_MACHINE else 1e-2)
    assert made.slope.getVal() == pytest.approx(-0.148338, rel=1e-5)
    result.Print("v")
    assert "                     i         _pdf1(idx = 1)\n" in capsys.readouterr().out


def test_a_constant_choice_is_fitted_as_it_is(capsys: Any) -> None:
    made = Choice()
    made.index.setIndex(1)
    made.index.setConstant(True)
    minimizer = RooMinimizer(made.multi.createNLL(made.data))
    minimizer.setPrintLevel(-1)
    _lines(capsys)
    none = "[fitFCN] No discrete parameters, performing continuous minimization only"
    frozen = "Freezing disconnected parameters: (l)"
    assert minimizer.migrad() == 0  # its other parameters fixed beforehand
    assert _lines(capsys) == [frozen, none, f"Un{frozen[0].lower()}{frozen[1:]}"]
    assert made.mean.getError() > 0 and made.slope.getError() == 0
    assert minimizer.hesse() == 0 and minimizer.minos(RooArgSet(made.mean)) == 0
    assert made.mean.getErrorHi() > 0


def _two_samples(x: Any, y: Any, which: Any) -> RooDataSet:
    data = RooDataSet("d", "", RooArgSet(x, y, which))
    for state, one, values in ((0, x, (0.2, 0.5, 1.1, 2.0)), (1, y, (0.4, 1.0, 3.0))):
        which.setIndex(state)
        for value in values:
            one.setVal(value)
            data.add(RooArgSet(x, y, which))
    return data


def test_a_choice_of_choices_is_only_tried_next_to_the_best(capsys: Any) -> None:
    """Two indices of three and two states: the corner across both is reached from its
    neighbour."""
    x, y = RooRealVar("x", "", 0, 10), RooRealVar("y", "", 0, 10)
    common = RooRealVar("c", "", -0.2, -3.0, 0.0)
    slopes = [RooFormulaVar(f"f{k}", f"c*{k}", RooArgList(common)) for k in (1, 2, 4)]
    over = [RooExponential(f"e{k}", "", x, one) for k, one in enumerate(slopes)]
    with_y = [RooUniform("u", "", RooArgSet(y)), RooExponential("w", "", y, common)]
    one = RooMultiPdf("one", "", RooCategory("i", ""), RooArgList(*over))
    two = RooMultiPdf("two", "", RooCategory("j", ""), RooArgList(*with_y))
    which = RooCategory("which", "", {"a": 0, "b": 1})
    both = RooSimultaneous("both", "", {"a": one, "b": two}, which)
    minimizer = RooMinimizer(both.createNLL(_two_samples(x, y, which)))
    minimizer.setPrintLevel(-1)
    assert minimizer.minimize("Minuit2") == 0  # a covariance each descent goes on from
    said = [one for one in _lines(capsys) if one.startswith(("Combo", "DP"))]
    assert said == [
        "Combo: [0, 0], NLL: 15.5545",
        "Combo: [0, 1], NLL: 12.9582",
        "Combo: [1, 0], NLL: 15.5545",
        "Combo: [1, 1], NLL: 12.8435",
        "Combo: [2, 0], NLL: 15.5545",
        "Combo: [2, 1], NLL: 13.4207",
        "DP Best Indices: [1, 1], NLL = 12.8435",
    ]
    assert common.getVal() == pytest.approx(-0.578801, rel=1e-6)
    assert common.getError() == pytest.approx(0.222531, rel=1e-5)


def test_a_density_is_averaged_over_each_bin_by_gauss_and_kronrod() -> None:
    x, c = RooRealVar("x", "", 0, 3), RooRealVar("c", "", -0.5, -5, 5)
    x.setBins(3)
    expo = RooExponential("e", "", x, c)
    mean = RooBinSamplingPdf("b", "", x, expo, 1e-8)
    x.setVal(1.2)
    on = RooArgSet(x)
    assert mean.getVal() == pytest.approx(2 * (math.exp(-0.5) - math.exp(-1)), rel=1e-14)
    assert mean.getVal(on) == pytest.approx(mean.getVal() / expo.getNorm(on), rel=1e-14)
    assert mean.value({"x": np.array([0.1, 1.2, 3.0])}) == pytest.approx(
        [2 * (math.exp(-k / 2) - math.exp(-(k + 1) / 2)) for k in range(3)], rel=1e-14
    )


def test_but_for_its_value_a_bin_average_is_the_density_inside_it() -> None:
    x = RooRealVar("x", "", 0, 3)
    x.setBins(3)
    on = RooArgSet(x)
    expo = RooExponential("e", "", x, RooRealVar("c", "", -0.5, -5, 5))
    mean = RooBinSamplingPdf("b", "", x, expo, 1e-8)
    assert mean.createIntegral(on).GetName() == "e_Int[x]"
    assert mean.createIntegral(on).getVal() == expo.createIntegral(on).getVal()
    whole = mean.fraction(frozenset("x"), {}, frozenset("x"), None)
    assert whole == 1.0 and mean.analytic_names(frozenset("x"), None) == {"x"}
    assert mean.analytic(frozenset("x"), {}, None) == expo.analytic(frozenset("x"), {}, None)
    assert mean.compute({"x": 1.2}) == pytest.approx(expo.compute({"x": 1.0}), rel=0.3)
    data = RooDataSet("d", "", on)
    assert bin_sampled(expo, data, -1.0) is expo
    assert mean.pdf() is expo and mean.observable() is x and mean.epsilon() == 1e-8
    assert mean.bin_boundaries("x") == [0, 1, 2, 3] and mean.bin_boundaries("y") is None
    assert mean.isBinnedDistribution() and mean.selfNormalized()
    with pytest.raises(ValueError, match="The PDF e needs to depend on the observable y"):
        RooBinSamplingPdf("b", "", RooRealVar("y", "", 0, 1), expo)


def test_a_bin_the_rule_does_not_settle_is_bisected() -> None:
    x, at = RooRealVar("x", "", 0, 2), RooRealVar("at", "", 0.3, 0, 2)
    x.setBins(2)
    kink = RooGenericPdf("k", "", "abs(x-at)", RooArgList(x, at))
    mean = RooBinSamplingPdf("b", "", x, kink, 1e-10)
    found = mean.value({"x": np.array([0.5, 1.5]), "at": np.array([0.3, 0.3])})
    assert found == pytest.approx([(0.3**2 + 0.7**2) / 2, 1.2], rel=1e-9)

    def root(points: Any) -> Any:
        return np.sqrt(np.abs(points - 0.3))

    values, settled = rules(root, np.array([0.0, 0.3]), np.array([1.0, 0.3]), 1e-9, 1e-9)
    assert settled.tolist() == [False, True] and values[1] == 0
    assert values[0] == pytest.approx(integrate(root, 0.0, 1.0, limit=1).value, rel=1e-14)


class Counts:
    """Three bins, a template for them and an extended exponential."""

    def __init__(self, *counts: float) -> None:
        self.x = RooRealVar("x", "", 0, 3)
        self.x.setBins(3)
        self.n = RooRealVar("n", "", 10, 0, 50)
        shape = RooExponential("e", "", self.x, RooRealVar("c", "", -0.5, -5, 5))
        self.expo = RooExtendPdf("ee", "", shape, self.n)
        self.data = self.hist("D", counts)
        self.scale = RooRealVar("mu", "", 1, 0, 5)
        func = RooHistFunc("f", "", RooArgSet(self.x), self.hist("th", (4, 5, 6)))
        self.sum = RooRealSumPdf("p", "", RooArgList(func), RooArgList(self.scale), True)
        self.sum.setAttribute("BinnedLikelihood")

    def hist(self, name: str, counts: Any) -> RooDataHist:
        made = RooDataHist(name, "", RooArgSet(self.x))
        for centre, count in zip((0.5, 1.5, 2.5), counts, strict=True):
            self.x.setVal(centre)
            made.add(RooArgSet(self.x), count)
        return made


def _two(nll: Any, par: Any, values: tuple[float, float]) -> list[float]:
    return [par.setVal(value) or nll.getVal() for value in values]


@pytest.mark.parametrize(
    ("mode", "binned", "unbinned"),
    [
        ("none", (5.90298831333082, 6.72988861078595), (2.71655740048312, 3.44030650292544)),
        ("Initial", (5.90298831333082, 6.72988861078595), (2.71655740048312, 3.44030650292544)),
        (True, (5.90298831333082, 6.72988861078595), (2.71655740048312, 3.44030650292544)),
        ("bin", (0.870399006560491, 1.69729930401562), (4.55757171096701, 5.28132081340933)),
    ],
)
def test_an_offset_moves_what_minuit_sees_and_bins_offset_the_likelihood_itself(
    mode: Any, binned: Any, unbinned: Any
) -> None:
    offset = RooCmdArg("Offset", mode)
    made = Counts(3, 7, 4)
    found = _two(made.sum.createNLL(made.data, offset), made.scale, (1, 1.3))
    assert found == pytest.approx(binned, rel=1e-13)
    made = Counts(3, 0, 4)
    found = _two(made.expo.createNLL(made.data, offset), made.n, (10, 12))
    assert found == pytest.approx(unbinned, rel=1e-13)


def test_an_empty_bin_has_no_offset_likelihood() -> None:
    made = Counts(3, 0, 4)
    nll = made.sum.createNLL(made.data, RooCmdArg("Offset", "bin"))
    assert math.isnan(nll.getVal())


def test_events_without_weight_take_no_offset_and_squares_take_the_scale() -> None:
    made = Counts(3, 0, 4)
    nll = made.expo.createNLL(made.data, RooCmdArg("Offset", "bin"))
    whole = nll.getVal()
    nll.w, nll.columns["x"] = np.array([3.0, 0.0, 4.0]), np.array([0.5, 1.5, 2.5])
    nll._templates.clear()
    assert nll.getVal() == pytest.approx(whole, rel=1e-13)


@pytest.mark.parametrize(
    ("precision", "binned", "events"),
    [(-1.0, -5.61938699414912, None), (0.0, -5.76491770804772, 9.51151614369298),
     (1e-3, -5.76491770804772, 9.39072604170747)],
)  # fmt: skip
def test_a_fit_integrates_over_bins_when_told_or_for_a_histogram(
    precision: float, binned: float, events: Any
) -> None:
    made = Counts(3, 7, 4)
    made.n.setVal(12)
    bins = RooCmdArg("IntegrateBins", precision)
    assert made.expo.createNLL(made.data, bins).getVal() == pytest.approx(binned, rel=1e-13)
    data = RooDataSet("ds", "", RooArgSet(made.x))
    for value in (0.3, 2.9):
        made.x.setVal(value)
        data.add(RooArgSet(made.x))
    if events is not None:
        assert made.expo.createNLL(data, bins).getVal() == pytest.approx(events, rel=1e-13)
    template = RooHistPdf("h", "", RooArgSet(made.x), made.data)
    assert bin_sampled(template, made.data, 0.0) is template


def test_each_channel_of_a_simultaneous_fit_is_averaged_for_itself() -> None:
    made = Counts(3, 7, 4)
    which = RooCategory("which", "", {"a": 0, "b": 1})
    flat = RooUniform("flat", "", RooArgSet(made.x))
    both = RooSimultaneous("both", "", {"a": made.expo, "b": flat}, which)
    data = RooDataHist("d", "", RooArgSet(made.x, which))
    both.createNLL(data, RooCmdArg("IntegrateBins", 1e-3))
    wrapped = both.getPdf("a")
    assert wrapped.GetName() == "ee_binSampling" and wrapped.epsilon() == 1e-3
    assert wrapped in both.servers()
    assert wrapped.canBeExtended() and wrapped.expected(frozenset("x")) == 10


def test_bins_are_not_integrated_over_in_two_dimensions(capsys: Any) -> None:
    x, y = RooRealVar("x", "", 0, 1), RooRealVar("y", "", 0, 1)
    flat = RooUniform("flat", "", RooArgSet(x, y))
    data = RooDataSet("d", "", RooArgSet(x, y))
    assert bin_sampled(flat, data, 0.0) is flat and not _lines(capsys)
    assert bin_sampled(flat, data, 1e-3) is flat
    assert _lines(capsys) == ["Integration over bins was requested, but this is currently only "
                              "implemented for 1-D fits."]  # fmt: skip


def test_a_power_law_integrates_in_closed_form() -> None:
    x, a = RooRealVar("x", "", 1, 4), RooRealVar("a", "", -1, -5, 5)
    law = RooPowerSum("p", "", x, RooArgList(2.0, 3.0), RooArgList(a, 1.0))
    on = RooArgSet(x)
    assert law.createIntegral(on).getVal() == pytest.approx(2 * math.log(4) + 22.5, rel=1e-14)
    a.setVal(0.5)
    assert law.createIntegral(on).getVal() == pytest.approx(28 / 3 + 22.5, rel=1e-14)
    nothing = RooPowerSum("q", "", x, RooArgList(), RooArgList())
    assert nothing.analytic(frozenset("x"), {}, None) == 3
    assert law.analytic_names(frozenset("a"), None) == frozenset()


def test_a_bin_integrator_says_it_makes_up_its_bins_before_the_integral_is_announced(
    capsys: Any,
) -> None:
    from pyroofit.integration import integral

    made = Counts(3, 7, 4)
    shape = made.expo.pdf
    config = shape.specialIntegratorConfig(True)
    config.method1D().setLabel("RooBinIntegrator")
    shape.setForceNumInt(True)
    capsys.readouterr()
    shape.createIntegral(RooArgSet(made.x)).getVal()
    warning, line = _lines(capsys)
    assert "substituting default binning of 100 bins" in warning
    assert line.startswith("RooRealIntegral::init(e_Int[x]) using numeric integrator RooBin")
    other = RooExponential("o", "", made.x, RooRealVar("k", "", -1, -2, 0))
    other.specialIntegratorConfig(True).method1D().setLabel("RooBinIntegrator")
    other.setForceNumInt(True)
    integral(other, frozenset("x"), {})  # one that is not announced says it as it is made
    assert len(_lines(capsys)) == 1


def test_a_long_search_for_the_last_events_is_announced_once(capsys: Any) -> None:
    from pyroofit.generation.binned import _fixed_total, _say_costly

    pdf = RooUniform("u", "", RooArgSet(RooRealVar("x", "", 0, 1)))
    said = ("RooAbsPdf::generateBinned(u) Performing costly accept/reject sampling. If this "
            "takes too long, use extended mode to speed up the process.")  # fmt: skip
    weights = np.array([1.0, 1e-3])
    assert sum(_fixed_total(weights, [0, 0], 1.0)) == 1
    found = _fixed_total(weights, [0, 2], 1.0, lambda: _say_costly(pdf))
    assert found == [0, 1]  # nothing to take from the first
    assert _lines(capsys) == [said]


def test_a_likelihood_is_a_function_of_its_parameters_one_of_which_may_be_held(
    capsys: Any,
) -> None:
    made = Choice()
    made.sigma.setConstant(True)
    nll = made.gauss.createNLL(made.data)
    here = nll.getVal()
    scanned = nll.compute({"m": np.array([4.0, 3.5])})
    assert scanned[0] == here == nll.compute({}) and scanned[1] != here
    minimizer = RooMinimizer(nll)
    minimizer.setPrintLevel(-1)
    assert minimizer.migrad() == 0
    minimizer.save().Print("v")
    assert "                     s    1.5000e+00\n" in capsys.readouterr().out


def test_terms_of_nothing_expected_are_not_numbers_unless_nothing_came() -> None:
    made = Counts(0, 7, 4)
    assert math.isnan(made.expo.extendedTerm(3.0, 0.0))
    assert made.expo.extendedTerm(0.0, 0.0, 0.0, True) == 0.0
    made.scale.setVal(0)
    assert made.sum.createNLL(Counts(0, 0, 0).data).getVal() == 0.0


def test_a_multi_real_selects_the_model_its_category_index_names() -> None:
    from pyroofit.pdfs.multipdf import RooMultiReal
    from pyroofit.variables import RooRealVar

    first = RooRealVar("model1", "model1", 5.0)
    second = RooRealVar("model2", "model2", 10.0)
    index = RooCategory("index", "index")
    multi = RooMultiReal("multi", "multi", index, RooArgList(first, second))
    assert multi.getNumModels() == 2
    index.setIndex(0)
    assert multi.getVal() == 5.0 and multi.getCurrentReal() is first
    index.setIndex(1)
    assert multi.getVal() == 10.0 and multi.getCurrentReal() is second


def test_a_multi_real_lists_only_the_selected_models_parameters_when_stripping() -> None:
    from pyroofit.pdfs.multipdf import RooMultiReal
    from pyroofit.variables import RooRealVar

    first = RooRealVar("model1", "model1", 5.0, 0.0, 10.0)
    second = RooRealVar("model2", "model2", 10.0, 5.0, 15.0)
    observable = RooRealVar("x", "x", 0.0, -1.0, 1.0)
    index = RooCategory("index", "index")
    multi = RooMultiReal("multi", "multi", index, RooArgList(first, second))
    observables, params = RooArgSet(observable), RooArgSet()
    index.setIndex(0)
    multi.getParameters(observables, params, True)
    assert [one.GetName() for one in params] == ["index", "model1"]
    index.setIndex(1)
    multi.getParameters(observables, params, True)
    assert [one.GetName() for one in params] == ["index", "model2"]
