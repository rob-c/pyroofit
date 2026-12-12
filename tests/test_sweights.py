"""``RooStats::SPlot``: the weights it adds to a dataset, against ROOT 6.40.04's own."""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooExponential, RooGaussian
from pyroofit.roostats.registry import members
from pyroofit.roostats.sweights import SPlot
from pyroofit.variables import RooConstVar, RooRealVar


class Mixture:
    """A peak on a falling background, and twenty events of the two, one to three weighing."""

    def __init__(self, weighted: bool = False, most: float = 100.0) -> None:
        self.x, self.y = RooRealVar("x", "x", 0, 10), RooRealVar("y", "y", 0, 1)
        self.n1, self.n2 = (RooRealVar(n, n, min(10.0, most), 0, most) for n in ("n1", "n2"))
        self.slope = RooRealVar("c", "c", -0.2, -1, 0)
        peak = RooGaussian("sig", "sig", self.x, RooConstVar("m", "m", 5.0),
                           RooConstVar("s", "s", 0.5))  # fmt: skip
        fall = RooExponential("bkg", "bkg", self.x, self.slope)
        self.model = RooAddPdf("model", "model", [peak, fall], [self.n1, self.n2])
        weight = [RooCmdArg("WeightVar", "w")] if weighted else []
        columns = [self.x, self.y, *([RooRealVar("w", "w", 1, 0, 10)] if weighted else [])]
        self.data = RooDataSet("d", "d", columns, *weight)
        places = [i * 0.8 + 0.1 for i in range(12)] + [4.6 + i * 0.1 for i in range(8)]
        for i, place in enumerate(places):
            self.x.setVal(place)
            weigh = 1 + (i % 3 if i < 12 else (i - 12) % 3) if weighted else 1
            self.data.add([self.x, self.y], weigh)

    def splot(self, *args: Any, **kwargs: Any) -> SPlot:
        return SPlot("p", "p", self.data, self.model, [self.n1, self.n2], *args, **kwargs)


def test_the_weights_of_every_species_are_roots() -> None:
    """The yields, two events' weights and a density, printed by ROOT to ten figures."""
    mixture = Mixture()
    plot = mixture.splot()
    assert [mixture.n1.getVal(), mixture.n2.getVal()] == pytest.approx(
        [9.421344626, 10.56295557], rel=1e-7)  # fmt: skip
    assert [plot.GetYieldFromSWeight("n1"), plot.GetYieldFromSWeight("n2_sw")] == pytest.approx(
        [9.421344626, 10.56295557], rel=1e-7)  # fmt: skip
    assert [plot.GetSWeight(i, name) for i in (0, 6) for name in ("n1", "n2_sw")] == pytest.approx(
        [-0.1968840863, 1.195821305, 1.063423435, -0.06396207271], rel=1e-7)  # fmt: skip
    assert plot.GetSumOfEventSWeight(6) == pytest.approx(0.9994613622, rel=1e-7)
    assert mixture.data.get(6).getRealValue("L_n1") == pytest.approx(0.782085388, rel=1e-9)
    assert plot.GetSWeightVars().names() == ["n1_sw", "n2_sw"] and plot.GetNumSWeightVars() == 2
    assert mixture.data.get().names() == ["x", "y", "n1_sw", "L_n1", "n2_sw", "L_n2"]
    assert mixture.slope.isConstant() is False  # held for the fit, and let go after it


def test_an_events_own_weight_is_taken_into_its_sweight_unless_told_not_to() -> None:
    """ROOT's numbers for the same events weighted, its fit started where the fit to them
    unweighted ended; the merged dataset's events count one each."""
    mixture = Mixture(weighted=True)
    mixture.n1.setVal(9.421344626)
    mixture.n2.setVal(10.56295557)
    plot = mixture.splot()
    assert [plot.GetSWeight(i, name) for i in (0, 6) for name in ("n1", "n2")] == pytest.approx(
        [-0.2203120031, 1.220685715, 1.091576739, -0.09151036089], rel=1e-7)  # fmt: skip
    assert plot.GetYieldFromSWeight("n1") == pytest.approx(17.52634214, rel=1e-7)
    assert (mixture.data.isWeighted(), mixture.data.sumEntries()) == (False, 20.0)
    assert mixture.data.printArgs() == "[x,y,n1_sw,L_n1,n2_sw,L_n2,weight:w]"
    again = Mixture(weighted=True)
    bare = again.splot((), False)
    assert bare.GetSWeight(2, "n1") != pytest.approx(plot.GetSWeight(2, "n1"))


def test_a_copy_of_the_data_can_be_weighed_in_place_of_the_data() -> None:
    mixture = Mixture()
    plot = mixture.splot([], True, True, "copy", Strategy=0)
    assert plot.GetSDataSet().GetName() == "copy"
    assert mixture.data.get().names() == ["x", "y"]
    unnamed = mixture.splot([], True, True)
    assert unnamed.GetSDataSet().GetName() == "d"


def test_what_is_not_there_is_said_and_answered_with_minus_one(capsys: Any) -> None:
    plot = Mixture().splot()
    capsys.readouterr()
    assert plot.GetSWeight(-1, "n1") == plot.GetSumOfEventSWeight(20) == -1.0
    assert plot.GetSWeight(0, "zz") == plot.GetYieldFromSWeight("zz") == -1.0
    entry = "[#0] ERROR:InputArguments -- Invalid Entry Number\n"
    name = "[#0] ERROR:InputArguments -- InputVariable not in list of sWeighted variables\n"
    assert capsys.readouterr().out == entry * 2 + name * 2


def test_an_splot_can_be_made_empty_or_from_another() -> None:
    mixture = Mixture()
    plot = mixture.splot()
    copy = SPlot(plot)
    assert copy.GetName() == "p" and copy.GetSDataSet() is mixture.data
    assert copy.GetSWeightVars().names() == ["n1_sw", "n2_sw"]
    bare = SPlot("q", "q")
    assert bare.GetSDataSet() is None and bare.SetSData(None) is None
    assert bare.SetSData(mixture.data) is mixture.data is bare.GetSDataSet()
    empty = SPlot("e", "e", RooDataSet("none", "none", [mixture.x]))
    assert empty.GetNumSWeightVars() == 0
    assert members()["SPlot"] is SPlot and plot.ClassName() == "RooStats::SPlot"


def test_a_yield_that_cannot_be_set_is_refused() -> None:
    mixture = Mixture()
    fixed = RooConstVar("k", "k", 3.0)
    with pytest.raises(ValueError, match="input argument k is not of type RooRealVar/Roo"):
        SPlot("p", "p", mixture.data, mixture.model, [mixture.n1, fixed])


def test_a_yield_that_is_an_observable_of_the_fit_is_refused(capsys: Any) -> None:
    """root-project/root#11768: its weights would mean nothing."""
    mixture = Mixture()
    with pytest.raises(ValueError, match=r'yield variable "x" is also used as a discriminating'):
        mixture.splot().AddSWeight(mixture.model, [mixture.x, mixture.n2])
    assert "The resulting sWeights would be invalid" in capsys.readouterr().out


def test_a_yields_range_is_made_to_reach_none_and_one(capsys: Any) -> None:
    plot = Mixture().splot()
    short = RooRealVar("n", "n", 0.2, 0.0, 0.5)
    high = RooRealVar("h", "h", 2.0, 1e-12, 5.0)
    capsys.readouterr()
    plot._widen(short)
    plot._widen(high)
    assert (short.getMax(), high.getMin()) == (1.0, 0.0)
    said = capsys.readouterr().out
    assert "WARNING:InputArguments -- Yield variables need to have a range" in said
    assert "Maximum for n is 0.5\n" in said and "Minimum for h is 1e-12\n" in said
    assert "Setting max range to 1\n" in said and "Setting min range to 0\n" in said


def test_species_of_one_shape_leave_the_data_as_it_was(capsys: Any) -> None:
    """Two densities that are the same cannot be told apart: no weights, and ROOT's line."""
    mixture = Mixture()
    first = mixture.model.pdfs[0]
    twin = RooAddPdf("twin", "twin", [first, first.clone("other")], [mixture.n1, mixture.n2])
    SPlot("p", "p", mixture.data, twin, [mixture.n1, mixture.n2])
    assert "covariance matrix is singular; I can't invert it!" in capsys.readouterr().out
    assert mixture.data.get().names() == ["x", "y"]


def test_a_projected_curve_is_of_the_component_chosen_alone() -> None:
    """rs301_splot.py: one species of a two-dimensional model, over the variable not drawn."""
    from pyroofit.selection import selecting

    x, y = RooRealVar("x", "x", 0, 10), RooRealVar("y", "y", 0, 10)
    n1, n2 = RooRealVar("n1", "n1", 3, 0, 10), RooRealVar("n2", "n2", 1, 0, 10)
    parts = [RooGaussian(name, name, x, y, RooConstVar("s", "s", 2.0 + i))
             for i, name in enumerate(("a", "b"))]  # fmt: skip
    model = RooAddPdf("model", "model", parts, [n1, n2])
    over, both = frozenset({"y"}), frozenset({"x", "y"})
    whole = model.fraction(over, {"x": 4.0}, both, None)
    shares = []
    for name in ("a", "b"):
        with selecting({name}):
            shares.append(model.fraction(over, {"x": 4.0}, both, None))
    assert sum(shares) == pytest.approx(whole, rel=1e-12)
    assert shares[0] == pytest.approx(0.75 * parts[0].fraction(over, {"x": 4.0}, both, None))
