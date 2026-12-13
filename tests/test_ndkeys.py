"""``RooNDKeysPdf``: every number here is one ROOT 6.40.04 prints for ``reference/ndkeys.C``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs import ndkeys
from pyroofit.pdfs.ndkeys import RooNDKeysPdf
from pyroofit.variables import RooRealVar

#: ROOT's numbers are printed to twelve figures.
FIGURES = 1e-11
WHERE = (0.5, 3.0, 9.7)
TWO = {
    ("a", 1): "0.0649164571718 0.00126085490784 0.231200904972 0.00449055306514 "
    "0.0970816330978 0.00188559047867",
    ("a", 2): "0.0614169030064 0.00139929801872 0.137457477115 0.00313177587878 "
    "0.105690750549 0.00240801555598",
    ("am", 1): "0.114728181119 0.00194454544269 0.2366244721 0.00401058427289 "
    "0.0967511490423 0.00163984998377",
    ("am", 2): "0.174394426615 0.00295583773924 0.189638288399 0.00321420827795 "
    "0.122542566479 0.00207699265218",
    ("m", 1): "0.171976418728 0.00291485455471 0.188602398959 0.00319665082981 "
    "0.12137740363 0.00205724412933",
    ("", 2): "0.0549738178797 0.00149615502533 0.098145461861 0.00267110474842 "
    "0.0932531491345 0.00253795666896",
    ("2AM", 1): "0.103427426728 0.00175300723267 0.242331427699 0.00410731233388 "
    "0.0891342265084 0.00151074960184",
}
ONE = {
    "a": "2.75107190822 0.0492841775322 3.92490944209 0.0703129326294 "
    "2.58749500717 0.0463537732024",
    "am": "5.17116174157 0.0861860290262 3.79933075754 0.0633221792923 "
    "2.58382475322 0.043063745887",
    "": "2.44263749353 0.0457842192496 3.30155998679 0.0618836592416 "
    "2.71411036633 0.0508726425466",
}


def _is(*expected):
    return pytest.approx(expected, rel=FIGURES)


class Given:
    def __init__(self):
        self.x, self.y = RooRealVar("x", "x", 0, 20), RooRealVar("y", "y", 0, 20)
        self.both = [self.x, self.y]
        self.data = RooDataSet("d", "d", self.both)
        self.line = RooDataSet("e", "e", [self.x])
        for i in range(60):
            self.at(math.fmod(i * i * 0.37 + 1.3, 20), math.fmod(i * 3.71 + 0.02 * i * i, 20))
            self.data.add(self.both)
            self.line.add([self.x])

    def at(self, x, y):
        self.x.setVal(x)
        self.y.setVal(y)


@pytest.fixture
def given():
    return Given()


def _values(given, density, over):
    found = []
    for a in WHERE:
        given.at(a, a * 1.7)
        found += [density.getVal(), density.getVal(over)]
    return found


@pytest.mark.parametrize(("options", "rho"), TWO)
def test_an_estimate_of_two_variables_is_roots(given, options, rho):
    density = RooNDKeysPdf("k", "k", given.both, given.data, options, rho)
    expected = [float(one) for one in TWO[options, rho].split()]
    assert _values(given, density, given.both) == _is(*expected)


@pytest.mark.parametrize("options", ONE)
def test_an_estimate_of_one_variable_is_roots(given, options):
    density = RooNDKeysPdf("k", "k", [given.x], given.line, options, 1.0)
    expected = [float(one) for one in ONE[options].split()]
    assert _values(given, density, [given.x]) == _is(*expected)


def test_widths_follow_the_variables_that_scale_them(given):
    rx, ry = RooRealVar("rx", "rx", 0.7, 0.1, 3), RooRealVar("ry", "ry", 1.3, 0.1, 3)
    density = RooNDKeysPdf("r", "r", given.both, given.data, [rx, ry], "am")
    given.at(3, 5)
    assert (density.getVal(), density.getVal(given.both)) == _is(0.228251023188, 0.00386866140996)
    rx.setVal(1.9)
    assert (density.getVal(), density.getVal(given.both)) == _is(0.200147057786, 0.00339232301331)


@pytest.mark.parametrize(
    ("rotate", "sort", "value", "normalised", "narrowed"),
    [
        (True, True, 0.226740063855, 0.00384305192974, 0.00655646484854),
        (True, False, 0.234675988743, 0.00397755913124, 0.00678609474188),
        (False, True, 0.225352740368, 0.00381953797233, 0.00652243036056),
        (False, False, 0.234712033383, 0.00397817005733, 0.00679415639543),
    ],
)
def test_turning_the_axes_and_leaving_far_events_out_are_choices(
    given, capsys, rotate, sort, value, normalised, narrowed
):
    density = RooNDKeysPdf("k", "k", given.both, given.data, "am", 1.0, 1.5, rotate, sort)
    assert capsys.readouterr().out == (
        "[#0] WARNING:InputArguments -- RooNDKeysPdf::setOptions() : Warning : nSigma = 1.5 < "
        "2.0. Calculated normalization could be too large.\n"
    )
    given.at(3, 5)
    assert (density.getVal(), density.getVal(given.both)) == _is(value, normalised)
    given.x.setRange(1, 12)
    assert (density.getVal(given.both), density.getVal()) == _is(narrowed, value)


def test_observables_on_their_own_take_a_mirror_or_options(given, capsys):
    given.at(3, 5)
    one = [given.x]
    left = RooNDKeysPdf("m", "m", given.x, given.line, RooNDKeysPdf.MirrorLeft, 0.8)
    said = "RooNDKeysPdf::RooNDKeysPdf() : Warning : asymmetric mirror(s) no longer supported."
    assert capsys.readouterr().out == f"[#0] WARNING:InputArguments -- {said}\n"
    assert left.getVal(one) == pytest.approx(0.0664595104965, rel=FIGURES)
    plain = RooNDKeysPdf("z", "z", given.x, given.line)
    assert plain.getVal(one) == pytest.approx(0.0703129326294, rel=FIGURES)
    two = RooNDKeysPdf("n", "n", given.x, given.y, given.data)
    assert two.getVal(given.both) == pytest.approx(0.00396787072421, rel=FIGURES)
    lettered = RooNDKeysPdf("l", "l", given.x, given.line, "a")
    assert lettered.getVal(one) == plain.getVal(one)


class Axis:
    def __init__(self, bins):
        self.bins = bins

    def GetNbins(self):
        return self.bins

    def GetBinCenter(self, i):
        return (i - 0.5) * 20.0 / self.bins


class Histogram:
    """The little of a ``TH2`` an estimate is made from."""

    def GetXaxis(self):
        return Axis(4)

    def GetYaxis(self):
        return Axis(5)

    def GetBinContent(self, i, j):
        return i * j % 7


def test_a_histogram_is_estimated_from_its_bins_centres(given):
    density = RooNDKeysPdf("q", "q", given.both, Histogram(), "am")
    assert (given.x.getVal(), given.y.getVal()) == (17.5, 18.0)
    assert density.getVal(given.both) == pytest.approx(0.00772503404771, rel=FIGURES)


class Matrix:
    def __init__(self, rows, columns):
        self.values = np.zeros((rows, columns))

    def __getitem__(self, row):
        return self.values[row]


def test_numbers_for_each_variable_come_before_the_options(given, capsys, monkeypatch):
    density = RooNDKeysPdf("u", "u", given.both, given.data, [0.6, 1.4], "a")
    given.at(17.5, 18.0)
    assert density.getVal(given.both) == pytest.approx(0.00283068134535, rel=FIGURES)
    density.Print()
    said = "RooNDKeysPdf::u[ varList=(x,y) rhoList=() ] = 0.145612/51.4405\n"
    assert capsys.readouterr().out == said
    monkeypatch.setattr(ndkeys, "require", lambda point, name: Matrix)
    weights = density.getWeights(1).values
    assert weights.shape == (60, 3)
    assert tuple(weights[3]) == _is(4.63, 11.31, 0.879492887734)


def test_over_some_variables_or_a_range_it_is_integrated_numerically(given, capsys):
    density = RooNDKeysPdf("u", "u", given.both, given.data, [0.6, 1.4], "a")
    given.at(17.5, 18.0)
    density.getVal(given.both)
    # ROOT's one-dimensional integrator stops at a relative 1e-7
    assert density.createIntegral([given.x]).getVal() == pytest.approx(1.99240123617, rel=1e-9)
    said = "u_Int[x]) using numeric integrator RooIntegrator1D to calculate Int(x)"
    assert said in capsys.readouterr().out
    assert density.createIntegral(given.both).getVal() == pytest.approx(51.4405, rel=1e-6)
    assert capsys.readouterr().out == ""


def test_a_copy_in_another_range_leaves_the_first_as_it_was(given):
    density = RooNDKeysPdf("k", "k", given.both, given.data, "am")
    given.at(3, 5)
    before = density.getVal(), density.getVal(given.both)
    copy = density.clone("copy")
    given.x.setRange(8, 12)
    copy.getVal(given.both)
    given.x.setRange(0, 20)
    given.at(3, 5)
    assert (density.getVal(), density.getVal(given.both)) == before


def test_far_from_every_event_it_is_the_least_a_logarithm_is_taken_of(given):
    few = RooDataSet("few", "few", [given.x])
    for value in (1.0, 1.1, 1.3):
        given.x.setVal(value)
        few.add([given.x])
    density = RooNDKeysPdf("k", "k", [given.x], few, "a")
    given.x.setVal(19)
    assert density.getVal() == 1e-20
    assert repr(density) == "<RooNDKeysPdf 'k' in 1 dimension(s) from 3 event(s)>"


def test_what_no_density_can_be_estimated_from_is_refused(given):
    with pytest.raises(ValueError, match="at least one observable"):
        RooNDKeysPdf("k", "k", [], given.data)
    with pytest.raises(TypeError, match="needs a dataset or a histogram"):
        RooNDKeysPdf("k", "k", given.both)
    with pytest.raises(ValueError, match="input data set is empty"):
        RooNDKeysPdf("k", "k", given.both, RooDataSet("n", "n", given.both))
    with pytest.raises(ValueError, match="vector-size of rho is different"):
        RooNDKeysPdf("k", "k", given.both, given.data, [1.0], "am")
