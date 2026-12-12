"""``RooIntegralMorph``: the density between two densities, as a parameter moves from 0 to 1.

The numbers are ROOT 6.40.04's, of the same densities in 200 "cache" bins.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pyroofit.collections import RooArgSet
from pyroofit.histograms import function_histogram
from pyroofit.pdfs import morph
from pyroofit.pdfs.basic import RooGaussian, RooPolynomial
from pyroofit.pdfs.cached import CacheHistogram, RooAbsCachedPdf
from pyroofit.pdfs.morph import RooIntegralMorph, brent_decker
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar

#: How closely the roots of two cumulative distributions agree on another machine's ``erf``.
REL = 1e-9
#: Where the densities are compared.
POINTS = [-19.7, -10.0, -3.33, 0.0, 4.2, 11.0]
#: ROOT's values there, for each ``alpha``.
MORPHED = {
    0.0: [0.0346781436087615, 0.0346110562197181, 0.0313813659296539,
          0.0288845665747532, 0.0246704942139703, 0.0158459172959908],
    0.3: [2.96119742327156e-05, 0.0456953263438237, 0.0394878558291317,
          0.0336775934465519, 0.024204693770186, 0.00491137540473486],
    0.8: [1.90133308018062e-06, 0.100072348891515, 0.0394740041867054, 0.00455796625495179, 0, 0],
    1.0: [1.52108317397203e-06, 0.199614414320853, 0.000744655930192992, 0, 0, 0],
}  # fmt: skip


@pytest.fixture
def made() -> Any:
    x = RooRealVar("x", "x", -20, 20)
    mean = RooRealVar("m", "", -10)
    x.setBins(200, "cache")
    alpha = RooRealVar("alpha", "alpha", 0.3, 0, 1)
    alpha.setBins(5, "cache")
    first = RooGaussian("g1", "", x, mean, 2.0)
    second = RooPolynomial("g2", "", x, RooArgSet(-0.03, -0.001))
    narrow = RooGaussian("g3", "", x, 9.0, 0.05)
    return SimpleNamespace(x=x, mean=mean, alpha=alpha, first=first, second=second, narrow=narrow)


def _morph(made: Any, second: Any = None, *args: Any) -> Any:
    return RooIntegralMorph("l", "", made.first, second or made.second, made.x, made.alpha, *args)


def _at(pdf: Any, x: Any, points: Any = POINTS) -> list[float]:
    found = []
    for value in points:
        x.setVal(value)
        found.append(pdf.getVal(RooArgSet(x)))
    return found


@pytest.mark.parametrize("alpha", MORPHED)
def test_a_morph_moves_from_the_second_density_to_the_first(made: Any, alpha: float) -> None:
    made.alpha.setVal(alpha)
    assert _at(_morph(made), made.x) == pytest.approx(MORPHED[alpha], rel=REL, abs=1e-13)


def test_a_morph_between_peaks_is_a_peak_between_them(made: Any) -> None:
    made.alpha.setVal(0.5)
    pdf = _morph(made, made.narrow)
    assert _at(pdf, made.x, [-10, -3.33, -0.5, 0, 4.2]) == pytest.approx(
        [0, 0.00861529998381363, 0.389212089726502, 0.345865667207653, 1.05679755348118e-05],
        rel=REL,
    )
    assert "g1/g3" in repr(pdf)


def test_a_morph_is_integrated_as_the_histogram_it_is(made: Any) -> None:
    made.alpha.setVal(0.8)
    made.mean.setVal(-5)
    over = RooArgSet(made.x)
    pdf = _morph(made, made.narrow)
    assert pdf.createIntegral(over).getVal() == pytest.approx(5.00071386317509, rel=REL)
    assert pdf.createIntegral(over, over).getVal() == pytest.approx(5.00071386317509, rel=REL)


def test_the_shapes_of_every_bin_of_alpha_may_be_kept(made: Any, capsys: Any) -> None:
    made.alpha.setVal(0.37)
    pdf = _morph(made, None, True)
    assert pdf.cacheAlpha() and pdf.selfNormalized()
    assert _at(pdf, made.x) == pytest.approx(
        [0, 0.0495807350829913, 0.0415896766895377, 0.0341860762366099, 0.0216993542527912,
         0.00254858939128622], rel=REL)  # fmt: skip
    made.alpha.setVal(0.8)  # between shapes there already
    assert _at(pdf, made.x)[1] == pytest.approx(0.10293427896571, rel=REL)
    said = capsys.readouterr().out
    assert said.count("filling multi-dimensional cache.....\n") == 1
    assert "with pdf g1_MORPH_g2_CACHE_Obs[alpha,x]_NORM_x for nset (x) with code 0" in said
    made.mean.setVal(-5)
    assert _at(pdf, made.x)[1] == pytest.approx(0.0529333657942775, rel=REL)
    assert "filling multi-dimensional" in capsys.readouterr().out
    pdf.setCacheAlpha(False)
    assert _at(pdf, made.x)[2] == pytest.approx(0.0886386443968243, rel=REL)
    assert "_CACHE_Obs[x]_NORM_x for nset (x) with code 0" in capsys.readouterr().out


def test_a_morph_is_sampled_to_generate(made: Any) -> None:
    generator().SetSeed(3)
    made.alpha.setVal(0.8)
    made.mean.setVal(-5)
    made.x.setVal(19.9)
    data = _morph(made, made.narrow).generate(RooArgSet(made.x), 5)
    assert [data.get(i).getRealValue("x") for i in range(5)] == pytest.approx(
        [-2.35905744739284, -3.21667432701361, -4.50229735732137, -1.34864628776995,
         -3.66371214058745], rel=1e-6)  # fmt: skip


def test_a_histogram_of_a_morph_makes_one_cache_for_both_its_variables(
    made: Any, capsys: Any
) -> None:
    made.x.setBins(40, "cache")
    made.x.setBins(4)
    made.alpha.setBins(2)
    axis = {"YVar": made.alpha}
    hist = function_histogram(_morph(made), "hh", made.x, (), axis)
    assert hist is not None
    said = capsys.readouterr().out
    assert "_CACHE_Obs[x]_NORM_x_alpha for nset (x,alpha) with code 0" in said
    assert "NumericIntegration" not in said


def test_a_fit_divides_a_morph_by_its_integral(made: Any) -> None:
    made.alpha.setVal(0.8)
    pdf = _morph(made)
    assert pdf.normalized_name([made.x]) == "l_over_l_Int[x]"
    data = pdf.generate(RooArgSet(made.x), 20)
    made.x.setVal(-9.0)
    weights = pdf.copy_for("fit", frozenset(["x"])).cache(frozenset(["x"])).weights({})
    events = [data.get(i).getRealValue("x") for i in range(20)]
    expected = -sum(np.log(v / weights.sum()) for v in _at(pdf, made.x, events))
    assert pdf.createNLL(data).getVal() == pytest.approx(expected, rel=1e-10)


def test_a_root_is_not_looked_for_where_the_ends_do_not_surround_it() -> None:
    assert brent_decker(lambda x: x, 1.0, 2.0, 0.0) is None
    assert brent_decker(lambda x: x * x * x, -1.0, 3.0, 8.0) == pytest.approx(2.0, rel=1e-11)
    assert brent_decker(lambda x: np.sign(x - 0.3) + 0.1 * x, -1.0, 1.0, 0.0) == pytest.approx(0.3)


def test_a_root_not_found_in_time_is_an_error(monkeypatch: Any, capsys: Any) -> None:
    monkeypatch.setattr(morph, "MOST_STEPS", 2)
    assert brent_decker(lambda x: x**3 - x - 1, 0.0, 9.0, 0.0) is None
    assert "maximum iterations exceeded" in capsys.readouterr().out


def test_a_cached_density_says_what_fills_it(made: Any) -> None:
    class Bare(RooAbsCachedPdf):
        x = made.x

    bare = Bare("bare", "")
    with pytest.raises(NotImplementedError):
        bare.actual_observables(frozenset())
    with pytest.raises(NotImplementedError):
        bare.make_cache([], frozenset())
    with pytest.raises(NotImplementedError):
        CacheHistogram(bare, [made.x])._filled({})


class Gap:
    """A morph of one bin's width a unit, whose points are told it: what a gap is filled with."""

    def __init__(self, reached: Any, count: int = 8) -> None:
        owner = SimpleNamespace(GetName=lambda: "l", ClassName=lambda: "RooIntegralMorph")
        ends = SimpleNamespace(low=0.0, high=float(count))
        self.made = morph._Morphed(owner, (ends, ends), 0.5, count)
        self.asked: list[float] = []
        self.made._reached = lambda y: self.asked.append(y) or reached(y)
        self.made._keep(0, 0.0, 0.5)
        self.made._keep(count - 1, 1.0, count - 0.5)


def test_a_gap_with_no_point_inside_it_is_a_straight_line(capsys: Any) -> None:
    gap = Gap(lambda y: None)
    gap.made._fill_gap(0, 7)
    assert gap.made.y[:8] == pytest.approx([i / 7 for i in range(8)])
    assert "unable to calculate midpoint in gap [0,7], resorting" in capsys.readouterr().out


@pytest.mark.parametrize("where", [0.6, 7.4])
def test_a_gap_whose_points_are_all_on_one_end_is_given_up_as_a_line(where: float) -> None:
    gap = Gap(lambda y: where)
    gap.made._fill_gap(0, 7)
    assert len(gap.asked) == 5  # splits from a half by halves, to past a twentieth of an end
    assert all(y >= 0 for y in gap.made.y[1:7])


def test_a_fraction_outside_nought_to_one_is_warned_of(made: Any, capsys: Any) -> None:
    pdf = _morph(made)
    shapes = tuple(morph._Shape(one, made.x, {}) for one in (made.first, made.second))
    assert morph._Morphed(pdf, shapes, 0.5, 10)._reached(1.5) is None
    assert "requested root finding for unphysical CDF value 1.5" in capsys.readouterr().out


def test_a_density_with_a_fraction_of_its_own_is_asked_for_it(made: Any) -> None:
    class Own(RooGaussian):
        def fraction(self, *args: Any) -> Any:
            return super().fraction(*args)

    own = Own("own", "", made.x, made.mean, 2.0)
    ours, theirs = (morph._Shape(one, made.x, {}) for one in (own, made.first))
    assert ours.whole is None
    assert ours.below(-9.0) == pytest.approx(theirs.below(-9.0), rel=1e-14)
    assert ours.density(-9.0) == pytest.approx(theirs.density(-9.0), rel=1e-14)
