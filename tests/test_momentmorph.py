"""Moments of functions, and the functions moved by them.

The numbers are ROOT 6.40.04's, printed to thirteen digits by the same constructions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit import errors
from pyroofit.binning import RooUniformBinning
from pyroofit.collections import RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.pdfs.basic import RooGaussian, RooUniform
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.pdfs.histpdf import RooHistPdf
from pyroofit.pdfs.momentmorph import KEPT, RooMomentMorphFuncND
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.wrapper import RooWrapperPdf
from pyroofit.variables import RooRealVar

Morph = RooMomentMorphFuncND

#: Thirteen digits were printed; the last is left to the C library's ``exp``.
REL = 1e-11


class Model:
    """Three Gaussians in ``x`` at the points 0, 1 and 2 of ``m``."""

    def __init__(self) -> None:
        self.x = RooRealVar("x", "x", 1, -10, 14)
        self.m = RooRealVar("m", "m", 0.7, 0, 2)
        shapes = ((0.0, 1.0), (2.0, 1.5), (3.0, 2.5))
        self.inputs = [
            RooGaussian(f"g{n}", f"g{n}", self.x, mean, sigma)
            for n, (mean, sigma) in enumerate(shapes)
        ]

    def morph(self, setting: int, points: Any = (0.0, 1.0, 2.0)) -> Morph:
        return Morph("f", "f", self.m, [self.x], self.inputs, points, setting)


@pytest.fixture
def model() -> Model:
    return Model()


def close(value: float) -> Any:
    return pytest.approx(value, rel=REL)


def test_a_functions_moments_are_functions_named_and_valued_as_rooabsreal_makes_them(
    model: Model,
) -> None:
    g, x = model.inputs[1], model.x
    cubed = g.moment(x, 3, True, False)
    assert cubed.GetName() == "g1_MOMENT_3C_x"
    assert cubed.GetTitle() == "Central Moment of order 3 of g1 w.r.t x "
    assert cubed.getVal() == pytest.approx(-2.768550891482e-07, rel=1e-5)  # what rounding leaves
    assert g.moment(x, 1).getVal() == close(2.000000039788)
    assert g.moment(x, 2, False, False).getVal() == close(6.249999682724)
    assert g.moment(x, 2, True, True).getVal() == close(1.5)
    assert g.moment(x, 3, False, False).getVal() == close(21.5)
    assert g.moment(x, 4, False, True).getVal() == close(3.038043317025)


def test_mean_and_sigma_are_the_first_two_moments_and_take_a_normalisation_set(
    model: Model,
) -> None:
    wrapped = RooWrapperPdf("w", "w", model.inputs[1])
    assert wrapped.mean(model.x).getVal() == close(2.000000039788)
    assert wrapped.sigma(model.x, RooArgSet(model.x)).getVal() == close(1.5)


def test_a_variance_is_corrected_for_where_the_mean_has_moved_since(model: Model) -> None:
    centre = RooRealVar("c", "c", 0.0, -5, 5)
    g = RooGaussian("g", "g", model.x, centre, 1.0)
    width = g.moment(model.x, 2, True, True)
    centre.setVal(2.0)
    assert width.getVal() == pytest.approx(1.0, rel=1e-6)


def test_a_binned_functions_moments_are_summed_over_its_bins() -> None:
    z, data = histogram()
    density = RooHistPdf("h", "h", z, data, 0)
    assert density.moment(z, 1).getVal() == pytest.approx((0.5 + 6.0 + 7.5 + 7.0) / 10, rel=1e-12)


@pytest.mark.parametrize(
    ("setting", "plain", "normalised", "still"),
    [
        (Morph.Linear, (0.6065306597126, 0.9570537268585, 0.7480757479979),
         (0.2419707245191, 0.282821626898, 0.1421147489572), 0.7424753799556),
        (Morph.NonLinear, (0.6065306597126, 0.9270550631249, 0.7008633730675),
         (0.2419707245191, 0.2850400276291, 0.1370616371029), 0.7706988664055),
        (Morph.NonLinearPosFractions, (0.6065306597126, 0.9270549673547, 0.7008626718876),
         (0.2419707245191, 0.2850383140848, 0.1370618966563), 0.7664656247043),
    ],
)  # fmt: skip
def test_a_morph_between_three_points_is_roots(
    model: Model, setting: int, plain: Any, normalised: Any, still: float
) -> None:
    function, inside = model.morph(setting), model.morph(setting)
    inside.setPdfMode()
    density = RooWrapperPdf("w", "w", inside, True)
    for at, value, share in zip((0.0, 0.7, 1.6), plain, normalised, strict=True):
        model.m.setVal(at)
        assert function.getVal() == close(value)
        assert density.getVal(RooArgSet(model.x)) == close(share)
    model.m.setVal(0.7)
    function.useHorizontalMorphing(False)
    assert function.getVal() == close(still)


def test_a_morph_of_two_parameters_takes_its_functions_from_a_grid(model: Model) -> None:
    n = RooRealVar("n", "n", 0.4, 0, 1)
    grid = Morph.Grid2(RooUniformBinning(0, 2, 1), RooUniformBinning(0, 1, 1))
    last = RooGaussian("g3", "g3", model.x, 5.0, 2.0)
    for pdf, where in zip([*model.inputs, last], ([0, 0], [1, 0], [0, 1], [1, 1]), strict=True):
        grid.addPdf(pdf, where)
    for setting in (Morph.Linear, Morph.NonLinear):
        made = Morph("f", "f", [model.m, n], [model.x], grid, setting)
        assert made.getVal() == close(0.8594153371682)


def test_a_grid_takes_its_binnings_in_a_list_and_its_bins_one_by_one(model: Model) -> None:
    grid = Morph.Grid([RooUniformBinning(0, 2, 1)])
    grid.addPdf(model.inputs[0], 0)
    grid.addPdf(model.inputs[1], 1)
    assert grid.points == [(0.0,), (2.0,)]


def test_a_morph_moves_its_functions_in_each_of_two_observables(model: Model) -> None:
    y = RooRealVar("y", "y", 0.5, -8, 8)
    sides = [RooGaussian("a0", "a0", y, 0.0, 1.0), RooGaussian("a1", "a1", y, 1.0, 2.0)]
    pairs = [RooProdPdf(f"q{n}", "q", model.inputs[n], sides[n]) for n in (0, 1)]
    made = Morph("f", "f", model.m, [model.x, y], pairs, [0.0, 2.0], Morph.Linear)
    assert made.getVal() == pytest.approx(0.9619563295929, rel=1e-8)  # an adaptive cubature's


def test_a_column_of_parameters_is_morphed_once_for_each_value(model: Model) -> None:
    made = model.morph(Morph.Linear)
    found = made.compute({"x": np.array([1.0, 1.0, 1.0]), "m": np.array([0.7, 1.6, 0.7])})
    assert found == pytest.approx([0.9570537268585, 0.7480757479979, 0.9570537268585], rel=REL)


def test_a_morph_forgets_old_parameters_once_it_has_kept_enough(model: Model) -> None:
    made = model.morph(Morph.NonLinear)
    for step in range(KEPT + 3):
        model.m.setVal(step / 40)
        made.getVal()
    assert 0 < len(made._morphs) <= KEPT
    model.m.setVal(0.7)
    assert made.getVal() == close(0.9270550631249)
    kept = list(made._morphs.values())
    assert made.getVal() == close(0.9270550631249)
    assert all(a is b for a, b in zip(made._morphs.values(), kept, strict=True))  # not made again


def test_a_copy_of_a_morph_moves_its_own_functions(model: Model) -> None:
    made = model.morph(Morph.NonLinear)
    made.getVal()
    copied = made.clone("copy")
    assert copied._inputs is None
    assert copied.getVal() == close(0.9270550631249)


@pytest.mark.parametrize("setting", [Morph.NonLinearLinFractions, Morph.SineLinear])
def test_a_setting_root_gives_no_widths_for_is_refused_unless_nothing_is_moved(
    model: Model, setting: int
) -> None:
    made = model.morph(Morph.Linear)
    made.setMode(setting)
    with pytest.raises(type(errors.unsupported_error("")), match="useHorizontalMorphing"):
        made.getVal()
    made.useHorizontalMorphing(False)
    wanted = {Morph.NonLinearLinFractions: 0.7424753799556, Morph.SineLinear: 0.0}
    assert made.getVal() == close(wanted[setting])


def test_the_sine_setting_adds_the_inputs_evenly_in_a_density(model: Model) -> None:
    made = model.morph(Morph.SineLinear)
    made.setPdfMode()
    made.useHorizontalMorphing(False)
    values = [one.getVal() for one in model.inputs]
    assert made.getVal() == close(sum(values) / 3)


def test_a_grid_of_another_number_of_parameters_is_refused(model: Model) -> None:
    with pytest.raises(ValueError, match="nPar != nDim: 2 != 1"):
        Morph("f", "f", [model.m, model.x], [model.x], model.inputs, [0, 1, 2], Morph.Linear)


def test_the_points_of_a_morph_may_be_variables(model: Model) -> None:
    points = [RooRealVar(f"p{n}", "p", float(n)) for n in range(3)]
    assert model.morph(Morph.Linear, points).getVal() == close(0.9570537268585)


def test_the_bin_integrator_is_for_one_observable(model: Model, capsys: Any) -> None:
    made = model.morph(Morph.Linear)
    assert not made.setBinIntegrator(RooArgSet(model.x, model.m))
    assert "only knows how to deal with 1-d" in capsys.readouterr().out
    model.x.setBins(48)
    assert made.setBinIntegrator(RooArgSet(model.x))
    config = made.specialIntegratorConfig()
    assert config.method1D().getCurrentLabel() == "RooBinIntegrator"
    assert config.getConfigSection("RooBinIntegrator").getRealValue("numBins") == 48


def histogram() -> tuple[Any, RooDataHist]:
    """Four bins of ``z`` with 1, 4, 3 and 2 entries in them."""
    z = RooRealVar("z", "z", 1, 0, 4)
    z.setBins(4)
    data = RooDataHist("d", "d", z)
    for index, weight in enumerate((1, 4, 3, 2)):
        z.setVal(index + 0.5)
        data.add(z, weight)
    return z, data


def test_a_histogram_integrates_over_part_of_its_range_as_root_does() -> None:
    z, data = histogram()
    z.setRange("r", 0.5, 2.25)
    steps, smooth = (RooHistPdf("h", "h", z, data, order) for order in (0, 2))
    assert steps.createIntegral(z, "r").getVal() == close(5.25)
    assert smooth.createIntegral(z, "r").getVal() == close(5.250063021126)
    assert data.sum_in({}, False) == 10.0


def test_a_histogram_morphs_by_closed_integrals_over_stretched_ranges() -> None:
    z, data = histogram()
    inputs = [RooHistPdf(f"h{order}", "h", z, data, order) for order in (2, 2)]
    m = RooRealVar("m", "m", 0.5, 0, 1)
    made = Morph("f", "f", m, [z], inputs, [0.0, 1.0], Morph.Linear)
    made.setPdfMode()
    density = RooWrapperPdf("w", "w", made, True)
    z.setVal(1.2)
    assert density.getVal(RooArgSet(z)) == close(inputs[0].getVal(RooArgSet(z)))


def test_adding_a_weighted_entry_starts_the_squares_from_the_weights() -> None:
    z, data = histogram()
    z.setVal(1.2)
    data.add(RooArgSet(z), 2.5, 0.5)
    data.get(1)
    assert (data.weight(), data.weightSquared(), data.sumEntries()) == (6.5, 16.5, 12.5)


def test_functions_without_a_closed_integral_are_integrated_where_they_have_been_moved(
    model: Model,
) -> None:
    shapes = ((0.0, 1.0), (2.0, 1.5), (3.0, 2.5))
    inputs = [
        RooGenericPdf(f"e{n}", f"exp(-0.5*((@0-{mean})/{sigma})^2)", [model.x])
        for n, (mean, sigma) in enumerate(shapes)
    ]
    made = Morph("f", "f", model.m, [model.x], inputs, [0.0, 1.0, 2.0], Morph.Linear)
    made.setPdfMode()
    density = RooWrapperPdf("w", "w", made, True)
    assert density.getVal(RooArgSet(model.x)) == pytest.approx(0.282821626898, rel=1e-6)


def test_a_density_in_two_observables_is_normalised_over_one_at_each_value_of_the_other(
    model: Model,
) -> None:
    y = RooRealVar("y", "y", 0.5, -8, 8)
    sides = [RooGaussian("a0", "a0", y, 0.0, 1.0), RooGaussian("a1", "a1", y, 1.0, 2.0)]
    pairs = [RooProdPdf(f"q{n}", "q", model.inputs[n], sides[n]) for n in (0, 1)]
    made = Morph("f", "f", model.m, [model.x, y], pairs, [0.0, 2.0], Morph.Linear)
    made.setPdfMode()
    points = np.linspace(-10, 14, 2401)
    for height in (0.5, 1.5):
        y.setVal(height)
        values = made.value_over({"x": points, "y": height}, frozenset(["x"]))
        assert float(np.sum(values[1:] + values[:-1])) * 0.005 == pytest.approx(1.0, rel=1e-6)
    assert made._morphs == {}  # what depends on y is not kept


def test_a_corner_the_grid_has_no_function_for_is_the_last_one_found_there() -> None:
    """ROOT 6.40.04's numbers: the same parameters give another value once they have been in
    another cell, and a copy starts again from the first function."""
    x, m, n = (RooRealVar(*one) for one in (("x", "x", 1, -5, 15), ("m", "m", 0.2, 0, 4),
                                            ("n", "n", 0.3, 0, 4)))  # fmt: skip
    shapes = ((1.0, 1.0), (2.0, 1.5), (4.0, 2.0), (7.0, 2.5))
    grid = Morph.Grid2(RooUniformBinning(0, 2, 2), RooUniformBinning(0, 2, 2))
    inputs = [RooGaussian(f"g{i}", "", x, *shape) for i, shape in enumerate(shapes)]
    for i, one in enumerate(inputs):
        grid.addPdf(one, i % 2, i // 2)
    made = Morph("f", "f", [m, n], [x], grid, Morph.Linear)
    made.setPdfMode(True)
    over = RooArgSet(x)
    for at, wanted in [
        ((1.25, 0.5), 0.073995398194), ((0.5, 0.5), 0.0821647590234),
        ((1.25, 0.5), 0.0431186137618), ((0.5, 1.75), 0.0114178263982),
        ((1.5, 1.5), 0.00896397871917), ((3.0, 3.0), 0.00896397871917),
        ((0.2, 0.3), 0.194959420419), ((3.0, 3.0), 0.000368778681301),
    ]:  # fmt: skip
        m.setVal(at[0])
        n.setVal(at[1])
        assert [made.getVal(over), made.getVal(over)] == [pytest.approx(wanted, rel=1e-9)] * 2
    m.setVal(1.25)
    n.setVal(0.5)
    assert made.clone("g").getVal(over) == pytest.approx(0.073995398194, rel=1e-9)


def said(capsys: Any) -> list[str]:
    """The integrals and the errors announced since last asked, by what each is about."""
    lines = capsys.readouterr().out.splitlines()
    return [line.split("(", 1)[1].split(")")[0] for line in lines if line.startswith("[#")]


def test_a_morph_says_what_it_makes_the_first_time_and_no_more(model: Model, capsys: Any) -> None:
    """In ROOT's order: the means as they are made, the widths, and each offset with no fraction
    set yet, which is no number."""
    made = model.morph(Morph.Linear)
    made.getVal()
    first = [f"g{n}_MOMENT_{order}_x_product_Int[x]" for order in ("1", "2C") for n in range(3)]
    assert said(capsys) == [*first, "f_offset_0_0", "f_offset_1_0", "f_offset_2_0"]
    model.m.setVal(1.2)
    made.getVal()
    assert said(capsys) == []
    made.cloneTree().getVal()
    assert len(said(capsys)) == 9


def test_an_offset_before_there_are_fractions_is_reported_as_root_reports_it(capsys: Any) -> None:
    x, mu = RooRealVar("x", "x", -5, 15), RooRealVar("mu", "mu", 2.5, 0, 4)
    shapes = [RooGaussian(f"g{n}", "", x, float(n), 1.5) for n in range(2)]
    Morph("morph", "", mu, [x], shapes, [0.0, 4.0], Morph.Linear).getVal()
    out = capsys.readouterr().out
    assert (
        "[#0] ERROR:Eval -- RooAbsReal::logEvalError(morph_offset_0_0) evaluation error, \n"
        " origin       : RooFormulaVar::morph_offset_0_0[ actualVars=(g0_MOMENT_1_x,morph_pos_0,"
        'morph_slope_0_0) formula="x[0]-(x[1]*x[2])" ]\n'
        " message      : function value is NAN\n"
        " server values: actualVars=(g0_MOMENT_1_x = 0.00231436,morph_pos_0 = 0,"
        "morph_slope_0_0 = inf)\n"
    ) in out


def test_a_morph_that_moves_nothing_or_is_a_density_has_no_such_offsets(
    model: Model, capsys: Any
) -> None:
    still = model.morph(Morph.NonLinear)
    still.useHorizontalMorphing(False)
    still.getVal()
    assert said(capsys) == []
    density = model.morph(Morph.Linear)
    density.setPdfMode()
    density.getVal()
    assert len(said(capsys)) == 6


def test_a_likelihood_makes_the_moved_functions_before_it_says_anything(
    model: Model, capsys: Any
) -> None:
    density = RooWrapperPdf("w", "w", model.morph(Morph.Linear), True)
    data = RooUniform("u", "u", model.x).generate(RooArgSet(model.x), 5)
    capsys.readouterr()
    density.createNLL(data)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[#")]
    # RooFit names its CPU library only once in a process, whichever test asks first
    after = [line for line in lines[9:] if "CPU library" not in line]
    assert len(after) == 2
    assert "fixing normalization set" in after[0]
    assert "Creation of NLL object took" in after[1]


def test_the_moments_of_two_observables_name_the_set_they_are_over(
    model: Model, capsys: Any
) -> None:
    y = RooRealVar("y", "y", 0.5, -8, 8)
    both = RooProdPdf("p", "p", model.inputs[0], RooGaussian("a", "a", y, 0.0, 1.0))
    both.mean(model.x, [model.x, y]).getVal()
    assert said(capsys) == ["p_MOMENT_1_x_product_Int[x,y]_Norm[x,y]"]


def test_a_moment_is_integrated_again_only_when_what_it_depends_on_has_moved() -> None:
    x, s = RooRealVar("x", "x", 1, -5, 5), RooRealVar("s", "s", 1.5, 0.1, 9)
    f = RooGenericPdf("f", "exp(-0.5*x*x/s/s)+0.01*x", [x, s])
    width = f.sigma(x)
    before = width.getVal()
    kept = width._last
    x.setVal(2.0)
    assert width.getVal() == before
    assert width._last is kept
    s.setVal(1.0)
    assert width.getVal() < before
    column = width.compute({"s": np.array([1.0, 1.5])})
    assert column == pytest.approx([width.getVal(), before], rel=1e-9)
