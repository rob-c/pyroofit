"""What a sum's fractions are of, and what a projection and a product are normalised over.

The numbers are ROOT 6.40.04's, of the same objects.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pymaths import contraction

from pyroofit.binning import RooBinning, RooUniformBinning
from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.data.interpolate import Axis
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.addpdf import RooAddPdf, _extent
from pyroofit.pdfs.basic import RooExponential, RooGaussian, RooPolynomial, RooUniform
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.selection import fractions_of, reference, selecting
from pyroofit.variables import RooRealVar, real_constant


@pytest.fixture(autouse=True)
def quiet(capsys: Any) -> Any:
    yield
    capsys.readouterr()


def _values(pdf: Any, sets: list[RooArgSet]) -> list[float]:
    return [pdf.getVal(one) for one in sets]


def _integrals(pdf: Any, pairs: list[tuple[RooArgSet, Any]]) -> list[float]:
    return [pdf.createIntegral(over, norm).getVal() for over, norm in pairs]


class Crowd:
    """A signal in x, y and z on a background in all three, as rf316 has them."""

    def __init__(self) -> None:
        self.x, self.y, self.z = (RooRealVar(n, n, -5, 5) for n in "xyz")
        c = real_constant
        gx, gy, gz = (RooGaussian(f"g{v.GetName()}", "", v, c(0), c(1)) for v in self.all)
        self.sig = RooProdPdf("sig", "", RooArgSet(gx, gy, gz))
        self.conditional = RooProdPdf(
            "cnd", "", RooArgSet(gz), RooCmdArg("Conditional", RooArgSet(gx), RooArgSet(self.x))
        )
        px = RooPolynomial("px", "", self.x, RooArgSet(-0.1, 0.004))
        py = RooPolynomial("py", "", self.y, RooArgSet(0.1, -0.004))
        bkg = RooProdPdf("bkg", "", RooArgSet(px, py, RooPolynomial("pz", "", self.z)))
        fsig = RooRealVar("fsig", "", 0.1, 0.0, 1.0)
        self.model = RooAddPdf("model", "", RooArgList(self.sig, bkg), fsig)
        for one, value in zip(self.all, (0.7, 0.3, -0.4), strict=True):
            one.setVal(value)

    @property
    def all(self) -> list[Any]:
        return [self.x, self.y, self.z]


def test_a_component_is_uniform_in_the_observables_it_lacks() -> None:
    x, y = RooRealVar("x", "x", 0.7, -5, 5), RooRealVar("y", "y", 0.3, -3, 5)
    c = real_constant
    both = RooProdPdf("gxy", "", RooGaussian("gx", "", x, c(0), c(1)),
                      RooGaussian("gy", "", y, c(0), c(1)))  # fmt: skip
    f = RooRealVar("f", "", 0.3, 0.0, 1.0)
    model = RooAddPdf("m", "", RooArgList(both, RooExponential("e", "", x, c(-0.3))), f)
    xs, ys, xy = RooArgSet(x), RooArgSet(y), RooArgSet(x, y)
    assert _values(model, [xy, xs, ys]) == pytest.approx(
        [0.04077176489, 0.1336481339, 0.1854971582], rel=1e-9
    )
    assert _integrals(model, [(xs, xy), (ys, xy)]) == pytest.approx(
        [0.2020710367, 0.1336481339], rel=1e-9
    )
    model.fixCoefNormalization(RooArgSet())
    assert model.getCoefNormalization().names() == []
    model.fixCoefNormalization(xy)
    assert model.getCoefNormalization().names() == ["x", "y"]
    assert [*_values(model, [xy, xs, ys]), model.getVal()] == pytest.approx(
        [0.04077176489, 0.2017694646, 0.2979865882, 0.04077176489], rel=1e-9
    )
    assert _integrals(model, [(xs, xs), (xy, None)]) == pytest.approx([1, 1], rel=1e-9)


def test_a_category_is_as_wide_as_it_has_states() -> None:
    assert _extent(RooCategory("ct", "ct", {"A": 0, "B": 1, "C": 2})) == 3.0
    assert _extent(RooRealVar("x", "x", -1, 4)) == 5.0


def test_a_coefficient_of_an_observable_is_not_uniform_in_it() -> None:
    """The second density lacks ``y`` and the first's fraction does not: nothing of ``y`` is
    left for the first to be spread over."""
    x, y = RooRealVar("x", "x", 0.5, 0, 2), RooRealVar("y", "y", 0.25, 0, 4)
    flat, rest = RooUniform("flat", "", x), RooUniform("rest", "", RooArgSet(x, y))
    share = RooFormulaVar("share", "y/4", RooArgList(y))
    model = RooAddPdf("m", "", RooArgList(flat, rest), RooArgList(share))
    found = model.getVal(RooArgSet(x, y))
    assert found == pytest.approx(0.0625 * 0.5 + 0.9375 * 0.125, rel=1e-12)


def test_a_sum_of_sums_is_projected_onto_a_range_by_its_normalised_components() -> None:
    x = RooRealVar("x", "x", 0, 10)
    m, c = RooRealVar("m", "m", 5), real_constant
    narrow, wide = RooGaussian("g1", "", x, m, c(0.5)), RooGaussian("g2", "", x, m, c(1))
    b = RooPolynomial("b", "", x, RooArgList(c(0.2)))
    signal = RooAddPdf("s", "", RooArgList(narrow, wide), RooRealVar("sf", "", 0.8, 0, 1))
    yields = [RooRealVar("nb", "", 300, 0, 1000), RooRealVar("ns", "", 500, 0, 1000)]
    extended = RooAddPdf("t", "", RooArgList(b, signal), RooArgList(*yields))
    plain = RooAddPdf("u", "", RooArgList(b, signal), RooRealVar("f", "", 0.4, 0, 1))
    x.setRange("L", 0.0, 4.0)
    x.setRange("R", 6.0, 9.0)
    data = RooDataSet("d", "d", RooArgSet(x))
    for value in (1.0, 3.5, 6.5, 5.0):
        x.setVal(value)
        data.add(RooArgSet(x))
    found = [extended.createNLL(data, Range="L,R"), plain.createNLL(data, Range="L"),
             plain.createNLL(data)]  # fmt: skip
    assert [one.getVal() for one in found] == pytest.approx(
        [235.867488097991, 2.74713713271901, 10.1259608146456], rel=1e-12
    )
    part = plain.createIntegral(RooArgSet(x), NormSet=RooArgSet(x), Range="L")
    assert part.getVal() == pytest.approx(0.141958670323605, rel=1e-12)


def test_only_the_components_drawn_are_summed_and_their_fractions_are_the_plots() -> None:
    crowd = Crowd()
    xs, whole = RooArgSet(crowd.x), RooArgSet(*crowd.all)
    names = frozenset(whole.names())
    with selecting({"model", "bkg", "px", "py", "pz"}):
        rest = crowd.model.getVal(whole)
    with selecting({"model", "sig", "gx", "gy", "gz"}):
        assert crowd.model.getVal(whole) + rest == pytest.approx(0.00525031657, rel=1e-8)
    alone = crowd.model.getVal(xs)
    with fractions_of(names):
        assert reference() == names
        given = crowd.model.getVal(xs)
    assert reference() == frozenset() and crowd.model.getVal(xs) == alone
    assert given == pytest.approx(0.00525031657 / 0.02363169398, rel=1e-8)


def test_a_product_is_normalised_over_two_boxes_as_a_whole() -> None:
    x, y = RooRealVar("x", "x", 0, 2), RooRealVar("y", "y", 0, 2)
    both = RooProdPdf("xy", "", RooUniform("ux", "", x), RooUniform("uy", "", y))
    for name, xs, ys in (("A", (0, 2), (0, 1)), ("B", (0, 1), (1, 2))):
        x.setRange(name, *xs)
        y.setRange(name, *ys)
    names = frozenset({"x", "y"})
    assert float(both.fraction(names, {}, names, None, "A,B")) == pytest.approx(4 / 3)
    assert float(both.fraction(names, {}, names, "A,B")) == pytest.approx(3 / 4)


def test_factors_of_no_normalisation_observable_are_left_out_of_an_integral() -> None:
    crowd = Crowd()
    x, xy, z, whole = (RooArgSet(*one) for one in (crowd.all[:1], crowd.all[:2], crowd.all[2:],
                                                   crowd.all))  # fmt: skip
    pairs = [(x, x), (x, xy), (x, whole), (xy, x)]
    assert _integrals(crowd.sig, [(x, None), *pairs]) == pytest.approx(
        [2.21209042, 1, 0.3813880341, 0.1404539054, 1], rel=1e-9
    )
    assert _integrals(crowd.model, pairs) == pytest.approx(
        [1, 0.1340018379, 0.02363169398, 1], rel=1e-9
    )
    assert _integrals(crowd.conditional, pairs[:3]) == pytest.approx([1, 1, 0.3682703514], rel=1e-9)
    assert crowd.conditional.getVal(z) == pytest.approx(0.3682703514, rel=1e-9)


def test_a_projection_asked_of_nothing_is_normalised_over_what_it_projects_out() -> None:
    crowd = Crowd()
    xs, yz = RooArgSet(crowd.x), RooArgSet(crowd.y, crowd.z)
    for pdf, expected in ((crowd.sig, 0.1404539054), (crowd.model, 0.02363169398)):
        projected = pdf.createProjection(xs)
        assert projected.getVal() == pytest.approx(1, rel=1e-9)
        assert projected.getVal(yz) == pytest.approx(expected, rel=1e-9)
    assert [one.GetName() for one in projected.getVariables()] == ["fsig", "y", "z"]
    assert projected.getVariables(False).names() == ["fsig", "y", "z"]  # ROOT's are no more
    assert _integrals(projected, [(yz, None), (yz, yz)]) == pytest.approx([1, 1], rel=1e-9)
    part = projected.createIntegral(RooArgSet(crowd.y), yz)
    assert part.getVal() == pytest.approx(0.1268270351, rel=1e-9)  # the model's own, of z


class Averaged:
    """rf316's shape in two observables: a density averaged over the values data has of y."""

    def __init__(self) -> None:
        self.x, self.y = RooRealVar("x", "x", 0, 10), RooRealVar("y", "y", 0, 4)
        c = real_constant
        peak = RooProdPdf("p", "", RooGaussian("g2", "", self.x, c(5), c(1)),
                          RooExponential("ey", "", self.y, c(-1)))  # fmt: skip
        flat = RooProdPdf("q", "", RooPolynomial("b", "", self.x, RooArgList(c(0.2))),
                          RooUniform("uy", "", self.y))  # fmt: skip
        self.peak = peak
        f = RooRealVar("f", "", 0.4, 0, 1)
        self.model = RooAddPdf("w", "", RooArgList(peak, flat), f)
        self.data = RooDataSet("e", "e", RooArgSet(self.x, self.y))
        self.x.setVal(5.0)
        for value in (0.5, 1.0, 3.0):
            self.y.setVal(value)
            self.data.add(RooArgSet(self.x, self.y))


def test_a_histogram_of_a_conditional_density_is_normalised_over_the_rest() -> None:
    made = Averaged()
    given = {"Binning": 2, "YVar": (made.y, RooCmdArg("Binning", 2))}
    histogram = made.model.createHistogram(
        "h", made.x, ConditionalObservables=RooArgSet(made.y), **given
    )
    found = np.asarray(histogram.values())
    # ROOT's numbers are a TH2F's.
    assert [found[0, 0], found[1, 0], found[0, 1]] == pytest.approx(
        [0.520113229751587, 0.820113241672516, 0.520113229751587], rel=1e-7
    )


def test_an_extended_density_histogram_is_scaled_to_its_expected_events() -> None:
    x = RooRealVar("x", "x", 0.0, 10.0)
    x.setBinning(RooBinning(2, [0.0, 2.5, 10.0]))
    total = RooRealVar("total", "", 150.0)
    extended = RooAddPdf("ext", "", RooUniform("u", "", x), total)
    made: Any = extended.createHistogram("h", x)
    assert list(made.values()) == pytest.approx([37.5, 112.5], rel=1e-7)
    plain: Any = RooUniform("p", "", x).createHistogram("hp", x)
    assert float(np.sum(plain.values())) == pytest.approx(1.0, rel=1e-7)


def test_a_column_is_worked_out_for_the_datas_own_observables() -> None:
    made = Averaged()
    ratio = RooFormulaVar("r", "log(@0)-log(@1)", RooArgList(made.peak, made.model))
    made.data.addColumn(ratio)
    made.data.addColumn(made.peak)
    assert made.data.column("r")[:2] == pytest.approx([0.774670666452059, 0.692479785870299])
    assert made.data.column("p")[:2] == pytest.approx([0.246485400834836, 0.149500952777886])


@pytest.mark.parametrize(
    ("fuses", "expected"),
    [(True, [-7.8999999999999995, -7.7]), (False, [-7.9, -7.699999999999999])],
)
def test_a_bins_centre_is_rounded_as_the_machine_rounds_it(
    monkeypatch: Any, fuses: bool, expected: list[float]
) -> None:
    """ROOT prints the first pair where the compiler fuses ``xlo + (i + 0.5) * w``."""
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    binning = RooUniformBinning(-10, 10, 100)
    assert [binning.binCenter(10), binning.binCenter(11)] == expected
    assert binning.centres()[10:12].tolist() == expected
    assert Axis.of(binning).centres(np.array([10, 11])).tolist() == expected


def test_the_centres_of_uneven_bins_are_halfway_between_their_edges() -> None:
    binning = RooBinning(0.0, 10.0)
    binning.addBoundary(2.0)
    assert binning.centres().tolist() == [1.0, 6.0]
