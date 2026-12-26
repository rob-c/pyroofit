"""The six RooFit shape classes ROOT 6.40.04 ships and the Faddeeva function they use.

Every number below is ROOT 6.40.04's own: the shapes from ``/tmp/oraclepdf/probe.C``
and ``probe2.C``, and the Faddeeva values from ``RooMath::faddeeva*``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyroofit import mathsfuncs as mf
from pyroofit.cerf import faddeeva, faddeeva_fast
from pyroofit.collections import RooArgSet
from pyroofit.pdfs.shapes import (
    RooBukinPdf,
    RooDstD0BG,
    RooJohnson,
    RooLegendre,
    RooNovosibirsk,
    RooVoigtian,
    _assoc_legendre,
    _legendre_coefficient,
)
from pyroofit.registry import classes
from pyroofit.variables import RooRealVar

#: ROOT computes the Breit-Wigner branch with a fused multiply-add on arm64.
FUSED = 1e-14


def test_the_six_new_shapes_are_in_the_registry() -> None:
    found = classes()
    for name, kind in (
        ("RooBukinPdf", RooBukinPdf),
        ("RooDstD0BG", RooDstD0BG),
        ("RooJohnson", RooJohnson),
        ("RooLegendre", RooLegendre),
        ("RooNovosibirsk", RooNovosibirsk),
        ("RooVoigtian", RooVoigtian),
    ):
        assert found[name] is kind


def test_the_bukin_peak_matches_the_oracle_in_both_instances() -> None:
    x = RooRealVar("x", "x", -1.2, -15.0, 10.0)
    xp = RooRealVar("Xp", "Xp", 0.5, -3.0, 5.0)
    sigp = RooRealVar("sigp", "sigp", 3.0, 1.0, 5.0)
    xi = RooRealVar("xi", "xi", -0.2, -0.3, 0.3)
    rho1 = RooRealVar("rho1", "rho1", -0.1, -0.3, -0.05)
    rho2 = RooRealVar("rho2", "rho2", 0.15, 0.05, 0.25)
    pdf = RooBukinPdf("bukin", "bukin", x, xp, sigp, xi, rho1, rho2)
    assert pdf.getVal() == pytest.approx(0.8684512076255985, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.10580279605355815, rel=1e-13)
    x.setVal(0.2)
    xp.setVal(1.1)
    sigp.setVal(2.0)
    xi.setVal(0.1)
    rho1.setVal(-0.2)
    rho2.setVal(0.05)
    assert pdf.getVal() == pytest.approx(0.89486592072891125, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.16443460932519463, rel=1e-13)


def test_the_dstar_background_matches_the_oracle_and_is_zero_below_threshold() -> None:
    m = RooRealVar("m", "m", 2.0, 1.61, 3.0)
    m0 = RooRealVar("m0", "m0", 1.6)
    c = RooRealVar("C", "C", 1.0, 0.1, 2.0)
    a = RooRealVar("A", "A", -1.2)
    b = RooRealVar("B", "B", 0.1)
    pdf = RooDstD0BG("d", "d", m, m0, c, a, b)
    assert pdf.getVal() == pytest.approx(0.27723219848358455, rel=FUSED)
    assert pdf.getVal(RooArgSet(m)) == pytest.approx(0.6116565361149754, rel=1e-13)
    m.setVal(1.7)
    assert pdf.getVal() == pytest.approx(0.0947353739061184, rel=FUSED)
    m.setVal(1.62)
    m0.setVal(2.5)
    assert pdf.getVal() == 0.0
    m.setVal(2.5)
    m0.setVal(1.6)
    c.setVal(0.4)
    a.setVal(-2.0)
    b.setVal(0.3)
    assert pdf.getVal() == pytest.approx(0.5351784776194606, rel=FUSED)
    assert pdf.getVal(RooArgSet(m)) == pytest.approx(0.8187393173778231, rel=1e-13)


def test_the_johnson_distribution_matches_the_oracle_and_its_threshold() -> None:
    mass = RooRealVar("mass", "mass", 250.0, 0.0, 500.0)
    mu = RooRealVar("mu", "mu", 300.0)
    lam = RooRealVar("lambda", "lambda", 100.0)
    gamma = RooRealVar("gamma", "gamma", 0.5)
    delta = RooRealVar("delta", "delta", 2.0)
    pdf = RooJohnson("j", "j", mass, mu, lam, gamma, delta, -1.0e300)
    assert pdf.getVal() == pytest.approx(0.0064128523002469785, rel=FUSED)
    assert pdf.getVal(RooArgSet(mass)) == pytest.approx(0.006420600041867626, rel=1e-13)
    mass.setVal(420.0)
    gamma.setVal(-0.7)
    delta.setVal(1.337)
    assert pdf.getVal() == pytest.approx(0.0027493361264138345, rel=FUSED)
    assert pdf.getVal(RooArgSet(mass)) == pytest.approx(0.0030898100341249213, rel=1e-13)
    mass2 = RooRealVar("mass2", "mass2", -1.0, -500.0, 500.0)
    cut = RooJohnson("q", "q", mass2, mu, lam, gamma, delta, 10.0)
    assert cut.getVal() == 0.0


def test_the_johnson_integrals_over_each_parameter_match_the_oracle() -> None:
    mass = RooRealVar("mass", "mass", 250.0, 0.0, 500.0)
    mu = RooRealVar("mu", "mu", 200.0, 0.0, 400.0)
    lam = RooRealVar("lambda", "lambda", 100.0, 10.0, 200.0)
    gamma = RooRealVar("gamma", "gamma", 0.5, -10.0, 10.0)
    delta = RooRealVar("delta", "delta", 2.0, 1.0, 10.0)
    pdf = RooJohnson("j", "j", mass, mu, lam, gamma, delta, -1.0e300)
    pinned = {
        mass: 0.99149540989998419,
        mu: 0.97051535606545991,
        lam: -0.15988429565353263,
        gamma: 1.0,
        delta: 0.16324409282369179,
    }
    for var, expected in pinned.items():
        found = pdf.createIntegral(RooArgSet(var)).getVal()
        assert found == pytest.approx(expected, rel=1e-12, abs=1e-15)


class _OneGaussian:
    """A generator that always hands out the same standard normal."""

    def Gaus(self, mean: float, sigma: float) -> float:
        return mean + sigma * -0.5


def test_a_johnson_event_has_the_oracles_sinh_transform_of_a_gaussian() -> None:
    mass = RooRealVar("mass", "mass", 100.0, 0.0, 500.0)
    mu = RooRealVar("mu", "mu", 300.0)
    lam = RooRealVar("lambda", "lambda", 100.0)
    gamma = RooRealVar("gamma", "gamma", 0.5)
    delta = RooRealVar("delta", "delta", 2.0)
    pdf = RooJohnson("j", "j", mass, mu, lam, gamma, delta)
    assert pdf.generator_code(frozenset(["mass"])) == 1
    assert pdf.generator_code(frozenset(["mu"])) == 0
    assert pdf.generate_event(1, _OneGaussian()) == {
        "mass": pytest.approx(100.0 * math.sinh(-0.5) + 300.0)
    }
    with pytest.raises(RuntimeError, match=r"Generation in other variables not yet implemented\."):
        pdf.generate_event(2, _OneGaussian())


def test_the_novosibirsk_peak_matches_the_oracle_including_its_tail_free_form() -> None:
    x = RooRealVar("x", "x", 0.2, -5.0, 1.1)
    peak = RooRealVar("peak", "peak", 0.5)
    width = RooRealVar("width", "width", 1.1)
    tail = RooRealVar("tail", "tail", 1.0)
    pdf = RooNovosibirsk("n", "n", x, peak, width, tail)
    assert pdf.getVal() == pytest.approx(0.669044807948531, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.3326095611967496, rel=1e-13)
    tail.setVal(0.0)
    assert pdf.getVal() == pytest.approx(0.96349297464906791, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.49405468091773996, rel=1e-13)
    x.setVal(-1.5)
    peak.setVal(0.2)
    width.setVal(2.3)
    tail.setVal(0.7)
    assert pdf.getVal() == pytest.approx(0.65895013394726298, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.18580241996316019, rel=1e-13)


def test_the_novosibirsk_analytic_integrals_match_the_oracle_for_both_codes() -> None:
    x = RooRealVar("x", "x", 0.2, -5.0, 1.1)
    peak = RooRealVar("peak", "peak", 0.5, 0.0, 1.0)
    width = RooRealVar("width", "width", 1.1, 0.5, 3.0)
    tail = RooRealVar("tail", "tail", 1.0, 0.5, 1.1)
    pdf = RooNovosibirsk("n", "n", x, peak, width, tail)
    assert pdf.createIntegral(RooArgSet(x)).getVal() == pytest.approx(2.0115020312142162, rel=1e-13)
    assert pdf.createIntegral(RooArgSet(peak)).getVal() == pytest.approx(
        -1.0349555125580081, rel=1e-13
    )


def test_the_voigtian_matches_the_oracle_with_the_default_and_the_fast_algorithm() -> None:
    x = RooRealVar("x", "x", 1.3, 0.1, 10.0)
    mean = RooRealVar("mean", "mean", 1.0)
    width = RooRealVar("width", "width", 0.8)
    sigma = RooRealVar("sigma", "sigma", 0.7)
    pdf = RooVoigtian("v", "v", x, mean, width, sigma)
    assert pdf.getVal() == pytest.approx(0.63654863413839802, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.4619675459771943, rel=1e-13)
    x.setVal(5.5)
    mean.setVal(3.0)
    width.setVal(0.3)
    sigma.setVal(1.2)
    assert pdf.getVal() == pytest.approx(0.082312854927438797, rel=FUSED)
    assert pdf.getVal(RooArgSet(x)) == pytest.approx(0.048138744986195428, rel=1e-13)
    fast = RooVoigtian("vf", "vf", x, mean, width, sigma, True)
    assert fast.getVal() == pytest.approx(0.082312853072150069, rel=FUSED)
    assert fast.getVal(RooArgSet(x)) == pytest.approx(0.048138743923989577, rel=1e-13)
    fast.selectDefaultAlgorithm()
    assert fast.getVal() == pytest.approx(0.082312854927438797, rel=FUSED)
    fast.selectFastAlgorithm()
    assert fast.getVal() == pytest.approx(0.082312853072150069, rel=FUSED)


def test_the_voigtian_falls_back_to_breit_wigner_gaussian_and_flat() -> None:
    x = RooRealVar("x", "x", 1.3, 0.1, 10.0)
    mean = RooRealVar("mean", "mean", 1.0)
    w0 = RooRealVar("w0", "w0", 0.3)
    w00 = RooRealVar("w00", "w00", 0.0)
    s0 = RooRealVar("s0", "s0", 0.0)
    s1 = RooRealVar("s1", "s1", 0.7)
    breit = RooVoigtian("bw", "bw", x, mean, w0, s0)
    assert breit.getVal() == pytest.approx(8.8888888888888857, rel=FUSED)
    gauss = RooVoigtian("gauss", "gauss", x, mean, w00, s1)
    assert gauss.getVal() == pytest.approx(0.9122540768285452, rel=FUSED)
    flat = RooVoigtian("flat", "flat", x, mean, w00, s0)
    assert flat.getVal() == 1.0


def test_the_legendre_matches_the_oracle_and_its_analytic_integral() -> None:
    x = RooRealVar("x", "x", 0.5, 0.1, 1.0)
    pdf = RooLegendre("l", "l", x, 3, 2, 2, 1)
    assert pdf.getVal() == pytest.approx(-7.3070893444312013, rel=1e-13)
    c = RooRealVar("c", "c", 0.5, -1.0, 1.0)
    q = RooLegendre("q", "q", c, 3, 2, 2, 1)
    assert q.createIntegral(RooArgSet(c)).getVal() == pytest.approx(-8.8357293382212934, rel=1e-13)
    r = RooLegendre("r", "r", c, 2, 0)
    assert r.getVal() == -0.125
    assert r.createIntegral(RooArgSet(c)).getVal() == 0.0
    same = RooLegendre("same", "same", c, 2, 2)
    assert same.createIntegral(RooArgSet(c)).getVal() == 4.0
    odd = RooLegendre("odd", "odd", c, 3, 2, 3, 2)
    assert odd.getVal() == pytest.approx(31.640625, rel=FUSED)
    assert pdf.getMaxVal() == 0
    assert same.getMaxVal() == 1
    assert same.maxVal() == 3.0


def test_legendre_rejects_negative_or_oversized_m_coefficients() -> None:
    c = RooRealVar("c", "c", 0.5, -1.0, 1.0)
    with pytest.raises(ValueError, match=r"RooLegendre: m coefficients need to be >= 0\."):
        RooLegendre("bad", "bad", c, 1, -1)
    with pytest.raises(
        ValueError, match=r"RooLegendre: m coefficients need to be smaller than corresponding l\."
    ):
        RooLegendre("bad", "bad", c, 1, 2)


def test_the_associated_legendre_recurrence_and_its_nan_past_its_order() -> None:
    assert _assoc_legendre(2, 0, 0.5) == pytest.approx(-0.125, rel=FUSED)
    assert _assoc_legendre(3, 2, 0.5) == pytest.approx(5.625, rel=FUSED)
    assert math.isnan(_assoc_legendre(1, 2, 0.5))
    assert _assoc_legendre(2, 0, np.array([0.5, -0.5])).tolist() == pytest.approx([-0.125, -0.125])
    assert _legendre_coefficient(0, 2, 2) == 3.0
    assert _legendre_coefficient(1, 2, 0) == -0.5


def test_faddeeva_matches_root_at_its_oracle_points() -> None:
    points = [
        (0.5, 0.3, 0.61485153914699087 + 0.30312434964735119j),
        (-2.0, 1.0, 0.14023958136627795 - 0.22221344017989911j),
        (0.3, -0.2, 1.1358827845083448 + 0.45740070043936787j),
        (0.1, 0.0, 0.99004983374916811 + 0.11208866436449529j),
        (1e-4, 1e-5, 0.99998870630855397 + 0.00011283591597988587j),
        (12.0, 0.0, -5.0359027656267237e-18 + 0.047180778707018825j),
        (4.0, 3.0, 0.06979096164964832 + 0.089340000240364911j),
    ]
    for re, im, expected in points:
        found = faddeeva(complex(re, im))
        assert complex(found) == pytest.approx(expected, rel=1e-13, abs=1e-16)


def test_the_fast_faddeeva_matches_root_at_its_oracle_points() -> None:
    points = [
        (0.5, 0.3, 0.61485153874320742 + 0.30312434977171221j),
        (-2.0, 1.0, 0.14023958118146265 - 0.22221344039479057j),
        (0.3, -0.2, 1.1358827844471233 + 0.45740070098675112j),
        (0.1, 0.0, 0.99004983426435489 + 0.11208866387495338j),
        (1e-4, 1e-5, 0.99998870630832903 + 0.00011283591670955126j),
        (12.0, 0.0, 0.0 + 0.047180778530348327j),
        (4.0, 3.0, 0.069790961277356539 + 0.089340000169464986j),
    ]
    for re, im, expected in points:
        found = faddeeva_fast(complex(re, im))
        assert complex(found) == pytest.approx(expected, rel=1e-14, abs=1e-16)


def test_asinh_is_array_safe_with_the_libraries_rounding() -> None:
    assert mf.asinh(0.5) == math.asinh(0.5)
    values = mf.asinh(np.array([-0.5, 0.0, 0.5]))
    assert values.tolist() == pytest.approx([math.asinh(-0.5), 0.0, math.asinh(0.5)], rel=1e-15)
