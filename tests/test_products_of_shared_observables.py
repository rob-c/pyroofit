"""Products whose factors share an observable: ROOT 6.40.04's values, integrals and draws.

``m`` is ``f(x, y) g(y) h(z)``, its first two factors normalised together; ``c`` the same product
with ``f`` conditional on ``y``, and ``pc`` its projection over ``y``. Every number and line here
was printed by ROOT for the same model.
"""

from __future__ import annotations

from typing import Any

import pytest

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgSet
from pyroofit.functions import RooProduct
from pyroofit.histograms import _normalised_parts
from pyroofit.integration import announce
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.rng import generator
from pyroofit.workspace import RooWorkspace
from rootsnumbers import roots

LINE = "[#1] INFO:NumericIntegration -- RooRealIntegral::init({}) using numeric integrator {} "
LINE += "to calculate Int({})"
TOGETHER = "GENPROJ_[f_X_g]"


@pytest.fixture
def w() -> Any:
    made = RooWorkspace("w")
    made.factory("Gaussian::f(x[0,-5,5],y[0,-5,5],1)")
    made.factory("Exponential::g(y,a[-0.2,-1,1])")
    made.factory("Gaussian::h(z[0,-5,5],0.5,2)")
    for product in ("m(f,g,h)", "m2(f,g)", "c(f|y,g,h)"):
        made.factory(f"PROD::{product}")
    for name, value in (("x", 0.7), ("y", 0.3), ("z", 1.1)):
        made.var(name).setVal(value)
    return made


@pytest.fixture
def origin(w: Any) -> Any:
    """The model with every observable at nought."""
    for name in "xyz":
        w.var(name).setVal(0.0)
    return w


def over(w: Any, names: str) -> Any:
    return over_names(w, *names)


def over_names(w: Any, *names: str) -> Any:
    return RooArgSet(*(w.var(name) for name in names))


def lines(capsys: Any) -> list[str]:
    """The labels of the integrals said to be numerical, each over ``y`` by Romberg's rule."""
    head, tail = LINE.format("|", "RooIntegrator1D", "y").split("|")
    found = []
    for line in capsys.readouterr().out.splitlines():
        if line.startswith(head):
            assert line.replace("y_prime)", "y)").endswith(tail), line
            found.append(line[len(head) : line.rindex(") using")])
    return found


def integral(w: Any, name: str, names: str, *args: Any) -> Any:
    norm = RooCmdArg("NormSet", over(w, "xyz"))
    return w.pdf(name).createIntegral(over(w, names), norm, *args)


def test_factors_that_share_an_observable_are_normalised_together(w: Any, capsys: Any) -> None:
    capsys.readouterr()
    m = w.pdf("m")
    for _ in range(2):
        assert m.getVal(over(w, "xyz")) == roots(0.0063219878524893285)
    assert lines(capsys) == [f"{TOGETHER}_Norm[x,y]_denominator_Int[y]"]
    assert m.getVal(over(w, "xy")) == roots(0.032648483278722641)
    assert m.getVal(over(w, "xz")) == roots(0.071311199877352335)
    assert w.pdf("m2").getVal(over(w, "xy")) == roots(0.032648483278722641)


def test_their_integral_is_a_ratio_of_the_products_two(w: Any, capsys: Any) -> None:
    capsys.readouterr()
    found = integral(w, "m", "y")
    assert found.GetName() == "m_Int[y]_Norm[x,y,z]"
    assert found.getVal() == roots(0.016166946971867845)
    assert lines(capsys)[-2:] == [
        f"{TOGETHER}_Int[y]_Norm[x,y]_numerator_Int[y]",
        f"{TOGETHER}_Int[y]_Norm[x,y]_denominator_Int[y]",
    ]
    assert integral(w, "m", "z").getVal() == roots(0.032648483278722641)
    w.var("x").setRange("sig", -1, 1)
    capsys.readouterr()
    assert integral(w, "m", "xyz", "sig").getVal() == roots(0.19335556989233418)
    assert lines(capsys) == [
        f"{TOGETHER}_Int[x,y|sig]_Norm[x,y]_numerator_Range[sig]_Int[y|sig]",
        f"{TOGETHER}_Int[x,y|sig]_Norm[x,y]_denominator_Int[y]",
    ]


def test_a_conditional_factor_is_a_term_of_its_own(origin: Any, capsys: Any) -> None:
    w, c = origin, origin.pdf("c")
    assert c.getVal(over(w, "xyz")) == roots(0.0066643881978157241)
    # given only what f is conditional on, RooFit normalises f over that with g
    assert c.getVal(over(w, "y")) == roots(0.39104304316425231)
    capsys.readouterr()
    assert integral(w, "c", "y").getVal() == roots(0.017050758915224444)
    assert lines(capsys) == ["SUBPROD_g_NORM[y]_X_f_NORM[x]_Int[y]"]
    assert integral(w, "c", "yz").getVal() == roots(0.086852338865754802)
    assert lines(capsys) == ["SPECINT[g_NORM[y]_X_f_NORM[x]]_Int[y]"]


def test_a_range_is_integrated_by_every_term_it_is_asked_of(w: Any) -> None:
    """``f`` over part of ``x`` is not one: it is integrated there for each ``y``."""
    w.var("x").setRange("sig", -1, 1)
    w.var("y").setRange("sig", -2, 1)
    assert integral(w, "c", "xyz", "sig").getVal() == roots(0.13913280064596661)


def test_a_cumulative_distribution_of_a_product_says_the_integrals_of_its_copy(
    w: Any, capsys: Any
) -> None:
    capsys.readouterr()
    cdf = w.pdf("m2").createCdf(over(w, "xy"))
    copied = "GENPROJ_[f_cdf_X_g_cdf]"
    assert lines(capsys) == [f"{copied}_Norm[x_prime,y_prime]_denominator_Int[y_prime]"]
    assert cdf.getVal() == roots(0.72273575655687439)
    ranged = f"{copied}_Int[x_prime,y_prime|CDF]_Norm[x_prime,y_prime]"
    assert lines(capsys) == [
        f"{ranged}_numerator_Range[CDF]_Int[y_prime|CDF]",
        f"{ranged}_denominator_Int[y_prime]",
    ]
    assert cdf.getVal() == roots(0.72273575655687439) and lines(capsys) == []


def test_a_cumulative_distribution_integrates_a_conditional_factor_at_each_value_it_is_given(
    origin: Any, capsys: Any
) -> None:
    cdf = origin.pdf("c").createCdf(over(origin, "xy"))
    assert cdf.getVal() == roots(0.69234769647110306)
    f = "f_cdf_Int[x_prime|CDF]_Norm[x_prime]"
    assert lines(capsys)[-1:] == [f"SPECINT[g_cdf_NORM[y_prime]_X_{f}]_Int[y_prime|CDF]"]


def test_a_projection_of_a_conditional_product_says_the_integrals_it_is(
    origin: Any, capsys: Any
) -> None:
    """Made, it says the normalisation that finding what it depends on takes; evaluated, the
    terms' joint integral, once."""
    w = origin
    capsys.readouterr()
    w.factory("PROJ::pc(c,y)")
    pc = w.pdf("pc")
    assert lines(capsys) == ["GENPROJ_[g_X_f]_Norm[y]_denominator_Int[y]"]
    for _ in range(2):
        assert pc.getVal(over(w, "xz")) == roots(0.017050758915224444)
    assert lines(capsys) == ["SUBPROD_g_NORM[y]_X_f_NORM[x]_Int[y]"]
    cdf = pc.createCdf(over(w, "x"))
    assert lines(capsys) == ["SPECINT[g_NORM[y]_X_f_cdf_NORM[x_prime]]_Int[y]"]
    assert cdf.getVal() == roots(0.72241866975676483)


def test_factors_that_share_an_observable_are_drawn_together(w: Any, capsys: Any) -> None:
    """``x`` by ``f``, given the ``y`` drawn by how the two are distributed over it."""
    generator().SetSeed(5)
    capsys.readouterr()
    data = w.pdf("m").generate(over(w, "xyz"), 5)
    assert lines(capsys) == [
        f"{TOGETHER}_Norm[x,y]_denominator_Int[y]",
        *[f"{TOGETHER}_Int[x]_Norm[x,y]_denominator_Int[y]"] * 2,
    ]
    assert [[round(float(v), 12) for v in data.column(name)[:2]] for name in "xyz"] == [
        pytest.approx([-1.18047024430617, 1.16270626103869]),
        pytest.approx([-0.76901551303024, 0.869104591201904]),
        pytest.approx([2.38851441112191, -0.356166194687506]),
    ]


def test_a_factor_that_cannot_draw_its_own_observable_leaves_it_to_the_sampler(w: Any) -> None:
    """And after the shared one: ``x`` is ``e``'s alone, which has no generator."""
    w.factory("EXPR::e('exp(-x*x)+y*y',x,y)")
    w.factory("Uniform::u(y)")
    w.factory("PROD::m3(e,u)")
    generator().SetSeed(5)
    data = w.pdf("m3").generate(over(w, "xy"), 2)
    assert list(data.column("x")) == pytest.approx([2.11473734118044, 1.37060487026247])
    assert list(data.column("y")) == pytest.approx([2.44944955253577, 4.81426145428927])


def test_a_likelihood_normalises_each_factor_and_then_the_two(w: Any, capsys: Any) -> None:
    data = w.pdf("m").generate(over(w, "xyz"), 10)
    nll = w.pdf("m").createNLL(data)
    capsys.readouterr()
    nll.getVal()
    assert lines(capsys) == [
        "f_Int[x,y]",
        "GENPROJ_[f_over_f_Int[x,y]_X_g_over_g_Int[y]]_Norm[x,y]_denominator_Int[y]",
    ]


def test_a_histogram_takes_factors_that_share_an_observable_whole(w: Any) -> None:
    parts = _normalised_parts(w.pdf("m"), frozenset("xyz"))
    assert [one.GetName() for one, _ in parts] == ["m"]
    assert [one.GetName() for one, _ in _normalised_parts(w.pdf("m"), frozenset("xz"))] == [
        "f",
        "g",
        "h",
    ]


def test_a_background_averaged_over_is_a_joint_integral_of_a_term_and_a_factor(
    capsys: Any,
) -> None:
    """Zbi_Zgamma.C's hybrid: a count's density given the background, averaged over what a side
    band and a prior say of it. A copy made to plot or to generate from normalises first."""
    w = RooWorkspace("w")
    w.factory("Poisson::px(x[150,0,500],sum::splusb(s[0,0,100],b[100,0,300]))")
    w.factory("Poisson::py(y[100,0,500],prod::taub(tau[1.],b))")
    w.factory("Uniform::prior_b(b)")
    w.factory("PROJ::average(PROD::foo(px|b,py,prior_b),b)")
    average, x = w.pdf("average"), over(w, "x")
    band = "GENPROJ_[py_X_prior_b]_Norm[b]"
    alone = f"{band}_denominator_Int[b]"
    log = capsys.readouterr().out
    assert "GENPROJ_[py_X_prior_b_X_px]_Norm[b]_denominator_Int[b]" in log
    assert average.getVal(x) == pytest.approx(0.00016846124789445002, rel=1e-12)
    joint = f"SPECINT[{band}_X_px_NORM[x]]_Int[b]"
    said = [line.split("init(")[1].split(") using")[0] for line in
            capsys.readouterr().out.splitlines()]  # fmt: skip
    assert said == [alone, joint, alone]
    announce(average, frozenset("x"), normalising=True)
    assert [
        part in line
        for part, line in zip(
            (alone, joint, alone), capsys.readouterr().out.splitlines(), strict=True
        )
    ] == [True] * 3
    cdf = average.createCdf(x)
    copied = joint.replace("px_NORM[x]", "px_cdf_NORM[x_prime]")
    assert [part in line for part, line in zip(
        (alone, alone, copied, alone), capsys.readouterr().out.splitlines(), strict=True)
    ] == [True] * 4  # fmt: skip
    assert cdf.getVal() == pytest.approx(0.99922590570347691, rel=1e-12)


def test_what_is_integrated_over_is_no_parameter(capsys: Any) -> None:
    """rs401d_FeldmanCousins.C's signal: ``L`` projected out, ``EP`` and ``LP`` integrated over.
    ROOT has none of the three among the model's parameters, and fits none."""
    w = RooWorkspace("w")
    w.factory("EXPR::p('pow(sin(1.27*d*L/E),2)',L[0.8,0.6,1],E[15,10,60],d[40,1,300])")
    w.factory("EXPR::q('pow(sin(1.27*d*LP/EP),2)',LP[0.8,0.6,1],EP[15,10,60],d)")
    capsys.readouterr()
    signal = w.pdf("p").createProjection(over_names(w, "L"))
    assert "RooRealIntegral::init(p_Int[L]) using numeric" in capsys.readouterr().out
    whole = w.pdf("q").createIntegral(over_names(w, "EP", "LP"))
    product = RooProduct("n", "n", [whole, w.var("d")])
    model = RooAddPdf("model", "", [signal], [product])
    names = {one.GetName() for one in model.getParameters(over_names(w, "E"))}
    assert names == {"d"} and {one.GetName() for one in signal.getVariables()} == {"E", "d"}
    everything = over_names(w, "E", "L")
    assert [one.GetName() for one in signal.getObservables(everything)] == ["E"]
    assert len(signal.getObservables(everything, False)) == 2
    assert capsys.readouterr().out == ""  # said when it is evaluated, not when it is made
    assert whole.getVal() == pytest.approx(12.8011608266569, rel=1e-12)
    assert "RooRealIntegral::init(q_Int[EP,LP]) using numeric" in capsys.readouterr().out


def test_a_plots_projection_says_the_integrals_of_the_terms_together(w: Any, capsys: Any) -> None:
    capsys.readouterr()
    assert w.pdf("m").announce_projection(frozenset("y"), frozenset("xyz")) is True
    assert lines(capsys) == [
        f"{TOGETHER}_Int[y]_Norm[x,y]_numerator_Int[y]",
        f"{TOGETHER}_Int[y]_Norm[x,y]_denominator_Int[y]",
    ]
    w.factory("PROJ::pm(m,y)")
    capsys.readouterr()
    pm = w.pdf("pm")
    # over x too, the two factors' term is integrated over all its own: one, and nothing to say
    assert pm.announce_projection(frozenset("x"), frozenset("xz")) is False
    assert lines(capsys) == []
    assert pm.announce_projection(frozenset("z"), frozenset("xz")) is True
    assert lines(capsys) == [
        f"{TOGETHER}_Int[y]_Norm[x,y]_numerator_Int[y]",
        f"{TOGETHER}_Int[y]_Norm[x,y]_denominator_Int[y]",
    ]


def test_an_integral_a_product_keeps_is_said_once(w: Any, capsys: Any) -> None:
    """Only a product has terms to say: a projection of a plain density says its own integral."""
    capsys.readouterr()
    m = w.pdf("m")
    assert [m.announce_once(frozenset("y"), frozenset("xyz")) for _ in range(2)] == [True, True]
    assert len(lines(capsys)) == 2
    plain = w.pdf("f").createProjection(over(w, "y"))
    plain._announce_norm(frozenset("x"))
    assert plain.announce_projection(frozenset("x"), frozenset("x")) is False


def test_a_factor_of_none_of_the_observables_draws_nothing(w: Any) -> None:
    data = w.pdf("m").generate(over(w, "xy"), 4)
    assert data.numEntries() == 4
    assert {one.GetName() for one in data.get()} == {"x", "y"}
