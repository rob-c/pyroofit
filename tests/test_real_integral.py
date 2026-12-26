"""``RooRealIntegral``: ROOT 6.40.04's server flags, variables and linear observables."""

from __future__ import annotations

import pytest

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.integral import RooRealIntegral
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.pdfs.histpdf import RooHistPdf
from pyroofit.pdfs.projected import RooProjectedPdf
from pyroofit.variables import RooConstVar, RooLinearVar, RooRealVar
from pyroofit.workspace import RooWorkspace


def test_an_integrals_direct_servers_are_its_observable_function_and_parameters() -> None:
    ws = RooWorkspace()
    ws.factory("Product::mu_mod({mu[-0.005, -5.0, 5.0], 10.0})")
    ws.factory("Gaussian::gauss(x[0, 1], mu_mod, 2.0)")
    x, gauss, mu_mod, const = (
        ws.var("x"),
        ws.pdf("gauss"),
        ws.function("mu_mod"),
        ws.pdf("gauss").servers()[-1],
    )
    integral = gauss.createIntegral(x)
    assert integral.GetName() == "gauss_Int[x]"
    assert [(one.GetName(), one.isValueServer(integral), one.isShapeServer(integral))
            for one in integral.servers()] == [
        ("x", False, True),
        ("gauss", False, False),
        ("mu_mod", True, False),
        ("2", True, False),
    ]
    assert [one.GetName() for one in integral.anaIntVars()] == ["x"]
    assert [one.GetName() for one in integral.numIntRealVars()] == []
    assert [one.GetName() for one in integral.intVars()] == ["x"]
    assert integral.isValid() is True
    assert integral.integrand() is gauss
    assert integral.intRange() is None and integral.funcNormSet() is None
    assert integral.addOwnedComponents(RooConstVar("extra", "", 1.0)) is True
    assert x.isShapeServer(integral) and mu_mod.isValueServer(integral)
    assert not const.isShapeServer(integral) and const.isValueServer(integral)


def test_a_wrapped_density_keeps_the_same_direct_server_interface() -> None:
    ws = RooWorkspace()
    ws.factory("Product::mu_mod({mu[-0.005, -5.0, 5.0], 10.0})")
    ws.factory("Gaussian::gauss(x[0, 1], mu_mod, 2.0)")
    x, gauss = ws.var("x"), ws.pdf("gauss")
    wrapped = RooGenericPdf("gaussWrapped", "gauss", gauss)
    plain = gauss.createIntegral(x, gauss.getIntegratorConfig(), None)
    generic = wrapped.createIntegral(x, gauss.getIntegratorConfig(), None)
    assert sorted(one.GetName() for one in plain.servers()) == ["2", "gauss", "mu_mod", "x"]
    assert sorted(one.GetName() for one in generic.servers()) == [
        "2",
        "gaussWrapped",
        "mu_mod",
        "x",
    ]
    assert [(one.isValueServer(generic), one.isShapeServer(generic))
            for one in sorted(generic.servers(), key=lambda one: one.GetName())] == [
        (True, False),
        (False, False),
        (True, False),
        (False, True),
    ]


def test_a_linear_observable_is_resolved_before_the_analytical_integral() -> None:
    x = RooRealVar("x", "x", 0, -10, 10)
    x.setBins(10)
    data = RooDataHist("dh", "dh", RooArgList(x))
    for index in range(x.numBins()):
        data.set(index, 10.0, 0.0)
    shift = RooRealVar("shift", "shift", 2.0, -10, 10)
    slope = RooRealVar("slope", "slope", 1.0)
    shifted = RooLinearVar("x_shifted", "x_shifted", x, slope, shift)
    density = RooHistPdf("pdf", "pdf", shifted, x, data)
    integral = RooRealIntegral("integ", "integ", density, RooArgList(x), None, None)
    assert integral.getVal() == 90.0
    assert [one.GetName() for one in integral.anaIntVars()] == ["x_shifted"]
    assert [one.GetName() for one in integral.numIntRealVars()] == []
    assert [one.GetName() for one in integral.intVars()] == ["x_shifted"]
    assert density.createIntegral(RooArgSet(x)).GetName() == "pdf_Int[x]"
    assert density.createIntegral(RooArgSet(shifted)).GetName() == "pdf_Int[x_shifted]"
    assert density.createIntegral(RooArgSet(shifted)).getVal() == 90.0


def test_a_linear_gaussian_is_integrated_through_its_transformed_observable() -> None:
    ws = RooWorkspace()
    ws.factory("LinearVar::x2(x[0, 1], 1, 0)")
    ws.factory("LinearVar::y2(y[0, 1], 1, 0)")
    ws.factory("Gaussian::gauss2(x2, y2, 0.2)")
    x, y, density = ws.var("x"), ws.var("y"), ws.pdf("gauss2")
    integral = density.createIntegral(RooArgSet(y), NormSet=RooArgSet(x, y))
    assert integral.GetName() == "gauss2_Int[y]_Norm[x,y]"
    assert integral.getVal() == pytest.approx(1.1750993663032119, rel=1e-12)
    assert [one.GetName() for one in integral.anaIntVars()] == ["y2"]
    assert [one.GetName() for one in integral.numIntRealVars()] == []
    assert [(one.GetName(), one.isValueServer(integral), one.isShapeServer(integral))
            for one in integral.servers()] == [
        ("y2", False, False),
        ("gauss2", False, False),
        ("y", False, True),
        ("1", True, False),
        ("0", True, False),
        ("x2", True, False),
        ("0.2", True, False),
    ]


def test_a_projected_pdf_exposes_the_projected_variable_as_a_shape_server() -> None:
    ws = RooWorkspace()
    ws.factory("Product::mu_mod({mu[-0.005, -5.0, 5.0], 10.0})")
    ws.factory("Gaussian::gauss(x[0, 1], mu_mod, sigma[1, 0.5, 2.0])")
    x, sigma, gauss, mu_mod = (
        ws.var("x"),
        ws.var("sigma"),
        ws.pdf("gauss"),
        ws.function("mu_mod"),
    )
    projected = RooProjectedPdf("gaussProj", "", gauss, sigma)
    assert [(one.GetName(), one.isValueServer(projected), one.isShapeServer(projected))
            for one in projected.servers()] == [
        ("gauss", False, False),
        ("sigma", False, True),
        ("x", True, False),
        ("mu_mod", True, False),
    ]
    assert x.isValueServer(projected) and not x.isShapeServer(projected)
    assert mu_mod.isValueServer(projected) and not mu_mod.isShapeServer(projected)
    assert not sigma.isValueServer(projected) and sigma.isShapeServer(projected)
    integral = projected.createIntegral(x, gauss.getIntegratorConfig(), None)
    assert len(integral.servers()) == 4
    assert x.isShapeServer(integral) and not x.isValueServer(integral)
    assert mu_mod.isValueServer(integral) and not mu_mod.isShapeServer(integral)
    assert sigma.isShapeServer(integral) and not sigma.isValueServer(integral)


def test_a_gaussian_whose_sigma_depends_on_x_is_integrated_numerically() -> None:
    ws = RooWorkspace()
    ws.factory("x[100., 1000.]")
    ws.factory("expr::res('0.07 * x + 2.0',x)")
    ws.factory("Gaussian::sig(x, 200., res)")
    x, density = ws.var("x"), ws.pdf("sig")
    analytic = density.createIntegral(x).getVal()
    density.forceNumInt(True)
    numeric = density.createIntegral(x).getVal()
    assert analytic == pytest.approx(40.710573930319143, rel=1e-12)
    assert numeric == analytic


def test_a_collections_value_copy_shares_its_members() -> None:
    x, y = RooRealVar("x", "", 1), RooRealVar("y", "", 2)
    original = RooArgList(x, y)
    copied = original.__value_copy__()
    assert type(copied) is RooArgList and copied is not original
    assert list(copied) == [x, y]
    copied.add(x)
    assert len(original) == 2 and len(copied) == 3
