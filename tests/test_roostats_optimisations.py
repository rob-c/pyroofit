"""Optimisations ported from ``roostats-opt``: fit plan reuse, rule points, and flat formulas."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import pytest
from pyformula.nodes import Cast, Number

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.compiled import _all_floats, _flatten
from pyroofit.cubature import rule_points
from pyroofit.data.datahist import RooDataHist
from pyroofit.fitting import hffit
from pyroofit.fitting.minimizer import RooMinimizer
from pyroofit.formula import RooFormula
from pyroofit.functions import RooProduct
from pyroofit.integration import _integrand
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.histfactory import FlexibleInterpVar, ParamHistFunc
from pyroofit.pdfs.histpdf import RooHistFunc
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.variables import RooConstVar, RooRealVar


def _filled(name: str, x: Any, contents: list[float]) -> RooDataHist:
    made = RooDataHist(name, "", RooArgSet(x))
    for at, content in enumerate(contents):
        x.setVal(at + 0.5)
        made.add(RooArgSet(x), content)
    return made


def _binned_model() -> tuple[Any, Any, Any, Any, Any]:
    x = RooRealVar("x", "", 0.0, 4.0)
    x.setBins(4)
    mu = RooRealVar("mu", "", 1.0, 0.0, 5.0)
    alpha = RooRealVar("alpha", "", 0.0, -3.0, 3.0)
    interp = FlexibleInterpVar("interp", "", RooArgList(alpha), 1.0, [0.9], [1.1], [4])
    sig_hist = _filled("dsig", x, [1.0, 4.0, 2.0, 1.0])
    sig_func = RooHistFunc("fsig", "", x, sig_hist)
    scale = RooProduct("scale", "", RooArgList(mu, interp))
    gamma_vars = [RooRealVar(f"gamma_{i}", "", 1.0, 0.0, 5.0) for i in range(4)]
    gammas = ParamHistFunc("gammas", "", RooArgSet(x), RooArgList(*gamma_vars))
    sig_term = RooProduct("sig_term", "", RooArgList(sig_func, gammas))
    model = RooRealSumPdf("model", "", RooArgList(sig_term), RooArgList(scale), True)
    model.setAttribute("BinnedLikelihood")
    data = _filled("obs", x, [5.0, 7.0, 2.0, 1.0])
    nom = RooRealVar("alpha_nom", "", 0.0, -5.0, 5.0)
    constraint = RooGaussian("c", "", nom, alpha, RooConstVar("one", "", 1.0))
    prod = RooProdPdf("prod", "", RooArgList(model, constraint))
    nll = prod.createNLL(data, GlobalObservables=RooArgSet(nom))
    minimizer = RooMinimizer(nll)
    minimizer._optimizing = True
    minimizer.setPrintLevel(-1)
    return sig_hist, interp, nom, nll, minimizer


def test_a_second_fit_of_the_same_data_reuses_the_prepared_plan() -> None:
    _, _, _, _, minimizer = _binned_model()
    hffit._PLANS.clear()
    before = hffit._prepare(minimizer, minimizer._migrad)
    assert before is not None
    assert hffit._prepare(minimizer, minimizer._migrad) is before


def test_in_place_mutations_invalidate_a_kept_plan() -> None:
    sig_hist, interp, _, nll, minimizer = _binned_model()
    hffit._PLANS.clear()
    first = hffit._prepare(minimizer, minimizer._migrad)
    assert first is not None
    # In-place global observable update rebuilds the plan.
    nll._global_values["alpha_nom"] = 0.5
    second = hffit._prepare(minimizer, minimizer._migrad)
    assert second is not None and second is not first
    # In-place interpolation metadata update rebuilds the plan.
    interp._high[0] = 1.2
    third = hffit._prepare(minimizer, minimizer._migrad)
    assert third is not None and third is not second
    # In-place histogram weight update rebuilds the plan.
    sig_hist._weights *= 1.5
    fourth = hffit._prepare(minimizer, minimizer._migrad)
    assert fourth is not None and fourth is not third
    assert fourth.total() == pytest.approx(nll.channel(nll.pdf, None), rel=1e-15)


def test_a_plan_dies_with_its_likelihood() -> None:
    sig_hist, interp, nom, nll, minimizer = _binned_model()
    hffit._PLANS.clear()
    assert hffit._prepare(minimizer, minimizer._migrad) is not None
    assert nll in hffit._PLANS
    kept = weakref.ref(nll)
    del sig_hist, interp, nom, nll, minimizer
    gc.collect()
    assert kept() is None and not hffit._PLANS


def test_rule_points_handles_reversed_and_zero_width_boxes() -> None:
    regular = rule_points([0.2, -0.3], [0.5, 0.25])
    assert regular.shape == (17, 2)
    reversed_box = rule_points([0.2, -0.3], [-0.5, 0.25])
    zero_box = rule_points([0.2, -0.3], [0.0, 0.25])
    assert reversed_box.shape[1] == 2 and zero_box.shape[1] == 2
    assert len(reversed_box) < len(regular)
    assert len(zero_box) < len(regular)


def test_integrand_preserves_array_shape_and_broadcasts_scalars() -> None:
    points = np.array([[1.0], [2.0], [3.0]])
    scalar_at = _integrand(lambda ctx: 5.0, {}, ["x"])
    np.testing.assert_array_equal(scalar_at(points), [5.0, 5.0, 5.0])
    array_at = _integrand(lambda ctx: ctx["x"] * 2.0, {}, ["x"])
    np.testing.assert_array_equal(array_at(points), [2.0, 4.0, 6.0])


def test_flattened_formula_matches_guarded_closures_bit_for_bit() -> None:
    osc = RooFormula(
        "std::pow(std::sin(1.27 * x[2] * x[0] / x[1]), 2)",
        [
            RooRealVar("l", "l", 0.8, 0.6, 1.0),
            RooRealVar("e", "e", 15.0, 10.0, 60.0),
            RooRealVar("d", "d", 40.0, 1.0, 300.0),
        ],
    )
    compiled = osc._compiled
    assert compiled._flat is not None
    rng = np.random.default_rng(20261201)
    for trial in range(100):
        columns: dict[str, Any] = {
            "_rf0_": rng.uniform(0.6, 1.0, 17),
            "_rf1_": rng.uniform(10.0, 60.0, 17),
            "_rf2_": float(rng.uniform(1.0, 300.0)),
        }
        if trial % 3 == 0:
            columns = {
                "_rf0_": float(rng.uniform(0.6, 1.0)),
                "_rf1_": float(rng.uniform(10.0, 60.0)),
                "_rf2_": float(rng.uniform(1.0, 300.0)),
            }
        guarded = np.asarray(compiled._closure(columns))
        flattened = np.asarray(compiled._flat(columns, compiled._constants, compiled._functions))
        np.testing.assert_array_equal(guarded, flattened)


def test_flattened_formula_covers_unary_ternary_and_non_float_fallbacks() -> None:
    x = RooRealVar("x", "x", 0.5, -1.0, 1.0)
    unary_formula = RooFormula("!(x > 0) ? -x : +x", [x])
    compiled = unary_formula._compiled
    assert compiled._flat is not None
    columns = {"_rf0_": np.array([-0.5, 0.5])}
    np.testing.assert_array_equal(
        np.asarray(compiled._closure(columns)),
        np.asarray(compiled._flat(columns, compiled._constants, compiled._functions)),
    )
    assert _all_floats({"x": 1.5, "y": np.array([1.0])})
    assert not _all_floats({"x": 5})
    assert not _all_floats({"x": np.array([1], dtype=np.int64)})
    assert not _all_floats({"x": np.array(["a"], dtype="U1")})
    flat, _, _ = _flatten(Cast("double", Number(1.0)))
    assert flat is None
    cast_formula = RooFormula("double(x)", [x])
    assert cast_formula._compiled._flat is None
    assert float(cast_formula.evaluate({"x": 0.5})) == 0.5
