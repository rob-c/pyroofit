"""The algebra of a morphing function, and the sums it is made of, without a file of samples."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit.binning import RooBinning
from pyroofit.pdfs.lagrangian import formulas as algebra
from pyroofit.pdfs.lagrangian.cache import samples_needed
from pyroofit.pdfs.linear import RooLinearCombination
from pyroofit.pdfs.realsum import RooRealSumFunc
from pyroofit.variables import RooRealVar


def couplings(*names: str) -> list[Any]:
    return [RooRealVar(name, name, 1.0, -5.0, 5.0) for name in names]


def test_one_vertex_of_two_couplings_is_a_quadratic_in_them() -> None:
    a, b = couplings("a", "b")
    diagram = algebra.diagram_of([[a, b]], [a, b])
    assert diagram == [[True, True]]
    assert algebra.polynomials(diagram) == [(2, 0), (1, 1), (0, 2)]


def test_two_vertices_that_share_a_coupling_are_taken_from_the_last() -> None:
    a, b = couplings("a", "b")
    diagram = algebra.diagram_of([[a, b], [a]], [a, b])
    assert algebra.polynomials(diagram) == [(4, 0), (3, 1), (2, 2)]


def test_the_samples_needed_are_as_many_as_the_terms() -> None:
    a, b = couplings("a", "b")
    assert samples_needed(([[a, b]],)) == 3
    assert samples_needed((1, 1, 0)) == 1
    assert samples_needed((2, 0, 1)) == 6


def test_a_name_a_formula_cannot_have_is_made_one() -> None:
    assert algebra.valid_name("a/b^c*d[e]") == "a_bcXde"


def test_the_operators_are_what_the_couplings_are_made_of_once_each() -> None:
    a, b = couplings("a", "b")
    product = algebra.RooProduct("ab", "ab", [a, b])
    assert algebra.operators_of([product, a]) == [a, b]


def test_a_value_out_of_range_stretches_it_only_if_forced(capsys: Any) -> None:
    (a,) = couplings("a")
    algebra.set_parameter(a, 7.0, False)
    algebra.set_parameter(a, -7.0, False)
    assert a.getVal() == 1.0
    said = capsys.readouterr().err
    assert "parameter a out of bounds: 7 > 5" in said and "-7 < -5" in said
    algebra.set_parameter(a, 7.0, True)
    algebra.set_parameter(a, -7.0, True)
    assert (a.getMin(), a.getVal(), a.getMax()) == (-7.0, -7.0, 7.0)


def test_parameters_not_named_rest_unless_they_are_constant() -> None:
    a, b, c = couplings("a", "b", "c")
    b.setConstant(True)
    algebra.set_parameters({"a": 2.0, "unknown": 9.0}, [a, b, c])
    assert [one.getVal() for one in (a, b, c)] == [2.0, 1.0, 0.0]


def terms(samples: algebra.Samples, given: list[Any], flags: Any = (), flag_values: Any = None,
          apart: Any = ()) -> list[str]:  # fmt: skip
    found = algebra.formulas_of("m", algebra.polynomials([[True] * len(given)]), given,
                                list(flags), samples, flag_values or {}, list(apart))  # fmt: skip
    return [one.GetTitle() for one in found]


SAMPLES = {"one": {"a": 1.0, "b": 1.0}, "two": {"a": 1.0, "b": 2.0}, "zero": {"a": 1.0}}


def test_a_term_of_a_coupling_no_sample_has_is_left_out() -> None:
    a, b = couplings("a", "b")
    assert terms(SAMPLES, [a, b]) == ["a * a", "a * b", "b * b"]
    assert terms({"only": {"a": 1.0}}, [a, b]) == ["a * a"]


def test_a_leading_order_coupling_is_never_squared_and_some_do_not_interfere() -> None:
    a, b = couplings("a", "b")
    b.setAttribute("LO")
    assert terms(SAMPLES, [a, b]) == ["a * a", "a * b"]
    assert terms(SAMPLES, [a, b], apart=[["a", "b"]]) == ["a * a"]


def test_a_flag_multiplies_the_terms_of_its_order_or_takes_them_away() -> None:
    a, b = couplings("a", "b")
    b.setAttribute("NewPhysics")
    flag = RooRealVar("nNP1", "nNP1", 1.0, 0.0, 1.0)
    flag.setStringAttribute("NewPhysics", "1")
    on = {"one": {"nNP1": 1.0}, "two": {"nNP1": 0.0}}
    assert terms(SAMPLES, [a, b], [flag], on) == ["a * a", "a * b * nNP1", "b * b"]
    off = {"one": {"nNP1": 0.0}}
    assert terms(SAMPLES, [a, b], [flag], off) == ["a * a", "b * b"]


def test_the_matrix_has_every_terms_value_for_every_sample() -> None:
    a, b = couplings("a", "b")
    flag = RooRealVar("nNP1", "nNP1", 1.0, 0.0, 1.0)
    flag.setStringAttribute("NewPhysics", "1")
    b.setAttribute("NewPhysics")
    made = algebra.formulas_of("m", [(2, 0), (1, 1), (0, 2)], [a, b], [flag], SAMPLES, {}, [])
    found = algebra.matrix_of(SAMPLES, made, [a, b], {"two": {"nNP1": 0.0}}, [flag])
    assert found.tolist() == [[1.0, 1.0, 1.0], [1.0, 0.0, 4.0], [1.0, 0.0, 0.0]]
    weights = algebra.weights_of("m", SAMPLES, made, np.eye(3))
    assert [one.GetName() for one in weights] == ["w_one_m", "w_two_m", "w_zero_m"]


def test_a_linear_combination_adds_from_the_smallest_with_what_rounding_lost() -> None:
    a, b, c = (RooRealVar(n, n, v, -1e20, 1e20) for n, v in (("a", 1e16), ("b", 1.0), ("c", 1.0)))
    made = RooLinearCombination("s", [1.0, 1.0, 1.0], [a, b, c])
    assert made.getVal() == 1e16 + 2.0
    made.setCoefficient(0, 0.0)
    assert (made.getVal(), made.getCoefficient(0)) == (2.0, 0.0)
    assert made.printArgs() == "[0*a+1*b+1*c]"
    assert made.plot_sampling_hint("a", 0.0, 1.0) is None
    assert RooLinearCombination("none").getVal() == 0.0


def test_a_sum_of_functions_is_a_function_and_the_last_coefficient_may_be_the_rest() -> None:
    a, b = couplings("a", "b")
    b.setVal(3.0)
    share = RooRealVar("share", "share", 0.25)
    made = RooRealSumFunc("f", "f", [a, b], [share])
    assert made.getVal() == 0.25 * 1.0 + 0.75 * 3.0
    assert not made.InheritsFrom("RooAbsPdf")


def test_a_binning_is_made_of_a_count_and_its_boundaries() -> None:
    made = RooBinning(3, [0.0, 1.0, 3.0, 7.0])
    assert made.array().tolist() == [0.0, 1.0, 3.0, 7.0]
    assert (made.lowBound(), made.highBound(), made.numBins()) == (0.0, 7.0, 3)


def test_a_combination_of_mismatched_lengths_is_refused() -> None:
    with pytest.raises(ValueError, match="zip"):
        RooLinearCombination("s", [1.0], couplings("a", "b")).getVal()
