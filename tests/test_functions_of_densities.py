"""A function made of densities, asked for over a set of variables: each density is normalised.

The numbers are ROOT 6.40.04's, of a Gaussian and a uniform density at ``x = 1``."""

from __future__ import annotations

import pytest

from pyroofit.collections import RooArgSet
from pyroofit.functions import RooAddition, RooFormulaVar, RooPolyVar, RooProduct
from pyroofit.pdfs.basic import RooGaussian, RooUniform
from pyroofit.variables import RooRealVar

X = RooRealVar("x", "x", 1, -5, 15)
M = RooRealVar("m", "m", 0.2, 0, 2)
PARTS = [RooGaussian("g", "g", X, 2.0, 1.5), RooUniform("u", "u", X)]

CASES = [
    (RooProduct("P", "P", PARTS), 0.800737403, 0.0106482831, 0.0499999692),
    (RooAddition("A", "A", PARTS), 1.8007374, 0.262965663, 23.7599367),
    (RooAddition("A2", "A", PARTS, [M, RooUniform("v", "v", X)]), 1.16014748, None, None),
    (RooFormulaVar("F", "@0/@1", PARTS), 0.800737403, 4.25931326, 20.0),
    (RooPolyVar("V", "V", X, PARTS), 1.8007374, 0.262965663, None),
    (RooPolyVar("N", "N", X, []), 0.0, 0.0, 0.0),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case[0].GetName())
def test_a_functions_densities_are_normalised_over_the_set_it_is_asked_for(case):
    function, bare, normalised, integral = case
    over = RooArgSet(X)
    assert function.getVal() == pytest.approx(bare, rel=1e-8)
    if normalised is not None:
        assert function.getVal(over) == pytest.approx(normalised, rel=1e-8)
    if integral is not None:
        assert function.createIntegral(over, over).getVal() == pytest.approx(integral, rel=1e-5)
    assert function.getVal() == pytest.approx(bare, rel=1e-8)  # and no set is none again


def test_a_product_takes_its_terms_one_by_one_and_lists_them_as_components():
    first = RooRealVar("a", "a", 2, 0, 10)
    second = RooRealVar("b", "b", 3, 0, 10)
    product = RooProduct("p", "p", first, second)
    assert product.getVal() == 6
    assert [one.GetName() for one in product.components()] == ["a", "b"]
    assert [one.GetName() for one in product.pdfList()] == ["a", "b"]
