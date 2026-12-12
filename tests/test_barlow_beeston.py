"""A template whose bins are parameters, and the Poisson terms that constrain them.

The numbers are ROOT 6.40.04's, of the same two histograms.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyroofit.collections import RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.paramhist import RooHistConstraint, RooParamHistFunc
from pyroofit.pdfs.basic import RooUniform
from pyroofit.variables import RooRealVar


class Templates:
    """Four bins with a few entries, and the same four with many."""

    def __init__(self) -> None:
        self.x = RooRealVar("x", "x", 0, 4)
        self.x.setBins(4)
        self.few = self._hist("a", (3, 0, 5, 7))
        self.many = self._hist("b", (100, 200, 900, 50))
        self.first = RooParamHistFunc("f", "", self.few, self.x)
        self.second = RooParamHistFunc("g", "", self.many, self.x, self.first, True)

    def _hist(self, name: str, counts: Any) -> RooDataHist:
        made = RooDataHist(name, "", RooArgSet(self.x))
        for index, count in enumerate(counts):
            self.x.setVal(index + 0.5)
            if count:
                made.add(RooArgSet(self.x), count)
        return made


@pytest.fixture
def made() -> Templates:
    found = Templates()
    found.first.setActual(2, 1.5)
    found.x.setVal(2.2)
    return found


def test_a_bins_parameter_is_constant_and_as_uncertain_as_its_count(made: Templates) -> None:
    gammas = made.first.paramList()
    assert [one.getVal() for one in gammas] == [1, 1, 1.5, 1]
    errors = [one.getError() for one in gammas]
    assert errors == pytest.approx([3**-0.5, math.inf, 5**-0.5, 7**-0.5])
    assert all(one.isConstant() and one.getMax() == 1000 for one in gammas)
    assert (made.first.getActual(2), made.first.getNominal(2)) == (1.5, 5)
    assert made.first.getNominalError(2) == pytest.approx(2.77108189827683, rel=1e-12)
    assert made.first.relParam() and made.first.dataHist() is made.few


def test_a_parameter_may_be_the_content_itself(made: Templates) -> None:
    whole = RooParamHistFunc("h", "", made.few, made.x, None, False)
    assert [one.getVal() for one in whole.paramList()] == [3, 0, 5, 7]
    assert [one.getError() for one in whole.paramList()] == pytest.approx(
        [math.sqrt(3), 0, math.sqrt(5), math.sqrt(7)]
    )
    whole.setActual(0, 2.5)
    assert whole.getVal() == 5 and not whole.relParam()
    assert whole.createIntegral(RooArgSet(made.x)).getVal() == 81.5  # ROOT weighs them still


def test_its_integral_is_its_bins_as_far_as_the_range_reaches(made: Templates) -> None:
    made.x.setRange("r", 0.5, 2.25)
    on = RooArgSet(made.x)
    assert (made.first.getVal(), made.second.getVal()) == (7.5, 1350)
    assert made.first.createIntegral(on).getVal() == 17.5
    assert made.first.createIntegral(on, "r").getVal() == 3.375
    assert made.first.analytic_names(frozenset("y"), None) == frozenset()


def test_it_is_drawn_from_either_side_of_each_edge_it_has(made: Templates) -> None:
    hint = made.first.plot_sampling_hint("x", 0.5, 4)
    assert hint == pytest.approx(
        [at + by for at in (1, 2, 3, 4) for by in (-3.57035e-8, 3.57035e-8)], abs=1e-13
    )
    assert made.first.plot_sampling_hint("y", 0.5, 4) is None
    assert made.first.isBinnedDistribution()
    assert made.first.value({"x": np.array([2.2, 9.0])}).tolist() == [7.5, 0]


@pytest.mark.parametrize(
    ("which", "value", "logarithm", "free"),
    [
        ("one", 0.0036512359182135, -5.61268956097267, (0, 2, 3)),
        ("both", 5.41469597577347e-44, -99.6246273576864, (0, 1, 2, 3)),
        ("small", 0.024504481904255, -3.70889924329445, (0, 2)),
    ],
)
def test_the_bins_below_the_threshold_are_constrained_and_freed(
    made: Templates, which: str, value: float, logarithm: float, free: tuple[int, ...]
) -> None:
    given = {"both": RooArgSet(made.first, made.second)}.get(which, made.first)
    found = RooHistConstraint("c", "", given, {"small": 6}.get(which, 1000000))
    assert found.getVal() == pytest.approx(value, rel=1e-12)
    assert found.getLogVal() == pytest.approx(logarithm, rel=1e-14)
    expected = [f"{kind}_bin_{i}" for kind in ("c_nominal", "f_gamma") for i in free]
    assert [one.GetName() for one in found.getVariables()] == expected
    loose = [one.GetName() for one in made.first.paramList() if not one.isConstant()]
    assert loose == expected[len(free) :] and found.selfNormalized()


def test_a_parameter_of_nought_is_an_error_and_says_so(made: Templates, capsys: Any) -> None:
    constraint = RooHistConstraint("c", "", made.first)
    made.first.setActual(0, 0)
    assert constraint.getVal() == pytest.approx(0.0162971186334547, rel=1e-12)
    said = capsys.readouterr().out
    assert "[#0] ERROR:Eval -- ERROR in RooHistConstraint: gamma=0 and nom>0\n" in said


def test_what_is_constrained_together_has_one_set_of_parameters(
    made: Templates, capsys: Any
) -> None:
    stranger = RooParamHistFunc("s", "", made.many, made.x)
    with pytest.raises(ValueError, match="have different bin parameters"):
        RooHistConstraint("c", "", RooArgSet(made.first, stranger))
    flat = RooUniform("u", "", RooArgSet(made.x))
    RooHistConstraint("c", "", RooArgSet(flat, made.first))
    assert "ignoring input argument u which is not of type" in capsys.readouterr().out


def test_a_constraint_is_already_normalised_and_no_integral_of_it_is_announced(
    made: Templates, capsys: Any
) -> None:
    from pyroofit.cmdargs import RooCmdArg
    from pyroofit.pdfs.prodpdf import RooProdPdf
    from pyroofit.pdfs.realsum import RooRealSumPdf

    scale = RooRealVar("mu", "", 1, 0, 5)
    shape = RooRealSumPdf("p", "", made.first, scale, True)
    constraint = RooHistConstraint("c", "", made.first)
    on = RooCmdArg("Conditional", RooArgSet(shape), RooArgSet(made.x))
    model = RooProdPdf("m", "", RooArgSet(constraint), on)
    nll = model.createNLL(made.few)
    capsys.readouterr()
    near = nll.getVal()
    made.first.setActual(0, 1.2)
    assert math.isfinite(near) and nll.getVal() != near
    assert "c_Int[" not in capsys.readouterr().out
    for index in (0, 2, 3):
        made.first.setActual(index, 900)  # so far off that the product is nought
    assert nll.getVal() == math.inf


@pytest.mark.parametrize(("kind", "error"), [(0, 2.77108189827683), (1, 5.0), (2, 0.0)])
def test_a_bins_error_is_of_the_kind_asked_for(made: Templates, kind: int, error: float) -> None:
    made.few.get(2)
    assert made.few.weightError(kind) == pytest.approx(error, rel=1e-12)


@pytest.mark.parametrize(("kind", "name"), [(3, "Auto"), (4, "Expected")])
def test_a_bin_has_no_error_of_a_kind_that_needs_a_choice(
    made: Templates, kind: int, name: str
) -> None:
    with pytest.raises(ValueError, match=f"error type {name} not allowed here"):
        made.few.weightError(kind)


def test_a_fraction_of_an_entry_counts_as_none(made: Templates) -> None:
    half = RooParamHistFunc("w", "", made._hist("w", (0.5, 0, 0, 0)), made.x)
    assert RooHistConstraint("c", "", half).getLogVal() == 0


def test_the_integral_of_any_other_constraint_is_announced(capsys: Any) -> None:
    from pyroofit.cmdargs import RooCmdArg
    from pyroofit.data.dataset import RooDataSet
    from pyroofit.pdfs.generic import RooGenericPdf

    x, mean = RooRealVar("x", "", 0, 1), RooRealVar("m", "", 0.5, 0, 1)
    line = RooGenericPdf("line", "", "1+m*x", RooArgSet(x, mean))
    tie = RooGenericPdf("tie", "", "1-m*m", mean)
    data = RooDataSet("d", "", RooArgSet(x))
    line.createNLL(data, RooCmdArg("ExternalConstraints", RooArgSet(tie))).getVal()
    assert "init(tie_Int[m]) using numeric integrator" in capsys.readouterr().out
