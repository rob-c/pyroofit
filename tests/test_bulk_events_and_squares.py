"""Events made together, squared weights of filled bins, and what a likelihood depends on."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyroofit._random import TRandom3
from pyroofit.data.datahist import RooDataHist
from pyroofit.generation import foam as foams
from pyroofit.generation.contexts import NumericContext
from pyroofit.generation.foam import Foam
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar


def hill(points: Any) -> Any:
    return 0.1 + points[:, 0] ** 2 * (1.0 - points[:, -1])


def made(**settings: Any) -> Foam:
    foam = Foam(hill, 2, TRandom3(99), n_cells=80, **settings)
    foam.initialize()
    return foam


def sums(foam: Foam) -> list[Any]:
    return [foam.n_calls, foam.nev_gen, foam.sum_wt, foam.sum_wt2, foam.wt_max, foam.wt_min,
            foam.sum_ove, foam.mc_wt, foam.mc_vect.tolist()]  # fmt: skip


@pytest.mark.parametrize("ceiling", [1.1, 0.8])
@pytest.mark.parametrize("block", [1 << 16, 50])
def test_events_made_together_are_those_made_one_by_one(
    monkeypatch: Any, ceiling: float, block: int
) -> None:
    """The same events, sums, and place in the generator's sequence, whatever the blocks."""
    monkeypatch.setattr(foams, "TRIALS", block)
    one, many = made(), made()
    one.max_wt_rej = many.max_wt_rej = ceiling
    singly = np.array([one.make_event() for _ in range(400)])
    together = many.make_events(400)
    assert together.tolist() == singly.tolist()
    for ours, theirs in zip(sums(many), sums(one), strict=True):
        assert ours == pytest.approx(theirs, rel=1e-14)
    assert many.rng.rndm() == one.rng.rndm()
    assert many.make_events(0).shape == (0, 2)


def test_a_block_without_an_event_leaves_the_last_one_kept() -> None:
    foam = made()
    foam.make_events(3)
    last = foam.mc_vect.tolist()
    foam._count_many(np.zeros((0, 2)), np.array([0.25]), np.zeros(0))
    assert foam.mc_vect.tolist() == last and foam.wt_min <= 0.25


def test_a_numeric_context_makes_events_together_only_if_its_sampler_can() -> None:
    x = RooRealVar("x", "x", 0, 10)
    shape = RooGenericPdf("g", "g", "1+x", [x])
    generator().SetSeed(7)
    context = NumericContext(shape, frozenset(["x"]))
    columns = context.events(5)
    assert columns is not None and columns["x"].shape == (5,)
    context.sampler = object()
    assert context.events(5) is None


def test_squared_weights_of_a_binned_dataset_are_those_kept_of_its_errors() -> None:
    """``SumW2Error`` on a filled histogram: a bin's squares are its error's, not its content's."""
    x = RooRealVar("x", "x", 0, 2)
    x.setBins(2)
    data = RooDataHist("d", "d", [x])
    data.set(0, 100.0, 2.0)
    data.set(1, 50.0, 3.0)
    mean, width = RooRealVar("m", "m", 0.8, 0, 2), RooRealVar("s", "s", 0.7)
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    inner = getattr(nll, "func", nll)
    assert inner.counted.tolist() == [100.0, 50.0]
    inner.applyWeightSquared(True)
    assert inner.counted.tolist() == [4.0, 9.0]
    inner.applyWeightSquared(False)
    assert inner.counted.tolist() == [100.0, 50.0]


def test_a_projected_variable_is_no_parameter_of_the_likelihood() -> None:
    """What a projection integrates over, the evaluation never reads."""
    x, y = RooRealVar("x", "x", -5, 5), RooRealVar("y", "y", -5, 5)
    slope = RooRealVar("a", "a", 0.2, 0, 1)
    shape = RooGenericPdf("g", "g", "exp(-0.5*x*x-0.5*(y-a*x)^2)", [x, y, slope])
    projected = shape.createProjection([y])
    generator().SetSeed(3)
    data = projected.generate([x], 20)
    nll = projected.createNLL(data)
    inner = getattr(nll, "func", nll)
    assert [one.GetName() for one in inner.getParameters(None, False)] == ["a"]
