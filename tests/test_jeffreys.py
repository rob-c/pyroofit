"""``RooJeffreysPrior`` and the legend its tutorial has made of a frame."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyroofit import hooks
from pyroofit.messages import INFO, SERVICE, WARNING, quieted
from pyroofit.pdfs.basic import RooGaussian, RooUniform
from pyroofit.pdfs.extend import RooExtendPdf
from pyroofit.pdfs.jeffreys import RooJeffreysPrior
from pyroofit.registry import MODULES
from pyroofit.variables import RooConstVar, RooRealVar


def counting() -> tuple[RooExtendPdf, RooRealVar, RooRealVar]:
    """A flat density with a number of events ``mu``: Jeffreys' prior of it is ``1/sqrt(mu)``."""
    x, mu = RooRealVar("x", "x", 0, 1), RooRealVar("mu", "mu", 100, 1, 200)
    return RooExtendPdf("p", "p", RooUniform("u", "u", [x]), mu), mu, x


def test_the_prior_of_a_poisson_mean_is_one_over_its_root(capsys: Any) -> None:
    """At a number and at an array of them; the model's own parameter stays where it was, and
    the fits say nothing."""
    model, mu, x = counting()
    prior = RooJeffreysPrior("jeffreys", "jeffreys", model, [mu], [x])
    assert prior.getVal() == pytest.approx(0.1, rel=1e-4)
    found = prior.compute({"mu": np.array([[4.0], [25.0], [200.0]])})
    assert found.shape == (3, 1)
    assert found[:, 0] == pytest.approx([0.5, 0.2, 1 / math.sqrt(200)], rel=1e-3)
    assert (mu.getVal(), mu.getMin(), mu.getMax()) == (100.0, 1.0, 200.0)
    assert capsys.readouterr().out == ""
    assert SERVICE.globalKillBelow() < WARNING
    assert "RooJeffreysPrior" in MODULES["pdfs.jeffreys"]


def test_a_prior_of_one_parameter_is_integrated_by_gauss_and_kronrod() -> None:
    model, mu, x = counting()
    prior = RooJeffreysPrior("jeffreys", "jeffreys", model, [mu], [x])
    chosen = prior.specialIntegratorConfig()
    assert chosen.method1D().getLabel() == "RooAdaptiveGaussKronrodIntegrator1D"
    both = RooJeffreysPrior("two", "two", model, [mu, RooRealVar("z", "z", 0, 1)], [x])
    assert both.specialIntegratorConfig() is None


def test_a_prior_depends_on_its_parameters_and_copies_its_model_anew() -> None:
    model, mu, x = counting()
    prior = RooJeffreysPrior("jeffreys", "jeffreys", model, [mu], [x])
    prior.getVal()
    assert [one.GetName() for one in prior.value_servers()] == ["mu"]
    copy = prior.clone("again")
    assert copy._kept is None and prior._kept is not None
    assert prior._kept.parameters.find("mu").getMin() == pytest.approx(1 - 19.9)
    assert copy.getVal() == pytest.approx(0.1, rel=1e-4)


def test_two_parameters_have_the_root_of_the_determinant() -> None:
    """A Gaussian of 100 events: the information on its mean and width is n/s^2 and 2n/s^2."""
    x = RooRealVar("x", "x", -20, 20)
    x.setBins(301)
    mean, width = RooRealVar("m", "m", 0, -5, 5), RooRealVar("s", "s", 2, 1, 5)
    shape = RooGaussian("g", "g", x, mean, width)
    model = RooExtendPdf("p", "p", shape, RooConstVar("n", "n", 100))
    prior = RooJeffreysPrior("jeffreys", "jeffreys", model, [mean, width], [x])
    assert prior.getVal() == pytest.approx(100 * math.sqrt(2) / 4, rel=1e-2)


def test_messages_below_a_level_are_kept_back_for_a_while() -> None:
    before = SERVICE.globalKillBelow()
    with quieted(INFO):
        assert SERVICE.globalKillBelow() == INFO
    assert SERVICE.globalKillBelow() == before


class Legend:
    """What a frame asks of ``TLegend``, written down."""

    def __init__(self, *place: float) -> None:
        self.did: list[Any] = [place]

    def __getattr__(self, name: str) -> Any:
        return lambda one: self.did.append((name, getattr(one, "GetName", lambda: one)()))


def test_a_frames_legend_has_everything_on_it(monkeypatch: Any) -> None:
    asked: list[Any] = []
    monkeypatch.setattr(hooks, "_REQUIRE", lambda *point: asked.append(point) or Legend)
    x = RooRealVar("x", "x", 0, 1)
    frame = x.frame()
    for name in ("one", "two"):
        frame.addObject(RooConstVar(name, name, 1.0))
    assert frame.BuildLegend().did == [
        (0.5, 0.7, 0.9, 0.9), ("SetBorderSize", 0), ("SetFillStyle", 0),
        ("AddEntry", "one"), ("AddEntry", "two"),
    ]  # fmt: skip
    assert asked == [("root.class", "TLegend")]
