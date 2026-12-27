"""``RooRealProxy`` and the C++ virtuals a hand-written model overrides."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyroofit.arg import RooRealProxy
from pyroofit.collections import RooArgSet
from pyroofit.pdf import RooAbsPdf
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar


class LegacyGaussian(RooAbsPdf):
    """A model written as ROOT's C++ interface has it: proxies and the C++ virtuals."""

    def __init__(
        self, name: str, title: str, x: RooRealVar, mean: RooRealVar, sigma: RooRealVar
    ) -> None:
        super().__init__(name, title)
        self.x = RooRealProxy("x", "Observable", self, x)
        self.mean = RooRealProxy("mean", "Mean", self, mean)
        self.sigma = RooRealProxy("sigma", "Width", self, sigma)

    def evaluate(self) -> Any:
        arg = self.x - self.mean
        sig = self.sigma
        return np.exp(-0.5 * arg * arg / (sig * sig))

    def getAnalyticalIntegral(self, all_vars: Any, anal_vars: Any, range_name: Any) -> int:
        if self.matchArgs(all_vars, anal_vars, self.x):
            return 1
        if self.matchArgs(all_vars, anal_vars, self.mean):
            return 2
        return 0

    def analyticalIntegral(self, code: int, range_name: Any = None) -> float:
        sigma = float(self.sigma)
        result_scale = math.sqrt(2.0 * math.pi) * sigma
        xscale = math.sqrt(2.0) * sigma
        if code == 1:
            high = (self.x.max(range_name) - float(self.mean)) / xscale
            low = (self.x.min(range_name) - float(self.mean)) / xscale
        else:
            high = (self.mean.max(range_name) - float(self.x)) / xscale
            low = (self.mean.min(range_name) - float(self.x)) / xscale
        return result_scale * 0.5 * (math.erf(high) - math.erf(low))

    def getGenerator(self, direct_vars: Any, generate_vars: Any, static_init_ok: bool) -> int:
        if self.matchArgs(direct_vars, generate_vars, self.x):
            return 1
        if self.matchArgs(direct_vars, generate_vars, self.mean):
            return 2
        return 0

    def generateEvent(self, code: int) -> None:
        rnd = generator()
        if code == 1:
            while True:
                value = rnd.Gaus(float(self.mean), float(self.sigma))
                if float(self.x.min()) < value < float(self.x.max()):
                    self.x = value
                    break
        elif code == 2:
            while True:
                value = rnd.Gaus(float(self.x), float(self.sigma))
                if float(self.mean.min()) < value < float(self.mean.max()):
                    self.mean = value
                    break
        else:
            raise RuntimeError("unknown generator code")


def make_gaussian() -> tuple[LegacyGaussian, RooRealVar, RooRealVar, RooRealVar]:
    x = RooRealVar("x", "x", 0.0, -10.0, 10.0)
    mean = RooRealVar("mean", "mean", 1.0, -10.0, 10.0)
    sigma = RooRealVar("sigma", "sigma", 1.0, 0.1, 10.0)
    return LegacyGaussian("gauss", "gaussian", x, mean, sigma), x, mean, sigma


def test_a_real_proxy_is_its_argument_and_assigns_through_to_it() -> None:
    owner = RooAbsPdf("owner", "owner")
    x = RooRealVar("x", "x", 2.0, 0.0, 10.0)
    proxy = RooRealProxy("x", "Observable", owner, x)
    assert owner.servers() == [x]
    assert (float(proxy), int(proxy), bool(proxy)) == (2.0, 2, True)
    assert (proxy + 1.0, 1.0 + proxy, proxy - 1.0, 1.0 - proxy) == (3.0, 3.0, 1.0, -1.0)
    assert (proxy * 2.0, 2.0 * proxy, proxy / 2.0, 2.0 / proxy) == (4.0, 4.0, 1.0, 1.0)
    assert (proxy**2, 2.0**proxy, -proxy, +proxy) == (4.0, 4.0, -2.0, 2.0)
    assert (proxy.min(), proxy.max()) == (0.0, 10.0)
    assert proxy == 2.0 and proxy < 3.0 and proxy <= 2.0 and proxy > 1.0 and proxy >= 2.0
    owner.x = proxy
    owner.x = 4.0
    assert x.getVal() == 4.0
    owner.x = 20.0
    assert x.getVal() == 10.0
    assert proxy.GetName() == "x" and proxy.GetTitle() == "Observable"
    assert proxy.GetValueServer() and not proxy.GetShapeServer()
    assert proxy.arg() is x and proxy.absArg() is x
    assert repr(proxy) == "<RooRealProxy x=x>"


def test_a_proxy_without_an_argument_attaches_one_with_set_arg() -> None:
    owner = RooAbsPdf("owner", "owner")
    x = RooRealVar("x", "x", 2.0, 0.0, 10.0)
    empty = RooRealProxy()
    assert empty.GetName() == ""
    with pytest.raises(AttributeError, match="has no argument"):
        empty.getVal()
    proxy = RooRealProxy("x", "Observable", owner)
    assert owner.servers() == []
    proxy.setArg(x)
    assert proxy.arg() is x and owner.servers() == [x]
    shaped = RooRealProxy("x", "Observable", owner, x, False, True)
    assert not shaped.GetValueServer() and shaped.GetShapeServer()
    copy = RooRealProxy("x", owner, proxy)
    assert copy.arg() is x and len(owner.servers()) == 1
    other = RooRealVar("y", "y", 3.0, 0.0, 10.0)
    copy.setArg(other)
    assert copy.arg() is other and owner.servers() == [x, other]


def test_match_args_adds_every_named_argument_to_the_analytic_set() -> None:
    pdf, x, mean, sigma = make_gaussian()
    all_vars = RooArgSet(x, mean, sigma)
    anal_vars = RooArgSet()
    assert pdf.matchArgs(all_vars, anal_vars, mean, sigma)
    assert [one.GetName() for one in anal_vars] == ["mean", "sigma"]
    missing = RooArgSet()
    assert not pdf.matchArgs(RooArgSet(x), missing, mean)
    assert missing.size() == 0
    twice = RooArgSet()
    assert not pdf.matchArgs(all_vars, twice, x, x)
    assert twice.size() == 0


def test_a_hand_written_model_evaluates_integrated_and_generates() -> None:
    pdf, x, mean, sigma = make_gaussian()
    assert float(pdf.compute({})) == pytest.approx(math.exp(-0.5), rel=1e-15)
    xs = np.array([-1.0, 0.0, 2.0])
    values = pdf.compute({"x": xs, "mean": 1.0, "sigma": 2.0})
    expected = np.exp(-0.5 * ((xs - 1.0) / 2.0) ** 2)
    assert np.allclose(values, expected, rtol=1e-15)
    means = np.array([-2.0, 0.0, 3.0])
    integrated = pdf.integrate(frozenset({"x"}), {"mean": means}, None)
    scale = math.sqrt(2.0 * math.pi) * float(sigma)
    xscale = math.sqrt(2.0) * float(sigma)
    expected_int = [
        scale * 0.5 * (math.erf((x.max() - m) / xscale) - math.erf((x.min() - m) / xscale))
        for m in means
    ]
    assert np.allclose(integrated, expected_int, rtol=1e-13)
    stale = np.array([[0.0], [5.0], [-5.0], [1.0]])
    integrated_with_x = pdf.integrate(frozenset({"x"}), {"x": stale, "mean": means}, None)
    assert integrated_with_x.shape == means.shape
    assert np.allclose(integrated_with_x, expected_int, rtol=1e-13)
    # ROOT 6.40.04's RooGaussian gives this for a Gaussian over both x and mean in [-10, 10].
    assert pdf.getNorm(RooArgSet(x, mean)) == pytest.approx(48.132565559493841, rel=1e-12)
    generator().SetSeed(1337)
    data = pdf.generate(RooArgSet(x, mean), 4)
    assert data.numEntries() == 4
    assert np.all((data.column("x") > -10.0) & (data.column("x") < 10.0))
    assert np.all((data.column("mean") > -10.0) & (data.column("mean") < 10.0))
    only_mean = pdf.generate(RooArgSet(mean), 3)
    assert only_mean.numEntries() == 3


def test_named_category_and_template_proxies_stand_for_their_argument() -> None:
    from pyroofit.arg import RooCategoryProxy, RooTemplateProxy
    from pyroofit.categories import RooCategory

    owner = RooAbsPdf("owner", "owner")
    cat = RooCategory("cat", "cat")
    cat.defineType("A", 1)
    cat.defineType("B", 2)
    holder = RooCategoryProxy("cat", "Stores categories", owner, cat)
    owner.cat = holder
    assert owner.servers() == [cat]
    owner.cat = 2
    assert (holder == 2, holder.label()) == (True, "B")
    owner.cat = "A"
    assert (holder == 1, holder.label()) == (True, "A")
    assert RooTemplateProxy[int] is RooTemplateProxy
    assert RooCategoryProxy[int] is RooCategoryProxy
