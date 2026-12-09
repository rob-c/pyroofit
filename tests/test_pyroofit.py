"""Standalone tests for pyroofit, pyroofit.roostats, and pyroofit.histfactory."""

from __future__ import annotations

import pytest

from pyroofit.cmdargs import make as cmd
from pyroofit.collections import RooArgSet
from pyroofit.histfactory.channel import Channel
from pyroofit.histfactory.measurement import Measurement
from pyroofit.histfactory.model import Sample
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.roostats.combined import ProfileLikelihoodCalculator
from pyroofit.roostats.modelconfig import ModelConfig
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def test_unbinned_gaussian_generate_and_fit() -> None:
    x = RooRealVar("x", "x", -5.0, 5.0)
    mean = RooRealVar("mean", "mean", 0.4, -3.0, 3.0)
    sigma = RooRealVar("sigma", "sigma", 1.1, 0.2, 3.0)
    gauss = RooGaussian("gauss", "gauss", x, mean, sigma)

    data = gauss.generate(RooArgSet(x), 800)
    mean.setVal(0.0)
    sigma.setVal(1.5)
    result = gauss.fitTo(data, cmd("Save", True), cmd("PrintLevel", -1))
    assert result is not None
    assert result.status() == 0
    assert mean.getVal() == pytest.approx(0.4, abs=0.2)
    assert sigma.getVal() == pytest.approx(1.1, abs=0.2)


def test_workspace_factory_and_profile_likelihood_interval() -> None:
    ws = RooWorkspace("w")
    ws.factory("Gaussian::model(x[-5,5], mu[0,-3,3], sigma[1.0])")
    x = ws.var("x")
    mu = ws.var("mu")
    model = ws.pdf("model")
    data = model.generate(RooArgSet(x), 200)

    mc = ModelConfig("mc", ws)
    mc.SetPdf(model)
    mc.SetParametersOfInterest(RooArgSet(mu))
    mc.SetObservables(RooArgSet(x))

    calc = ProfileLikelihoodCalculator(data, mc)
    calc.SetConfidenceLevel(0.683)
    interval = calc.GetInterval()
    assert interval.LowerLimit(mu) < mu.getVal() < interval.UpperLimit(mu)


def test_histfactory_measurement_building() -> None:
    meas = Measurement("meas", "meas")
    meas.SetPOI("mu")
    chan = Channel("sr")
    sig = Sample("sig")
    sig.AddNormFactor("mu", 1.0, 0.0, 5.0)
    chan.AddSample(sig)
    meas.AddChannel(chan)
    assert meas.GetName() == "meas"
    assert len(meas.GetChannels()) == 1
