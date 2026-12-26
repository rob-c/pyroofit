"""The evaluator wrapper accepts ROOT's generated-function-code switch."""

from __future__ import annotations


def test_a_wrapped_likelihood_accepts_the_generated_function_code_switch() -> None:
    from pyroofit.data.datahist import RooDataHist
    from pyroofit.pdfs.basic import RooGaussian
    from pyroofit.variables import RooRealVar

    x = RooRealVar("x", "x", 0, 2)
    x.setBins(2)
    data = RooDataHist("d", "d", [x])
    data.set(0, 10.0, 1.0)
    data.set(1, 5.0, 1.0)
    mean, width = RooRealVar("m", "m", 0.8, 0, 2), RooRealVar("s", "s", 0.7)
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    value = nll.getVal()
    assert nll.setUseGeneratedFunctionCode(True) is None
    assert nll.getVal() == value


def test_a_likelihood_can_fill_a_callers_parameter_set_like_roofit() -> None:
    from pyroofit.collections import RooArgSet
    from pyroofit.data.datahist import RooDataHist
    from pyroofit.pdfs.basic import RooGaussian
    from pyroofit.variables import RooRealVar

    x = RooRealVar("x", "x", 0, 2)
    x.setBins(2)
    data = RooDataHist("d", "d", [x])
    data.set(0, 10.0, 1.0)
    data.set(1, 5.0, 1.0)
    mean, width = RooRealVar("m", "m", 0.8, 0, 2), RooRealVar("s", "s", 0.7)
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    held = RooArgSet()
    assert nll.getParameters(None, held) is False
    assert held.names() == ["m", "s"]
    everything = RooArgSet()
    assert nll.getParameters(None, everything, False) is False
    assert everything.names() == ["m", "s"]


def test_the_likelihood_gradient_is_the_central_difference_for_every_parameter() -> None:
    import numpy as np

    from pyroofit.data.datahist import RooDataHist
    from pyroofit.fitting.minimizer import RooMinimizer
    from pyroofit.pdfs.basic import RooGaussian
    from pyroofit.variables import RooRealVar

    x = RooRealVar("x", "x", 0, 2)
    x.setBins(2)
    data = RooDataHist("d", "d", [x])
    data.set(0, 10.0, 1.0)
    data.set(1, 5.0, 1.0)
    mean, width = RooRealVar("m", "m", 0.8, 0, 2), RooRealVar("s", "s", 0.7)
    nll = RooGaussian("g", "g", x, mean, width).createNLL(data)
    out = np.zeros(len(list(nll.getParameters())))
    nll.gradient(out)
    numeric = []
    for par, step in ((mean, 1e-8), (width, 1e-8)):
        original = par.getVal()
        par.setVal(original + step)
        plus = nll.getVal()
        par.setVal(original - step)
        minus = nll.getVal()
        par.setVal(original)
        numeric.append((plus - minus) / (2 * step))
    assert list(out) == numeric
    assert RooMinimizer.Config().useGradient is True
