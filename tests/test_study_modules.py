"""The modules a ``RooMCStudy`` carries, and what its pulls are against.

The numbers are ROOT 6.40.04's, of studies of the same model from the same seed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pyroofit import mcstudydata
from pyroofit.cmdargs import commands, make
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.mcmodules import (
    RooAbsMCStudyModule,
    RooChi2MCSModule,
    RooDLLSignificanceMCSModule,
    RooRandomizeParamMCSModule,
)
from pyroofit.mcstudy import RooMCStudy
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooGaussian, RooPolynomial
from pyroofit.rng import generator
from pyroofit.variables import RooRealVar

#: How closely a fitted value is reached: MIGRAD stops this near the minimum.
FIT_REL = 1e-5


@pytest.fixture
def made() -> Any:
    generator().SetSeed(4357)
    x = RooRealVar("x", "x", -5, 5)
    x.setBins(40)
    mean = RooRealVar("mean", "mean", 0, -2, 2)
    sigma = RooRealVar("sigma", "sigma", 1, 0.5, 2)
    n = RooRealVar("n", "n", 200, 0, 1000)
    b = RooRealVar("b", "b", 50, 0, 1000)
    gauss = RooGaussian("gauss", "gauss", x, mean, sigma)
    flat = RooPolynomial("flat", "", x)
    total = RooAddPdf("m", "m", RooArgList(gauss, flat), RooArgList(n, b))
    return SimpleNamespace(
        x=x, mean=mean, sigma=sigma, n=n, b=b, gauss=gauss, flat=flat, total=total
    )


def _row(study: Any, index: int = 0) -> dict[str, float]:
    data = study.fitParDataSet()
    return {name: float(data.column(name)[index]) for name in data.columns()}


def test_a_study_stands_the_modules_columns_between_the_fit_and_its_errors(
    made: Any, capsys: Any
) -> None:
    study = RooMCStudy(
        made.total, made.x, Silence=True, Binned=True, Extended=True,
        FitOptions=[make("PrintEvalErrors", -1)],
    )  # fmt: skip
    study.addModule(RooChi2MCSModule())
    study.addModule(RooDLLSignificanceMCSModule(made.n, 0))
    study.generateAndFit(1)
    row = _row(study)
    assert list(row) == [
        "b", "mean", "n", "sigma", "NLL", "ngen", "chi2", "ndof", "chi2red", "prob",
        "nll_nullhypo_n", "dll_nullhypo_n", "significance_nullhypo_n",
        "berr", "meanerr", "nerr", "npull", "sigmaerr",
    ]  # fmt: skip
    assert row["ngen"] == 249 and row["ndof"] == 35
    assert np.isnan(row["chi2"])  # an empty bin has no error to divide by
    found = [row[f"{name}_nullhypo_n"] for name in ("nll", "dll", "significance")]
    assert found == pytest.approx([-551.5020189, 123.1922291, 15.69663843], rel=FIT_REL)
    assert row["npull"] == pytest.approx(-0.1533715257, rel=1e-4)
    assert made.n.getVal() == 0 and not made.n.isConstant()
    said = capsys.readouterr().out
    assert (
        " origin       : RooFit::Detail::RooNLLVarNew::chi2_m_genData[ func=m weightVar=_weight "
        "_weight_sumW2=_weight_sumW2 expectedEvents=m_expectedEvents _bin_volume=_bin_volume ]\n"
        " message      : chi2 bin 0 has non-positive error; term replaced with NaN\n"
        " server values: func=m=0.330945/1, weightVar=_weight=1, _weight_sumW2=_weight_sumW2=1, "
        "expectedEvents=m_expectedEvents=249.175, _bin_volume=_bin_volume=1\n"
    ) in said
    assert "Fit parameter 'mean' does not have an error." in said


def test_an_unbinned_study_bins_a_sample_for_its_chi_square(made: Any, capsys: Any) -> None:
    made.x.setRange(-2, 2)
    made.x.setBins(4)
    study = RooMCStudy(made.gauss, made.x, Silence=True)
    study.addModule(RooChi2MCSModule())
    study.generateAndFit(1, 300)
    row = _row(study)
    assert row["ndof"] == 1 and row["chi2red"] == row["chi2"] > 0
    assert 0 < row["prob"] < 1
    made.x.setRange(-9, 9)
    sample = made.gauss.generateBinned(RooArgSet(made.x), 100)
    capsys.readouterr()
    assert np.isnan(made.gauss.createChi2(sample, DataError=1).getVal())
    assert "func=gauss_over_gauss_Int[x] weightVar=_weight" in capsys.readouterr().out


def test_parameters_are_drawn_before_each_sample(made: Any, capsys: Any) -> None:
    made.n.setVal(0)
    study = RooMCStudy(made.total, made.x, Silence=True, Extended=True)
    module = RooRandomizeParamMCSModule()
    module.sampleSumUniform(RooArgSet(made.n, made.b), 100, 400)
    module.sampleGaussian(made.sigma, 1, 0.1)
    module.sampleUniform(made.mean, -1, 1)
    study.addModule(module)
    study.generateAndFit(1)
    row = _row(study)
    assert list(row)[6:10] == ["mean_gen", "sigma_gen", "n_gen", "b_gen"]
    assert 100 <= row["b_gen"] <= 400 and row["n_gen"] == 0
    assert row["bpull"] == pytest.approx((row["b"] - 50) / row["berr"])
    assert (
        "ERROR:Generation -- RooRandomizeParamMCSModule::processBeforeGen: applying uniform "
        f"smearing to generator parameter mean in range [-1,1], chosen value for this sample is "
        f"{row['mean_gen']:.6g}\n"
    ) in capsys.readouterr().out


def test_a_parameter_the_model_lacks_is_not_drawn(made: Any, capsys: Any) -> None:
    other = RooRealVar("no", "", 1)
    module = RooRandomizeParamMCSModule()
    module.sampleUniform(other, -1, 1)
    module.sampleSumGauss(RooArgSet(made.n, made.b, other), 300, 20)
    study = RooMCStudy(made.total, made.x, Silence=True, Extended=True)
    study.addModule(module)
    study.generateAndFit(1)
    row = _row(study)
    assert row["n_gen"] / row["b_gen"] == pytest.approx(4)
    assert "mean_gen" not in row and "no_gen" not in row
    ignored = "variable no is not a parameter of RooMCStudy model and is ignored!"
    said = capsys.readouterr().out
    assert said.count(f"RooRandomizeParamMCSModule::initializeInstance: {ignored}") == 2
    module.sampleSumUniform(RooArgSet(other), 10, 20)
    module.sampleUniform(made.mean, 0, 1)
    assert f"RooRandomizeParamMCSModule::sampleSumUniform: {ignored}" in capsys.readouterr().out
    assert [one.GetName() for one in module.variables()] == ["mean_gen", "n_gen", "b_gen"]


def test_a_null_hypothesis_needs_a_parameter_of_the_fit(made: Any, capsys: Any) -> None:
    study = RooMCStudy(made.gauss, made.x, Silence=True)
    study.addModule(RooDLLSignificanceMCSModule("zz", 0))
    assert study.modules == []
    assert "ERROR: No parameter named zz in RooMCStudy!" in capsys.readouterr().out


def test_a_module_sees_every_sample_and_need_do_nothing(made: Any, capsys: Any) -> None:
    seen: list[Any] = []

    class Watching(RooAbsMCStudyModule):
        def processBetweenGenAndFit(self, sampleNum: int) -> bool:
            seen.append((sampleNum, self.study.last_sample.numEntries()))
            return super().processBetweenGenAndFit(sampleNum)

    study = RooMCStudy(made.gauss, made.x, Silence=True)
    study.addModule(Watching())
    study.generate(2, 30)
    assert seen == [(1, 30), (0, 30)]
    study.addModule(RooChi2MCSModule())
    made.x.setBins(2)
    study.generate(1, 30)  # measured, but no fit's row to stand beside
    assert "RooDataSet::merge(fitParData_gauss) ERROR: datasets have different size" in (
        capsys.readouterr().out
    )
    assert study.module_variables == []


def test_a_pull_is_against_the_parameter_of_the_same_place_if_none_has_the_name(
    made: Any, capsys: Any
) -> None:
    fraction = RooRealVar("f", "", 0.4, 0, 1)
    other = RooAddPdf("m2", "m2", RooArgList(made.gauss, made.flat), RooArgList(fraction))
    study = RooMCStudy(made.total, made.x, FitModel=other, Silence=True)
    study.generateAndFit(1, 50)
    assert (
        "WARNING:Generation -- The fit parameter 'f' is not in the model that was used to "
        "generate toy data. The parameter 'b'=50 was found at the same position in the generator "
        "model. It will be used to compute pulls.\nIf this is not desired, the parameters of the "
        "generator model need to be renamed or reordered.\n"
    ) in capsys.readouterr().out
    row = _row(study)
    assert row["fpull"] == pytest.approx((row["f"] - 50) / row["ferr"])


def test_a_parameter_with_nothing_to_be_compared_to_has_no_pull(made: Any, capsys: Any) -> None:
    study = RooMCStudy(made.gauss, made.x, FitModel=made.total, Silence=True)
    study.generateAndFit(1, 50)
    assert (
        "ERROR:Generation -- Cannot generate pull distribution for the fit parameter 'n'.\nNo "
        "similar parameter was found in the set of parameters that were used to generate toy data."
    ) in capsys.readouterr().out
    assert "npull" not in _row(study)


def test_a_constrained_parameters_pull_is_against_what_each_sample_drew(made: Any) -> None:
    limit = RooGaussian("limit", "", made.mean, 0.0, 0.5)
    from pyroofit.pdfs.prodpdf import RooProdPdf

    model = RooProdPdf("model", "", RooArgList(made.gauss, limit))
    study = RooMCStudy(model, made.x, Silence=True)
    study.generateAndFit(2, 100)
    row = _row(study, 1)
    assert row["mean_gen"] != 0
    assert row["meanpull"] == pytest.approx((row["mean"] - row["mean_gen"]) / row["meanerr"])
    study.gen_values.append({})  # a sample more than there are fits: not kept
    study._data = None
    assert "mean_gen" not in _row(study)


def test_samples_without_events_are_not_fitted(made: Any) -> None:
    study = RooMCStudy(made.gauss, made.x, Silence=True)
    study.addModule(RooDLLSignificanceMCSModule("mean", 0))
    made.mean.setVal(0.5)
    study.generate(2, 0)
    assert study.refit() is None
    study.generateAndFit(1, 0)
    data = study.fitParDataSet()
    assert data.numEntries() == 0 and "mean" in data.columns()


def test_a_fit_no_better_than_the_null_has_a_negative_significance(made: Any) -> None:
    study = RooMCStudy(made.gauss, made.x, Silence=True)
    module = study.addModule(RooDLLSignificanceMCSModule(made.mean, 0.3))
    study.generateAndFit(1, 100)
    study.nll -= 1e6
    module.initializeRun(1)
    with pytest.raises(ValueError, match="outside the default range"):
        module.processAfterFit(True)
    study.nll = study.refit().minNll() + 8
    assert module.processAfterFit(True)
    assert module.finalizeRun()["significance_nullhypo_mean"][0] < 0


def test_a_study_not_run_yet_has_an_empty_dataset(made: Any, capsys: Any) -> None:
    study = RooMCStudy(made.gauss, made.x)
    module = study.addModule(RooRandomizeParamMCSModule())
    module.sampleUniform(made.mean, -1, 1)
    assert module.processAfterFit(False)
    assert module.finalizeRun() == {"mean_gen": []}
    assert study.fitParDataSet().numEntries() == 0
    assert "Fit parameter 'mean' does not have an error." in capsys.readouterr().out


def test_a_pull_is_framed_on_three_either_side_unless_told_otherwise(
    made: Any, monkeypatch: Any
) -> None:
    """``plotPull(param)`` is ROOT's form of plain numbers, ``lo``, ``hi``, ``nbins`` and whether
    to fit; options choose the other form, framed round the pulls themselves."""
    fitted: list[Any] = []

    def kept(study: Any, name: str, args: Any, kwargs: Any, symmetric: bool) -> Any:
        return commands(args, kwargs)

    monkeypatch.setattr(mcstudydata, "plot_column", kept)
    monkeypatch.setattr(mcstudydata, "_fit_gauss", lambda frame, data: fitted.append(frame))
    study = RooMCStudy(made.gauss, made.x, Silence=True)

    def asked(*args: Any, **kwargs: Any) -> list[tuple[Any, ...]]:
        return [tuple(one.args) for one in study.plotPull(made.mean, *args, **kwargs).given]

    assert asked() == [(-3.0, 3.0), (25,), (False,)] and not fitted
    assert asked(-2, 4, 12, True) == [(-2, 4), (12,), (True,)] and len(fitted) == 1
    assert asked(Bins=40) == [(40,)]
