"""A likelihood told not to be extended, of a density whose yields nothing else determines."""

from __future__ import annotations

from typing import Any

from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList
from pyroofit.data.dataset import RooDataSet
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooUniform
from pyroofit.variables import RooRealVar


def test_yields_fitted_without_the_extended_term_are_called_nonsense(capsys: Any) -> None:
    x = RooRealVar("x", "x", 0.5, 0, 1)
    flat = [RooUniform(name, "", [x]) for name in "ab"]
    yields = [RooRealVar(f"n{i}", "", 10, 0, 100) for i in range(2)]
    data = RooDataSet("d", "d", [x])
    data.add([x])
    summed = RooAddPdf("s", "s", RooArgList(*flat), RooArgList(*yields))
    for pdf, asked, said in ((summed, False, True), (summed, True, False), (flat[0], False, False)):
        capsys.readouterr()
        pdf.createNLL(data, RooCmdArg("Extended", asked))
        assert ("[#0] ERROR:InputArguments -- You used the Extended(false) option on a pdf where "
                "the fit MUST be extended! The parameters are not well defined and you're getting "
                "nonsensical results.\n" in capsys.readouterr().out) is said  # fmt: skip
