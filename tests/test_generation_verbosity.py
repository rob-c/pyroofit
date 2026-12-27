"""The generation context description walks the parts of a sum, not its tuples."""

from __future__ import annotations

from pyroofit.collections import RooArgList
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooGaussian, RooUniform
from pyroofit.variables import RooRealVar


def test_a_sum_contexts_description_walks_its_component_contexts() -> None:
    from pyroofit.generation.contexts import Asked, SumContext
    from pyroofit.generation.verbosity import _description

    x, y = RooRealVar("x", "x", 0, 1), RooRealVar("y", "y", 0, 1)
    peak = RooGaussian("peak", "peak", x, 0.5, 0.1)
    flat = RooUniform("flat", "flat", [y])
    fraction = RooRealVar("f", "f", 0.5, 0, 1)
    model = RooAddPdf("model", "model", RooArgList(peak, flat), fraction)
    context = SumContext(model, Asked(["x"]))
    text = _description(context, "")
    assert text.count("--- RooGenContext ---") == 1
    assert "Use PDF generator for (x)" in text
    assert "--- RooAddGenContext ---" in text
