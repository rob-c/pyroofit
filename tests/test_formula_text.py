"""What ``RooFormulaVar`` shows of its formula, as ROOT 6.40.04 prints the same steps."""

from __future__ import annotations

from pyroofit.customizer import RooCustomizer
from pyroofit.functions import RooFormulaVar
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


def shown(one):
    return one.printMetaArgs().split('"')[1]


def test_a_formula_is_shown_with_its_variables_numbered_until_it_is_given_others():
    x, m, z = (RooRealVar(name, name, 1, 0, 2) for name in "xmz")
    f = RooFormulaVar("u", "@0*@0+m", [x, m])
    assert shown(f) == f.expression() == "x[0]*x[0]+x[1]"
    assert shown(f.clone("again")) == "x[0]*x[0]+x[1]"
    assert shown(f.cloneTree()) == "@0*@0+m"
    held = RooWorkspace("w")
    getattr(held, "import")(f)
    assert shown(held.function("u")) == "@0*@0+m"
    custom = RooCustomizer(f, "new")
    custom.replaceArg(x, z)
    made = custom.build()
    assert (shown(made), made.getVal()) == ("@0*@0+m", 2.0)


def test_a_density_of_a_formula_always_numbers_them():
    x = RooRealVar("x", "x", 1, 0, 2)
    assert shown(RooGenericPdf("p", "x*x", [x]).cloneTree()) == "x[0]*x[0]"
