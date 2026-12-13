"""HS3 documents against ROOT's: read, written again, and refused in its words.

``reference/hs3.json`` is of ROOT 6.40.04: the documents it writes of three workspaces - of many
classes (``hs3classes.C``), of a HistFactory model (``hs3histfactory.C``), and of one channel with
a formula written by hand - and, for each document given to ``hs3cases.C``, the one it writes of
the workspace it read it into, or the words it refuses it with.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from pyformula import functions

from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.datahist import RooDataHist
from pyroofit.hs3 import RooJSONFactoryWSTool
from pyroofit.pdfs.histpdf import RooHistFunc
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.workspace import RooWorkspace

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hs3.json").read_text())
#: The one refusal in the words of the JSON library ROOT has, and Python has not.
PARSERS_OWN = {"not json"}
CASES = [case for case in REFERENCE["cases"] if case["name"] not in PARSERS_OWN]


@pytest.fixture(autouse=True)
def _constants_of_a_host(monkeypatch):
    """``PI`` and ``EULER`` are read as ROOT's spellings of them, which its host has to know."""
    for name, value in (("TMath::Pi", np.pi), ("TMath::E", np.e)):
        known = functions.Function(0, 0, lambda value=value: value)
        monkeypatch.setitem(functions.FUNCTIONS, name, known)


def _unversioned(document):
    """The document but for what wrote it, which a host of the engine says."""
    return {key: value for key, value in document.items() if key != "metadata"}


def _read(text):
    workspace = RooWorkspace("w", "w")
    RooJSONFactoryWSTool(workspace).importJSONfromString(text)
    return workspace


def _written(workspace):
    return json.loads(RooJSONFactoryWSTool(workspace).exportJSONtoString())


@pytest.mark.parametrize("name", ["classes", "histfactory"])
def test_a_document_of_roots_read_and_written_again_is_the_same_document(name):
    document = REFERENCE["documents"][name]
    assert _unversioned(_written(_read(json.dumps(document)))) == _unversioned(document)


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_a_document_is_read_as_root_reads_it_or_refused_in_its_words(case):
    if "threw" in case:
        with pytest.raises(Exception) as refused:
            _written(_read(case["given"]))
        anonymous = re.compile(r"The importer .* emitted")
        said, words = (anonymous.sub("", one) for one in (str(refused.value), case["threw"]))
        assert said.rstrip("\n") == words or (len(case["threw"]) >= 400 and said.startswith(words))
    else:
        assert _unversioned(_written(_read(case["given"]))) == _unversioned(case["document"])


def test_what_is_not_json_is_refused_in_a_sentence():
    with pytest.raises(RuntimeError, match="the text is not a JSON document: "):
        _read("{")


def test_a_channel_of_formulas_written_by_hand_is_written_in_its_parts():
    """What a formula says a sample is scaled by is found in it: a factor, a normalisation
    systematic, and the rest as a function of its own."""
    w = RooWorkspace("w", "w")
    for one in ("obs[0,2]", "mu[1,0,5]", "alpha_l[0,-5,5]",
                "Gaussian::alpha_lConstraint(alpha_l,nom_alpha_l[0,-10,10],1)"):  # fmt: skip
        w.factory(one)
    w.var("obs").setBins(2)
    w.var("nom_alpha_l").setConstant()
    data = RooDataHist("dh", "dh", [w.var("obs")])
    data.set(0, 3.0, -1)
    data.set(1, 4.0, -1)
    w.Import(RooHistFunc("hh", "hh", [w.var("obs")], data), RooCmdArg("Silence"))
    w.factory("expr::hand('mu*(1+0.1*alpha_l)*(1+mu*mu)',mu,alpha_l)")
    w.factory("prod::ch_sig_shapes(hh)")
    w.factory("prod::ch_sig_scaleFactors(hand)")
    total = RooRealSumPdf("ch_model", "ch", [w.function("ch_sig_shapes")],
                          [w.function("ch_sig_scaleFactors")], True)  # fmt: skip
    channel = RooProdPdf("ch", "ch", [w.pdf("alpha_lConstraint")],
                         RooCmdArg("Conditional", [total], [w.var("obs")]))  # fmt: skip
    w.Import(channel, RooCmdArg("Silence"), RooCmdArg("RecycleConflictNodes"))
    assert _unversioned(_written(w)) == _unversioned(REFERENCE["documents"]["by hand"])
