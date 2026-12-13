"""What a morphing function is given: its configuration, and the samples' folders in a file.

Each sample is a ``TFolder``: ``param_card``, a histogram with a bin for each
coupling the sample was made at, labelled by it; ``flags``, the same of the
switches for orders of new physics, if there are any; and the distributions, a
histogram for each observable.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Any

from ...binning import RooBinning
from ...collections import RooArgList
from ...data.datahist import RooDataHist
from ...errors import unsupported_error
from ...hooks import require
from ..histpdf import RooHistFunc
from .formulas import Samples, valid_name

__all__ = ["Config", "example_of", "found_in", "histograms_of", "opened", "parameters_of"]


class Config:
    """``RooLagrangianMorphFunc::Config``: what is to be morphed, and how."""

    def __init__(self) -> None:
        self.observableName = ""
        self.observable: Any = None
        self.fileName = ""
        self.paramCards: Samples = {}
        self.flagValues: Samples = {}
        self.folderNames: Any = []
        self.couplings = RooArgList()
        self.decCouplings = RooArgList()
        self.prodCouplings = RooArgList()
        self.nonInterfering: Any = []
        self.allowNegativeYields = True
        self.normalize = False


@contextmanager
def opened(filename: str) -> Any:
    """``openFile``: the file of that name while it is read, or the current directory for none."""
    if not filename:
        yield require("roofit.current_directory")()
        return
    file = require("root.class", "TFile").Open(filename, "READ")
    if not file:
        raise OSError(f"could not open file '{filename}'!")
    try:
        yield file
    finally:
        file.Close()


def found_in(file: Any, folder: str, name: str, needed: bool = True) -> Any:
    """``loadFromFileResidentFolder``: the object ``name`` of a folder, or ``None`` - and, where
    it is ``needed``, what the folder has instead."""
    held = file.Get(folder)
    if not held:
        print(f"Error: unable to access data from folder '{folder}' from file "
              f"'{file.GetName()}'!", file=sys.stderr)  # fmt: skip
        return None
    found = held.FindObject(name)
    if found:
        return found
    if needed:
        others = "".join(f" {one.GetName()}" for one in held.GetListOfFolders())
        print(f"Error: unable to retrieve object '{name}' from folder '{folder}'. "
              f"contents are:{others}", file=sys.stderr)  # fmt: skip
    return None


def parameters_of(file: Any, folder: str, key: str, needed: bool) -> dict[str, float]:
    """``readValues``: a folder's histogram of values, by the labels of its bins."""
    held = found_in(file, folder, key, needed)
    if held is None:
        return {}
    labels = {i: str(held.GetXaxis().GetBinLabel(i)) for i in range(1, held.GetNbinsX() + 1)}
    return {name: float(held.GetBinContent(i)) for i, name in labels.items() if name}


def histograms_of(name: str, file: Any, samples: Samples, var: Any, varname: str,
                  normalize: bool) -> dict[str, Any]:  # fmt: skip
    """``collectHistograms``: a function of ``var`` for each sample's distribution of it, the
    variable binned as the first is."""
    found: dict[str, Any] = {}
    for sample in sorted(samples):
        hist = found_in(file, sample, varname)
        if hist is None:
            return found
        if normalize:
            hist.Scale(1.0 / hist.Integral())
        if not found:
            count = hist.GetNbinsX()
            edges = [hist.GetBinLowEdge(i) for i in range(1, count + 2)]
            var.setBinning(RooBinning(count, edges))
        held = valid_name(f"dh_{sample}_{name}")
        made = valid_name(f"phys_{sample}_{name}")
        data = RooDataHist(held, held, RooArgList(var), hist)
        found[sample] = RooHistFunc(made, made, var, data)
    return found


def example_of(file: Any, folders: list[str], name: str) -> Any:
    """The first sample's distribution, which has to be a kind this kit morphs."""
    found = found_in(file, folders[0], name)
    if found is None:
        raise ValueError(f"unable to locate object '{name}' in folder '{folders[0]}'!")
    if not found.InheritsFrom("TH1") or found.GetDimension() != 1:
        raise unsupported_error(
            f"RooLagrangianMorphFunc morphs one-dimensional histograms here, and "
            f"'{name}' is a {found.ClassName()}; give the samples' folders a histogram of the "
            "observable."
        )
    return found
