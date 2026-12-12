"""``RooFitResult`` as ROOT writes it: the parameters before and after, and the matrices."""

from __future__ import annotations

from typing import Any

import numpy as np

from .records import collection, named, record
from .stream import Streamed
from .wnodes import Nodes


def fit_result(nodes: Nodes, value: Any) -> Streamed:
    """The lists own their parameters, each a snapshot of the fit's."""
    made = record("RooFitResult")
    named(made, value.GetName(), value.GetTitle())
    made.m.update(
        _status=value.status(), _covQual=value.covQual(), _numBadNLL=value.numInvalidNLL(),
        _minNLL=value.minNll(), _edm=value.edm(),
        _constPars=_parameters(nodes, value.constPars()),
        _initPars=_parameters(nodes, value.floatParsInit()),
        _finalPars=_parameters(nodes, value.floatParsFinal()),
        _statusHistory=list(value._history),
    )
    if len(value._cov):
        made.m["_VM"] = _symmetric(value._cov)
        made.m["_CM"] = _symmetric(value.correlations())
        globals_ = record("TVectorT<double>")
        globals_.m.update(fNrows=len(value._cov), fElements=value.global_correlations().tolist())
        made.m["_GC"] = globals_
    return made


def _parameters(nodes: Nodes, parameters: Any) -> Streamed:
    """Copies of the parameters: each marked as one, as a fit's snapshots of them are."""
    copies = [one.clone(one.GetName()) for one in parameters]
    for one in copies:
        one.setAttribute("SnapShot_ExtRefClone")
    return collection("RooArgList", [nodes.node(one) for one in copies], owned=bool(copies))


def _symmetric(values: Any) -> Streamed:
    """``TMatrixTSym``: its shape, and its upper triangle row by row."""
    size = len(values)
    made = record("TMatrixTSym<double>")
    base = record("TMatrixTBase<double>")
    base.m.update(fNrows=size, fNcols=size, fNelems=size * size,
                  fTol=float(np.finfo(np.float64).eps))
    made.m["TMatrixTBase<double>"] = base
    made.m["rows"] = [list(map(float, row[at:])) for at, row in enumerate(values)]
    return made
