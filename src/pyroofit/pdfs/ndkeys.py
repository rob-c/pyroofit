"""``RooNDKeysPdf``: a smooth density of several observables, one Gaussian kernel per event.

``RooNDKeysPdf("k", "k", RooArgList(x, y), data, "am")`` is Cranmer's kernel estimate with
ROOT's refinements: the kernels lie along the axes the events are uncorrelated on, are cut off
``nSigma`` widths away, and with ``"m"`` the events near a boundary are mirrored beyond it.
``"a"`` adapts each event's widths to how thin the density is there - a number before it is
how many times over. ``rho`` scales the widths: one number, one for each observable, or
variables, whose widths are worked out again when they change.

Its value is the sum of the kernels, not their mean: the integral, which it knows in closed
form over all its observables in their full ranges, is the weight of the events.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import numpy as np

from ..collections import as_list
from ..hooks import require
from ..messages import WARNING, log
from ..pdf import RooAbsPdf
from ..real import Context
from .ndkernels import Box, Kernels, Shape

__all__ = ["RooNDKeysPdf"]

#: What ``evaluate`` returns at least, so that a logarithm of it can be taken.
LEAST = 1e-20
#: The arguments after the data and their defaults, in ROOT's order.
ARGUMENTS = {"options": "ma", "rho": 1.0, "nSigma": 3.0, "rotate": True, "sortInput": True}


def _is_data(one: Any) -> bool:
    return hasattr(one, "numEntries") or hasattr(one, "GetBinContent")


def _split(args: tuple[Any, ...]) -> tuple[list[Any], Any, list[Any]]:
    """The observables - a list of them, or one or two on their own - the data, and the rest."""
    where = next((i for i, one in enumerate(args) if _is_data(one)), None)
    if where is None:
        raise TypeError("RooNDKeysPdf needs a dataset or a histogram to estimate a density from.")
    variables = [one for given in args[:where] for one in as_list(given)]
    if not variables:
        raise ValueError(
            "RooNDKeysPdf needs at least one observable to estimate a density in; "
            "it was given none."
        )
    return variables, args[where], list(args[where + 1 :])


def _mirrored(pdf: Any, mirror: int) -> str:
    """The options of the form that names a ``Mirror``: ``RooKeysPdf``'s."""
    if mirror not in (pdf.NoMirror, pdf.MirrorBoth):
        log(pdf, WARNING, "InputArguments", "RooNDKeysPdf::RooNDKeysPdf() : Warning : asymmetric "
            "mirror(s) no longer supported.")  # fmt: skip
    return "a" if mirror == pdf.NoMirror else "m"


def _named(pdf: Any, alone: bool, rest: list[Any], named: dict[str, Any]) -> dict[str, Any]:
    """The arguments after the data by name, whichever of ROOT's forms they are in: an
    observable ``alone`` rather than in a list is followed by a ``Mirror``, or by none."""
    given = dict(ARGUMENTS)
    if alone and not (rest and _is_text(rest[0])):
        rest[:1] = [_mirrored(pdf, int(rest[0]) if rest else pdf.NoMirror)]
    order = list(ARGUMENTS)
    if rest and not _is_text(rest[0]):  # the widths of each observable come before the options
        order[:2] = "rho", "options"
    given.update(zip(order, rest, strict=False))
    given.update(named)
    return given


def _is_text(one: Any) -> bool:
    return isinstance(one, str) or type(one).__name__ == "TString"


def _events(variables: list[Any], data: Any) -> tuple[Any, Any]:
    """The events' coordinates and weights."""
    if hasattr(data, "numEntries"):
        columns = [np.asarray(data.column(one.GetName()), dtype=np.float64) for one in variables]
        return np.column_stack(columns), np.asarray(data.weights(), dtype=np.float64)
    return _bins(variables, data)


def _bins(variables: list[Any], data: Any) -> tuple[Any, Any]:
    """A histogram's bins as events: their centres, weighted by what they hold."""
    axes = [getattr(data, f"Get{name}axis")() for name in "XYZ"[: len(variables)]]
    bins = [range(1, axis.GetNbins() + 1) for axis in axes]
    cells = np.stack(np.meshgrid(*bins, indexing="ij"), axis=-1).reshape(-1, len(axes))
    centres = [[axis.GetBinCenter(i) for i in some] for axis, some in zip(axes, bins, strict=True)]
    points = np.stack(np.meshgrid(*centres, indexing="ij"), axis=-1).reshape(-1, len(axes))
    weights = [data.GetBinContent(*(int(i) for i in cell)) for cell in cells]
    for one, value in zip(variables, points[-1], strict=True):
        one.setVal(float(value))  # where ROOT, filling a dataset by them, leaves them
    return points, np.asarray(weights, dtype=np.float64)


class RooNDKeysPdf(RooAbsPdf):
    """The kernel estimate of several observables' joint density from a dataset or histogram."""

    NoMirror, MirrorLeft, MirrorRight, MirrorBoth = 0, 1, 2, 3
    MirrorAsymLeft, MirrorAsymLeftRight, MirrorAsymRight = 4, 5, 6
    MirrorLeftAsymRight, MirrorAsymBoth = 7, 8

    def __init__(self, name: Any, title: Any, *args: Any, **named: Any) -> None:
        super().__init__(name, title)
        variables, data, rest = _split(args)
        self._vars = self._list_proxy("varList", variables)
        alone = hasattr(args[0], "getVal") and _is_data(args[1])
        given = _named(self, alone, rest, named)
        self._options = str(given["options"]).lower()
        self._rho, varying = self._rho_given(given["rho"])
        self._rhos = self._list_proxy("rhoList", varying)
        self._kernels = self._loaded(data, given)
        self._box = Box([], [], [])
        self._shape = self._shaped(None)

    def _rho_given(self, rho: Any) -> tuple[list[float], list[Any]]:
        """One width factor per observable - the same number, numbers, or the values of
        variables - and those variables."""
        if isinstance(rho, (int, float)):
            return [float(rho)] * len(self._vars), []
        each = list(as_list(rho)) if hasattr(rho, "getSize") else list(rho)
        if len(each) != len(self._vars):
            raise ValueError(
                "ERROR:  RooNDKeysPdf::RooNDKeysPdf() : The vector-size of rho is different from "
                "that of varList.Unable to create the PDF."
            )
        if any(hasattr(one, "getVal") for one in each):
            return [float(one.getVal()) for one in each], each
        return [float(one) for one in each], []

    def _loaded(self, data: Any, given: dict[str, Any]) -> Kernels:
        points, weights = _events(list(self._vars), data)
        if not len(points):
            raise ValueError(
                "RooNDKeysPdf::initialize() : The input data set is empty. "
                "Unable to begin generating the PDF."
            )
        if given["nSigma"] < 2.0:
            log(self, WARNING, "InputArguments", "RooNDKeysPdf::setOptions() : Warning : "
                f"nSigma = {given['nSigma']:g} < 2.0. Calculated normalization could be too "
                "large.")  # fmt: skip
        low = np.asarray([one.getMin() for one in self._vars], dtype=np.float64)
        high = np.asarray([one.getMax() for one in self._vars], dtype=np.float64)
        made = Kernels(points, weights, low, high, float(given["nSigma"]),
                       bool(given["rotate"]), bool(given["sortInput"]))  # fmt: skip
        if "m" in self._options:
            made.mirror()
        return made

    def _shaped(self, used: Any) -> Shape:
        """The widths for the factors there are now, adapted as often as the options say."""
        times = re.match(r"\s*([+-]?\d+)", self._options)
        rounds = int(times[1]) if times else 1
        return self._kernels.shape(self._rho, rounds if "a" in self._options else 0, used)

    def _follow(self, ctx: Context) -> None:
        """Work the widths out again if the variables that scale them have changed."""
        now = [float(np.ravel(one.compute(ctx))[0]) for one in self._rhos]
        if now and now != self._rho:
            self._rho = now
            self._shape = self._shaped(self._shape.used)

    def getWeights(self, k: int) -> Any:
        """Each event's coordinates, and its width along axis ``k`` after them."""
        kernels = self._kernels
        made = require("root.class", "TMatrixD")(kernels.events, kernels.dimension + 1)
        for i in range(kernels.events):
            for j, value in enumerate((*kernels.points[i], self._shape.widths[i, k])):
                made[i][j] = float(value)
        return made

    # -- its value and its integral ---------------------------------------------

    def compute(self, ctx: Context) -> Any:
        self._follow(ctx)
        columns = [np.asarray(one.compute(ctx), dtype=np.float64) for one in self._vars]
        shape = np.broadcast(*columns).shape
        at = np.column_stack([np.broadcast_to(one, shape).ravel() for one in columns])
        sums = self._kernels.sums(at, self._shape)
        found = np.where(sums >= LEAST, sums, LEAST).reshape(shape)
        return found if shape else float(found)

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        """All of the observables together, over their whole ranges, or none."""
        mine = frozenset(one.GetName() for one in self._vars)
        plain = all(one.isFundamental() for one in self._vars)
        return mine if rng is None and plain and mine <= names else frozenset()

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        low = [float(one.getMin()) for one in self._vars]
        high = [float(one.getMax()) for one in self._vars]
        box = Box(low, high, self._rho)
        if box != self._box:
            self._box = box
            self._shape = replace(self._shape, used=self._kernels.around(box))
            mirrored = "m" in self._options
            self._weight = self._kernels.weight_in(box, self._shape.widths, mirrored)
        return self._weight

    def __repr__(self) -> str:
        return (
            f"<RooNDKeysPdf {self.GetName()!r} in {len(self._vars)} dimension(s) "
            f"from {self._kernels.events} event(s)>"
        )
