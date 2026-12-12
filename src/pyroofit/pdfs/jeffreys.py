"""``RooJeffreysPrior``: the prior a model has for its own parameters.

Jeffreys' rule makes a prior of the model alone: the square root of the Fisher
information, which no change of parameters changes the meaning of. RooFit works it
out with the Asimov data - the binned expectation of the model itself, whose fit
gives back the parameters it was made with and, in the covariance, the inverse of
the information. So one value of this density costs one fit; that is why ROOT
integrates it by adaptive Gauss-Kronrod when it is of one parameter, and why its
two-parameter form is slow there too.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from ..messages import WARNING, quieted
from ..pdf import RooAbsPdf
from ..real import Context

__all__ = ["RooJeffreysPrior"]

#: How much wider each parameter's range is made on either side, of its own width: a fit to
#: data made at the end of the range has then somewhere to go.
MARGIN = 0.1


class _Copy(NamedTuple):
    """The model copied, with its wider ranges, and the copy's parameters."""

    pdf: Any
    parameters: Any


class RooJeffreysPrior(RooAbsPdf):
    """The square root of the determinant of a model's information about its parameters."""

    def __init__(self, name: Any, title: Any, nominal: Any, paramSet: Any, obsSet: Any) -> None:
        super().__init__(name, title)
        self.nominal = self._proxy("nominal", nominal, shape=True)
        self.observables = self._list_proxy("!obsSet", obsSet)
        self.parameters = self._list_proxy("!paramSet", paramSet)
        # What the model is made of is copied, so only the parameters are what this depends on.
        self._proxies[1].shape = True
        self._kept: _Copy | None = None
        if len(self.parameters) == 1:
            config = self.specialIntegratorConfig(True)
            config.method1D().setLabel("RooAdaptiveGaussKronrodIntegrator1D")

    def _copy_state(self, other: Any) -> None:
        """A copy of this density copies the model anew, as ROOT's cache manager has it."""
        self._kept = None

    def compute(self, ctx: Context) -> Any:
        """One fit of the model to its own expectation for every point asked about."""
        values = np.broadcast_arrays(*(p.compute(ctx) for p in self.parameters))
        found = [self._at([float(v) for v in point])
                 for point in zip(*(v.ravel() for v in values), strict=True)]  # fmt: skip
        return np.reshape(found, values[0].shape) if values[0].ndim else found[0]

    def _at(self, point: list[float]) -> float:
        model = self._model()
        model.parameters.assign(self.parameters)
        for one, value in zip(self.parameters, point, strict=True):
            model.parameters.setRealValue(one.GetName(), value)
        with quieted(WARNING):  # the fits' own progress is nobody's business
            data = model.pdf.generateBinned(self.observables, ExpectedData=True)
            fitted = model.pdf.fitTo(data, Save=True, PrintLevel=-1, Minos=False, SumW2Error=False)
        covariance = np.asarray(fitted.covarianceMatrix().values)
        return math.sqrt(float(np.linalg.det(np.linalg.inv(covariance))))

    def _model(self) -> _Copy:
        """The model's copy, made when it is first wanted."""
        if self._kept is None:
            pdf = self.nominal.cloneTree()
            self._kept = _Copy(pdf, pdf.getParameters(self.observables))
            for one in self._kept.parameters:
                low, high = one.getMin(), one.getMax()
                one.setRange(low - MARGIN * (high - low), high + MARGIN * (high - low))
        return self._kept

