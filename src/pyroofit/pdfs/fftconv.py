"""``RooFFTConvPdf``: two densities convolved numerically, by FFT, over one observable.

``RooFFTConvPdf("lxg", "landau (X) gauss", t, landau, gauss)`` is the
density of the sum of a Landau and a Gaussian variable. RooFit samples both
on the observable's "cache" binning, convolves the samples by FFT - so the
observable is taken to be cyclic, and a buffer either side keeps the ends
apart - and keeps the result as a histogram, interpolated to second order
by default (:mod:`.fftcache`). A cache is made for each set of observables
the density is asked to be normalised over, the first time it is asked -
and by each copy RooFit makes of the density to fit, plot or generate
with, each announcing itself (:mod:`..copies`); the numbers are the same
for every copy.

With a function of the observable - ``RooFFTConvPdf(name, title, psif,
psi, pdf1, pdf2)``, ``psif = acos(cpsi)`` - the convolution is over ``psi``
and the density is read at ``psif``: a density of ``cpsi``, normalised
numerically since the histogram's sum is not its integral over ``cpsi``.

Its events are the sum of an event of each density when both draw their
own - the convolution variable's range opened for them, the sum kept only
inside it - and are sampled numerically otherwise.
"""

from __future__ import annotations

from typing import Any

from ..binning import RooUniformBinning
from ..collections import as_list
from ..messages import ERROR, INFO, log
from ..pdf import RooAbsPdf
from .cached import Caches, RooAbsCachedPdf
from .fftcache import EXTEND, FLAT, MIRROR, FFTCache

__all__ = ["RooFFTConvPdf"]

#: The most FFT bins RooFit aims for: with the default buffer, 930 bins make 1024.
FFT_BINS = 1024


def _kept(obs: Any, cached: set[str]) -> bool:
    """Whether a cache keeps an observable of its set: a category, or one asked to be cached."""
    return hasattr(obs, "lookupIndex") or obs.GetName() in cached


def _add(found: list[Any], obs: Any) -> None:
    """``RooArgSet::add(obs, silent)``: the observable, unless one of its name is there."""
    if all(obs.GetName() != seen.GetName() for seen in found):
        found.append(obs)


class RooFFTConvPdf(RooAbsCachedPdf):
    """The convolution of two densities of one observable, computed by FFT."""

    joined = "CONV"
    #: ``RooFFTConvPdf::BufStrat``: how the buffers either side of the range are filled.
    Extend, Mirror, Flat = EXTEND, MIRROR, FLAT

    def __init__(self, name: Any, title: Any, *args: Any) -> None:
        super().__init__(name, title)
        form = 0 if isinstance(args[1], RooAbsPdf) else 1
        xprime = args[0] if form else None
        convVar, pdf1, pdf2 = args[form : form + 3]
        self._order = int(args[form + 3]) if len(args) > form + 3 else 2
        self.x = self._proxy("!x", convVar)
        self.xprime = self._proxy("!xprime", xprime) if xprime is not None else None
        self.pdf1 = self._proxy("!pdf1", pdf1)
        self.pdf2 = self._proxy("!pdf2", pdf2)
        self._fraction = 0.1
        self._strategy = EXTEND
        self._shift2 = (convVar.getMax("cache") + convVar.getMin("cache")) / 2
        self._cache_obs: list[Any] = []
        self._prepare_binning()
        self._caches = Caches(self, [], "original")

    def _prepare_binning(self) -> None:
        """``prepareFFTBinning``: give the observable a "cache" binning of 930 bins if none."""
        x = self.x
        if x.hasBinning("cache"):
            return
        binning = x.getBinning()
        optimal = int(FFT_BINS / (1.0 + self._fraction))
        if binning.numBins() < optimal and binning.isUniform():
            log(self, INFO, "Caching", f"Changing internal binning of variable '{x.GetName()}' "
                f"in FFT '{self.GetName()}' from {binning.numBins()} to {optimal} to improve the "
                "precision of the numerical FFT. This can be done manually by setting an "
                "additional binning named 'cache'.")  # fmt: skip
            x.setBinning(
                RooUniformBinning(binning.lowBound(), binning.highBound(), optimal), "cache"
            )
        else:
            log(self, ERROR, "Caching", f"The internal binning of variable {x.GetName()} is not "
                "uniform. "
                "The numerical FFT will likely yield wrong results.")  # fmt: skip
            x.setBinning(binning, "cache")

    def getParameters(self, observables: Any = None, stripDisconnected: bool = True) -> Any:
        """The parameters - never the convolution variable, which a convolution over a function
        of the observable (``cos(psi)``, convolved in ``psi``) integrates away."""
        found = super().getParameters(observables, stripDisconnected)
        if self.xprime is not None:
            found.remove(self.x)
        return found

    # -- settings -----------------------------------------------------------------

    def setBufferFraction(self, frac: float) -> None:
        if frac < 0:
            name = self.GetName()
            log(self, ERROR, "InputArguments", f"RooFFTConvPdf::setBufferFraction({name}) "
                "fraction "
                "should be greater than or equal to zero")  # fmt: skip
            return
        self._fraction = float(frac)
        self._caches.sterilize()

    def bufferFraction(self) -> float:
        return self._fraction

    def setBufferStrategy(self, bs: int) -> None:
        self._strategy = int(bs)
        self._caches.sterilize()

    def bufferStrategy(self) -> int:
        return self._strategy

    def setCacheObservables(self, obs: Any) -> None:
        self._cache_obs = list(as_list(obs))
        self._caches.sterilize()

    def cacheObservables(self) -> Any:
        from ..collections import RooArgSet

        return RooArgSet(self._cache_obs)

    def printMetaArgs(self) -> str:
        x = self.x.GetName()
        return f"{self.pdf1.GetName()}({x}) (*) {self.pdf2.GetName()}({x}) "

    # -- which caches -------------------------------------------------------------

    def _observables_of(self, nset: frozenset[str]) -> list[Any]:
        """``getObservables(nset)`` of both densities, in the order of their variables."""
        found: list[Any] = []
        for pdf in (self.pdf1, self.pdf2):
            for one in pdf.leaves():
                if one.GetName() in nset and all(one is not seen for seen in found):
                    found.append(one)
        return found

    def actual_observables(self, nset: frozenset[str]) -> list[Any]:
        """``actualObservables``: what a cache for ``nset`` holds - the convolution observable,
        with the categories of ``nset`` and the observables named by ``setCacheObservables``
        if it is in ``nset``, or with every observable of ``nset`` otherwise."""
        found = self._observables_of(nset)
        cached = {one.GetName() for one in self._cache_obs}
        inside = self.x.GetName() in nset
        if inside or cached:
            found = [one for one in found if _kept(one, cached)]
        for one in [self.x, *(self._cache_obs if inside else [])]:
            _add(found, one)
        return found

    def make_cache(self, hist_obs: list[Any], nset: frozenset[str]) -> FFTCache:
        return FFTCache(self, hist_obs)

    def pdf_observables(self, hist_obs: list[Any]) -> list[Any]:
        """``pdfObservable``: each histogram observable as the density reads it - x as xprime."""
        mine = self.x.GetName()
        return [
            self.xprime if self.xprime is not None and one.GetName() == mine else one
            for one in hist_obs
        ]

    # -- generating ---------------------------------------------------------------

    def gen_context(self, names: frozenset[str]) -> Any:
        """``genContext``: the sum of the densities' own events if both draw them, else sampling."""
        from .fftgen import ConvolutionContext

        if names == frozenset([self.x.GetName()]) and all(
            self._draws(pdf) for pdf in (self.pdf1, self.pdf2)
        ):
            return ConvolutionContext(self, names)
        return super().gen_context(names)

    def _draws(self, pdf: Any) -> bool:
        """``getGenerator`` and ``isDirectGenSafe``: whether ``pdf`` safely draws the observable."""
        code = getattr(pdf, "generator_code", None)
        mine = self.x.GetName()
        if code is None or not code(frozenset([mine])) or pdf.findServer(mine) is None:
            return False
        return not any(
            server.GetName() != mine and mine in server.dependents() for server in pdf.servers()
        )
