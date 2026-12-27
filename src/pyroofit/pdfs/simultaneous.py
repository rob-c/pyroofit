"""``RooSimultaneous``: one density per state of a category, for fitting several samples at once.

``RooSimultaneous("s", "s", {"physics": model, "control": model_ctl},
sample)`` is ``model`` for the events of state ``physics`` and ``model_ctl``
for those of ``control``. Its likelihood is the sum of each channel's, each
channel's density normalised over its own observables, plus - as RooFit
normalises a simultaneous density over the category too - ``log`` of the
number of channels for every event (``RooNLLVarNew::setSimCount``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..collections import as_list
from ..pdf import CAN_BE_EXTENDED, CAN_NOT_BE_EXTENDED, MUST_BE_EXTENDED, RooAbsPdf
from ..real import Context

__all__ = ["RooSimultaneous"]


def _pairs(arg: Any) -> list[tuple[str, Any]] | None:
    """A map's label-density pairs: a ``dict``, or the ``[[label, pdf], ...]`` a translated
    macro's map initializer ``{{"label", &pdf}, ...}`` is."""
    if isinstance(arg, dict) or (hasattr(arg, "items") and hasattr(arg, "keys")
                                 and not isinstance(arg, str)):  # fmt: skip
        return [(str(key), pdf) for key, pdf in arg.items()]
    if isinstance(arg, (list, tuple)) and arg and all(_is_pair(p) for p in arg):
        return [(str(p[0]), p[1]) for p in arg]
    return None


def _is_pair(item: Any) -> bool:
    return isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str)


def _channels(args: tuple[Any, ...], index: Any) -> list[tuple[str, Any]]:
    """The densities by state: from ``{label: pdf}`` maps, or a list in the category's order."""
    found: list[tuple[str, Any]] = []
    lists = []
    for arg in args:
        pairs = _pairs(arg)
        if pairs is not None:
            found += pairs
        elif arg is not index:
            lists.append(arg)
    if len(lists) == 1:
        found += list(zip(index.states(), as_list(lists[0]), strict=False))
    return found


class RooSimultaneous(RooAbsPdf):
    """A density per state of an index category."""

    def __init__(self, name: Any, title: Any, *args: Any) -> None:
        super().__init__(name, title)
        index = next(a for a in args if hasattr(a, "lookupIndex"))
        self.index = self._proxy("indexCat", index)
        self.channels: dict[str, Any] = {}
        for label, pdf in _channels(args, index):
            self.addPdf(pdf, label)

    def addPdf(self, pdf: Any, label: str) -> bool:
        """The density of the state ``label``, a proxy named after the state."""
        if str(label) in self.channels:
            return True
        self.channels[str(label)] = pdf
        self._proxy(str(label), pdf)
        return False

    def wrapPdfsInBinSamplingPdfs(self, data: Any, precision: float) -> None:
        """Average each channel's density over its bins of ``data`` from now on, where
        :func:`~.binsampling.bin_sampled` would one fitted alone."""
        from ..arg import graph_changed
        from .binsampling import bin_sampled

        for proxy in self._proxies:
            if proxy.name in self.channels:
                proxy.target = bin_sampled(proxy.target, data, float(precision))
                self.channels[proxy.name] = proxy.target
        graph_changed()

    def getPdf(self, label: Any) -> Any:
        return self.channels.get(str(label))

    def compileForNormSet(self, normSet: Any, ctx: Any = None) -> Any:
        """``RooSimultaneous::compileForNormSet``: a clone with each channel compiled for
        ``normSet`` while the index category stays one node of the graph."""
        from ..normset import compileForNormSet

        channels = {label: compileForNormSet(pdf, normSet) for label, pdf in self.channels.items()}
        return RooSimultaneous(self.GetName(), self.GetTitle(), channels, self.index)

    def indexCat(self) -> Any:
        return self.index

    def generateSimGlobal(self, whatVars: Any, nEvents: int) -> Any:
        """``generateSimGlobal``: each channel's global observables from that channel's density,
        state by state, every set collected in one dataset."""
        from ..collections import RooArgSet
        from ..data.dataset import RooDataSet

        wanted = RooArgSet(as_list(whatVars))
        placeholder = wanted.snapshot()
        made = RooDataSet("gensimglobal", "gensimglobal", list(wanted))
        for _ in range(int(nEvents)):
            for label in sorted(self.index.states()):  # a category iterates its states by name
                pdf = self.channels.get(label)
                if pdf is None:
                    continue
                mine = pdf.getObservables(wanted)
                if not len(mine):
                    continue
                one = pdf.generate(mine, 1)
                placeholder.assign(one.get(0))
            made.add(placeholder)
        return made

    def servers(self) -> list[Any]:
        return [self.index, *(self.channels[label] for label in sorted(self.channels))]

    def plotOn(self, frame: Any, *args: Any, **kwargs: Any) -> Any:
        return plot_simultaneous(self, frame, args, kwargs)

    # -- values -------------------------------------------------------------------

    def _state_of(self, ctx: Context) -> Any:
        return np.asarray(ctx.get(self.index.GetName(), self.index.getIndex()))

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        """The density of the state's channel, times the share of the events expected in it.

        The share is RooFit's only when every channel says how many it expects; channels that
        are shapes alone each count for one.
        """
        states = self._state_of(ctx)
        found: Any = np.zeros(np.shape(states)) if np.ndim(states) else 0.0
        shares = self._shares(nset)
        for label, pdf in self.channels.items():
            number = self.index.lookupIndex(label)
            own = frozenset(nset or ()) & pdf.dependents() if nset else nset
            part = pdf.value(ctx, own, rng) * shares[label]
            found = np.where(states == number, part, found)
        return found if np.ndim(found) else float(found)

    def _shares(self, nset: Any) -> dict[str, float]:
        """Each channel's part of the events all of them expect, or one each."""
        if not self.canBeExtended():
            return dict.fromkeys(self.channels, 1.0)
        names = frozenset(nset or ())
        counts = {label: pdf.expected(names) for label, pdf in self.channels.items()}
        total = sum(counts.values())
        with np.errstate(invalid="ignore"):  # no events at all: a share that is no number
            return {label: np.divide(count, total) for label, count in counts.items()}

    def compute(self, ctx: Context) -> Any:
        return self.value(ctx, None)

    def selfNormalized(self) -> bool:
        return True

    def constraint_terms(
        self, observables: frozenset[str], params: list[Any], strip: bool
    ) -> list[Any]:
        """Every channel's constraints, each once, in the channels' order."""
        found: list[Any] = []
        for pdf in self.channels.values():
            terms = getattr(pdf, "constraint_terms", None)
            for term in terms(observables, params, strip) if terms is not None else ():
                if all(term is not seen for seen in found):
                    found.append(term)
        return found

    def announce_channels(self, names: frozenset[str], rng: Any, extended: bool) -> None:
        """The integrals each channel's likelihood is first evaluated with, the last channel's
        first. The number of events a sum of functions expects is its integral too - one made
        after the channel was renamed, so called otherwise than the one normalising it."""
        from ..channelnames import in_channel
        from ..fitting.binned import binned_part
        from ..fitting.tracing import announce_parts

        for label, pdf in reversed(self.channels.items()):
            if binned_part(pdf) is not None:
                continue
            counted = _counted(pdf)
            if extended and counted.InheritsFrom("RooRealSumPdf"):
                with in_channel(label, after=True):
                    counted.announce_inner(names, rng)
            with in_channel(label):
                announce_parts(pdf, names & pdf.dependents(), rng)

    def _in_category_range(self, rng: Any) -> set[int] | None:
        """The channel indices a category range keeps, or ``None`` when it filters nothing.

        ``RooCategory::isStateInRange``: a category with no ranges keeps every
        channel; one with ranges keeps only the named range's states, and no state
        at all when the name is not one of its ranges."""
        ranges = getattr(self.index, "_ranges", None)
        if not rng or not ranges:
            return None
        if not self.index.hasRange(str(rng)):
            return set()
        return {number for number in self.index.range_indices(str(rng)) if number >= 0}

    def channel_terms(self, nll: Any) -> float:
        """The likelihood of each channel's events, and ``N log(channels)``, summed.

        The channel count is every channel the category range keeps - even one with
        no events -, as ROOT's ``createSimultaneousStat`` counts its terms. With
        ``SplitRange()`` each channel is normalised and its events selected in its
        own range ``<range>_<label>``."""
        from ..data.selection import component_range

        states = np.asarray(nll.columns[self.index.GetName()])
        split = bool(getattr(nll, "split_range", False) and nll.rng)
        split_keeps = nll._split_keeps if split else None
        allowed = self._in_category_range(nll.rng)
        included = [
            (label, pdf)
            for label, pdf in self.channels.items()
            if allowed is None or self.index.lookupIndex(label) in allowed
        ]
        count = len(included)
        selected = []
        for label, pdf in included:
            keep = states == self.index.lookupIndex(label)
            if split_keeps is not None:
                keep = keep & split_keeps[label]
            if keep.any():
                rng = component_range(nll.rng, True, label) if split else None
                selected.append((pdf, keep, rng))
        return sum(
            nll.channel(pdf, keep, count if count > 1 else 0, rng) for pdf, keep, rng in selected
        )

    # -- extended -----------------------------------------------------------------

    def extendMode(self) -> int:
        modes = [pdf.extendMode() for pdf in self.channels.values()]
        if modes and all(m != CAN_NOT_BE_EXTENDED for m in modes):
            return (
                MUST_BE_EXTENDED if all(m == MUST_BE_EXTENDED for m in modes) else CAN_BE_EXTENDED
            )
        return CAN_NOT_BE_EXTENDED

    def expected(self, nset: Any, rng: Any = None, fit: bool = False) -> float:
        return float(sum(pdf.expected(nset, rng, fit) for pdf in self.channels.values()))

    def printMetaArgs(self) -> str:
        return ""


def _counted(pdf: Any) -> Any:
    """The density that says how many events a channel expects: a product's one that can."""
    if not pdf.InheritsFrom("RooProdPdf"):
        return pdf
    return next((one for one in pdf.pdfList() if one.canBeExtended()), pdf)


class _Projection(RooAbsPdf):
    """The simultaneous density averaged over its category as the projection data weigh the
    states."""

    def __init__(self, sim: Any, weights: dict[str, float]) -> None:
        super().__init__(sim.GetName(), sim.GetTitle())
        self.sim = sim
        self.weights = weights
        self.parts = self._list_proxy("!pdfs", [sim.channels[label] for label in weights])

    def value(self, ctx: Context, nset: Any = None, rng: Any = None) -> Any:
        from ..selection import active

        total: Any = 0.0
        for weight, pdf in zip(self.weights.values(), self.parts, strict=False):
            if active(pdf):
                own = frozenset(nset or ()) & pdf.dependents()
                total = total + weight * pdf.value(ctx, own, rng)
        return total

    def compute(self, ctx: Context) -> Any:
        return self.value(ctx, None)

    def selfNormalized(self) -> bool:
        return True

    def analytic_names(self, names: frozenset[str], rng: Any) -> frozenset[str]:
        return names

    def plot_sampling_hint(self, name: str, xlo: float, xhi: float) -> Any:
        """``plotSamplingHint``: the channels' hints together - a step jumps where any does."""
        from ..real import merge_hints

        return merge_hints(one.plot_sampling_hint(name, xlo, xhi) for one in self.parts)

    def analytic(self, names: frozenset[str], ctx: Context, rng: Any) -> Any:
        return self.fraction(names, ctx, names, rng)

    def fraction(
        self, names: frozenset[str], ctx: Context, nset: Any, rng: Any, norm_rng: Any = None
    ) -> Any:
        total: Any = 0.0
        for weight, pdf in zip(self.weights.values(), self.parts, strict=False):
            own = frozenset(nset or ()) & pdf.dependents()
            total = total + weight * pdf.fraction(names & own, ctx, own, rng, norm_rng)
        return total


def _names_category(value: Any, index: Any) -> bool:
    """Whether an ``Asymmetry`` option names the simultaneous's index category."""
    name = value.GetName() if hasattr(value, "GetName") else str(value)
    return name == index.GetName()


def _slice_label(sliced: Any) -> str:
    """The state a ``Slice(cat, label)`` or ``Slice({cat: label})`` option holds."""
    first = sliced.value(0)
    if isinstance(first, dict):
        return str(next(iter(first.values())))
    return str(sliced.value(1))


def _projection_data(projection: Any) -> Any:
    """The dataset a ``ProjWData`` option carries: its second argument, else its first."""
    if projection.value(1) is not None:
        return projection.value(1)
    return projection.value(0)


def _slice_count(sim: Any, data: Any, label: str) -> float:
    """``projData->table(indexCat)->get(label)``: the weight sum of one state."""
    column = np.asarray(data.column(sim.index.GetName()))
    weights = np.asarray(data.weights(), dtype=np.float64)
    return float(np.sum(weights[column == sim.index.lookupIndex(label)]))


def plot_simultaneous(sim: Any, frame: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """``RooSimultaneous::plotOn``: with ``ProjWData``, the channels averaged as the data weigh
    them."""
    from ..cmdargs import RooCmdArg
    from ..messages import ERROR, INFO, log
    from ..plot.cmdlist import CmdList
    from ..plot.pdfplot import NUM_EVENT, pdf_plot

    cmds = CmdList.of(args, kwargs)
    asymmetry = cmds.find("Asymmetry")
    if asymmetry is not None and _names_category(asymmetry.value(0), sim.index):
        return pdf_plot(sim, frame, cmds)
    projection = cmds.find("ProjWData")
    if projection is None:
        log(
            sim,
            ERROR,
            "InputArguments",
            f"RooSimultaneous::plotOn({sim.GetName()}) ERROR: must have a projection "
            "dataset for index category",
        )
        return frame
    data = _projection_data(projection)
    sliced = cmds.find("Slice")
    if sliced is not None:
        label = _slice_label(sliced)
        log(
            sim,
            INFO,
            "Plotting",
            f"RooSimultaneous::plotOn({sim.GetName()}) plot on "
            f"{frame.getPlotVar().GetName()} represents a slice in the index category "
            f"({sim.index.GetName()})",
        )
        if not cmds.has("Asymmetry"):
            cmds.replace_or_add(
                RooCmdArg("Normalization", _slice_count(sim, data, label), NUM_EVENT)
            )
        return pdf_plot(sim.getPdf(label), frame, cmds)
    weights = _weights(sim, data)
    if not (cmds.has("SelectCompSpec") or cmds.has("SelectCompSet")):
        log(
            sim,
            INFO,
            "Plotting",
            f"RooSimultaneous::plotOn({sim.GetName()}) plot on "
            f"{frame.getPlotVar().GetName()} averages with data index category "
            f"({sim.index.GetName()})",
        )
    cmds.strip("ProjWData", "Slice")
    return pdf_plot(_Projection(sim, weights), frame, cmds)


def _weights(sim: Any, data: Any) -> dict[str, float]:
    """Each channel's share: its weight sum in the projection data over the total."""
    labels = sorted(sim.channels)
    column = data.column(sim.index.GetName())
    weights = data.weights()
    total = float(np.sum(weights))
    return {
        label: float(np.sum(weights[column == sim.index.lookupIndex(label)])) / total
        for label in labels
    }
