"""The factory reads C++ booleans, and Import takes a std::map-like table of slices."""

from __future__ import annotations

from typing import Any

from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.dataset import RooDataSet
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace


class _Map:
    """The part of a std::map the factory's slice import reads."""

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        self._pairs = pairs

    def items(self) -> list[tuple[str, Any]]:
        return list(self._pairs)

    def keys(self) -> list[str]:
        return [key for key, _ in self._pairs]


def test_the_factory_reads_true_and_false_for_a_pdfs_boolean_flag() -> None:
    standard = RooWorkspace("ws", "ws")
    standard.factory(
        "Lognormal::model(x[1.0, 1.1, 10], mu[0.7, 0.1, 2.3], k[0.7, 0.1, 0.95], true)"
    )
    assert standard.pdf("model").useStandardParametrization() is True
    plain = RooWorkspace("ws2", "ws2")
    plain.factory(
        "Lognormal::model(x[1.0, 1.1, 10], mu[0.7, 0.1, 2.3], k[0.7, 0.1, 0.95], false)"
    )
    assert plain.pdf("model").useStandardParametrization() is False


def test_a_map_like_import_table_is_read_as_indexed_slices() -> None:
    x, y = RooRealVar("x", "x", 5, 0, 10), RooRealVar("y", "y", 3, 0, 10)
    a, b = RooDataSet("a", "a", [x]), RooDataSet("b", "b", [y])
    x.setVal(1)
    a.add([x])
    y.setVal(6)
    b.add([y])
    index = RooCategory("c", "c", {"A": 0, "B": 1})
    data = RooDataSet(
        "d", "d", [x, y],
        RooCmdArg("Index", index), RooCmdArg("Import", _Map([("A", a), ("B", b)])),
    )  # fmt: skip
    assert data.numEntries() == 2
    rows = [(r.getRealValue("x"), r.getRealValue("y"), r.getCatLabel("c"))
            for r in (data.get(i) for i in range(data.numEntries()))]  # fmt: skip
    assert rows == [(1.0, 6.0, "A"), (1.0, 6.0, "B")]


def test_a_map_like_channel_table_builds_a_simultaneous_pdf() -> None:
    from pyroofit.pdfs.basic import RooGaussian
    from pyroofit.pdfs.simultaneous import RooSimultaneous

    x = RooRealVar("x", "x", 0, 10)
    mean, width = RooRealVar("m", "m", 5, 0, 10), RooRealVar("s", "s", 1)
    index = RooCategory("c", "c", {"A": 0, "B": 1})
    a = RooGaussian("a", "a", x, mean, width)
    b = RooGaussian("b", "b", x, mean, width)
    model = RooSimultaneous("model", "model", _Map([("A", a), ("B", b)]), index)
    assert model.getPdf("A") is a and model.getPdf("B") is b


def test_the_factory_reads_a_class_prefix_with_one_colon_or_two() -> None:
    for spelling in ("Gaussian:g(x[-5,5],0.,1.)", "Gaussian::g(x[-5,5],0.,1.)"):
        w = RooWorkspace("ws", "ws")
        w.factory(spelling)
        assert w.pdf("g") is not None
        assert w.pdf("g").GetName() == "g"
