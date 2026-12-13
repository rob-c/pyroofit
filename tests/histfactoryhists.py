"""Histograms for HistFactory's tests: what a model asks of one, over pyhist's.

HistFactory is given its host's histograms, so these answer the calls the model's
builder makes by the names it makes them, and nothing more.
"""

from __future__ import annotations

from typing import Any

from pyhist.hist import Histogram

#: Two bins over ``[1, 2]``: the histograms of the tests' one input file.
CONTENTS = {
    "data": (122.0, 112.0),
    "signal": (20.0, 10.0),
    "background": (100.0, 100.0),
    "relative": (0.05, 0.05),
    "low": (18.0, 9.0),
    "high": (23.0, 11.0),
}


class Axis:
    """An axis of two even bins."""

    def GetXmin(self) -> float:
        return 1.0

    def GetXmax(self) -> float:
        return 2.0

    def GetNbins(self) -> int:
        return 2

    def GetBinCenter(self, i: int) -> float:
        return 0.75 + 0.5 * i

    def GetTitle(self) -> str:
        return ""

    def IsVariableBinSize(self) -> bool:
        return False


class Hist:
    """A histogram of two bins, its errors the square roots of its contents."""

    def __init__(self, name: str, values: tuple[float, float]) -> None:
        self.name, self.values = name, list(values)

    @property
    def _xrd(self) -> Histogram:
        """The histogram a ``RooDataHist`` is filled from."""
        made = Histogram.book(self.name, (2, 1.0, 2.0))
        made.fill([1.25, 1.75], weight=self.values)
        return made

    def GetName(self) -> str:
        return self.name

    def SetName(self, name: str) -> None:
        self.name = name

    def GetTitle(self) -> str:
        return ""

    def GetDimension(self) -> int:
        return 1

    def GetXaxis(self) -> Axis:
        return Axis()

    GetYaxis = GetZaxis = GetXaxis

    def GetNbinsX(self) -> int:
        return 2

    def GetNbinsY(self) -> int:
        return 1

    GetNbinsZ = GetNbinsY

    def IsBinUnderflow(self, bin: int) -> bool:
        return bin == 0

    def IsBinOverflow(self, bin: int) -> bool:
        return bin == 3

    def GetBinContent(self, bin: int) -> float:
        return self.values[bin - 1]

    def GetBinError(self, bin: int) -> float:
        return self.GetBinContent(bin) ** 0.5

    def SetBinContent(self, bin: int, value: float) -> None:
        self.values[bin - 1] = value

    def SetBinError(self, bin: int, error: float) -> None:
        """Only a total's, which nothing reads back."""

    def Multiply(self, other: Any) -> None:
        for bin in (1, 2):
            self.SetBinContent(bin, self.GetBinContent(bin) * other.GetBinContent(bin))

    def Reset(self) -> None:
        for bin in (1, 2):
            self.SetBinContent(bin, 0.0)

    def Clone(self, name: str = "") -> Hist:
        return Hist(name or self.name, (self.GetBinContent(1), self.GetBinContent(2)))


def read(files: dict[str, Any], file: str, path: str, name: str) -> Hist:
    """``histfactory.read_histogram`` for a host whose every file holds :data:`CONTENTS`."""
    return Hist(name, CONTENTS[name])
