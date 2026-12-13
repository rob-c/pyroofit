"""What a frame's title names: ``RooPlot::SetTitle`` gives it to a ``TH1``, which takes it apart."""

from __future__ import annotations

import pytest

from pyroofit.variables import RooRealVar


@pytest.mark.parametrize(
    ("title", "main", "across", "up"),
    [("T", "T", "x", ""), ("T;a", "T", "a", ""), ("T;a;b", "T", "a", "b"), ("T;;b", "T", "", "b")],
)
def test_a_frames_title_names_its_axes_after_semicolons(title, main, across, up):
    frame = RooRealVar("x", "x", 1, -5, 15).frame(Title=title)
    axes = (frame.GetXaxis().GetTitle(), frame.GetYaxis().GetTitle())
    assert (frame.GetTitle(), frame.hist.title, *axes) == (title, main, across, up)
    assert frame.Clone("copy").GetTitle() == title
