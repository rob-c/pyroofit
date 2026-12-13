"""The colours, styles and markers a RooFit option may name, with ROOT 6.40.04's numbers."""

from __future__ import annotations

import pytest

from pyroofit.names import ENUM_TYPES, named_constant


@pytest.mark.parametrize(
    ("text", "number", "kind"),
    [
        ("kGrape", 100, "EColor"),
        ("kP6Blue", 103, "EColor"),
        ("kP8Gray", 116, "EColor"),
        ("kP10Cyan", 126, "EColor"),
        ("kOpenTriangleDown", 32, "EMarkerStyle"),
        ("kFullCross", 34, "EMarkerStyle"),
        ("kFourSquaresPlus", 49, "EMarkerStyle"),
    ],
)
def test_the_later_colours_and_markers_are_known_by_name(text, number, kind):
    assert (named_constant(text), ENUM_TYPES[text]) == (number, kind)
