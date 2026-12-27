"""What ``print`` shows of RooFit's objects: cling's view of each, as PyROOT 6.40.04 gives it."""

from __future__ import annotations

import pytest

from pyroofit.numgenconfig import RooNumGenConfig
from pyroofit.numintconfig import RooNumIntConfig
from pyroofit.printing import RooPrintable
from pyroofit.roostats.sampling import SamplingDistribution
from pyroofit.workspace import RooWorkspace


@pytest.fixture
def space() -> RooWorkspace:
    made = RooWorkspace("w", "my space")
    made.factory("Gaussian::g(x[1,0,3],m[0,-1,1],s[1,0.1,2])")
    return made


def test_a_workspace_and_its_data_are_shown_by_name_and_title(space: RooWorkspace) -> None:
    data = space.pdf("g").generate(space.var("x"), 10)
    assert str(space) == "Name: w Title: my space"
    assert str(data) == "Name: gData Title: Generated From g"


def test_a_frame_is_shown_by_name_and_title(space: RooWorkspace) -> None:
    frame = space.var("x").frame()
    assert str(frame) == f'Name: {frame.GetName()} Title: A RooPlot of "x"'


def test_a_result_of_roostats_is_shown_by_name_and_title() -> None:
    assert str(SamplingDistribution("sd", "sdt", [1.0, 2.0])) == "Name: sd Title: sdt"


def test_the_numeric_integrator_categories_keep_roots_state_order() -> None:
    config = RooNumIntConfig.defaultConfig()
    sections = {section.GetName(): section for section in config._sections}
    order = {
        (section, name): sections[section].find(name)._insertion_order
        for section, name in (
            ("RooIntegrator1D", "sumRule"),
            ("RooMCIntegrator", "genType"),
            ("RooMCIntegrator", "verbose"),
            ("RooAdaptiveGaussKronrodIntegrator1D", "method"),
        )
    }
    assert order == {
        ("RooIntegrator1D", "sumRule"): ["Trapezoid", "Midpoint"],
        ("RooMCIntegrator", "genType"): ["QuasiRandom", "PseudoRandom"],
        ("RooMCIntegrator", "verbose"): ["true", "false"],
        ("RooAdaptiveGaussKronrodIntegrator1D", "method"): [
            "WynnEpsilon",
            "15Points",
            "21Points",
            "31Points",
            "41Points",
            "51Points",
            "61Points",
        ],
    }


def test_a_configuration_is_shown_by_its_class(space: RooWorkspace) -> None:
    assert str(RooNumIntConfig()) == (
        "Name: RooNumIntConfig Title: Numeric Integrator configuration"
    )
    assert str(RooNumGenConfig()) == (
        "Name: RooNumGenConfig Title: Numeric (MC) Event generator configuration"
    )


def test_a_node_is_shown_as_print_prints_it_and_streamed_in_one_line(space: RooWorkspace) -> None:
    assert str(space.var("x")) == "RooRealVar::x = 1  L(0 - 3) \n"
    assert str(space.pdf("g")) == "RooGaussian::g[ x=x mean=m sigma=s ] = 0.606531\n"
    assert space.var("x").cxx_ostream() == "RooRealVar::x = 1"


def test_a_printable_that_is_no_named_object_is_shown_by_its_inline_print() -> None:
    assert str(RooPrintable()) == " = "
