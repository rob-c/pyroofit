"""Copies that walk their own graph, and events drawn from a projection."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.rng import generator
from pyroofit.roostats.proposals import ProposalHelper
from pyroofit.variables import RooRealVar


def test_a_copy_of_a_variable_is_its_own_parameter_and_not_its_originals() -> None:
    original = RooRealVar("v", "v", 1)
    assert original.getParameters(None).find("v") is original  # and it remembers that
    for made in (original.clone("v"), RooRealVar(original), copy.copy(original)):
        assert made.getParameters(None).find("v") is made


def test_a_proposal_follows_the_point_when_its_variables_are_copies() -> None:
    """A fit's final parameters are copies: a chain proposing from them used to stand still."""
    original = RooRealVar("x", "x", 1, -100, 100)
    original.getParameters(None)
    x = original.clone("x")
    helper = ProposalHelper()
    helper.SetVariables(RooArgList(x))
    helper.SetCovMatrix(np.eye(1))
    helper.SetUpdateProposalParameters(True)
    proposal = helper.GetProposalFunction()
    here, there = RooArgSet(x).snapshot(), RooArgSet(x).snapshot()
    for centre in (0.0, 50.0, -50.0):
        here.find("x").setVal(centre)
        proposal.Propose(there, here)
        assert there.find("x").getVal() == pytest.approx(centre, abs=6)


def _drawn(pdf: Any, x: RooRealVar) -> list[float]:
    generator().SetSeed(3)
    data = pdf.generate(RooArgSet(x), 4)
    return [data.get(i).getRealValue("x") for i in range(4)]


def test_a_projections_events_are_drawn_from_its_density_and_not_evenly() -> None:
    """ROOT 6.40.04's events for the same seed, of ``1 + x y^2`` projected over ``y``."""
    x, y = RooRealVar("x", "", 0.5, 0, 1), RooRealVar("y", "", 0.5, 0, 1)
    joint = RooGenericPdf("Q", "Q", "1+x*y*y", RooArgList(x, y))
    plain = RooGenericPdf("Q1", "Q1", "1+x*x", RooArgList(x))
    assert _drawn(joint.createProjection(y), x) == pytest.approx(
        [0.730543929071, 0.442019973353, 0.295433609677, 0.428501933886], rel=1e-9
    )
    assert _drawn(plain, x) == pytest.approx(
        [0.991677283747, 0.945591372941, 0.295433609677, 0.928693823608], rel=1e-9
    )
