"""What a sampling distribution hands back: ``std::vector<double>`` by value, where there is one."""

from __future__ import annotations

from typing import Any

from pyroofit import hooks
from pyroofit.roostats.sampling import SamplingDistribution


def test_a_distributions_numbers_are_lists_of_their_own_without_a_host() -> None:
    dist = SamplingDistribution("d", "d", [3.0, 1.0], [1.0, 0.5])
    dist.GetSamplingDistribution().append(7.0)
    assert (dist.GetSamplingDistribution(), dist.GetSampleWeights()) == ([3.0, 1.0], [1.0, 0.5])


def test_a_host_gives_the_class_the_numbers_come_back_as(monkeypatch: Any) -> None:
    monkeypatch.setattr(hooks, "_NUMBERS", hooks._NUMBERS)
    hooks.use_numbers(tuple)
    dist = SamplingDistribution("d", "d", [3.0, 1.0], [1.0, 0.5])
    assert (dist.GetSamplingDistribution(), dist.GetSampleWeights()) == ((3.0, 1.0), (1.0, 0.5))
