"""``hist2workspace``: ROOT's program that makes RooFit models of an XML configuration.

It reads the driver document it is given, and of each measurement in it collects
the histograms and makes and writes the model - saying only what it has reached,
unless ``-v`` or ``-vv`` asks for more. Its options are read as ROOT's ``main``
reads them: any word that is not one is the document, and the last one counts.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from pyroofit.messages import DEBUG, INFO, PROGRESS, TOPICS, service

from .configparser import ConfigParser
from .factory import Configuration
from .make import MakeModelAndMeasurementFast
from .model import _hf

__all__ = ["HELP", "hist2workspace"]

#: What ``-h`` prints, on the standard error.
HELP = """
usage: hist2workspace [-h] [-v] [-vv] [-disable_binned_fit_optimization]

hist2workspace is a utility to create RooFit/RooStats workspace from histograms

OPTIONS:
  -h, --help                                  show this help message and exit
  -v                                          switch HistFactory message stream to INFO level
  -vv                                         switch HistFactory message stream to DEBUG level
  -disable_binned_fit_optimization            disable the binned fit optimization used in \
HistFactory since ROOT 6.28
"""

#: How little each level of noise lets through: RooFit's stream, and HistFactory's.
NOISE = {"": (PROGRESS, PROGRESS), "-v": (INFO, INFO), "-vv": (INFO, DEBUG)}


def _listen(noise: str) -> None:
    """The streams' levels set for ``-v`` or ``-vv`` - or for neither, ``""``."""
    for stream, level in zip((1, 2), NOISE[noise], strict=True):
        service().getStream(stream).minLevel = level


def hist2workspace(argv: Sequence[str]) -> int:
    """Run ``hist2workspace`` with ``argv``, and return its exit status. The message service is
    left as it was found: the program may be run inside another."""
    if not argv:
        sys.stderr.write("need input file\n")
        return 1
    service().saveState()
    try:
        return _run(argv)
    finally:
        service().restoreState()


def _run(argv: Sequence[str]) -> int:
    """The program, its streams set for it."""
    _hf(INFO, "hist2workspace is less verbose now. Use -v and -vv for more details.")
    _listen("")
    service().getStream(2).addTopic(TOPICS["HistFactory"])
    config, driver = Configuration(), ""
    for word in argv:
        if word in ("-h", "--help"):
            sys.stderr.write(HELP)
            return 0
        if word in NOISE:
            _listen(word)
        elif word == "-disable_binned_fit_optimization":
            config.binnedFitOptimization = False
        else:
            driver = word
    for measurement in ConfigParser().GetMeasurementsFromXML(driver):
        measurement.CollectHistograms()
        MakeModelAndMeasurementFast(measurement, config)
    return 0
