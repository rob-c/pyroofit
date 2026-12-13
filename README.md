# pyroofit

Pure-Python statistical modelling, composite PDFs, workspaces (HS3 JSON), RooStats hypothesis
testing, and HistFactory binned template models — extracted from
[xrdroot](https://github.com/rob-c/xrdroot) with zero CERN ROOT dependency.

## Features

- **RooFit modelling**: `RooRealVar`, `RooCategory`, `RooGaussian`, `RooExponential`, `RooChebychev`,
  `RooCBShape`, `RooVoigtian`, `RooAddPdf`, `RooProdPdf`, `RooSimultaneous`, `RooFormulaVar`,
  `RooDataSet`, `RooDataHist`, `RooWorkspace` (including `factory()` and HS3 JSON I/O), unbinned &
  binned extended NLL minimisation over pure-Python `pyminuit2`.
- **RooStats** (`pyroofit.roostats`): `ModelConfig`, `ProfileLikelihoodCalculator`,
  `AsymptoticCalculator`, `FrequentistCalculator`, `HypoTestInverter`, `FeldmanCousins`,
  `BayesianCalculator`, `MCMCCalculator`, and `SPlot`.
- **HistFactory** (`pyroofit.histfactory`): `Measurement`, `Channel`, `Sample`, `NormFactor`,
  `OverallSys`, `HistoSys`, `ShapeSys`, and automated workspace construction; `ConfigParser`
  reads the XML configuration, and `program.hist2workspace` is the command that builds from it.
