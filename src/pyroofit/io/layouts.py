"""ROOT 6.40.04 workspace layouts and relocatable streamer descriptions.

Harvested from a native workspace by ``tools/roofit_write_schema.py``.
No ROOT installation is needed to use these descriptions. Each member tuple
is its name, ROOT streamer type, C++ type and fixed array length.
"""

from __future__ import annotations

import base64
import json
import zlib
from functools import cache

#: Class versions and their persisted members, in declaration order.
LAYOUTS: dict[str, tuple[int, tuple[tuple[str, int, str, int], ...]]] = {'TNamed': (1,
            (('TObject', 66, 'BASE', 0),
             ('fName', 65, 'TString', 0),
             ('fTitle', 65, 'TString', 0))),
 'TObject': (1, (('fUniqueID', 13, 'unsigned int', 0), ('fBits', 15, 'unsigned int', 0))),
 'RooWorkspace': (8,
                  (('TNamed', 67, 'BASE', 0),
                   ('_uuid', 62, 'TUUID', 0),
                   ('_classes', 61, 'RooWorkspace::CodeRepo', 0),
                   ('_allOwnedNodes', 61, 'RooArgSet', 0),
                   ('_dataList', 61, 'RooLinkedList', 0),
                   ('_embeddedDataList', 61, 'RooLinkedList', 0),
                   ('_views', 61, 'RooLinkedList', 0),
                   ('_snapshots', 61, 'RooLinkedList', 0),
                   ('_genObjects', 61, 'RooLinkedList', 0),
                   ('_studyMods', 61, 'RooLinkedList', 0),
                   ('_namedSets', 500, 'map<string,RooArgSet>', 0),
                   ('_eocache', 61, 'RooExpensiveObjectCache', 0))),
 'pair<string,RooArgSet>': (1, (('first', 500, 'string', 0), ('second', 61, 'RooArgSet', 0))),
 'RooArgSet': (1, (('RooAbsCollection', 0, 'BASE', 0),)),
 'RooAbsCollection': (3,
                      (('TObject', 66, 'BASE', 0),
                       ('RooPrintable', 0, 'BASE', 0),
                       ('_list', 500, 'vector<RooAbsArg*>', 0),
                       ('_ownCont', 18, 'bool', 0),
                       ('_name', 65, 'TString', 0),
                       ('_allRRV', 18, 'bool', 0))),
 'RooPrintable': (1, ()),
 'TUUID': (1,
           (('fTimeLow', 13, 'unsigned int', 0),
            ('fTimeMid', 12, 'unsigned short', 0),
            ('fTimeHiAndVersion', 12, 'unsigned short', 0),
            ('fClockSeqHiAndReserved', 11, 'unsigned char', 0),
            ('fClockSeqLow', 11, 'unsigned char', 0),
            ('fNode', 31, 'unsigned char', 6))),
 'RooAddPdf': (5,
               (('RooAbsPdf', 0, 'BASE', 0),
                ('_refCoefNorm', 61, 'RooCollectionProxy<RooArgSet>', 0),
                ('_refCoefRangeName', 64, 'TNamed*', 0),
                ('_pdfList', 61, 'RooCollectionProxy<RooArgList>', 0),
                ('_coefList', 61, 'RooCollectionProxy<RooArgList>', 0),
                ('_haveLastCoef', 18, 'bool', 0),
                ('_allExtendable', 18, 'bool', 0),
                ('_recursive', 18, 'bool', 0))),
 'RooAbsPdf': (5,
               (('RooAbsReal', 0, 'BASE', 0),
                ('_rawValue', 8, 'double', 0),
                ('_errorCount', 3, 'int', 0),
                ('_traceCount', 3, 'int', 0),
                ('_negCount', 3, 'int', 0),
                ('_selectComp', 18, 'bool', 0),
                ('_normRange', 65, 'TString', 0))),
 'RooAbsReal': (3,
                (('RooAbsArg', 0, 'BASE', 0),
                 ('_plotMin', 8, 'double', 0),
                 ('_plotMax', 8, 'double', 0),
                 ('_plotBins', 3, 'int', 0),
                 ('_value', 8, 'double', 0),
                 ('_unit', 65, 'TString', 0),
                 ('_label', 65, 'TString', 0),
                 ('_forceNumInt', 18, 'bool', 0),
                 ('_specIntegratorConfig', 64, 'RooNumIntConfig*', 0))),
 'RooAbsArg': (9,
               (('TNamed', 67, 'BASE', 0),
                ('RooPrintable', 0, 'BASE', 0),
                ('_serverList', 62, 'RooSTLRefCountList<RooAbsArg>', 0),
                ('_clientList', 62, 'RooSTLRefCountList<RooAbsArg>', 0),
                ('_clientListShape', 62, 'RooSTLRefCountList<RooAbsArg>', 0),
                ('_clientListValue', 62, 'RooSTLRefCountList<RooAbsArg>', 0),
                ('_proxyList', 61, 'RooRefArray', 0),
                ('_boolAttrib', 500, 'set<string>', 0),
                ('_stringAttrib', 500, 'map<string,string>', 0),
                ('_valueDirty', 18, 'bool', 0),
                ('_shapeDirty', 18, 'bool', 0),
                ('_operMode', 3, 'RooAbsArg::OperMode', 0),
                ('_fast', 18, 'bool', 0))),
 'RooSTLRefCountList<RooAbsArg>': (3,
                                   (('_storage', 500, 'vector<RooAbsArg*>', 0),
                                    ('_refCount', 500, 'vector<unsigned int>', 0))),
 'RooGaussian': (1,
                 (('RooAbsPdf', 0, 'BASE', 0),
                  ('x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                  ('mean', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                  ('sigma', 61, 'RooTemplateProxy<RooAbsReal>', 0))),
 'RooAbsRealLValue': (1, (('RooAbsReal', 0, 'BASE', 0), ('RooAbsLValue', 0, 'BASE', 0))),
 'RooAbsLValue': (1, ()),
 'RooChebychev': (2,
                  (('RooAbsPdf', 0, 'BASE', 0),
                   ('_x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                   ('_coefList', 61, 'RooCollectionProxy<RooArgList>', 0),
                   ('_refRangeName', 64, 'TNamed*', 0))),
 'RooRecursiveFraction': (1,
                          (('RooAbsReal', 0, 'BASE', 0),
                           ('_list', 61, 'RooCollectionProxy<RooArgList>', 0))),
 'RooConstVar': (2, (('RooAbsReal', 0, 'BASE', 0),)),
 'TProcessID': (1, (('TNamed', 67, 'BASE', 0),)),
 'RooNumIntConfig': (1,
                     (('TObject', 66, 'BASE', 0),
                      ('RooPrintable', 0, 'BASE', 0),
                      ('_epsAbs', 8, 'double', 0),
                      ('_epsRel', 8, 'double', 0),
                      ('_printEvalCounter', 18, 'bool', 0),
                      ('_method1D', 61, 'RooCategory', 0),
                      ('_method2D', 61, 'RooCategory', 0),
                      ('_methodND', 61, 'RooCategory', 0),
                      ('_method1DOpen', 61, 'RooCategory', 0),
                      ('_method2DOpen', 61, 'RooCategory', 0),
                      ('_methodNDOpen', 61, 'RooCategory', 0),
                      ('_configSets', 61, 'RooLinkedList', 0))),
 'RooCategory': (3,
                 (('RooAbsCategoryLValue', 0, 'BASE', 0),
                  ('_rangesPointerForIO', 500, 'map<string,vector<int> >*', 0))),
 'RooAbsCategoryLValue': (1, (('RooAbsCategory', 0, 'BASE', 0), ('RooAbsLValue', 0, 'BASE', 0))),
 'RooAbsCategory': (4,
                    (('RooAbsArg', 0, 'BASE', 0),
                     ('_currentIndex', 3, 'int', 0),
                     ('_stateNames', 500, 'map<string,int>', 0),
                     ('_insertionOrder', 500, 'vector<string>', 0))),
 'pair<string,vector<int> >': (1, (('first', 500, 'string', 0), ('second', 500, 'vector<int>', 0))),
 'RooLinkedList': (3,
                   (('TObject', 66, 'BASE', 0),
                    ('_hashThresh', 3, 'int', 0),
                    ('_size', 3, 'int', 0),
                    ('_name', 65, 'TString', 0))),
 'TString': (2, ()),
 'RooCollectionProxy<RooArgList>': (1,
                                    (('RooArgList', 0, 'BASE', 0),
                                     ('RooAbsProxy', 0, 'BASE', 0),
                                     ('_owner', 64, 'RooAbsArg*', 0),
                                     ('_defValueServer', 18, 'bool', 0),
                                     ('_defShapeServer', 18, 'bool', 0))),
 'RooArgList': (1, (('RooAbsCollection', 0, 'BASE', 0),)),
 'RooAbsProxy': (1, ()),
 'RooCollectionProxy<RooArgSet>': (1,
                                   (('RooArgSet', 0, 'BASE', 0),
                                    ('RooAbsProxy', 0, 'BASE', 0),
                                    ('_owner', 64, 'RooAbsArg*', 0),
                                    ('_defValueServer', 18, 'bool', 0),
                                    ('_defShapeServer', 18, 'bool', 0))),
 'RooUniformBinning': (1,
                       (('RooAbsBinning', 0, 'BASE', 0),
                        ('_xlo', 8, 'double', 0),
                        ('_xhi', 8, 'double', 0),
                        ('_nbins', 3, 'int', 0),
                        ('_binw', 8, 'double', 0))),
 'RooAbsBinning': (2, (('TNamed', 67, 'BASE', 0), ('RooPrintable', 0, 'BASE', 0))),
 'RooRealVarSharedProperties': (2,
                                (('RooSharedProperties', 0, 'BASE', 0),
                                 ('_altBinning', 500, 'unordered_map<string,RooAbsBinning*>', 0))),
 'pair<string,RooAbsBinning*>': (1,
                                 (('first', 500, 'string', 0),
                                  ('second', 64, 'RooAbsBinning*', 0))),
 'RooSharedProperties': (1, (('TObject', 66, 'BASE', 0), ('_uuid', 62, 'TUUID', 0))),
 'RooTemplateProxy<RooAbsReal>': (1, (('RooArgProxy', 0, 'BASE', 0),)),
 'RooArgProxy': (1,
                 (('TNamed', 67, 'BASE', 0),
                  ('RooAbsProxy', 0, 'BASE', 0),
                  ('_owner', 64, 'RooAbsArg*', 0),
                  ('_arg', 64, 'RooAbsArg*', 0),
                  ('_valueServer', 18, 'bool', 0),
                  ('_shapeServer', 18, 'bool', 0),
                  ('_isFund', 18, 'bool', 0),
                  ('_ownArg', 18, 'bool', 0))),
 'RooPolynomial': (1,
                   (('RooAbsPdf', 0, 'BASE', 0),
                    ('_x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                    ('_coefList', 61, 'RooCollectionProxy<RooArgList>', 0),
                    ('_lowestOrder', 3, 'int', 0))),
 'RooBinning': (3,
                (('RooAbsBinning', 0, 'BASE', 0),
                 ('_xlo', 8, 'double', 0),
                 ('_xhi', 8, 'double', 0),
                 ('_ownBoundLo', 18, 'bool', 0),
                 ('_ownBoundHi', 18, 'bool', 0),
                 ('_nbins', 3, 'int', 0),
                 ('_boundaries', 500, 'vector<double>', 0))),
 'RooRangeBinning': (1, (('RooAbsBinning', 0, 'BASE', 0), ('_range', 28, 'double', 2))),
 'RooDataSet': (2,
                (('RooAbsData', 0, 'BASE', 0),
                 ('RooDirItem', 0, 'BASE', 0),
                 ('_varsNoWgt', 61, 'RooArgSet', 0),
                 ('_wgtVar', 64, 'RooRealVar*', 0))),
 'RooAbsData': (7,
                (('TNamed', 67, 'BASE', 0),
                 ('RooPrintable', 0, 'BASE', 0),
                 ('storageType', 3, 'RooAbsData::StorageType', 0),
                 ('_vars', 61, 'RooArgSet', 0),
                 ('_dstore', 64, 'RooAbsDataStore*', 0),
                 ('_ownedComponents', 500, 'map<string,RooAbsData*>', 0),
                 ('_globalObservables', 64, 'RooArgSet*', 0))),
 'RooDirItem': (1, ()),
 'RooVectorDataStore': (7,
                        (('RooAbsDataStore', 0, 'BASE', 0),
                         ('_varsww', 61, 'RooArgSet', 0),
                         ('_wgtVar', 64, 'RooRealVar*', 0),
                         ('_realStoreList', 500, 'vector<RooVectorDataStore::RealVector*>', 0),
                         ('_realfStoreList', 500, 'vector<RooVectorDataStore::RealFullVector*>', 0),
                         ('_catStoreList', 500, 'vector<RooVectorDataStore::CatVector*>', 0),
                         ('_sumWeight', 8, 'double', 0),
                         ('_sumWeightCarry', 8, 'double', 0),
                         ('_currentWeightIndex', 17, 'ULong64_t', 0))),
 'RooAbsDataStore': (1,
                     (('TNamed', 67, 'BASE', 0),
                      ('RooPrintable', 0, 'BASE', 0),
                      ('_vars', 61, 'RooArgSet', 0),
                      ('_cachedVars', 61, 'RooArgSet', 0),
                      ('_doDirtyProp', 18, 'bool', 0))),
 'RooRealVar': (10,
                (('RooAbsRealLValue', 0, 'BASE', 0),
                 ('_error', 8, 'double', 0),
                 ('_asymErrLo', 8, 'double', 0),
                 ('_asymErrHi', 8, 'double', 0),
                 ('_binning', 64, 'RooAbsBinning*', 0))),
 'RooVectorDataStore::RealVector': (1,
                                    (('_vec', 500, 'vector<double>', 0),
                                     ('_nativeReal', 64, 'RooAbsReal*', 0),
                                     ('_real', 64, 'RooAbsReal*', 0),
                                     ('_tracker', 64, 'RooChangeTracker*', 0))),
 'RooChangeTracker': (1,
                      (('RooAbsReal', 0, 'BASE', 0),
                       ('_realSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                       ('_catSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                       ('_realRef', 500, 'vector<double>', 0),
                       ('_catRef', 500, 'vector<int>', 0),
                       ('_checkVal', 18, 'bool', 0))),
 'RooExpensiveObjectCache': (2,
                             (('TObject', 66, 'BASE', 0),
                              ('_nextUID', 3, 'int', 0),
                              ('_map',
                               500,
                               'map<TString,RooExpensiveObjectCache::ExpensiveObject*>',
                               0))),
 'pair<string,string>': (1, (('first', 500, 'string', 0), ('second', 500, 'string', 0))),
 'pair<string,int>': (1, (('first', 500, 'string', 0), ('second', 3, 'int', 0))),
 'RooExponential': (2,
                    (('RooAbsPdf', 0, 'BASE', 0),
                     ('x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                     ('c', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                     ('_negateCoefficient', 18, 'bool', 0))),
 'RooRefArray': (1, ()),
 'RooWorkspace::CodeRepo': (2, ()),
 'TMatrixTSym<double>': (5, ()),
 'RooBernstein': (2,
                  (('RooAbsPdf', 0, 'BASE', 0),
                   ('_x', 61, 'RooTemplateProxy<RooAbsRealLValue>', 0),
                   ('_coefList', 61, 'RooCollectionProxy<RooArgList>', 0),
                   ('_refRangeName', 500, 'string', 0))),
 'RooPolyFunc': (1,
                 (('RooAbsReal', 0, 'BASE', 0),
                  ('_vars', 61, 'RooCollectionProxy<RooArgList>', 0),
                  ('_terms', 500, 'vector<RooCollectionProxy<RooArgList>*>', 0))),
 'RooWrapperPdf': (2,
                   (('RooAbsPdf', 0, 'BASE', 0),
                    ('_func', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                    ('_selfNormalized', 18, 'bool', 0))),
 'RooTemplateProxy<RooAbsRealLValue>': (1, (('RooArgProxy', 0, 'BASE', 0),)),
 'RooFormulaVar': (2,
                   (('RooAbsReal', 0, 'BASE', 0),
                    ('_actualVars', 61, 'RooCollectionProxy<RooArgList>', 0),
                    ('_formExpr', 65, 'TString', 0),
                    ('_binnings', 500, 'map<int,RooAbsBinning*>', 0))),
 'RooVectorDataStore::CatVector': (2,
                                   (('_cat', 64, 'RooAbsCategory*', 0),
                                    ('_vec', 500, 'vector<int>', 0))),
 'RooVectorDataStore::RealFullVector': (2,
                                        (('RooVectorDataStore::RealVector', 0, 'BASE', 0),
                                         ('_vecE', 500, 'vector<double>', 0),
                                         ('_vecEL', 500, 'vector<double>', 0),
                                         ('_vecEH', 500, 'vector<double>', 0))),
 'RooDataHist': (8,
                 (('RooAbsData', 0, 'BASE', 0),
                  ('RooDirItem', 0, 'BASE', 0),
                  ('_arrSize', 6, 'int', 0),
                  ('_idxMult', 500, 'vector<int>', 0),
                  ('_wgt', 48, 'double*', 0),
                  ('_errLo', 48, 'double*', 0),
                  ('_errHi', 48, 'double*', 0),
                  ('_sumw2', 48, 'double*', 0),
                  ('_binv', 48, 'double*', 0),
                  ('_curIndex', 17, 'ULong64_t', 0))),
 'RooFitResult': (5,
                  (('TNamed', 67, 'BASE', 0),
                   ('RooPrintable', 0, 'BASE', 0),
                   ('RooDirItem', 0, 'BASE', 0),
                   ('_status', 3, 'int', 0),
                   ('_covQual', 3, 'int', 0),
                   ('_numBadNLL', 3, 'int', 0),
                   ('_minNLL', 8, 'double', 0),
                   ('_edm', 8, 'double', 0),
                   ('_constPars', 64, 'RooArgList*', 0),
                   ('_initPars', 64, 'RooArgList*', 0),
                   ('_finalPars', 64, 'RooArgList*', 0),
                   ('_CM', 64, 'TMatrixTSym<double>*', 0),
                   ('_VM', 64, 'TMatrixTSym<double>*', 0),
                   ('_GC', 64, 'TVectorT<double>*', 0),
                   ('_statusHistory', 500, 'vector<pair<string,int> >', 0))),
 'TMatrixTBase<double>': (5,
                          (('TObject', 66, 'BASE', 0),
                           ('fNrows', 3, 'int', 0),
                           ('fNcols', 3, 'int', 0),
                           ('fRowLwb', 3, 'int', 0),
                           ('fColLwb', 3, 'int', 0),
                           ('fNelems', 3, 'int', 0),
                           ('fNrowIndex', 3, 'int', 0),
                           ('fTol', 8, 'double', 0))),
 'TVectorT<double>': (4,
                      (('TObject', 66, 'BASE', 0),
                       ('fNrows', 6, 'int', 0),
                       ('fRowLwb', 3, 'int', 0),
                       ('fElements', 48, 'double*', 0))),
 'RooPlot': (3,
             (('TNamed', 67, 'BASE', 0),
              ('RooPrintable', 0, 'BASE', 0),
              ('_hist', 64, 'TH1*', 0),
              ('_items', 500, 'vector<pair<TObject*,string> >', 0),
              ('_padFactor', 8, 'double', 0),
              ('_plotVar', 64, 'RooAbsRealLValue*', 0),
              ('_plotVarSet', 64, 'RooArgSet*', 0),
              ('_normVars', 64, 'RooArgSet*', 0),
              ('_normNumEvts', 8, 'double', 0),
              ('_normBinWidth', 8, 'double', 0),
              ('_defYmin', 8, 'double', 0),
              ('_defYmax', 8, 'double', 0))),
 'TAttLine': (2,
              (('fLineColor', 2, 'short', 0),
               ('fLineStyle', 2, 'short', 0),
               ('fLineWidth', 2, 'short', 0))),
 'TAttFill': (2, (('fFillColor', 2, 'short', 0), ('fFillStyle', 2, 'short', 0))),
 'TAttMarker': (3,
                (('fMarkerColor', 2, 'short', 0),
                 ('fMarkerStyle', 2, 'short', 0),
                 ('fMarkerSize', 5, 'float', 0))),
 'pair<TObject*,string>': (1, (('first', 64, 'TObject*', 0), ('second', 500, 'string', 0))),
 'RooHist': (2,
             (('TGraphAsymmErrors', 0, 'BASE', 0),
              ('RooPlotable', 0, 'BASE', 0),
              ('_nominalBinWidth', 8, 'double', 0),
              ('_nSigma', 8, 'double', 0),
              ('_entries', 8, 'double', 0),
              ('_rawEntries', 8, 'double', 0),
              ('_originalWeights', 500, 'vector<double>', 0))),
 'TGraphAsymmErrors': (3,
                       (('TGraph', 0, 'BASE', 0),
                        ('fEXlow', 48, 'double*', 0),
                        ('fEXhigh', 48, 'double*', 0),
                        ('fEYlow', 48, 'double*', 0),
                        ('fEYhigh', 48, 'double*', 0))),
 'TGraph': (5,
            (('TNamed', 67, 'BASE', 0),
             ('TAttLine', 0, 'BASE', 0),
             ('TAttFill', 0, 'BASE', 0),
             ('TAttMarker', 0, 'BASE', 0),
             ('fNpoints', 6, 'int', 0),
             ('fX', 48, 'double*', 0),
             ('fY', 48, 'double*', 0),
             ('fFunctions', 64, 'TList*', 0),
             ('fHistogram', 64, 'TH1F*', 0),
             ('fMinimum', 8, 'double', 0),
             ('fMaximum', 8, 'double', 0),
             ('fOption', 65, 'TString', 0))),
 'RooPlotable': (1,
                 (('RooPrintable', 0, 'BASE', 0),
                  ('_yAxisLabel', 65, 'TString', 0),
                  ('_ymin', 8, 'double', 0),
                  ('_ymax', 8, 'double', 0),
                  ('_normValue', 8, 'double', 0))),
 'RooCurve': (1, (('TGraph', 0, 'BASE', 0), ('RooPlotable', 0, 'BASE', 0))),
 'RooProdPdf': (6,
                (('RooAbsPdf', 0, 'BASE', 0),
                 ('_cutOff', 8, 'double', 0),
                 ('_pdfList', 61, 'RooCollectionProxy<RooArgList>', 0),
                 ('_pdfNSetList', 500, 'vector<RooArgSet*>', 0),
                 ('_extendedIndex', 3, 'int', 0),
                 ('_useDefaultGen', 18, 'bool', 0),
                 ('_refRangeName', 64, 'TNamed*', 0),
                 ('_selfNorm', 18, 'bool', 0),
                 ('_defNormSet', 61, 'RooArgSet', 0))),
 'RooStats::HistFactory::FlexibleInterpVar': (2,
                                              (('RooAbsReal', 0, 'BASE', 0),
                                               ('_paramList',
                                                61,
                                                'RooCollectionProxy<RooArgList>',
                                                0),
                                               ('_nominal', 8, 'double', 0),
                                               ('_low', 500, 'vector<double>', 0),
                                               ('_high', 500, 'vector<double>', 0),
                                               ('_interpCode', 500, 'vector<int>', 0),
                                               ('_interpBoundary', 8, 'double', 0))),
 'RooProduct': (3,
                (('RooAbsReal', 0, 'BASE', 0),
                 ('_compRSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                 ('_compCSet', 61, 'RooCollectionProxy<RooArgList>', 0))),
 'RooRealSumPdf': (5,
                   (('RooAbsPdf', 0, 'BASE', 0),
                    ('_funcList', 61, 'RooCollectionProxy<RooArgList>', 0),
                    ('_coefList', 61, 'RooCollectionProxy<RooArgList>', 0),
                    ('_extended', 18, 'bool', 0),
                    ('_doFloor', 18, 'bool', 0))),
 'RooHistFunc': (2,
                 (('RooAbsReal', 0, 'BASE', 0),
                  ('_histObsList', 61, 'RooArgSet', 0),
                  ('_depList', 61, 'RooCollectionProxy<RooArgSet>', 0),
                  ('_dataHist', 64, 'RooDataHist*', 0),
                  ('_intOrder', 3, 'int', 0),
                  ('_cdfBoundaries', 18, 'bool', 0))),
 'ParamHistFunc': (7,
                   (('RooAbsReal', 0, 'BASE', 0),
                    ('_dataVars', 61, 'RooCollectionProxy<RooArgList>', 0),
                    ('_paramSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                    ('_numBins', 3, 'int', 0),
                    ('_dataSet', 61, 'RooDataHist', 0))),
 'RooPoisson': (3,
                (('RooAbsPdf', 0, 'BASE', 0),
                 ('x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                 ('mean', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                 ('_noRounding', 18, 'bool', 0),
                 ('_protectNegative', 18, 'bool', 0))),
 'RooBinWidthFunction': (1,
                         (('RooAbsReal', 0, 'BASE', 0),
                          ('_histFunc', 61, 'RooTemplateProxy<const RooHistFunc>', 0),
                          ('_divideByBinWidth', 18, 'bool', 0))),
 'RooTemplateProxy<const RooHistFunc>': (1, (('RooArgProxy', 0, 'BASE', 0),)),
 'RooTObjWrap': (2,
                 (('TNamed', 67, 'BASE', 0),
                  ('_isArray', 18, 'bool', 0),
                  ('_owning', 18, 'bool', 0),
                  ('_list', 61, 'RooLinkedList', 0))),
 'RooStats::ModelConfig': (7,
                           (('TNamed', 67, 'BASE', 0),
                            ('RooWorkspaceHandle', 0, 'BASE', 0),
                            ('fPdfName', 500, 'string', 0),
                            ('fDataName', 500, 'string', 0),
                            ('fPOIName', 500, 'string', 0),
                            ('fNuisParamsName', 500, 'string', 0),
                            ('fConstrParamsName', 500, 'string', 0),
                            ('fPriorPdfName', 500, 'string', 0),
                            ('fConditionalObsName', 500, 'string', 0),
                            ('fGlobalObsName', 500, 'string', 0),
                            ('fExtConstraintsName', 500, 'string', 0),
                            ('fProtoDataName', 500, 'string', 0),
                            ('fSnapshotName', 500, 'string', 0),
                            ('fObservablesName', 500, 'string', 0))),
 'RooWorkspaceHandle': (0, ()),
 'RooSimultaneous': (3,
                     (('RooAbsPdf', 0, 'BASE', 0),
                      ('_plotCoefNormSet', 61, 'RooCollectionProxy<RooArgSet>', 0),
                      ('_plotCoefNormRange', 64, 'const TNamed*', 0),
                      ('_indexCat', 61, 'RooTemplateProxy<RooAbsCategory>', 0),
                      ('_pdfProxyList', 61, 'TList', 0),
                      ('_numPdf', 3, 'int', 0))),
 'RooTemplateProxy<RooAbsCategory>': (1, (('RooArgProxy', 0, 'BASE', 0),)),
 'RooGamma': (1,
              (('RooAbsPdf', 0, 'BASE', 0),
               ('x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
               ('gamma', 61, 'RooTemplateProxy<RooAbsReal>', 0),
               ('beta', 61, 'RooTemplateProxy<RooAbsReal>', 0),
               ('mu', 61, 'RooTemplateProxy<RooAbsReal>', 0))),
 'RooPolyVar': (1,
                (('RooAbsReal', 0, 'BASE', 0),
                 ('_x', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                 ('_coefList', 61, 'RooCollectionProxy<RooArgList>', 0),
                 ('_lowestOrder', 3, 'int', 0))),
 'RooAddition': (3,
                 (('RooAbsReal', 0, 'BASE', 0),
                  ('_ownedList', 61, 'RooArgList', 0),
                  ('_set', 61, 'RooCollectionProxy<RooArgList>', 0))),
 'PiecewiseInterpolation': (4,
                            (('RooAbsReal', 0, 'BASE', 0),
                             ('_nominal', 61, 'RooTemplateProxy<RooAbsReal>', 0),
                             ('_ownedList', 61, 'RooArgList', 0),
                             ('_lowSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                             ('_highSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                             ('_paramSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                             ('_normSet', 61, 'RooCollectionProxy<RooArgList>', 0),
                             ('_positiveDefinite', 18, 'bool', 0),
                             ('_interpCode', 500, 'vector<int>', 0))),
 'RooStats::SamplingDistribution': (2,
                                    (('TNamed', 67, 'BASE', 0),
                                     ('fSamplingDist', 500, 'vector<double>', 0),
                                     ('fSampleWeights', 500, 'vector<double>', 0),
                                     ('fVarName', 65, 'TString', 0))),
 'RooStats::HypoTestResult': (5,
                              (('TNamed', 67, 'BASE', 0),
                               ('fNullPValue', 8, 'double', 0),
                               ('fAlternatePValue', 8, 'double', 0),
                               ('fNullPValueError', 8, 'double', 0),
                               ('fAlternatePValueError', 8, 'double', 0),
                               ('fTestStatisticData', 8, 'double', 0),
                               ('fAllTestStatisticsData', 64, 'RooArgList*', 0),
                               ('fNullDistr', 64, 'RooStats::SamplingDistribution*', 0),
                               ('fAltDistr', 64, 'RooStats::SamplingDistribution*', 0),
                               ('fNullDetailedOutput', 64, 'RooDataSet*', 0),
                               ('fAltDetailedOutput', 64, 'RooDataSet*', 0),
                               ('fFitInfo', 64, 'RooDataSet*', 0),
                               ('fPValueIsRightTail', 18, 'bool', 0),
                               ('fBackgroundIsAlt', 18, 'bool', 0))),
 'pair<string,RooAbsData*>': (1, (('first', 500, 'string', 0), ('second', 64, 'RooAbsData*', 0))),
 'RooStats::HypoTestInverterResult': (5,
                                      (('RooStats::SimpleInterval', 0, 'BASE', 0),
                                       ('fUseCLs', 18, 'bool', 0),
                                       ('fIsTwoSided', 18, 'bool', 0),
                                       ('fInterpolateLowerLimit', 18, 'bool', 0),
                                       ('fInterpolateUpperLimit', 18, 'bool', 0),
                                       ('fFittedLowerLimit', 18, 'bool', 0),
                                       ('fFittedUpperLimit', 18, 'bool', 0),
                                       ('fInterpolOption',
                                        3,
                                        'RooStats::HypoTestInverterResult::InterpolOption_t',
                                        0),
                                       ('fLowerLimitError', 8, 'double', 0),
                                       ('fUpperLimitError', 8, 'double', 0),
                                       ('fCLsCleanupThreshold', 8, 'double', 0),
                                       ('fXValues', 500, 'vector<double>', 0),
                                       ('fYObjects', 61, 'TList', 0),
                                       ('fExpPValues', 61, 'TList', 0))),
 'RooStats::SimpleInterval': (1,
                              (('RooStats::ConfInterval', 0, 'BASE', 0),
                               ('fParameters', 61, 'RooArgSet', 0),
                               ('fLowerLimit', 8, 'double', 0),
                               ('fUpperLimit', 8, 'double', 0),
                               ('fConfidenceLevel', 8, 'double', 0))),
 'RooStats::ConfInterval': (1, (('TNamed', 67, 'BASE', 0),))}

#: Native streamer entries, compressed together; class references are relocated.
ENTRIES = (
    'c%1CLWw+|uwkG^nUN+JoY+4J!LZLx|JH)EJK!Urw{Pr4SBzR!TUgw^B>J}g7S`(W?yFUHt|NDRcRnCf|R`ajFt$+WO'
    '8u1?Lm|cYNBDo2y+3{2|iJDksE38GE10NK&N$?iK8OPmD0+%0dr<EXr6-tPVQ%g%=ov6TPt>AqYLHVlmshB3}_@v>V'
    'ku=^aY1-&x`2E9egFkgRZl_uBG55KE1?)biFdZM#C8^%To#vjd($CXD9Jg6<D?`>z;RNMq;>Du-@>Pa5&djGRos>6w'
    '+LEgp3KbeN7e<LLjf)*)*dE7;k^z5tShr-Avbi6hw5RjdLFqCX)62SOGcJPjXNFqvs?mbuDc*p)X_o{3O5d*#{02?8'
    'R}><H!bu)qv5}9klk?2Q2KDA6e1{(X$h{8j<v~=E3qjORMHd{E^W&(D@~B9y2~NQndKwjBH(NTAFzg-$W1tye4hK(`'
    '^9O0iF9(F<fBpY|g9DY5`mM(Da-u9BPL!0|z!PP}pHEaJ*@^J6S>TA%Y&08fmi2v{56=zpb>F-=ItoT7A2#^6Owr;g'
    ';y6{7@WY{Ee;OG230JB7Jc7LxpK(4Hg^5&$$bb`N&f@!~#=shSa5t>0Avjjy+fun%|3ae?n?s8(?az4zXlRtE8Ry`0'
    'S<V+T1|%U>v9VJIjMU0jBRDSRo(81yka|Lg>ytt&P_c3TEU^UVZq!w|09~d!)&$sQ@>s_yLpT9f&4=TSfeE)~%#Rl;'
    'mPwcM1C7%c3*eLxD&t@e*0jWPxwM3bHj=0(B0bzXb<n>Wq&0xHxj31yllfpV6&tO;{wCpG3%2Fky(S82hYpU~alhBa'
    'gw1xCTlXb$LDeL3H9WD+!sJBP;=MeM`^+99y&}K?8riGNd=l@9I$bgd{t&T(pM4&>&124nk)-G^a`qKCC$*BOkFF2w'
    'l&2b!t5F7DYEST1o55lf2;B}GSt6!++-ql%4Esv#IFR*lgF~Ut6w?tGSjJ(J;zxW8?uhXsQOsoc+;7F$Zt&PZHzz_n'
    '%k6ZZA&t+AnDu3r$y}(iyMMAVpA>ZFHF$HVq{qXiHV>zIl*HJ<1_Y{BD~pTD(d0qXDvwHLFPNv@sxAOWnxUi_vesh5'
    '-}6cua$6R#=^`Ui?leZR)}u|HFK!L7U+y~YD3bn~Ctd4mhTFz@7JXRG@l3v+a8y%~uz~$>G%z%((v)pE?nmXXv%J~D'
    'Q|z>x%(K(@I11J(mu}STwgM#(0?v-BB@IiL*)v$|PLeq^0+y(m3WYeoUI;VAa*Y71F$%I%wn_+euF6(MTFe5^c0_X9'
    'xjpXe7WR0EtR%mjl`$z`*<D@KW7;f}@B8S)eq%ncBb;0bx@6ul$W}9(w^MDT>RWJY?05-HH92i`G<Q?A_8F14oC7|1'
    'SH^<LEfLgqJ@o;B-%V2@*<#tTzvf^wSisE`cGEL+XeONkMu%OJm=TqEL{|3hm-8rrk7a6mF0N&vtT*LfZk{=^MoJI9'
    'YLztskQ^y^2XjxFz-F~42NKVC7n0jS`#8UeEeWQ4DAr*2X9vXxs}8U;R=apu$0}gb&Ao8m`HEi*(JEL(K|k<m_-@_S'
    'gI@{`zr$C55^wqL*4bkY^&J?M{k%egxXam_95}4T+T-PnS5}luE1#Dn?QJtz7dMy6Vcr1-KHypGOyrQ9Vl%n1S#oun'
    '8A_bz-CzT(Nw%{Z*_gT0wFSFSJqcVt7-g%*`cOGO_3BqM!toXbj!#i5wEI{!H*AkQaCMWP*4|iG);_e4!e0|FT9_PQ'
    '?DP<iqVEHu#hVeLi^GA}27+1eLJWKX5dpS~?fCWh@JOL!Yqx+2usg9S+ioRQFf-Mw;PctrLoF6<4q*J)j2U#OV_Zg>'
    '-5+YVYa+B-T{ky!;Av8?JDQa99MjWq2T$-`W^QkRAKJqYeq*?}JzJ+VVCLM09S7ST$?aUV@F+hRt4hM0bwuGIjiCrv'
    '@+9j&2gQva^dFz*lB?rf{)CuK`>*Gj1V)$3%K02Qm-6cM(*1t-*^f7mly^VWTc9yB&o{5ccn^|>(EEY3s47Q5Xh<<|'
    'KO%v~$+Fio`D4US34VK6()bp!f4;i(hTA``uCeF}<QCxVVoTPIYp&{6v4g0}+L^b2uhR74!UmW^pb}=W)7c8XB~8Gi'
    'R~GebaW60Iyi)Pw#Blqy8L8_tg<!cSiE%Q;MMei)(6Pe2V9Gl(Xc}nJa5<YF7n_zBJDd&iaIs6zS8bz-?3miYw`DsN'
    'E;03;cwno-F3HXuv>O^ZSs){-1iBhGSx1Wn*XWB05beQ0(3yfBaKgsUhFxl|(6^+Qx^|Im#*xW16?=2<Vma@PJAVW7'
    'iJEsxt)>5BD4UP(4Q0WjcfL3lz<6>c@a;j|nFKwuz@sU%K&FY>45-<eJ7-(&Sq8onn*U~}sykMSuEVeHnEW@OJ0>=t'
    '#C5^YY$W83B7O7`7~ftb*UUIxZW(bhAsyhat``@m*RlX*y<Y$YzIFm@c^wB&JN#dsjmru<lYtO&ZE!qX%Yz?vJCuoq'
    '59-9`B9J;M5M~XSjFl)q*?N+z?X?Omor8NA6}n*G8`XKW-6$(Q4qgmnd1o&hi@mps@od0?tYYHX1G@j-+RB}o<Z9p*'
    '8*s~<y$G5zoG2+8hSM~X;&Wm)Io+FGm#+eY%;<31c3eJQ`Uz7^oj35>gypTf$f(xS);UrENuRbRgAT!TOxu{lS#k=T'
    'kkauUd>ue*hO`#C{>)-vnQ`Gl$bP#;sw?M~wwq==P?PSTycxvB#C0*HMR+nC0++Hk8UOXS4XtVL#izTjsg>N44LA??'
    ')0(QzqvAGV%yB|Z(HdB7YrX!(-QWWSHFv{W4KAE$?WO9x%c{E@HikkX6>Lnz1U^%4JRU(8x{y$URb@ZVYh6qEPP93d'
    'HB|PTXVMAV`6X;|bBtBj4>}al*=G7~&q-y^$x0TkmH4cepjVdn?6a7}vx^$r8FY3Mk9A03GkbkVXo{igI;On(AT(9C'
    '8;>~L+5+Z(&{|&&_o|ni6|{&zkb2J0uxvdpqNB3%N++q1AqSG!BO*8dOmdTD258Xm02q%uC~Q362x=r6_6AT0*!Wn4'
    'R(4;qEiLQF7`G(l8|BpQJ9rGA>Rwhi9S#)3TB(YTMKd0>0&~yqW{_c(q4Bc$(J|^Z*qy;BbXo%&Z#ExsN$})zY-YD2'
    'IG?acF$s<%pk>?S1|!@pn8RcRSO@hI#bf0#*pEs=vW}$yIEvZCs}xt=hPZ&`8emOr-t4nv2mh-IZN~xVT;g~}k~8n{'
    '2~ZfGOV2BgEP+-$G8NZYCL%<JB`9g~`fo0=3te3x&qp1wLPhbbm<O>8DIqNs^I!s<hxumWOrfJ&7Mi8@iMO0mF5pzH'
    'BSNQB=a^!sW-l~qePBo93$RQufcWLZ&Md+)n-bCjQYa6!_EMCFt&3DQp5IG#(&HmvVjW<#&$p@>*Y!q*Xq}WVfIVYw'
    'z6u{0N_Z7Mmxmm3t5gz^%fPCx_o9&&hA|kzJw4eG*4?CI&kp+IP(JJO!D|9F4eMB_Xc{Asb~Eus(=0@%tZ7uG&cnSB'
    '2;BlKjcu7g_X5~g)cF4U0<j$DkBC#j>~=5drp{6V4#%bp&RB-wJ*9qBTpJ@nir+axNZ{D%FdMPvvf@{<ENcnJBv&;@'
    '$_`+s9TM=Ut2FpLTuzL_*s!e?LBoyEPPU^m+!^PK_^X^Rrt`9$#m)d6&r$}6#>PRmhOJo-P_&7=OZ4v19ozzLk_+o3'
    'krOx7mL2{VB~uM)o5Z+SgEGA+o4=94X#mg7_*sun%J^J}j55PC(M_h=so(|vOt_xod_A|FHXVIII1k_&b?R=aWE%M>'
    't{|q;f$&Nv8dirC@R$Y1ziBd)r^&ct)ml$5;iDZp&1a@?Msar9lYs5rh)21h;0{pbQ)S3|ie?-g6$vL#vzVK=SAg#_'
    'mM(9O0mBgILiqQ@LPXM%*$kJO=X^j0yMp4Lo{=5Vbsl`040Kgd44_eq!(Y?S+V-UJ@t4W)`$lFvi8gYq7h?`#XOI`i'
    'B%v&O)DZffoNx7S%MKi!ybrEv{L4T%A3|ckRNZd8;J(E9C$Z1^0@*3sGH+O+eRLdwGGe04GU1djqWj>_F~}^EZ6kO|'
    '<o`WAtdi4wy@)|>Fs$yb=3cXzZ?^yX+ku4HiGMH5w98)i#dZe5Otzh^QqRF=^yX$OQXg-?D>R1V!&*>9qG9n$!n}Tw'
    'Xr2+N*v=8#>YW`GQS7Mst^~)@es($Ku_S{DHe-xWnZ;<CVDbaro;Mox^#&V{CMn@e6@^G7U2B%|RT|vLZAsD=3PsVN'
    '$vuRN?+%RCe4y5e#KV(ebLu>c50$B2+yr&c$T9b!jUGph%oGgMdwAUFaAn=ud(!Llpq-EFqn@~-l*EC=0G3R>VzhyI'
    'P_~BM>N&8TwF8FNVrg-0^2OLmXkcdQSl17eTv=!`CPY0AuKvAiW&MuV=N4_iCSIqF3uwt51T4z=1#^1fxeGH?=5-H{'
    'Le{ftw1^!AJir8K#*i5ARq!1T6#IIJ#CV|+-rxI6R?m3FPN+f~{IGO{w!1%rtClFVj?Dp>Lg);pO4#8GPNCJ}f=W&R'
    'E8Ey$LucZAg_sN62Tc|%lP<<i=Zu5%Gd_!ahHyMbem!T`HTf`uewXG`sI<~RJ19*HLmCW!*n8YTva-$%FceU7MWd2d'
    'j@g0XhQ!cx;RZG*eoEKl$&(UYbgaIyDHXW(%$@txSTX*_J}z{XXf#f2<xP1FGTn#pBG!2mWmOe(Zer^_h_w<-0@S={'
    '^v+&CxxbG7Zn19>nyF|#d^LJo$~G5tlg662WZY-4Gk$|;NXOerw&u=3Pdfp_gy>FtzY>!U)`-@AP#w;}z-`^=<Jw0m'
    'E79j;hn4<VV(8P7^`-bQldtWLLd)3nF~v&K#)b1$f)e!YuvC=zc4jf%?gdk#9{_*IYX;k6m6&2;l!T%HXy`n4;`}K`'
    '7UrbDU7#00Jox-+0UMf^zcK$ETmKg(cQnRN;A*7hJtF(d!^7X`=Ag;lY3w$=44cW;wQSGe3#iVLpOOxW)i>++=kH>g'
    'vol9A0zN_Oc}rr_{MBTJmM<m~(NhDY0hP(Pnc&0UU{XMJ>zvTcDZZNr4Q~9(A)otBr5+XaVKxgswz0vi4)iyDPN3AV'
    'DDSP{+n>%u^4|qK?lfRcc&`DAtwHaD21Hs%Z=P8QSHOhJYC))0)ogmtfs5{5G@!QQQf&GdKYXVF?Xm`>)=remXP<4G'
    '!pXFSV@ZM0b9MN?g{afEtduC&?Yur`F7cjY5&UY2r8%#!Wdd%|E~dIrg=+Tft(Mt0NmQhW3!T(wa~`;~<t>=jz=QOF'
    'iz~Hq_j&-gj+o*~w*{lhTi`R~^~V<v!aiTtm^n6MfOtMEzBrPhdbJGK50{UmlTYoR(ilLIm}zl8&|^RxxX+U2G{u3p'
    'od+fZF#%V98f1ZDA`ifeUOKpNp^%}(IFl7R4KK=%+rF3Ir?QGCR0}M=aNN$j16T-~E-j}&b0KbjzjTSn3~X)Fl3r)r'
    'da0-zI)zBac|_4c@THiQowm;zcH;ATgmwwH0T-z+%5fwZ=fV$%qU}3=9A2r9kQ*`XxQnKbZbV8+37FbY;TY$yna}Z#'
    'i`k|du*4hseu+<dC%pP0;KCh}f-w-*aejN(4OCAh@+X%)wj|7-m%SarmQdptCA920GI$C+F8h?7=xZ3%HCoZ(G~q&2'
    'C&t;yd76}59U50cw*4VeLNx&!9nW%L%aP{SiJc}1REnvh7oysn8Ga=)EWhCn;a1*|$9QArL^M5vaN}Vs_C6UF1gF4Y'
    'qfs3!cb=4eXlys>J?0qu;5=^wOkuaTIOAf=_-GLq(F^dczXvACqP5r(hnFbwaq?cau5yblJTbOsyvl<-n;x9{>=vCQ'
    '@aBU>EyrRV`?=t&CMY7n8O*Vy`L~caCR*caD3Ku}K0LZ?`(8|+hpeDuJY!(MOndjT^=o08U~3U_J@vkc$esdT;Oz!m'
    'pN}TfNjKs6GA`A9#r^d@?<ol$&YxUu;DxbEnnR|{VrNHGz>E}k-Phkq*=Fmjz+t0CD+oPROEaGkL%C)q=RIV1;74vN'
    '(7A09CX3^6;6<>Uo-<lRVl?oO=*L$hT%U&09*dq)O7csWyX2N#?wq3q25D_~p0H=Yj<*0?(79cUCr!b3lc;FmFtp*2'
    '!|p$pp4}ZIOg>6aLWx`W6KOTw4zUY+peGASInUWyO`XsU%mBke8wEDIE(>2xAS}r(pYexQ@&W4@P!O0qiGshTp3{$e'
    '0}l?NkMaV=6VIXqhJt!L8!`<$k)Y8gr~G@r-nCl}zLYSAwq4GG(rfA1Zid#~x5Do!fcO&cT$`FqUNq_4WVh)7tHwu|'
    'xwCTq(}M)wN^AFVyTb}tp<ZR+BKBUwRQOCU>JICfq&e;|sYDMB@K<0CPq8qVFX894fd&n{ezzOyPCL*!D>pEkr8Cfz'
    '*$~=&hd~oeyqKD5kEXsWnCj~io{BPwZ+Q5VrehBjyrXPD>s%g{jO5)PBC_7SNcH=D_z8!o(>Wv1xYDpeeV~|6@F<B+'
    'P@F$&b8%_A<N$i|6a&5%ZR65x+NoqZd)*XM#|9S0OK^5zE3^s_rk1@OZx~?Ledl;vwf3f<*GvBF)UhbYe<)JC_XDVT'
    '=dZur2wUk2y~kFrEqLmqA7B&pWp12znK}*liWkRyNwwI%hdkGu%=6~Rc-DU!2~$ww>2Q&%S`5r=S@KJG$dv*D!<a%5'
    '6_zezRvBAc>V<MB-VYYtlVZE$=^A&1H7~GA+*LJXy|`=q@Z>EL2GbaJ&-AT+6&ICw2)u2RL`No3q@A04yQH8O1pTQ6'
    '{P9lVz*~~r4LWXYpc>oC0U+7*lV8<_?_fph4|_>T_`DsiLolj`eNI*dvk@s-I?9S80F<>jdh#5A)yHMQ1#hh+w*y!L'
    '7XVZWxD-b>G;rxVkV{oR(g5{SvVC!0ZPall7;^I{jERK>ta>P;2#p*<k&hWOw*8qYFo%%W3oPW3@o@@v-m+<)VLT}Q'
    'ubhJO^afaRokD^*pvr)?JO!Y6Tn|$i7w)IvDp#38)yPQh*a7Uq)RAJb)6|LrS>PIsi%hY&NV3y{*9G2ub^$q)Bt@zl'
    'b#Q)Q{a$2f6u5m{=p+l*igT6!514tw2aSN?_h)X2(Ga{${a4T2&NV)PiMml_sFnRIJOG7a^93B2x4Rnq_~|IQ?e*yO'
    '#KvKqG0#q0mVt~lgo5XbF@qaG3Rt$UXT9C#k}3M!MU^1T1s`Fn6%alGcnc!%vaG%C<IqBtrLpekjbaq2xXG!WF4v4J'
    'phQ|YSk763^PYj5i^lhT$R6Kjr!)IZF)y0=x|{-b_Qx$1u+bICp`h<MZ98XEiCRZ0>sg70uz;>43c~`^BL`b#Nm2Zi'
    'O@sg8ZeU(?gFk|E0AG@8NN%!`7uv2Kdp~CAsiQF`nknM5uQQmY8bGVrs|!{00=VG|rqFes(x=)++c@eS1>kM(UGT_9'
    'fy0w^%eHVUz<I#A?`D|VF{YI?zD@+rmjX7QeJN?@R37{qNM5YxVhmwFIiKM4vLXMJ{)PSYC+0Tg21Bp!kIiifJo>5$'
    '|L1diO*A~u?FqF1f^WvHeUTbCbb`q(;_?J*cDe_yhSMpAs{S04KU%#oV~{|=Z1^E0bH0x80BIWc=u8(OBUbZ$+Hc7D'
    'rO{Xw&HC&d+G!5S9O1ktC>dV!417vxfFWM>)`7R$s{p%1@1XdJ-os9N)hrq=B{cRqF1e-+Orcd~z&(nbq194uY`a<%'
    '8u($fXD3}O)KWQJY_-Fa)p(iiEtcM^(dxfMSS;j+>Mvq|vf-I0s}&{w3Wla+M)^2NOXh1(n6B;shIF%76-KV@5`4rB'
    'tU@ZvsF<^Qo5#%3FXsut7N9vB-U{3si7JJWoGPrFbqKvPWL~msvr<^pX{RXfWUUG&ukSl9nf2H-0(Wjn-)o<W*Kpke'
    't-7z9s>jh`2G?YFyp;f{MX#@`1`nwWu>DTF%sIB&Pm<t|?e8!SFrSGOE&3aFI(*ssn7CRjdgAzkI`ZM~H(JYC-EgDr'
    '&!MzMKDf)&Z3AFHRKW{$)9nbQBRc`s`WeF>U8?y~>zD9nRcig@U*XEVWJ}<cl0!jYw<Y)%n-XxJvD(L^qw^LM4bOyx'
    '28FEU>|Eavv`7MJ$_UtW=j1KhgzMrCZbUIOHI&}2D^EBU&nAkMDf6QYjTbQMMzmwnw7@fO>ocCJzU-J`9=ku&k)jCy'
    'L5cOR3!uQ1$^9-^q^4B^Z?=fXyl3CR8%OJzN0CHeB;`gad`h+(qs*RvJE}@Q9|mTSEn-Kb0+PF)ydPC7(qjs1hjb}k'
    '*?ePYC3wTZ`StS-D18@q30fuK%0u7M6#ZCm<5xmKQ^x&*b%Sf94RT%~;ugd|J+zlNbD9x{tJY5{Vckzx<ce8Ff1y*<'
    'VVDV=W_rKrwX1>*8)TD}!7FUg>{5jdE*1#_?O#VLki$2a<v?DB+lKsFuzFVC{K?W)1o2Q>F@@%#cSE(nuc}9<r%_4L'
    'gh;AkCqy@sm+bG&-D~{(?s0cJ;4qr~q)mD=(gBU$a=|M-8@}PoNRt9G%^U;H-%_qMFt30yeDKLxXZ44@(B4ap)5CLj'
    '-n#W}zaRJd$LP>YB`n<QsItv*T}S!z{|Frl#ux6kq+O%iTL1MoA&YC<2XVbihTo5G)wNfe)>t2xsw>{m#C&X2zHeKK'
    '?!J!CYgdKNqcHV9tkiX1HkX;R=AC~G4g5HBI9NRCdbGfE{vZ(-+Q(6nDRfpYB_27j@?vPG&B+NzwMQtQHu4TrDt-Ut'
    'EiW>hVR(2_X5WKb+|@CPK^tT}W8H<~4|>KGhLTnIe$lEG&jVj@Y80ZnqE+HeIm-<PrQE_c1!S?k)BfbY&f>_HtaxTc'
    'SWALspA!wspw+<o*42%?IB0xvXW>g+kkwfP<HL8idXRga!U}V_Ru1YE7_BL*>6E;OcNl<Y*9yR;(<saZN->f1Nrc<;'
    'rLc+h7adbBxwJHeNPpY<70fE*z1)yutFf9ddg~TF7nMpAMQXn)o14^L9Z~f}<msk3`%y0j6lrBE14;(_T}LT5p=Y_0'
    'dueF=PZizwCd5<n(CK#AQ;+5B4Pf^($l>}vY*1UN);_@oog2yRoHVYYaWY;k8F7A*jM(@?wN^&hyftLO-}GuFE)Hz9'
    'oahcMtL=szUAWbVS~*?}S;x?$V#vx<hc-^(y&)UY7*L44rUXxy+QlQ7$)y;w&GC}g4zd14GJ4X`iU`S>q_MviVv1p>'
    'mziVJ*_+iQj+uf>t9g9#MvZbQkSOQplST_1&}$U}wtl~iIrqt+np!W?9!@afj8(F?_14HK6V0PVf$LFKEnkf9H0RgU'
    'x{TxoC)Yu&-iH1gsk$Zx>tJ#+n5C+pY9F$4{0WggM5eqeK=E4x0rNajm=uaq!f6h%%Qd?~=pvlE@Xa9z`Y-dAlnoYb'
    'Gq33ioS1KdS>4+Owcd1gb~Q?jm*9A|dmUv}1$*~>5{S1YXK+=?r&YCA$0Z$1Z%IO@oz@9$d|Jm{S<#8m+R)YVWDOIG'
    '_vM7@C5_4n4PQ^_OG4^)LaER`0>`3LvhMax^RZmVsc5D{p^Kt56nn<wMO)f!mc;{js1Wtw_@LlBnVz1z$s9NteUI4m'
    'rf)0?TUm}iicuPd0IX{jbFl}*jVUDhDEq$RXQu+^W9k(H#Lb+_cdsf{W|kLt`|Z&z@#5#<!Wu~NWAT7j@n^WCOO-%?'
    '5$rq3w#?2Q-rcz^n2w_&!YqNINp%H+EUU%u=td`-HO#Ew2zwI{rYnAqtySVDn;(YQZ8AQkFGX7qluSNO3|p&aUc)UG'
    'z}=Lr4ZC21s7Y-N%yNX{PrrhGID&_-0IX*7N~t74X$sm!JRHJVQHGu|JhS7Ci;xzj_TqZ`%rB$5P?4P&FXS#szG)0r'
    'wvv<((x)$&s$Lp;7Bx8<06vkF^U?UPKvbiC1lPaSm#q#h!JuGTK#QGD*a_of?5E34=Q9@@54Rl!Q_e6)z=2yrTaIBy'
    '#%70La-Ly+`#4Pp!ttG)u`hJadc`L$&A+A~fmlmhn}P0dP{3xC8K&O#pCIeaHd2Vd{PiVdF0LmFbaiA7+{iBG)4@W#'
    'g^=139*Sii5Cx{NB!s3;IsIB5mBW__inpSD9gH5ezFPPA7TBlb!<3z*>h{JFSZ9A|15&9z|IH1k|Je=r5xvTD)koyI'
    '0lD-cVn_*sPa?mw3nH0}!MhM)GrL@sHV49I1!SQ$BA6RA-`wAr5iXljOTDYjr8MRoyuaIzoDYI59i#kU0j1;a#Z@RC'
    'wP>WVNV2+MCr5#l!IENjT)HAbTo7cKkvESncN{Q9US=nUg<WVFi<Uoq%;x3Vr2h7p^$SNr0z)@U<VqF7JUiYWGciBB'
    '9y7B@^{dkN&f2L2-%PWUv(3ZOrA1aQSDB=3e%`Yi&ymMxwI;(~ZxqT-;sbahoT4!o?5X6K?tNm~*wn+_65q&TnD1|<'
    'kDRZ|%p@^4E#30{uK*k>rvOJVSDMX+lQuRd6py#b$nO(;+XOhulH+pze#e+%=dPZDxNLPM^W7!4;dzh9!3Tmq_1;ss'
    '9&bEM&lpYFJIX=3#B?!T9__G5n*T^|*M4t@MM@S}B4={T%kD~>u!m*e$CdhaFT0da=Sh=k!CYSI4orH<(P7Y2ICK6?'
    'Gtii7=;Bx5Gh(Zm9B}FJemsI*T=vo{zli9CW46e6qBz$(Dr|QT7u%Uk8O%c4J+NOw2kpIpO++b0ROkd!!U$dt?tUsF'
    'xg6EwjTL|?CWdDj**Wd-60<NEvO@bfFH0^Acfgv&Iuy-*IxfYDOQ!id##8<=(=0&ikPvq!$5^V&%<)KvYjmPvV$}n}'
    '<DTC_IayEf;+HJYUF5-F%e{>}AdZWxRyZor#1vmub^}EoO5#u@@<4u$JaiqJ_~=dKLBSwgI2wYBN8J*=WbcBKA~muj'
    '%Psr>?y<WDD+OKODg-H%OfM0<TZ|5#^$4|<-ayr$;|!0Mk|B6ZK;jDd#a$q_ZBG`iE_D7&pBc9b-C8XB_?)VXcenL_'
    '{cT5^9!R|3^i!iyeBsuC9^N#Q)IM&yvz99AqUaBUPx#fTSOYVI3KeS@ZU297T)Lj>e)dbi*Bg#9`wD{GYUjzxqY9NI'
    'ZLgOGE^!lMGke^YUI#=EDw$wv$Cej~XP|4ADT&uh!(Y^OWLyhTJ-O^0%2|uWp`XPNFyR@lvz`@C5^qY(z{d>UoVR|~'
    'N^X}2QrP)%_*@(@g#g>61T3&~sl?2k6I;~m_8s|da6yB)*>g{yK*e^FHt&Za<g*)A6Q+TDTGqvII-4$-rqdPMZJ%MO'
    '^!Jm-_CrHkO^S_~9^yQp^+C+h^Y90>&oJq2D%;SvI+9>DELpTi-5t|-z-25XSi{cIazwe$ofo3sR9v&u_%4NVIJ`J6'
    'M=7xm0l6F8De4_MyRv15Nm8!mF)SExV@C-RtPo{}HUhBngn)~Uft6<poOqPn@g8Ccj6);0NQs(d8r~xx0#3lPKv+(*'
    'D6=DXwl7j$sTnn_e8cZ&{0FpF&iG%J2`NN0%e^8C?wP^Xt;TXP_x8q1|NnO-2eZ5<^}xkyEA|o?0LPV#9<Ap)a<JTL'
    'nnC$}v`bV4Go&gyPc?<hs+h|1Y7h!LX4t+$a;^{xU|}?0PI;Y~-j)7DYn3Ya6G<mJ^f~RY0PFW&7-iU?As>=*CvK$R'
    'hEU)_*1g|(I2E<)sCV&39n0g5lgs{nh{w0d!M;yfX4`~G-)+UOyM9M2lkSZNttJG|T&zm(2ez;s?bp5JL!bh9F<SYI'
    'plfhEE~8@-qFZfitJ;vW`m(i1#vydfOP1@VL4Aq_by}f*F~*-`Qda_J$DmVfaXv>@n{O}cmvV;swvW4PtJe^p!)@K`'
    'iT-2Y^a;+r=zmr7bIzrdnh+Epm!PVCB#0agkM$x|D`+K`0SNoRpqv7R;*Nq0C6S8<Xm^2Mb8e2bR1-h1u4$y|Gwx$x'
    '&#VOYltp|F>{<7QlD=8m7?+BwYFRlnQs@>%E}0R;oF4uL6zxJVZ5u>C5kD>cC`6E<@g_8I)=5?3C#1cdwTb?FV9|{8'
    '@;B;ozMzC;-6iK@tbNFq7kjqUGe<bAZMZA%!|g0d9G7`Ca&_Dgu1%{rQJ2Rp8FV3<%g-m<omb}agV*yaiT&>xN$`M6'
    'M2sZaXGGgKb5cnYVcVdshbek>qs=(bs~BxEX}j*96+4h~?v}2lc6i7FRAnVV33`1>CSc(3(BXnv>!rRbcCZVLLNe3R'
    'KRo$#nN``&<>B%UQ^kfjY1C~v6jlK?rkrf9MlJKJk)A~GoC_NV4BwX*Z+Pi&t3-=E@XhZBX{+VmAmRrG6mJn1Y=y*0'
    'ag4InGg<5qAtC*+QOOu2aEpOmaFrDdIHH*O;&I95$sBZvQyQY*a~}oEUP+(3nfgmc2<}Vm;9aqPZFw$fsE$T7oC!p;'
    'ivI$B8`2nZpH1;XC9Ky%^3?#^Mt3pot~{D~Ep|frCa^qWF4w1^75Y7Yf_!7InaI_LOe7xEzc2DtNI{rG%P~F6(R>(~'
    '2&!iyr>oP4Or-t1e0$KP>U>V4E(GeV;;>8%Ia7BMB)rt!vvKx)^baqmE!0zZFYg|=bMLm@(@{WSc!f5dJ_u{A$@M<$'
    '1qmt8#e`*0N>l-+!2Z0%zUS5TXWx(47hJM$A;@2G4^4M_eX9!jQIM3#Xa_1rmO)r^zVgeR>Q@|!{X96e-x*mag;|4G'
    'qGW18m0L>Yh@I#$rL^XF_FO&h?WKBD|ITJ5+!t!uyT?=OlgtMsLZOpWAeYF}N;W5tmKJ$|)CTH}eJtd^!<&SvezsAw'
    'nM+q*(axJe0&$Zi_$R8lr$O4^Bniwb!L)S8*(qbl$%OLIM#wg^{uTJ>F7;&dSJtrzC3o@o0iKAuL#9V6k>($hil+gL'
    '#bUpgiiqhmko&@5CbdRbVr^W?+h`;0m50AE$g`OpGe8v}1yk-EP*&*obeffMuRWQMLcQ@A*?|g(T>t*6nu}A&VP~YC'
    '5wfGizyKRwXdr>a4*1t*2e30wbfz6WK~Edr&GeF1yPNr4cl^qke7&2ogx2t`+BGZRP2gT4uHoskiiI8-6nJ)JK(2x5'
    'cJ^WMtA*mR<Ut}2tsG3v(3kg-DOjT%WP^I0_DY(j`jEzsj^*jOJ8%JNXanqY`lG2ZlT8IzSYv@;>Ep8x!Z&#j5Mla)'
    'Vyt|}Vo9b2tlD?816#8GM@C@cwCzypw<8Gor_qlim?|T%t<0(C{#H0*Imj%)_MDIq{dVP#m5eXZ*Vn(Q@*!q28DHA7'
    'serMl_*_e)#svLI{ugVYkk8AS{CeSJ$IDWAf8m-e*?b#pxIfyCgU{dH%-~&f0*^k_#ngfgF-M)BzmFsRzsmA|ab>yn'
    'hIAE&j5sfK#d)g<jHYR8zU;LYmm}eM0Uq9t#K>wE;0`38BaKa0$Bzm}iaImV0(znrU{kGvUZe)j1m`Q14N}&oMF|rE'
    '9y><Wgl+~K(uZCI>WCkCwFlWM3(ZRH7_D~kpv~CssUIAfj$p`_mOum;mZBk5jfe&V5t4{zF?jVF!!J7kYp}s5T&N5X'
    '#*K@>r`#rZOQu-^Z!Q9}kO`=#G2mn04VN5G&ppAv)*jyFeq;{m<it#IiO0NAh=n#alyaro#PFOlFLZ6gi{4;@VmO2)'
    '!Evv+;0s655Gsbb0Og1&na=jvA+&UUT=@iL^(x_2$fy40LzJ{+s0i!;V}Q*#V|&pVjcf0^PTcD{3E>+NQcx|z{UC}k'
    '|4)$Csppf2O;gtA1{hC6u_mHCFt;{G)Iu)YmqLvfXTxn!b2e@{_Lr<2%wk*u&M<CflfrU!c-pE1>q_i{=pd5k8vbDY'
    'k4_!Yur5V2g$=E}7PA*nHsR|{0FO=Ac#V4H(T|iGv#+Z8Ys<LMAd3qzgZ-o*#@FTQ%Hx`fylueM=6jVmO5>B@`+XOR'
    '0_t5De$I2lvRat4f)VfeQoy)e1dO&A##2HtR3~_@hISi<1#_>vopXKM?f<68*0*JXX`*{*!%>-(z>miV#jG)^!h%%e'
    'd=bM`XqVinTi=G?Hiz?UE}L6!jiy6!*}8e*atYk^c4NNxyPU7lr_?hqHgv<ku2f7`4M%-++-@&rTtjkUjlAL-Oj}i4'
    '1G<+o;_6UezQGLB97+@MJ89~a!Fi9#+Dk|vfvR#w_sMQpWWA4x!X4orjN*L*I2?0V$MpNtP%PdByB?x5hu3CgS4z8X'
    'P%6ET&JeX(Mvl%n%ATN$D@j>+>aa_N*5egwEjlV!NVY!yVI6MLk&k8ZJ{#kQe#oEi1=jkuh}f{01lKsAUQ?Hrr4|+$'
    'cu~4zhrLXD1^5jrxO*JGHm6lzQh32$X}oUm7F`-01EqS(su`;t16Yh^gvUTsIR=fJdGU7N@rbST%&Gr0$XC`j)e@>F'
    '%K7J(f55592ZUC@LtWuhS%@j9z?OeWg<lRvX#8WdnEE!O6-pr}(I+gW)_YZ5F>R7aF)^KV{{X&b(tliCdu6#fVWc6}'
    'G~JM0%%PbHA;iX&Wu*<@jFi=P;N({-M^u7uQe)hHj+BH=ZFF`?1yC2(m>$lqq|mgD+|g~r-q`Zl2~C<rgRh>u40jd>'
    'He{eIzYnsfqxier_wSk?_ze+;v8nlj2xF8n#pEgo1YhnmA=AA}QcTY7Lp)s4$71Jr4s!9hZ~atY6-*Jm4?;0BaF+RN'
    'vq)6S_zU2>I<V}Xn+{jb^BbCBf)QfI%)&EWQ>-nDNn*U0z1}<)j@}I{l5>VBY!a>;mEJGb`RCxHXTCp!uiIdEI};bu'
    'i4$;?mra>t7RZgB+~eok-UlI#e>li0e{EVb8SciDQ4cbn%Id-U5{$TMVU1^Hf9voADG{v;?ITAqg+?vC^3RG@T=s&K'
    '1vTJ^!QN?3;_uM~|B+1<Ub~Y&RM_T8*}Ohz8Azi$iakm(qOu`}{eJ}^Lh2(S!a=z@DI=mnC7zbkX0^w*EU+Ycax>k3'
    'Nk4!e^Kz4woU!;Qo%(_~WJpVFvxZ#)&_6;y+&WiZ!(cMzruH7mZOsKesrM<ua=tW09Hd)q){9(y2v(@FYVi$gqC0K8'
    '#y8T?l|%6j*6=pI0W1@k|A8g(aB;Gs!^(TVIIz_&(!0ulM%g<91lBGB3Ddz*du7>>ns@dmM9n0Ts~zk%=Cs_X)l^q7'
    '-0Gdd-<^BzpS<BR72?ps7io{P;RH)ubXC=~2i{zbc~5RTg*%<1_+2(3w6vPmFGIhuOL5_2=vS*aOvUa|EmJNBpLLts'
    '1~Nn?nMIfnA)>0^QP_^Y<a_FL<O(VO_>`0b!_UajScFQK>$r|h*@B1kd9++Y>|%rx^rs4J#Or_rcM+&TTtaKZ`GAQL'
    'k3;GjH=+tw*3?KJkY)D^{TJ&Wu+N*^!a9R2m`qNT536C~^FNY_4T1jC8YHbtv*k=$YZV5ka@^ohjEbQh7gYwS^IM^j'
    'h;zP};UtT7e#F}$a#fxsQw-08_>a?2a4TN$lrOx@cB|Y0Z`Yk`RazlAD{E&7SfiD^=8iS~AFwgEL)fUJ8VS5)Srraz'
    'o2Df`M*`8o%;dVjY-@wvRu;z@gkxcT0afKa><AWGmeJGj2YE~06~%F<^_05%4$+rtWpbf4XwKL{-rYeh0q`i7a=8~H'
    'x`N_2u)}5VHGXq0evIGrKUBo%sbT6yJnGuGybo&$TRbB_T{l^w0YwKzkLf}gW4B4JX4{3@*(?2jz=kWm46ek$wPPzN'
    'V4=bE%^?g^)o%On7{|Za88C-pTgJai+2VOb|1x?DHo7sF<HYGyf;=QKCE<eJr`o*jHE9$Pmm+Frs}RR{-tV);Ngm#-'
    '%9AVBD46p0{>GfnAR`OLsC=YqDnPgLMn9D%^gC}=C8uqtiTBp`%|(R+avA6I;bnIzhs0M3_WSOz@020g*JZSe(D{M('
    '>!u9#Itw1pH3IJpTuwG{!C@RJcrBHlDW}>d1)P9F56$f%T@0g1S@-(Jf_o)WC16(?n)91D@K4E8=KLE&O%nX^v`p~%'
    '=F!ptqyF(cJf*q}<4=}vK*nAwh4og;?1dY(>OD&i+j7dKQ&bhmCNY5|x`5RpVuR6lY}{zbR_=>ykQr+4f1_&DeGkh4'
    'qI5WlZ8TqoNMQFVWVL7vun~(<cy%c^7$Wotm9>SyE%2Z++;jMh=W>#()8LdN`ppmo482`4XV&vWX%M`5fBo%}EmX^U'
    '3zaFl>hG@|Faw=Tv0Po|ccvjiIYNY1&82Fg0%JGw$wK{)qtk%f{F39o3q?j9tP(6kp-308c?{>c!98mRAjs1OxA_E_'
    '+IONptMw?&4zLn?ef9h$+zPjfbg(ac9PUf1>BTa+rJ5iPANS{<jKoXR<47Obx#*msKlE-?cMn%5M0+lWrdCR5`EUu*'
    'Tq5&M6%O{`Yd(b?^RF2QX(t*MG{*TO5{@V!fb8N^mjWEC9m?Po?4~}H8K@#F``02s=57QIr<O$onvHLT9bx4aTuGjz'
    'I>33eZbwhexhpGc$|_(}A%e68EH2{FYP_a_f7a+Pc0r8Q8xqgDJ@9WJPyVGN&9z*r%h^TtW>v@6eedc4CEA_A2%ICm'
    'PMfy^Mu%OJm@U@PbCf`s%Is8FA9-ycMP1qh&2IH9-zoNT_3^3oR_t{@g~}4$!E4!<Y4E)b$cbnJfSFp3s8GBmDyvc~'
    '$jp|m&RxsNX*=i>TCJ{|8`;lU7<(jnPto85b6dF)^*!QeL3a2LL)WY@2R4d>xC!D&Z=P7TMpyLf@dNsGp>ck&e`Ix@'
    'x8U}24M81IW;3B`{}8Em?k&vkGBgHNiXj6H{M)+dilh6zu9yb33HVn-&nP;7e`zf0QwEKIP12LgndB{dlSm;ZJg7Ae'
    '8C9*(Th>aS`Ws=B_b8d7jihd^pyOxH@xBqOb$)8xjI{#hub<hDyCz<#{&rAG5$FZj<-N)rLgU)|F7$MF+=WH<52d@0'
    'UFbt(MZMPu;xTx}_@~;L$MkO;5~n2_+>$W;kF;P?YP8l@8P@a+GHIEmP7NJl?K5*2(;P#CHIB+q(9_>`VD0gP?Z&SB'
    'dY*+|LYwQKcx**2U}0YO#%-J`R^y#l`j?9je(@XKZy~aXK#%o{CXc9()K*F?_4_RK-G;qE1AAk9glvjy49(;2-1h}v'
    '4=#=<X?(t#%q+0+rboCO`XEw3rZ~vWJ357!5>xLjiZ4Na9Py;g#u5uQ=69oSd_DRyxT}L5dLc5#ElGL(oZ5W{4+*36'
    '7tvuZ*4Tkrj=eJP^=>)NKQ@q?NSagJ$N74c%(ncy5S`;ou;%eB$Aug|VXuOrp)2bd6Dqkz<cb@OW<Aj`l8_|)U4yd('
    '_eCJUy_3j0K#Hwb;vWv?rpz2ka}wrBee9%R^h%7G*|IZhYzkhTLJQzK28+8WWJ(<_I-iWC?D@${QPhvDAp<W<c+-$a'
    '2N!)C3A$RHb9DXhgf*lCH)1)a^%4on)pIJ5AQ^M_9}7eH4`Z-n4LvOOmdq%p9j1U&MRYCiNIpkE2MGwsj#zrW!xD90'
    '`ZA*nP^x7<C~c1q9tPt|QQ9kg;W>U<JNUNjIA{Uab)MM%6V1KuJ5S`tOm<&Z+H@<8in)WYUDgI#xediRI<Sf^u{z-V'
    '0neG@t9&YaY6glh*%<_eM#lx7i-#n!iuWX*%Q;ZSTcq3^rf?<IyO5VlpJwt)mxl}I=WaHW8=JxVGAX%X>95P|6dW<Q'
    '_PBiS1MkgF`$E9qTE<u7p|cd389IuPKRFOqwTw@xsLFV+^{?s>4%ygjMZFA6vN$U;{=u_JVQO`DXh6AsV^WkfWWaFC'
    'FALGd5od$?jRr!p=|?hE`>g|<>hjqeuC<J+x_dm@o<D|gr2PA;;jxt<3lt7nijLBCME*s?+WRAVj^d}~q+r539z+15'
    'Bvi0rM%2^cn9_F1H5mOe*)}I;?b^qK&&UTqa>`6pqn;%usc90avsct~`DAVsqE6roq6dVH0SmE@{}<2bg{AFzMyx_U'
    '=PFH8GHvzS899SgHXGmfD6y9bL*%6sjy^9$MK6W=4$9r0*Cta!B8MY~OhF>n2Q1f|Vd004n)zQddWPFs<{O<9!HIGi'
    'P`R9JZ8@z>_OY!ib1D9)cYhN1xUxX`dP3VvQ}_K2pWNC1^}mpWK~G+5IZN+t3x5NL`dq#E{%cpj>Kv>iusfn$d|y@-'
    'K89df_>h)(Efl|)-w>G#&2JLV*WOe)m9z{t>O_Cgf~z}J_{EI=J~Ci$-VCv18P86ewI#lGBB$~pj=9&c{0XvVJRaiZ'
    '#<&6Mq)H>Xm`xgY6`*V!N0?cT0n^xw3s}v?%Zi2H2G0UUC!)~LoKReXFe|h=FiCx*f9kAur2HHotb)Uyw%Q@B&fxp;'
    'noIdV8Wk#xhm_m4ujeZ&m$o}ws)-@%-jLrhg?7{`bhv6nXaPf`!Ma8fINu1Y3CREtY!Yv95ups`(euNIB?T^zsSMxe'
    'hN*axjYa)k7~u{vg^te0#*Ci*4~qV;g|m>tTUX!oAo7s^#?39|96SbYWZ?Mj=8j>D_TZ0eT;mAp!wrT;A3I8HSImJ}'
    '9wMC^J7O1Rh0AlXF=$=yYc>7eCWr+GFgo|9<;kiOY;ehyT>})aOD8Ub9O1JPtszpB)=(g^enoi)6RN!?s=<ZxKa4m3'
    'ZTLryqV$tg66TRvw8zmfvF$(Z@eoB(*y#io#41FZN%-7B=0rs7SsYc)KoZmaRJ0zx0(;p~wz;62G}ed?7IKRk?!agY'
    'Qv$nD&AvbIwWj6U7Y+_vaQBNZAuImWl~}(nK<afzlT16pn>=<zPs#ZTl?a3>C%D0BbMqPgTw?&}5WjLYT%#x#WMW**'
    'sg8c5nQ4LSu#8x&G+MF23SN~32(l8V?K1^kFa~V}{v)EbB`E|Em()d@8)4lU0=?usYN@&Fn4`*=3msT0WMtG=+_2eG'
    'j`eyE%n-&3oJAvrI_6voDSd>@+NhtpsUHpeEeRGJTJg(Vmo6<AGQYW(?#eQt-vU`gjd|_r0JpYtzC&8`(^9&@=%*n{'
    'Xh<=H3Wgv1b;rBtcG?=lHX%8w4=j_g*yy&dm6I>Io11Ym8TYnu@ncWI4yD^NMGr7eI$S@?4%dbrJf2-9-#_i~xLrI4'
    '8=ip$E`o8k%d^#&5J)t>R|$d0F|hx}#Z0eJgJ*2sTq(;=n>_GW>+4->Z5z9FeE}S~xak)Rjlkm3ziCrC>LEF-<fS0M'
    '?5Q4MbxeBEtiBzac9^yf(HSAna{JN9=zt44QxI}aj-3s=)LhB6TuWWM2*agJW0y%Kz>;85WfzVyq*UZ2n@U}!{Li)G'
    '%IyD8SLe>0U+U_>&O6g~wtCMQSgwv`%0jYNu%;8XvjO3<pd*`k#bqTNA8}bPiK&+=O3H?=d!Z6Gfw>aA=}pi`uA+oa'
    '|Mw*k;Y<cX2&@ZC_F5kNsN10yWnKkmBOz}R>7$RhyOVb+-W`;qu8I$e)mNGTXR=}drZ04y{?Vvv`InuAWRTZw{Xh`N'
    '9zD7jn+j~JBS$*?ciWoH;X<-%T(lH35C$KLhraXGrov{Q8G&KEqw<_F84U{uG$l9|1shCiO(+C3RDy6sIrSiGVj0fA'
    '&E?^LzkjFHt6`1RFN634kIcA`u!muR{|gU{QV5Hn$G-)c16?s0x5i6Uej%#}?}t)XO}~K>!mg*iLnXCPMR<f(U>^qV'
    '6SnNl=OZ&ZJ@8B2s=n%STctnvs{aJbb7A+*Tar=39nhTBH|t8sVjho+1|n_a0)qsNsOTkkyukp+yZ%n^T2mIn6?jq`'
    'H*kytB|JZZPb><dBJF~2Hq@SODBhwbf4u4AKOdFkchmohQ8~XfuE0*9R2CQODTTjJ=!>;e!r<R%3#LRr06yzA%TeQh'
    'K>ZVH&Bu#nt2e$vN<UCu>kB!Qu5>(I3Ynt2<cm#V&-gF|YEHTVJ64j{dbdw)RC*C6|1a!C7)k0I?^7St2uIw&o<G)$'
    'Fu{D;i*Q~<t^;cL*TOo@_FGRD7=ixNjp9+In=uDZ-sE4^1`c_9T;mG^fJzyWnT#nhJcU;AdtC{?pF)2nFs@_wm3;JS'
    '+_)G4p8fkfGu7o$AkY4MXCP7o)$zeP$rYZOuemWMie_Zd?Z~+~_F~b|*7HZ_;y<HH9l}3+l+i&&Mq}MjO08$G3|qXV'
    '2LEt%Ty(FSz41icj2xIU^pLxy!dSQSSp}NdEPis<nh$V|uUdB|PgxDTeh6oh)LsrHI~S+Z);!;AUtQqN`(ruYAEqzY'
    '2HH2UytG8tHD*|2Wn?pY%fQgJdh@tk3lXg!)cB-^Dc?r_Qn`eD!2jIx(wy)KWY33?x>lMUtI&k4lG0gDBK+~*vVVd^'
    'P;zx>Yd)@zdXN@m$36p8d%w0M-f@n|ZB%Z|BOhv>3!|C+C6EUO9U>Ox(`V)pB|+@g<`cD61d%}fd+1?NA_QDjd62cn'
    'M*qTt3@ep>Mh|N>5V;UDjyyc6Mkhv3=A+e6yz8Lqe~IedCFx2v@vRWZED}YXr17;)Op#<o!SD7$DjFyRvJHb;jd_RE'
    'pT{pk;96rIjq$^GLcp$&tG?kAxE4=9dz!1?(|HJXJFm}~OT6b;{8mSkLN$B#R?F;zV7OUva2N@qe)`Zoi=p>Qy7?Uy'
    'SbiYb!BsttM8jfH1M0?W=e2>Y8;lt{K!(*cC2DkemM&L9=sX~TCrTh1PT;Ax|3y{buUrYnJG%<Vr?jGck%d5U<A-UL'
    'V6E~#1btsWNwo+1%a~1hQBN0Bid%U#nts7YPbM;Wl3bDM%GWXUAm!UXObcy9>h%(RHfl_${7)iUwlX{A*c3YnEvvAH'
    'RNz9iMzEBy8m7^6jha2dA>ySQP(8ff3nJ>}g8v+jFR<I`I|jCgNTFJWJuEIS33mDJnm@2K33v>#G-aOdE+R`-O|b7b'
    'rIYf)&@)ObCKR;C;C*&?!YcP!S10(+@#Q{WNg~5hN9h|m&?jzPhe1<MJ{Fmmm|~&*Bj5u4(!MGewnCwtd6)6mE8)V8'
    'EAYoM{(SGgqu6vqD)*(B_z0q)SHt1sKKou7BW^x-Pb|OJiEn`v#=}s1LsR%H_6j1EM-i&Hs!m)D+u2VMs=4>APVDZO'
    'K8HGrqAkvIF}{Ac#VA{8m`Q6m7VL&8P3-p39u$)^1Vav0?4xXSdfH{-`v!=Xm!(U&j>K2;UigU!mt4f_sNVPOrd)v|'
    'caNuJ$14%R1y}B#GUT1r^cohWfu$ZDqVN1Ob=<0<p({fFiNDY(vXS&7z--KpO;N{xw*guI;DGLmf51J8qh10e>c4G$'
    '8RxD4HsKr7Z{2Q$gwJLZVW7PihB)e00x>#O*b=b);&v}nWfiwuK7uHT{=w~zi-;-H_eQB++esXO){gh`<*TviLbWu^'
    'p&7F(F_X6??1cHKsTS7rhbM2=VcG(2uO{&J_V(6Ak0@u^P=nJ-cz;jBEtg_#3!Ch8+utVk<ILfSz61(mp7Z<KImM36'
    'j+@+Igu79bGv2Z}CZV>~Kp5=^?K2{weR~`t?uhWjKL1pe`9iSy5=?#c&aA`Uqpd(f3bT5_v>#er(O@koLjVQeHpI-G'
    'V+T_VbH^s(o50Qo31|rXq^FOgjlIkM7axhrd#_p4{JgR17mreD=8EthFA$}cP0L0JBYRG?(U~}^4noVWwEo<8N#0_g'
    'xt{1tzjf~tN4Ww7*)2D`8ZxuSQDefWk`mrNlnfT7`|4L~qy3zk-Pj_etLsWnfn7lcnx#EUD&-hM)-Br_;4wm*^7Rtq'
    '1XI`5p@fjDIKYBgx1u(^IkPQ+pMY~p%$Ur|Jx1v7<uqC*zM6uASfeQjYp&{6p_Fu1R#fJk8<C9ec4*2q(!6fujs6~+'
    'S^H};{#7Kym1`~6zkF^l@H(}*IX3d#&U=DV36#ro%Vz1}@?mb9A(uS(i-_t)LBeABA|=-OIF~$gG`b&%vW6B5uF<#Z'
    'dW`lFf<>aXtHf9`Hk1>wY3&6pYa2>Dv!6(A=c<Lrjw!Di^!gDxm{F>m%U%>!f9c3!C#9-Dx3rTo6T{Z>N{++gLed;E'
    'WfnUZqNqMea_(n#x!(AD)~D+N`f<WATrPH7x+m>|@SN(R%6VGeH7kk?PQBEvbB8^c9zNL}%)Fy<lE%t<dAmpHa=y4}'
    'IC}B25E)p`|KbDJj0bAsM~H}53EOf>)OLneVK&o46}@I>*45zJMlE}Bw($732Yx=T3&64R>MHAX_8R=?EsL$iY6uJj'
    '2Qm=I*JkBc1HnV^rnkAQ%zSj@*l8b+NjV}J*W?!D4kdU9qr^mCa#@0Fr<TjIV}=R+Pjgw$A{q9T*l{51;Rc679o&P6'
    'OJTbi@iD~WaO<TUKKENOwi`S)IDe3KL}+KZo$fQ_OYu|Imsuurp~{;m2!tR+XPfD}cnzrpZOIBUZ^Y-VhKrc@?6Vl~'
    'OBOY@GwAHDjb(gDdx@dyI;OmOAwGUzDvU=QZfybc7vB%}|1yS`pOzZhBf8d8@iS^UD`_XRCp%nZ7e!k-1FeK*3i6Q='
    'a)j*1#8~P_`MwN;RLY>0+SZqV{zl{4G>9VS<#k$XHy=Iv^psc_Bzemg&&xxT3o@{B3MHEmW>bhn1|cqxn=OBXEmP|q'
    '^H9pu^bC?InO|C!($DScOPXVI%%)P9pYE;oVcAfu9b+DF7&Z(fb)%U4tP^dPG@)!Xi`f#;Bnz?Ki4JJedhWpa=8_W;'
    '*8P0hrRu!Pew4nLg6uieQHRE7wsC?HN_(Lp`f>XN+xjSe%4CEn9<U2^Zd1p9S-}$V#d=@RuRbP~Y4U6xJ%)cOY_?yX'
    '0mmnllFMxPYCL?YX&_U;D!0Tqe-uXy+`p>ZbvV}FX&D%@cu)%J{H9YWlY&@QN@AhJJC98!$?X{MEOwgO<>CaO%qqa='
    'F$US`yzBZQ<HaR$fO34Of@0=aMFU?~P~?<CuB0BdyBxo&U0%oe1N25TECS&x0^P-XiaHl!ofIjzp$@CL2-u;yh42yJ'
    'g=L8I`pg%!G?ZpPEtycF&!tX(hR12v|BY~AyBX5uq2tg%=OshqW%J`jl)%s`^}IRA8KT3E-zuZhg-{~`@0*Pa7ozt2'
    'K)YPDRkfjJ9Diss(e7;WjmdCg6q;7HRs>BZl#Xb{`@>%u*K_)gIRWd*!U_(hZz5q-9_hhv^FBEHj46vgRwTF1^(~Hq'
    '4pNu17sg+clpi1M>Bw`8)D<F~j=`+GQI*QyU(S6p=RJgVT%b6eHHp-EA{Y7fEfXNL9MRo(?rJ#dVBp~=-UL>tNG4!n'
    '%oiq_6!oygjW9b24a`g(>-y!i+xJI5i(R6wSow<nM^?rQq3AVi*3k;E%=|(a8{;z4Lv!^$vw#)DY01u8jnI0KTx~~Y'
    'hyI7^EibBklNC&E32w^wGZQ2|o!AiOAKden?WsRJ>^$yP$RD}|xgT&wT+Vyja!6dXyv@l<8p8CgL+)tsirlz$G?*mw'
    'F9!$0m~V&E=_4|1f7xY~3ORFUt>M_f8X4EtMtC-Q1&Y<(YR0uJQ<aRYifWV#i5LnQ*I=n5Ca})s#uKF!3W7u2NmVwl'
    'yw<gp2P%AeD<76&)=v+bjb<SmX8-=lM|<=&J@Tv?iwiMkgyFk7Iu%savJmd2!^R#H4e2OvU!+9}nH#8bNHB*pFyi~;'
    'UemAO>KB{x2Chb^f%@!`A~~7O$J&XNc<L9DLL}on%EiEkW{eV|1HSgFQK>c^e&`@>2q*4?sLy>ZGr2;?rXMvJVHmlm'
    'D%SZUkTO3C%m^aU$nmoRo7thg{I?7e;@>hK2D$3kfTU{B|JFg~W83sdpl#dC9gnU+ut3s}XCYWTngIscFe>V&y7O-a'
    '>1>3)7-UTJ!`_3Yjyy=ppLnDgV2b&KD|^gN9nM~3wQw4RHsvJcCK-lwM7+dBr7Vyjsa&|0-RjXNBy09qjnbV+57o)S'
    'deE%UUQQTEI}eeUCSzT2=~kwUtl507eI1P+{`g6sLDNg~%;ylbgWRInT(5!~fd6cZ*q=hDtiQk2XAXz8S1RTAWnk?$'
    'qXOSrde~`vPx78pJdL_PK;+Yro%Rknp)<wYkajwL**uAbWxZ~xC~UWpdVj-ke*4}{Rm@eCGy1VLJ)OxKLe5{7Z`#2w'
    'Co<XhiA;kj+g7cHNRwL@MWKt%<c?Mp16B&<7D4eKpMkxhZc;%Imp>zj|EDU3A15sSBSf&nS63fogk0V%ZeZ$iz~i%x'
    'W9pU`o}n&8k@a$!sV(|o)v}QX5jQTf6Mxsrdz~DLNd7XOYA5XGIsE!ey6DEo6===j_ZiMBoOn1{D$NfB2lGB;**0^i'
    'N*8~+K}3aUuks!jFbN~oeUBq8)dW1<K8PpAUecMS!bT;XiTVTnKbEHdB9^8px%GIzcI}_av*#~BXnlPlxt$eQ?#*Sm'
    'v|T(Y^1fj#A&8lTQ^DjT!EYSMPnv?wjngoqd{CMR!9tSndqELfHXfg>Ax6#jF4@T{QCB4}QF+bJxQyVYbz-R+eO@ZT'
    '6xkHoMd1ta2BQgvly*U>f%7Mr>dF;Uy=DruPP_<obK+J;dGGu5$1U{`@`GgVIyAWo;-XSTx>((=A(Nkba!8-W4N{_p'
    '+QmxR_N*5jYXe0nUU-V<Tn9GE;|1uJaj0Jtd<)AI4P7TpPsOhto)FmNcTumb_FJBGJIlk}a=eLp<r88k*UUglC<|)o'
    'dm~k##5z|-Nq+PeNk}c+KjaPZP_0)GuMGosq67cV=%Z%yN=dB4(Ubk<;R%d+89mWrr&I5d67>2M3>h_)MgfTR1WQpu'
    'D^Rh)jdwvjc?8k}BrnJD5D_qpFpK-aYA3WjruGkRiVX3P$&lr+o>Dme#oaF`VLd6>Pstpo&tbi>Su|KZ2GOv@^OvfO'
    '*-;Sy65r1B4J)I7neDvf!a5n=Lak0<GXChL7O(=QPf8io<Lvue_CU@1A;o#uNM+hbrf$<S$isTirT<9+SJqCGLkNYE'
    '-b`^}sM40RFLJeOoZu#pQi|(QZpS3Shb5W9IFv<-<++fHZww8;q?j7|yGHHD+y<=(<ZKAu8Dsyo=m__LO$jfACO^<f'
    'g4-6j6V0gQi&!6kDUe3#PmdlFhxk5@{^>}qUNbY)m<>2idO<iIYiyuuK7*SgWrTL|7!#a{MpRszy1~Y_mt@1I2wjHh'
    '53Qu}bs`YpQx^>>Q{l$<fU=LjBmSI!d8F1ubfj7xx|>r01Cx~%uGy5d_K82Pvm`A{vB^iE=bAvN1O<ez4V{2m<Rzw<'
    '7}>xsNC#A4z|!RoDPXpF=qiR09_iQa617~Wd*d57Mfkm&H0W8<F9ZwF$XgHG35gB!Mz)zbSTh-8Yb|eQhjFf6og+(J'
    'wNxA?p5By-KPQxKrQ%k#aImdRo*F{S9~%Q#v~0@_+uRK1>?i>nnwJVrShcOm(<3HuBYQ2SN=fj7>$*`ASoA7=fGF0t'
    'uFlz!dwbw5i9-vh`3@<$$*mx#J5i-P`tikMEG=MlG|a@hD_=#;xTHf#E2F5{oEM$~7HDxwu5;YPNg1gnw7iE5=Znkz'
    'N{H)^FCJEHuu_LLP1i$3_lDPMcC+{Wq2dG7@%^D<I;Sna8+6T)_0f=!cfF!vSQY+(>Sz7|2niBC9x9K55y?eRpfT}!'
    'sPrsvIky(@P?4GWXfvhwX~7QM2geyaSAu;G(I=eWSTYAxd`Xl*{X;|Z;5L7gh}azuLtCW4b2k4khNiIh!p+Qxb41o9'
    'cfs@I-f!p7wBb_E1fCGPQlyJ1iA~3Je7D{+MiR+N3Jo2~g9{PVBkH@&OVd}>H*(HVB~+UK>hNP-w*s(NWv!9QIq$)_'
    '1nV7{!##B<zp_=QU^>braX-BQx?xj=f$iB=FON!QFKQizZ1r%0ax@=W7`D>DY6{mxZN}vWW;)T8e_dme^xN(HRjU34'
    'D76wPR@7tZkPIrD>m5C?q5UZMmIJC-M8Ugng(Ee+u?3b_+(=ByGFcM#LQsQ!kRMG;^#xP_Gdupxq%Q7^g`*r6E43{e'
    'xul407JRmji-LL+;#u5NTD8RFTruPCOHAG}2|uP;b7Cq4lp)bFe@RgD{gf(@jngQy%aPUo+V1_CTIJU69qG%ry}(4^'
    'g)R>=4&?jACP`7L)v{ER0-+n`!H-J-Ne0EsYT!V;PtbM9ROoF0Nyfty-d?Iowsl^pX3dut+)v%cX*E1NYD<IyNH6VP'
    '?i#*X=PguW@TPWd7RwwwwguM>?_jiIzXvAexg5fcWu2(g)`&|sUrRQLj6lOBaZ>^@NyESfeWk8ed$2-i9(|&aeyU1;'
    'p$xkXJeqIK;9C-kpP2wc=E2V-VQ(Tca1(_iZ%Ij(TcNV-tv+-qDk$$uYQtB^d`aN?4C+MF19FnDzdM$!uVe^6RW(1s'
    '<Fj9yQL{KQqb~i^SHnj$Dh3@g9N{cr57QE|RU89;GLZZ2+&MC?<>Z(CO8+ng2FE9V#jPO8l+y6#E2N2OalT&87oM9i'
    '+r?p|V5%es{HcVgbfNLJSRt}SV5jkoO>%Y8H>By0djPz&UVGMvAz_5*2<u8fWw4$<1yrDS6oc%Ep?rcDG*B5PSnRZR'
    '!1Ek>@pOl0@!z$?w&kX#X_P9w4{;5K%6;~HbIgGRuBKq1Bm(JEN|LsFcHS6df4#(H)AS~!h!y0JVtQ3Uap>05a2=Uk'
    '<p54Z_yn9e>s*F+yIm~8m?o4LT8=twT3V3%FI<aN8jK#JC^4pwNv^h^guIpljE`2~l@uXtYLU?SM>M<;67V1OX}R3C'
    'Q>oMJB;>Qf_VF(8cb9c8oL>;Yi7eN_H$)2mr@ZfMQXJ;G{3}Zlim+6fU~E6+oHN+QRSVeUoOAf?E6Jt-+t6Wpww`&n'
    'KTP$|G%Z=u)eYyK!{m#-FbIolk%vy6-ys&Bj70Y_zU1fq;Oa1$M3>9ia&_|}1JT#F0YN$tcsD37$W6E$O&9C_mOw3+'
    'm24@=n|Q-A<+>SA3S1y%?^NYJH<H(ei&os{!zwPdjH)?pB1RW79mA!)x!)=IVYdgUG#HhyF5VFB#VG;@S*K5K1OC1z'
    'a6e#2UD<079IrdxX;voW)w*4VeUblCr2kL|E4mm@-BRK#R5`+U{Y5Rb{FzFFnw(H28rr5hk_MKptT~j+{b}Dp?BQ?R'
    '9*$oCXJGI9LY=H@XnBf=;!2cyswQ>o$8|FX$ugJV4s824^A!@_kOBPeiGl%7f-bqQ8DOvCS9Z)%{=YgI)vi;;WJ2b3'
    '9^GnU(eE%FEuZV9L|JpP+k@<>HQ__^c0}L{nz-1-(r`M8LH1yE!F9`_P9B8Z{9$K{ZP7jEq`#3}8^q1pyN)h%Z3Xvz'
    'y2GSQ=}o#bu#(lK!4C7}fgz)CSiJ0`-xXZ*z!{xE1cE59tgMesop|i;Ooop>*qmFdh5dE(U{7uxFnW0AXoPO(?MUxF'
    '4k!*kN|iy+9^Mlw40=4OTmG|Zm<q1C2Rc~$I-C|o(N(cn1tQ~!Bw5H8;g^zcb0!0>X^awT=6>MC`r5Si@-iXg!@iFS'
    'CG=x&Mm50_Qm})<{m!|sGO7~mbIxr~DH6;Mof}fnY7(!nymPAS)5`~ZubfI^>?(O25!BI%ph9msk9Vvp&4|I0OTX;i'
    '@(;{P3inN>)E9>KkxWq?8v47yrWyus1OJnRuuU6Lb8<y~$L-tJAv)6hb=SPy5q8oM%uP(GRiFwCu>PoTmv=7USgv^2'
    'pYrUg_0~nDk=oaYY%M1nDW)HfX0I(!X)tvlTMpm)L-+*#@HEbqc?QLQaA<?CbkqS)Ly&sX&_3N$!)L0!RC!ffuV373'
    'Y3ye7_#?y?Prl}QXS1T~-QR6@!0TC8Zy(<zN<{5a<b&2;0gDe$<}V~QWW4eUeH^MB7PQ16!TM-_JepqQu)Crl>bXWs'
    '!8CBpfvCg;jPyb3L#|905A!R;yk${^=F62oU?)$|4~DJFFL~u<lA;+-loVZ6)4)>O%LYZhKC@cgDtcXy^t((w#~s|7'
    'Fx1XXLo9#z0isu{4;(EfehPyn8$`d?Wr0n~{+N|oLC{lu`B@+*>jycXw$HY%koTH;TP~L0S3bTgi5&(Hk-mk@L9m4#'
    'MD<A`C{Rt)52Lxkwxn6UjplGEnv)3e6$+I5wyDzE59~$G#qBlHcPU%E<~|pbQd{1wkPn_NNy336T+Yv8WrfzLMD!!l'
    'OE-$5ucPhe9biK@*K%LShcRYIE0it_<D8o_$ChQ)eSm8CTw3GegXYxeC(J{5^AU{23*!#~J@58)TGZTe7+#W0AV8L='
    'J&{>=uHx>5+Ie)ekq;@7YH5G-t#;nOrJHTMDtaNZg#9B`dXQ43qW;eF^TS})VILD<mDx`hc$4U>q<u%9{!1*>hOSe}'
    'L2rfgcZu!Q$R<ZV)|U)GMCXrs<bu9r{C%Y&XPDL3?+Dg4b1o9upw#A%4x+=D`HU}6CZ#*x7i7I}2&qugnawwDwQt+7'
    'cH%>xX0zOWoG_~*U3ouYt>v6iFI-k;+sxL_gW)HOxnj0Dq(pRWt!*_b3zwGiCxy#N_E>x2RSIDdDtyw?7O)?<j=Vuz'
    'yxPspg_xoi4UzlQ6tLhW3YNO-eziogcsA}XKEEjA*#4i8lYW4@E@y4TQ0hWUf6={8PZ``Rk7|(<HftB$$F3d{o|i(x'
    '5=UDQW{obGswDQIRdXpr#}7&Df0KNj{WQscE}{FihMQQY3htGtt^;X%VGvB{z)9*^nE)Rn@9nEnKLod6C7@h_t}uD7'
    'hUz>&10*WcARh@;oz)f^t}ri-W2%%r+x*Ckx?_oGRM3iTpXfQ)%#{#u*jE&EwQYZgJTbuz0xw8`uN!0_I_BP@pyK0('
    '(ZCB)y{3gmA8rOJC-u>HY-O-54z8MYpClyF&_OT{eO&tMtUl+q@h-b9>9Wpis8s=NICuq{6gYFm_VE`UQ&D#3?s;0#'
    '>L%DFnAz3gW>Uv(pIO+mW<=#71|AE%6aoJ&S;bkF`=>l`DWho=b9}!6UMU7HcYYHRHm{rG)%u{Fi#2UyMtzDwSg>rf'
    'Ju#Qs+_BDN5A;FM_#!MqM?<_`f%RNdA&6;fAn+lu={XlO=TZ(4-1JSE))v?$t|IXjJZo%PLd#PVZ8|llpDkA>2d3}d'
    'gAnd$MOgcE#pfbFWTIT?2V%}jGVDYK_CY6keXQz`wv^bjmuZ4%&=p2)(R`@x3k%2k5U~V)y+&S5wL=ipAAXrOdfHND'
    'N@V4Fk)WZf+qtp9c>Os&=REKSxcTFZl@65eh*kK$Zwf{kvlqKkZSIlzzIG6X&W8jt-Ym}_W9?*wXJ*0uf;ZT-MxnUt'
    'u5aMTPDO6piJlPnsbuk8%e%bh*Q@{h2UhlDJnXeP{O3Qhac4gOp-FPO?kwjI9KZE9Ri1d%iK;xT>>3T9MptLi>}$CN'
    'yRSNdalHY$1{dC#KZLSN-+Iq_E`GNdD;O%cnP0WqD_frFiBYDFoY{*?Ps{IC?bgktw8TFq`_~PbC%u<jh9#}ntLPmf'
    'v4q2VT99`Fz`GQgeDu;^Q1>%lKGoJa2GEhqnpaz3g)l=_ajV`c{o+FX2(IgV+4)|cGb1a4e7|CU6*vnSJA9|LBl^+W'
    'F_f4CEX2+8^;+Cms97(nU)7E{j+QphrxS4XRY==~2y7Ixr+!iS6<*&Jb-vO16ajK}FSXFctHDrabxd}nrN8r-LLZN5'
    '#`U^5FaRRMIV|5g&c)9H!c!9k^4pgL^0%Q?wStz=TzO-51#|b`j**kI$LL_wT7N(w6)5lr2|vF^^FBHNw^=`MjPx!j'
    'QGp<kUbW}|8}z!(cM!<K_+@m!Rb2+)4?9LNv5IQ<uU87{%v*O0RZB${NbD2b8;cxW><r6DnuUo~aS)8nPG0yh+Uie>'
    'Y#3OUjn$uCymLmuMRoSN?*t2;F+Z3&r=ZUc*t|U1Ted_A9Hd&1a1}pwqiwFQ$X5K40FBwz+80d)Cu*?$WdWL5>$Vdi'
    'Pjh)QL7}QheBp1uzGJbS5%G$t^5~<rFPg8-DU;Q^gQoa^fIR+CVWQ}(tMTZ2a);dUHHhM$6w|<qx_7Z3-w}&@>82jI'
    '@wVkizBiGWM&LMK3&qY-|3JJH)$s`sgv?XfIiDD!YQW!+(e1pI(Tz)?2b18^a!z(kWIo&j2XZ+81E<^{6im)XA+Ns{'
    'xkicd=zacCMpLA0nznJR!)}lTky759u@~q?E6+LlAj05rC;(6qqrh0j$}w?k2U)OR@zLeE+N)HRoM5OMT_K*k(**a~'
    'r5`)++o{Pd@QGqvI0mj1QzvT#s`Lhh?4rUQ-1=mYk9%D|80lSp7CGlg21;_nUzZAOX&v#pRDhtjq6`$y1o?gIx`@H^'
    'VBSTK@t~qqz%<oL1!6yP`k#`4TD?70RjFOg8=p#^$n&YXV7sG05ebvvv=ppDWwN7gO~iJ`UC=?mLN<~K7{X^*&B9q<'
    'M8Lqdn#92mYH2yp65V={jq~%!t?artcEaIW-%e&MPA0Zv(LPwI_1=NN{9+O+TV3$QJjxM1bYQU{Pev-T0x4(o8!_H+'
    '@!5ef+nB#&N-Ce35;#G4d*Ap3KIvSQC1T{45U_@+kwo^38)IDetS!JTg+CU5J@G2AHpWZaW{pM_YxL#jTU7e`pcck`'
    'XGmGie@1p;Ux%ayI8}^GIRz;xEW94qIbCr-p=IWrE>g2t1sl9B^XLa?rtqI{vBs!!FFf@<Ix1pP_aMw&Ds0u!>e|2D'
    'WGYPz1PuAUpPBb;4S{HP!Dg+WBH+}n@(;P6UbUHm{HEqiGm##^5BQliEbvQya<_+sC_VH>8@FBx=+s@NV|PjyXX8Hb'
    '$9#3Jv)UJ_qOA|f?IDqUzD23IOmlL73cPli{vGKdrE~WvJtXVZS2SCdQ()1j7TE3XcGiulDbkrj9w>SZzUME9HsTfi'
    'JLj(56`i|D)|*smHlV88yif;g-kb@=nI?wPm7MA1Ay7i?k(?4r{{4-x<X7a+eH>*y%_I)vZ&TEUxJl;q!pr2`?3MAe'
    'R!bp?7XB$PB3?lNAHU>!823uuY_M9*rngw!7kPb_J=SLSO)Or+tpYi2oEGk+h_8cJzqh6uiyMV~M;VL9Zk=2IW~J`G'
    'QzlutppT>SN~7u(Ajz~+FNtd&H&AS%@E61lb?MJ?Q>8xAe4W2cn{nL}?-jI!mJr3rzO8Ghn$=V!R~r{(+49<P5!iGa'
    'URAVF6`TZ^>X|6S_pUZDLUqJqjNt}NAgQ>o)V|vKK4+@eKJ=OgQ)bX!_u)Oe9>DV{Nzg9d<jRa2w5DNs_h!PaGu`{U'
    'PymALB<7-6N3NaIc#s(FYL&EI6;Vi(GyV?|qb<C3+-*|KX$V7#0;65&&C<J@ud-=>=cIC~C$*+6cA)!@gToTrOP{>)'
    'G=Gw`EykJW_R12I3#S}Rc27?33y;2jyd$4=KU=fuYW=?+g5$gJ=jn~`=XQq}6w0z48mgRHSB3DWeKzNMY=He}%rbzJ'
    'zMo*F&;--fIgUXTTl>(qA5rXD+^QBki*rVG*EcY`Sp~*3H_BmP_cRK)4GNd|rKxp{PwWr%sZia=v>J|Mk>8rKS9A|$'
    '?2Y;UbFAGgbTK<-&#$RMYhYhD)BwI^BRq;W-23z1(Yx`>Yy`TKkpwUnG1ljziUlxp#-_c-))h}QkvytAQRl}K{U_<<'
    'V4HQ~twXqy9Kx#C^THu4m?Xz$YT<u^7;r4&pB#6>pF+glW9c4DceBr|j0w&XCeuH^0+le%Cnw<<#;FFKB!FpjvNt_b'
    'h)DW;{_t2s;+DgONjnZ3Wl=mkYj?)s*|a<8NueeedR+l`P(l_}z!l^L?(W(0Q2}3aCW>!@aK|%ay&b+tT5Umi>_E_I'
    '!%jn$pwq*WZhJ;<GHu;!^w0D3_CPg=a21Gg4N4*U1S~|Pf%!0|(LQHl6|)T`UxMX9D9=U4SsGm4?ljY%&bJs5)+qNr'
    'Q8(l~7%_c%@mY67{f=or)pCsuk(M-{;MvDC@hRTr3`ftUHWb<}y2&IeT*o+Ryk2U1lR4+fK=aA?-Q!{O5b4-XQOj-8'
    'b4bWY+=z^r@Ettxs->M|e3X5F><Jmw`fQ@cNNL^cWrqe%10nz&FAco1s{Ro%12rQYN-8lKUBm;G82heUyj(=l85%g%'
    'wij_p90hh+C)pJ)lv;({Z;yU;8iug9qZh={M;E)bl=6e42L{O}Ymq3J&YLydNGY^!AJnfUU>ct1gTrBfX>_TGLc4+R'
    'WF@F-tOT2hzRr4YccuIxG+eO78wK!B6WmFzgj3mC-by~mAjfvB4qaOkdFALbQcFHNoBQdO^%<!x7_KFVmM7+`@dXKX'
    'g>HF~B+nTT$j!mddbu^~r-%ufah*c)3G&>=pRU{1T_dQs>o$_o(9;r{Wl@3-yFJ%uN3jMip%xsvgz-MXxVx$?e?CDc'
    'XO68(;MaCGl-GThMEN?95!>~R;yH)RdgvcGX15yH<R&}~8%ywt0fl9wdAi#JzqJ~v3tRG|0{HlLs$fmU(r`0m<y%y&'
    'lp4;|;}$I}DJWi*kTmgN?+G8*$KVG*u{^8qJ0K0$gJO28X)a)`3*p34gJ$@>)tj36{v2|A>X6mzv(7e)xQ?E!UW)M?'
    'do$qlM{HnGFdMkR*eV=p`b(#=aKM2H@3>$t<Wkf6H`Kix@hfX-_;f8p2azRR5-H_7Xf5-6nt06j+J=jSsP$nA3=ZOH'
    'oDik_=bM$hNre3R+!TClin%dHai7-5vp%9U6!+=2ZMi<o&5obbt;4qHg(5>>@nTDdfIA|4W-yB+xyZ=vloZNtwHiob'
    'pQfAUu^p-VAS5nt2$h@=Y8*zf^sPDbkL_u*@QFQ5)O{!n*hu+pW7`PrX<cqlm&|C*nau$M)V-a+k7|8wi)sQwjm<d0'
    'J-91FMYc3M!5uNkzTrm<$lyCLbBJCSIJb@g9}jzN{`iCzVOsC)35^;Hz|+DL8gxQ?S}sGwe8lznghm)2KU?r&`ynAP'
    ')$D;8me&RKRTYVy*BtP_1tX-7i2x5^aN!LGI|WHNLqV?Utbm8OB|xkKMZNxbmgI(fKg-E5LX6Qd6=z8r92GE2|5=s^'
    'W4u@23RuT8j!0_1bDhLN936DDoHjQU9zNOc{sH6~9{<TPy+_Z?Y&lxZ`Bo>vPusBj4?{t;34a|#Q@uhIZsm}iKgBm('
    '8_VP>*Z}hwUzkxN(_wNg^NRFRc@YW<e=Vt+00%K#{$-r_5eE$>oAH{Tc4nIorkDEbk=kMj4vmzQ7u)L7vaV=4lHQuz'
    'L%Enac}!t(E$cWfuk|ZjP)jH3$+Q(QfAySyi$M5;m|v`_4+T6^+lCihQX?VeL_Xty73%C|l}!>mo)66p<(F$;v*Rm='
    '>@^t$%(o!o)M}D^B)YL_`;gv{(?Cei0*r4DJf3M_{8#GmonEZk`CQLSrpFqRnOxjopVv9Fsj9zW+YcJ9OAQb#`pYc<'
    '&VsH~hxtlE%GIz|9*bqE?VBp*tO8+DHxf7nvqf2wwqCaa2j{FX?lB8{1!{M>0-SjfbbTks%Dk<H;2$4~w0d`M6Tvkp'
    '<SBHPX_4?!&i(AtgCKKY1WR@~3zVx@ydk}UmP|7WA#|ApxWT#?_7=hy{b04aIl9=0J6SI=-NXJn>|<0dr28dC^k1&C'
    'U~#8d*#u)wecF=IiHHK;ld|8Zg1jTDTf*joHM7MdSJ^d0v1w9>0*hYtqY|1}_xx5{&pom8oI?gL1cg-?{J%F_9_|U`'
    '`kMrDwF9{!j0Ks6Lym(Yfs6{kFa^8T6J0i~vE);AOEcQ7)>8|yi!`;eMU=e_roCzxDY61c=C^oiu3v~y#8`AezQS#U'
    'ZbkJZs)|h>aR$J3X&vJ{_u&u>1;^UD{elujoT^V_vezCmou$%k0pk2*!rvaWPtjU<f6%^5wfC|iH`{b%M|AXLv{$&('
    '=qNr)t9cesK1y#(Rl8?C8{&Vem`vR&iu97P9DLJT@yP0ihp>j!E#<W9?8sK*LkDeMgg&c%g$fyC4L7ATk1yVnRpW&j'
    '!ZYaCW>3bHYn$WoC$r}iHA4`3Rct|c|K+gx=bWKd(DR|(nPkRB&hT+rNVPK~LF%A-2={ta!L$)EyqKjNvb~ai8dV$^'
    'r@7~$gXLF;rr?8n8d~Ux7?32cAzM9{dKy|J!OWKxbX_4(%NMQ#j3SSRz)ORGkTU3sRg(BVIs+Boy5R-WB<x~WOPJIo'
    '9uvV?+wS)tnA3X4W{eN0{YyNr9@FdddYqU7@30xsCKUGQIdW|E0)GU{haRV@Yr2k3f=bs^lyLgD`Xpk^yFQ5miEc!x'
    '-yfUApUsQCx+BNKzk$d|zb&@NxT93+&>tA{d&T9Kq2%C}O23Da7jQ2;k@k@rtu$H98%s~5+o>Vc2g?XdyJ2SLG!jbt'
    'mKK=Je>(=jc6%UVAf$ew#_Myi+)f=YE1nsfFsO>ihkQ@hph_7Rl8iFxeYB>gh<;+5#Q%@Thmw59mFZ&>s^*NLo0~>H'
    'C(78vqGKF5x2*lvov}cCyU0j?p(9qpT;BRG4ls#wd<QTr2_kbq?%IliKQZXbloYGmxyeq(@{HK~408uDNr-75AO$K>'
    'DKJy7;n!Q9QgywEjvaJbo!ww1b?(l9tBba+D4KXtIO+GuUE^${{SuRHTOv9;F6k!gxe7$5v44V0dadEEhD8R@34Zrn'
    'R^`N4(RA$%C&oWy&9CcsdxN6U-T-4ZgK*Zyv|skW;uBt&!}g~v`Y#0Z#sm#9n*2V*&AA=DyMc^Zk!H4?a9>4E)#pCw'
    '>NXw;GSfh}2LkVm|D&HM-eQhdT%8W%OTFm9Cur}c^Swac8PPq1H?xVFyF38S(`>xqER=D^dgF$R*qx2sZU`X!8{Jw;'
    '=*y#Blei7TQ5;oX(@N+@cFU$Nsku;eCct+mU+MqVz!ltvPXkX&12=WsaNtFy3$Wh7?5Gwzaf1ud0fK!nxzRqzid28Y'
    'L5O2>-Ru1lDO-CI`T^~iKxQmMF{8K)=77yocX8#EzKOO6LifxseD~h~vMU&B<d7SQSJFgE1@ExNBtzJNCvHw6q-W;R'
    'yYO7MoFqbrj*&$;&|qyA@PfHvnIL!3yWreHu#XO7Vx>usUiLH&q@edrI9_vGhDd_Si?;Uyi6Z6#8y`T2z*mqZAF7)X'
    'X9L?pyW&g~x5d6w7;@~wq!-D{BRzTe5*oAPAzv-xcFO!@J|0YakpYw*5jNr_D5BN8N~F<;@8+(YAPD)HgcLk;w5}fj'
    'o;_Hviw#!1Mt2GqbRC}Jd<D@2!xWKMl_Cn$nhPovQ6It0zsWAVe@V+Q%GH@JqMJrz&b4!T?{jIq{PZ}Po<t@vxs)06'
    '6&DML5=9iMfcGyEK9tV{*>FLNp<)ufG8jX@Np=sp6sA3@WK!i)h!W))oOJjFJQF-uqi1-mSu?w>C=7t5k0nHuguKEQ'
    't?xP5$*d>>3<WNfjtB(aAf<k~-{YqUUh@grL47Eg%E9f5R*wQ~<>A2cOpxo3_>#X=!L6oNoKygl)65*^vr1>RE_GI$'
    '@%qN;O~zkydK(2A7P*ZHxnpW><vn*=nYMkpcR+1&FEbxvaUt&v`(ws1q|YBO%=Y7?Gf?CPIRaP94LW=6ZuC!cgRT-8'
    '_LiBcKj((p4owifMkJ=Q+N2go=k%6WwUFWKuoGwcfpd%X1!6d2uF4E)QgIw}-t0P+4^>|@cEL1gvKqC$51ql8tN{PX'
    '>06>RS)MZ;{E399mJu{wuSeuy91#iQ6V+^|2(>-aHR~lEhL4?NN7pO{S%1e!As%?P<+7;V5t)Vquq!q!5Hk;mI2&Y='
    'iD!G8AM(=fdX7TqEj8CfLLI#*{^L1Yiih`l9OXx(2`<KN<pjCQ$NOCDG&sqDbD9Yu5l4ZnRGl@ge_0ZVvpMhX3L6}O'
    'tup!=EqpNGz{00sD)UD?o+)=E_I?Ft2F9{NxDK>}ENMNZo@#`;;^PV~Ry)o-<M)WBU*!3APBP4$j2GD;t~WO%pDO$N'
    'QUr5lGH|7ng61;Ez{5#_y?YEtnOvAU)1}EY36{cux)6Uv)u+UD$Q_{vTn98$Vdu5-WTtejjJ>d)LEK5085{UKoYopm'
    'wGiL8jkl}B$^Ta^aw5j~-Y;@b%f%|t9Q8yAXxv+9JfUFyHE8gBLXFK+;35nK5r8vV_YQfHWe!AYP<gu)f$z(s5+C$f'
    ';<U$J4Z_&C0bIo^1$&7j5?tkHlSwoE^cR@M=j6Tt{szv8^s}^iGK@XqkJwnM=EhvG*S-ofm?;vtw;6F-X~t%qNg~Q7'
    'w?hP{a=vU4yyXyQdRr3pvbXL}L$EQe4re-@5yLbtxeuH(3m#4sm0rGFdlr*-w*U&!l2^V&OAgbvFv6yLnIV)Papx7Z'
    '<o>R{X4G6a0v~~99b%Ecwg5DYD#mcWspR39=)zn8#dS$~^yn2u9Bwr&DOFBD;4h#AoL}+?TFYmMNVy1)nn+xTUPynH'
    '4&70qR-B=r1O7+8M@atB&S=YA8b_TdB>_W6B!G8Af_wrxkf~^fWv1Shx?tdMT>C?z#`tZ_G%(u=+?C<KH*i~GU*mLp'
    '`-09{v|BX3wtEzAeLlYDc1tBFBCr-(0-fI<>0)eTWzuxT&4)AD?`a3#yJ|l~vWYKkObDDp9fcA>nS!p3@j80T+#C;Y'
    '{`i6MCHtlHw#P*$^>^^o%Zq1qrco|02izu(O<h?dcxppvuYSV+!fjc7;q8Dl(twfzBCDp9enhrNpX|pAB0B)1if6=v'
    '?l;?S1m9gRQ<Ta4-y$d>!moMrT{6@6I%wsn>{Zo4cCP{#{$S$t$Q6&KEgT8UKrV=T45#XbalahaS|qQrl4g=BGQ7I?'
    'Y}QI`XSr78UE3LZY#>q;f3vJ_pD&<g`cpWp5}&4e04z;(0CI-e73LuhX_*5r5M7Ur>u5Ed?-=Efl!6^K!A(?MV|Sjf'
    'Zg9Ee4<8tlH%)U{V)eRduGl%ZgHmfyo7bR+g*wTW_C>d$Y(tEyHO<}I5dT1dr%c}4lw5H~fAb)7^*Lf>)i>_suRS0}'
    'PNx@<V{*FfEZ3doa|DS`Uq_IA?Pm89vZE3~>bc%wo`i5Ij}%KfqBDl|M(1KIDcBQcWi08ezK<n!IYXkN9!t7%1d1h>'
    '+l*T;N|`)u#r*R{KZO@PF43i4eBq){VXE}W5P=;#2Z9gfDI5}&UGF5ksN3xR8&W!Dkj;QMlaZLIWz0)yQ1DYx7E+YD'
    '0Po{mNvAiO9VqmYKE7s-Rw}!aP5fD<q4{Zt`@)NkW5&I!g6E8BGYXB4RY03r4#qzv=2bRI$%Dsxqf||@RWh|??lLNc'
    'huJObjT;S-bLcvS4>1hWY9!q_XD;Du$x^NH({va_81X`j)|<MJ(+;+9#8X_<M$$hVy;2oeer4TNf$fSy9(;iDMtE^A'
    '-!Ws_ZUmpw*?>_IzW<g{O-g&qACHQ=9=yf3qtZ&FD)o_CeNcYA&&vI_z;h&-pM*k2Uek~3Sf8gn$9_cbptz6}oBw=8'
    'n;(RD+!59_>F3R#K+YJ9)ijWnE1Dm7tLq>68;Br0kpC>?Hk%OJu0#SuWK8B~N>=7Z)_l4t=7gICMHz@p(TLjwoQg#b'
    '%zObm4K57I-ilDuFSFO!3}eomo18#UI2k21sZkDsn5+VAp##jE^Ao%_+;PLGcc0XhQwfnM%T%}d;0R8L*!|mXsEXIO'
    'n87n`VSSNlP}D13Rf)<E(^<bUpvHj@j&SYo4Cvd(IU*0b#`$AVaCr1{x_C^5O2I}^3-#(Fq6qm9AJdmvjg=YfGMn?X'
    '1x;uH3;SO$H96NL7eJ+^Tav>FQ(WlS!_Eq&q}LM^Kt`PwJjigPjNe%=qmWU+HtT}K!FOJ{`OxfO5-6hR6{tj!7Vl}!'
    'cJZ?9WiEv<N#DVP;U%JJ>!8g)YvU{HOPFDgCtYPkprxK_O4h=yL#De!F_>Vd4c!|t>Nds)ha-o01>OodK_(XthVEhg'
    'FU>>IpI;tK<`PT&mLK0-Yrirz^Wj=wmqhFHYQi2ICkw@l9fkwyB&r?S$;+X#)(ym9sjiD}mBErP`5tLJNm%^47uAGb'
    '4|#x+B#FIadEPPEM-T9@YIB`yXAQ5-JYDRBw#f1_{(5{bK54q<(lY_Q(S&+`?|z>|8K&|T_N5wHF#jjogy*_K%-Ghv'
    'skjIC9e8Dgq@q}3W_ac-DHkjOb|SSPuhs+DUq^E0*p>o2W{tDqVlnpAb=A$m{AEy_+kDXcvDN|H{z{5{xn*lS>rmzu'
    '&L2+<@3!AHZXS}bMInsF*K*nuv6^+Kv!h%2XWaIgPg^KPF_Bn1aiPG|u+4_D>N@a|P1c+HL<Vo3rzp$;w~7l#qla()'
    'na<v%{~4vFA&eMvy)Td#Q&wWWh#UQMlc@+TXRGUgM3HCdwW<+g=GL|2M}wR%WF`W#cgPKd`L%>FR$wi4bsU`8W&JP^'
    'eXwz(o7>XIO)b;RiJ&5=8eUf|{3i~YtI|^wJ;{Hv@DGc-|L6Y#RTaMN'
)


@cache
def descriptions() -> dict[tuple[str, int], bytes]:
    """Self-contained ROOT class descriptions may be carried into any output file."""
    rows = json.loads(zlib.decompress(base64.b85decode(ENTRIES)))
    return {(name, version): base64.b85decode(raw) for name, version, raw in rows}
