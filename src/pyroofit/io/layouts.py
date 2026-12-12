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
                             ('_interpCode', 500, 'vector<int>', 0)))}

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
    'Q>oMJB;>Qf_VF(8cb9c8oL>;Yi7eN_H$)2mr@ZT2PMyiNuQC)i1-PgZ0wMH~a|RJ5RCNJ~oO3oj`|WOtq=3V*r{>J~'
    '$0;9daJRa9_YP~X#pLqc5D1H_;k!<rpCJ|=4@LJew%}*Iz;ZtxM;43eVtMf*{SockfOOgrcsC#~$c?#drIN4tngX?0'
    'lrn_`Z{iJ$q~l^hDR6-lJrkAt+~_>l9TmlWJ}47X%cz>uCSr6U(=lAyi~F6FA9mbNrNF4XHSvaM&5vO?$Xey-G7!&u'
    '0(X6O*pa<<$ML%5?Pg^{Uai|@&=dJDMfwkgu%d%;*WL=;8&wQ59$#J$Eq}UHr^ZKAiH5eRhNOX|D{BVja=+Vm5WV{w'
    'mxtpMz!}(iKT#*^7@F=pqPP;Jp2~@r)&05|1I{8B=k{#tF!j=LPtX9~d!%5%6R#9p=QOZau`@g3DBrJ6Mz!lyF`1xw'
    'l|#3hSoGUZhKt8~DOuDVaXi2tn`1sWYlQ`#*2Tmwmb%@R53qZS1Fl;Zb@CwO<~KWAtn<zxEB%ek${=pm?s<5c=}Uz7'
    '!yP7NN-xr#{-vxg4R)A22MifSz~W^Oy;pF|{O{-tA`nDzX<@x=^2lSqGZ{W|XLByC7PxlwfG0LK7(G04G(xxYa-_G{'
    '14_V;Qf1J?LpxH1L61ju%fD6)Q^8etM+b|qLMc%cT@{N(lWAKx!9u<WpOk!?F==p3W0X)e_xu{`Yt`e$MO?;*eH#@@'
    '=trN7YK+CDU<ZZ!?f0I_s0ystKC?cgNH82aH%>vXi)&wb@5zq$RX*Tb<x~=5SIOguppJGJ6?%&~qHR%WMhp}juZzwl'
    '|G+GzaNlG~eqw0XWQyw0(BB0%)zE($_#Y*NZOVw6lS}eDZr8F5(2?fP+s5gJu#=8pc5F&6{bgW)Uk|UX;?@Bi%O&sl'
    'Q=VP5-nxi1QhbHT*0QpZVy~m&RNDd-`V$+n<?vU(37;VDp2mA=mPYX(99sV~9d*Fd5Tu?ov`=@`;E`%CSzK0ED~+2i'
    'g<Xsue}LHH@#kFcOh$CQd)v(xcs;A~<>MP<fvleLe8AGBvDn~f{zOtk#w)MT$DxWLK~L`EtheHeMN;!Dc2g8YJ=bU{'
    'm^y*k5S5sKIlYkjkSkX5``H;{-ZH2{^XbYTu#-pV2gBB7O<sAKq-dHGB}JFz6tL8I(V)oJr<co1MX%$Q-pkao+}@=N'
    'LG9cW#PWykAbQnW-_~Se#}HVue&lOi7TCDxi(0591U=Oj9|dx<evtR$=F!&CIghEk;i9=+>H1wk>@c{C^xvFW2)4jM'
    'RG%ON0@W~mGn(sf3cAJ9XpWGgIf)Qop+LE7nM%!FAJ20RZl{yJOIl-9*Lyx8wdGw3`QYg~op9g?m-D??S)ny55&ekt'
    '()GOP>*zZ<8`#i|mE70yVvHHm3Z>{ljB|13=%T2)4^R!COX(bZz?>X@hk1x-+=H=rVRRMH^K7)!qUN^Eph+@;09m5;'
    'M0(Xei@OtQ=T##0Tu_lzOZgg4we$Wi-E8Ao(F>6w@oTDdFQrOF{hi0>hrz7FE-Jt(v#&z)Cec?(c@N&#Pq9!NI(8`s'
    'y%FBON^Gx2HaYaN-h>|_I=|H;7w{%x&np#K!?d<~MzF4%apCY9r8d8H5N*cvM|^=YDc#YImi4|Nq(b4vY`$=-ec6V!'
    ';#YZ^^<r~9VHQQY@^-?Siy5O{xGYUK>5Y#E!%yV1`Am60iRjvD%VJa(F5ikD6fVb^Lsi486hb0Y_^7YEf&IX><qg{6'
    ')oyOg#T2z@h+M~pfCWwwu+$xw))GZynV2j8_@azs`@bP4eFt@2Ok0Sd)Pa`%^rD@fGPss*)gmWs)}~#D&MPE5F9d}J'
    'fwmyb8l5mzN$h>I>QIJ`S4r%@lYE{1Fv<U3K=*5vFtK(O+$&jL`BOOE55!-<N$Oe{KOc48+E=B12yV_wK)HCO#N@at'
    's`Gpgkf>0DyeCw(mz!v~!Yn_Es#5lBaziufjwK@zK`*v_qUT&Smx91yUsBN3w*C%zVw~;!HAsQaYh)nW=I)$U@o__F'
    ';B@3w*F>WaHT<Qc`smx%BG?vtN7b@RkdkO<KahhyZsqf=KJP8#O?F$-Wt~+~s{-0^@Cr65aOR5b<D>6WQMi5kIIT!|'
    '9q5qE^lWo6$-}0{%<+sFQF(}g$DAmH!G8-DahAp2F$Y}AND9RqUvGd{ih;|W-?)U$>tuPgK4|-VRk1R|9>pLmSf<e$'
    'n+q-OP-8Ot%3jcU!z@BaL%bf%y3ffV#I)5B_z>9itb>_xNt+06`l3v06YLU4p8O1+H99Gv<*AA`otjl1Emu1WrtjK;'
    '5bj_>So>7T>u_FWq8#W4V$Mo3>|`4DK_~dvXxS!hDY0iS-2l;`BZS(b`C!c(5)QQiVhQ|wjl7&}1tF+Eq?tB)*iuDG'
    'WaZLG&`{;g%vfhUzU(V!-}8I8`D2Ww;xFD1tMK=}C>UkToN%Su+&%MsbuSF;cL`*oQJme!+KDjFOar?)Z?Ni(LVnv>'
    'UBHp;lH9hFUBUld$>N)qcX7q9mjC<%EBjF%_FC=#`6oJR@A@D#NlaGl#q5sbxAvsU6N}hUm4}sGqoL#QY|op$O_zXs'
    '%VQYV8=z}&;*Gg|FthNkcC7p4bBVEnp+uPZWwW)k=9sP+Wm=t6Jg@Y$d@j{)-E>k<{$;X%ouGN#)!Z_y({etG-XRi8'
    '*smtEyb}Q4rO4!?mwrLr&v^P!Tj$_MM=oPtZh#fS3>n3(da3k_3-v9yu3fY9y*Oir76kd$Vt*C5H)nMJmDY~PwY6g)'
    'F$cVn7th!8=E8!FT3-FCw#5jvv^hQ%hpVqb+Af4)qY$3_LFHF?eV5evMr#uU$k}RYp^I08p~${4nYF(1mB$pkKBg(x'
    '?GV5Khz#ejd~18pe-scN8z_+9XcEX@hE~=KdQx}hjhQ9P-G4boPE7BkgLQLtg+MA$;CB*!KArA)bO3I%p8pW;o=~C!'
    'K_ES9(E--)b{fwhko%ElbikDz2H+3dhEcJKiu+be1$E}7yM?MI!*e9|3GR(~wvulTib$G;iIxcvj7^Uo_%K@PPs>?1'
    'uq+#`J-m41jDm}5?{=OE7Cd5pFmqNxpY6ALcxQLf6eVzwYC+tQ|Im%LIzA&?@k0VMW=C_EH_>*~VEe-YG}Go~Cqka)'
    ';(CliRgw6@*V4XYv8@sDimCGGqqWbQ&y5L_d36O$u|5fT{Gq}`-dj`S(RXL}*@HHS;;$6bAo4HIVn4nu7WYz(SK!85'
    '7eo2pL}D8L!)ztw+l$vb;-$z79|u9mESZ_{@d2s^{DzEf`>Bj>ObR`iIG2)hvST9i;SM;Ei#`}Q<+@TZ+3$tCel2p1'
    'kj3Hi{G*JfNZB-P<(m6#KLaAAoF|Rbm3cGA*?J(t;0Y)IP!glSXvxAcF-sd+upjZ!<+<9kRFxcKs2g1&p1aircA13_'
    '+w+@=$tCddd`vj_&lFR0R!LOp4G5WeiQBtg69GQvaeQN>H~CrQoFf@1$qm;o6<AX*q;{zQL2pGFD1r&_yXJWwh3CP%'
    'jT~YDMX7*ksFe!De&p0&B?Gm5daBA&yP799kvx&dQ+2|&2Z18vCc*wjTZGbhOI@0XaobJMLBN7mC*wDS-eEP1V7*}h'
    '1KVmG13##y<UmVw>xI|$k0ZCD<JQ;-hiiE{nUOe|=$1wMV5!!72LkhxNhobz0vhuuhWX&0#R9xDT#^+?Iit^r@rIKZ'
    '2gYn|{)#CnePl}D1mW#{;S>0vb5)jzkzYc<8YYJl*)L&?a-DZQ4Yw3=U;K5)%D~zfPc5q@5>c$tr<-q4>FY`@OnBcR'
    'Wi|g1*#*7|N)2$T7?)xaQc}F}uf&Vp5%ZCHX2!jQt8W&;3a`r?`T?3L{O3!oF{<1P4}Fiel9<%p3p0lbTXm$o@-5cs'
    'QUe14L$2pzW?gGtAX^=<S!>5IIJL{%UGAq_ZX_YUsX5(<r~2>%zGn?-e!-7#_K*~%hn{HT)(ZX?b(iVTnN;%AQ4jcI'
    '-Wu0l?($UL+JofwkjOsQq|{udnR9paYr9N;kMxkzxx1GhlJ)8<nyrdSu;`OF*zNAJ*Nn*t(wRaYD0&V4&M$~I5~bH?'
    '&Rwe`I(OrYC!x}8K$SN+p$68xF%|MtT@<A&In&WiqJ-K#IVF_*`;D;VN951F9A!C9B@W{+Q`82zaaw!fWpZwKY4oVo'
    'LMPC|KLkdk76kDAORk4;tJF>V%jI-(iN(EP?X&E*G%`<O@hV{voTK`2?n;RGI(YSas;aTLQP{PWv3T^-x%GEe>i#oj'
    'l9da3KPrzjsxA#lrj>e0T;s5YViWW)h#S77KFUoMdPwtirkOV5I!E3k=t(^(ijjR;*HAU9sYtHYPsp<6^rJkm=~kkw'
    'XrrR-B$(<uNym1M7BE6J#A1vQ2Aw~lxUbZ{TCY9MRI6U~n)?%`-&*zHJ-h0|^C?Nt&Y$GUjBB)}A$j*^-1TC*^>?8F'
    '1ldW<L9w=ME30!OG1}!aVLdCNkO*h|FA<}qpE~YVDdseUAVq-@S9-IR?ZsDFx4v>xIn|R|)#uyL{U^X-iSDFNUb`FL'
    'N!sRP%wv0HfysuFHYT%kj&BQ(zP`O9A9X*Q)5&u6ue;#*Cj5DPBK*18A_j$`Y=;I*$L3if{E1IzT$lB;*TyUZIO)4F'
    'RtS!<mm0@0h+=CO-1NeVT}xQhVrOyAsP6g%W;ZRtc;-Sm4D6mx0k=Wn62CAt53w<RSDy;jyiBuhJLLI|DRV~mP#Uk#'
    'b{}KyroofhHhp|e6<P!Px}gT}B^%*ZwBg>K_qMVfX=WqPos1-av9Pf=6ICpLnKL%<DqB-L(RkvZ@<i>|C;C^?$-y@3'
    '_)~{)DLI5?k6Xhbq)n1zGkN2`gBY;QV;>xM(w9WU-6QE9Om#Aktc-E)E#ypn{|Z#XI3JvZM;NCXbdm(7(av7<Od%ra'
    '<N3p54T)R!Cnjavua!md%(T@Wg{G5Ezbl2BTu{3LZli<@s(>rV3tXM|w`&D_!I>z&0m2>kl=ZavywhS0z+(r3PAhgC'
    's05vE*6G62a+7K8oFjjpr^o%}0K!!u#x*E~=oPRanF8j+m_qxUiI&V(lza&k`@tL+9%U-v@^+<|-ek7H$dFFC_sN<e'
    '>&D2*!;6o)BkFfd>!Frwtc$dyxj4_>r-_fT4re&HPt}3Ya#R{jyu`JQ<GS`z;|=CL=kzxojNdIDMh~$P-70FijmiuX'
    'GLjb}BPMhM4`{WtI~gy9_mMquM)Y2*s4-Glb-S5?fzyEq;Dwh4URsv_h?s$zk~Srkn2avsj!KMu)-7Jlqv#9`oND2D'
    'LJ~)TUDgS9NeG1|o&D+2FOP#D_H^`uIQqzZyOL6VaP+_+d1WmUwCR1lf*UD`w(XtzwFFEfa(rMg@H6!e6;^0BknW5G'
    'RgD&4GtuW+?{P=c7evDaTf9z#e;VLUa>VV**79cJP6j!;Wna*>C6QMSPeZljv%RsKY*??6+JND{1<>+Dy;Yu;U{~mt'
    '7fJH$e!;ok<E)2Up?->}pc~aFB%dJ9ZT#uFZCq87db(~yDGfa-pjqZ6=&;LuesmP8&=Tswp^F=D6O6ga`r^kEv~%X@'
    'vH;$;wW7T4qa@1bfsEL;XB5vlWY$Cfz%jejz$O>rY1mjolnf{=8_rUlE_l~+s4i^D4{7l6tt4$pMpJMzWaL{^tdttw'
    'srxNTFDNKp6_+&eVDAYZdyT>mfMR(T?^i$?jyuKdX2VQl%@b+IlKn>Lxz(GP`Q8k2e7+#7*JJH17I7UtTD>IWK6IzR'
    '=?`1MqF`2VgRx~e($uF;BfTep32!@KF630z`_|O09PuM-Y4~t0gL{!BT@oqf+h{Fwe2To!_gV+@xTy7E^7r@RX&jS<'
    '+{c^Md65YD@wqAZ*c5YPjN(46jix<BX(;Z~P3!G^H#eMkPc`?Oya$R5fyIk1Yyx2m@0k8HoZ!Mkmt9gQyVPnRiG8Zl'
    'FpqGg?t_rHydhYyL#S~G#nPAN%s;lL4f+Fn8n1a#7_gS|+s2j=+S8ico-UZ-iZh%22B>>Gh9A}Z+!odOg({o2gL`mW'
    'go<n_c1+l!kbT347?8ntVCE3LE^w|F27Em1wfW-{nulq<rzbRGq=BbJ#C7O|cJ*Ak0`n2)#}gW6y!>>|hwyz|V9J?2'
    'GbpZT^;H##omU+2zXc<tj|l@0pnu{G2AqN<oWTHBwwJ&|+>jtvfudf2JWJ==`Fxh+L6{t&V=B(lX|R>REPd~?Oc>)i'
    'dzZjEz7vR~_AA#(48+j^ThnfJLE+&ee)A6?*YN01j_ECWW~Phba>h5?aemT*-G3MgqD_Q$5KVRI2;9m+Ie&_Gurd~%'
    '%Rn8>V{~GM^>mxbHqA??hsudiQ24flY62X@a5>F5@frv9$LrCGpR}jzE7MC&d!*KAoI@jZ%8PBaN%19bIygO5mz#1h'
    'Gv^_R#q_N0xH#9&a6#YN5qG+!i22L!xu*z(KZyCos`@}6($!69&LwmbVou~U_FJINUPjp@vE}*T%uv)^`zlT>ZL-&7'
    '6fj?ch*QgP;-2Wns_#L1Lrw=FJ##R=9q@Q2{?V`0;oIG4x&5)8mrRc}C^NZ)uQsc3W>fj~f^FaHxDM4vu;@>>0NCl5'
    'LJj6CNhw#uT6ip)p*Bydn9~x3NnJ?b6wDSyN!ohV^zZFcdemj+cnNBEIsBY?9&mgm$I3jdh7i{eMOwYvr-|UI6!OsR'
    'MM@;Rlyg5jUO|xAH-aTQy$h71o4+8v0&nR?1VZT2ad3lmPV6Ow&-=h?b+VOwJ!WS;<YWi?@38Brnn?FcjOagIXTf52'
    'v9bxqocypQqa79nyvIeKR|R=TmN%r;0c&RSd#<u`kYZC#Ap$IV*@sGKV%_sgZ9TWd&SMT4ybutUA@Kk1bg{oBkZVs8'
    '$mKTVhA`4H3x^yBMFJTWfME)D^-6Zwl<qB;ti3fNopLQX7rRK4OKVu!+hE$Mc99}0fMkC2$Hq!Sgd)nK3sMWW5xf-D'
    '6R0XSzQ-8=*QI%g@!ZuR7znnNW%CIoiWpU!L}jntWjYIm%L2ss@tD6nXs@ER@b;j+r*c=bAve>oWrmf=(TJD0<M1Fp'
    'N{e~wS3XKlQ&qcXHXRUus+de&DvFf_^S1X+F2y5@3m(EMQn!@TuCqgHl@IRqIT8A-_7$Yl#wuY-rSD(7C96hrGlXYU'
    'w9TH3Dc3q9Vh?7|E^3A#^s3l`@cheW_02d#m44-e*>@*1GIECNWg*qhjHL4gs)umeqY9*qh~dR7<&g1G>S0tdV4P;|'
    'yAGBg9h!m<?qO)b17bjuxQ48?Z1Q1f;W#r}l+bmBKrNrR4lv4j*!wjN0z%55D^^M3d+!XCysNqgOq0aLu9lEf7r##g'
    'XRO<we_(dY4Vy9AqxLWHyt+-==k+i)`JZ7kA`K|)(Y0mS@(KP3mJi)_Ro8SC83&ZEsVL#}clAj`nP+_xv=iNkQolbo'
    'jy;+eyu5Xe2ET#GNIfmK$hf0a>d;q=`K{ve!%%W?OQoJe$!Wp^Pb5Bcp_O))bH>60>2`7e^}*5t)2f@9Sp^BDeMt+<'
    '>bo3+K&#akF%VL}P+j{REH)FHX2mmY75Zfn`H<_r)Tu(+fh40$uilETs)&A~>-hg7@}VH#amC7^0abHG(9KODpA%*5'
    'VbL)LoLd&ZbZ5*F-!3xJpXi8{FqfD9i#<%D9G(FT3xdcTkUcje;7{~>G9|_GW@f^j(HtZ8KEvEWR1#v^`JDn4FVW1z'
    'WBBowr)2F_M922q&Gxpxlsb2(z|}?DRuoM<DV+3M<gT-~(0+-^wk;W%9u}1b>plx)yS{sXOnNM#j*dkJ&<@`FUR348'
    'SXL_4C!836ku^WBp6v~)g7yX&vl)c5R;H!d|4NK`VFufuGU&e$&>IzW<Z%4+5I6f~`0NHUW<;9VR@`+KIaMF~pv#+B'
    'IKWK&oh}Hx)4ppzQLM=v&V)K0#;1DG0}s&Nb^B|9ygmH#2;R)ZtFB@nI8W2jntP*+Q`QqRoW$;I<aR><;cs+nDWNa-'
    'c1_|o3`Gc3c}*#y8<`E8JSAsB-W~_v9leEr*T5Crh7SWzNdq@^T5#Zbr3<jy!tAIXJaK~q(E);eFuu?}$cj|I;UL7Y'
    '*^Bmm2^TG03H^Zfi$6V*p_oxz26Mn>sk^vzOkG6V{lQ!27ykBd0NE7`HFC&}#4BlXN(Jwb&Ll(FfhTTGAf#vd)IITB'
    'r<fpv`?irqIM6_K>i2-TVd(&OdUe3L1z{f@#zYI_Ze`Kc*^q+X7vXq~O%WmqN*ZnNv=c?lG#l$fhrmnAk`Lwekh6kq'
    'p<i+)irZjcDGb@RA*Tn)%OgE`_!1hk4d$!=@BabDqkAv'
)


@cache
def descriptions() -> dict[tuple[str, int], bytes]:
    """Self-contained ROOT class descriptions may be carried into any output file."""
    rows = json.loads(zlib.decompress(base64.b85decode(ENTRIES)))
    return {(name, version): base64.b85decode(raw) for name, version, raw in rows}
