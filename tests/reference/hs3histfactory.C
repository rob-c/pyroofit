using namespace RooFit; using namespace RooStats; using namespace RooStats::HistFactory;
TH1D* h(const char*n, std::vector<double> v, double err=0){ auto*r=new TH1D(n,n,v.size(),0,v.size()); for(size_t i=0;i<v.size();i++){ r->SetBinContent(i+1,v[i]); r->SetBinError(i+1, err>0?err*v[i]:sqrt(v[i])); } r->SetDirectory(nullptr); return r; }
void hs3histfactory(bool free=false){
 gErrorIgnoreLevel = kWarning; RooMsgService::instance().setGlobalKillBelow(RooFit::WARNING);
 Measurement meas("meas","meas"); meas.SetOutputFilePrefix("hs3histfactory"); meas.SetPOI("mu"); meas.SetLumi(1.0); meas.SetLumiRelErr(0.1); meas.AddConstantParam("Lumi");
 { Channel c("SR"); c.SetData(h("dataSR",{12,15,21})); c.SetStatErrorConfig(0.05,Constraint::Poisson);
   Sample s("signal"); s.SetHisto(h("sigSR",{2,5,3})); s.AddNormFactor("mu",1,0,5); s.AddOverallSys("acc",0.95,1.07); 
   HistoSys hs; hs.SetName("shape"); hs.SetHistoLow(h("sigSRlo",{1.5,4.5,3.2})); hs.SetHistoHigh(h("sigSRhi",{2.5,5.5,2.9})); s.AddHistoSys(hs); c.AddSample(s);
   Sample b("bkg"); b.SetHisto(h("bkgSR",{10,11,17},0.2)); b.ActivateStatError(); b.AddOverallSys("acc",0.9,1.1); b.AddOverallSys("xs",0.8,1.25); 
   ShapeSys ss; ss.SetName("uncorr"); ss.SetErrorHist(h("ssSR",{0.1,0.2,0.05})); ss.SetConstraintType(Constraint::Gaussian); b.AddShapeSys(ss); c.AddSample(b);
   Sample o("other"); o.SetHisto(h("otSR",{1,2,1},0.3)); o.ActivateStatError(); if (free) { ShapeFactor sf; sf.SetName("free"); o.AddShapeFactor(sf); } c.AddSample(o);
   meas.AddChannel(c); }
 { Channel c("CR"); c.SetData(h("dataCR",{40,30})); c.SetStatErrorConfig(0.05,Constraint::Gaussian);
   Sample b("bkg"); b.SetHisto(h("bkgCR",{38,31},0.07)); b.ActivateStatError(); b.AddOverallSys("xs",0.8,1.25); b.AddNormFactor("kb",1,0,3); b.SetNormalizeByTheory(true);
   ShapeSys ss; ss.SetName("pois"); ss.SetErrorHist(h("ssCR",{0.1,0.2})); ss.SetConstraintType(Constraint::Poisson); b.AddShapeSys(ss); c.AddSample(b); meas.AddChannel(c); }
 std::unique_ptr<RooWorkspace> w{MakeModelAndMeasurementFast(meas)};
 std::string one=RooJSONFactoryWSTool(*w).exportJSONtoString(); std::cout<<one<<std::endl;
 if (free) return;
 RooWorkspace v("v","v"); RooJSONFactoryWSTool(v).importJSONfromString(one);
 std::string two=RooJSONFactoryWSTool(v).exportJSONtoString(); std::cout<<(one==two)<<std::endl<<two<<std::endl; v.Print();
 for (auto*x:{w.get(),&v}) { auto*mc=(RooStats::ModelConfig*)x->obj("ModelConfig"); std::unique_ptr<RooAbsReal> nll{mc->GetPdf()->createNLL(*x->data("obsData"),GlobalObservables(*mc->GetGlobalObservables()))}; printf("%.10f\n",nll->getVal()); }
 if (!free) hs3histfactory(true);
}
