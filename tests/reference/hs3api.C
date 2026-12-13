using RooStats::HistFactory::FlexibleInterpVar;
void out(const char*t,RooWorkspace&w){ std::cout<<"== "<<t<<std::endl; try{ std::cout<<"OUT "<<RooJSONFactoryWSTool(w).exportJSONtoString()<<std::endl; } catch(std::exception&e){ std::cout<<"THREW "<<e.what()<<std::endl; } }
void hs3api(){
 gErrorIgnoreLevel = kWarning; RooMsgService::instance().setGlobalKillBelow(RooFit::WARNING);
 { RooWorkspace w("w","w"); RooJSONFactoryWSTool t(w);
   t.importJSONElement("x","{\"min\":0,\"max\":10}"); t.importJSONElement("m","{\"value\":2,\"min\":0,\"max\":10}");
   t.importJSONElement("f","{\"type\":\"generic_function\",\"expression\":\"x*m\"}"); t.importJSONElement("g","{\"type\":\"gaussian_dist\",\"x\":\"x\",\"mean\":\"m\",\"sigma\":1}");
   t.importJSONElement("b","{\"type\":\"binned\",\"axes\":[{\"name\":\"x\",\"min\":0,\"max\":10,\"nbins\":2}],\"contents\":[1,2]}");
   t.importJSONElement("ModelConfig","{\"poi\":\"m\",\"pdfName\":\"g\"}"); ((RooStats::ModelConfig*)w.obj("ModelConfig"))->SetObservables(*w.var("x"));
   w.saveSnapshot("there","m"); w.var("m")->setVal(3); out("elements",w);
   RooWorkspace c = RooJSONFactoryWSTool::cleanWS(w); out("cleaned",c); RooWorkspace d = RooJSONFactoryWSTool::cleanWS(w,true); out("cleaned to the model",d); }
 { RooWorkspace w("w","w"); w.factory("Gaussian::g(x[0,10],m[5,0,10],1)"); w.factory("Gaussian::h(x,2,1)"); w.factory("SIMUL::sim(c[a-b=0,d=1],a-b=g,d=h)"); 
   RooDataSet ds("ds","ds",RooArgSet(*w.var("x"),*w.cat("c"))); w.var("x")->setVal(1); w.cat("c")->setLabel("a-b"); ds.add(RooArgSet(*w.var("x"),*w.cat("c"))); w.import(ds); w.var("x")->setRange("low",0,4); out("a channel's odd name",w); }
 { RooWorkspace w("w","w"); w.factory("Gaussian::g(x[0,10],m[5,0,10],1)"); w.factory("Gaussian::h(x,2,1)"); w.factory("SIMUL::sim(c[A=0,B=1],A=g,B=h)");
   RooDataSet ds("ds","ds",RooArgSet(*w.var("x"),*w.cat("c"))); w.var("x")->setVal(1); ds.add(RooArgSet(*w.var("x"),*w.cat("c"))); w.import(ds); out("an empty channel",w); 
   RooCategory e("e","e"); e.defineType("z"); RooDataSet two("two","two",RooArgSet(e,*w.cat("c"))); RooWorkspace v("v","v"); v.import(two); out("two categories",v); }
 { RooWorkspace w("w","w"); w.factory("GaussModel::r(t[-5,10],m[0,-1,1],s[1,0.1,3])"); w.factory("TruthModel::u(t)"); w.factory("AddModel::a({r,u},f[0.5,0,1])"); out("resolutions",w); }
 { RooWorkspace w("w","w"); w.factory("x[0,10]"); RooGaussian odd("g-1","g",*w.var("x"),RooFit::RooConst(3),RooFit::RooConst(1)); w.import(odd,RooFit::Silence()); out("an odd name",w); std::cout<<RooJSONFactoryWSTool::testValidName("a-1",false)<<std::endl; RooJSONFactoryWSTool::config().allowExportInvalidNames=false; out("an odd name refused",w); RooJSONFactoryWSTool::config().allowExportInvalidNames=true; }
 { RooWorkspace w("w","w"); RooJSONFactoryWSTool t(w); t.config().importNoDomainParametersAsRooConstVars=false; t.importJSONfromString("{\"metadata\":{\"hs3_version\":\"0.2\"},\"parameter_points\":[{\"name\":\"default_values\",\"parameters\":[{\"name\":\"k\",\"value\":2},{\"name\":\"a\",\"value\":2}]}],\"distributions\":[{\"name\":\"g\",\"type\":\"gaussian_dist\",\"x\":\"k\",\"mean\":\"a\",\"sigma\":1}]}"); t.config().importNoDomainParametersAsRooConstVars=true; out("variables of no domain",w); }
 // channels made by hand
 for (int k=0;k<5;k++) { RooWorkspace w("w","w"); w.factory("obs[0,2]"); w.var("obs")->setBins(2); RooDataHist dh("dh","dh",RooArgSet(*w.var("obs"))); dh.set(0,3.,-1); dh.set(1,4.,-1); w.import(RooHistFunc("hh","hh",RooArgSet(*w.var("obs")),dh),RooFit::Silence()); w.factory("a[0,-5,5]"); w.factory("ga[1,0,2]"); w.factory("gb[1,0,2]");
   const char* t="";
   if(k==0){ t="an unconstrained systematic"; FlexibleInterpVar fi("fi","fi",RooArgList(*w.var("a")),1.,{0.9},{1.1}); w.import(fi,RooFit::Silence()); w.factory("prod::ch_sig_shapes(hh)"); w.factory("prod::ch_sig_scaleFactors(fi)"); }
   if(k==1){ t="an odd shapesys"; ParamHistFunc ph("odd","odd",RooArgList(*w.var("obs")),RooArgList(*w.var("ga"),*w.var("gb"))); w.import(ph,RooFit::Silence(),RooFit::RecycleConflictNodes()); w.factory("prod::ch_sig_shapes(hh,odd)"); w.factory("prod::ch_sig_scaleFactors(2)"); }
   if(k==2){ t="a lost constraint"; w.factory("Gaussian::lost(a,0,1)"); w.factory("prod::ch_sig_shapes(hh)"); w.factory("prod::ch_sig_scaleFactors(1)"); }
   if(k==3){ t="a sum of no samples"; w.factory("prod::ch_sig_shapes(a)"); w.factory("prod::ch_sig_scaleFactors(1)"); }
   if(k==4){ t="a gamma constrained oddly"; w.factory("Poisson::pc(ga,gb)"); ParamHistFunc ph("mc_stat_ch","x",RooArgList(*w.var("obs")),RooArgList(*w.var("ga"),*w.var("gb"))); w.import(ph,RooFit::Silence(),RooFit::RecycleConflictNodes()); w.factory("prod::ch_sig_shapes(hh,mc_stat_ch)"); w.factory("prod::ch_sig_scaleFactors(1)"); }
   RooRealSumPdf rs("ch_model","ch",RooArgList(*w.function("ch_sig_shapes")),RooArgList(*w.function("ch_sig_scaleFactors")),true);
   if(k==2) w.import(RooProdPdf("ch","ch",RooArgSet(*w.pdf("lost")),RooFit::Conditional(rs,*w.var("obs"))),RooFit::Silence(),RooFit::RecycleConflictNodes()); else w.import(rs,RooFit::Silence(),RooFit::RecycleConflictNodes());
   out(t,w); }
 // the registries
 std::cout<<"== registries"<<std::endl; std::stringstream a("{\"my_dist\":{\"class\":\"RooGaussian\",\"arguments\":[\"x\",\"mean\",\"sigma\"]},\"b\":{\"arguments\":[]},\"c\":{\"class\":\"RooX\"}}"), b("{\"RooLandau\":{\"type\":\"my_landau\",\"proxies\":{\"x\":\"x\",\"mean\":\"mean\",\"sigma\":\"sigma\"}},\"N\":{\"proxies\":{}},\"M\":{\"type\":\"m\"}}");
 RooFit::JSONIO::clearFactoryExpressions(); RooFit::JSONIO::loadFactoryExpressions(a); RooFit::JSONIO::printFactoryExpressions();
 RooFit::JSONIO::clearExportKeys(); RooFit::JSONIO::loadExportKeys(b); RooFit::JSONIO::printExportKeys();
 RooWorkspace w("w","w"); w.factory("Landau::v(x[0,10],m[1,0,2],s[2,0,3])"); out("a class of one's own",w);
 std::cout<<RooFit::JSONIO::removeExporters("nothing")<<" "<<RooFit::JSONIO::removeImporters("nothing")<<std::endl;
}
