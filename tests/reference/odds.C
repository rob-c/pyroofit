using namespace RooFit;
void odds(){
 RooRealVar x("x","x",2,0.5,10), m("m","m",0.6,0.1,3), k("k","k",0.4,0.1,0.9), z("z","z",0.4,0,0.9), o("o","o",1.4,0.5,2), y("y","y",3,-1,5);
 RooLognormal l("l","l",x,m,k,true); RooLognormal l2("l2","l2",x,m,z,true); RooLognormal l3("l3","l3",x,m,o); RooLognormal l4("l4","l4",y,m,k,true);
 RooArgSet s(x); printf("%.17g %.17g %d %d\n",l.getVal(),l.getVal(s),l.useStandardParametrization(),l3.useStandardParametrization());
 std::unique_ptr<RooAbsReal> i{l.createIntegral(x)}; printf("%.17g\n",i->getVal()); x.setRange("r",1,3); std::unique_ptr<RooAbsReal> j{l.createIntegral(x,"r")}; printf("%.17g\n",j->getVal());
 RooFormulaVar f("f","x*x*m",RooArgList(x,m)); RooDerivative d("d","d",f,x,2,0.01); d.Print(); RooDerivative d1("d1","d1",f,x,RooArgSet(m),1,0.01); d1.Print();
 RooPowerSum p("p","p",x,RooArgList(m,k),RooArgList(RooConst(1),RooConst(2))); p.Print();
 std::cout<<x.getBinning("r").isUniform()<<std::endl; x.setBins(4,"r"); std::cout<<x.getBinning("r").isUniform()<<" "<<x.getMin("r")<<" "<<x.getMax("r")<<" "<<x.getBins("r")<<std::endl;
 RooWorkspace w("w"); RooRealVar u("u","u",0,2); u.setBins(2); RooDataHist a("h","h",u); a.set(0,1.,-1); a.set(1,2.,-1); RooDataHist b("h","h",u); b.set(0,3.,-1); b.set(1,2.,-1);
 w.import(RooHistFunc("one","",u,a)); w.import(RooHistFunc("same","",u,a)); w.import(RooHistFunc("other","",u,b)); w.Print();
 std::cout<<w.allEmbeddedData().size()<<std::endl; u.setVal(0.5); w.var("u")->setVal(0.5); std::cout<<w.function("other")->getVal()<<w.function("same")->getVal()<<std::endl;
 w.factory("RooDecay::dec(t[-5,10],tau[1,0.1,3],TruthModel::tm(t),RooDecay::DoubleSided)"); w.pdf("dec")->Print(); std::cout<<w.allPdfs().size()<<w.allResolutionModels().size()<<std::endl;
}
