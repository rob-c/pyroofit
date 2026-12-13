using namespace RooFit;
void channelintegrals(){
 RooWorkspace w("w");
 w.factory("x[0,10]"); w.factory("y[0,10]"); w.factory("a[2,0.1,5]"); w.factory("b[3,0.1,5]"); w.factory("n[50,0,1000]"); w.factory("m[70,0,1000]");
 w.factory("expr::f1('1+a*x*x',a,x)"); w.factory("expr::f2('2+b*x',b,x)"); w.factory("expr::f3('1+a*y',a,y)");
 w.factory("EXPR::g1('1+a*x',a,x)"); w.factory("EXPR::g2('1+b*y*y',b,y)");
 w.factory("Gaussian::k(a,2,1)");
 RooRealSumPdf s1("s1","",RooArgList(*w.function("f1"),*w.function("f2")),RooArgList(*w.var("n"),*w.var("m")),true);
 RooRealSumPdf s2("s2","",RooArgList(*w.function("f1"),*w.function("f2")),RooArgList(*w.var("n"),*w.var("m")),false);
 RooRealSumPdf s3("s3","",RooArgList(*w.function("f3")),RooArgList(*w.var("n")),true);
 RooCategory c("c","c",{{"A",0},{"B",1}});
 RooDataSet d("d","d",RooArgSet(*w.var("x"),*w.var("y"),c));
 for(int i=0;i<40;i++){ w.var("x")->setVal(i/4.); w.var("y")->setVal(10-i/4.); c.setIndex(i%2); d.add(RooArgSet(*w.var("x"),*w.var("y"),c)); }
 auto run=[&](const char*t, RooAbsPdf&p,RooAbsPdf&q,bool ext){ std::cout<<"=== "<<t<<std::endl; RooSimultaneous s("s","s",{{"A",&p},{"B",&q}},c);
  std::unique_ptr<RooAbsReal> nll{s.createNLL(d,Extended(ext))}; std::cout<<"-- made"<<std::endl; nll->getVal(); std::cout<<"-- again"<<std::endl; nll->getVal();};
 run("generic",*w.pdf("g1"),*w.pdf("g2"),false);
 run("sums",s1,s3,true);
 run("sums not extended",s1,s3,false);
 { RooProdPdf pp("pp","",RooArgSet(*w.pdf("k")),Conditional(s1,*w.var("x"))); run("product",pp,*w.pdf("g2"),false); RooProdPdf pq("pq","",RooArgSet(*w.pdf("k")),Conditional(s3,*w.var("y"))); run("products",pp,pq,true);
  RooAddPdf ap("ap","",RooArgList(*w.pdf("g1"),s1),RooArgList(*w.var("n"),*w.var("m"))); RooExtendPdf ep("ep","",*w.pdf("g2"),*w.var("n")); run("added",ap,ep,true);}
 run("mixed",s2,*w.pdf("g2"),false);
 std::cout<<"=== alone"<<std::endl;
 { RooDataSet e("e","e",RooArgSet(*w.var("x"))); for(int i=0;i<40;i++){ w.var("x")->setVal(i/4.); e.add(RooArgSet(*w.var("x")));} 
 std::unique_ptr<RooAbsReal> nll{s1.createNLL(e,Extended(true))}; std::cout<<"-- made"<<std::endl; nll->getVal(); std::cout<<"-- sum"<<std::endl; {RooArgSet q(*w.var("x")); s1.getVal(&q);} std::cout << "-- exp" << std::endl; {RooArgSet q(*w.var("x")); s1.expectedEvents(&q);};
 RooExtendPdf ep("ep","",*w.pdf("g1"),*w.var("n")); std::unique_ptr<RooAbsReal> nl{ep.createNLL(e,Extended(true))}; std::cout<<"-- made ep"<<std::endl; nl->getVal(); 
 RooAddPdf ap("ap","",RooArgList(*w.pdf("g1"),s1),RooArgList(*w.var("n"),*w.var("m"))); std::unique_ptr<RooAbsReal> nk{ap.createNLL(e,Extended(true))}; std::cout<<"-- made ap"<<std::endl; nk->getVal();}
}
