using namespace RooFit;
void ndkeys(){
 RooRealVar x("x","x",0,20), y("y","y",0,20); RooArgSet s(x,y), sx(x); RooDataSet d("d","d",s);
 for(int i=0;i<60;i++){ x.setVal(std::fmod(i*i*0.37+1.3,20)); y.setVal(std::fmod(i*3.71+0.02*i*i,20)); d.add(s);}
 for (const char*o : {"a","am","m","","2am"}) for (double rho : {1.,2.}) { RooNDKeysPdf k("k","k",RooArgList(x,y),d,o,rho); printf("%s %g",o,rho);
  for (double a : {0.5,3.,9.7}) { x.setVal(a); y.setVal(a*1.7); printf(" %.12g %.12g",k.getVal(),k.getVal(s)); } printf("\n"); }
 RooDataSet e("e","e",x); for(int i=0;i<60;i++){ x.setVal(std::fmod(i*i*0.37+1.3,20)); e.add(x);} 
 for (const char*o : {"a","am","m",""}) { RooNDKeysPdf k("k","k",RooArgList(x),e,o,1.); printf("1D %s",o); for (double a : {0.5,3.,9.7}) { x.setVal(a); printf(" %.12g %.12g",k.getVal(),k.getVal(sx)); } printf("\n"); }
 RooRealVar rx("rx","rx",0.7,0.1,3), ry("ry","ry",1.3,0.1,3); RooNDKeysPdf r("r","r",RooArgList(x,y),d,RooArgList(rx,ry),"am"); x.setVal(3); y.setVal(5); printf("rho %.12g %.12g",r.getVal(),r.getVal(s)); rx.setVal(1.9); printf(" %.12g %.12g\n",r.getVal(),r.getVal(s));
 for (bool rot : {true,false}) for (bool sort : {true,false}) { RooNDKeysPdf k("k","k",RooArgList(x,y),d,"am",1.,1.5,rot,sort); printf("%d%d %.12g",rot,sort,k.getVal()); printf(" %.12g",k.getVal(s)); x.setRange(1,12); printf(" %.12g",k.getVal(s)); printf(" %.12g\n",k.getVal()); x.setRange(0,20); }
 RooNDKeysPdf m("m","m",x,e,RooNDKeysPdf::MirrorLeft,0.8); printf("mirror %.12g\n",m.getVal(sx)); RooNDKeysPdf n("n","n",x,y,d); printf("two %.12g\n",n.getVal(s)); RooNDKeysPdf z("z","z",x,e); printf("one %.12g\n",z.getVal(sx));
 TH2F h("h","h",4,0,20,5,0,20); for(int i=1;i<5;i++) for(int j=1;j<6;j++) h.SetBinContent(i,j,i*j%7); RooNDKeysPdf q("q","q",RooArgList(x,y),h,"am"); printf("hist %.12g\n",q.getVal(s));
 TVectorD v(2); v[0]=0.6; v[1]=1.4; RooNDKeysPdf u("u","u",RooArgList(x,y),d,v,"a"); printf("vector %.12g\n",u.getVal(s)); auto w=u.getWeights(1); printf("%.12g %.12g %.12g\n",w(3,0),w(3,1),w(3,2));
 std::unique_ptr<RooAbsReal> i1{u.createIntegral(x)}; printf("%.12g\n",i1->getVal()); x.setRange("r",2,7); y.setRange("r",3,9); std::unique_ptr<RooAbsReal> i2{u.createIntegral(s,"r")}; printf("%.12g\n",i2->getVal()); u.Print();
}
