using namespace RooFit;
void simwstool() {
  RooWorkspace w("w","w");
  w.factory("SUM::model(f[0.5,0,1]*Gaussian::g(x[-10,10],m[0,-10,10],s[1,0.1,10]),Polynomial::p(x,p0[0.01]))");
  w.factory("Gaussian::other(x,m,t[2,0.1,10])"); w.factory("q[9,0,10]");
  w.factory("c[run1,run2]"); w.factory("d[foo,bar,baz]");
  RooSimWSTool sct(w);
  std::cout << "== constrained\n"; sct.build("s1","model",SplitParamConstrained("f","d","baz"));
  std::cout << "== two\n"; sct.build("s2","model",SplitParam("m,s","c,d"));
  std::cout << "== restrict\n"; sct.build("s3","model",SplitParam("m","d"),Restrict("d","foo,bar"));
  std::cout << "== multi\n";
  RooSimWSTool::MultiBuildConfig mc("c"); mc.addPdf("run1","model",SplitParam("s","d")); mc.addPdf("run2","other",SplitParam("m","d")); mc.restrictBuild("d","foo");
  sct.build("s4",mc);
  std::cout << "== nopdf\n"; sct.build("e1","nopdf",SplitParam("m","c"));
  std::cout << "== nopar\n"; sct.build("e2","model",SplitParam("zz","c"));
  std::cout << "== nocat\n"; sct.build("e3","model",SplitParam("m","zz"));
  std::cout << "== notfun\n"; sct.build("e4","model",SplitParam("q","c"));
  std::cout << "== norem\n"; sct.build("e5","model",SplitParamConstrained("f","c","zz"));
  std::cout << "== norestrcat\n"; sct.build("e6","model",SplitParam("m","c"),Restrict("zz","foo"));
  std::cout << "== norestrstate\n"; sct.build("e7","model",SplitParam("m","c"),Restrict("c","zz"));
  std::cout << "== nomaster\n"; RooSimWSTool::MultiBuildConfig m2("zz"); sct.build("e8",m2);
  std::cout << "== nomasterstate\n"; RooSimWSTool::MultiBuildConfig m3("c"); m3.addPdf("zz","model",SplitParam("m","d")); sct.build("e9",m3);
  std::cout << "== depends\n"; RooSuperCategory cd("cd","cd",RooArgSet(*w.cat("c"),*w.cat("d"))); w.import(cd); sct.build("e10","model",SplitParam("m","c,cd"));
  std::cout << "== super\n"; sct.build("s5","model",SplitParam("m","cd"));
  w.Print(); w.Print("t");
}
