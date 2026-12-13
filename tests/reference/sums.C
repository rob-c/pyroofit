// Likelihoods of sums of densities over 8 sets of their parameters: of one range, of two, of all x,
// and with a sum among the terms; then the same sum's value alone and its integral over a range.
using namespace RooFit;
void sums()
{
   RooMsgService::instance().setGlobalKillBelow(RooFit::FATAL);
   RooRealVar x("x", "x", 0, 11), mean("mean", "", 5), w1("w1", "", 0.5), w2("w2", "", 1);
   RooRealVar a0("a0", "", 0.5, 0., 1.), a1("a1", "", 0.2, 0., 1.), f("f", "", 0.8, 0., 1.);
   RooRealVar ns("ns", "", 60, 0., 1000), nb("nb", "", 60, 0, 1000);
   RooGaussian g1("g1", "", x, mean, w1), g2("g2", "", x, mean, w2);
   RooChebychev bkg("bkg", "", x, RooArgList(a0, a1));
   RooAddPdf sig("sig", "", RooArgList(g1, g2), f), model("model", "", RooArgList(bkg, sig), RooArgList(nb, ns));
   x.setRange("r", 0., 5.);
   x.setRange("left", 0., 3.);
   x.setRange("right", 6., 11.);
   RooDataSet data("data", "", x);
   TRandom3 random(3);
   printf("x");
   for (int k = 0; k < 40; k++) {
      x.setVal(k % 2 ? random.Uniform(0, 11) : random.Gaus(5, 1));
      printf(" %.17g", x.getVal());
      data.add(x);
   }
   printf("\n");
   std::vector<std::unique_ptr<RooAbsReal>> all;
   for (RooAbsPdf *one : {(RooAbsPdf *)&sig, (RooAbsPdf *)&model}) {
      all.emplace_back(one->createNLL(data));
      all.emplace_back(one->createNLL(data, Range("r")));
      all.emplace_back(one->createNLL(data, Range("left,right")));
   }
   all.emplace_back(model.createNLL(data, Range("r"), Extended(false)));
   RooArgSet over(x);
   all.emplace_back(model.createIntegral(x, NormSet(x), Range("r")));
   for (int q = 0; q < 8; q++) {
      a0.setVal(random.Uniform(0, 1)); a1.setVal(random.Uniform(0, 0.4)); f.setVal(random.Uniform(0, 1));
      ns.setVal(random.Uniform(20, 90)); nb.setVal(random.Uniform(20, 90));
      printf("%.17g %.17g %.17g %.17g %.17g", a0.getVal(), a1.getVal(), f.getVal(), ns.getVal(), nb.getVal());
      for (auto &one : all) printf(" %.17g", one->getVal());
      x.setVal(4.5);
      printf(" %.17g %.17g\n", sig.getVal(over), model.getVal(over));
   }
}
