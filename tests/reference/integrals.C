// The values and partial integrals RooFit's closed forms give, over 16 random shapes each.
using namespace RooFit;
void integrals()
{
   RooMsgService::instance().setGlobalKillBelow(RooFit::ERROR);
   RooRealVar x("x", "x", -3, 8);
   RooRealVar c0("c0", "", 0, -10, 10), c1("c1", "", 0, -10, 10), c2("c2", "", 0, -10, 10), c3("c3", "", 0, -10, 10);
   RooRealVar n("n", "", 1, 0.5, 20), alpha("alpha", "", 1, -5, 5), low("low", "", 0.1, 10), high("high", "", 0.1, 10);
   x.setRange("part", -1.5, 5);
   RooChebychev cheb("cheb", "", x, RooArgList(c0, c1, c2, c3));
   RooPolynomial poly("poly", "", x, RooArgList(c0, c1, c2, c3));
   RooPolynomial even("even", "", x, RooArgList(c0, c1, c2), 0);
   RooBernstein bern("bern", "", x, RooArgList(low, high, n, c3));
   RooBifurGauss two("two", "", x, c3, low, high);
   RooCBShape ball("ball", "", x, c3, low, alpha, n);
   RooExponential fall("fall", "", x, c0);
   RooGaussian bell("bell", "", x, c3, low);
   RooAbsPdf *all[] = {&cheb, &poly, &even, &bern, &two, &ball, &fall, &bell};
   TRandom3 random(7);
   for (RooAbsPdf *one : all) {
      std::unique_ptr<RooAbsReal> whole{one->createIntegral(x)}, part{one->createIntegral(x, Range("part"))};
      for (int k = 0; k < 16; k++) {
         x.setVal(random.Uniform(-3, 8));
         for (RooRealVar *c : {&c0, &c1, &c2, &c3}) c->setVal(random.Uniform(-1, 4));
         n.setVal(k % 10 ? random.Uniform(0.6, 5) : 1);
         alpha.setVal(random.Uniform(-3, 3));
         low.setVal(random.Uniform(0.1, 3));
         high.setVal(random.Uniform(0.1, 3));
         printf("%s", one->GetName());
         for (RooRealVar *c : {&x, &c0, &c1, &c2, &c3, &n, &alpha, &low, &high}) printf(" %.17g", c->getVal());
         printf(" %.17g %.17g %.17g\n", one->getVal(), whole->getVal(), part->getVal());
      }
   }
}
