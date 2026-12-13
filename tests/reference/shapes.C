// RooFit's densities with a formula, at 12 points of 4 shapes each: the shape's numbers, then each
// point, its value asked for alone and its value as one of a batch of events.
#include <RooFit/Evaluator.h>
using namespace RooFit;
void shapes()
{
   RooMsgService::instance().setGlobalKillBelow(RooFit::FATAL);
   RooRealVar x("x", "x", 0.5, 8), a("a", "", 1, -20, 20), b("b", "", 1, 0.01, 20), c("c", "", 1, 0.01, 20), d("d", "", 1, -20, 20), e("e", "", 1, 0.01, 20);
   RooArgList coefs(d, b, c, e), pos(b, c, e);
   std::vector<RooAbsPdf *> all{
      new RooGaussian("gauss", "", x, a, b), new RooBifurGauss("bifur", "", x, a, b, c), new RooBreitWigner("bw", "", x, a, b),
      new RooCBShape("cb", "", x, a, b, d, c),
      new RooExponential("expo", "", x, d), new RooPolynomial("poly", "", x, coefs), new RooChebychev("cheb", "", x, coefs),
      new RooBernstein("bern", "", x, pos), new RooBernstein("bern4", "", x, RooArgList(b, c, e, b, c)), new RooArgusBG("argus", "", x, RooConst(8.2), d, b), new RooLandau("landau", "", x, a, b),
      new RooLognormal("logn", "", x, b, RooConst(1.7)), new RooGamma("gamma", "", x, b, c, RooConst(0.1)), new RooChiSquarePdf("chi2", "", x, b),
      new RooPoisson("pois", "", x, b, true)};
   TRandom3 random(11);
   RooDataSet data("data", "", x);
   for (int k = 0; k < 12; k++) { x.setVal(random.Uniform(0.5, 8)); data.add(x); }
   std::vector<double> column;
   for (int k = 0; k < 12; k++) column.push_back(data.get(k)->getRealValue("x"));
   for (RooAbsPdf *one : all)
      for (int s = 0; s < 4; s++) {
         a.setVal(random.Uniform(1, 6)); b.setVal(random.Uniform(0.3, 3)); c.setVal(random.Uniform(0.3, 3));
         d.setVal(random.Uniform(-2, 2)); e.setVal(random.Uniform(0.3, 3));
         printf("%s %.17g %.17g %.17g %.17g %.17g\n", one->GetName(), a.getVal(), b.getVal(), c.getVal(), d.getVal(), e.getVal());
         std::unique_ptr<RooAbsArg> copy{one->cloneTree()};
         RooFit::Evaluator evaluator(static_cast<RooAbsReal &>(*copy));
         evaluator.setInput("x", column, false);
         std::span<const double> batch = evaluator.run();
         for (int k = 0; k < 12; k++) {
            x.setVal(data.get(k)->getRealValue("x"));
            printf("%.17g %.17g %.17g\n", x.getVal(), one->getVal(), batch[k]);
         }
      }
}
