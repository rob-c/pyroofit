// FlexibleInterpVar and PiecewiseInterpolation of each code, inside its boundary and outside it.
#include "RooStats/HistFactory/FlexibleInterpVar.h"
#include "RooStats/HistFactory/PiecewiseInterpolation.h"
using namespace RooStats::HistFactory;
void interpolations()
{
   RooRealVar a("a", "", 0, -5, 5), b("b", "", 0, -5, 5);
   RooRealVar n("n", "", 1, 0, 10), l1("l1", "", 1, 0, 10), h1("h1", "", 1, 0, 10), l2("l2", "", 1, 0, 10), h2("h2", "", 1, 0, 10);
   TRandom3 random(17);
   for (int code = 0; code < 7; code++) {
      if (code == 3) continue;
      for (int k = 0; k < 12; k++) {
         a.setVal(random.Uniform(-1.6, 1.6));
         b.setVal(random.Uniform(-1.6, 1.6));
         n.setVal(random.Uniform(0.8, 1.2));
         l1.setVal(random.Uniform(0.5, 1.2)); h1.setVal(random.Uniform(0.9, 1.8));
         l2.setVal(random.Uniform(0.5, 1.2)); h2.setVal(random.Uniform(0.9, 1.8));
         printf("%d", code);
         for (RooRealVar *v : {&a, &b, &n, &l1, &h1, &l2, &h2}) printf(" %.17g", v->getVal());
         if (code == 2 || code == 6) {
            printf(" -");
         } else {
            FlexibleInterpVar flexible("flexible", "", RooArgList(a, b), n.getVal(), {l1.getVal(), l2.getVal()}, {h1.getVal(), h2.getVal()});
            flexible.setAllInterpCodes(code);
            printf(" %.17g", flexible.getVal());
         }
         PiecewiseInterpolation piecewise("piecewise", "", n, RooArgList(l1, l2), RooArgList(h1, h2), RooArgList(a, b));
         piecewise.setAllInterpCodes(code);
         printf(" %.17g\n", piecewise.getVal());
      }
   }
}
