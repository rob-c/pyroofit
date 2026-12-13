// The errors a dataset keeps with its values: root -b -q -l errorcolumns.C > errorcolumns.out
// x and z keep their errors and y its asymmetric ones; what is not kept is not printed.
using namespace RooFit;

void show(const char *what, RooAbsData &data)
{
   for (int i = 0; i < data.numEntries(); ++i) {
      printf("%s %d", what, i);
      for (auto *one : *data.get(i)) {
         auto &v = static_cast<RooRealVar &>(*one);
         if (v.getAttribute("StoreError"))
            printf(" %s %g %g", v.GetName(), v.getVal(), v.getError());
         else
            printf(" %s %g %g %g", v.GetName(), v.getVal(), v.getAsymErrorLo(), v.getAsymErrorHi());
      }
      printf("\n");
   }
}

void errorcolumns()
{
   RooMsgService::instance().setGlobalKillBelow(ERROR);
   RooRealVar x("x", "", -100, 100), y("y", "", -100, 100), z("z", "", -100, 100);
   x.setAttribute("StoreError");
   y.setAttribute("StoreAsymError");
   z.setAttribute("StoreError");
   RooDataSet data("data", "", {x, y}), other("other", "", {x, y}), beside("beside", "", {z});
   for (int i = 0; i < 4; ++i) {
      for (auto *v : {&x, &y, &z}) {
         v->setVal(i + (v == &y ? 10 : v == &z ? 20 : 0));
         v->setError(0.1 * (i + 1));
         v->setAsymError(-0.2 * (i + 1), 0.3 * (i + 1));
      }
      (i < 3 ? data : other).add({x, y});
      beside.add(z);
   }
   show("data", data);
   std::unique_ptr<RooAbsData> cut{data.reduce("x>0")};
   show("cut", *cut);
   std::unique_ptr<RooAbsData> one{data.reduce(RooArgSet(y))};
   show("one", *one);
   RooDataSet imported("imported", "", {x, y}, Import(data), Cut("x<2"));
   show("imported", imported);
   data.append(other);
   show("appended", data);
   RooDataSet copied("copied", "", {x, y}, Import(other));
   x.setError(7);
   y.setAsymError(-8, 9);
   copied.add({x, y});
   show("copied", copied);
   data.merge(&beside);
   show("merged", data);
   data.changeObservableName("x", "t");
   show("renamed", data);
}
