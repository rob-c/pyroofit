// What RooStats keeps of the fits behind its test statistics: root -b -q -l detail.C > detail.out
// Each line is a dataset's name, its event, the weight, and a variable with its errors.
using namespace RooFit;

void show(const char *what, const RooAbsCollection &set, int event, double weight)
{
   for (auto *one : set) {
      auto &v = static_cast<RooRealVar &>(*one);
      printf("%s %d %g %s|%s| %d %d %.10g %.10g %.10g %.10g\n", what, event, weight, v.GetName(), v.GetTitle(),
             int(v.isConstant()), int(v.getAttribute("StoreError")) + 2 * int(v.getAttribute("StoreAsymError")),
             v.getVal(), v.hasError() ? v.getError() : -1., v.getAsymErrorLo(), v.getAsymErrorHi());
   }
}

void show(const char *what, const RooDataSet *data)
{
   if (!data)
      return (void)printf("%s none\n", what);
   printf("%s |%s|%s| %d\n", what, data->GetName(), data->GetTitle(), data->numEntries());
   for (int i = 0; i < data->numEntries(); ++i) {
      const RooArgSet *row = data->get(i);
      show(what, *row, i, data->weight());
   }
}

void test(const char *what, int seed, bool detail, bool pulls)
{
   RooRandom::randomGenerator()->SetSeed(seed);
   RooWorkspace w("w");
   w.factory("SUM::events(s[5,0,50]*Gaussian::sig(x[0,10],5,1),b[20,0,100]*Uniform::flat(x))");
   w.factory("PROD::model(events,Gaussian::known(b0[20,0,100],b,3))");
   w.var("b0")->setConstant(true);
   RooStats::ModelConfig sb("sb", &w), bonly("bonly", &w);
   for (auto *model : {&sb, &bonly}) {
      model->SetPdf("model");
      model->SetObservables("x");
      model->SetParametersOfInterest("s");
      model->SetNuisanceParameters("b");
      model->SetGlobalObservables("b0");
      w.var("s")->setVal(model == &sb ? 8 : 0);
      model->SetSnapshot(*w.var("s"));
   }
   w.var("s")->setVal(8);
   std::unique_ptr<RooDataSet> data{w.pdf("model")->generate(*w.var("x"), Extended())};
   RooStats::ProfileLikelihoodTestStat ts(*w.pdf("model"));
   ts.SetOneSided(true);
   if (detail)
      ts.EnableDetailedOutput(true, pulls);
   RooStats::ToyMCSampler toys(ts, 10);
   RooStats::FrequentistCalculator calc(*data, bonly, sb, &toys);
   calc.SetToys(8, 3);
   calc.StoreFitInfo(detail);
   std::unique_ptr<RooStats::HypoTestResult> result{calc.GetHypoTest()};
   show(Form("%s-null", what), result->GetNullDetailedOutput());
   show(Form("%s-alt", what), result->GetAltDetailedOutput());
   show(Form("%s-fits", what), result->GetFitInfo());
   if (result->GetAllTestStatisticsData())
      show(Form("%s-data", what), *result->GetAllTestStatisticsData(), 0, 1);
   else
      printf("%s-data none\n", what);
}

void detail()
{
   RooMsgService::instance().setGlobalKillBelow(FATAL);
   ROOT::Math::MinimizerOptions::SetDefaultMinimizer("Minuit2");
   test("bare", 4357, false, false);
   test("plain", 4359, true, false);
   test("pulls", 4357, true, true);
}
