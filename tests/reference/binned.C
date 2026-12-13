// A binned likelihood of two templates, HistFactory's kind, at 24 sets of their scales: as it is,
// and less what each bin is for an expectation of exactly its count.
using namespace RooFit;
void binned()
{
   RooMsgService::instance().setGlobalKillBelow(RooFit::ERROR);
   RooRealVar x("x", "", 0, 4), s("s", "", 1, 0, 5), b("b", "", 1, 0, 5);
   x.setBins(4);
   TH1D hs("hs", "", 4, 0, 4), hb("hb", "", 4, 0, 4), hd("hd", "", 4, 0, 4);
   double signal[] = {1.3, 20.7, 33.1, 4.9}, background[] = {100.3, 90.1, 81.7, 70.9}, seen[] = {97, 118, 109, 82};
   for (int i = 0; i < 4; i++) {
      hs.SetBinContent(i + 1, signal[i]);
      hb.SetBinContent(i + 1, background[i]);
      hd.SetBinContent(i + 1, seen[i]);
   }
   RooDataHist ds("ds", "", x, &hs), db("db", "", x, &hb), data("data", "", x, &hd);
   RooHistFunc fs("fs", "", x, ds), fb("fb", "", x, db);
   RooRealSumPdf model("model", "", RooArgList(fs, fb), RooArgList(s, b), true);
   model.setAttribute("BinnedLikelihood");
   std::unique_ptr<RooAbsReal> plain{model.createNLL(data)}, offset{model.createNLL(data, Offset("bin"))};
   TRandom3 random(23);
   for (int k = 0; k < 24; k++) {
      s.setVal(random.Uniform(0, 3));
      b.setVal(random.Uniform(0.7, 1.3));
      printf("%.17g %.17g %.17g %.17g\n", s.getVal(), b.getVal(), plain->getVal(), offset->getVal());
   }
}
