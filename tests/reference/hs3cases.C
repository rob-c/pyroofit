void hs3cases(){
 gErrorIgnoreLevel = kWarning; RooMsgService::instance().setGlobalKillBelow(RooFit::WARNING);
 std::ifstream f("hs3given.txt"); std::string line;
 while (std::getline(f,line)) { size_t tab=line.find('\t'); std::cout<<"== "<<line.substr(0,tab)<<std::endl; std::string given=line.substr(tab+1);
  RooWorkspace w("w","w");
  try { RooJSONFactoryWSTool(w).importJSONfromString(given); std::cout<<"OUT "<<RooJSONFactoryWSTool(w).exportJSONtoString()<<std::endl; }
  catch(std::exception&e){ std::cout<<"THREW "<<e.what()<<std::endl; } }
}
