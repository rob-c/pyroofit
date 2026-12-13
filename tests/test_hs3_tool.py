"""The HS3 tool's own calls, and the registries of what it reads and writes.

The documents compared with are what ROOT 6.40.04 writes in ``reference/hs3api.C``, of workspaces
made here as they are made there.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from pyroofit import errors, hooks
from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.detail import JSONNode
from pyroofit.hs3 import (
    JSONIO,
    DependencyMissingError,
    Exporter,
    Importer,
    RooJSONFactoryWSTool,
)
from pyroofit.hs3.document import created, in_stream, written
from pyroofit.hs3.formulae import factors_of
from pyroofit.hs3.interpolation import LINEAR
from pyroofit.hs3.samples import Modifier, Sample, _added, _rounded
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.histfactory import FlexibleInterpVar, ParamHistFunc, PiecewiseInterpolation
from pyroofit.pdfs.histpdf import RooHistFunc
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.variables import RooRealVar
from pyroofit.workspace import RooWorkspace

REFERENCE = json.loads((Path(__file__).parent / "reference" / "hs3.json").read_text())["api"]
Refusal = type(errors.unsupported_error(""))
SILENCE = RooCmdArg("Silence")
RECYCLE = RooCmdArg("RecycleConflictNodes")


@pytest.fixture
def registries():
    """The registries are the process's: whatever a test does to them is undone."""
    tables = (JSONIO.importers(), JSONIO.exporters(), JSONIO.importExpressions(),
              JSONIO.exportKeys())  # fmt: skip
    kept = [{key: list(v) if isinstance(v, list) else v for key, v in one.items()}
            for one in tables]  # fmt: skip
    yield
    for table, before in zip(tables, kept, strict=True):
        table.clear()
        table.update(before)


@pytest.fixture
def config():
    made = RooJSONFactoryWSTool.config()
    before = dict(vars(made))
    yield made
    vars(made).update(before)


def _exported(workspace):
    document = json.loads(RooJSONFactoryWSTool(workspace).exportJSONtoString())
    return {key: value for key, value in document.items() if key != "metadata"}


def _roots(title):
    return {key: value for key, value in REFERENCE[title].items() if key != "metadata"}


def _made(*expressions):
    w = RooWorkspace("w", "w")
    for one in expressions:
        w.factory(one)
    return w


# -- elements, and a workspace cleaned -------------------------------------------------


def _of_elements():
    w = RooWorkspace("w", "w")
    tool = RooJSONFactoryWSTool(w)
    axis = {"name": "x", "min": 0, "max": 10, "nbins": 2}
    for name, node in {
        "x": {"min": 0, "max": 10},
        "m": {"value": 2, "min": 0, "max": 10},
        "f": {"type": "generic_function", "expression": "x*m"},
        "g": {"type": "gaussian_dist", "x": "x", "mean": "m", "sigma": 1},
        "b": {"type": "binned", "axes": [axis], "contents": [1, 2]},
        "ModelConfig": {"poi": "m", "pdfName": "g"},
    }.items():
        tool.importJSONElement(name, json.dumps(node))
    w.obj("ModelConfig").SetObservables([w.var("x")])
    w.saveSnapshot("there", "m")
    w.var("m").setVal(3)
    return w


def test_a_workspace_of_elements_is_written_as_root_writes_it_and_so_is_one_cleaned():
    w = _of_elements()
    assert _exported(w) == _roots("elements")
    assert _exported(RooJSONFactoryWSTool.cleanWS(w)) == _roots("cleaned")
    assert _exported(RooJSONFactoryWSTool.cleanWS(w, True)) == _roots("cleaned to the model")


def test_a_cleaned_workspace_is_filled_in_the_order_the_first_one_was(capsys):
    w = RooWorkspace("w", "w")
    for one in ("x[0,10]", "Gaussian::g(x,mu[5],1)", "Exponential::e(x,c[-0.5,-2,-0.1])"):
        w.factory(one)
    made = RooJSONFactoryWSTool.cleanWS(w)
    assert [one.GetName() for one in made.allPdfs()] == ["g", "e"]
    said = [line.split("import() ")[1] for line in capsys.readouterr().out.splitlines()]
    assert said.index("importing RooGaussian::g") < said.index("importing RooExponential::e")


def test_an_element_is_a_value_a_range_or_both_and_a_value_alone_is_constant():
    w = RooWorkspace("w", "w")
    tool = RooJSONFactoryWSTool(w)
    tool.importJSONElement("c", '{"value":2}')
    tool.importJSONElement("v", '{"min":1,"max":4}')
    assert w.var("c").isConstant() and w.var("c").getVal() == 2.0
    assert not w.var("v").isConstant() and w.var("v").getVal() == 2.5
    with pytest.raises(ValueError, match="either 'value' or 'min' and 'max' or both"):
        tool.importJSONElement("z", "{}")


def test_renaming_a_whole_workspace_is_refused_in_a_sentence():
    with pytest.raises(Refusal, match="renames every object of a workspace in place"):
        RooJSONFactoryWSTool.sanitizeWS(RooWorkspace("w"))


# -- what is written of less usual workspaces ------------------------------------------


def _of_channels(labels):
    w = _made("Gaussian::g(x[0,10],m[5,0,10],1)", "Gaussian::h(x,2,1)")
    states = ",".join(f"{label}={number}" for label, number in labels.items())
    first, second = labels
    w.factory(f"SIMUL::sim(c[{states}],{first}=g,{second}=h)")
    observables = [w.var("x"), w.cat("c")]
    data = RooDataSet("ds", "ds", observables)
    w.var("x").setVal(1)
    w.cat("c").setLabel(first)
    data.add(observables)
    w.Import(data)
    return w


def test_a_channels_name_is_made_one_the_standard_allows_and_ranges_are_domains():
    w = _of_channels({"a-b": 0, "d": 1})
    w.var("x").setRange("low", 0, 4)
    assert _exported(w) == _roots("a channel's odd name")


def test_a_channel_without_events_is_written_as_one():
    assert _exported(_of_channels({"A": 0, "B": 1})) == _roots("an empty channel")


def test_a_label_that_does_not_begin_with_a_letter_is_refused():
    with pytest.raises(RuntimeError, match="refusing to change first character of string '_a'"):
        _exported(_of_channels({"_a": 0, "b": 1}))


def test_data_of_two_categories_is_refused():
    first, second = RooCategory("e", "e"), RooCategory("c", "c")
    first.defineType("z")
    second.defineType("A")
    w = RooWorkspace("v", "v")
    w.Import(RooDataSet("two", "two", [first, second]))
    with pytest.raises(RuntimeError) as refused:
        _exported(w)
    assert str(refused.value) == REFERENCE["two categories"]


def test_resolution_models_at_the_top_are_not_written():
    w = _made("GaussModel::r(t[-5,10],m[0,-1,1],s[1,0.1,3])", "TruthModel::u(t)",
              "AddModel::a({r,u},f[0.5,0,1])")  # fmt: skip
    assert _exported(w) == _roots("resolutions")


def test_an_odd_name_is_written_with_a_warning_or_refused_as_the_configuration_says(config):
    w = _made("x[0,10]")
    w.Import(RooGaussian("g-1", "g", w.var("x"), 3, 1), SILENCE)
    assert _exported(w) == _roots("an odd name")
    assert RooJSONFactoryWSTool.testValidName("a1", True)
    assert not RooJSONFactoryWSTool.testValidName("a-1", False)
    config.allowExportInvalidNames = False
    with pytest.raises(RuntimeError, match="name 'a-1' is not valid!"):
        RooJSONFactoryWSTool.testValidName("a-1", False)
    assert _exported(w) == _roots("an odd name refused")  # which ROOT does not ask of a density


def test_a_variable_of_no_domain_is_one_still_when_so_configured(config):
    config.importNoDomainParametersAsRooConstVars = False
    w = RooWorkspace("w", "w")
    values = [{"name": "k", "value": 2}, {"name": "a", "value": 2}]
    density = {"name": "g", "type": "gaussian_dist", "x": "k", "mean": "a", "sigma": 1}
    RooJSONFactoryWSTool(w).importJSONfromString(json.dumps({
        "metadata": {"hs3_version": "0.2"}, "distributions": [density],
        "parameter_points": [{"name": "default_values", "parameters": values}]}))  # fmt: skip
    assert _exported(w) == _roots("variables of no domain")
    unset = [{"name": "default_values", "parameters": [{"name": "u"}]}]
    RooJSONFactoryWSTool(w).importJSONfromString(
        json.dumps({"metadata": {"hs3_version": "0.2"}, "parameter_points": unset}))  # fmt: skip
    assert w.var("u").getVal() == 1.0


# -- channels made by hand -------------------------------------------------------------


def _channel(shape="", scale="1", extra=(), constraint="", more=()):
    """A channel ``ch`` of one sample, of the histogram ``hh`` and the other factors named."""
    w = _made("obs[0,2]", "a[0,-5,5]", "ga[1,0,2]", "gb[1,0,2]")
    w.var("obs").setBins(2)
    data = RooDataHist("dh", "dh", [w.var("obs")])
    data.set(0, 3.0, -1)
    data.set(1, 4.0, -1)
    w.Import(RooHistFunc("hh", "hh", [w.var("obs")], data), SILENCE)
    for one in more:
        w.factory(one)
    for make in extra:
        w.Import(make(w), SILENCE, RECYCLE)
    w.factory(f"prod::ch_sig_shapes({shape or 'hh'})")
    w.factory(f"prod::ch_sig_scaleFactors({scale})")
    total = RooRealSumPdf("ch_model", "ch", [w.function("ch_sig_shapes")],
                          [w.function("ch_sig_scaleFactors")], True)  # fmt: skip
    if constraint:
        total = RooProdPdf("ch", "ch", [w.pdf(constraint)],
                           RooCmdArg("Conditional", [total], [w.var("obs")]))  # fmt: skip
    w.Import(total, SILENCE, RECYCLE)
    return w


def _by_bin(name):
    return lambda w: ParamHistFunc(name, name, [w.var("obs")], [w.var("ga"), w.var("gb")])


def _factor(w):
    return FlexibleInterpVar("fi", "fi", [w.var("a")], 1.0, [0.9], [1.1])


def test_what_a_channel_made_by_hand_lacks_is_said_in_roots_words():
    for title, given in {
        "an unconstrained systematic": {"scale": "fi", "extra": [_factor]},
        "an odd shapesys": {"shape": "hh,odd", "scale": "2", "extra": [_by_bin("odd")]},
        "a gamma constrained oddly": {"shape": "hh,mc_stat_ch", "extra": [_by_bin("mc_stat_ch")],
                                      "more": ["Poisson::pc(ga,gb)"]},
    }.items():  # fmt: skip
        with pytest.raises(RuntimeError) as refused:
            _exported(_channel(**given))
        assert str(refused.value) == REFERENCE[title]


def test_a_constraint_of_nothing_in_the_channel_is_written_beside_it():
    made = _channel(constraint="lost", more=["Gaussian::lost(a,0,1)"])
    assert _exported(made) == _roots("a lost constraint")


def test_a_sum_without_histograms_is_no_channel():
    assert _exported(_channel(shape="a")) == _roots("a sum of no samples")


def test_a_sum_of_plain_functions_is_no_channel_either():
    w = _made("x[0,1]", "expr::f('x',x)")
    w.Import(RooRealSumPdf("s", "s", [w.function("f")], [2.0]), SILENCE)
    assert _exported(w)["distributions"][0]["type"] == "weighted_sum_dist"


@pytest.mark.parametrize(
    ("constraint", "said"),
    [
        (["prod::pm(a,b[3,0,9])", "Poisson::pc(ga,pm)"], "Could not find tau component"),
        (["Lognormal::pc(ga,1,2)"], "only RooPoisson and RooGaussian are supported"),
    ],
)
def test_a_gamma_whose_constraint_tells_no_uncertainty_is_refused(constraint, said):
    given = {"shape": "hh,mc_stat_ch", "extra": [_by_bin("mc_stat_ch")], "more": constraint}
    with pytest.raises(RuntimeError, match=said):
        _exported(_channel(**given))


def test_parameters_by_bin_that_are_no_variables_are_a_function_of_its_own():
    def of_functions(w):
        return ParamHistFunc("ch_x_shapesys", "x", [w.var("obs")],
                             [w.function("fa"), w.function("fb")])  # fmt: skip

    made = _channel(shape="hh,ch_x_shapesys", extra=[of_functions],
                    more=["expr::fa('ga+1',ga)", "expr::fb('gb+1',gb)"])  # fmt: skip
    modifiers = _exported(made)["distributions"][0]["samples"][0]["modifiers"]
    assert modifiers == [{"name": "ch_x_shapesys", "type": "custom"}]


def test_the_first_interpolation_is_the_samples_and_another_is_a_function_of_its_own():
    """A variation that is no histogram is none the standard has a modifier for, so left out."""

    def moved(name):
        def made(w):
            sides = [w.function("hh")], [w.function("flat")]
            return PiecewiseInterpolation(name, name, w.function("hh"), *sides, [w.var("a")])

        return made

    made = _channel(shape="hh,p1,p2", extra=[moved("p1"), moved("p2")], more=["expr::flat('3',ga)"])
    sample = _exported(made)["distributions"][0]["samples"][0]
    assert sample["data"] == {"contents": [3, 4]}
    assert sample["modifiers"] == [{"name": "p2", "type": "custom"}]


def test_samples_of_other_bins_than_the_channels_are_refused():
    w = _made("obs[0,2]")
    for name, bins in (("s", 2), ("t", 3)):
        w.var("obs").setBins(bins)
        data = RooDataHist(f"d{name}", "", [w.var("obs")])
        for index in range(bins):
            data.set(index, 1.0, -1)
        w.Import(RooHistFunc(f"h{name}", "", [w.var("obs")], data), SILENCE)
        w.factory(f"prod::ch_{name}_shapes(h{name})")
    w.factory("prod::ch_s_scaleFactors(1)")
    shapes = [w.function("ch_s_shapes"), w.function("ch_t_shapes")]
    scale = w.function("ch_s_scaleFactors")
    w.Import(RooRealSumPdf("ch_model", "ch", shapes, [scale, scale], True), SILENCE, RECYCLE)
    with pytest.raises(RuntimeError, match="2 bins expected, but 3 found in nominal histogram!"):
        _exported(w)


def test_a_shape_factor_has_no_constraints_and_an_empty_bin_no_uncertainty():
    made = _channel(shape="hh,ch_free_shapeFactor", extra=[_by_bin("ch_free_shapeFactor")])
    modifier = _exported(made)["distributions"][0]["samples"][0]["modifiers"][0]
    assert modifier == {"name": "free", "type": "shapesys", "parameters": ["ga", "gb"],
                        "data": {"vals": [0.0, 0.0]}}  # fmt: skip
    assert _rounded(0.0, 7) == 0.0


def test_a_variation_about_a_function_leaves_the_contents_to_the_histogram():
    def moved(w):
        sides = [w.function("hh")], [w.function("hh")]
        return PiecewiseInterpolation("p", "p", w.function("flat"), *sides, [w.var("a")])

    more = ["expr::flat('3',ga)", "Gaussian::ac(a,0,1)"]
    made = _exported(_channel("hh,p", extra=[moved], more=more))["distributions"]
    sample = next(one["samples"] for one in made if one["type"] == "histfactory_dist")
    assert sample[0]["data"] == {"contents": [3, 4]}
    assert [one["type"] for one in sample[0]["modifiers"]] == ["histosys"]


def test_an_input_the_table_gives_no_key_is_not_written(registries):
    JSONIO.exportKeys()["RooLandau"] = JSONIO.ExportKeys("l", {"x": "x", "mean": "", "sigma": ""})
    made = _exported(_made("Landau::v(x[0,10],3,2)"))["distributions"]
    assert made == [{"name": "v", "type": "l", "x": "x"}]


def test_variations_of_one_name_are_added_only_of_the_samples_bins():
    one = Modifier("b", None, None, [2.0], [4.0], LINEAR)
    assert _added(Sample("s", contents=[3.0, 4.0]), one, one) == "histogram binning differs"


# -- formulas --------------------------------------------------------------------------


def test_the_parentheses_about_a_whole_factor_are_left_out():
    w = _made("a[1,0,2]", "b[1,0,2]", "expr::f('((a+b))*(a)*(a+1)/(b+1)',a,b)")
    assert factors_of(w.function("f")) == ["a+b", "a", "(a+1)/(b+1)"]


# -- files, streams and nodes ----------------------------------------------------------


def test_a_document_goes_through_a_file_or_a_stream(tmp_path):
    tool = RooJSONFactoryWSTool(_made("Gaussian::g(x[0,10],3,1)"))
    path, stream = tmp_path / "w.json", io.StringIO()
    assert tool.exportJSON(path) and tool.exportJSON(stream)
    assert path.read_text() == stream.getvalue() == tool.exportJSONtoString()
    stream.seek(0)
    for source in (path, stream):
        back = RooWorkspace("back")
        assert RooJSONFactoryWSTool(back).importJSON(source)
        assert back.pdf("g") is not None
    with pytest.raises(RuntimeError, match="invalid input file"):
        tool.importJSON(tmp_path / "nowhere.json")
    with pytest.raises(RuntimeError, match="invalid output file"):
        tool.exportJSON(tmp_path / "nowhere" / "w.json")


def test_a_stream_of_a_host_is_read_by_whatever_it_has():
    class Rest:
        def rest(self):
            return "{}"

    assert in_stream(Rest()) == "{}"
    assert in_stream("a file") is None


def test_numbers_are_written_as_roots_library_writes_them():
    assert written([1e15, -1.5e15, 1e16, 0.1, float("inf"), 999999999999999.0]) == (
        "[1e+15,-1.5e+15,1e+16,0.1,null,999999999999999.0]"
    )


def test_an_exporter_is_helped_to_fill_its_node():
    tool = RooJSONFactoryWSTool
    root = tool.createNewJSONTree().rootnode()
    assert root["metadata"]["hs3_version"].val() == "0.2"
    children = root["functions"]
    made = tool.appendNamedChild(children, "f")
    assert tool.name(tool.appendNamedChild(children, "g")) == "g"
    tool.fillSeq(made["of"], [RooRealVar("x", "x", 0, 1)])
    tool.exportArray(2, [1.0, 2.5, 3.0], made["values"])
    assert tool.findNamedChild(children, "f")["of"].child(0).val() == "x"
    assert [one.val() for one in made["values"]] == ["1", "2.5"]
    assert tool.findNamedChild(children, "nix") is None


def test_a_name_is_spelt_out_or_left_as_the_configuration_says(config):
    name = "a[b]|c,(d).e@f-g/h"
    assert RooJSONFactoryWSTool.sanitizeName(name) == "a_b_c__d_dot_eatfminusg_div_h"
    config.allowSanitizeNames = False
    assert RooJSONFactoryWSTool.sanitizeName(name) == name


def test_a_missing_dependency_says_whose_what_and_of_what_kind():
    missing = DependencyMissingError("p", "c", "RooAbsReal")
    assert (missing.parent(), missing.child(), missing.classname()) == ("p", "c", "RooAbsReal")
    assert missing.what() == "object 'p' is missing dependency 'c' of type 'RooAbsReal'"


def test_a_function_is_read_from_its_text_among_what_is_there():
    w = _made("x[0,10]")
    tool = RooJSONFactoryWSTool(w)
    tool.importJSONfromString('{"metadata":{"hs3_version":"0.2"}}')
    tool.importFunction('{"name":"g","type":"gaussian_dist","x":"x","mean":3,"sigma":1}')
    assert w.pdf("g").mean.getVal() == 3.0


def test_a_formula_with_bins_of_its_own_is_refused_in_a_sentence():
    node = {"type": "generic_function", "expression": "x", "axes": []}
    with pytest.raises(Refusal, match="the formula 'f' has 'axes', bins of its own"):
        RooJSONFactoryWSTool(_made("x[0,10]")).importJSONElement("f", json.dumps(node))


def test_a_document_is_read_into_what_a_workspace_has_already():
    w = _made("x[1,0,5]")
    w.var("x").setStringAttribute("factory_tag", "of the factory")
    domain = {"name": "default_domain", "type": "product_domain",
              "axes": [{"name": "x", "min": 0, "max": 9}]}  # fmt: skip
    RooJSONFactoryWSTool(w).importJSONfromString(
        json.dumps({"metadata": {"hs3_version": "0.2"}, "domains": [domain]}))  # fmt: skip
    assert w.var("x").getMax() == 5.0
    w.factory("Uniform::u(x)")
    assert "misc" not in _exported(w)  # the factory's mark is its own


def test_a_document_says_which_root_it_is_like_when_the_host_is_like_one(monkeypatch):
    monkeypatch.setattr(hooks, "lookup", lambda point: lambda: "6.40.04")
    assert created()["metadata"]["packages"] == [{"name": "ROOT", "version": "6.40.04"}]


# -- registries ------------------------------------------------------------------------


def test_the_tables_are_read_from_a_document_and_printed_as_root_prints_them(registries, capsys):
    JSONIO.clearFactoryExpressions()
    JSONIO.loadFactoryExpressions(io.StringIO(json.dumps({
        "my_dist": {"class": "RooGaussian", "arguments": ["x", "mean", "sigma"]},
        "b": {"arguments": []}, "c": {"class": "RooX"}, "d": {"class": "RooLandau"}})))  # fmt: skip
    JSONIO.clearExportKeys()
    same = {"x": "x", "mean": "mean", "sigma": "sigma"}
    JSONIO.loadExportKeys(io.StringIO(json.dumps({
        "RooLandau": {"type": "my_landau", "proxies": same}, "N": {"proxies": {}},
        "RooGaussian": {"proxies": {}}, "RooUniform": {"type": "u"}})))  # fmt: skip
    capsys.readouterr()
    JSONIO.printFactoryExpressions()
    JSONIO.printExportKeys()
    assert capsys.readouterr().out == (
        "my_dist RooGaussian x mean sigma\nRooLandau: my_landau mean=mean sigma=sigma x=x\n"
    )
    w = _made("Landau::v(x[0,10],m[1,0,2],s[2,0,3])")
    assert _exported(w) == _roots("a class of one's own")


def test_what_a_table_lacks_is_said_and_left_out(registries, capsys, tmp_path):
    JSONIO.loadFactoryExpressions(tmp_path / "nowhere.json")
    path = tmp_path / "table.json"
    path.write_text('{"b":{},"c":{"class":"RooX"},"d":{"class":"RooLandau"}}')
    JSONIO.loadFactoryExpressions(path)
    path.write_text('{"N":{},"RooGaussian":{},"RooUniform":{"type":"u"}}')
    JSONIO.loadExportKeys(path)
    assert capsys.readouterr().err.splitlines() == [
        f"unable to read file '{tmp_path / 'nowhere.json'}'",
        "error for entry 'b': 'class' key is required!",
        "unable to find class RooX, skipping.",
        "class RooLandau seems to have no arguments attached, skipping",
        "unable to find class N, skipping.",
        "class RooGaussianhas not type key set, skipping",
        "class RooUniformhas no proxies identified, skipping",
    ]


def test_an_expression_can_give_a_truth_value_of_its_own(registries):
    JSONIO.importExpressions()["flag_dist"] = JSONIO.ImportExpression(
        "RooPoisson", ["x", "mean", "true"]
    )
    w = _made("x[0,10]", "m[2,0,9]")
    RooJSONFactoryWSTool(w).importJSONElement("p", '{"type":"flag_dist","x":"x","mean":"m"}')
    assert w.pdf("p").getNoRounding() is True


class _OwnExporter(Exporter):
    """Writes a uniform density its own way, or - told to - not at all."""

    done = True

    def exportObject(self, tool, func, node):
        node["type"] << "mine"
        tool.setAttribute(func.GetName(), "seen")
        tool.setStringAttribute(func.GetName(), "by", "me")
        node["seen"] << tool.hasAttribute(func.GetName(), "seen")
        node["by"] << tool.getStringAttribute(func.GetName(), "by")
        return self.done


class _OwnImporter(Importer):
    def importArg(self, tool, node):
        if node.has_child("fail"):
            raise KeyError("nothing")
        if node.has_child("nothing"):
            return True
        x = tool.requestArg(node, "x")
        tool._workspace.factory(f"Uniform::{tool.name(node)}({x.GetName()})")
        return True


def test_an_exporter_of_ones_own_writes_what_the_tool_then_reads_with_its_importer(registries):
    w = _made("Uniform::u(x[0,10])")
    JSONIO.registerExporter("RooUniform", _OwnExporter())
    node = {"name": "u", "type": "mine", "seen": True, "by": "me"}
    document = _exported(w)
    assert document["distributions"] == [node]
    JSONIO.registerImporter("mine", _OwnImporter())
    back = _made("x[0,10]")
    tool = RooJSONFactoryWSTool(back)
    tool.importJSONElement("u", '{"type":"mine","x":"x"}')
    assert back.pdf("u") is not None
    with pytest.raises(RuntimeError, match="The importer _OwnImporter emitted and error: 'noth"):
        tool.importJSONElement("v", '{"type":"mine","fail":1}')
    with pytest.raises(RuntimeError, match="something went wrong importing function 'v'"):
        tool.importJSONElement("v", '{"type":"mine","nothing":1}')


def test_an_exporter_that_declines_leaves_the_object_to_the_next(registries):
    declining = _OwnExporter()
    declining.done = False
    JSONIO.registerExporter("RooUniform", declining)
    written_by_keys = _exported(_made("Uniform::u(x[0,10])"))["distributions"]
    assert written_by_keys == [{"name": "u", "type": "uniform_dist", "x": ["x"]}]


def test_the_base_exporter_and_importer_refuse_in_a_sentence(registries):
    assert Exporter().autoExportDependants() is True
    with pytest.raises(Refusal, match="the base Exporter writes nothing"):
        Exporter().exportObject(None, None, JSONNode())
    JSONIO.registerImporter("base", Importer())
    with pytest.raises(Refusal, match="the base Importer builds nothing"):
        RooJSONFactoryWSTool(RooWorkspace("w")).importJSONElement("b", '{"type":"base"}')


def test_a_class_nobody_registered_is_refused_with_what_to_do(registries):
    JSONIO.clearExportKeys()
    with pytest.raises(Refusal, match="does not know how to write a RooUniform for: register an"):
        _exported(_made("Uniform::u(x[0,10])"))


def test_registered_ones_are_listed_and_taken_out_by_the_name_of_their_class(registries, capsys):
    JSONIO.registerExporter("RooUniform", _OwnExporter(), topPriority=True)
    JSONIO.registerImporter("mine", _OwnImporter(), topPriority=False)
    JSONIO.printExporters()
    JSONIO.printImporters()
    listed = capsys.readouterr().out
    assert "RooUniform\t_OwnExporter" in listed and "mine\t_OwnImporter" in listed
    assert JSONIO.removeExporters("_OwnExporter") == 1
    assert JSONIO.removeImporters("_OwnImporter") == 1
    assert JSONIO.removeImporters("_OwnImporter") == 0
