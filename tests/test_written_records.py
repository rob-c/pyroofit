"""The records RooFit's objects are written from, with the values ROOT 6.40.04 writes in them.

A host lays the records out as bytes; what is in them is decided here. The numbers are those of
``tests/data/roofit_write_objects.C`` in xrdroot, which ROOT ran.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from pyroofit import hooks
from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.cmdargs import make as cmd
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.datahist import RooDataHist
from pyroofit.data.dataset import RooDataSet
from pyroofit.functions import RooAddition, RooPolyVar, RooProduct
from pyroofit.io.records import put, record
from pyroofit.io.wstream import Foreign, Writer, checksum
from pyroofit.io.wworkspace import workspace
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.gamma import RooGamma
from pyroofit.pdfs.histfactory import PiecewiseInterpolation
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.pdfs.realsum import RooRealSumPdf
from pyroofit.pdfs.shapes import RooPoisson
from pyroofit.variables import RooConstVar, RooRealVar, real_constant
from pyroofit.workspace import RooWorkspace


class Bytes:
    """The little of a host's buffer that writing one member needs."""

    def __init__(self) -> None:
        self.data = bytearray()

    def raw(self, chunk: bytes) -> None:
        self.data += chunk

    def u8(self, value: int) -> None:
        self.raw(struct.pack(">B", value))

    def u32(self, value: int) -> None:
        self.raw(struct.pack(">I", value))

    def string(self, text: str) -> None:
        self.u8(len(text))
        self.raw(text.encode())

    def start(self, version: int) -> int:
        self.raw(struct.pack(">IH", 0, version))
        return len(self.data) - 6

    def end(self, at: int) -> None:
        struct.pack_into(">I", self.data, at, len(self.data) - at - 4)


@pytest.fixture
def writer(monkeypatch: pytest.MonkeyPatch) -> Writer:
    monkeypatch.setitem(hooks._WRITER_HOOKS, "WBuffer", Bytes)
    return Writer(0)


@pytest.fixture
def drawn_record(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A host that lays out the histograms and shapes on a frame."""
    given = {"roofit.drawn_record": lambda obj: (type(obj).__name__, b"its bytes", ("TH1F",))}
    monkeypatch.setattr(hooks, "_REQUIRE", given.__getitem__)
    yield


def made_of(value: Any) -> Any:
    return workspace(value, 0).value


def variable(name: str, value: float = 0.0, low: float = 0.0, high: float = 10.0) -> RooRealVar:
    return RooRealVar(name, name, value, low, high)


def names(held: Any) -> list[str]:
    return [one.get("TNamed")["fName"] for one in held.get("_list")]


def test_a_weighted_datasets_weight_is_the_last_of_its_variables_and_columns() -> None:
    x, w = variable("x"), variable("w", 1.0, 0.0, 5.0)
    data = RooDataSet("d", "title", [x, w], WeightVar="w")
    for at in range(3):
        x.setVal(at + 0.5)
        data.add([x], 1 + at / 2)
    made = made_of(data)
    store = made.get("_dstore")
    assert names(made.get("_vars")) == ["x", "w"] and names(made.get("_varsNoWgt")) == ["x"]
    columns = [one.get("_vec") for one in store.get("_realStoreList")]
    assert columns == [[0.5, 1.5, 2.5], [1, 1.5, 2]]
    assert (store.get("_sumWeight"), store.get("_wgtVar")) == (4.5, made.get("_wgtVar"))


def test_weights_with_no_variable_of_their_own_are_written_under_one() -> None:
    x = variable("x")
    data = RooDataSet("d", "d", [x])
    data.add_columns({"x": [1.0, 2.0]}, [3.0, 4.0])
    data.get(1)
    made = made_of(data)
    assert names(made.get("_vars")) == ["x", "weight"]
    assert made.get("_wgtVar").get("_value") == 4.0


def test_a_categorys_column_is_its_states_indices_and_global_observables_go_with_the_data() -> None:
    c = RooCategory("c", "c", {"a": 0, "b": 1})
    data = RooDataSet("d", "d", [c])
    c.setIndex(1)
    data.add([c])
    data.setGlobalObservables([variable("g", 3.0)])
    made = made_of(data)
    (states,) = made.get("_dstore").get("_catStoreList")
    assert states.get("_vec") == [1]
    assert names(made.get("_globalObservables")) == ["g"]
    assert made.get("_wgtVar") is None


def test_a_binned_dataset_keeps_contents_volumes_and_the_steps_between_bins() -> None:
    x, c = variable("x"), RooCategory("c", "c", {"a": 0, "b": 1})
    x.setBins(4)
    data = RooDataHist("h", "h", [x, c])
    empty = made_of(data)
    assert empty.get("_sumw2") in ([], None) and empty.get("_curIndex") == 0xFFFFFFFFFFFFFFFF
    data.set(1, 7.0)
    data.get(3)
    made = made_of(data)
    assert (made.get("_arrSize"), made.get("_idxMult")) == (8, [2, 1])
    assert made.get("_wgt") == [0, 7, 0, 0, 0, 0, 0, 0] and made.get("_binv") == [2.5] * 8
    assert made.get("_curIndex") == 3


def test_a_fits_matrices_are_their_upper_triangles_and_its_parameters_owned_copies() -> None:
    x, m, s = variable("x"), variable("m", 5.0), variable("s", 2.0, 0.1)
    model = RooGaussian("g", "g", x, m, s)
    data = model.generate(RooArgSet(x), 200)
    result = model.fitTo(data, cmd("Save", True), cmd("PrintLevel", -1))
    made = made_of(result)
    assert names(made.get("_finalPars")) == ["m", "s"]
    assert all("SnapShot_ExtRefClone" in one.get("_boolAttrib")
               for one in made.get("_finalPars").get("_list"))  # fmt: skip
    covariance, correlation = made.get("_VM"), made.get("_CM")
    assert [len(row) for row in covariance.get("rows")] == [2, 1]
    assert [row[0] for row in correlation.get("rows")] == pytest.approx([1.0, 1.0])
    assert made.get("_constPars").get("_ownCont") is False  # an empty list owns nothing
    between = correlation.get("rows")[0][1]
    assert made.get("_GC").get("fElements") == pytest.approx([abs(between)] * 2)


def test_a_result_with_no_covariance_has_no_matrices() -> None:
    from pyroofit.fitting.result import RooFitResult

    made = made_of(RooFitResult("r", "r"))
    assert (made.get("_VM"), made.get("_CM"), made.get("_GC")) == (None, None, None)


def test_what_a_host_draws_on_a_frame_is_written_by_the_host(drawn_record: None) -> None:
    x = variable("x")
    model = RooGaussian("g", "g", x, variable("m", 5.0), real_constant(1))
    frame = x.frame(cmd("Title", "title"))
    model.paramOn(frame, cmd("Layout", 0.55))
    frame.addObject(object(), "L", True)
    frame.norm_vars = [x]
    made = made_of(frame)
    (box, shown), (other, hidden) = made.get("_items")
    assert (box.data, other.cls, shown[-1:], hidden) == (b"its bytes", "object", "", "LI")
    assert isinstance(made.get("_hist"), Foreign) and box.described == ("TH1F",)
    assert made.get("_normVars").get("_ownCont") is True
    assert names(made.get("_normVars")) == ["x"] and x.getAttribute("SnapShot_ExtRefClone") is False


def test_writing_goes_through_the_current_directory_and_is_nothing_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Directory:
        def WriteTObject(self, obj: Any, name: str) -> int:
            return len(name)

    x = variable("x")
    assert x.Write() == 0
    monkeypatch.setattr(hooks, "_LOOKUP", lambda point: Directory)
    assert (x.Write(), x.Write("another")) == (1, 7)


def test_layouts_own_defaults_are_taken_only_when_it_is_given() -> None:
    x, m = variable("x"), variable("m", 5.0)
    frame, model = x.frame(), RooGaussian("g", "g", x, m, real_constant(1))
    model.paramOn(frame)
    model.paramOn(frame, cmd("Layout", 0.5))
    plain, laid = (one for one, _option, _hidden in frame.items)
    assert plain.corners[:3] == pytest.approx((0.65, 0.9, 0.9))
    assert laid.corners[:3] == pytest.approx((0.5, 0.95, 0.99))


def test_each_class_histfactory_uses_is_written_from_its_own_members() -> None:
    x, a, b = variable("x", 3.0), variable("a", 0.0, -5.0, 5.0), variable("b", 1.0)
    moved = PiecewiseInterpolation("p", "p", x, [a], [b], [a])
    moved.setInterpCode(a, 4)
    moved.setPositiveDefinite()
    made = made_of(moved)
    assert (made.get("_interpCode"), made.get("_positiveDefinite")) == ([4], True)
    assert made.get("_lowSet").get("_name") == "!lowSet" and made.get("_normSet").get("_name") == ""
    assert made_of(RooAddition("s", "s", [a, b])).get("_set").get("_name") == "!set"
    poly = made_of(RooPolyVar("q", "q", x, [a, b], 1))
    assert (poly.get("_lowestOrder"), names(poly.get("_coefList"))) == (1, ["a", "b"])
    shape = made_of(RooGamma("g", "g", x, a, b, real_constant(0)))
    assert shape.get("mu").get("_arg").get("_boolAttrib") == [
        "Constant", "RooRealConstant_Factory_Object"]  # fmt: skip
    counted = made_of(RooPoisson("n", "n", x, b))
    assert (counted.get("_protectNegative"), counted.get("_noRounding")) == (True, False)


def test_a_product_remembers_whether_its_factors_are_conditional() -> None:
    x, y = variable("x"), variable("y")
    one = RooGaussian("gx", "gx", x, y, real_constant(1))
    two = RooGaussian("gy", "gy", y, real_constant(5), real_constant(1))
    product = RooProdPdf("xy", "xy", [two], RooCmdArg("Conditional", [one], [x]))
    made = made_of(product)
    assert sorted(names(made.get("_pdfList"))) == ["gx", "gy"]
    assert sorted(names(one) for one in made.get("_pdfNSetList")) == [[], ["x"]]


def test_evaluating_a_product_marks_its_factors_but_writing_it_does_not() -> None:
    x = variable("x")
    factor = RooGaussian("gx", "gx", x, real_constant(5), real_constant(1))
    product = RooProdPdf("p", "p", [factor])
    made_of(product)
    assert factor.getStringAttribute("PROD_TERM_TYPE") is None
    product.getVal(RooArgSet(x))
    assert factor.getStringAttribute("PROD_TERM_TYPE") == "IVb"


def test_a_sums_inputs_are_its_terms_and_coefficients_in_turn() -> None:
    parts = [variable(name) for name in "abcd"]
    made = RooRealSumPdf("s", "s", parts[:2], parts[2:], True)
    assert [one.GetName() for one in made.servers()] == ["a", "c", "b", "d"]
    shared = RooRealSumPdf("s", "s", parts[:2], [parts[2], parts[2]], True)
    assert [one.GetName() for one in shared.servers()] == ["a", "c", "b"]
    assert made_of(made).get("_extended") is True


def test_a_formulas_variables_remember_their_names_in_a_workspace() -> None:
    ws = RooWorkspace("w")
    ws.factory("expr::f('a*b',a[2,0,5],b[3,0,5])")
    assert ws.var("a").getStringAttribute("origName") == "a"
    assert RooConstVar("k", "k", 2.0).getAttribute("Constant")


def test_a_set_or_list_written_by_itself_holds_what_its_members_are_made_of() -> None:
    a, b = variable("a"), variable("b")
    made = made_of(RooArgList(RooProduct("ab", "ab", [a, b])))
    assert (made.cls, names(made)) == ("RooArgList", ["ab"])
    assert workspace(RooArgSet(), 0).process_id_needed is False


def test_a_workspace_refuses_an_object_it_has_no_record_for() -> None:
    class Odd:
        def ClassName(self) -> str:
            return "TOdd"

    ws = RooWorkspace("w")
    ws._generic["odd"] = Odd()
    with pytest.raises(Exception, match="holding a TOdd is not implemented"):
        made_of(ws)


# -- the bytes of the members no record had before ------------------------------------------


def test_a_vector_of_pairs_is_every_first_then_every_second(writer: Writer) -> None:
    """Member-wise, the pair's checksum standing for its version, its strings in one record."""
    pair = "pair<TObject*,string>"
    writer.container(f"vector<{pair}>", [(None, "P"), (None, "L")])
    body = struct.pack(">hII", 0, checksum(pair), 2) + bytes(8)
    strings = struct.pack(">IH", 6, 10) + b"\1P\1L"
    assert bytes(writer.buf.data) == struct.pack(">IH", 32 - 2, 0x400A) + body + strings
    assert pair in writer.used


def test_an_array_its_counter_sizes_is_marked_and_then_its_numbers(writer: Writer) -> None:
    writer.member("fX", 48, "double*", [1.0, 2.0])
    writer.member("fX", 48, "double*", [])
    assert bytes(writer.buf.data) == b"\1" + struct.pack(">2d", 1, 2) + b"\0"


def test_numbers_in_a_vector_are_packed_and_the_hosts_bytes_are_copied(writer: Writer) -> None:
    writer.container("vector<int>", [1, 2])
    writer.object(Foreign("TH1F", b"its bytes", ("TH1F", "TAxis")), "TH1F")
    expected = struct.pack(">IHIii", 14, 10, 2, 1, 2) + b"its bytes"
    assert bytes(writer.buf.data) == expected
    assert list(writer.described) == ["TH1F", "TAxis"] and not writer.used


def test_a_member_no_class_declares_cannot_be_put() -> None:
    with pytest.raises(KeyError):
        put(record("RooArgSet"), "fNothing", 1)


# -- what a dataset of NumPy's columns is ---------------------------------------------------


def test_columns_keep_the_variables_given_and_drop_what_they_cannot_hold(capsys: Any) -> None:
    x, c = variable("x"), RooCategory("c", "c", {"a": 0, "b": 1})
    x.setBins(5)
    columns = {"x": np.array([1.0, 11.0, 3.0]), "c": np.array([0, 1, 7]), "w": np.arange(3.0) + 1}
    data = RooDataSet.from_numpy(columns, [x, c], weight_name="w")
    assert (data.GetName(), data.GetTitle()) == ("", "")
    assert (data.column("x").tolist(), data.weights().tolist()) == ([1.0], [1.0])
    assert "Ignored 2 out-of-range events" in capsys.readouterr().out
    assert data.get()[0].getBins() == 5
    made = RooDataSet.from_numpy({"x": np.array([1.0, 4.0])}, ["x"])
    assert (made.get()[0].getMin(), made.get()[0].getMax()) == (1.0, 4.0)


def test_a_frame_of_pandas_is_its_columns() -> None:
    class Column(list[float]):
        def to_numpy(self) -> Any:
            return np.asarray(self)

    class Frame(dict[str, Column]):
        columns = ("x",)

    data = RooDataSet.from_pandas(Frame(x=Column([1.0, 2.0])), [variable("x")], "n", "t")
    assert (data.GetName(), data.numEntries()) == ("n", 2)


def test_a_dataset_made_of_another_keeps_its_stores_title() -> None:
    x, w = variable("x"), variable("w", 1.0)
    source = RooDataSet("a", "first", [x, w], WeightVar="w")
    source.add([x], 2.0)
    copy = RooDataSet("b", "second", [x, w], Import=source, WeightVar="w")
    assert made_of(copy).get("_dstore").get("TNamed")["fTitle"] == "first"
    again = RooDataSet("c", "third", [x, w], Import=copy, WeightVar="w")
    assert "(first)" in again.printMultiline(0, False, "")
    part = source.reduce("x<100")
    assert part._weight_var is not source._weight_var and part._weight_var.getVal() == 2.0
