"""What RooFit says while a model is linked, filled from a tree, integrated, projected and fitted.

The lines are ROOT 6.40.04's, of the same objects.
"""

from __future__ import annotations

import copy
import re
from typing import Any

import numpy as np
import pytest

from pyroofit import messages
from pyroofit.categories import RooCategory
from pyroofit.cmdargs import RooCmdArg
from pyroofit.collections import RooArgList, RooArgSet
from pyroofit.data.dataset import RooDataSet
from pyroofit.fitting.tracing import normalised_parts
from pyroofit.functions import RooProduct
from pyroofit.integration import RombergSettings, romberg
from pyroofit.messages import DEBUG, TOPICS, service
from pyroofit.pdfs.addpdf import RooAddPdf
from pyroofit.pdfs.basic import RooGaussian
from pyroofit.pdfs.fftconv import RooFFTConvPdf
from pyroofit.pdfs.generic import RooGenericPdf
from pyroofit.pdfs.prodpdf import RooProdPdf
from pyroofit.variables import RooRealVar

LINE = re.compile(r"\[#\d\] \w+:(\w+) -- (.*)")


class Heard:
    """The messages printed since the last asked for, addresses left out."""

    def __init__(self, capsys: Any) -> None:
        self._capsys = capsys

    def __call__(self, topic: str) -> list[str]:
        text = re.sub(r"0x[0-9a-f]+", "P", self._capsys.readouterr().out)
        return [found[2].rstrip() for found in LINE.finditer(text) if found[1] == topic]


@pytest.fixture
def heard(capsys: Any) -> Any:
    capsys.readouterr()
    yield Heard(capsys)
    service().reset()


def _watch(topic: str) -> None:
    service().addStream(DEBUG, Topic=TOPICS[topic])


class Mixed:
    """A product of Gaussians in x and y and a density with no closed integral."""

    def __init__(self) -> None:
        self.x, self.y = RooRealVar("x", "x", 0, 10), RooRealVar("y", "y", 0, 10)
        self.m, self.s = RooRealVar("m", "m", 5, 0, 10), RooRealVar("s", "s", 1, 0.1, 5)
        self.f, self.a = RooRealVar("f", "f", 0.5, 0, 1), RooRealVar("a", "a", 0.1, 0, 1)
        gx = RooGaussian("gx", "gx", self.x, self.m, self.s)
        gy = RooGaussian("gy", "gy", self.y, self.m, self.s)
        self.p = RooProdPdf("p", "p", RooArgSet(gx, gy))
        self.e = RooGenericPdf("e", "1+a*x*y", RooArgList(self.x, self.y, self.a))
        self.model = RooAddPdf("model", "model", RooArgList(self.p, self.e), self.f)


GAUSSIAN = ["RooAbsArg::addServer(P,gx): adding server x(P) for value",
            "RooAbsArg::addServer(P,gx): adding server m(P) for value",
            "RooAbsArg::addServer(P,gx): adding server s(P) for value"]  # fmt: skip


def test_a_stream_of_link_states_hears_of_each_server_as_it_is_added(heard: Any) -> None:
    made = Mixed()
    gx = made.p.pdfList()[0]
    assert heard("LinkStateMgmt") == []
    _watch("LinkStateMgmt")
    RooProduct("q", "q", RooArgSet(made.m, made.s))
    assert heard("LinkStateMgmt") == [
        "RooAbsArg::addServer(P,q): adding server m(P) for value",
        "RooAbsArg::addServer(P,q): adding server s(P) for value",
    ]
    gx.clone("gx")  # a copy's list of servers, and then each proxy of one
    assert heard("LinkStateMgmt") == GAUSSIAN * 2
    copy.deepcopy(gx)
    assert heard("LinkStateMgmt")[:6] == GAUSSIAN * 2


def _traced(name: str, kind: str, value: str, closed: bool = True) -> list[str]:
    over = kind if not closed else name[-1]
    if not closed:
        return [f"RooRealIntegral::evaluate({name}_Int[{over}]) anaInt = () numInt = ({over})() "
                f"mode = Hybridraw*fact = {value}"]  # fmt: skip
    return [f"RooRealIntegral::evaluate_analytic({name}_Int[{over}])func = {kind}::{name} "
            f"raw = {value} _funcNormSet = ()",
            f"RooRealIntegral::evaluate({name}_Int[{over}]) anaInt = ({over}) numInt = ()() "
            f"mode = Analyticraw*fact = {value}"]  # fmt: skip


def _gaussians(value: str) -> list[str]:
    return _traced("gy", "RooGaussian", value) + _traced("gx", "RooGaussian", value)


def test_a_likelihoods_integrals_are_traced_when_what_they_depend_on_moves(heard: Any) -> None:
    made = Mixed()
    data = RooDataSet("d", "d", RooArgSet(made.x, made.y))
    for i in range(5):
        made.x.setVal(i + 1)
        made.y.setVal(9 - i)
        data.add(RooArgSet(made.x, made.y))
    nll = made.model.createNLL(data)
    heard("Tracing")
    _watch("Tracing")
    assert nll.getVal() == pytest.approx(22.4849191193, rel=1e-9)
    assert heard("Tracing") == _traced("e", "x,y", "350", False) + _gaussians("2.50663")
    nll.getVal()
    assert heard("Tracing") == []
    made.m.setVal(4)
    assert nll.getVal() == pytest.approx(24.3412180516, rel=1e-9)
    assert heard("Tracing") == _gaussians("2.50655")
    made.a.setVal(0.2)
    nll.getVal()
    assert heard("Tracing") == _traced("e", "x,y", "600", False)
    made.f.setVal(0.3)  # a fraction is in no integral
    nll.getVal()
    assert heard("Tracing") == []


def test_a_trace_kept_for_another_class_is_not_said(heard: Any, tmp_path: Any) -> None:
    made = Mixed()
    made.x.setVal(1)
    data = RooDataSet("d", "d", RooArgSet(made.x, made.y))
    data.add(RooArgSet(made.x, made.y))
    service().addStream(DEBUG, Topic=TOPICS["Tracing"], ClassName="RooGaussian")
    made.model.createNLL(data).getVal()
    assert heard("Tracing") == []
    service().reset()
    for only in ({"ObjectName": "gx_Int[x]"}, {"BaseClassName": "RooAbsReal"}, {"TagName": "t"}):
        service().addStream(DEBUG, Topic=TOPICS["Tracing"], **only)
        made.model.createNLL(data).getVal()
        service().reset()
    everything = _traced("e", "x,y", "350", False) + _gaussians("2.50663")
    assert heard("Tracing") == _traced("gx", "RooGaussian", "2.50663") + everything
    path = tmp_path / "trace.log"
    service().addStream(DEBUG, Topic=TOPICS["Tracing"], OutputFile=str(path),
                        ClassName="RooRealIntegral")  # fmt: skip
    made.model.createNLL(data).getVal()
    assert heard("Tracing") == []
    service().reset()
    assert "raw = 2.50663 _funcNormSet" in path.read_text()


def test_a_density_that_announces_no_integral_has_none_traced() -> None:
    made = Mixed()
    whole = frozenset({"x", "y"})
    found = [(one.GetName(), sorted(over)) for one, over in normalised_parts(made.model, whole)]
    assert found == [("gx", ["x"]), ("gy", ["y"]), ("e", ["x", "y"])]
    made.e.announces_no_integral = True
    assert len(normalised_parts(made.model, whole)) == 2


# -- a tree's branches ------------------------------------------------------------


class Leaf:
    def __init__(self, kind: str) -> None:
        self.GetTypeName = lambda: kind


class Branch:
    def __init__(self, kind: str) -> None:
        self.GetListOfLeaves = lambda: self
        self.At = lambda index: Leaf(kind)


class Tree:
    """The little of a ``TTree`` a dataset is filled from."""

    def __init__(self, columns: dict[str, Any], kinds: dict[str, str]) -> None:
        self._columns, self._kinds = columns, kinds

    def arrays(self, names: list[str]) -> dict[str, Any]:
        return {name: self._columns[name] for name in names}

    def GetBranch(self, name: str) -> Any:
        return Branch(self._kinds[name]) if name in self._kinds else None

    def GetEntries(self) -> int:
        return len(self)

    def __len__(self) -> int:
        return len(next(iter(self._columns.values())))


class Plain:
    """A host's tree that says nothing of its branches."""

    def __init__(self, columns: dict[str, Any]) -> None:
        self.arrays = lambda names: {name: columns[name] for name in names}
        self._size = len(next(iter(columns.values())))

    def __len__(self) -> int:
        return self._size


def _states(name: str) -> RooCategory:
    return RooCategory(name, name, {"one": 1, "eight": 8})


def test_a_branch_of_another_type_is_said_to_be_converted(heard: Any) -> None:
    kinds = {"i": "Int_t", "f": "Float_t", "d": "Double_t"}
    tree = Tree({"i": [2, 5, 8], "f": [0.0, 1.5, 3.0], "d": [1.0, 8.0, 1.0]}, kinds)
    for name in "ifd":
        RooDataSet("r", "r", RooArgSet(RooRealVar(name, name, 0, 10)), Import=tree)
    assert heard("DataHandling") == [
        f"RooAbsReal::attachToTree({name}) TTree {kind} branch {name} will be converted to "
        "double precision." for name, kind in (("i", "Int_t"), ("f", "Float_t"))
    ]  # fmt: skip
    RooDataSet("i", "i", RooArgSet(_states("i")), Import=tree)
    assert "will be converted" not in " ".join(heard("DataHandling"))
    data = RooDataSet("d", "d", RooArgSet(_states("d")), Import=tree)
    assert heard("DataHandling") == [
        'RooAbsCategory::attachToTree(d) TTree Double_t branch "d" will be converted to int.'
    ]
    assert data.column("d").tolist() == [1, 8, 1]


def test_a_category_reads_its_index_branch_and_no_boolean_one(heard: Any) -> None:
    tree = Tree({"c_idx": [8, 1], "b": [True, False]}, {"c_idx": "Int_t", "b": "Bool_t"})
    data = RooDataSet("c", "c", RooArgSet(_states("c")), Import=tree)
    assert data.column("c").tolist() == [8, 1]
    data = RooDataSet("b", "b", RooArgSet(_states("b")), Import=tree)
    assert heard("InputArguments") == [
        "RooAbsCategory::attachToTree(b) data type Bool_t is not supported."
    ]
    assert data.column("b").tolist() == [1, 1]
    plain = Plain({"c": [8.0, 1.0], "x": [1.0, 2.0]})
    data = RooDataSet("p", "p", RooArgSet(_states("c"), RooRealVar("x", "x", 0, 5)), Import=plain)
    assert data.column("c").tolist() == [8, 1] and data.column("x").tolist() == [1, 2]
    again = RooDataSet("q", "q", RooArgSet(_states("c")), Import=data)
    assert again.column("c").tolist() == [8, 1]


def test_an_index_that_is_no_state_is_shown_as_the_first_state() -> None:
    assert [_states("c").value_text(one) for one in (8, 3)] == ["8", "1"]
    assert RooCategory("none", "none").value_text(3) == "-2147483648"


# -- integrals said ---------------------------------------------------------------


def _said(label: str, over: str) -> str:
    method = "RooAdaptiveIntegratorND" if "," in over else "RooIntegrator1D"
    return (f"RooRealIntegral::init({label}) using numeric integrator {method} to calculate "
            f"Int({over})")  # fmt: skip


E_X, K_Y, H_XY = (_said(label, over) for label, over in (
    ("e_Int[x]", "x"), ("k_Int[y]", "y"), ("h_Int[x,y]", "x,y")))  # fmt: skip
H_Y = _said("h_Int[y]_Norm[x,y]", "y")


class Numerical:
    """Densities none of which has a closed integral."""

    def __init__(self) -> None:
        self.x, self.y = RooRealVar("x", "x", 0, 10), RooRealVar("y", "y", 0, 10)
        self.x.setBins(5)
        self.y.setBins(4)
        a, b = RooRealVar("a", "a", 0.1, 0, 1), RooRealVar("b", "b", 0.1, 0, 1)
        self.e = RooGenericPdf("e", "1+a*x", RooArgList(self.x, a))
        self.h = RooGenericPdf("h", "1+b*x*y", RooArgList(self.x, self.y, b))
        self.k = RooGenericPdf("k", "1+b*y", RooArgList(self.y, b))
        f = RooRealVar("f", "f", 0.5, 0, 1)
        self.sum = RooAddPdf("s", "s", RooArgList(self.e, self.h), f)
        self.product = RooProdPdf("p", "p", RooArgSet(self.e, self.k))


def test_binned_data_is_generated_from_a_density_whose_integral_is_said(heard: Any) -> None:
    made = Numerical()
    both = RooArgSet(made.x, made.y)
    for pdf, over, expected in ((made.e, RooArgSet(made.x), [E_X]),
                                (made.sum, both, [E_X, H_XY]),
                                (made.product, both, [E_X, K_Y])):  # fmt: skip
        pdf.generateBinned(over, 100)
        assert heard("NumericIntegration") == expected


def test_a_projection_says_the_integrals_it_is_made_of(heard: Any) -> None:
    made = Numerical()
    over, on = RooArgSet(made.y), RooArgSet(made.x)
    projected = made.h.createProjection(over)
    assert projected.GetName() == "h_Proj[y]"
    assert heard("NumericIntegration") == [_said("h_Int[y]", "y")]
    projected.getVal(on)
    assert heard("NumericIntegration") == [H_XY, H_Y]
    data = projected.generateBinned(on, 100)
    assert heard("NumericIntegration") == [H_XY, H_Y]
    nll = projected.createNLL(data)
    assert heard("Fitting")[0] == (
        "RooAbsPdf::fitTo(h_Int[y]_Norm[x,y]_wrapped_pdf) fixing normalization set for "
        "coefficient determination to observables in data"
    )
    nll.getVal()
    assert heard("NumericIntegration") == [H_XY, _said("h_Int[y]", "y")]
    product = made.product.createProjection(over)
    assert heard("NumericIntegration") == [K_Y]  # normalised over y, to find its inputs
    product.getVal(on)
    assert heard("NumericIntegration") == [E_X]


def test_a_projected_conditional_product_says_its_joint_integral(heard: Any) -> None:
    made = Numerical()
    given = RooCmdArg("Conditional", RooArgSet(made.h), RooArgSet(made.x))
    projected = RooProdPdf("c", "c", RooArgSet(made.k), given).createProjection(RooArgSet(made.y))
    assert heard("NumericIntegration") == [K_Y]
    projected.getVal(RooArgSet(made.x))
    joint = _said("SPECINT[k_NORM[y]_X_h_NORM[x]]_Int[y]", "y")
    assert heard("NumericIntegration") == [_said("h_Int[x]", "x"), joint]


def test_a_factor_projected_in_part_is_normalised_before_the_others(heard: Any) -> None:
    """ROOT 6.40.04's order: making ``t``'s integral over ``y`` alone evaluates ``t``, and only
    then is the whole product evaluated."""
    made = Numerical()
    z, a = RooRealVar("z", "z", 0, 10), RooRealVar("a", "a", 0.1, 0, 1)
    t = RooGenericPdf("t", "1+a*y*z", RooArgList(made.y, z, a))
    projected = RooProdPdf("et", "et", RooArgSet(made.e, t)).createProjection(RooArgSet(made.y))
    assert heard("NumericIntegration") == [_said("t_Int[y]", "y")]
    sequence = [_said("t_Int[y,z]", "y,z"), E_X, _said("t_Int[y]_Norm[y,z]", "y")]
    projected.getVal(RooArgSet(made.x, z))
    assert heard("NumericIntegration") == sequence
    projected.generate(RooArgSet(made.x, z), 3)  # its copies, for the density and the sampler
    assert heard("NumericIntegration") == sequence * 2


def test_a_projection_floats_nothing_it_integrates_over() -> None:
    made = Numerical()
    projected = made.h.createProjection(RooArgSet(made.y))
    assert projected.getVariables().names() == ["b", "x"]
    part = made.h.createIntegral(RooArgSet(made.y), RooArgSet(made.y, made.x))
    assert part.GetName() == "h_Int[y]_Norm[x,y]"
    assert part.getVariables().names() == ["b", "x"]
    assert part.getVariables(False).names() == ["b", "x"]  # ROOT 6.40.04 has y in neither


# -- each event's own integral ----------------------------------------------------


def _romberg(func: Any, **how: Any) -> Any:
    settings = RombergSettings(**how)
    return np.asarray(romberg(func, 0.0, 1.0, 1e-7, 1e-7, settings=settings))


def test_each_events_integral_stops_when_it_has_converged_itself() -> None:
    """Made beside a sharper one, a smooth integral keeps the value it has when made alone."""
    rates = np.array([[1.0], [60.0], [7.0]])
    alone = [_romberg(lambda x, r=rate: np.exp(-r * x)) for rate in rates]
    together = _romberg(lambda x: np.exp(-rates * x))
    assert together.tolist() == [float(one) for one in alone]


def test_an_integral_of_nothing_is_zero_beside_one_that_is_not() -> None:
    found = _romberg(lambda x: np.array([[0.0], [1.0]]) * np.exp(x), min_steps=2)
    assert found.tolist() == [0.0, pytest.approx(np.e - 1, rel=1e-7)]


def test_a_fixed_number_of_steps_stops_every_integral_together() -> None:
    rates = np.array([[1.0], [60.0]])
    found = _romberg(lambda x: np.exp(-rates * x), fix_steps=6)
    alone = [_romberg(lambda x, r=rate: np.exp(-r * x), fix_steps=6) for rate in rates]
    assert found.tolist() == [float(one) for one in alone]


def test_an_integral_that_does_not_converge_is_the_last_estimate(heard: Any) -> None:
    rates = np.array([[0.0], [500.0]])
    found = _romberg(lambda x: np.exp(-rates * x), max_steps=6)
    assert found[0] == pytest.approx(1.0)
    assert "did not converge after 6 steps" in heard("Integration")[0]


# -- a convolution under a projection ---------------------------------------------


class Convolved:
    """rf211's model: a Gaussian in x whose mean is spread, and the projection on x."""

    def __init__(self) -> None:
        self.x, self.mean = RooRealVar("x", "x", -10, 10), RooRealVar("mean", "mean", -3, 3)
        self.sigma, self.a = RooRealVar("sigma", "", 0.5, 0.1, 10), RooRealVar("a", "", 2, 1, 10)
        gx = RooGaussian("gx", "gx", self.x, self.mean, self.sigma)
        spread = RooGenericPdf("model_mean", "abs(mean)<a", RooArgList(self.mean, self.a))
        self.x.setBins(1000, "cache")
        self.mean.setBins(50, "cache")
        self.model = RooFFTConvPdf("model", "model", self.mean, gx, spread)
        self.model.setCacheObservables(RooArgSet(self.x))
        self.model.setBufferFraction(1.0)


def _caches(said: list[str]) -> list[tuple[str, str]]:
    return [(found[1], found[2]) for line in said
            for found in [re.search(r"for nset (\S+) with code (\d)", line)] if found]  # fmt: skip


def test_a_projected_convolution_sums_the_cache_of_every_observable(heard: Any) -> None:
    made = Convolved()
    on = RooArgSet(made.x)
    projected = made.model.createProjection(RooArgSet(made.mean))
    assert _caches(heard("Caching")) == [("(mean)", "0")]
    for at, expected in ((-4.95, 0.00873658412723), (1.0, 0.158759878229)):
        made.x.setVal(at)
        assert projected.getVal(on) == pytest.approx(expected, rel=1e-9)
    assert _caches(heard("Caching")) == [("(x,mean)", "1")]
    nll = projected.createNLL(_three(made.x))
    heard("Caching")
    nll.getVal()
    assert _caches(heard("Caching")) == [("()", "2")]
    histogram = made.model.createHistogram("h", made.x, YVar=made.mean,
                                           ConditionalObservables=RooArgSet(made.mean))  # fmt: skip
    assert histogram is not None
    assert _caches(heard("Caching")) == [("(x)", "3")]


def test_a_convolution_is_summed_unless_the_range_leaves_some_of_it_out(heard: Any) -> None:
    made = Convolved()
    made.x.setVal(1.0)
    both, over = RooArgSet(made.x, made.mean), RooArgSet(made.mean)
    made.x.setRange("right", 0, 10)
    whole = made.model.createIntegral(over, NormSet=both, Range="right")  # of x's alone
    assert whole.getVal() == pytest.approx(0.158759878229, rel=1e-9)
    heard("NumericIntegration")
    made.model.createIntegral(both, NormSet=both, Range="right").getVal()
    assert heard("NumericIntegration")[0].endswith(
        "using numeric integrator RooAdaptiveIntegratorND to calculate Int(mean,x)"
    )


def _three(x: Any) -> RooDataSet:
    data = RooDataSet("d", "d", RooArgSet(x))
    for value in (-4.0, 1.0, 2.0):
        x.setVal(value)
        data.add(RooArgSet(x))
    return data


def test_a_stream_is_asked_for_before_a_trace_is_made() -> None:
    assert not messages.debugging("Tracing")
    _watch("Tracing")
    assert messages.debugging("Tracing") and not messages.debugging("LinkStateMgmt")
    service().reset()
