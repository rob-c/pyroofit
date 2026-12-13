"""``ConfigParser``: HistFactory's XML documents read into measurements, or refused in words.

What each element becomes, and the words of each refusal, were compared with what ROOT
6.40.04's ``hist2workspace -v`` says of the same documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.dom import minidom

import pytest

from pyroofit.histfactory.configparser import ConfigParser
from pyroofit.histfactory.systematics import HistFactoryError
from pyroofit.histfactory.xmlnodes import number, words

CHANNEL = '<Channel Name="c" InputFile="f.root" HistoPath="/d"><Sample Name="s" HistoName="h"/>\
</Channel>'
MEASUREMENT = '<Measurement Name="M"><POI>mu</POI></Measurement>'
SAID = "[#2] ERROR:HistFactory -- "


def element(text: str) -> Any:
    return minidom.parseString(text).documentElement


@pytest.fixture
def parser() -> ConfigParser:
    """A parser in the middle of a channel: the file and directory its elements default to."""
    made = ConfigParser()
    made._file, made._path, made._channel = "f.root", "/d", "c"
    return made


class Documents:
    """A driver and a channel document in a directory of their own."""

    def __init__(self, place: Path) -> None:
        self.place = place

    def read(self, inside: str, channel: str = CHANNEL, attributes: str = "") -> Any:
        (self.place / "channel.xml").write_text(channel)
        text = inside.replace("INPUT", f"<Input>{self.place}/channel.xml</Input>")
        (self.place / "d.xml").write_text(f"<Combination{attributes}>{text}</Combination>")
        return ConfigParser().GetMeasurementsFromXML(str(self.place / "d.xml"))


@pytest.fixture
def documents(tmp_path: Path) -> Documents:
    return Documents(tmp_path)


# -- the pieces ---------------------------------------------------------------------------


def test_a_number_is_what_a_string_starts_with() -> None:
    assert (number(" 1."), number(".3"), number("-2e-1x"), number("5 6")) == (1.0, 0.3, -0.2, 5.0)
    with pytest.raises(ValueError, match="'high' is not a number"):
        number("high")


def test_names_are_parted_by_spaces_and_backslashes_only() -> None:
    assert words(" Lumi  alpha_a\\alpha_b\tc ") == ["Lumi", "alpha_a", "alpha_b\tc"]


# -- a driver document --------------------------------------------------------------------


def test_every_measurement_has_every_channel_and_function(documents: Documents) -> None:
    made = documents.read(
        '<!-- a comment --><Function Name="r" Expression="sqrt(mu)" Dependents="mu[0,3]"/>INPUT'
        '<Measurement Name="M" Lumi="2." LumiRelErr="0.2" BinLow="1" BinHigh="3" ExportOnly="True">'
        '<POI><!-- both -->mu nu</POI><ParamSetting Const="True">Lumi alpha_a</ParamSetting>'
        '<ParamSetting Const="False">beta</ParamSetting><ParamSetting Val="1.5">mu</ParamSetting>'
        '</Measurement><Measurement Name="N"/>',
        attributes=' OutputFilePrefix="out/p"',
    )
    first, second = made
    assert (first.GetName(), first.GetOutputFilePrefix()) == ("M", "out/p")
    assert (first.GetLumi(), first.GetLumiRelErr()) == (2.0, 0.2)
    assert (first.GetBinLow(), first.GetBinHigh()) == (1, 3)
    assert first.GetPOIList() == ["mu", "nu"]
    assert first.GetConstantParams() == ["Lumi", "alpha_a"]
    assert first.GetParamValues() == {"mu": 1.5}
    assert (second.GetLumi(), second.GetLumiRelErr(), second.GetBinHigh()) == (1.0, 0.1, 1)
    for one in made:
        assert one.GetPreprocessFunctions() == ["expr::r('sqrt(mu)',{mu[0,3]})"]
        assert [channel.GetName() for channel in one.GetChannels()] == ["c"]
    assert first.GetChannels()[0] is not second.GetChannels()[0]


def test_the_channels_found_are_said_on_the_line_the_functions_continue(
    documents: Documents, capsys: Any
) -> None:
    documents.read(f'INPUT<Function Name="r" Expression="e" Dependents="d"/>{MEASUREMENT}')
    said = capsys.readouterr().out
    channel = f"{documents.place}/channel.xml"
    assert (f"Found Channels:  {channel}[#2] INFO:HistFactory -- Parsing FunctionConfig\n"
            "[#2] INFO:HistFactory -- Created Preprocess Function: expr::r('e',{d})\n\n"
            "[#2] INFO:HistFactory -- Creating new measurement:\n") in said  # fmt: skip
    assert "Found Measurements:  M\n" in said
    assert "ERROR" not in said


def test_a_document_that_is_not_there_or_not_xml_says_why(tmp_path: Path, capsys: Any) -> None:
    with pytest.raises(HistFactoryError, match="loading of the XML document"):
        ConfigParser().GetMeasurementsFromXML(str(tmp_path / "no.xml"))
    assert capsys.readouterr().err == (
        f'I/O warning : failed to load "{tmp_path}/no.xml": No such file or directory\n'
        f'Loading of xml document "{tmp_path}/no.xml" failed\n'
    )
    (tmp_path / "bad.xml").write_text("<Combination>\n")
    with pytest.raises(HistFactoryError):
        ConfigParser().GetMeasurementsFromXML(str(tmp_path / "bad.xml"))
    said = capsys.readouterr().err
    assert said.startswith(f"{tmp_path}/bad.xml:2: parser error : no element found\n")
    with pytest.raises(HistFactoryError, match="Loading of xml document"):
        ConfigParser().ParseChannelXMLFile(str(tmp_path / "no.xml"))


def test_a_driver_must_be_a_combination(tmp_path: Path, capsys: Any) -> None:
    (tmp_path / "d.xml").write_text("<Channel/>")
    with pytest.raises(HistFactoryError):
        ConfigParser().GetMeasurementsFromXML(str(tmp_path / "d.xml"))
    assert f"{SAID}Error: Driver DOCTYPE not equal to 'Combination'\n" in capsys.readouterr().out


@pytest.mark.parametrize(("inside", "attributes", "why"), [
    ("INPUT", ' Other="1"', " Error: Unknown attribute for 'Combination' encountered: Other"),
    ("<Input/>", "", "Error: node: TXMLNode has no text."),
    ("INPUT", "", "Error: No Measurements found in XML Driver File"),
    ("INPUT<Other/>", "", "Error: Unknown node found in Measurement Driver XML: Other"),
    ('INPUT<Function Name="r" Dependents="d"/>', "",
     "Error processing PreprocessFunction: Expression attribute is empty"),
    ('INPUT<Measurement Foo="1"/>', "", "Found unknown XML attribute in Measurement: Foo"),
    ("INPUT<Measurement><Foo/></Measurement>", "",
     "Found XML child of Measurement with unknown name: Foo"),
    ("INPUT<Measurement><POI/></Measurement>", "", "Error: node: TXMLNode has no text."),
    ('INPUT<Measurement><ParamSetting Foo="1">a</ParamSetting></Measurement>', "",
     "Found tag attribute with unknown name in ParamSetting: Foo"),
    ('INPUT<Measurement><Asimov Foo="1"/></Measurement>', "",
     "Found tag attribute with unknown name in ConstraintTerm: Foo"),
    ('INPUT<Measurement><ConstraintTerm Type="Gamma">a</ConstraintTerm></Measurement>', "",
     "Error: Encountered unknown type for ConstraintTerm: Gamma"),
])  # fmt: skip
def test_what_is_wrong_in_a_driver_is_said_as_root_says_it(
    documents: Documents, capsys: Any, inside: str, attributes: str, why: str
) -> None:
    with pytest.raises(HistFactoryError, match=r"^HistFactory - "):
        documents.read(inside, attributes=attributes)
    assert capsys.readouterr().out.endswith(f"{SAID}{why}\n")


def test_a_driver_with_no_channels_is_refused(documents: Documents, capsys: Any) -> None:
    with pytest.raises(HistFactoryError, match="names no input channels"):
        documents.read(MEASUREMENT)
    assert capsys.readouterr().err == "no input channels found\n"


def test_constraint_terms_change_how_systematics_are_constrained(parser: ConfigParser) -> None:
    term = '<ConstraintTerm Type="{}" RelativeUncertainty="{}">{}</ConstraintTerm>'
    made = parser.CreateMeasurementFromDriverNode(element(
        "<Measurement>" + term.format("Gamma", ".3", "a b") + term.format("Uniform", "1", "u")
        + term.format("LogNormal", ".2", "l") + term.format("Other", ".2", "ignored")
        + '<ConstraintTerm Type="NoConstraint">n</ConstraintTerm></Measurement>'))  # fmt: skip
    assert made.GetGammaSyst() == {"a": 0.3, "b": 0.3}
    assert (made.GetUniformSyst(), made.GetLogNormSyst()) == ({"u": 1.0}, {"l": 0.2})
    assert made.GetNoSyst() == {"n": 1.0}


def test_an_asimov_dataset_fixes_parameters_at_a_value_or_where_they_are(
    parser: ConfigParser, capsys: Any
) -> None:
    made = parser.CreateMeasurementFromDriverNode(element(
        '<Measurement Mode="comb"><Asimov Name="one" FixParams="mu=0 Lumi"/><Asimov Name="two"/>'
        "</Measurement>"))  # fmt: skip
    one, two = made.GetAsimovDatasets()
    assert (one.GetName(), two.GetName()) == ("one", "two")
    assert (one.GetParamsToSet(), one.GetParamsToFix()) == ({"mu": 0.0}, {"mu": True, "Lumi": True})
    said = capsys.readouterr().out
    assert "ASIMOV - Param Name: mu Param Val: 0\n" in said
    assert "Asimov Dataset with name: two added, but no parameters are set to be fixed" in said
    assert "\n INFO: Mode attribute is deprecated and no longer supported, will ignore\n" in said


def test_no_measurement_node_is_warned_of(parser: ConfigParser, capsys: Any) -> None:
    assert parser.CreateMeasurementFromDriverNode(None).GetName() == ""
    assert "Input driver node is undefined, ignoring" in capsys.readouterr().out


# -- a channel document -------------------------------------------------------------------


def read_channel(tmp_path: Path, text: str) -> Any:
    (tmp_path / "c.xml").write_text(text)
    return ConfigParser().ParseChannelXMLFile(str(tmp_path / "c.xml"))


def test_a_samples_file_is_its_systematics_and_not_the_next_samples(tmp_path: Path) -> None:
    sys = '<HistoSys Name="y" HistoNameLow="l" HistoNameHigh="h"/>'
    channel = read_channel(tmp_path, f"""<Channel Name="c" InputFile="f" HistoPath="/d">
        <!-- the data --> <Data HistoName="data"/> <Data Name="more" HistoName="m" InputFile="g"/>
        <StatErrorConfig RelErrorThreshold="0.1" ConstraintType="Gaussian" Other="passed over"/>
        <Sample Name="s" HistoName="h" InputFile="own" HistoPath="/o">{sys}</Sample>
        <Sample Name="t" HistoName="h" NormalizeByTheory="False">{sys}</Sample></Channel>""")
    data, [more] = channel.GetData(), channel.GetAdditionalData()
    assert (data.GetInputFile(), data.GetHistoPath(), data.GetHistoName()) == ("f", "/d", "data")
    assert (more.GetName(), more.GetInputFile(), more.GetHistoPath()) == ("more", "g", "/d")
    config = channel.GetStatErrorConfig()
    assert (config.GetRelErrorThreshold(), config.GetConstraintType()) == (0.1, 0)
    first, second = channel.GetSamples()
    assert (first.GetNormalizeByTheory(), second.GetNormalizeByTheory()) == (True, False)
    assert (first.GetChannelName(), second.GetInputFile()) == ("c", "f")
    for sample, where in ((first, ("own", "/o")), (second, ("f", "/d"))):
        [found] = sample.GetHistoSysList()
        assert (found.GetInputFileLow(), found.GetHistoPathHigh()) == where


@pytest.mark.parametrize(("text", "why"), [
    ("<Other/>",
     " DOCTYPE for channels must be 'Channel'  Check that your XML is properly written"),
    ("<Channel/>", "Error: Channel created with no name"),
    ('<Channel Foo="1"/>', " Error: Unknown attribute for 'Channel' encountered: Foo"),
    ('<Channel Name="c"><Foo/></Channel>',
     "Error: Encountered node in Channel with unknown name: Foo"),
    ('<Channel Name="c" InputFile="f"><Data Name="d" HistoName="h"/></Channel>',
     "Error: You can only rename the datasets of additional data sets.    Remove the 'Name=d' tag "
     "from channel: c"),
])  # fmt: skip
def test_what_is_wrong_in_a_channel_is_said_as_root_says_it(
    tmp_path: Path, capsys: Any, text: str, why: str
) -> None:
    with pytest.raises(HistFactoryError):
        read_channel(tmp_path, text)
    assert capsys.readouterr().out.endswith(f"{SAID}{why}\n")


def test_a_channels_histogram_name_is_passed_over(tmp_path: Path, capsys: Any) -> None:
    read_channel(tmp_path, '<Channel HistoName="h" Name="c"/>')
    said = capsys.readouterr().out
    assert f"{SAID}Use of HistoName in Channel is deprecated\n{SAID}This will be ignored\n" in said


# -- what is inside a sample --------------------------------------------------------------


def test_each_kind_of_systematic_joins_its_own_list(parser: ConfigParser, capsys: Any) -> None:
    sample = parser.CreateSampleElement(element(
        '<Sample Name="s" HistoName="h" NormalizeByTheory="true"><!-- five kinds, and two -->'
        '<NormFactor Name="n" Val="1" Low="0" High="3"/><OverallSys Name="o" Low=".9" High="1.1"/>'
        '<HistoSys Name="y" HistoFileLow="lf" HistoPathLow="/l" HistoNameLow="l"'
        ' HistoNameHigh="h"/><ShapeSys Name="p" HistoName="e" ConstraintType="Poisson"/>'
        '<ShapeFactor Name="f"/><HistoFactor Name="no"/>'
        '<StatError Activate="True" HistoName="rel"/></Sample>'))  # fmt: skip
    [norm], [overall] = sample.GetNormFactorList(), sample.GetOverallSysList()
    assert (norm.GetName(), norm.GetVal(), norm.GetLow(), norm.GetHigh()) == ("n", 1.0, 0.0, 3.0)
    assert (overall.GetName(), overall.GetLow(), overall.GetHigh()) == ("o", 0.9, 1.1)
    [shape] = sample.GetHistoSysList()
    assert (shape.GetInputFileLow(), shape.GetHistoPathLow()) == ("lf", "/l")
    assert (shape.GetInputFileHigh(), shape.GetHistoPathHigh()) == ("f.root", "/d")
    [errors], [free] = sample.GetShapeSysList(), sample.GetShapeFactorList()
    assert (errors.GetConstraintType(), errors.GetInputFile()) == (1, "f.root")
    assert (free.GetName(), free.HasInitialShape()) == ("f", False)
    assert sample.GetHistoFactorList() == []
    assert f"{SAID}WARNING: HistoFactor not yet supported\n" in capsys.readouterr().out
    stat = sample.GetStatError()
    assert (stat.GetActivate(), stat.GetUseHisto()) == (True, True)
    assert (stat.GetInputFile(), stat.GetHistoPath()) == ("f.root", "/d")


def test_a_histogram_where_it_says_it_is_keeps_its_place(parser: ConfigParser) -> None:
    where = 'HistoName="h" InputFile="g" HistoPath="/o"'
    stat = parser.ActivateStatError(element(f'<StatError Activate="false" {where}/>'))
    assert (stat.GetActivate(), stat.GetInputFile(), stat.GetHistoPath()) == (False, "g", "/o")
    errors = parser.MakeShapeSys(element(f'<ShapeSys Name="p" ConstraintType="Gauss" {where}/>'))
    assert (errors.GetConstraintType(), errors.GetInputFile()) == (0, "g")
    assert errors.GetHistoPath() == "/o"
    shape = parser.MakeShapeFactor(element(
        f'<ShapeFactor Name="f" Val="2" Low="1" High="4" Const="True" {where}/>'))  # fmt: skip
    assert (shape.GetVal(), shape.GetLow(), shape.GetHigh()) == (2.0, 1.0, 4.0)
    assert (shape.IsConstant(), shape.GetInputFile(), shape.GetHistoPath()) == (True, "g", "/o")


def test_a_samples_own_errors_need_no_histogram(parser: ConfigParser) -> None:
    stat = parser.ActivateStatError(element('<StatError Activate="True"/>'))
    assert (stat.GetActivate(), stat.GetUseHisto(), stat.GetInputFile()) == (True, False, "")


def test_a_histo_factor_is_made_with_only_where_to_look(parser: ConfigParser) -> None:
    made = parser.MakeHistoFactor(element("<HistoFactor/>"))
    assert (made.GetName(), made.GetInputFileLow(), made.GetHistoPathHigh()) == ("", "f.root", "/d")


@pytest.mark.parametrize(("method", "text", "why"), [
    ("CreateDataElement", '<Data Foo="1"/>',
     " Error: Unknown attribute for 'Data' encountered: Foo"),
    ("CreateDataElement", "<Data/>", "Error: Data Node has no HistoName"),
    ("CreateDataElement", '<Data InputFile="" HistoName="h"/>',
     "Error: Data Node has no InputFile"),
    ("CreateStatErrorConfigElement", '<S ConstraintType=""/>',
     "Error: Bad Value for StatErrorConfig Constraint Type Found"),
    ("CreateSampleElement", '<Sample Foo="1"/>',
     " Error: Unknown attribute for 'Sample' encountered: Foo"),
    ("CreateSampleElement", "<Sample/>", "Error: Sample Node has no Name"),
    ("CreateSampleElement", '<Sample Name="s" HistoName="h"><Foo/></Sample>',
     "Error: Encountered node in Sample with unknown name: Foo"),
    ("CreateSampleElement", '<Sample NormalizeByTheory="TRUE"/>',
     "Error: In Sample Expected either 'True' or 'False' but found: TRUE"),
    ("CreateSampleElement", '<Sample NormalizeByTheory=""/>',
     "Error: In Sample Expected either 'True' or 'False' but found empty"),
    ("MakeNormFactor", '<N Const="True"/>',
     "Error: Encountered Element in NormFactor with unknown name: Const"),
    ("MakeNormFactor", "<N/>", "Error: NormFactor Node has no Name"),
    ("MakeNormFactor", '<N Name="n" Low="3" High="1"/>',
     "Error: NormFactor: n has lower limit >= its upper limit:  Lower: 3 Upper: 1. Please Fix"),
    ("MakeNormFactor", '<N Name="n" Val="5" Low="0" High="3"/>',
     "Error: NormFactor: n has initial value not within its range:  Val: 5 Lower: 0 Upper: 3. "
     "Please Fix"),
    ("MakeHistoSys", '<H Name="y" HistoNameHigh="h"/>',
     "Error: HistoSysSample Node has no HistoNameLow"),
    ("MakeHistoSys", '<H InputFile="f"/>',
     "Error: Encountered Element in HistoSys with unknown name: InputFile"),
    ("MakeOverallSys", "<O/>", "Error: Encountered OverallSys with no name"),
    ("MakeShapeFactor", "<F/>", "Error: Encountered ShapeFactor with no name"),
    ("MakeShapeFactor", '<F Name="f" HistoName=""/>',
     "Error: ShapeFactor: f is configured to have an initial shape, but its histogram doesn't have "
     "a name"),
    ("MakeShapeSys", '<P Name="p"/>', "Error: Encountered ShapeSys with no HistoName"),
    ("MakeShapeSys", '<P ConstraintType=""/>', "Error: ShapeSys Constraint type is empty"),
    ("ActivateStatError", '<S Foo="1"/>',
     "Error: Encountered Element in ActivateStatError with unknown name: Foo"),
])  # fmt: skip
def test_what_is_wrong_in_an_element_is_said_as_root_says_it(
    parser: ConfigParser, capsys: Any, method: str, text: str, why: str
) -> None:
    with pytest.raises(HistFactoryError):
        getattr(parser, method)(element(text))
    assert capsys.readouterr().out.endswith(f"{SAID}{why}\n")


def test_an_unknown_constraint_type_is_said_on_cout(parser: ConfigParser, capsys: Any) -> None:
    with pytest.raises(HistFactoryError, match="unknown ShapeSys Constraint type: Flat"):
        parser.MakeShapeSys(element('<P ConstraintType="Flat"/>'))
    said = "Error: Encountered unknown ShapeSys Constraint type: Flat\n"
    assert capsys.readouterr().out.endswith(f"-- Making ShapeSys\n{said}")
