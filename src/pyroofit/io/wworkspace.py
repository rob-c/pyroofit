"""A RooFit object's key and its ProcessID preserve proxy references in native ROOT files.

A workspace, a dataset, a fit result, a variable, a density or a collection of them, or one of
RooStats' results, is written as ROOT writes it on its own: :data:`RECORDS` makes its record,
and :func:`write_object` puts it in a directory, with the process identity every node's list of
proxies names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

try:
    from pyrootfile.buffer import Buffer
    from pyrootfile.container import Key
except ImportError:  # optional [root] extra
    Buffer: Any = None
    Key: Any = None

from pyroofit import errors as _errors

from ..pdfs.prodpdf import unmarked
from .layouts import LAYOUTS, descriptions
from .processids import SESSION
from .records import collection, linked, named, put, record
from .stream import Streamed
from .wdata import binned, dataset
from .wfit import fit_result
from .wnodes import Nodes
from .wplot import frame
from .wresults import hypothesis_test, inverted, sampling
from .wstream import Writer


class Payload:
    """The generic file writer supplies the key length needed by object references."""

    def __init__(self, value: Streamed, title: str) -> None:
        self.value = value
        self.classname = value.cls
        self.title = title
        self.process_id_needed = True

    def root_payload(self, keylen: int) -> tuple[bytes, tuple[str, ...], dict[Any, bytes]]:
        writer = Writer(keylen)
        writer.object(self.value, self.classname)
        return bytes(writer.buf.data), tuple(writer.described), described(writer.used)


def described(used: set[str]) -> dict[Any, bytes]:
    """ROOT's descriptions of the classes written, and of the pairs their members hold."""
    members = {member[2] for name in used if name in LAYOUTS for member in LAYOUTS[name][1]}
    return {key: entry for key, entry in descriptions().items()
            if key[0] in used or (key[0].startswith("pair<") and _holding(key[0], members))}


def _holding(pair: str, members: set[str]) -> bool:
    """Whether a member is a map of ``pair``'s two types, or a vector of it."""
    inner = pair[len("pair<"):-1]
    return any(pair in one or f"map<{inner}>" in one for one in members)


def _record_data(nodes: Nodes, data: Any) -> Streamed:
    return RECORDS[data.ClassName()](nodes, data)


def _generic(value: Any) -> Streamed:
    """An object kept beside the model: a ``ModelConfig``, the one kind with a record here."""
    from .wmodels import model_config

    if value.ClassName() != "RooStats::ModelConfig":
        raise _errors.unsupported_error(
            f"Writing a workspace holding a {value.ClassName()} is not implemented. "
            "Write that object to the file beside the workspace instead."
        )
    return model_config(value)


def _workspace_record(nodes: Nodes, value: Any) -> Streamed:
    """``RooWorkspace``: its nodes first, which its datasets, sets and snapshots stand beside."""
    made = record("RooWorkspace")
    named(made, value.GetName(), value.GetTitle())
    objects = list(value._nodes.values())
    put(made, "_allOwnedNodes", nodes.listed(objects, owned=True))
    put(made, "_dataList", linked([_record_data(nodes, data) for data in value._data.values()]))
    put(made, "_embeddedDataList",
        linked([nodes.embedded(data, binned) for data in value._embedded.values()]))
    put(made, "_genObjects", linked([_generic(one) for one in value._generic.values()]))
    put(made, "_namedSets", {name: nodes.listed(list(group))
                             for name, group in value._sets.items()})
    put(made, "_snapshots", linked([nodes.listed(snapshot, name, True)
                                   for name, snapshot in value._snapshots.items()]))
    nodes.finalize_links(objects)
    return made


def _node(nodes: Nodes, value: Any) -> Streamed:
    """A variable or density on its own, with everything it is made of."""
    made = nodes.node(value)
    nodes.finalize_links(list(value._walk()))
    return made


def _collected(nodes: Nodes, value: Any) -> Streamed:
    """A set or list: its members, and everything they are made of."""
    made = collection(value.ClassName(), [nodes.node(one) for one in value], value.GetName())
    nodes.finalize_links(list({id(one): one for top in value for one in top._walk()}.values()))
    return made


#: What makes the record of each class that is not a node of a model.
RECORDS: dict[str, Callable[[Nodes, Any], Streamed]] = {
    "RooArgList": _collected,
    "RooArgSet": _collected,
    "RooDataHist": binned,
    "RooDataSet": dataset,
    "RooFitResult": fit_result,
    "RooPlot": frame,
    "RooStats::HypoTestInverterResult": inverted,
    "RooStats::HypoTestResult": hypothesis_test,
    "RooStats::SamplingDistribution": sampling,
    "RooWorkspace": _workspace_record,
}


def workspace(value: Any, process_id: int) -> Payload:
    """The payload of a workspace, or of any other object RooFit writes."""
    nodes = Nodes(process_id)
    with unmarked():
        made = RECORDS.get(value.ClassName(), _node)(nodes, value)
    payload = Payload(made, value.GetTitle())
    payload.process_id_needed = bool(nodes.nodes)
    return payload


def write_into(value: Any, directory: Any, name: str) -> int:
    """``WriteTObject``: the key's size, as ROOT counts it, the directory having noted the key."""
    writer = directory._writable()
    identity = write_workspace(writer, name, value)
    key = directory._note_key(name, value.GetTitle(), value.ClassName())
    key._key = written_key(writer, name, value.ClassName())
    if identity is not None:
        process = directory.GetFile()._note_key(*identity, "TProcessID")
        process._key = written_key(writer._file, identity[0], "TProcessID")
    return int(key.GetNbytes())


def write_workspace(directory: Any, name: str, value: Any) -> tuple[str, str] | None:
    with SESSION.lock:
        top = directory._file
        process_id, needed = SESSION.file_index(top)
        payload = workspace(value, process_id)
        directory.write(name, payload)
        if not payload.process_id_needed or not needed:
            return None
        identity = record("TProcessID")
        named(identity, f"ProcessID{process_id}", SESSION.title)
        top.write(f"ProcessID{process_id}", Payload(identity, SESSION.title))
        SESSION.remember(top, process_id)
        return f"ProcessID{process_id}", SESSION.title


def written_key(directory: Any, name: str, classname: str) -> Key:
    """The encoded header retains the actual compression, cycle and committed byte count.

    The newest cycle, whatever order the list keeps it in: ``TDirectory::WriteTObject``'s
    ``kOverwrite`` leaves a newer cycle in front of the one it replaces.
    """
    here, leaf = directory._place(name)
    keys = [Key(Buffer(raw)) for raw in here._keys]
    found = [key for key in keys if key.name == leaf and key.classname == classname]
    return max(found, key=lambda key: key.cycle)


def output(filename: str, recreate: bool) -> Any:
    from pyroofit.hooks import create_file as create
    from pyroofit.hooks import update_file as update

    if recreate:
        return create(filename)
    try:
        return update(filename)
    except FileNotFoundError:
        return create(filename)
