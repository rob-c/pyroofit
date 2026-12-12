"""The factory's operators that edit a model: ``SIMCLONE``, ``MSIMCLONE`` and ``EDIT``.

``SIMCLONE::s(model, $SplitParam({a,b},cat[A,B]))`` is :class:`~.simwstool.RooSimWSTool`'s
``build`` spelt in the factory's language, ``MSIMCLONE`` the same for several prototypes, and
``EDIT::new(model, old=substitute)`` is :class:`~.customizer.RooCustomizer`'s replacement. What
each makes is already in the workspace when it is done, which is why these are kept apart from
:mod:`.factoryops`, whose operators hand back something still to be imported.
"""

from __future__ import annotations

from typing import Any

from pyroofit import errors as _errors

from .factory import split
from .messages import WARNING, log

__all__ = ["edit", "msimclone", "simclone"]


def _tool(text: str) -> tuple[str, list[str]]:
    """``$Name(a,b)`` as its name and its arguments, unbuilt."""
    name, _, inner = text.partition("(")
    return name, split(inner[:-1]) if inner.endswith(")") else []


def _listed(factory: Any, owner: str, text: str) -> str:
    """The names in ``text``, ``{a,b}`` or ``c[A,B]``, whatever it declares made on the way."""
    inner = text[1:-1] if text.startswith("{") and text.endswith("}") else text
    made = [factory.build_arg(owner, n, one) for n, one in enumerate(split(inner))]
    return ",".join(one.GetName() for one in made)


def _wrong_count(tool: str, given: list[str], wanted: int) -> Exception:
    return _errors.unsupported_error(
        f"Incorrect number of arguments in {tool}, have {len(given)}, expect {wanted}"
    )


def _split_rule(factory: Any, owner: str, rule: Any, tool: str, args: list[str]) -> bool:
    """``$SplitParam(a,c)`` or ``$SplitParamConstrained(a,c,state)`` put in ``rule``; whether
    ``tool`` was either."""
    wanted = {"$SplitParam": 2, "$SplitParamConstrained": 3}.get(tool)
    if wanted is None:
        return False
    if len(args) != wanted:
        raise _wrong_count(tool, args, wanted)
    rule.splitParameterConstrained(
        _listed(factory, owner, args[0]), _listed(factory, owner, args[1]), *(args[2:] or [""])
    )
    return True


def _restriction(config: Any, tool: str, args: list[str]) -> bool:
    """``$Restrict(c,{A,B})`` put in ``config``; whether ``tool`` was that."""
    if tool not in ("$Restrict", "$SplitRestrict"):
        return False
    if len(args) != 2:
        raise _wrong_count(tool, args, 2)
    config.restrictBuild(args[0], args[1])
    return True


def _built(factory: Any, name: str, config: Any, verbose: bool) -> Any:
    from .simwstool import RooSimWSTool

    made = RooSimWSTool(factory.w).build(name, config, verbose)
    if made is None:
        raise _errors.unsupported_error(
            f"RooSimWSTool could not build {name}: the message before this one says what the "
            "workspace lacks"
        )
    return made


def _unknown(operator: str, name: str, text: str) -> Exception:
    return _errors.unsupported_error(
        f"{operator}::{name} was given {text}, which is not one of its rules"
    )


def simclone(factory: Any, name: str, args: list[str]) -> Any:
    """``SIMCLONE::s(model, $SplitParam(...), $SplitParamConstrained(...), $Restrict(...))``."""
    from .simwstool import RooSimWSTool

    prototype = factory.build_arg(name, 0, args[0]).GetName()
    rule = RooSimWSTool.SplitRule(prototype)
    config = RooSimWSTool.BuildConfig(prototype, rule)
    verbose = False
    for text in args[1:]:
        tool, given = _tool(text)
        if tool == "$Verbose":
            verbose = given != ["0"]
        elif not (
            _split_rule(factory, name, rule, tool, given) or _restriction(config, tool, given)
        ):
            raise _unknown("SIMCLONE", name, text)
    return _built(factory, name, config, verbose)


def msimclone(factory: Any, name: str, args: list[str]) -> Any:
    """``MSIMCLONE::s(master, $AddPdf(state, model, $SplitParam(...)), ..., $Restrict(...))``."""
    from .simwstool import RooSimWSTool

    config = RooSimWSTool.MultiBuildConfig(factory.build_arg(name, 0, args[0]).GetName())
    for text in args[1:]:
        tool, given = _tool(text)
        if tool == "$AddPdf":
            prototype = factory.build_arg(name, 1, given[1]).GetName()
            rule = RooSimWSTool.SplitRule(prototype)
            for inner in given[2:]:
                if not _split_rule(factory, name, rule, *_tool(inner)):
                    raise _unknown("MSIMCLONE", name, inner)
            config.addPdf(given[0], prototype, rule)
        elif not _restriction(config, tool, given):
            raise _unknown("MSIMCLONE", name, text)
    return _built(factory, name, config, False)


def _substitute(factory: Any, name: str, index: int, text: str) -> Any:
    if text.startswith("$REMOVE"):
        raise _errors.unsupported_error(
            f"EDIT::{name} asks for a term to be taken out with $REMOVE, which is not "
            "implemented: build the product again without that term instead"
        )
    made = factory.build_arg(name, index, text)
    return factory.w.arg(made.GetName())


def edit(factory: Any, name: str, args: list[str]) -> Any:
    """``EDIT::new(model, old=substitute, ...)``: a copy of ``model`` with nodes replaced.

    What the replacements do not touch is shared with the original. Edited under its own name,
    the original steps aside: it and its nodes that changed become ``<name>_orig``.
    """
    from .customizer import RooCustomizer

    top = factory.build_arg(name, 0, args[0])
    same = top.GetName() == name
    customizer = RooCustomizer(top, "" if same else name)
    for index, text in enumerate(args[1:], start=1):
        old, equals, new = text.partition("=")
        if not equals:
            raise _errors.unsupported_error(
                f"EDIT::{name} was given {text}, and expects original=substitute"
            )
        original = factory.w.arg(old.strip())
        substitute = _substitute(factory, name, index, new.strip())
        if original is None or substitute is None:
            log(None, WARNING, "ObjectHandling", "RooCustomizer::CustIFace::create() WARNING: "
                "input or replacement of a replacement operation not found, operation "
                "ignored")  # fmt: skip
            continue
        customizer.replaceArg(original, substitute)
    made = customizer.build(False)
    if same:
        factory.w.step_aside([one.GetName() for one in customizer.cloneBranchList()], "orig")
    made.SetName(name)
    factory.w.Import(made, Silence=True)
    return factory.w.arg(name)
