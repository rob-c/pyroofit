"""The interpolation codes of HistFactory's two systematics, set and printed as ROOT does.

``FlexibleInterpVar`` and ``PiecewiseInterpolation`` each keep one code a parameter, saying how
to go between its low and its high variation. A code that does not exist is refused in a
message and the one there kept; code 3, which was always the same as 2, becomes it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..arg import configuration_changed
from ..messages import ERROR, INFO, log
from ..real import RooAbsReal

__all__ = ["InterpCodes"]


class InterpCodes(RooAbsReal):
    """What the two classes say alike of their codes."""

    #: What ROOT's messages call the class, and the greatest code it knows.
    CODED = ""
    GREATEST_CODE = 5
    #: The parameters, and a code for each.
    params: Any
    _codes: list[int]

    def _begin_codes(self, codes: Iterable[int] | None) -> None:
        """The codes a constructor is given, or zero for every parameter."""
        self._codes = [0] * len(self.params)
        for at, code in enumerate(codes if codes is not None else ()):
            self._set_code(at, int(code))

    def _set_code(self, at: int, code: int) -> None:
        """``Detail::setInterpolationCode``: the code checked, and said to be wrong if it is."""
        known = 0 <= code <= self.GREATEST_CODE
        if not known or code == 3:
            instead = (
                "defaulting to code 2" if known else f"keeping current code {self._codes[at]}"
            )
            log(self, ERROR, "InputArguments",
                f"{self.CODED}::setInterpCode ERROR: {self.params[at].GetName()} with unknown "
                f"interpolation code {code}, {instead}")  # fmt: skip
        if known:
            self._codes[at] = 2 if code == 3 else code

    def setInterpCode(self, param: Any, code: int, silent: bool = False) -> None:
        """``setInterpCode(param, code)``: how the one parameter's variations are gone between."""
        at = self.params.index(param)
        if at < 0:
            said = f"{self.CODED}::setInterpCode ERROR:  {param.GetName()} is not in list"
            log(self, ERROR, "InputArguments", said)
            return
        self._set_code(at, int(code))
        configuration_changed(self)

    def setAllInterpCodes(self, code: int) -> None:
        """``setAllInterpCodes(code)``: every parameter's the same."""
        for at in range(len(self._codes)):
            self._set_code(at, int(code))
        if self._codes:
            configuration_changed(self)

    def interpolationCodes(self) -> list[int]:
        return list(self._codes)

    def printAllInterpCodes(self) -> None:
        """``printAllInterpCodes()``: a message a parameter with its code."""
        for at, (param, code) in enumerate(zip(self.params, self._codes, strict=True)):
            log(self, INFO, "InputArguments", f"interp code for {param.GetName()} = {code}")
            self._print_suspect(at)

    def _print_suspect(self, at: int) -> None:
        """What is said besides of a parameter whose variations look wrong: here, nothing."""
