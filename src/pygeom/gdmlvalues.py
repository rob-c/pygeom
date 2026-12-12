"""The numbers of a GDML file: each may be an expression of its constants and of units.

``x="2*half_width + 1.5*cm"`` is as good a number to GDML as ``x="7"``. The units are names
like any other, worth what they are in centimetres, degrees, GeV and seconds, and a file's own
``<constant>``, ``<variable>`` and ``<quantity>`` are added to them as they are read.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

__all__ = ["GdmlError", "Values"]

#: A radian in degrees, which is what an angle is in here.
RADIAN = 180.0 / math.pi
#: A kilogram, for a charge of one electron and the units above: joules, seconds and metres.
KILOGRAM = 1.0e-9 / 1.602176487e-19 * 1.0e-4
#: What each unit and constant GDML knows by name is.
NAMES: dict[str, float] = {
    "mm": 0.1, "millimeter": 0.1, "cm": 1.0, "centimeter": 1.0, "m": 100.0, "meter": 100.0,
    "km": 1.0e5, "kilometer": 1.0e5, "rad": RADIAN, "radian": RADIAN, "deg": 1.0, "degree": 1.0,
    "pi": math.pi, "twopi": 2 * math.pi, "avogadro": 6.02214076e23,
    "gev": 1.0, "GeV": 1.0, "mev": 1.0e-3, "MeV": 1.0e-3, "kev": 1.0e-6, "keV": 1.0e-6,
    "ev": 1.0e-9, "eV": 1.0e-9, "s": 1.0, "ms": 1.0e-3, "us": 1.0e-6, "ns": 1.0e-9,
    "kg": KILOGRAM, "g": 1.0e-3 * KILOGRAM, "mg": 1.0e-6 * KILOGRAM,
}  # fmt: skip
#: What a ``unit="..."`` may say, in any case of letters, and what it multiplies by.
UNITS: dict[str, float] = {
    "mm": 0.1, "millimeter": 0.1, "milimeter": 0.1, "cm": 1.0, "centimeter": 1.0,
    "m": 100.0, "meter": 100.0, "km": 1.0e5, "kilometer": 1.0e5, "rad": RADIAN,
    "radian": RADIAN, "deg": 1.0, "degree": 1.0, "ev": 1.0e-9, "electronvolt": 1.0e-9,
    "kev": 1.0e-6, "kiloelectronvolt": 1.0e-6, "mev": 1.0e-3, "megaelectronvolt": 1.0e-3,
    "gev": 1.0, "gigaelectronvolt": 1.0, "pi": math.pi, "avogadro": 6.02214076e23,
}  # fmt: skip
#: The functions an expression may call.
FUNCTIONS: dict[str, Callable[..., float]] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
    "atan": math.atan, "atan2": math.atan2, "sinh": math.sinh, "cosh": math.cosh,
    "tanh": math.tanh, "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
    "log10": math.log10, "abs": abs, "pow": math.pow, "min": min, "max": max, "int": int,
}  # fmt: skip
OPERATORS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}  # fmt: skip


class GdmlError(ValueError):
    """The file is not one this reader accepts: the message says what it lacks."""


class Values:
    """What every name of a file is worth, and what an expression of them comes to."""

    def __init__(self) -> None:
        self.names = dict(NAMES)

    def number(self, text: str) -> float:
        """``text`` as a number: one written out, or an expression."""
        try:
            value = float(text)
        except ValueError:
            value = self._evaluated(text)
        if not math.isfinite(value):
            raise GdmlError(f"{text!r} comes to {value}, which is no size or place")
        return value

    def _evaluated(self, text: str) -> float:
        try:
            return float(self._worth(ast.parse(text.strip().replace("^", "**"), mode="eval").body))
        except GdmlError:
            raise
        except (SyntaxError, ArithmeticError, TypeError, ValueError) as refused:
            raise GdmlError(f"{text!r} is no expression GDML can evaluate: {refused}") from None

    def _worth(self, node: Any) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            return self._named(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inside = self._worth(node.operand)
            return -inside if isinstance(node.op, ast.USub) else inside
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](self._worth(node.left), self._worth(node.right))
        return self._called(node)

    def _named(self, name: str) -> float:
        if name not in self.names:
            raise GdmlError(f"the file uses {name!r} as a number, which it has not defined")
        return self.names[name]

    def _called(self, node: Any) -> float:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FUNCTIONS:  # fmt: skip
            return FUNCTIONS[node.func.id](*(self._worth(value) for value in node.args))
        raise GdmlError(f"the file has {ast.unparse(node)!r} for a number, which is not an "
                        f"expression of numbers, names, + - * / ^ and functions")  # fmt: skip

    def scale(self, unit: str) -> float:
        """What a ``unit`` attribute multiplies by."""
        if unit.lower() not in UNITS:
            raise GdmlError(f"the file states the unknown unit {unit!r}")
        return UNITS[unit.lower()]
