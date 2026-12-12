"""A composite shape's Boolean expression: ``"(A:t1+B):t2-C"`` read into a tree.

A composite names other shapes, joined by ``+`` (union), ``-`` (subtraction) and ``*``
(intersection), with parentheses. A shape, or what a pair of parentheses holds, is placed by a
named matrix after a colon. None of the three binds tighter than another - the one written
last is done last - as in the geometry program this grammar is of: ``A+B*C`` is ``(A+B)*C``.

That program reads an expression by cutting it in two, again and again, and takes what follows
the last colon to place all of it once there is a parenthesis between that and the first sign.
So ``A-(B+C):t`` is ``A-(B+C)`` placed by ``t``, and not ``A`` less a ``B+C`` so placed; an
expression means here what it means there, and :attr:`Joined.matrix` of the whole says when one
has been taken so.
"""

from __future__ import annotations

import re
from typing import Any as Any

__all__ = ["Joined", "Leaf", "Node", "leaves", "parse"]

#: A shape's name, or a matrix's.
_NAME = r"[A-Za-z_][\w.]*"
_TOKEN = re.compile(rf"\s*(?:(?P<leaf>{_NAME}(?:\s*:\s*{_NAME})?)|(?P<op>[-+*():]))")


class Leaf(tuple):  # type: ignore[type-arg]
    """A component: the shape's name and its matrix's (empty for none)."""

    __slots__ = ()

    def __new__(cls, shape: str, matrix: str = "") -> Leaf:
        return super().__new__(cls, (shape, matrix))

    @property
    def matrix(self) -> str:
        """The name of the matrix it is placed by, empty for none."""
        return str(self[1])


class Joined(tuple):  # type: ignore[type-arg]
    """An operation: its sign, and the trees on each side of it. What is joined may itself be
    placed by a ``matrix``, and has the expression ``text`` of its own."""

    matrix: str
    text: str

    def __new__(cls, sign: str, left: Any, right: Any, matrix: str = "", text: str = "") -> Joined:
        made = super().__new__(cls, (sign, left, right))
        made.matrix, made.text = matrix, text
        return made


Node = Joined
Tree = Leaf | Joined


# -- whether it is an expression -------------------------------------------------------------


def _tokens(expression: str) -> list[str]:
    found, at, text = [], 0, expression.strip()
    while at < len(text):
        match = _TOKEN.match(text, at)
        if match is None:
            raise ValueError(f"the composite shape expression {expression!r} cannot be read "
                             f"at {text[at:]!r}")  # fmt: skip
        found.append(match.group("leaf") or match.group("op"))
        at = match.end()
    return found


class _Reader:
    """What checks that an expression is one, and says what is wrong if it is not."""

    def __init__(self, expression: str) -> None:
        self.tokens = _tokens(expression)
        self.expression = expression

    def refused(self, why: str) -> ValueError:
        return ValueError(f"the composite shape expression {self.expression!r} {why}")

    def _next(self) -> str:
        if not self.tokens:
            raise self.refused("ends too soon")
        return self.tokens.pop(0)

    def _at(self, signs: str) -> bool:
        return bool(self.tokens) and self.tokens[0] in signs

    def term(self) -> None:
        token = self._next()
        if token == "(":
            self.joined()
            if self._next() != ")":
                raise self.refused("has an unclosed parenthesis")
            if self._at(":"):
                self.tokens.pop(0)
                self._next()
        elif token in "+-*):":
            raise self.refused(f"has {token!r} where a shape should be")

    def joined(self) -> None:
        self.term()
        while self._at("+-*"):
            self.tokens.pop(0)
            self.term()


# -- what it says ----------------------------------------------------------------------------


def _levels(text: str) -> list[tuple[int, str, int]]:
    """Each sign, colon and closing parenthesis: where it is, and how deep in parentheses."""
    found, level = [], 0
    for at, char in enumerate(text):
        level += char == "("
        level -= char == ")"
        if char in "+-*:)":
            found.append((at, char, level))
    return found


def _bracketed(text: str) -> bool:
    """Whether one pair of parentheses holds all of it."""
    closed = [at for at, char, level in _levels(text) if char == ")" and level == 0]
    return text.startswith("(") and closed[:1] == [len(text) - 1]


def _placed(text: str) -> tuple[str, str]:
    """What is placed, and by which matrix: what follows the last colon outside parentheses,
    where no sign is, or where the first comes before the last of the parentheses."""
    levels = _levels(text)
    signs = [(level, at) for at, char, level in levels if char in "+-*"]
    colon = max((at for at, char, level in levels if char == ":" and level == 0), default=0)
    close = max((at for at, char, level in levels if char == ")" and level == 0), default=0)
    if not colon or (signs and not min(signs)[1] < close < colon):
        return text, ""
    return text[:colon], text[colon + 1 :]


def _bare(text: str) -> str:
    while _bracketed(text):
        text = text[1:-1]
    return text


def _tree(text: str) -> Tree:
    """``text`` cut at the last of its signs that are least deep, and each side cut again."""
    text, matrix = _placed(_bare(text))
    text = _bare(text)
    signs = [(level, -at) for at, char, level in _levels(text) if char in "+-*"]
    if not signs:
        return Leaf(text, matrix)
    at = -min(signs)[1]
    return Joined(text[at], _tree(text[:at]), _tree(text[at + 1 :]), matrix, text)


def parse(expression: str) -> Tree:
    """The expression as a tree of :class:`Leaf` components and :class:`Joined` ones."""
    reader = _Reader(expression)
    reader.joined()
    if reader.tokens:
        raise reader.refused(f"has {reader.tokens[0]!r} left over")
    return _tree("".join(expression.split()))


def leaves(tree: Tree) -> list[Leaf]:
    """Every component, left to right: what drawing the composite draws."""
    if isinstance(tree, Leaf):
        return [tree]
    return leaves(tree[1]) + leaves(tree[2])
