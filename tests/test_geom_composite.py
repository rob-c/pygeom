"""Composite shapes' expressions, read as the geometry program they come from reads them."""

from __future__ import annotations

import pytest

from pygeom.composite import Joined, Leaf, leaves, parse


@pytest.mark.parametrize(
    ("expression", "tree", "text"),
    [
        ("A+B*C", ("*", ("+", ("A", ""), ("B", "")), ("C", "")), "A+B"),
        ("A*B+C", ("+", ("*", ("A", ""), ("B", "")), ("C", "")), "A*B"),
        ("A + B : t * C", ("*", ("+", ("A", ""), ("B", "t")), ("C", "")), "A+B:t"),
        ("(A+B)-C*(A)", ("*", ("-", ("+", ("A", ""), ("B", "")), ("C", "")), ("A", "")),
         "(A+B)-C"),
    ],
)  # fmt: skip
def test_the_operation_written_last_is_the_last_one_done(
    expression: str, tree: object, text: str
) -> None:
    read = parse(expression)
    assert read == tree
    assert read[1].text == text  # what is joined first, as it was written


def test_what_is_in_parentheses_is_placed_by_the_matrix_after_them() -> None:
    read = parse("(A+B):t-C:u")
    assert isinstance(read, Joined)
    assert (read.matrix, read[1].matrix, read[2].matrix) == ("", "t", "u")
    assert read[1].text == "A+B"
    assert parse("((A:t+B))") == ("+", ("A", "t"), ("B", ""))
    assert parse("(A):t") == Leaf("A", "t")


def test_the_last_matrix_after_parentheses_that_follow_a_sign_places_it_all() -> None:
    """As the program the grammar is of cuts it, whatever it looks to say."""
    read = parse("A+(B:t*(C-A):u):v")
    within = read[2]
    assert isinstance(read, Joined)
    assert (read.matrix, read.text) == ("v", "A+(B:t*(C-A):u)")
    assert (within.matrix, within.text, within[2].matrix) == ("u", "B:t*(C-A)", "")
    assert leaves(read) == [("A", ""), ("B", "t"), ("C", ""), ("A", "")]


@pytest.mark.parametrize(
    ("expression", "said"),
    [("A+", "ends too soon"), ("A+B:", "':' left over"), ("(A+B C", "unclosed parenthesis"),
     (":A", "where a shape"),
     ("A+-B", "where a shape"), ("A B", "'B' left over"), ("A+$", "cannot be read at"),
     ("(A:t", "ends too soon")],
)  # fmt: skip
def test_an_expression_that_does_not_read_is_refused_saying_where(
    expression: str, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        parse(expression)
