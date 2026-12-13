"""Where a point is and where a ray goes, against the answers of the program it was learnt from.

Random geometries of boxes and assemblies, overlapping and turned, some with places that come
before the tree, were followed by that program; the rays kept are those that between them take
every way through the engine.
"""

from __future__ import annotations

import pytest

from navigated import Builder, Follower, Geometry, fused, geometries
from pygeom.navigate import Track

GEOMETRIES = list(geometries())


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=lambda geometry: geometry.name)
def test_every_ray_goes_where_it_went_there_to_the_last_bit(geometry: Geometry) -> None:
    way = Builder(geometry, Track(fused)).navigator()
    for words, answers in geometry.rays:
        assert Follower(way, words).answers() == answers


def _numbers(line: str) -> tuple[list[str], list[float]]:
    """A line's words, and its numbers apart."""
    words, numbers = [], []
    for word in line.split():
        if word.startswith(("0x", "-0x")):
            numbers.append(float.fromhex(word))
        else:
            words.append(word)
    return words, numbers


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=lambda geometry: geometry.name)
def test_rounding_each_product_by_itself_finds_the_same_places(geometry: Geometry) -> None:
    """The answers were printed by a program that rounds a product and its sum once. Twice moves
    each number by a few units in its last place, which are 2e-16 of it, along at most 25 steps."""
    way = Builder(geometry, Track()).navigator()
    for words, answers in geometry.rays:
        for said, answer in zip(Follower(way, words).answers(), answers, strict=True):
            (names, numbers), (others, expected) = _numbers(said), _numbers(answer)
            assert names == others
            assert numbers == pytest.approx(expected, rel=1e-12, abs=1e-12)
