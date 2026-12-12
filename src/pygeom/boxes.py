"""The box about a solid that goes only part of the way round, worked out and not measured.

A solid of revolution seen along its axis is a ring, or a sector of one. The
sector reaches as far as its corners do - where each of its two radii is at
each end - unless it crosses an axis, where it reaches as far as its outer
radius. Measuring the facets a solid is drawn with gives less: the facets'
corners need not fall where the sector is widest.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["boxed", "crosses", "hollow_sphere", "sector"]

Array = np.ndarray[Any, Any]
#: Angles nearer each other than this are one.
NEAR = 1e-10


def crosses(angle: float, start: float, turn: float) -> bool:
    """Whether a sector of ``turn`` degrees from ``start`` goes over ``angle``."""
    return (angle - start) % 360.0 <= turn


def sector(inner: float, outer: float, start: float, turn: float) -> tuple[Array, Array]:
    """The least and greatest ``x, y`` of a ring's sector, its angles in degrees."""
    ends = np.array([math.radians(start), math.radians(start + turn)])
    turned = np.array([np.cos(ends), np.sin(ends)])
    corners = np.concatenate([outer * turned, inner * turned], axis=1)
    low, high = corners.min(axis=1), corners.max(axis=1)
    for axis in range(2):
        if crosses(90.0 * axis, start, turn):
            high[axis] = outer
        if crosses(180.0 + 90.0 * axis, start, turn):
            low[axis] = -outer
    return low, high


def boxed(flat: tuple[Array, Array], bottom: float, top: float) -> tuple[Array, Array]:
    """The half sides and the middle of a box of the sector ``flat`` from ``bottom`` to
    ``top``."""
    low, high = np.array([*flat[0], bottom]), np.array([*flat[1], top])
    return 0.5 * (high - low), 0.5 * (high + low)


def hollow_sphere(inner: float, outer: float, polar: tuple[float, float],
                  turned: tuple[float, float]) -> tuple[Array, Array]:  # fmt: skip
    """The half sides and middle of the box about a shell between two ``polar`` angles and
    ``turned`` from one angle to another, all in degrees."""
    (above, below), (start, end) = polar, turned
    if abs(abs(below - above) - 180.0) < NEAR and abs(abs(end - start) - 360.0) < NEAR:
        return np.full(3, outer), np.zeros(3)
    sines = [math.sin(math.radians(angle)) for angle in polar]
    widest = outer if min(polar) <= 90.0 <= max(polar) else outer * max(sines)
    heights = [radius * math.cos(math.radians(angle)) for radius in (outer, inner)
               for angle in polar]  # fmt: skip
    turn = end - start if end >= start else end - start + 360.0
    return boxed(sector(inner * min(sines), widest, start, turn), min(heights), max(heights))
