"""Which daughters of a volume lie where: their boxes, sliced along each axis.

Finding what a point is in, or a ray meets next, starts with the few daughters
that could be there. Every daughter's box begins and ends somewhere on each
axis; those places cut the axis into slices, and each slice has the daughters
that reach into it, one bit apiece. For a ray that has just crossed into a
slice there are two shorter lists as well: the daughters that begin no earlier
than the slice, met coming from below, and those that end no later than it,
met coming from above.

An axis along which the daughters are all as long as the volume tells nothing
apart and is left out; one with a single slice is kept as its two ends only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np

__all__ = ["Slices", "extent", "overlapping", "placed_boxes", "sliced"]

Array = np.ndarray[Any, Any]

#: Two places nearer each other than this are one place.
NEAR = 1e-10
#: The eight corners of a box, in halves of its sides.
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)


def extent(half: Any, origin: Any, matrix: Any) -> tuple[Array, Array]:
    """The least and greatest corner of a box once ``matrix`` has placed it."""
    points = matrix.to_master(np.asarray(origin, dtype=float) + CORNERS * np.asarray(half))
    return points.min(axis=0), points.max(axis=0)


def placed_boxes(placed: Any) -> Array:
    """Six numbers for each ``(half, origin, matrix)`` of ``placed``: the half sides of the box
    it takes up along the axes, then the middle of it."""
    rows = []
    for half, origin, matrix in placed:
        low, high = extent(half, origin, matrix)
        rows.append([*(0.5 * (high - low)), *(0.5 * (low + high))])
    return np.array(rows, dtype=float).reshape(-1, 6)


def _whole(numbers: Iterable[int] = ()) -> Array:
    return np.array(list(numbers), dtype=np.int32)


@dataclass
class Slices:
    """One axis of a volume cut where its daughters begin and end."""

    #: 0 for an axis that tells nothing apart, 1 for one slice, 2 for slices to look in.
    priority: int = 0
    #: Where the slices meet, and the two ends.
    edges: Array = field(default_factory=lambda: np.zeros(0))
    #: Where each slice's bytes begin in ``bits``, and its two lists in ``extra``.
    starts: Array = field(default_factory=_whole)
    extra_starts: Array = field(default_factory=_whole)
    #: For each slice: how many it is met by from below and from above, and then which.
    extra: Array = field(default_factory=_whole)
    #: How many daughters reach into each slice.
    counts: Array = field(default_factory=_whole)
    #: The daughters of each slice that has any, the first in the lowest bit.
    bits: Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))


def _merged(places: Array) -> Array:
    """``places`` in order, each that is the one before it again left out."""
    kept: list[float] = []
    for place in np.sort(places):
        if not kept or abs(kept[-1] - place) > NEAR:
            kept.append(float(place))
    return np.array(kept)


def _cut(edges: Array, low: Array, high: Array) -> Slices:
    """The slices between ``edges`` with what lies in each, of daughters from ``low`` to
    ``high``."""
    starts: list[int] = []
    extra_starts: list[int] = []
    counts: list[int] = []
    extra: list[int] = []
    bits: list[Array] = []
    for index, (begins, ends) in enumerate(pairwise(edges)):
        inside = (low - ends <= -NEAR) & (high - begins >= NEAR)
        below = inside & (low - begins > -NEAR) if index else inside
        above = inside & (high - ends < NEAR)
        starts.append(sum(len(part) for part in bits))
        extra_starts.append(len(extra))
        counts.append(int(inside.sum()))
        extra += [int(below.sum()), int(above.sum())]
        extra += [int(at) for part in (below, above) for at in np.flatnonzero(part)]
        if inside.any():
            bits.append(np.packbits(inside, bitorder="little"))
    return Slices(2, edges, _whole(starts), _whole(extra_starts), _whole(extra), _whole(counts),
                  np.concatenate(bits))  # fmt: skip


def _axis(low: Array, high: Array, start: float, end: float) -> Slices | None:
    """One axis, from ``start`` to ``end`` in the volume; none if the daughters have no
    length along it."""
    edges = _merged(np.concatenate([low, high]))
    if len(edges) < 2:
        return None
    if len(edges) > 2:
        return _cut(edges, low, high)
    if edges[0] - start < NEAR and edges[1] - end > -NEAR:
        return Slices()
    return Slices(1, edges)


def sliced(boxes: Array, half: Any, origin: Any) -> tuple[Slices, Slices, Slices] | None:
    """The three axes of a volume of the box ``half`` about ``origin``, its daughters' boxes
    being ``boxes``; none when they cannot be sliced - daughters that are flat, or several
    that no axis tells apart. A volume that is flat itself has axes that tell nothing."""
    start, end = np.asarray(origin) - half, np.asarray(origin) + half
    if not bool((start < end).all()):
        return Slices(), Slices(), Slices()
    low, high = boxes[:, 3:] - boxes[:, :3], boxes[:, 3:] + boxes[:, :3]
    found = [_axis(low[:, at], high[:, at], float(start[at]), float(end[at])) for at in range(3)]
    x, y, z = found
    if x is None or y is None or z is None:
        return None
    if len(boxes) > 1 and not (x.priority or y.priority or z.priority):
        return None
    return x, y, z


def overlapping(boxes: Array, which: int) -> list[int]:
    """The other daughters whose boxes the box of daughter ``which`` reaches into."""
    low, high = boxes[:, 3:] - boxes[:, :3], boxes[:, 3:] + boxes[:, :3]
    met = ((high[which] - low) * (high - low[which]) > 0).all(axis=1)
    return [int(at) for at in np.flatnonzero(met) if at != which]
