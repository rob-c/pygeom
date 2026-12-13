"""Which daughters of a volume to try: those where a point is, then those a ray comes to.

A volume's daughters are sorted once into slices along each axis
(:func:`pygeom.voxels.sliced`). A point is in one slice of each axis, and only a daughter
in all three can hold it. A ray starts from those and then, slice by slice as it crosses
into the next, is given the daughters that begin there - each step deciding which axis's
slice it leaves first, and giving up once that is further than the nearest surface met.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from ..voxels import Slices, overlapping, sliced
from .frames import BIG, Frame, Point, Track

__all__ = ["Lookup", "corners", "placed_box"]

#: The part of a direction below which a ray never reaches the next slice.
FLAT = 1e-10
#: How far outside a daughter's box a point may be and still count as its edge.
EDGE = -1e-6


def corners(half: Point, origin: Point, frame: Frame) -> tuple[list[float], list[float]]:
    """The least and greatest place along each axis of a box ``frame`` has placed."""
    ends = [(-size + middle, size + middle) for size, middle in zip(half, origin, strict=True)]
    placed = [frame.to_master((x, y, z)) for x in ends[0] for y in ends[1] for z in ends[2]]
    axes = list(zip(*placed, strict=True))
    return [min(axis) for axis in axes], [max(axis) for axis in axes]


def placed_box(half: Point, origin: Point, frame: Frame) -> list[float]:
    """Six numbers of a placed box: half its sides along the axes, then its middle."""
    low, high = corners(half, origin, frame)
    return [*(0.5 * (b - a) for a, b in zip(low, high, strict=True)),
            *(0.5 * (a + b) for a, b in zip(low, high, strict=True))]  # fmt: skip


def _bits(axis: Slices, at: int, size: int) -> int:
    """The daughters of one slice, a bit apiece."""
    if not axis.counts[at]:
        return 0
    start = int(axis.starts[at])
    return int.from_bytes(axis.bits[start : start + size].tobytes(), "little")


class Axis:
    """One axis's slices as a ray uses them."""

    __slots__ = ("above", "below", "edges", "last", "masks", "priority")

    def __init__(self, axis: Slices, size: int) -> None:
        self.priority = axis.priority
        self.edges = [float(edge) for edge in axis.edges]
        #: The index of the last edge: a place there or beyond is in no slice.
        self.last = len(self.edges) - 1
        self.masks = [_bits(axis, at, size) for at in range(len(axis.counts))]
        self.below: list[list[int]] = []
        self.above: list[list[int]] = []
        extra = [int(v) for v in axis.extra]
        for start in map(int, axis.extra_starts):
            first, second = start + 2, start + 2 + extra[start]
            self.below.append(extra[first:second])
            self.above.append(extra[second : second + extra[start + 1]])

    def mask(self, at: int) -> int | None:
        """Who is in slice ``at``: nobody outside them all, anybody if it is the only one."""
        if at < 0 or at >= self.last:
            return 0
        return self.masks[at] if self.priority == 2 else None


class Ray:
    """A ray's way through the slices: where it is along each axis and how far it can go."""

    __slots__ = ("axes", "inverse", "limits", "point", "seen", "slices", "ways")

    def __init__(self, axes: tuple[Axis, ...], point: Point, direction: Point) -> None:
        self.axes, self.point = axes, point
        self.ways = [0 if abs(d) < FLAT else (1 if d > 0 else -1) for d in direction]
        self.inverse = [1.0 / d if way else BIG
                        for d, way in zip(direction, self.ways, strict=True)]  # fmt: skip
        self.slices = [bisect_right(axis.edges, p) - 1 if axis.priority else -2
                       for axis, p in zip(axes, point, strict=True)]  # fmt: skip
        #: The daughters the ray began among, which are not given to it again.
        self.seen = 0
        self.limits: list[float] = []

    def limit(self, half: Point, origin: Point) -> None:
        """How far the ray goes before it is past the last slice of each axis, or past the
        volume's own box where an axis has none."""
        for at, (axis, way) in enumerate(zip(self.axes, self.ways, strict=True)):
            if not way:
                self.limits.append(BIG)
                continue
            if axis.priority:
                gap = axis.edges[-1 if way > 0 else 0] - self.point[at]
            else:
                gap = origin[at] - self.point[at] + way * half[at]
            self.limits.append(gap * self.inverse[at])

    def _edge(self, at: int, most: float) -> tuple[float, bool] | None:
        """How far the next slice of an axis is, and whether the ray must go on to it because
        there is nothing for it in this one; none when it ends first."""
        axis, way, slice_ = self.axes[at], self.ways[at], self.slices[at]
        edge = slice_ + 1 if way > 0 else slice_
        if edge < 0 or edge > axis.last:
            return None
        far = (axis.edges[edge] - self.point[at]) * self.inverse[at]
        forced = axis.mask(slice_) == 0
        return None if forced and far > most else (far, forced)

    def _next(self, step: float) -> tuple[int, float, list[float], bool] | None:
        """Which axis's slice is left first, how far that is, how far each is, and whether
        the ray is forced there past the others."""
        most = min(step, *self.limits)
        if min(self.limits) < 0:
            return None
        far, forced = list(self.limits), []
        for at, axis in enumerate(self.axes):
            if axis.priority and self.ways[at]:
                found = self._edge(at, most)
                if found is None:
                    return None
                far[at] = found[0]
                forced += [at] if found[1] else []
        if forced:
            first = max(forced, key=lambda at: far[at])
            return first, far[first], far, True
        first = far.index(min(far))
        return None if far[first] >= most else (first, far[first], far, False)

    def _catch_up(self, at: int, far: float) -> None:
        """Move along axis ``at`` to the slice the ray is in after going ``far``."""
        axis, way = self.axes[at], self.ways[at]
        place = self.point[at] + far / self.inverse[at]
        edges, last, slice_ = axis.edges, axis.last, self.slices[at] + way
        if way > 0:
            while slice_ < last and edges[slice_ + 1] < place:
                slice_ += 1
        else:
            while slice_ >= 0 and edges[slice_] > place:
                slice_ -= 1
        self.slices[at] = slice_

    def _enter(self, first: int) -> int | list[int]:
        """Who the slice just entered adds: those of it in the other axes' slices too."""
        axis, among = self.axes[first], -1
        for at, other in enumerate(self.axes):
            mask = other.mask(self.slices[at]) if at != first and other.priority == 2 else None
            among &= -1 if mask is None else mask
        if axis.priority == 1:
            return among
        held = axis.below if self.ways[first] > 0 else axis.above
        among &= ~self.seen
        return [one for one in held[self.slices[first]] if among >> one & 1]

    def advance(self, step: float) -> int | list[int] | None:
        """The daughters the next slice adds - as bits if it is the only slice of its axis -
        or none when the ray has gone as far as ``step`` or out of the volume."""
        found = self._next(step)
        if found is None:
            return None
        first, distance, far, forced = found
        self.slices[first] += self.ways[first]
        if forced:
            for at in range(3):
                if at != first and distance > far[at] and self.ways[at]:
                    self._catch_up(at, distance)
        return self._enter(first)


class Lookup:
    """The slices of one volume's daughters, and their boxes."""

    __slots__ = ("_listed", "axes", "boxes", "count", "everyone", "half", "origin", "table",
                 "track")  # fmt: skip

    def __init__(self, track: Track, table: Any, axes: tuple[Slices, ...], half: Point,
                 origin: Point) -> None:  # fmt: skip
        self.track, self.table = track, table
        self.count = len(table)
        size = 1 + ((self.count - 1) >> 3)
        self.axes = tuple(Axis(axis, size) for axis in axes)
        self.boxes = [tuple(float(v) for v in row) for row in table]
        self.half, self.origin = half, origin
        self.everyone = (1 << self.count) - 1
        self._listed: dict[int, list[int]] = {}

    @classmethod
    def of(cls, track: Track, boxes: Sequence[Sequence[float]], half: Point,
           origin: Point) -> Lookup | None:  # fmt: skip
        """The slices of daughters taking up ``boxes``, or none when nothing tells them apart."""
        table = np.array(boxes, dtype=float).reshape(-1, 6)
        axes = sliced(table, half, origin)
        return None if axes is None else cls(track, table, axes, half, origin)

    def met(self, which: int) -> list[int]:
        """The daughters whose boxes the box of daughter ``which`` reaches into."""
        return overlapping(self.table, which)

    def _indices(self, mask: int) -> list[int]:
        """The daughters of a set of bits, the lowest first."""
        mask &= self.everyone
        if mask not in self._listed:
            self._listed[mask] = [at for at in range(self.count) if mask >> at & 1]
        return self._listed[mask]

    def _alone(self, point: Point) -> list[int]:
        """The only daughter, if the point is within its ends on every axis that has them."""
        for axis, place in zip(self.axes, point, strict=True):
            if axis.edges and not axis.edges[0] <= place <= axis.edges[1]:
                return []
        return [0]

    def at(self, point: Point) -> list[int]:
        """The daughters that could hold ``point``. Several that no axis has slices for but
        one is the only slice of cannot be told apart, and none of them is ever found."""
        if self.count == 1:
            return self._alone(point)
        among, told = -1, False
        for axis, place in zip(self.axes, point, strict=True):
            if axis.priority:
                mask = axis.mask(bisect_right(axis.edges, place) - 1)
                if mask == 0:
                    return []
                if mask is not None:
                    among, told = among & mask, True
        return self._indices(among) if told else []

    def along(self, point: Point, direction: Point) -> Iterator[list[int]]:
        """The daughters a ray may meet, slice by slice: the ones where it starts first, then
        what each slice it crosses into adds, up to the step found by then."""
        ray = Ray(self.axes, point, direction)
        first = self.at(point)
        for one in first:
            ray.seen |= 1 << one
        yield first
        ray.limit(self.half, self.origin)
        while True:
            more = ray.advance(self.track.step)
            if more is None:
                return
            if isinstance(more, int):
                ray.seen = more
                more = self._indices(more)
            yield more

    def is_beyond(self, point: Point, which: int, reach: float) -> bool:
        """Whether the box of daughter ``which`` is further from ``point`` than ``reach``."""
        box, fma = self.boxes[which], self.track.muladd
        most, square = reach * reach * (1.0 + 1e-10), 0.0
        for at in range(3):
            gap = abs(point[at] - box[at + 3]) - box[at]
            if gap > EDGE:
                square = fma(gap, gap, square)
            if square > most:
                return True
        return False

    def is_past(self, point: Point, which: int, safe: float) -> bool:
        """Whether that box is no nearer ``point`` than ``safe``, so need not be looked at."""
        box, fma, square = self.boxes[which], self.track.muladd, 0.0
        for at in range(3):
            gap = abs(point[at] - box[at + 3]) - box[at]
            if gap > safe:
                return True
            if gap > 0:
                square = fma(gap, gap, square)
        return square >= safe * safe
