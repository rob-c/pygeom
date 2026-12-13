"""The tree navigation walks: volumes, the places they are put, and the solids they fill.

A solid answers four questions, each of a point in its own coordinates: whether it holds
the point, how far a ray inside goes before it leaves, how far one outside goes before it
enters, and how near the surface is at the least. :class:`Block` answers them for a box.
An assembly has no surface of its own: :class:`Cluster` asks its daughters, and leaves
with the assembly which of them answered, for the navigator to go down into.

A distance that is longer than the step a caller still cares about may be given as
:data:`~pygeom.navigate.frames.BIG`, so a caller compares and never adds it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from .frames import BIG, Frame, Point, Track
from .slices import Lookup, corners, placed_box

__all__ = ["Block", "Cluster", "Place", "Shape", "Volume", "enclosing"]

#: Each axis with the two others.
AXES = ((0, 1, 2), (1, 0, 2), (2, 0, 1))


class Shape(Protocol):
    """What navigation asks of a solid; ``half`` and ``origin`` are the box it takes up."""

    half: tuple[float, ...]
    origin: tuple[float, ...]

    def contains(self, point: Point) -> bool: ...

    def leave(self, point: Point, direction: Point) -> float:
        """How far a ray from ``point``, inside, goes to the surface."""

    def enter(self, point: Point, direction: Point, step: float) -> float:
        """How far a ray from ``point``, outside, goes to the surface, within ``step``."""

    def safety(self, point: Point, inside: bool) -> float:
        """A distance in which no direction meets the surface."""


class Block:
    """A box of half sides ``half`` about ``origin``."""

    __slots__ = ("half", "muladd", "origin")

    def __init__(self, track: Track, half: Point, origin: Point = (0.0, 0.0, 0.0)) -> None:
        self.muladd = track.muladd
        self.half: tuple[float, ...] = tuple(float(v) for v in half)
        self.origin: tuple[float, ...] = tuple(float(v) for v in origin)

    def contains(self, point: Point) -> bool:
        (x, y, z), (a, b, c), (dx, dy, dz) = point, self.origin, self.half
        return abs(z - c) <= dz and abs(x - a) <= dx and abs(y - b) <= dy

    def leave(self, point: Point, direction: Point) -> float:
        """The nearest of the three faces ahead; nothing at all if one is already behind."""
        least, half, origin = BIG, self.half, self.origin
        for at in (0, 1, 2):
            way = direction[at]
            if way == 0:
                continue
            inside = point[at] - origin[at]
            far = (half[at] - inside) / way if way > 0 else -(half[at] + inside) / way
            if far < 0:
                return 0.0
            if far < least:
                least = far
        return least

    def enter(self, point: Point, direction: Point, step: float) -> float:
        (a, b, c), (dx, dy, dz) = self.origin, self.half
        place = (point[0] - a, point[1] - b, point[2] - c)
        gaps = (abs(place[0]) - dx, abs(place[1]) - dy, abs(place[2]) - dz)
        furthest = max(gaps)
        if furthest >= step:
            return BIG
        if furthest <= 0:
            at = gaps.index(furthest)  # inside after all: at the nearest face, or leaving by it
            return BIG if place[at] * direction[at] > 0 else 0.0
        return self._face(place, gaps, direction)

    def _face(self, place: Point, gaps: Point, direction: Point) -> float:
        """The distance to the face the ray comes in by: ahead, and met within its edges."""
        half, fma = self.half, self.muladd
        for at, one, two in AXES:
            gap, way = gaps[at], direction[at]
            if gap < 0 or place[at] * way >= 0:
                continue
            far = gap / abs(way)
            if (abs(fma(far, direction[one], place[one])) <= half[one]
                    and abs(fma(far, direction[two], place[two])) <= half[two]):  # fmt: skip
                return far
        return BIG

    def safety(self, point: Point, inside: bool) -> float:
        gaps = [abs(p - o) - h for p, o, h in zip(point, self.origin, self.half, strict=True)]
        return min(-gap for gap in gaps) if inside else max(gaps)


class Place:
    """A volume put in its mother by ``frame``, perhaps reaching into its neighbours."""

    __slots__ = ("frame", "name", "overlapping", "overlaps", "still", "tag", "volume")

    def __init__(self, volume: Volume, frame: Frame, name: str = "", overlapping: bool = False,
                 tag: Any = None) -> None:  # fmt: skip
        self.volume, self.frame, self.name = volume, frame, name
        self.overlapping, self.tag = overlapping, tag
        #: Whether the placement moves nothing, so needs no working out.
        self.still = frame.is_identity()
        #: The neighbours its box reaches into, once its mother's daughters are sliced.
        self.overlaps: list[int] = []

    def holds(self, point: Point) -> bool:
        """Whether the volume, placed, holds a point of its mother's."""
        return self.volume.shape.contains(self.frame.to_local(point))

    def safety(self, point: Point) -> float:
        """How near a point of its mother's, outside it, the volume is at the least."""
        return self.volume.shape.safety(self.frame.to_local(point), False)


class Volume:
    """A solid of a medium, and what is placed in it; without a solid, an assembly.

    ``told`` says its daughters are sliced along the axes, which finds the same daughters
    sooner; they are tried one by one otherwise. ``boxes`` are what the daughters took up when
    they were sliced, for a volume whose daughters have changed since and have not been sliced
    again: the slices are then as wrong as they were left. ``around`` is the same of an
    assembly's own box, half its sides and its middle."""

    __slots__ = ("assembly", "candidate", "current", "lookup", "medium", "name", "named", "next",
                 "places", "shape", "tag")  # fmt: skip

    def __init__(self, track: Track, shape: Shape | None = None, places: Iterable[Place] = (),
                 medium: Any = None, told: bool = True, name: str = "", tag: Any = None,
                 boxes: Sequence[Sequence[float]] | None = None,
                 around: tuple[Point, Point] | None = None) -> None:  # fmt: skip
        self.places = places = list(places)
        self.medium, self.name, self.tag = medium, name, tag
        self.assembly = shape is None
        self.shape: Shape = Cluster(track, self, around) if shape is None else shape
        #: The daughters of an assembly last found to hold a point, and to be met by a ray;
        #: below nought before any was, and always in a volume with a solid of its own.
        self.current = self.next = -1
        #: Whether the prioritised places are known to reach into this volume.
        self.candidate = False
        self.lookup: Lookup | None = self._sliced(track, boxes) if told and places else None
        self.named: dict[str, int] = {}
        for at, place in enumerate(self.places):
            self.named.setdefault(place.name, at)

    def _sliced(self, track: Track, boxes: Sequence[Sequence[float]] | None) -> Lookup | None:
        if boxes is None:
            boxes = [placed_box(place.volume.shape.half, place.volume.shape.origin, place.frame)
                     for place in self.places]  # fmt: skip
        lookup = Lookup.of(track, boxes, self.shape.half, self.shape.origin)
        for at, place in enumerate(self.places):
            if lookup is not None and place.overlapping:
                place.overlaps = lookup.met(at)
        return lookup


def enclosing(places: Sequence[Place]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The box around every placed volume: half its sides and its middle."""
    if not places:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    ends = [corners(place.volume.shape.half, place.volume.shape.origin, place.frame)
            for place in places]  # fmt: skip
    low = [min(axis) for axis in zip(*(end[0] for end in ends), strict=True)]
    high = [max(axis) for axis in zip(*(end[1] for end in ends), strict=True)]
    return (tuple(0.5 * (b - a) for a, b in zip(low, high, strict=True)),
            tuple(0.5 * (a + b) for a, b in zip(low, high, strict=True)))  # fmt: skip


class Cluster(Block):
    """What an assembly's daughters take up, and the box around them."""

    __slots__ = ("track", "volume")

    def __init__(self, track: Track, volume: Volume,
                 around: tuple[Point, Point] | None = None) -> None:  # fmt: skip
        super().__init__(track, *(around or enclosing(volume.places)))
        self.track, self.volume = track, volume

    def contains(self, point: Point) -> bool:
        if not super().contains(point):
            return False
        volume = self.volume
        among = range(len(volume.places)) if volume.lookup is None else volume.lookup.at(point)
        for at in among:
            if volume.places[at].holds(point):
                volume.current = volume.next = at
                return True
        return False

    def leave(self, point: Point, direction: Point) -> float:
        """An assembly is never left, only the daughter in it that the ray is in."""
        return BIG

    def enter(self, point: Point, direction: Point, step: float) -> float:
        far = 0.0
        if not super().contains(point):
            # A hundredth of the way to the box, or a millionth, brings the start nearer.
            far = min(0.01 * super().enter(point, direction, step), 1e-6)
            if far > step:
                return BIG
            point = [self.muladd(far, way, p) for p, way in zip(point, direction, strict=True)]
        least = self._nearest(point, direction, step - far)
        return BIG if least is None else far + least

    def _nearest(self, point: Point, direction: Point, step: float) -> float | None:
        """The distance to the first daughter met within ``step``, which is remembered."""
        volume, found = self.volume, False
        lookup, few = volume.lookup, len(volume.places) < 5
        everyone: Iterable[Iterable[int]] = [range(len(volume.places))]
        rounds = everyone if lookup is None or few else lookup.along(point, direction)
        for among in rounds:
            for at in among:
                if few and lookup is not None and lookup.is_beyond(point, at, step):
                    continue
                place = volume.places[at]
                far = place.volume.shape.enter(place.frame.to_local(point),
                                               place.frame.to_local_direction(direction), step)
                if far < step:
                    step, volume.next, found = far, at, True
        return step if found else None

    def safety(self, point: Point, inside: bool) -> float:
        return self._within(point) if inside else self._around(point)

    def _within(self, point: Point) -> float:
        """How near the surface is of the daughter last found to hold a point."""
        volume = self.volume
        if volume.current < 0:
            return BIG
        while volume.current >= 0:
            place = volume.places[volume.current]
            point, volume = place.frame.to_local(point), place.volume
        return volume.shape.safety(point, True)

    def _around(self, point: Point) -> float:
        """How near the nearest daughter is, those whose boxes are further left out."""
        least, lookup = BIG, self.volume.lookup
        for at, place in enumerate(self.volume.places):
            if at and lookup is not None and lookup.is_past(point, at, least):
                continue
            near = place.safety(point)
            if near <= 0.0:
                return 0.0
            least = min(least, near)
        return least
