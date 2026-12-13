"""How far a point may move in any direction before it could meet a surface.

A step shorter than that needs no search at all. The distance is at most the real one to
the nearest surface - of the current volume, of a daughter, of a neighbour it overlaps or
of a prioritised place - and nothing at all on a surface itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from math import sqrt

from .frames import BIG, TOLERANCE
from .search import Search
from .tree import Volume

__all__ = ["Safety"]


class Safety(Search):
    """A navigation that can say how near the nearest surface is."""

    def _touching(self) -> float:
        self.safe, self.on_boundary = 0.0, True
        return 0.0

    def _priority_safety(self) -> float:
        return BIG if self.priority is None else self.priority.safety(self.point, self.safe)

    def safety(self, inside: bool = False) -> float:
        """The distance from ``point``; with ``inside``, only what lies within the current
        place is looked at, and nothing further than the distance found already."""
        if self.on_boundary:
            self.safe = 0.0
            return 0.0
        if self.outside:
            self.safe = self.top.volume.shape.safety(self.point, False)
            if self.safe < TOLERANCE:
                return self._touching()
            return min(self.safe, self._priority_safety())
        if not inside:
            self.safe = self.current.volume.shape.safety(self.local(), True)
            if self.safe < TOLERANCE:
                return self._touching()
        self.safe = min(self.safe, self._priority_safety())
        return self._among_daughters(inside)

    def _among_daughters(self, inside: bool) -> float:
        """The distance brought down to the nearest daughter's, and the neighbours'."""
        volume, point = self.current.volume, self.local()
        for index in self._near(volume, point):
            near = volume.places[index].safety(point)
            if near < TOLERANCE:
                return self._touching()
            self.safe = min(self.safe, near)
        if self.many and not inside and (volume.places or self.overlapping):
            self._among_neighbours()
        return self.safe

    def _near(self, volume: Volume, point: tuple[float, float, float]) -> Iterator[int]:
        """The daughters whose boxes are nearer than the distance found by then."""
        lookup = volume.lookup
        for index in range(len(volume.places)):
            if lookup is None or not lookup.is_past(point, index, self.safe):
                yield index

    def _among_neighbours(self) -> None:
        """In a place that may overlap others: its mothers' surfaces, and its neighbours'."""
        self.push(self.safe_level() + 1)
        while self.overlapping:
            met = self.current.overlaps
            self.up()
            point, volume = self.local(), self.current.volume
            held = volume.shape.contains(point)
            self._nearer(volume.shape.safety(point, held))
            if held:
                self._neighbours(met, point)
        self._mothers_above()
        self.pop()
        if self.safe < TOLERANCE:
            self._touching()

    def _nearer(self, near: float) -> None:
        if 0 <= near < self.safe:
            self.safe = near

    def _neighbours(self, met: Iterable[int], point: tuple[float, float, float]) -> None:
        for index in met:
            place = self.current.volume.places[index]
            if place.holds(point):
                self.down(index)
                near = self.safety(inside=True)
                self.up()
            else:
                near = place.safety(point)
            self._nearer(near)

    def _mothers_above(self) -> None:
        """The surfaces of overlapping places further up, and of what each is placed in."""
        up, many, below = 1, self.many, False
        while many:
            place, frame = self.places[self.level - up], self.frames[self.level - up]
            many -= below
            if below or place.overlapping:
                self.safe = min(self.safe, place.volume.shape.safety(frame.to_local(self.point),
                                                                     True))  # fmt: skip
                below = place.overlapping
            up += 1

    def safe_level(self) -> int:
        """The level of the first place up the branch that overlaps nothing."""
        level = self.level
        while level and self.places[level].overlapping:
            level -= 1
        return level

    def is_safe(self, step: float) -> bool:
        """Whether a step is within the safety worked out last, and what is left of that if
        so."""
        if self.last_safety < TOLERANCE:
            return False
        if step < TOLERANCE:
            self.safe = self.last_safety - step
            return True
        fma, (a, b, c), (x, y, z) = self.track.muladd, self.last_point, self.point
        x, y, z = x - a, y - b, z - c
        left = self.last_safety - sqrt(fma(z, z, fma(x, x, y * y)))
        if left < step:
            return False
        self.safe = left
        return True
