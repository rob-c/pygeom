"""Places that come before the tree they are in, wherever the two disagree.

When volumes have been moved after the tree was built, one may reach into a neighbour
that hides part of it. The places named here are kept beside the tree, each where the
world sees it, and asked before it: a point in one of them is in that one whatever the
tree says, and a ray meets it through whatever volume the ray is in. Only volumes known
to be reached into need asking, so a caller may name them; otherwise those found to be
are told to the caller as a ray meets them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .frames import BIG, TOLERANCE, Point
from .state import State
from .tree import Place, Volume

__all__ = ["Entry", "Priority"]

#: How much nearer a place must be than another already met to be taken instead.
NEARER = 1e-8


class Entry:
    """One prioritised place: how to go to it, and the branch it is the end of."""

    __slots__ = ("branch", "route", "tag")

    def __init__(self, state: State, route: Sequence[int], tag: Any = None) -> None:
        self.route, self.tag = list(route), tag
        state.follow(self.route)
        self.branch = state.places[1 : state.level + 1]

    def is_where(self, state: State) -> bool:
        """Whether ``state`` is in this very place."""
        return (state.level == len(self.branch)
                and self.branch == state.places[1 : state.level + 1])  # fmt: skip


class Priority:
    """The prioritised places of one navigation.

    ``named`` says that the volumes they reach into have been named - their ``candidate``
    set - and that no others need asking; ``reached`` is called with each volume that is
    found to be reached into when they have not. Each route is followed as it is taken in,
    so the navigation is left at the end of the last."""

    def __init__(self, state: State, routes: Sequence[Sequence[int]], named: bool = False,
                 reached: Callable[[Volume], None] | None = None) -> None:  # fmt: skip
        self.state, self.named = state, named
        self.reached = reached or (lambda volume: None)
        self.entries: list[Entry] = []
        places: list[Place] = []
        for route in routes:
            self.entries.append(Entry(state, route))
            places.append(Place(state.current.volume, state.frame))
        self.volume = Volume(state.track, None, places)
        #: The place a point was last found in.
        self.last: Entry | None = None

    def _among(self) -> Sequence[int]:
        return range(len(self.entries))

    def find(self, point: Point) -> Entry | None:
        """The first prioritised place that holds ``point``, if any does."""
        lookup, places = self.volume.lookup, self.volume.places
        for index in self._among() if lookup is None else lookup.at(point):
            if places[index].holds(point):
                self.last = self.entries[index]
                return self.last
        return None

    def _is_asked(self) -> bool:
        """Whether a prioritised place could matter where the navigation is now."""
        if self.named and not self.state.current.volume.candidate:
            return False
        return self.last is None or not self.last.is_where(self.state)

    def next(self, point: Point, direction: Point, step: float) -> tuple[Entry, float] | None:
        """The prioritised place a ray meets within ``step``, and how far that is."""
        if not self._is_asked():
            return None
        if len(self.entries) < 5 or self.volume.lookup is None:
            return self._next_of_few(point, direction, step)
        for among in self.volume.lookup.along(point, direction):
            if any(self.entries[index].is_where(self.state) for index in among):
                return None
            found = self._nearest(among, (point, direction), step, NEARER)
            if found is not None:
                self._reach()
                return found
        return None

    def _next_of_few(self, point: Point, direction: Point,
                     step: float) -> tuple[Entry, float] | None:  # fmt: skip
        if any(entry.is_where(self.state) for entry in self.entries):
            return None
        lookup = self.volume.lookup
        among = [index for index in self._among()
                 if lookup is None or not lookup.is_beyond(point, index, step)]  # fmt: skip
        return self._nearest(among, (point, direction), step, 0.0)

    def _nearest(self, among: Sequence[int], ray: tuple[Point, Point], step: float,
                 nearer: float) -> tuple[Entry, float] | None:  # fmt: skip
        """The nearest of ``among`` met within ``step``."""
        found = None
        for index in among:
            place = self.volume.places[index]
            far = place.volume.shape.enter(place.frame.to_local(ray[0]),
                                           place.frame.to_local_direction(ray[1]), step)
            if far < step - nearer:
                step, found = far, index
        return None if found is None else (self.entries[found], step)

    def _reach(self) -> None:
        volume = self.state.current.volume
        if not self.named and not volume.candidate:
            volume.candidate = True
            self.reached(volume)

    def safety(self, point: Point, safe: float) -> float:
        """How near the nearest prioritised place is, if nearer than ``safe``; no limit at all
        where none of them matters."""
        if not self._is_asked():
            return BIG
        lookup = self.volume.lookup
        for index, entry in enumerate(self.entries):
            if lookup is not None and lookup.is_past(point, index, safe):
                continue
            if entry.is_where(self.state):
                return BIG
            near = self.volume.places[index].safety(point)
            if near < TOLERANCE:
                return 0.0
            safe = min(safe, near)
        return safe
