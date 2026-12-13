"""Where a navigation has got to: a branch of the tree, a point, a direction, and flags.

The branch is the places from the top volume down to the current one, each with its
placement in the world. It is moved down and up one level at a time, kept on a stack while
a search tries another way, and put back. Beside it goes the count of places on the branch
that may overlap their neighbours, since a point in one of those may be in another as well.
"""

from __future__ import annotations

from typing import Any

from .frames import Frame, Point, Track
from .tree import Place, Volume

__all__ = ["State", "names_of"]


def names_of(path: str, top: str) -> list[str]:
    """The names along a path below the volume ``top``. What comes before its first stroke is not
    looked at, one stroke at its end is not a name left out, and a first name that begins as
    ``top`` does is the top itself."""
    names = path.removesuffix("/").split("/") if path else []
    names = names[1:] if len(names) > 1 else names
    return names[1:] if names and names[0].startswith(top) else names


class Saved:
    """A branch, from some level down, as it was."""

    __slots__ = ("frames", "level", "many", "overlapping", "places", "start")

    def __init__(self, state: State, start: int) -> None:
        self.level, self.start = state.level, start
        self.many, self.overlapping = state.many, state.overlapping
        self.places = state.places[start : self.level + 1]
        self.frames = state.frames[start : self.level + 1]


class State:
    """The branch, point and flags of one navigation."""

    def __init__(self, track: Track, top: Volume | Place) -> None:
        self.track = track
        self.top = top if isinstance(top, Place) else Place(top, Frame(track))
        self.point = [0.0, 0.0, 0.0]
        self.direction = [0.0, 0.0, 0.0]
        #: Where the safety was last worked out, and what it was.
        self.last_point: tuple[float, ...] = (0.0, 0.0, 0.0)
        self.last_safety = self.safe = 0.0
        self.outside = self.on_boundary = False
        self.entering = self.exiting = False
        self.same_location = True
        #: The place met next, and which daughter of the current one it is: -1 when the ray
        #: leaves, -2 when there is none to go to, -3 when the branch to it is in ``ahead``.
        self.next: Place | None = None
        self.next_index = -2
        self.ahead: Saved | None = None
        #: The place a ray has just entered, which holds the point whatever rounding says.
        self.forced: Place | None = None
        #: The last overlapping place left, which a cluster of them prefers.
        self.left: Place | None = None
        self.in_cluster = False
        self.stack: list[Saved] = []
        self.places: list[Place] = [self.top]
        self.frames: list[Frame] = [Frame(track)]
        self.level = self.many = 0
        self.overlapping = False
        self.current, self.frame = self.top, self.frames[0]
        self.to_top()

    # -- moving about the tree ------------------------------------------------------------

    def _put(self, level: int, place: Place, frame: Frame) -> None:
        if level == len(self.places):
            self.places.append(place)
            self.frames.append(frame)
        else:
            self.places[level], self.frames[level] = place, frame
        self.level, self.current, self.frame = level, place, frame

    def to_top(self) -> None:
        if self.overlapping:
            self.left = self.current
        self._put(0, self.top, self.frames[0])
        self.overlapping = self.top.overlapping
        self.many = int(self.overlapping)

    def down(self, index: int, known: Frame | None = None) -> None:
        """Into daughter ``index`` of the current place; ``known`` is where that is in the world,
        when it is to be taken as it was worked out before and not again."""
        place = self.current.volume.places[index]
        self.overlapping = place.overlapping
        frame = known or (self.frame if place.still else self.frame.then(place.frame))
        self._put(self.level + 1, place, frame)
        self.many += place.overlapping

    def up(self) -> None:
        if not self.level:
            return
        if self.level == 1:
            self.to_top()
            return
        if self.overlapping:
            self.left = self.current
            self.many -= 1
        self.level -= 1
        self._refresh()
        self.overlapping = self.current.overlapping

    def _refresh(self) -> None:
        self.current, self.frame = self.places[self.level], self.frames[self.level]

    def down_while_met(self) -> None:
        """Through the assemblies, to the place a ray meets in them."""
        while self.current.volume.next >= 0:
            self.down(self.current.volume.next)

    def down_while_held(self) -> None:
        """Through the assemblies, to the place that holds the point in them."""
        while self.current.volume.current >= 0:
            self.down(self.current.volume.current)

    def up_from_assemblies(self) -> None:
        while self.current.volume.assembly and self.level:
            self.up()

    def mother(self, up: int = 1) -> Place | None:
        return self.places[self.level - up] if up <= self.level else None

    def path(self) -> str:
        """The names from the top down, each after a stroke; a blank outside everything."""
        if self.outside:
            return " "
        return "".join(f"/{place.name}" for place in self.places[: self.level + 1])

    def route(self, path: str) -> tuple[list[int], bool]:
        """Which daughter to go into at each level to follow ``path``, as far as it leads, and
        whether that is to its end."""
        route: list[int] = []
        volume = self.top.volume
        for name in names_of(path, volume.name):
            index = volume.named.get(name)
            if index is None:
                return route, False
            route.append(index)
            volume = volume.places[index].volume
        return route, True

    def follow(self, route: list[int]) -> None:
        """From the top into each daughter of ``route`` in turn."""
        self.to_top()
        for index in route:
            self.down(index)

    # -- keeping a branch for later ----------------------------------------------------------

    def push(self, start: int = 0) -> int:
        """Keep the branch from level ``start`` down; the number it is kept under."""
        self.stack.append(Saved(self, start))
        return len(self.stack)

    def saved(self) -> Saved:
        """The whole branch as it is, to :meth:`restore` later."""
        return Saved(self, 0)

    def restore(self, saved: Saved) -> None:
        self.level, self.many, self.overlapping = saved.level, saved.many, saved.overlapping
        self.places[saved.start : saved.level + 1] = saved.places
        self.frames[saved.start : saved.level + 1] = saved.frames
        self._refresh()

    def pop(self) -> bool:
        """Go back to the branch kept last, and forget it; false when none was."""
        if self.stack:
            self.restore(self.stack.pop())
        else:
            self.overlapping = False
        return self.overlapping

    def go_back(self, number: int) -> None:
        """Go back to the branch kept under ``number``, and keep it still."""
        self.restore(self.stack[number - 1])

    def forget(self, number: int | None = None) -> None:
        """Forget the branch kept last, or everything kept since ``number`` and it too."""
        del self.stack[-1 if number is None else number - 1 :]

    # -- where it is ---------------------------------------------------------------------------

    def local(self) -> tuple[float, float, float]:
        """The point in the current place's own coordinates."""
        return self.frame.to_local(self.point)

    def move(self, far: float) -> None:
        """Along the direction by ``far``."""
        fma, point, direction = self.track.muladd, self.point, self.direction
        point[0] = fma(far, direction[0], point[0])
        point[1] = fma(far, direction[1], point[1])
        point[2] = fma(far, direction[2], point[2])

    def set_track(self, point: Point, direction: Point) -> None:
        """Start again from ``point`` along ``direction``."""
        self.point[:] = [float(v) for v in point]
        self.direction[:] = [float(v) for v in direction]

    def tag(self) -> Any:
        """What the caller hung on the current place."""
        return self.current.tag
