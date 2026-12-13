"""Following a ray from one volume into the next.

From a point in a volume the ray meets, whichever is nearest, the volume's own surface, a
daughter, a neighbour it overlaps, the surface of something further up that overlaps, or
a prioritised place. Either the distance alone is wanted (:meth:`Steps.look`) or the
point is moved there and what it enters is found (:meth:`Steps.step`): a little past the
surface, since the point on it may be rounded to either side.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol

from .frames import BIG, TOLERANCE, Point
from .safety import Safety
from .tree import Place

__all__ = ["Steps"]


class Found(Protocol):
    """What is done each time something nearer is met than anything before."""

    def left(self) -> None:
        """The current place is left first, by its own surface."""

    def met(self, index: int) -> None:
        """Daughter ``index`` of the current place is entered first."""

    def met_within(self, index: int) -> None:
        """As :meth:`met`, of a daughter of a neighbour the point is in already."""

    def looking_within(self) -> None:
        """A neighbour the point is in already is about to be looked in."""

    def looked_above(self) -> None:
        """An overlapping place further up has been looked at, whatever came of it."""

    def left_above(self) -> None:
        """The current place, further up, is left first."""


class Steps(Safety):
    """A navigation that can follow a ray."""

    def _way(self, entering: bool) -> None:
        self.step_entering, self.step_exiting = entering, not entering

    #: Whether the step found last enters something, or leaves something.
    step_entering = step_exiting = False

    # -- what is met first ------------------------------------------------------------------

    def daughter(self, point: Point, direction: Point) -> int:
        """The daughter of the current place that a ray meets before the step already found,
        which becomes the step; -1 for none. ``next`` is it, or what is met inside it when
        it is an assembly."""
        volume, best, checked = self.current.volume, -1, 0
        if not volume.places:
            return best
        if volume.lookup is None or len(volume.places) < 5:
            rounds: Iterator[Iterable[int]] = iter([self._reachable(point)])
        else:
            rounds = volume.lookup.along(point, direction)
        for among in rounds:
            for index in among:
                met = self._meets(index, point, direction)
                checked += met is not None
                best = index if met else best
            if checked >= len(volume.places):
                break
        if volume.assembly:
            volume.next = best
        return best

    def _reachable(self, point: Point) -> Iterator[int]:
        """The daughters whose boxes are within the step found by then."""
        volume = self.current.volume
        for index in range(len(volume.places)):
            if volume.lookup is None or not volume.lookup.is_beyond(point, index, self.track.step):
                yield index

    def _meets(self, index: int, point: Point, direction: Point) -> bool | None:
        """Whether a ray meets daughter ``index`` before the step found; if so, it is it. None
        for one that overlaps others and holds the point already, which is not asked."""
        place, track = self.current.volume.places[index], self.track
        shape, local = place.volume.shape, place.frame.to_local(point)
        if place.overlapping and shape.contains(local) and shape.safety(local, True) > TOLERANCE:
            return None
        far = shape.enter(local, place.frame.to_local_direction(direction), track.step)
        if far >= track.step - TOLERANCE:
            return False
        self._way(True)
        track.step = far
        self.next = self._met_in(place)
        return True

    @staticmethod
    def _met_in(place: Place) -> Place:
        """The place a ray entering ``place`` enters, down through its assemblies."""
        while place.volume.next >= 0:
            place = place.volume.places[place.volume.next]
        return place

    def _leaves(self, place: Place, ray: tuple[Point, Point]) -> bool:
        """Whether a ray leaves ``place`` before the step found, which is then that."""
        if place.volume.assembly:
            return False
        far = place.volume.shape.leave(*ray)
        if far >= self.track.step - TOLERANCE:
            return False
        self.track.step = far
        self.next = place
        return True

    def _ray(self, up: int = 0) -> tuple[Point, Point]:
        """The point and direction in the coordinates of the current place, or of one above."""
        frame = self.frames[self.level - up]
        return frame.to_local(self.point), frame.to_local_direction(self.direction)

    # -- where places overlap ---------------------------------------------------------------

    def _overlaps(self, found: Found) -> None:
        """The neighbours of every overlapping place up to one that overlaps nothing, and
        then the surfaces of those further up the branch."""
        while self.overlapping:
            met = self.current.overlaps
            self.up()
            ray = self._ray()
            if self._leaves(self.current, ray):
                found.left()
            for index in met:
                self._neighbour(index, ray, found)
        self._above(found)

    def _neighbour(self, index: int, ray: tuple[Point, Point], found: Found) -> None:
        """Neighbour ``index``, met from outside; or, if the point is in it as well, what is
        placed in it."""
        place = self.current.volume.places[index]
        point, direction = place.frame.to_local(ray[0]), place.frame.to_local_direction(ray[1])
        if place.overlapping and place.volume.shape.contains(point):
            if place.volume.places:
                self.down(index)
                found.looking_within()
                inner = self.daughter(point, direction)
                if inner >= 0:
                    found.met_within(inner)
                self.up()
            return
        far = place.volume.shape.enter(point, direction, self.track.step)
        if far < self.track.step - TOLERANCE:
            self.track.step, self.next = far, place
            found.met(index)

    def _above(self, found: Found) -> None:
        """Each overlapping place further up, and what it is placed in: left first?"""
        up, many, below = 1, self.many, False
        while many:
            place = self.places[self.level - up]
            many -= below
            if below or place.overlapping:
                found.looked_above()
                if self._leaves(place, self._ray(up)):
                    for _ in range(up):
                        self.up()
                    found.left_above()
                    up, below = 1, self.overlapping
                    continue
            below, up = place.overlapping, up + 1

    # -- how far ------------------------------------------------------------------------------

    def look(self, most: float = BIG, on_boundary: bool = False,
             path: str = "") -> Place | None:  # fmt: skip
        """The place whose boundary the ray meets next, and in ``track.step`` how far it is;
        none when nothing is met at all.

        With ``most``, a step wanted for another reason, the safety is worked out first:
        the current place is the answer if no boundary can be that near. With ``path``, only
        the surface of the place at the end of it is looked for, whatever lies between, and
        none is the answer when there is no such place."""
        self.next_index, self.track.step, self.safe = -2, BIG, 0.0
        self.step_entering = self.step_exiting = False
        self.forced, self.on_boundary = None, on_boundary
        self.up_from_assemblies()
        if most < 1e29 and self._is_short(abs(most), on_boundary):
            self.next = self.current
            return self.current
        if path:
            route, whole = self.route(path)
            return self._look_at(route) if whole else None
        return self._look_from_outside() if self.outside else self._look_from_inside()

    def _look_from_inside(self) -> Place | None:
        point, direction = self._ray()
        if self._leaves(self.current, (point, direction)):
            self.next_index = -1
            self._way(False)
            if self.track.step < 1e-6:
                return self.current
        self.next = self.current if self.track.step < 1e20 else None
        index = self.daughter(point, direction)
        if index >= 0:
            self.next_index = index
        if self.many:
            self.push(self.safe_level() + 1)
            self._overlaps(Looking(self))
            self.pop()
        return self._look_at_priority()

    def _is_short(self, most: float, on_boundary: bool) -> bool:
        """Whether a step of ``most`` meets nothing; it is the step looked within if not."""
        self.safe = self.safety()
        self.track.step = most
        if not on_boundary and self.safe > 0 and self.is_safe(most + TOLERANCE):
            return True
        self.safe = self.last_safety = abs(self.safe)
        self.last_point = tuple(self.point)
        self.on_boundary = self.safe < TOLERANCE
        return most + TOLERANCE < self.safe

    def _look_from_outside(self) -> Place | None:
        track, self.next = self.track, self.top
        far = self.top.volume.shape.enter(self.point, self.direction, track.step)
        if far >= track.step - TOLERANCE:
            return None
        self.step_entering, track.step = True, far
        self.next_index = self.top.volume.next
        self.next = self._met_in(self.top)
        return self.next

    def _look_at_priority(self) -> Place | None:
        if self.priority is not None:
            found = self.priority.next(self.point, self.direction, self.track.step)
            if found is not None:
                entry, self.track.step = found
                self.next_index = -2
                self._way(True)
                self.next = self._met_in(entry.branch[-1] if entry.branch else self.top)
        return self.next

    def _look_at(self, route: list[int]) -> Place:
        """The place at the end of ``route``, and how far its surface is, met from inside it or
        from outside."""
        self.push()
        self.follow(route)
        place, shape, (point, direction) = self.current, self.current.volume.shape, self._ray()
        if shape.contains(point):
            self.track.step = shape.leave(point, direction)
        else:
            self.track.step = shape.enter(point, direction, self.track.step)
        self.pop()
        self.next = place
        return place

    def go_to_next(self) -> None:
        """Into the place :meth:`look` said comes next; the point stays where it is."""
        index, self.next_index = self.next_index, -2
        if index == -3 and self.ahead is not None:
            self.restore(self.ahead)
        elif index == -1:
            self.up()
            self.up_from_assemblies()
        elif 0 <= index < len(self.current.volume.places):
            self.down(index)
            self.down_while_met()

    # -- and going there ------------------------------------------------------------------------

    def step(self, most: float = BIG, safely: bool = False) -> Place | None:
        """Move to the next boundary and into the place behind it, which is the answer - or
        none when that is outside - or by ``most`` if that is nearer. ``track.step`` is how
        far the point went; ``safely`` saves the search when a step is short enough."""
        track = self.track
        self.forced = None
        self.step_entering = self.step_exiting = False
        track.step = most
        self.up_from_assemblies()
        if safely and self._is_free(most):
            self.move(most)
            return self.current
        extra = TOLERANCE if self.on_boundary else 0.0
        self.on_boundary = False
        self.move(extra)
        if self.outside:
            return self._step_from_outside(extra)
        far = self.current.volume.shape.leave(*self._ray())
        self.next = self.current
        if far <= TOLERANCE:
            return self._step_off()
        return self._step_from_inside(far, extra)

    def _step_from_inside(self, far: float, extra: float) -> Place | None:
        track, stepping, (point, direction) = self.track, Stepping(self), self._ray()
        if far < track.step - TOLERANCE:
            track.step = far
            stepping.left()
        index = self.daughter(point, direction)
        if index >= 0:
            stepping.crossed = index
        if self.many:
            stepping.start = self.safe_level() + 1
            self.push(stepping.start)
            self._overlaps(stepping)
            self.pop()
        if self._step_into_priority():
            return self.current
        self.move(track.step)
        track.step += extra
        return self._cross(stepping.crossed)

    def _is_free(self, most: float) -> bool:
        """Whether a step of ``most`` is within the safety, so needs no search."""
        self.on_boundary = False
        if self.is_safe(most + TOLERANCE):
            return True
        self.safety()
        self.last_safety, self.last_point = self.safe, tuple(self.point)
        return self.safe > most + TOLERANCE

    def _step_from_outside(self, extra: float) -> Place | None:
        track = self.track
        far = self.top.volume.shape.enter(self.point, self.direction, track.step)
        if far >= track.step - TOLERANCE:
            self.next = self.top if far < BIG else None
            if self.next is not None:
                self.move(track.step - extra)
            return self.next
        if far <= 0:
            far = track.step = 0.0
            self.move(-extra)
        else:
            track.step = far + extra
        self.step_entering = True
        self.down_while_met()
        self.next = self.current
        self.move(far)
        self.on_boundary, self.outside = True, False
        self.forced = self.current
        return self._locate(True, self.current)

    def _step_off(self) -> Place | None:
        """The point is on the surface already, with the ray leaving by it."""
        self.track.step = TOLERANCE
        self.on_boundary = True
        self._way(False)
        self.move(TOLERANCE)
        return self._leave()

    def _leave(self) -> Place | None:
        """Out of the current place, and into whatever is there."""
        skip = self.current
        if not self.level:
            self.outside = True
            return None
        self.up()
        return self._locate(False, skip)

    def _step_into_priority(self) -> bool:
        """Into a prioritised place, if the ray meets one before anything else."""
        if self.priority is None:
            return False
        found = self.priority.next(self.point, self.direction, self.track.step)
        if found is None:
            return False
        entry, self.track.step = found
        self.move(self.track.step)
        self.next = entry.branch[-1] if entry.branch else self.top
        self._way(True)
        self.follow(entry.route)
        self.down_while_met()
        return True

    def _cross(self, crossed: int) -> Place | None:
        """Into daughter ``crossed`` of where the search ended, or out; or nowhere else."""
        self.on_boundary = crossed != -2
        if crossed == -2:
            return self.current
        if crossed == -1:
            return self._leave()
        mother = None
        self.down(crossed)
        while self.current.volume.next >= 0:
            mother = self.current
            self.down(self.current.volume.next)
        self.forced = self.current
        return self._locate(True, mother)

    def _locate(self, downwards: bool, skip: Place | None) -> Place | None:
        """What the ray has come into, from a point a little past the surface: a little more
        than the numbers that led here can be wrong by."""
        x, y, z = self.frame.shift
        extra = 100.0 * (1.0 + abs(x) + abs(y) + abs(z) + self.track.step) * TOLERANCE
        before = self.places[: self.level + 1]
        self.move(extra)
        current = self.search(downwards, skip)
        self.forced = None
        self.move(-extra)
        if current is None:
            return None
        if downwards:
            self.down_while_met()
            return self.current
        if current.volume.assembly or (current is skip and self._is_under(before)):
            return self._out_of()
        return current

    def _is_under(self, before: list[Place]) -> bool:
        """Whether the branch above is still the one it was, as far up as ten levels are
        compared: the place just left was found again, not its like somewhere else."""
        return all(before[-at] is self.mother(at) for at in range(1, min(len(before), 10)))

    def _out_of(self) -> Place:
        """The place just left was found again, so the ray is in what holds it."""
        self.up()
        self.up_from_assemblies()
        if not self.level and self.current.volume.assembly:
            self.outside = True
        return self.current


class Looking:
    """What :meth:`Steps.look` keeps of something nearer: the branch that leads into it."""

    def __init__(self, steps: Steps) -> None:
        self.steps = steps

    def _keep(self) -> None:
        self.steps.next_index = -3
        self.steps.ahead = self.steps.saved()

    def left(self) -> None:
        self.steps._way(False)
        self._keep()

    def met(self, index: int) -> None:
        self.steps._way(False)
        self.steps.down(index)
        self._keep()
        self.steps.up()

    def met_within(self, index: int) -> None:
        steps = self.steps
        level = steps.level
        steps.down(index)
        steps.down_while_met()
        self._keep()
        while steps.level > level:
            steps.up()

    def looking_within(self) -> None:
        self.steps._way(False)

    def looked_above(self) -> None:
        """Nothing, until it turns out to be nearer."""

    left_above = left


class Stepping:
    """What :meth:`Steps.step` keeps of something nearer: where to go into it from."""

    def __init__(self, steps: Steps) -> None:
        self.steps = steps
        #: The daughter entered, -1 when the place is left and -2 when nothing is met.
        self.crossed, self.start = -2, 0

    def _keep(self, crossed: int, start: int) -> None:
        self.steps._way(False)
        self.crossed = crossed
        self.steps.forget()
        self.steps.push(start)

    def left(self) -> None:
        self.steps._way(False)
        self.crossed = -1
        if self.start:
            self._keep(-1, self.start)

    def met(self, index: int) -> None:
        self._keep(index, self.start)

    met_within = met

    def looking_within(self) -> None:
        """Nothing, until something in it turns out to be nearer."""

    def looked_above(self) -> None:
        self.steps._way(False)

    def left_above(self) -> None:
        self._keep(-1, 0)
