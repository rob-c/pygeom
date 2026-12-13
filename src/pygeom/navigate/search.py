"""Finding the deepest place that holds a point.

The search starts from where the last one ended, since the next point is seldom far: up
the branch until a volume holds the point, then down into whichever daughter does. Where
volumes are declared to overlap, all those the point touches are searched, and the
deepest is taken. A set of prioritised places, when there is one, is asked first and has
the last word.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .state import State
from .tree import Place

if TYPE_CHECKING:
    from .priority import Priority

__all__ = ["Search"]


class Search(State):
    """A navigation that can find where a point is."""

    #: The places that come before the tree itself, if any do.
    priority: Priority | None = None

    def find(self) -> Place | None:
        """``point`` located afresh: the deepest place that holds it, or none outside."""
        self.safe = 0.0
        self.in_cluster = self.outside = self.on_boundary = False
        self.entering = self.exiting = False
        self.same_location = True
        last = self.current
        found = self.search()
        if found is not last:
            self.same_location = False
        elif last.overlapping:
            self.same_location = True
        return found

    def search(self, downwards: bool = False, skip: Place | None = None) -> Place | None:
        """The deepest place holding ``point``, from the current one: its daughters only, or
        its mothers too. ``skip`` is a place just left, or just found to hold the point."""
        if self.priority is not None:
            entry = self.priority.find(self.point)
            if entry is not None:
                self.follow(entry.route)
                self.down_while_held()
                return self.current
        self.next_index = -2
        return self._descend(skip) if downwards else self._climb(skip)

    def _climb(self, skip: Place | None) -> Place | None:
        """Up until a place holds the point, then down again into its daughters."""
        while True:
            place = self.current
            inside = (place is skip or place.volume.assembly
                      or place.volume.shape.contains(self.local()))  # fmt: skip
            if self.many:
                inside = self.to_safe_level()
            if inside:
                self._uncluster()
                return self._among(skip)
            self.same_location = False
            skip = self.current
            if not self.level:
                self.outside = True
                return None
            self.up()

    def _descend(self, skip: Place | None) -> Place | None:
        """Into the current place if it holds the point, and then its daughters."""
        place = self.current
        if place is not skip:
            if place is not self.forced and not place.volume.shape.contains(self.local()):
                self.same_location = False
                return None
        self._uncluster()
        self.down_while_held()
        return self._among(skip)

    def _uncluster(self) -> None:
        """A place that overlaps nothing ends the search among overlapping ones."""
        if not self.overlapping:
            self.in_cluster = False

    def _among(self, skip: Place | None) -> Place | None:
        """The current place holds the point: the daughter that does too, or itself."""
        volume = self.current.volume
        if not volume.places:
            return self.current
        if volume.lookup is None:
            found = self._one_by_one(range(len(volume.places)), skip)
        else:
            found = self._listed(volume.lookup.at(self.local()), skip)
        if found is not None:
            return found
        left = self.current
        if not left.volume.assembly:
            return left
        if not self.level:
            self.outside = True
            return None
        self.up()
        return self._climb(left)

    def _one_by_one(self, among: Iterable[int], skip: Place | None) -> Place | None:
        for index in among:
            found = None if self.current.volume.places[index] is skip else self._try(index)
            if found is not None:
                return found
        return None

    def _try(self, index: int) -> Place | None:
        """Down into daughter ``index``, and up again if the point is not in it."""
        self.down(index)
        self.forced = None
        found = self._descend(None)
        if found is None:
            self.up()
        else:
            self.same_location = False
        return found

    def _listed(self, among: list[int], skip: Place | None) -> Place | None:
        """The daughters the slices give, with those that overlap taken together."""
        for at, index in enumerate(among):
            place = self.current.volume.places[index]
            if place is skip:
                continue
            if place.overlapping and at < len(among) - 1:
                cluster = self._touched(among[at:])
                if len(cluster) > 1:
                    return self._in_cluster(cluster)
            found = self._try(index)
            if found is not None:
                return found
        return None

    def _touched(self, among: list[int]) -> list[int]:
        """The first of ``among`` and the later ones its box reaches into that hold the
        point."""
        places, point = self.current.volume.places, self.local()
        first = among[0]
        later = {index for index in places[first].overlaps if index > first}
        return [index for index in among
                if (index == first or index in later) and places[index].holds(point)]  # fmt: skip

    def _in_cluster(self, cluster: list[int]) -> Place | None:
        """The deepest place holding the point among overlapping daughters that all do.

        How deep counts from the last level of another medium or of no overlap; of two as
        deep the longer branch is taken, then the place last left. One with no overlap of its
        own, or the one the last step said comes next, is taken at once."""
        prefer, kept, best = self.left, self.push(), (0, 0)
        mother = self.current
        self.in_cluster = True
        for at, index in enumerate(cluster):
            place = mother.volume.places[index]
            self.down(index)
            at_once = place is self.next
            found = self._descend(place)
            if at_once or not self.in_cluster:
                self.forget(kept)
                return found
            depth = (self.level - self.virtual_level(), self.level)
            if not at:
                best = self._keep(depth)
            elif depth > best or (depth == best and place is prefer):
                self.forget()
                best = self._keep(depth)
            self.go_back(kept)
        self.pop()
        self.forget(kept)
        return self.current

    def _keep(self, depth: tuple[int, int]) -> tuple[int, int]:
        self.push()
        return depth

    def virtual_level(self) -> int:
        """How many levels up the overlap the current place is in begins, or its medium."""
        if not self.overlapping:
            return 0
        medium, changed, up = self.current.volume.medium, 0, 0
        overlapping = True
        while overlapping:
            up += 1
            mother = self.places[self.level - up]
            overlapping = mother.overlapping
            if not changed and mother.volume.medium is not medium:
                changed = up
        return changed - 1 if changed else up

    def to_safe_level(self) -> bool:
        """Up out of every overlapping place that does not hold the point, whether or not its
        daughter does; false when the first place that does not overlap does not hold it."""
        while True:
            while self.overlapping and self.level:
                self.up()
            if not self.current.volume.shape.contains(self.local()):
                return False
            out = self._left_above()
            if out is None:
                return True
            for _ in range(out):
                self.up()

    def _left_above(self) -> int | None:
        """How many levels up the first overlapping place - or its mother - is that does not
        hold the point, if there is one."""
        up, many, below = 1, self.many, False
        while many:
            mother = self.places[self.level - up]
            many -= below
            if (below or mother.overlapping) and not mother.volume.shape.contains(
                    self.frames[self.level - up].to_local(self.point)):  # fmt: skip
                return up + 1
            below, up = mother.overlapping, up + 1
        return None
