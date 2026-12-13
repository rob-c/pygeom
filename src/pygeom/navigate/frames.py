"""Where a placement puts a point, number by number, rounded as compiled code rounds it.

Navigation decides on which side of a surface a point lies from its last few bits, so the
same placement worked out another way - by a matrix product, say, whose library chooses
the order of its sums - can put a ray in another volume. Here each sum is written out in
one fixed order, on plain numbers, and every multiply-and-add goes through one function,
:attr:`Track.muladd`, which a caller may replace by a fused one to follow a machine that
rounds the two operations once.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

__all__ = ["BIG", "TOLERANCE", "UNTURNED", "Frame", "Point", "Track"]

#: A point or a direction: three numbers.
Point = Sequence[float]
#: A nine-number rotation, row by row.
Turn = tuple[float, ...]

#: No turn at all, as nine numbers.
UNTURNED: Turn = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

#: The distance that means a surface is never met.
BIG = 1e30
#: Two places on a ray nearer than this are one place.
TOLERANCE = 1e-10


def _plain(a: float, b: float, c: float) -> float:
    return a * b + c


class Track:
    """What every part of one navigation shares: how it rounds, and the step it has found.

    The step is here rather than in the navigator because the search along a ray gives up
    at it: the slices of a volume, and an assembly deep in the tree, look no further than
    the nearest surface met so far, whoever met it."""

    __slots__ = ("muladd", "step")

    def __init__(self, muladd: Callable[[float, float, float], float] | None = None) -> None:
        self.muladd = muladd or _plain
        self.step = 0.0


class Frame:
    """A turn - or none - and then a shift: a daughter's own coordinates in its mother's."""

    __slots__ = ("muladd", "shift", "turn")

    def __init__(self, track: Track, shift: Point = (0.0, 0.0, 0.0),
                 turn: Sequence[float] | None = None) -> None:  # fmt: skip
        self.muladd = track.muladd
        x, y, z = shift
        self.shift = (float(x), float(y), float(z))
        self.turn: Turn | None = None if turn is None else tuple(float(v) for v in turn)

    def is_identity(self) -> bool:
        return self.turn is None and self.shift == (0.0, 0.0, 0.0)

    def _across(self, turn: Turn, x: float, y: float, z: float) -> tuple[float, float, float]:
        """The turn undone: each column of it against the three numbers."""
        fma = self.muladd
        return (fma(z, turn[6], fma(x, turn[0], y * turn[3])),
                fma(z, turn[7], fma(x, turn[1], y * turn[4])),
                fma(z, turn[8], fma(x, turn[2], y * turn[5])))  # fmt: skip

    def _along(self, turn: Turn, x: float, y: float, z: float) -> tuple[float, float, float]:
        """The turn made: each row of it against the three numbers."""
        fma = self.muladd
        return (fma(turn[2], z, fma(turn[0], x, turn[1] * y)),
                fma(turn[5], z, fma(turn[3], x, turn[4] * y)),
                fma(turn[8], z, fma(turn[6], x, turn[7] * y)))  # fmt: skip

    def to_local(self, point: Point) -> tuple[float, float, float]:
        """A point of the mother's, in the daughter's own coordinates."""
        (x, y, z), (a, b, c) = point, self.shift
        if self.turn is None:
            return x - a, y - b, z - c
        return self._across(self.turn, x - a, y - b, z - c)

    def to_local_direction(self, direction: Point) -> Point:
        if self.turn is None:
            return direction
        return self._across(self.turn, *direction)

    def to_master(self, point: Point) -> tuple[float, float, float]:
        """A point of the daughter's, in the mother's: the shift, then each product added."""
        (x, y, z), (a, b, c), turn, fma = point, self.shift, self.turn, self.muladd
        if turn is None:
            return a + x, b + y, c + z
        return (fma(z, turn[2], fma(y, turn[1], fma(x, turn[0], a))),
                fma(z, turn[5], fma(y, turn[4], fma(x, turn[3], b))),
                fma(z, turn[8], fma(y, turn[7], fma(x, turn[6], c))))  # fmt: skip

    def to_master_direction(self, direction: Point) -> Point:
        if self.turn is None:
            return direction
        return self._along(self.turn, *direction)

    def then(self, inner: Frame) -> Frame:
        """The placement of something ``inner`` places in what this one places."""
        made = object.__new__(Frame)
        made.muladd = self.muladd
        (a, b, c), shift = self.shift, inner.shift
        if self.turn is not None:
            shift = self._along(self.turn, *shift)
        made.shift = (a + shift[0], b + shift[1], c + shift[2])
        made.turn = inner.turn if self.is_identity() else self._turned(inner.turn)
        return made

    def _turned(self, inner: Turn | None) -> Turn | None:
        """This turn after ``inner``, row against column; no turn at all is worked out too, as
        it leaves a nought its own sign otherwise."""
        if inner is None:
            return self.turn
        turn, fma = self.turn or UNTURNED, self.muladd
        return tuple(fma(turn[row + 2], inner[6 + at],
                         fma(turn[row], inner[at], turn[row + 1] * inner[3 + at]))
                     for row in (0, 3, 6) for at in (0, 1, 2))  # fmt: skip
