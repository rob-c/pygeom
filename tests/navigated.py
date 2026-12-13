"""Geometries and rays kept as text, with what another program found: read, built and followed."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from pygeom.navigate import Block, Frame, Navigator, Place, Priority, Track, Volume

#: The geometries, the rays in them and the answers.
ANSWERS = Path(__file__).with_name("navigated.txt")
#: The lines that describe a geometry; a ray's begins with ``ray``, and the rest are answers.
DESCRIBING = {"box", "asm", "node", "close", "prio", "over", "pw"}


def fused(a: float, b: float, c: float) -> float:
    """``a * b + c`` rounded once, as arm64 does it; a nought keeps the sign two roundings give."""
    return float(Fraction(a) * Fraction(b) + Fraction(c)) or a * b + c


def written(value: float) -> str:
    """A number as C's ``%a`` writes it."""
    if value == 0:
        return "-0x0p+0" if math.copysign(1, value) < 0 else "0x0p+0"
    digits, power = value.hex().split("p")
    return f"{digits.rstrip('0').rstrip('.')}p{power}"


@dataclass
class Geometry:
    """One geometry's lines, and each ray in it with its answers."""

    name: str
    lines: list[list[str]] = field(default_factory=list)
    rays: list[tuple[list[str], list[str]]] = field(default_factory=list)


def geometries() -> Iterator[Geometry]:
    made: Geometry | None = None
    for line in ANSWERS.read_text().splitlines():
        words = line.split()
        if words[0] == "geometry":
            if made:
                yield made
            made = Geometry(words[1])
        elif made and words[0] in DESCRIBING:
            made.lines.append(words)
        elif made and words[0] == "ray":
            made.rays.append((words[1:], []))
        elif made:
            made.rays[-1][1].append(line)
    if made:
        yield made


class Builder:
    """The volumes of a geometry, made from its lines."""

    def __init__(self, geometry: Geometry, track: Track) -> None:
        self.track = track
        self.lines = geometry.lines
        self.made: dict[str, Volume] = {}
        self.boxes = {words[1]: words for words in self.lines if words[0] == "box"}

    def volume(self, name: str) -> Volume:
        if name not in self.made:
            self.made[name] = self._volume(name)
        return self.made[name]

    def _volume(self, name: str) -> Volume:
        places = [self._place(words) for words in self.lines if words[:2] == ["node", name]]
        places.sort(key=lambda place: place.overlapping)
        box = self.boxes.get(name)
        if box is None:
            return Volume(self.track, None, places, None, name=name)
        numbers = [float(word) for word in box[3:]]
        block = Block(self.track, numbers[:3], numbers[3:])
        return Volume(self.track, block, places, int(box[2]), name=name)

    def _place(self, words: list[str]) -> Place:
        _, mother, daughter, copy, overlapping, _, *rest = words
        numbers = [float(word) for word in rest]
        between_boxes = mother in self.boxes and daughter in self.boxes
        overlaps = overlapping == "2" or (overlapping == "1" and between_boxes)
        return Place(self.volume(daughter), Frame(self.track, numbers[:3], numbers[3:] or None),
                     f"{daughter}_{copy}", overlaps)  # fmt: skip

    def named(self, word: str) -> list[str]:
        return [words[1] for words in self.lines if words[0] == word]

    def navigator(self) -> Navigator:
        way = Navigator(self.track, Place(self.volume("TOP"), Frame(self.track), "TOP_1"))
        if ["pw"] not in self.lines:
            return way
        over = self.named("over")
        for name in over:
            self.volume(name).candidate = True
        routes = [way.route(path)[0] for path in self.named("prio")]
        way.priority = Priority(way, routes, bool(over))
        way.to_top()
        return way


class Follower:
    """One ray followed to where it leaves, and every answer on the way written down."""

    def __init__(self, way: Navigator, words: list[str]) -> None:
        self.way = way
        self.mode, self.longest = int(words[0]), float(words[1])
        numbers = [float(word) for word in words[2:]]
        way.set_track(numbers[:3], numbers[3:])
        self.said: list[str] = []

    def answers(self) -> list[str]:
        self.way.find()
        self._say("find", self.way.current)
        self._say_safe(self.mode != 3)
        for _ in range(25):
            if self.mode in (2, 3):
                self._look()
            met = self._step()
            self._say("step", met)
            self._say_safe(self.mode < 3 and not self.way.outside)
            if met is None or self.way.outside:
                break
        return self.said

    def _step(self) -> Any:
        if self.mode == 1:
            return self.way.step(self.longest, True)
        return self.way.step(self.longest) if self.mode == 4 else self.way.step()

    def _look(self) -> None:
        way = self.way
        met = way.look() if self.mode == 2 else way.look(self.longest)
        flags = f"{way.step_entering:d}{way.step_exiting:d}"
        name = met.name if met else "-"
        self.said.append(f" look {name} {written(way.track.step)} {flags} {written(way.safe)}")
        if self.mode == 2 and met and not way.top.volume.assembly:
            way.push()
            way.go_to_next()
            self.said.append(f" next {way.path()}".rstrip())
            way.pop()

    def _say(self, what: str, place: Place | None) -> None:
        way = self.way
        flags = (way.step_entering, way.step_exiting, way.outside, way.on_boundary)
        self.said.append(" ".join([f" {what}", place.name if place else "-", way.path(),
                                   written(way.track.step), "".join(f"{flag:d}" for flag in flags),
                                   *map(written, way.point)]))  # fmt: skip

    def _say_safe(self, wanted: bool) -> None:
        if wanted:
            self.said.append(f" safe {written(self.way.safety())}")
