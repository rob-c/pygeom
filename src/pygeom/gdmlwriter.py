"""A geometry's plain data written as a GDML file.

The names are the data's, the units are centimetres and degrees, and each thing is stated before
whatever refers to it: GDML's readers go through a file once.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from xml.sax.saxutils import quoteattr

from .gdmldata import (
    ORIGIN,
    Element,
    Geometry,
    Isotope,
    Material,
    Placement,
    Solid,
    Volume,
)
from .gdmlvalues import GdmlError

__all__ = ["text", "write"]

SCHEMA = "http://service-spi.web.cern.ch/service-spi/app/releases/GDML/schema/gdml.xsd"
HEADER = ('<?xml version="1.0"?>\n'
          '<gdml xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
          f'xsi:noNamespaceSchemaLocation="{SCHEMA}">')  # fmt: skip
#: Each solid's numbers, in the order ``Solid.params`` has them.
ATTRIBUTES = {
    "box": "x y z", "tube": "rmin rmax z startphi deltaphi",
    "cutTube": "rmin rmax z startphi deltaphi lowX lowY lowZ highX highY highZ",
    "cone": "rmin1 rmax1 rmin2 rmax2 z startphi deltaphi", "trd": "x1 x2 y1 y2 z",
    "trap": "z theta phi y1 x1 x2 alpha1 y2 x3 x4 alpha2", "para": "x y z alpha theta phi",
    "sphere": "rmin rmax startphi deltaphi starttheta deltatheta", "orb": "r",
    "torus": "rtor rmin rmax startphi deltaphi", "eltube": "dx dy dz",
    "hype": "rmin inst rmax outst z", "paraboloid": "rlo rhi dz",
    "polycone": "startphi deltaphi", "polyhedra": "startphi deltaphi numsides", "xtru": "",
}  # fmt: skip
#: The order a solid states its numbers in, where that is another.
STATED = {
    "cone": "z rmin1 rmin2 rmax1 rmax2 startphi deltaphi",
    "trap": "z theta phi x1 x2 x3 x4 y1 y2 alpha1 alpha2", "hype": "rmin rmax inst outst z",
}  # fmt: skip
#: What each of a solid's ``rows`` is, by how many numbers it has.
ROWS = {3: ("zplane", "z rmin rmax"), 2: ("twoDimVertex", "x y"),
        4: ("section", "zPosition xOffset yOffset scalingFactor")}  # fmt: skip
ROWED = ("polycone", "polyhedra", "xtru")
#: The numbers of a solid that are angles, for which a unit has to be stated.
ANGLES = frozenset("startphi deltaphi starttheta deltatheta theta phi alpha alpha1 alpha2 inst "
                   "outst".split())  # fmt: skip


class _Writer:
    """One file being written, its numbers to so many digits."""

    def __init__(self, geometry: Geometry, digits: int) -> None:
        self.geometry, self.digits = geometry, digits

    def number(self, value: float) -> str:
        return f"{float(value):.{self.digits}g}"

    def tag(self, depth: int, name: str, stated: Iterable[tuple[str, object]],
            closed: bool = True) -> str:  # fmt: skip
        """``<name a="1" .../>`` at its depth, or the start of one with something in it."""
        said = "".join(
            f" {key}={quoteattr(self.number(value) if isinstance(value, float) else str(value))}"
            for key, value in stated)  # fmt: skip
        return f"{'  ' * depth}<{name}{said}{'/' if closed else ''}>"

    def triple(self, depth: int, tag: str, name: str, place: tuple[float, ...],
               unit: str) -> str:  # fmt: skip
        stated = [("name", name), *zip("xyz", map(float, place), strict=True)]
        return self.tag(depth, tag, stated + ([("unit", unit)] if unit else []))

    # -- the sections ---------------------------------------------------------------------

    def lines(self) -> Iterator[str]:
        geometry = self.geometry
        yield HEADER
        for name, inside in (("define", self.define()), ("materials", self.materials()),
                             ("solids", self.solids()), ("structure", self.structure())):
            yield f"  <{name}>"
            yield from inside
            yield f"  </{name}>"
        yield self.tag(1, "setup", [("name", geometry.setup or "default"), ("version", "1.0")],
                       closed=False)  # fmt: skip
        yield self.tag(2, "world", [("ref", geometry.world)])
        yield "  </setup>"
        yield "</gdml>"

    def define(self) -> Iterator[str]:
        geometry = self.geometry
        for matrix in geometry.matrices.values():
            rows = [matrix.values[at : at + matrix.columns]
                    for at in range(0, len(matrix.values), matrix.columns)]  # fmt: skip
            values = "\n".join(" ".join(map(self.number, row)) for row in rows)
            said = self.tag(2, "matrix", [("name", matrix.name), ("coldim", matrix.columns),
                                          ("values", values)])  # fmt: skip
            # A line to a row: XML reads the end of one, left as it is, as a space.
            yield said.replace("&#10;", "\n")
        for name, value in geometry.constants.items():
            yield self.tag(2, "matrix", [("name", name), ("coldim", 1), ("values", float(value))])
        for name, place in geometry.positions.items():
            yield self.triple(2, "position", name, place, "cm")
        for name, turn in geometry.rotations.items():
            yield self.triple(2, "rotation", name, turn, "deg")
        for volume, at in _walk(geometry):
            if at is not None:
                yield from self.placed(_place_name(volume, at), volume.placements[at])

    def placed(self, name: str, placed: Placement) -> Iterator[str]:
        """The place and the turn a ``<physvol>`` will refer to."""
        yield self.triple(2, "position", f"{name}pos", placed.position, "cm")
        if placed.rotation != ORIGIN:
            yield self.triple(2, "rotation", f"{name}rot", placed.rotation, "deg")

    def materials(self) -> Iterator[str]:
        """Each material, after the elements it is the first made of, and each of those after
        its isotopes; then whatever nothing is made of."""
        elements, isotopes = dict(self.geometry.elements), dict(self.geometry.isotopes)
        for material in self.geometry.materials.values():
            for name, _share in material.parts:
                if name in elements:
                    yield from self.element(elements.pop(name), isotopes)
            yield from self.material(material)
        for element in elements.values():
            yield from self.element(element, isotopes)
        for isotope in isotopes.values():
            yield from self.isotope(isotope)

    def isotope(self, isotope: Isotope) -> Iterator[str]:
        yield self.tag(2, "isotope", [("name", isotope.name), ("N", isotope.n),
                                      ("Z", isotope.z)], closed=False)  # fmt: skip
        yield from self.atom(isotope.a)
        yield "    </isotope>"

    def element(self, element: Element, isotopes: dict[str, Isotope]) -> Iterator[str]:
        """One element, and before it those of ``isotopes``, which no other has had yet."""
        for name, _share in element.isotopes:
            if name in isotopes:
                yield from self.isotope(isotopes.pop(name))
        stated: list[tuple[str, object]] = [("name", element.name)]
        if not element.isotopes:
            stated += [("formula", element.formula), ("Z", element.z)]
            stated += [("N", element.n)] if element.n else []
        yield self.tag(2, "element", stated, closed=False)
        yield from self.fractions(element.isotopes) if element.isotopes else self.atom(element.a)
        yield "    </element>"

    def atom(self, mass: float) -> Iterator[str]:
        yield self.tag(3, "atom", [("unit", "g/mole"), ("value", float(mass))])

    def fractions(self, parts: Iterable[tuple[str, float]], tag: str = "fraction") -> Iterator[str]:
        for name, share in parts:
            yield self.tag(3, tag, [("n", int(share) if tag == "composite" else float(share)),
                                    ("ref", name)])  # fmt: skip

    def properties(self, held: Iterable[tuple[str, str]]) -> Iterator[str]:
        for name, refers in held:
            yield self.tag(3, "property", [("name", name), ("ref", refers)])

    def material(self, material: Material) -> Iterator[str]:
        atomic = material.z is not None
        stated = [("name", material.name), *([("Z", float(material.z or 0.0))] if atomic else [])]
        yield self.tag(2, "material", stated, closed=False)
        yield from self.properties(material.properties)
        yield self.tag(3, "D", [("unit", "g/cm3"), ("value", float(material.density))])
        if atomic:
            yield from self.atom(material.a)
        yield from self.fractions(material.parts, "composite" if material.composite else "fraction")
        yield "    </material>"

    # -- the solids and the surfaces --------------------------------------------------------

    def solids(self) -> Iterator[str]:
        for solid in self.geometry.solids.values():
            yield from self.boolean(solid) if solid.operands else self.solid(solid)
        for surface in self.geometry.surfaces.values():
            yield self.tag(2, "opticalsurface", [
                ("name", surface.name), ("model", surface.model), ("finish", surface.finish),
                ("type", surface.kind), ("value", float(surface.value))],
                closed=not surface.properties)  # fmt: skip
            yield from self.properties(surface.properties)
            yield from ["    </opticalsurface>"] if surface.properties else []

    def solid(self, solid: Solid) -> Iterator[str]:
        if solid.shape not in ATTRIBUTES:
            raise GdmlError(f"the solid {solid.name!r} is a {solid.shape!r}, which this writer "
                            f"knows no GDML element for")  # fmt: skip
        names = ATTRIBUTES[solid.shape].split()
        numbers = dict(zip(names, solid.params, strict=True))
        stated: list[tuple[str, object]] = [("name", solid.name)]
        said = STATED[solid.shape].split() if solid.shape in STATED else names
        stated += [(name, int(numbers[name]) if name == "numsides" else float(numbers[name]))
                   for name in said]  # fmt: skip
        stated += [("aunit", "deg")] if ANGLES & set(names) else []
        yield self.tag(2, solid.shape, [*stated, ("lunit", "cm")], solid.shape not in ROWED)
        corners = sum(len(row) == 2 for row in solid.rows)
        for at, row in enumerate(solid.rows):
            tag, keys = ROWS[len(row)]
            order = [("zOrder", at - corners)] if tag == "section" else []
            yield self.tag(3, tag, [*order, *zip(keys.split(), map(float, row), strict=True)])
        if solid.shape in ROWED:
            yield f"    </{solid.shape}>"

    def boolean(self, solid: Solid) -> Iterator[str]:
        """A solid of two others: their names, and the place and the turn of each."""
        first, second = solid.operands
        yield self.tag(2, solid.shape, [("name", solid.name)], closed=False)
        yield self.tag(3, "first", [("ref", first)])
        yield self.tag(3, "second", [("ref", second)])
        for prefix, of, place in (("first", first, solid.first), ("", second, solid.params)):
            for tag, unit, held in (("position", "cm", place[:3]), ("rotation", "deg", place[3:])):
                if any(held):
                    name = f"{solid.name}{of}{tag[:3]}"
                    yield self.triple(3, prefix + tag, name, held, unit)
        yield f"    </{solid.shape}>"

    # -- the volumes ------------------------------------------------------------------------

    def structure(self) -> Iterator[str]:
        for volume, at in _walk(self.geometry):
            if at is None:
                yield from self.volume(volume)
        for skin in self.geometry.skins:
            yield from self.surface("skinsurface", skin.name, skin.surface,
                                    ("volumeref", skin.volume))  # fmt: skip
        for border in self.geometry.borders:
            yield from self.surface("bordersurface", border.name, border.surface,
                                    ("physvolref", border.first), ("physvolref", border.second))

    def surface(self, tag: str, name: str, surface: str,
                *refers: tuple[str, str]) -> Iterator[str]:  # fmt: skip
        yield self.tag(2, tag, [("name", name), ("surfaceproperty", surface)], closed=False)
        for what, which in refers:
            yield self.tag(3, what, [("ref", which)])
        yield f"    </{tag}>"

    def volume(self, volume: Volume) -> Iterator[str]:
        tag = "volume" if volume.solid else "assembly"
        yield self.tag(2, tag, [("name", volume.name)], closed=False)
        if volume.solid:
            yield self.tag(3, "materialref", [("ref", volume.material)])
            yield self.tag(3, "solidref", [("ref", volume.solid)])
        for at, placed in enumerate(volume.placements):
            yield from self.physvol(_place_name(volume, at), placed)
        for kind, value in volume.auxiliary.items():
            said, _star, unit = value.partition("*")
            yield self.tag(3, "auxiliary", [("auxtype", kind), ("auxvalue", said),
                                            *([("auxunit", unit)] if unit else [])])  # fmt: skip
        yield f"    </{tag}>"

    def physvol(self, name: str, placed: Placement) -> Iterator[str]:
        yield self.tag(3, "physvol", [("name", placed.name), ("copynumber", placed.copy)],
                       closed=False)  # fmt: skip
        yield self.tag(4, "volumeref", [("ref", placed.volume)])
        yield self.tag(4, "positionref", [("ref", f"{name}pos")])
        if placed.rotation != ORIGIN:
            yield self.tag(4, "rotationref", [("ref", f"{name}rot")])
        if placed.scale != (1.0, 1.0, 1.0):
            yield self.triple(4, "scale", f"{name}scl", placed.scale, "")
        yield "      </physvol>"


def _place_name(volume: Volume, at: int) -> str:
    """What the place of one of a volume's placements is called."""
    placed = volume.placements[at]
    return f"{placed.name or f'{placed.volume}_{at}'}in{volume.name}"


def _walk(geometry: Geometry) -> Iterator[tuple[Volume, int | None]]:
    """Every placement, by its volume and its number there, and every volume, with ``None``,
    after the volumes placed in it: the world's tree first, then what is placed nowhere."""
    seen: set[str] = set()

    def visit(name: str) -> Iterator[tuple[Volume, int | None]]:
        if name in seen or name not in geometry.volumes:
            return
        seen.add(name)
        volume = geometry.volumes[name]
        for at, placement in enumerate(volume.placements):
            yield from visit(placement.volume)
            yield volume, at
        yield volume, None

    for name in (geometry.world, *geometry.volumes):
        yield from visit(name)


def text(geometry: Geometry, digits: int = 17) -> str:
    """``geometry`` as the GDML a reader reads back, its numbers to ``digits`` digits."""
    return "\n".join(_Writer(geometry, digits).lines()) + "\n"


def write(path: str | Path, geometry: Geometry, digits: int = 17) -> None:
    """Write ``geometry`` as the GDML file at ``path``."""
    Path(path).write_text(text(geometry, digits), encoding="utf-8")
