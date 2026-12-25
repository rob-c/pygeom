"""GDML, the XML geometry description a detector is exchanged in, read and written.

A GDML file is five tables and one tree: ``<define>`` names numbers, places and matrices,
``<element>`` and ``<material>`` say what matter is made of, ``<solid>`` gives each shape's
parameters, ``<volume>`` pairs a solid with a material, and ``<physvol>`` inside a volume places
another volume in it, at a named or an inline position and rotation. ``<setup>`` names the volume
the tree hangs from. :func:`read` makes plain data of those, :func:`write` the file of the data,
and whoever builds a geometry model does it from the data without this side knowing the model.

Lengths are converted to centimetres and angles to degrees, whatever the file states them in;
a number that states no unit is taken for one of those, or for what :func:`read` is told.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .gdmldata import (
    ORIGIN,
    BorderSurface,
    Counts,
    Element,
    Geometry,
    Isotope,
    Material,
    Matrix,
    OpticalSurface,
    Placement,
    SkinSurface,
    Solid,
    Triple,
    Volume,
)
from .gdmlvalues import GdmlError, Values
from .gdmlwriter import text, write

__all__ = [
    "BorderSurface", "Counts", "Element", "GdmlError", "Geometry", "Isotope", "Material",
    "Matrix", "OpticalSurface", "Placement", "SkinSurface", "Solid", "Volume", "read", "text",
    "write",
]  # fmt: skip

#: And for a density, which a material keeps in g/cm3.
DENSITY_UNITS = {"g/cm3": 1.0, "kg/m3": 1.0e-3, "g/m3": 1.0e-6}
#: A solid's numbers by name: each a length, an angle or a plain number, with what it is when
#: the file leaves it out - nothing said of which is that the file may not. A tube with no
#: inner radius is solid.
LENGTH, ANGLE, PLAIN = "length", "angle", "plain"
Parameter = tuple[str, "float | None", str]


def _needed(*names: str) -> tuple[Parameter, ...]:
    return tuple((name, None, LENGTH) for name in names)


def _optional(kind: str, *names: str) -> tuple[Parameter, ...]:
    return tuple((name, 0.0, kind) for name in names)


#: How far round a solid goes, which is all the way when the file says nothing.
_ROUND: tuple[Parameter, ...] = (("startphi", 0.0, ANGLE), ("deltaphi", 360.0, ANGLE))
#: Each shape's numbers, in the order ``Solid.params`` has them.
SOLIDS: dict[str, tuple[Parameter, ...]] = {
    "box": _needed("x", "y", "z"),
    "tube": (*_optional(LENGTH, "rmin"), *_needed("rmax", "z"), *_ROUND),
    "cutTube": (*_optional(LENGTH, "rmin"), *_needed("rmax", "z"), *_ROUND,
                *_optional(PLAIN, "lowx", "lowy", "lowz", "highx", "highy", "highz")),
    "cone": (*_optional(LENGTH, "rmin1"), *_needed("rmax1"), *_optional(LENGTH, "rmin2"),
             *_needed("rmax2", "z"), *_ROUND),
    "trd": _needed("x1", "x2", "y1", "y2", "z"),
    "trap": (*_needed("z"), *_optional(ANGLE, "theta", "phi"), *_needed("y1", "x1", "x2"),
             *_optional(ANGLE, "alpha1"), *_needed("y2", "x3", "x4"),
             *_optional(ANGLE, "alpha2")),
    "para": (*_needed("x", "y", "z"), *_optional(ANGLE, "alpha", "theta", "phi")),
    "sphere": (*_optional(LENGTH, "rmin"), *_needed("rmax"), *_ROUND,
               ("starttheta", 0.0, ANGLE), ("deltatheta", 180.0, ANGLE)),
    "orb": _needed("r"),
    "torus": (*_needed("rtor"), *_optional(LENGTH, "rmin"), *_needed("rmax"), *_ROUND),
    "eltube": _needed("dx", "dy", "dz"),
    "hype": (*_optional(LENGTH, "rmin"), *_optional(ANGLE, "inst"), *_needed("rmax"),
             *_optional(ANGLE, "outst"), *_needed("z")),
    "paraboloid": _needed("rlo", "rhi", "dz"),
    "polycone": _ROUND,
    "polyhedra": (*_ROUND, ("numsides", 1.0, PLAIN)),
    "xtru": (),
}  # fmt: skip
#: What a solid holds besides: each element's name and its numbers, which are its ``rows``.
ROWS: dict[str, dict[str, tuple[Parameter, ...]]] = {
    "polycone": {"zplane": (*_needed("z"), *_optional(LENGTH, "rmin"), *_needed("rmax"))},
    "polyhedra": {"zplane": (*_needed("z"), *_optional(LENGTH, "rmin"), *_needed("rmax"))},
    "xtru": {"twoDimVertex": _needed("x", "y"),
             "section": (*_needed("zposition"), *_optional(LENGTH, "xoffset", "yoffset"),
                         ("scalingfactor", 1.0, PLAIN))},
}  # fmt: skip
#: The solids made of two others.
BOOLEANS = ("subtraction", "union", "intersection")


def _tag(element: ET.Element) -> str:
    """An element's name without the schema's ``{namespace}`` prefix."""
    return element.tag.rsplit("}", 1)[-1]


def _attributes(element: ET.Element) -> dict[str, str]:
    """What an element states, by names in small letters: GDML's writers do not agree on them."""
    return {name.lower(): value for name, value in element.attrib.items()}


class _Reader:
    """One file being read: the geometry so far, and what its names are worth."""

    def __init__(self, length: str, angle: str) -> None:
        self.geometry = Geometry()
        self.values = Values()
        #: What a length and an angle are in, when the file does not say.
        self.units = {LENGTH: length, ANGLE: angle}

    # -- numbers --------------------------------------------------------------------------

    def unit(self, element: ET.Element, kind: str) -> float:
        """What the numbers of ``element`` of one kind are multiplied by."""
        if kind == PLAIN:
            return 1.0
        stated = _attributes(element)
        own = "lunit" if kind == LENGTH else "aunit"
        unit = stated.get(own, stated.get("unit"))
        if unit is None:
            self.geometry.unitless += 1
            unit = self.units[kind]
        return self.values.scale(unit)

    def numbers(self, element: ET.Element, wanted: tuple[Parameter, ...],
                units: ET.Element | None = None) -> tuple[float, ...]:  # fmt: skip
        """The numbers ``element`` states, in centimetres and degrees, by the units it states or
        those ``units``, the solid it is a part of, does."""
        stated = _attributes(element)
        kinds = {kind for _name, _default, kind in wanted}
        scale = {kind: self.unit(element if units is None else units, kind) for kind in kinds}
        found = []
        for name, default, kind in wanted:
            if name in stated:
                found.append(self.values.number(stated[name]) * scale[kind])
            elif default is None:
                raise GdmlError(f"<{_tag(element)}> has no '{name}' attribute")
            else:
                found.append(default)
        return tuple(found)

    def triple(self, element: ET.Element, kind: str, left_out: float = 0.0) -> Triple:
        """The ``x``, ``y`` and ``z`` of a place, a rotation or a scale."""
        x, y, z = self.numbers(element, tuple((name, left_out, kind) for name in "xyz"))
        return (x, y, z)

    # -- <define> -------------------------------------------------------------------------

    def define(self, section: ET.Element) -> None:
        for element in section:
            if self.matter(element):
                continue
            stated = _attributes(element)
            name, kind = stated.get("name", ""), _tag(element)
            if kind in ("constant", "variable"):
                value = self.values.number(stated.get("value", "0"))
                self.values.names[name] = self.geometry.constants[name] = value
            elif kind == "quantity":
                scale = self.values.scale(stated["unit"]) if "unit" in stated else 1.0
                self.values.names[name] = scale * self.values.number(stated.get("value", "0"))
            elif kind == "matrix":
                self.matrix(name, stated)
            else:
                self.place(element)

    def matrix(self, name: str, stated: dict[str, str]) -> None:
        """A ``<matrix>``; one of a single number is a constant a property may refer to."""
        columns = int(self.values.number(stated.get("coldim", "1")))
        text = stated.get("values", "")
        values = tuple(self.values.number(word) for word in text.split())
        if columns == 1 and len(values) == 1:
            self.geometry.constants[name] = values[0]
        else:
            self.geometry.matrices[name] = Matrix(name, columns, values, text)

    def place(self, element: ET.Element) -> None:
        """A named ``<position>``, ``<rotation>`` or ``<scale>``."""
        geometry, name = self.geometry, element.get("name", "")
        if _tag(element) == "position":
            geometry.positions[name] = self.triple(element, LENGTH)
        elif _tag(element) == "rotation":
            geometry.rotations[name] = self.triple(element, ANGLE)
        elif _tag(element) == "scale":
            geometry.scales[name] = self.triple(element, PLAIN)

    # -- <materials> ------------------------------------------------------------------------

    def materials(self, section: ET.Element) -> None:
        """``<isotope>``, ``<element>`` and ``<material>`` share the section."""
        for entry in section:
            self.matter(entry)

    def matter(self, entry: ET.Element) -> bool:
        """One entry that says what matter is made of, read wherever the file puts it.

        ROOT's reader walks the whole document and dispatches on each element's own name, so
        a file whose isotopes, elements and materials sit in ``<define>`` - as Geant4's
        exporter writes them, with an empty ``<materials/>`` after - is read exactly as one
        that keeps them in ``<materials>``. Only ``<sensitive>`` detectors and the like are
        left for the sections, and this answers whether the entry was one of the three.
        """
        readers = {"isotope": self.isotope, "element": self.element, "material": self.material}
        reader = readers.get(_tag(entry))
        if reader is None:
            return False
        reader(entry)
        return True

    def isotope(self, entry: ET.Element) -> None:
        name, number = entry.get("name", ""), self.values.number
        self.geometry.isotopes[name] = Isotope(
            name, int(number(entry.get("Z", "0"))), int(number(entry.get("N", "0"))),
            self.atom(entry))  # fmt: skip

    def atom(self, entry: ET.Element) -> float:
        """The grams a mole of it is, as its ``<atom>`` states."""
        atom = entry.find("atom")
        return 0.0 if atom is None else self.values.number(atom.get("value", "0"))

    def parts(self, entry: ET.Element, *tags: str) -> tuple[tuple[str, float], ...]:
        """What it is made of, and how much of each."""
        return tuple((part.get("ref", ""), self.values.number(part.get("n", "0")))
                     for part in entry if _tag(part) in tags)  # fmt: skip

    def element(self, entry: ET.Element) -> None:
        name = entry.get("name", "")
        self.geometry.elements[name] = Element(
            name=name, formula=entry.get("formula", ""),
            z=int(self.values.number(entry.get("Z", "0"))), a=self.atom(entry),
            isotopes=self.parts(entry, "fraction"))  # fmt: skip

    def material(self, entry: ET.Element) -> None:
        name, density = entry.get("name", ""), entry.find("D")
        if density is None:
            raise GdmlError(f"the material {name!r} states no <D> density")
        unit = density.get("unit", "g/cm3")
        if unit not in DENSITY_UNITS:
            raise GdmlError(f"<D> states the unknown unit {unit!r}")
        atomic = entry.find("atom") is not None
        self.geometry.materials[name] = Material(
            name=name, density=self.values.number(density.get("value", "0")) * DENSITY_UNITS[unit],
            parts=() if atomic else self.parts(entry, "fraction", "composite"),
            z=self.values.number(entry.get("Z", "0")) if atomic else None, a=self.atom(entry),
            composite=entry.find("composite") is not None,
            properties=self.properties(entry))  # fmt: skip

    def properties(self, entry: ET.Element) -> tuple[tuple[str, str], ...]:
        """Each ``<property>``, by its name and the matrix or constant it refers to."""
        found = tuple((part.get("name", ""), part.get("ref", ""))
                      for part in entry if _tag(part) == "property")  # fmt: skip
        for name, refers in found:
            if refers not in self.geometry.matrices and refers not in self.geometry.constants:
                raise GdmlError(f"the property {name!r} of {entry.get('name', '')!r} refers to "
                                f"{refers!r}, which <define> does not state")  # fmt: skip
        return found

    # -- <solids> ---------------------------------------------------------------------------

    def solids(self, section: ET.Element) -> None:
        for solid in section:
            name, shape = solid.get("name", ""), _tag(solid)
            if shape == "opticalsurface":
                self.optical(solid)
            elif shape in BOOLEANS:
                self.geometry.solids[name] = self.boolean(solid)
            else:
                self.geometry.solids[name] = Solid(
                    name=name, shape=shape, params=self.numbers(solid, SOLIDS.get(shape, ())),
                    rows=self.rows(solid, ROWS.get(shape, {})))  # fmt: skip

    def rows(
        self, solid: ET.Element, wanted: dict[str, tuple[Parameter, ...]]
    ) -> tuple[tuple[float, ...], ...]:
        """The planes or the corners a solid is given by."""
        return tuple(self.numbers(part, wanted[_tag(part)], solid)
                     for part in solid if _tag(part) in wanted)  # fmt: skip

    def boolean(self, solid: ET.Element) -> Solid:
        """A solid of two others, each with the place and the turn it has in the first's frame."""
        return Solid(
            name=solid.get("name", ""), shape=_tag(solid),
            params=self.at(solid, "position", LENGTH) + self.at(solid, "rotation", ANGLE),
            operands=(self.operand(solid, "first"), self.operand(solid, "second")),
            first=(self.at(solid, "firstposition", LENGTH)
                   + self.at(solid, "firstrotation", ANGLE)))  # fmt: skip

    def operand(self, solid: ET.Element, tag: str) -> str:
        """The solid a boolean's ``<first>`` or ``<second>`` names."""
        found = solid.find(tag)
        if found is None or found.get("ref") is None:
            raise GdmlError(f"a <{_tag(solid)}> states no <{tag} ref=...>")
        return found.get("ref", "")

    def optical(self, entry: ET.Element) -> None:
        name, plain = entry.get("name", ""), OpticalSurface("")
        self.geometry.surfaces[name] = OpticalSurface(
            name, entry.get("model", plain.model), entry.get("finish", plain.finish),
            entry.get("type", plain.kind), self.values.number(entry.get("value", "0")),
            self.properties(entry))  # fmt: skip

    # -- <structure> ------------------------------------------------------------------------

    def structure(self, section: ET.Element) -> None:
        readers = {"volume": self.volume, "assembly": self.volume, "skinsurface": self.skin,
                   "bordersurface": self.border}  # fmt: skip
        for entry in section:
            if _tag(entry) in readers:
                readers[_tag(entry)](entry)

    def volume(self, entry: ET.Element) -> None:
        name, solid = entry.get("name", ""), _tag(entry) == "volume"
        for part in entry:
            if _tag(part) in ("divisionvol", "replicavol", "paramvol", "loop"):
                raise GdmlError(f"the volume {name!r} is divided by a <{_tag(part)}>, which this "
                                f"reader does not place")  # fmt: skip
        self.geometry.volumes[name] = Volume(
            name=name, solid=_named(entry, "solidref") if solid else "",
            material=_named(entry, "materialref") if solid else "",
            placements=[self.placement(part) for part in entry if _tag(part) == "physvol"],
            auxiliary=_auxiliary(entry))  # fmt: skip

    def placement(self, physvol: ET.Element) -> Placement:
        stated = _attributes(physvol)
        return Placement(
            volume=_named(physvol, "volumeref"), position=self.at(physvol, "position", LENGTH),
            rotation=self.at(physvol, "rotation", ANGLE), name=stated.get("name", ""),
            copy=int(self.values.number(stated.get("copynumber") or "0")),
            scale=self.at(physvol, "scale", PLAIN, (1.0, 1.0, 1.0)))  # fmt: skip

    def at(self, entry: ET.Element, tag: str, kind: str, nowhere: Triple = ORIGIN) -> Triple:
        """Where it is, or how it is turned: one of ``<define>``'s, or one stated in place."""
        inline, named = entry.find(tag), entry.find(f"{tag}ref")
        if inline is not None and inline.get("ref") is None:
            return self.triple(inline, kind)
        refers = named if inline is None else inline
        if refers is None:
            return nowhere
        table = {LENGTH: self.geometry.positions, ANGLE: self.geometry.rotations,
                 PLAIN: self.geometry.scales}[kind]  # fmt: skip
        if refers.get("ref") not in table:
            raise GdmlError(f"a <{_tag(entry)}> names the {tag} {refers.get('ref')!r}, which "
                            f"<define> does not state")  # fmt: skip
        return table[refers.get("ref", "")]

    def skin(self, entry: ET.Element) -> None:
        self.geometry.skins.append(SkinSurface(
            entry.get("name", ""), self.surface(entry), _named(entry, "volumeref")))  # fmt: skip

    def border(self, entry: ET.Element) -> None:
        ends = [part.get("ref", "") for part in entry if _tag(part) == "physvolref"]
        if len(ends) != 2:
            raise GdmlError(f"the border surface {entry.get('name', '')!r} names {len(ends)} "
                            f"placed volumes and not the two it is between")  # fmt: skip
        self.geometry.borders.append(BorderSurface(
            entry.get("name", ""), self.surface(entry), *ends))  # fmt: skip

    def surface(self, entry: ET.Element) -> str:
        name = entry.get("surfaceproperty", "")
        if name not in self.geometry.surfaces:
            raise GdmlError(f"the surface {entry.get('name', '')!r} refers to the optical surface "
                            f"{name!r}, which <solids> does not define")  # fmt: skip
        return name

    # -- <setup> ----------------------------------------------------------------------------

    def setup(self, section: ET.Element) -> None:
        world = section.find("world")
        self.geometry.world = "" if world is None else world.get("ref", "")
        self.geometry.setup = section.get("name", "")


def _named(entry: ET.Element, tag: str) -> str:
    """What an element's ``<volumeref>``, or such, refers to."""
    child = entry.find(tag)
    if child is None:
        raise GdmlError(f"a <{_tag(entry)}> has no <{tag}>")
    return child.get("ref", "")


def _auxiliary(entry: ET.Element) -> dict[str, str]:
    """What a volume says of itself for a program to read, a unit multiplied on."""
    found = {}
    for part in entry:
        if _tag(part) == "auxiliary":
            value, unit = part.get("auxvalue", ""), part.get("auxunit", "")
            found[part.get("auxtype", "")] = f"{value}*{unit}" if unit else value
    return found


def _kept(tag: re.Match[bytes]) -> bytes:
    """A tag, each line break in its quotes written as the character XML does not flatten."""
    return re.sub(rb'"[^"]*"', lambda quoted: quoted[0].replace(b"\n", b"&#10;"), tag[0])


def _parsed(path: str | Path) -> ET.Element:
    """The document, the numbers of a ``<matrix>`` still on the lines they were written on: XML
    makes spaces of the line breaks in an attribute, and whoever prints a matrix has them."""
    return ET.fromstring(re.sub(rb"<matrix\b[^>]*>", _kept, Path(path).read_bytes()))


def read(path: str | Path, length: str = "cm", angle: str = "deg") -> Geometry:
    """Every table of the GDML file at ``path``, its volumes and the world volume, with what a
    number with no unit is in."""
    reader = _Reader(length, angle)
    sections = {"define": reader.define, "materials": reader.materials,
                "solids": reader.solids, "structure": reader.structure,
                "setup": reader.setup}  # fmt: skip
    for section in _parsed(path):
        if reader.matter(section):
            continue
        if _tag(section) in sections:
            sections[_tag(section)](section)
    if not reader.geometry.world:
        raise GdmlError(f"{path} has no <setup> naming the world volume")
    return reader.geometry
