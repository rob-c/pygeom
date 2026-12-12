"""What a GDML file says, as plain data: its tables, its volumes and what is placed in them.

Lengths are in centimetres, angles in degrees and densities in g/cm3, whatever the file states
them in. A solid's numbers are the ones GDML states, which are a box's, a trapezoid's and a
tube's **whole** lengths along their axes, not the halves many a modeller keeps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .gdmlvalues import GdmlError

__all__ = [
    "BorderSurface", "Counts", "Element", "Geometry", "Isotope", "Material", "Matrix",
    "OpticalSurface", "Placement", "SkinSurface", "Solid", "Volume",
]  # fmt: skip

Triple = tuple[float, float, float]
#: Nowhere, and turned by nothing.
ORIGIN: Triple = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Isotope:
    """One isotope: its protons, its nucleons and the grams a mole of it is."""

    name: str
    z: int
    n: int
    a: float


@dataclass(frozen=True)
class Element:
    """A chemical element: of one atomic mass, or of isotopes by their abundances."""

    name: str
    formula: str
    z: int
    a: float
    isotopes: tuple[tuple[str, float], ...] = ()
    #: Its nucleons, when they are said: no reader goes by them.
    n: int = 0


@dataclass(frozen=True)
class Material:
    """A material: a density in g/cm3 and its parts, each a fraction by name.

    One that states an ``<atom>`` has ``z`` and ``a`` and no parts. ``composite`` is for parts
    counted in atoms. Each property is a name and the matrix or constant it refers to.
    """

    name: str
    density: float
    parts: tuple[tuple[str, float], ...] = ()
    z: float | None = None
    a: float = 0.0
    composite: bool = False
    properties: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Solid:
    """A shape: ``shape`` names the GDML solid, ``params`` its numbers in cm and degrees.

    A boolean solid names its two operands in ``operands`` and has in ``params`` the second
    one's position and rotation, and in ``first`` the first one's; a solid of planes or corners
    has those in ``rows``.
    """

    name: str
    shape: str
    params: tuple[float, ...] = ()
    operands: tuple[str, ...] = ()
    first: tuple[float, ...] = ORIGIN + ORIGIN
    rows: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class Placement:
    """One ``<physvol>``: the volume placed, where, turned how - by x, by y and by z, the
    mother's frame into the volume's - and mirrored how."""

    volume: str
    position: Triple = ORIGIN
    rotation: Triple = ORIGIN
    name: str = ""
    copy: int = 0
    scale: Triple = (1.0, 1.0, 1.0)


@dataclass
class Volume:
    """A volume: its solid's and material's names, and the volumes placed inside it. An
    assembly is one of no solid."""

    name: str
    solid: str
    material: str
    placements: list[Placement] = field(default_factory=list)
    auxiliary: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Matrix:
    """A table of numbers a property refers to, by rows of ``columns``, and its own text."""

    name: str
    columns: int
    values: tuple[float, ...]
    text: str = ""


@dataclass(frozen=True)
class OpticalSurface:
    """How light leaves a surface: the model's words, a number and properties."""

    name: str
    model: str = "glisur"
    finish: str = "polished"
    kind: str = "dielectric_metal"
    value: float = 0.0
    properties: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SkinSurface:
    """An optical surface all round a volume."""

    name: str
    surface: str
    volume: str


@dataclass(frozen=True)
class BorderSurface:
    """An optical surface between two placed volumes, from the first into the second."""

    name: str
    surface: str
    first: str
    second: str


@dataclass(frozen=True)
class Counts:
    """What the tree amounts to: its nodes, volumes and how many nodes are at each depth."""

    nodes: int
    volumes: int
    max_level: int
    levels: tuple[int, ...]


@dataclass
class Geometry:
    """A whole file: the tables, the volumes, and the volume the tree hangs from."""

    elements: dict[str, Element] = field(default_factory=dict)
    materials: dict[str, Material] = field(default_factory=dict)
    solids: dict[str, Solid] = field(default_factory=dict)
    volumes: dict[str, Volume] = field(default_factory=dict)
    positions: dict[str, Triple] = field(default_factory=dict)
    rotations: dict[str, Triple] = field(default_factory=dict)
    world: str = ""
    #: The ``<setup>``'s own name.
    setup: str = ""
    isotopes: dict[str, Isotope] = field(default_factory=dict)
    scales: dict[str, Triple] = field(default_factory=dict)
    #: Each ``<constant>`` and ``<variable>``, and each ``<matrix>`` of one number.
    constants: dict[str, float] = field(default_factory=dict)
    matrices: dict[str, Matrix] = field(default_factory=dict)
    surfaces: dict[str, OpticalSurface] = field(default_factory=dict)
    skins: list[SkinSurface] = field(default_factory=list)
    borders: list[BorderSurface] = field(default_factory=list)
    #: How many lengths and angles the file stated no unit for.
    unitless: int = 0

    def counts(self) -> Counts:
        """The nodes of the tree, level by level."""
        if self.world not in self.volumes:
            raise GdmlError(f"the <setup> names the volume {self.world!r}, which the file "
                            f"does not define")  # fmt: skip
        levels: dict[int, int] = {}
        stack = [(self.world, 0)]
        while stack:
            name, level = stack.pop()
            levels[level] = levels.get(level, 0) + 1
            placed = self.volumes.get(name)
            if placed is None:
                raise GdmlError(f"a <physvol> places the volume {name!r}, which the file "
                                f"does not define")  # fmt: skip
            stack.extend((child.volume, level + 1) for child in placed.placements)
        return Counts(nodes=sum(levels.values()), volumes=len(self.volumes),
                      max_level=max(levels),
                      levels=tuple(levels[index] for index in range(max(levels) + 1)))  # fmt: skip
