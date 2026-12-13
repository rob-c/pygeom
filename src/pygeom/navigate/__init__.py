"""Finding the way about a geometry: which volume a point is in, and where a ray goes.

A :class:`Navigator` walks a tree of :class:`Volume`\\ s, each a solid with
:class:`Place`\\ s of others in it. It is told a point, finds the deepest place that holds
it, and follows a ray from there surface by surface::

    track = Track()
    inner = Volume(track, Block(track, (1, 1, 1)))
    world = Volume(track, Block(track, (9, 9, 9)), [Place(inner, Frame(track, (3, 0, 0)))])
    way = Navigator(track, world)
    way.set_track((0, 0, 0), (1, 0, 0))
    way.find()      # the world's own place
    way.step()      # the inner volume's, and way.point is now (2, 0, 0)

The order in which surfaces are compared, the tolerances, and what is done where volumes
overlap are part of the answer, not details of it: a ray along an edge goes one way or
the other by them, and a hundred thousand rays find every edge. They follow the rules the
detector simulations use, so that a ray counted here crosses what it crosses there.

:class:`Priority` holds places that come before the tree they are in, for a geometry whose
volumes were moved into one another.
"""

from __future__ import annotations

from .frames import BIG, TOLERANCE, UNTURNED, Frame, Point, Track
from .priority import Entry, Priority
from .slices import placed_box
from .state import names_of
from .step import Steps
from .tree import Block, Cluster, Place, Shape, Volume

__all__ = [
    "BIG", "Block", "Cluster", "Entry", "Frame", "Navigator", "Place", "Point", "Priority",
    "Shape", "TOLERANCE", "Track", "UNTURNED", "Volume", "names_of", "placed_box",
]  # fmt: skip


class Navigator(Steps):
    """A navigation of one tree: where it is, and how to go on from there."""
