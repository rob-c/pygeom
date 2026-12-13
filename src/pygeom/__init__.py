"""Detector geometry as arithmetic: solids, placements, meshes, scenes and views, over NumPy.

A geometry is a tree of volumes, each a shape of a material, placed in its
mother by a rotation and a translation. What of that is arithmetic is here:

- :mod:`~pygeom.matrix` - the placement matrices, and the rotations they carry;
- :mod:`~pygeom.shapes` - every solid as a surface of points and faces, made
  by :mod:`~pygeom.mesh`'s profiles, extrusions, revolutions and boxes;
- :mod:`~pygeom.gdml` - GDML, the Geometry Description Markup Language, read
  into placements and materials, and written back out;
- :mod:`~pygeom.composite` - the shape grammar a GDML file names its
  solid's dimensions by;
- :mod:`~pygeom.projection` and :mod:`~pygeom.view` - where a volume sits
  against the picture plane, and the camera that decides it;
- :mod:`~pygeom.scene` - the volumes a viewer is sent: solids, extents,
  points;
- :mod:`~pygeom.boxes` and :mod:`~pygeom.voxels` - the box a solid takes up,
  worked out rather than measured, and the slices that say which daughters of
  a volume lie where;
- :mod:`~pygeom.navigate` - which volume a point is in, and where a ray from
  it goes, through boxes and assemblies;
- :mod:`~pygeom.wavefront` - Wavefront ``.obj`` files, the meshes a
  tessellated solid is imported from.

There is no class layer for ROOT's ``TGeo`` here and no renderer: the engine
takes numbers and NumPy arrays and returns them. A picture of a pad, a
plotly figure or a pyvista render is the host's to make.
"""

from __future__ import annotations

from .matrix import IDENTITY as IDENTITY
from .matrix import Matrix as Matrix
from .mesh import Mesh as Mesh
from .scene import Solid as Solid

__all__ = ["IDENTITY", "Matrix", "Mesh", "Solid"]
