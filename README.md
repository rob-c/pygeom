# pygeom

Detector geometry as arithmetic — the solids, placements, meshes, scenes and
views of a particle detector's geometry, over NumPy arrays, with no ROOT and
no renderer.

- **`pygeom.matrix`** — the placement matrices: a translation and the three
  rotations a placement carries, composed and inverted as ROOT's `TGeo`
  composes them.
- **`pygeom.shapes`** — every solid as a surface of points and faces: the box,
  tube, cone, sphere, ellipsoid, torus, cut tube, paraboloid, hyperboloid,
  trapezoids, polyhedra and the tessellated solid, each tessellated the way
  ROOT's `TGeo` tessellates it for an OpenGL viewer.
- **`pygeom.mesh`** — what the shapes are made of: circle and polygon profiles,
  extrusions, surfaces of revolution, hexahedra, and meshes merged.
- **`pygeom.gdml`** — GDML read into placements and materials, and written
  back out; **`pygeom.composite`** the shape grammar a GDML file names a
  solid's dimensions by.
- **`pygeom.projection`** and **`pygeom.view`** — where a volume sits against
  the picture plane, and the parallel and perspective cameras that decide it.
- **`pygeom.scene`** — the volume tree a viewer is sent: solids with their
  colours and transparency, extents, points.
- **`pygeom.navigate`** — which volume a point is in and where a ray goes from
  there, surface by surface, in trees of boxes and assemblies: volumes that
  overlap, places that come before the tree they are in, and the distance in
  which nothing is met. Its rounding is the caller's to choose, so that it can
  follow a compiled program to the last bit.
- **`pygeom.wavefront`** — Wavefront `.obj` files, the meshes a tessellated
  solid is imported from.

The engine takes numbers and arrays and returns them. There is no `TGeo`
class layer and no drawing here: the pad's wireframe, a plotly figure or a
pyvista render is the caller's to make from a scene.

## Dependencies

NumPy (>= 1.22). Nothing else.

## Install

```bash
pip install -e .          # from this checkout, with the tests
pytest                    # no ROOT needed
```

GPL-3.0-or-later.
