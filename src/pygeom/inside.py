"""Which points a solid holds, and how far its surface is: the arithmetic an overlap check needs.

A shape reaches here as the same :class:`~.mesh.Mesh` the painters draw, so a point is inside when
a ray from it leaves through an odd number of faces, and its depth is its distance to the nearest
triangle. One answer then serves every solid alike - a box, a polycone, a tessellated one - which
is what ROOT's per-class ``Contains`` and ``Safety`` answer shape by shape.

A solid of revolution is a mesh of flat faces, so a point just inside a curved wall can read as
outside by less than the tessellation's sagitta. Every caller that compares a depth with a
distance (ROOT's overlap check and ours) discards answers nearer than the distance it was given,
so the difference is the one place it cannot matter.
"""

from __future__ import annotations

import numpy as np

__all__ = ["inside", "depth", "sampled"]


#: The directions a ray is cast in, each with no face, edge or corner of an axis-aligned mesh hit
#: exactly - which a direction like ``(0, 0, 1)`` would do for a box. Three, because a ray can
#: still graze the edge two tessellated faces share and be counted twice there: a point is inside
#: when most of the rays say so.
CASTS = (
    (0.2696723314, 0.5668982429, 0.7782237127),
    (0.7782237127, 0.2696723314, 0.5668982429),
    (0.5668982429, 0.7782237127, 0.2696723314),
)

#: How many points are taken at once, so a long list never builds a point-by-triangle array too
#: big to hold.
BATCH = 4096


def _triangles(mesh: object) -> np.ndarray:
    """The mesh's faces as (K, 3, 3): each triangle's three corners."""
    corners = np.asarray(mesh.points, dtype=np.float64)  # type: ignore[attr-defined]
    return corners[mesh.triangles()]  # type: ignore[attr-defined]


def _flat(corners: np.ndarray) -> np.ndarray:
    """Which triangles are real, rather than the sliver a collapsed ring leaves behind.

    A surface of revolution whose end ring has no radius has a fan of triangles there, and the
    ones with two coincident corners have no area; a ring with a radius of 1e-16 has slivers
    whose own area arithmetic is all rounding error, so a triangle counts as flat when it is
    thinner than the coordinates it is made of.
    """
    sides = [corners[:, (at + 1) % 3] - corners[:, at] for at in range(3)]
    squared = [np.einsum("ij,ij->i", side, side) for side in sides]
    across = np.cross(sides[0], sides[1])
    area = np.linalg.norm(across, axis=1)
    return area <= 1.0e-12 * np.max(np.stack(squared, axis=0), axis=0)


def _rays_hit(points: np.ndarray, corners: np.ndarray, direction: tuple[float, ...]) -> np.ndarray:
    """Which of ``points`` a ray along ``direction`` leaves one of ``corners`` through.

    Moller and Trumbore's test, over every point and every triangle at once: the ray meets the
    triangle's plane inside the triangle and ahead of the point. The parity of the number of
    triangles left through is what an inside test wants.
    """
    direction = np.asarray(direction, dtype=np.float64)
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    across = np.cross(np.broadcast_to(direction, first.shape), second)
    area = np.einsum("ij,ij->i", first, across)
    keep = np.abs(area) > _flat(corners)
    if not keep.any():
        return np.zeros(len(points), dtype=bool)
    first, across, area = first[keep], across[keep], area[keep]
    second, start = second[keep], corners[keep][:, 0]
    reach = 1.0 / area
    offset = points[:, None, :] - start[None, :, :]
    u = reach[None, :] * np.einsum("ptj,tj->pt", offset, across)
    along = np.cross(offset, first[None, :, :])
    v = reach[None, :] * np.einsum("ptj,tj->pt", along, np.broadcast_to(direction, first.shape))
    near = reach[None, :] * np.einsum("ptj,tj->pt", along, second)
    hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (near > 0.0)
    return (np.count_nonzero(hit, axis=1) % 2) == 1


def inside(mesh: object, points: object) -> np.ndarray:
    """Which of ``points``, in the frame the mesh is in, the closed surface holds."""
    wanted = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    corners = _triangles(mesh)
    if not len(wanted) or not len(corners):
        return np.zeros(len(wanted), dtype=bool)
    votes = np.zeros((len(CASTS), len(wanted)), dtype=bool)
    for number, direction in enumerate(CASTS):
        found = [
            _rays_hit(wanted[at : at + BATCH], corners, direction)
            for at in range(0, len(wanted), BATCH)
        ]
        votes[number] = np.concatenate(found)
    return np.count_nonzero(votes, axis=0) > len(CASTS) // 2


def _on_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The nearest point of each segment ``(start, end)`` to ``points``: (P, 3) at each of T."""
    along = (end - start)[None, :, :]
    offset = points[:, None, :] - start[None, :, :]
    length = np.einsum("tj,tj->t", along[0], along[0])[None, :]
    safe = np.where(length == 0.0, 1.0, length)
    at = np.clip(np.einsum("ptj,tj->pt", offset, along[0]) / safe, 0.0, 1.0)
    return start[None, :, :] + at[:, :, None] * along


def _squared(points: np.ndarray, nearest: np.ndarray) -> np.ndarray:
    """How far each nearest point is from the point it is nearest to, squared."""
    apart = nearest - points[:, None, :]
    return np.einsum("ptj,ptj->pt", apart, apart)


def _closest_on(points: np.ndarray, a: np.ndarray, b: np.ndarray,
                c: np.ndarray) -> np.ndarray:  # fmt: skip
    """The nearest point of each triangle ``(a, b, c)`` to ``points``: (P, T, 3).

    The plane's own answer where it falls inside the triangle, and otherwise the nearest of the
    three sides - what a triangle's nearest point is, worked out for all of them at once.
    """
    first, second = (b - a)[None, :, :], (c - a)[None, :, :]
    offset = points[:, None, :] - a[None, :, :]
    dot00 = np.einsum("ptj,ptj->pt", np.broadcast_to(first, offset.shape), first)
    dot01 = np.einsum("ptj,ptj->pt", np.broadcast_to(second, offset.shape), first)
    dot11 = np.einsum("ptj,ptj->pt", np.broadcast_to(second, offset.shape), second)
    dot20 = np.einsum("ptj,ptj->pt", offset, first)
    dot21 = np.einsum("ptj,ptj->pt", offset, second)
    denominator = dot00 * dot11 - dot01 * dot01
    safe = np.where(denominator == 0.0, 1.0, denominator)
    v = (dot11 * dot20 - dot01 * dot21) / safe
    w = (dot00 * dot21 - dot01 * dot20) / safe
    plane = a[None, :, :] + v[:, :, None] * first + w[:, :, None] * second
    within = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0) & (denominator != 0.0)
    sides = [_on_segment(points, start, end) for start, end in ((a, b), (b, c), (c, a))]
    gaps = [np.where(within, _squared(points, plane), np.inf)]
    gaps += [_squared(points, side) for side in sides]
    at = np.argmin(np.stack(gaps, axis=0), axis=0)
    stacked = np.stack([plane, *sides], axis=0)
    return np.take_along_axis(stacked, at[None, :, :, None], axis=0)[0]


def depth(mesh: object, points: object) -> np.ndarray:
    """How far each of ``points`` is from the surface, inside or out - ROOT's ``Safety``."""
    wanted = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    corners = _triangles(mesh)
    if not len(wanted) or not len(corners):
        return np.full(len(wanted), np.inf)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    found = []
    for at in range(0, len(wanted), BATCH):
        batch = wanted[at : at + BATCH]
        nearest = _closest_on(batch, a, b, c)
        found.append(np.sqrt(np.min(_squared(batch, nearest), axis=1)))
    return np.concatenate(found)


def sampled(mesh: object, npoints: int) -> np.ndarray:
    """The points an overlap check samples a shape at: its own points, and the points spread
    along each of its edges.

    ROOT fills the same list in ``TGeoChecker::BuildMeshPointsCache`` - ``SetPoints`` gives the
    shape's points, then ``GetPointsOnSegments`` adds ``npoints`` more, an equal share along every
    segment and whatever is left over to the last one, each at ``1/(share + 1)`` of the way from
    its segment's first end. Sampling the surface rather than filling its volume is what makes the
    check cheap, and why a shape wholly inside another can pass unfound: only surfaces that cross
    put points of one shape inside the other.
    """
    points = np.asarray(mesh.points, dtype=np.float64)  # type: ignore[attr-defined]
    edges = np.asarray(mesh.edges(), dtype=np.int64).reshape(-1, 2)  # type: ignore[attr-defined]
    if npoints <= 0 or not len(edges):
        return points
    per = max(int(npoints) // len(edges), 1)
    remaining = int(npoints)
    made: list[np.ndarray] = []
    for at, (one, other) in enumerate(edges):
        if at == len(edges) - 1:  # the last edge takes whatever the equal share left over
            per = remaining
        taken = min(per, remaining)
        if taken <= 0:
            break
        along = (np.arange(1, taken + 1) / (per + 1))[:, None]
        made.append(points[one] + along * (points[other] - points[one]))
        remaining -= taken
    return np.concatenate([points, *made]) if made else points
