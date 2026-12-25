"""Which points a shape holds, how deep, and which it is sampled at: ROOT's check arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

from pygeom import inside as engine
from pygeom import shapes
from pygeom.mesh import Mesh


def test_a_box_holds_the_points_inside_it_and_no_others():
    box = shapes.box(1.0, 1.0, 1.0)
    held = engine.inside(box, [[0.0, 0.0, 0.0], [0.9, 0.9, 0.9], [1.1, 0.0, 0.0], [-1.1, 0, 0]])
    assert list(held) == [True, True, False, False]


def test_a_tubes_wall_is_solid_and_its_bore_is_not():
    tube = shapes.tube(0.5, 2.0, 1.0)
    held = engine.inside(tube, [[1.0, 0, 0], [0.0, 0, 0], [1.8, 0, 0], [2.2, 0, 0], [0.3, 0, 0]])
    assert list(held) == [True, False, True, False, False]


def test_a_polycone_holds_the_frustum_its_sections_describe():
    cone = shapes.pcon(0.0, 360.0, [(0.0, 0.0, 1.0), (2.0, 0.0, 3.0)])
    held = engine.inside(cone, [[0.5, 0, 0], [1.5, 0, 1], [2.5, 0, 1], [0.5, 0, 1], [4.0, 0, 1]])
    assert list(held) == [True, True, False, True, False]


def test_a_spheres_centre_is_inside_even_where_all_its_faces_meet():
    """The pole of a tessellated sphere is one point its fan of thin triangles shares, so a ray
    cast from the axis leaves through their edge and is counted twice: the vote of three rays is
    what keeps the centre inside."""
    sphere = shapes.sphere(0.0, 2.0)
    held = engine.inside(
        sphere,
        [[0.0, 0, 0], [0.0, 0, -1.99], [1.9, 0, 0], [2.1, 0, 0], [0.0, 0, -2.1], [1.5, 1.4, 0]],
    )
    assert list(held) == [True, True, True, False, False, False]


def test_a_shell_excludes_the_cavity_it_was_cut_from():
    shell = shapes.sphere(0.5, 2.0)
    held = engine.inside(shell, [[0.0, 0, 0], [1.0, 0, 0], [0.4, 0, 0], [2.2, 0, 0]])
    assert list(held) == [False, True, False, False]


def test_a_trapezoid_is_held_within_the_faces_its_ends_give():
    taper = shapes.trd2(1.0, 3.0, 1.0, 2.0, 2.0)
    held = engine.inside(taper, [[0.0, 0, 0], [2.0, 0, 0], [2.0, 0, 1.9], [0.5, 0.5, 0]])
    assert list(held) == [True, False, True, True]


def test_depth_is_the_distance_to_the_nearest_face_inside_or_out():
    box = shapes.box(1.0, 1.0, 1.0)
    depths = engine.depth(box, [[0.0, 0, 0], [0.9, 0, 0], [1.1, 0, 0], [0.0, 0, 1.5]])
    assert list(np.round(depths, 12)) == [1.0, pytest.approx(0.1), pytest.approx(0.1),
                                          pytest.approx(0.5)]  # fmt: skip


def test_a_shells_depth_is_its_distance_to_the_nearer_of_its_two_surfaces():
    shell = shapes.sphere(0.5, 2.0)
    depths = engine.depth(shell, [[1.0, 0, 0], [2.2, 0, 0]])
    assert list(np.round(depths, 1)) == [pytest.approx(0.5), pytest.approx(0.2)]


def test_asking_about_no_points_at_all_says_nothing_is_held():
    box = shapes.box(1.0, 1.0, 1.0)
    assert list(engine.inside(box, np.zeros((0, 3)))) == []
    assert list(engine.depth(box, np.zeros((0, 3)))) == []


def test_an_empty_surface_holds_nothing_and_is_infinitely_far_from_everything():
    empty = Mesh(np.zeros((3, 3)), [])
    assert list(engine.inside(empty, [[0.0, 0, 0]])) == [False]
    assert list(engine.depth(empty, [[0.0, 0, 0]])) == [np.inf]


def test_a_flat_surface_is_no_surface_to_be_inside_of():
    """A mesh of two coincident edges and one real one has no volume, and its triangles are
    thinner than the numbers they are made of."""
    flat = Mesh(np.array([[0.0, 0, 0], [1e-16, 0, 0], [0.0, 1.0, 0]]), [(0, 1, 2)])
    assert list(engine.inside(flat, [[0.0, 0.5, 0.0]])) == [False]


def test_more_points_than_one_batch_are_all_answered():
    box = shapes.box(1.0, 1.0, 1.0)
    outside = np.full((engine.BATCH + 1, 3), 2.0)
    outside[0] = (0.0, 0.0, 0.0)
    outside[-1] = (0.0, 0.0, 0.0)
    held = engine.inside(box, outside)
    assert held[0] and held[-1] and not held[1:-1].any()
    assert len(engine.depth(box, outside)) == engine.BATCH + 1


def test_a_mesh_can_be_read_out_of_the_frame_it_was_drawn_in():
    turned = shapes.box(1.0, 1.0, 1.0).transformed(_turned_quarter_turn())
    assert list(engine.inside(turned, [[0.0, 0, 0], [0.9, 0, 0]])) == [True, True]


def _turned_quarter_turn():
    from pygeom.matrix import Matrix

    return Matrix().rotated(2, 90.0)


def test_a_boxs_sample_is_its_corners_and_the_points_along_its_edges():
    """ROOT samples a shape the way ``TGeoBBox::GetPointsOnSegments`` does: its own points, then
    an equal share along each of its segments."""
    drawn = shapes.box(1, 1, 1)
    sample = engine.sampled(drawn, 1000)
    corners = len(drawn.points)
    assert (sample[:corners] == drawn.points).all()
    assert len(sample) == corners + 1000
    # 1000 over 12 edges is 83 each, and the last edge takes the 4 left over.
    assert _nearest_edge(drawn, sample[corners:]).max() < 1.0e-12


def test_an_equal_share_of_the_sample_lands_on_the_middle_of_each_edge():
    drawn = shapes.box(1, 1, 1)
    corners = len(drawn.points)
    edges = drawn.edges()
    sample = engine.sampled(drawn, len(edges))
    middle = (drawn.points[edges[:, 0]] + drawn.points[edges[:, 1]]) / 2.0
    assert len(sample) == corners + len(edges)
    assert (np.abs(sample[corners:] - middle) < 1.0e-12).all()


def test_the_last_edge_takes_the_points_the_equal_share_leaves_over():
    drawn = shapes.box(1, 1, 1)
    corners, edges = len(drawn.points), drawn.edges()
    sample = engine.sampled(drawn, len(edges) + 1)[corners:]
    first, second = drawn.points[edges[0, 0]], drawn.points[edges[0, 1]]
    assert (np.abs(sample[0] - (first + second) / 2.0) < 1.0e-12).all()
    one, other = drawn.points[edges[-1][0]], drawn.points[edges[-1][1]]
    assert np.allclose(sample[-2], one + (other - one) / 3.0)
    assert np.allclose(sample[-1], one + 2.0 * (other - one) / 3.0)


def test_asking_for_no_points_leaves_only_the_shapes_own():
    drawn = shapes.box(1, 1, 1)
    assert (engine.sampled(drawn, 0) == drawn.points).all()


def test_a_surface_of_no_edges_is_only_the_points_it_has():
    assert len(engine.sampled(Mesh(np.zeros((0, 3)), []), 1000)) == 0
    alone = Mesh(np.array([[1.0, 2.0, 3.0]]), [])
    assert (engine.sampled(alone, 1000) == alone.points).all()


def test_more_points_than_there_are_edges_still_lands_one_on_each():
    drawn = shapes.box(1, 1, 1)
    corners, edges = len(drawn.points), drawn.edges()
    sample = engine.sampled(drawn, 5)[corners:]
    assert len(sample) == 5
    assert (np.abs(sample - (drawn.points[edges[:5, 0]] + drawn.points[edges[:5, 1]]) / 2.0)
            < 1.0e-12).all()  # fmt: skip


def _nearest_edge(drawn, points):
    """How far each point is from the nearest edge of ``drawn``."""
    ends = drawn.points[drawn.edges()]
    start, along = ends[:, 0], ends[:, 1] - ends[:, 0]
    apart = points[:, None, :] - start[None, :, :]
    where = np.clip(np.einsum("ptj,tj->pt", apart, along) / (along * along).sum(axis=1), 0, 1)
    nearest = start[None, :, :] + where[:, :, None] * along[None, :, :]
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(axis=2)).min(axis=1)
