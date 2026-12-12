"""Boxes worked out from a solid's numbers, and the slices that say which daughter is where.

The tables of slices were read out of a geometry file that another program wrote.
"""

import numpy as np
import pytest

from pygeom import Matrix
from pygeom.boxes import boxed, hollow_sphere, sector
from pygeom.voxels import overlapping, placed_boxes, sliced

#: Two cubes of side 200 side by side, as six numbers each.
PAIR = np.array([[100.0, 100, 100, 0, 0, 0], [100, 100, 100, 200, 0, 0]])


def test_a_sector_reaches_its_outer_radius_where_it_crosses_an_axis_and_its_corners_elsewhere():
    low, high = sector(1.0, 2.0, 10.0, 90.0)
    half, middle = boxed((low, high), -3.0, 3.0)
    assert half == pytest.approx([1.1584559306791382, 0.9131759111665348, 3.0], rel=1e-15)
    assert middle == pytest.approx([0.81115958, 1.08682409, 0.0], rel=1e-8)
    low, high = sector(1.0, 2.0, 100.0, 200.0)
    assert (low[0], low[1]) == (-2.0, -2.0)
    assert high == pytest.approx([1.0, 2 * np.sin(np.radians(100.0))], rel=1e-15)


def test_a_shell_of_part_of_a_sphere_is_boxed_by_the_widest_it_gets() -> None:
    half, middle = hollow_sphere(1.0, 2.0, (10.0, 100.0), (10.0, 200.0))
    assert half == pytest.approx([1.9848077530122081, 1.3420201433256687, 1.1584559306791382])
    assert middle == pytest.approx([-0.01519225, 0.65797986, 0.81115958], rel=1e-6)
    half, middle = hollow_sphere(0.0, 2.0, (0.0, 30.0), (350.0, 10.0))
    assert half[1] == pytest.approx(np.sin(np.radians(10.0)))
    half, middle = hollow_sphere(1.0, 2.0, (0.0, 180.0), (0.0, 360.0))
    assert (list(half), list(middle)) == ([2.0, 2.0, 2.0], [0.0, 0.0, 0.0])


def test_daughters_are_boxed_where_their_matrices_put_them() -> None:
    turned = Matrix(translation=[5.0, 0.0, 0.0]) @ Matrix().rotated(2, 90.0)
    boxes = placed_boxes([([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], turned)])
    assert boxes == pytest.approx(np.array([[2.0, 1.0, 3.0, 5.0, 1.0, 0.0]]))
    assert placed_boxes([]).shape == (0, 6)


def test_an_axis_is_cut_where_daughters_begin_and_end_with_who_is_in_each_slice() -> None:
    x, y, z = sliced(PAIR, [500.0] * 3, [0.0] * 3)
    assert (x.priority, y.priority, z.priority) == (2, 1, 1)
    assert list(x.edges) == [-100.0, 100.0, 300.0]
    assert (list(x.starts), list(x.extra_starts), list(x.counts)) == ([0, 1], [0, 4], [1, 1])
    assert (list(x.extra), list(x.bits)) == ([1, 1, 0, 0, 1, 1, 1, 1], [1, 2])
    assert list(y.edges) == [-100.0, 100.0]
    assert len(y.counts) == len(y.bits) == 0


def test_a_slice_nothing_is_in_takes_no_bytes() -> None:
    boxes = np.array([[1.0, 1, 1, 0, 0, 0], [1, 1, 1, 10, 0, 0], [0.5, 1, 1, 0, 0, 0]])
    x, _, _ = sliced(boxes, [50.0] * 3, [0.0] * 3)
    assert list(x.edges) == [-1.0, -0.5, 0.5, 1.0, 9.0, 11.0]
    assert list(x.counts) == [1, 2, 1, 0, 1]
    assert list(x.starts) == [0, 1, 2, 3, 3]
    assert list(x.bits) == [1, 5, 1, 2]
    assert list(x.extra) == [1, 0, 0, 1, 1, 2, 2, 0, 1, 0, 0, 0, 1, 1, 1, 1]


def test_an_axis_the_daughters_fill_is_left_out() -> None:
    x, y, z = sliced(PAIR, [200.0, 100.0, 100.0], [100.0, 0.0, 0.0])
    assert (x.priority, y.priority, z.priority) == (2, 0, 0)
    assert len(y.edges) == 0


def test_daughters_no_axis_tells_apart_cannot_be_sliced_but_one_alone_can() -> None:
    same = np.array([[1.0, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]])
    assert sliced(same, [1.0] * 3, [0.0] * 3) is None
    assert sliced(same[:1], [1.0] * 3, [0.0] * 3) is not None


def test_what_is_flat_cannot_be_sliced() -> None:
    x, y, z = sliced(PAIR, [500.0, 0.0, 500.0], [0.0] * 3)
    assert [(one.priority, len(one.edges)) for one in (x, y, z)] == [(0, 0)] * 3
    flat = np.array([[1.0, 0.0, 1, 0, 0, 0]])
    assert sliced(flat, [5.0] * 3, [0.0] * 3) is None


def test_a_daughter_overlaps_those_whose_boxes_it_reaches_into() -> None:
    boxes = np.array([[1.0, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0], [1, 1, 1, 2, 0, 0]])
    assert overlapping(boxes, 0) == [1]
    assert overlapping(boxes, 1) == [0, 2]
