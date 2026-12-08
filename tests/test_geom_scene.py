"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing layer.

The host file, `tests/test_geom_scene.py`, also exercises the adapters around this
engine - the pad painter, the plotly and pyvista backends, the class layer.
"""

from typing import Any

import numpy as np
import pytest

from pygeom.view import ParallelView, PerspectiveView, make_view


def across_and_deep(tnorm: Any) -> tuple[Any, Any]:
    """A direction across the screen, and the one straight into it, from a view's matrix."""
    across = np.asarray(tnorm[0][:3], dtype=float)
    deep = np.cross(tnorm[0][:3], tnorm[1][:3])
    return across / np.linalg.norm(across), deep / np.linalg.norm(deep)

def test_a_perspective_view_puts_the_middle_of_its_range_in_the_middle_of_the_pad() -> None:
    view = PerspectiveView([-1, -1, -1], [1, 1, 1])
    assert view.project([[0.0, 0.0, 0.0]])[0] == pytest.approx([0.0, 0.0], abs=1e-12)

def test_a_perspective_view_shrinks_what_is_further_away() -> None:
    view = PerspectiveView([-1, -1, -1], [1, 1, 1])
    across, deep = across_and_deep(view.tnorm)
    near, far = view.project([0.3 * across - 0.5 * deep, 0.3 * across + 0.5 * deep])
    assert abs(near[0]) != pytest.approx(abs(far[0]))

def test_a_point_behind_the_eye_is_thrown_far_off_the_pad() -> None:
    view = PerspectiveView([-1, -1, -1], [1, 1, 1], longitude=0.0, latitude=0.0)
    behind = view.project([[0.0, 100.0, 0.0]])[0]
    assert abs(behind).max() > 10

def test_a_pad_s_angles_are_the_view_s_longitude_and_latitude() -> None:
    view = PerspectiveView.from_pad([0, 0, 0], [1, 1, 1], theta=30.0, phi=30.0, aspect=0.5)
    assert (view.longitude, view.latitude, view.window[1] / view.window[0]) == (-120.0, 60.0, 0.5)

def test_a_view_of_nothing_still_has_a_size() -> None:
    assert PerspectiveView([0, 0, 0], [0, 0, 0]).dview == 3.0

def test_a_parallel_view_keeps_what_is_further_away_the_same_size() -> None:
    view = ParallelView([-1, -1, -1], [1, 1, 1])
    across, deep = across_and_deep(view.tnorm)
    near, far = view.project([0.3 * across - 0.5 * deep, 0.3 * across + 0.5 * deep])
    assert near == pytest.approx(far)

def test_a_view_is_chosen_and_ranged_by_its_settings() -> None:
    auto = make_view({}, [0, 0, 0], [2, 2, 2], 1.0)
    fixed = make_view({"perspective": False, "rmin": [0, 0, 0], "rmax": [4, 4, 4]}, None, None, 1.0)
    assert isinstance(auto, PerspectiveView) and list(auto.rmax) == [2.0, 2.0, 2.0]
    assert isinstance(fixed, ParallelView)

