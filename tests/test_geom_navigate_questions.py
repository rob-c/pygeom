"""The navigator asked one thing at a time, in a row of slabs where every answer is plain.

Six slabs, four wide and four apart, fill their row from side to side; the row is sixty long
in a hall eighty wide. The program the engine was learnt from gave the same answers.
"""

from __future__ import annotations

import pytest

from pygeom.navigate import BIG, Block, Frame, Navigator, Place, Track, Volume, names_of


def hall(told: bool = True) -> Navigator:
    """The hall, its row and the slabs, sliced or to be tried one by one."""
    track = Track()
    slab = Volume(track, Block(track, (2, 10, 10), (0, 0, 0)), name="slab")
    places = [Place(slab, Frame(track, (8 * i - 20, 0, 0)), f"slab_{i}") for i in range(6)]
    row = Volume(track, Block(track, (30, 10, 10), (0, 0, 0)), places, told=told, name="row")
    top = Volume(track, Block(track, (40, 40, 40), (0, 0, 0)),
                 [Place(row, Frame(track), "row_1")], told=told, name="TOP")  # fmt: skip
    return Navigator(track, Place(top, Frame(track), "TOP_1"))


def at(way: Navigator, point: tuple[float, float, float],
       direction: tuple[float, float, float] = (1, 0, 0)) -> Navigator:  # fmt: skip
    way.set_track(point, direction)
    way.find()
    return way


def crossed(way: Navigator) -> list[tuple[str, float]]:
    """The names a ray goes through, and where along x each begins."""
    seen = []
    while not way.outside:
        place = way.step()
        seen.append((place.name if place else "", round(way.point[0], 6)))
    return seen


@pytest.mark.parametrize("told", [True, False])
def test_a_ray_goes_through_the_slabs_in_turn_however_they_are_looked_up(told: bool) -> None:
    ways = []
    for number in range(6):
        ways += [(f"slab_{number}", 8.0 * number - 22), ("row_1", 8.0 * number - 18)]
    ways += [("TOP_1", 30.0), ("", 40.0)]
    assert crossed(at(hall(told), (-25, 1, 1))) == ways


@pytest.mark.parametrize("told", [True, False])
def test_a_ray_along_the_slabs_meets_none_of_them(told: bool) -> None:
    assert crossed(at(hall(told), (1, -9, 9), (0, 1, 0))) == [("TOP_1", 1.0), ("", 1.0)]


@pytest.mark.parametrize("told", [True, False])
def test_a_point_is_found_in_a_slab_between_two_and_nowhere(told: bool) -> None:
    way = hall(told)
    assert (at(way, (-21, 1, 1)).path(), way.same_location) == ("/TOP_1/row_1/slab_0", False)
    assert (at(way, (-22, 1, 1)).path(), way.same_location) == ("/TOP_1/row_1/slab_0", True)
    assert at(way, (-17, 1, 1)).path() == "/TOP_1/row_1"
    assert at(way, (-170, 1, 1)).path() == " "
    assert way.safety() == 130.0


def test_a_step_too_short_to_meet_anything_is_taken_where_it_is() -> None:
    way = at(hall(), (-17, 1, 1))
    assert (way.look(0.5), way.track.step) == (way.current, 0.5)
    assert (way.look(2), way.track.step) == (way.current, 2)
    met = way.look(50, True)
    assert met is not None
    assert (met.name, way.track.step) == ("slab_1", 3.0)
    for step, x in ((0.5, -16.5), (0.25, -16.25), (0.0, -16.25)):
        place = way.step(step, True)
        assert place is not None
        assert (place.name, way.point[0]) == ("row_1", x)


def test_from_outside_a_step_stops_short_of_the_hall_or_enters_it() -> None:
    way = at(hall(), (-60, 1, 1))
    assert (way.look(5), way.track.step) == (way.top, 5)
    assert (way.step(5), way.point[0], way.outside) == (None, -60.0, True)
    assert (way.step(), way.point[0], way.outside) == (way.top, -40.0, False)
    away = at(way, (-60, 1, 1), (-1, 0, 0))
    assert (away.look(), away.step(), away.next) == (None, None, None)


def test_the_way_to_one_place_is_measured_whatever_lies_between() -> None:
    way = at(hall(), (-17, 1, 1))
    far = way.look(path="/TOP_1/row_1/slab_4")
    assert far is not None
    assert (far.name, way.track.step, way.path()) == ("slab_4", 27.0, "/TOP_1/row_1")
    around = way.look(path="/TOP_1/row_1")
    assert around is not None
    assert (around.name, way.track.step) == ("row_1", 47.0)
    assert (way.look(path="/TOP_1/none_1"), way.track.step) == (None, BIG)


def test_a_ray_on_a_surface_it_leaves_by_steps_off_it() -> None:
    way = at(hall(), (30, 0, 0))
    assert (way.step(), way.track.step) == (way.top, 1e-10)
    assert (way.step_exiting, way.on_boundary) == (True, True)


def test_a_path_is_followed_as_far_as_it_leads() -> None:
    way = hall()
    assert way.route("/TOP_1/row_1/slab_2") == ([0, 2], True)
    assert way.route("/TOP_1/row_1/none_1") == ([0], False)
    assert (names_of("", "TOP"), names_of("row_1/", "TOP")) == ([], ["row_1"])
    way.follow([0, 2])
    assert way.path() == "/TOP_1/row_1/slab_2"
    assert (way.mother(), way.mother(2), way.mother(3)) == (way.places[1], way.top, None)
    way.up()
    way.up()
    way.up()
    assert way.path() == "/TOP_1"


def test_a_branch_is_kept_and_gone_back_to() -> None:
    way = hall()
    way.follow([0, 3])
    way.push()
    way.to_top()
    way.pop()
    assert way.path() == "/TOP_1/row_1/slab_3"
    assert (way.pop(), way.path()) == (False, "/TOP_1/row_1/slab_3")


def test_a_direction_is_turned_as_the_place_is_and_back() -> None:
    track = Track()
    quarter = Frame(track, (1, 2, 3), (0, -1, 0, 1, 0, 0, 0, 0, 1))
    assert quarter.to_master_direction((1, 2, 3)) == (-2, 1, 3)
    assert quarter.to_local_direction((-2, 1, 3)) == (1, 2, 3)
    assert Frame(track, (1, 2, 3)).to_master_direction((1, 2, 3)) == (1, 2, 3)
    assert quarter.to_master((1, 2, 3)) == (-1, 3, 6)
    assert quarter.to_local((-1, 3, 6)) == (1, 2, 3)


def test_what_the_caller_hung_on_a_place_is_given_back() -> None:
    track = Track()
    top = Volume(track, Block(track, (1, 1, 1), (0, 0, 0)), name="TOP")
    assert Navigator(track, Place(top, Frame(track), "TOP_1", tag="mine")).tag() == "mine"
    assert Navigator(track, top).tag() is None


def test_a_point_found_again_where_places_overlap_is_in_the_same_one() -> None:
    track = Track()
    cube = Volume(track, Block(track, (2, 2, 2), (0, 0, 0)), name="cube")
    places = [Place(cube, Frame(track, (x, 0, 0)), f"cube_{x}", overlapping=True) for x in (0, 1)]
    top = Volume(track, Block(track, (9, 9, 9), (0, 0, 0)), places, name="TOP")
    way = Navigator(track, Place(top, Frame(track), "TOP_1"))
    first = at(way, (0.5, 0, 0)).current
    assert (at(way, (0.5, 0, 0)).current, way.same_location) == (first, True)


def test_a_step_backwards_is_within_the_safety_if_there_is_any() -> None:
    way = at(hall(), (-16, 1, 1))
    assert (way.step(0.5, True), way.point[0]) == (way.current, -15.5)
    assert (way.step(-0.25, True), way.point[0]) == (way.current, -15.75)


def test_an_assembly_is_as_big_as_what_is_in_it() -> None:
    track = Track()
    empty = Volume(track, name="empty")
    assert (empty.shape.half, empty.shape.origin) == ((0, 0, 0), (0, 0, 0))
    cube = Volume(track, Block(track, (2, 2, 2), (0, 0, 0)), name="cube")
    pair = Volume(track, None, [Place(cube, Frame(track, (x, 0, 0))) for x in (-5, 7)])
    assert (pair.shape.half, pair.shape.origin) == ((8, 2, 2), (1, 0, 0))
    assert pair.shape.leave((-5, 0, 0), (1, 0, 0)) == BIG
    assert pair.shape.safety((-5, 0, 0), True) == BIG  # nothing has been found in it yet
    assert pair.shape.contains((-5, 0, 0))
    assert pair.shape.safety((-5, 0, 0), True) == 2


def test_daughters_are_looked_up_where_they_were_sliced_until_they_are_sliced_again() -> None:
    """A volume told what its daughters took up misses one that has been moved since."""
    track = Track()
    cube = Volume(track, Block(track, (2, 2, 2), (0, 0, 0)), name="cube")
    places = [Place(cube, Frame(track, (x, 0, 0)), f"cube_{x}") for x in (-5, 7)]
    old = [(2, 2, 2, -5, 0, 0), (2, 2, 2, 3, 0, 0)]
    block = Block(track, (9, 9, 9), (0, 0, 0))
    stale = Navigator(track, Volume(track, block, places, name="TOP", boxes=old))
    fresh = Navigator(track, Volume(track, block, places, name="TOP"))
    assert [at(way, (7, 0, 0)).level for way in (stale, fresh)] == [0, 1]
    assert [at(way, (-5, 0, 0)).level for way in (stale, fresh)] == [1, 1]
