"""`room` against scenes whose sizes are known: where a thing of a size goes beside others, inside
walls, on top of another and under a board, as one or two cameras see them."""

from __future__ import annotations

import json
import math
import re
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import over, placed, room
from tests import test_robolab_over as hands
from tests.test_robolab_free_way import shown
from tests.test_robolab_grips import box, told
from tests.test_robolab_measure import SHOULDER, scene
from tests.test_robolab_verbs import Pilot, _loops_closed, pixel

__all__ = ["_loops_closed"]

ABOVE = ((0.45, -0.02, 0.7), (0.5, 0.0, 0.0))
"""A camera nearly straight over the middle, which sees into hollows."""
WALLS = [((0.5, y, 0.03), (0.2, 0.01, 0.06), 0.0) for y in (-0.075, 0.075)]
WALLS += [((x, 0.0, 0.03), (0.01, 0.14, 0.06), 0.0) for x in (0.405, 0.595)]
FLOOR = ((0.5, 0.0, 0.003), (0.2, 0.16, 0.006), 0.0)
"""A low box without a lid: inside its walls the floor is 18 by 14 cm, 6 mm over the table."""
DEEP = [((x, y, 0.075), (a, b, 0.15), turn) for (x, y, _), (a, b, _), turn in WALLS]
"""The same walls, 15 cm high."""
ASIDE = ((0.5, 1.1, 0.45), (0.5, 0.05, 0.05))
"""A camera that sees one side of that, and nothing of its floor."""


def ask(
    cameras: dict[str, Camera], point: Any, eye: str = "eye0", own: Any = None, **given: float
) -> tuple[bool, list[room.Place], str]:
    """What `room` finds from the pixel that shows a point, and what it says."""
    column, row = pixel(cameras[eye], point)
    p = room.Params(camera=eye, u=column, v=row, **given)  # type: ignore[arg-type]
    thing = room.meant(nothing_known(), p, np.array(point))
    assert isinstance(thing, room.Thing)
    found = room.find(cameras, eye, column, row, p, thing, own)
    if isinstance(found, str):
        return False, [], room.words(p, thing, found)
    return found.goes, found.places, room.words(p, thing, found)


def nothing_known() -> Any:
    return SimpleNamespace(measured=(), grips=(), places=(), closed=None, bare=False)


def hand_eye(look: dict[str, float]) -> tuple[Any, Any]:
    """The camera on the hand, once a `look_at` like this one has been flown."""
    a, b = math.radians(look["yaw"]), math.radians(look["pitch"])
    way = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), -math.sin(b)])
    at = np.array([look["x"], look["y"], look["z"]])
    return tuple(at - look["distance"] * way), tuple(at)


def corners(place: room.Place, length: float, width: float, more: float = 0.0) -> np.ndarray:
    c, s = math.cos(math.radians(place.yaw)), math.sin(math.radians(place.yaw))
    a, b = length / 2 + more, width / 2 + more
    ends = np.array([(a, b), (a, -b), (-a, -b), (-a, b)])
    return np.asarray(place.middle + ends @ np.array([[c, s], [-s, c]]))


def test_a_place_beside_a_thing_is_as_near_as_goes_with_more_free_round_it_than_was_asked() -> None:
    """2 cm, as far as there is so much: with less many a thing met something on its way down."""
    cameras = scene(((0.5, 0.0, 0.03), (0.12, 0.05, 0.06), 0.0))
    ok, found, said = ask(cameras, (0.5, 0.05, 0.0), length_cm=12, width_cm=5, yaw=0)
    assert ok and said.startswith("level at z 0.000. Free for 12 by 5 cm, with 1 cm round it:")
    first = found[0]
    # the open hand reaches 8.5 cm to each side, and without it half of each and what is between
    assert first.middle == pytest.approx([0.5, 0.11], abs=0.006) and first.hand is True
    near = found[-1]
    assert near.middle == pytest.approx([0.5, 0.07], abs=0.005) and near.hand is False
    assert corners(near, 0.12, 0.05, 0.02)[:, 1].min() >= 0.025 - 0.002
    right = near.rooms[3]
    assert right[0] == pytest.approx(0.02, abs=0.005) and right[1] == room.HIGH
    assert right[2] == pytest.approx(0.06, abs=0.001)
    assert re.search(r"yaw 0, [12]\.\d cm to something up to z 0\.060\. No room for the open", said)
    # what is asked for with more goes as near as that
    far = ask(cameras, (0.5, 0.05, 0.0), length_cm=12, width_cm=5, yaw=0, clear_cm=3)[1][-1]
    assert far.middle == pytest.approx([0.5, 0.08], abs=0.005)
    # and where nothing is near, at the pixel itself
    far = ask(cameras, (0.35, 0.2, 0.0), length_cm=12, width_cm=5)[1][0]
    assert far.middle == pytest.approx([0.35, 0.2], abs=0.003) and far.turns is None
    assert far.hand is True
    said = ask(cameras, (0.35, 0.2, 0.0), length_cm=12, width_cm=5)[2]
    assert re.search(r"x 0\.35\d, y 0\.20\d, any yaw, 10 cm and more free all round\.", said), said


def between(gap: float) -> dict[str, Any]:
    """Two long things 6 cm high along x, so far apart, on both sides of y 0."""
    side = 0.02 + gap / 2
    return scene(*(((0.5, y, 0.03), (0.3, 0.04, 0.06), 0.0) for y in (-side, side)), eyes=[ABOVE])


def nearest(places: list[room.Place], point: Any) -> room.Place:
    """Where the open hand has room it comes before others that are nearer."""
    return min(places, key=lambda one: float(np.linalg.norm(one.middle - np.array(point[:2]))))


def test_between_two_things_it_goes_to_the_middle_where_that_is_near() -> None:
    """Only 5 mm were asked for, and 4 mm was what there was beside a wall that leaned in."""
    for gap, clear in ((0.1, 0.02), (0.09, 0.015), (0.08, 0.01)):
        said = {"length_cm": 5, "width_cm": 5, "yaw": 0, "clear_cm": 0.5}
        at = (0.5, gap / 2 - 0.01, 0.0)
        one = nearest(ask(between(gap), at, **said)[1], at)
        assert min(one.rooms[2][0], one.rooms[3][0]) >= clear - 0.004, one
        assert abs(one.middle[1]) < 0.006 and abs(one.middle[0] - 0.5) < 0.045


def test_no_place_is_given_up_for_more_room_round_another() -> None:
    """Three that are asked for between two things go there side by side, as close as it takes."""
    cameras = scene(
        *(((0.5, y, 0.03), (0.36, 0.04, 0.06), 0.0) for y in (-0.06, 0.06)),
        *(((x, 0.0, 0.03), (0.02, 0.16, 0.06), 0.0) for x in (0.4, 0.6)),
        eyes=[ABOVE],
    )
    said = {"length_cm": 4.5, "width_cm": 4.5, "yaw": 0, "clear_cm": 0.5}
    both = ask(cameras, (0.5, 0.0, 0.0), **said, many=3)[1]
    assert len(both) == 3
    (one,) = ask(cameras, (0.43, 0.0, 0.0), **said, many=1)[1]
    assert one.rooms[1][0] >= 0.014, "alone it keeps off the wall"


def test_a_place_right_at_the_pixel_stays_near_it() -> None:
    cameras = scene(((0.5, 0.0, 0.03), (0.12, 0.05, 0.06), 0.0))
    at = (0.5, 0.025 + 0.01 + 0.025 + 0.004, 0.0)  # 1.4 cm of room, and that goes
    one = nearest(ask(cameras, at, length_cm=5, width_cm=5, yaw=0)[1], at)
    assert np.linalg.norm(one.middle - np.array(at[:2])) <= 0.016


def test_three_places_do_not_touch_each_other() -> None:
    _, found, said = ask(scene(), (0.45, 0.0, 0.0), length_cm=10, width_cm=6)
    assert len(found) == 3 and len(re.findall(r"^Place \d+: x ", said, re.M)) == 3
    for i, one in enumerate(found):
        for other in found[:i]:
            assert np.linalg.norm(one.middle - other.middle) >= math.hypot(0.1, 0.06)


def test_inside_walls_the_floor_is_what_it_stands_on_and_the_walls_are_what_limits_it() -> None:
    cameras = scene(FLOOR, *WALLS, eyes=(ABOVE, SHOULDER))
    ok, found, said = ask(cameras, (0.48, 0.01, 0.006), length_cm=14, width_cm=6)
    assert ok and said.startswith("level at z 0.006.")
    for place in found:
        inside = np.abs(corners(place, 0.14, 0.06, 0.01) - np.array([0.5, 0.0]))
        assert (inside <= np.array([0.09, 0.07]) + 0.002).all(), "within the walls, all of it"
        assert all(kind == room.HIGH for _, kind, _ in place.rooms)
        across = place.rooms[2][0] + place.rooms[3][0] + 0.06
        assert across == pytest.approx(0.14, abs=0.02) or abs(place.yaw) > 5
    assert "something up to z 0.060" in said


@pytest.mark.parametrize("floor", [[FLOOR], []])
def test_what_does_not_fit_inside_is_not_sent_outside_and_the_answer_says_what_is_missing(
    floor: list[Any],
) -> None:
    # without a floor of its own the table inside the walls is as high as the table outside
    cameras, z = scene(*floor, *WALLS, eyes=(ABOVE, SHOULDER)), 0.006 * len(floor)
    ok, (best,), said = ask(cameras, (0.5, 0.0, z), length_cm=20, width_cm=5)
    assert not ok and np.abs(best.middle - [0.5, 0.0]).max() < 0.03
    ahead, behind = best.rooms[:2]
    assert ahead[0] + behind[0] == pytest.approx(0.18 - 0.2, abs=0.012), "2 cm are missing"
    assert "It has no room for 20 by 5 cm, with 1 cm round it. The best place" in said
    assert re.search(r"(ahead|behind) \d\.\d cm too little, to something up to z 0\.060", said)
    # where only the room round it is missing it goes, and the answer says so
    ok, (best,), said = ask(cameras, (0.5, 0.0, z), length_cm=17, width_cm=5)
    assert ok and "Free for 17 by 5 cm, but with less than 1 cm round it:" in said
    assert "too little" not in said and min(one[0] for one in best.rooms) >= 0


def test_where_it_does_not_go_turned_as_asked_the_answer_says_how_it_goes() -> None:
    cameras = scene(FLOOR, *WALLS, eyes=(ABOVE, SHOULDER))
    ok, found, said = ask(cameras, (0.5, 0.0, 0.006), length_cm=15, width_cm=5, yaw=90)
    assert ok and "Not with yaw 90, but turned otherwise. Free for 15 by 5 cm, with 1 cm" in said
    assert all(abs(place.yaw) <= 10 for place in found)


def test_the_top_of_another_ends_at_its_edge() -> None:
    cameras = scene(((0.5, 0.0, 0.05), (0.14, 0.12, 0.1), 20.0))
    ok, (first, *more), said = ask(cameras, (0.5, 0.0, 0.1), length_cm=9, width_cm=7)
    assert ok and not more and said.startswith("level at z 0.100.")
    assert first.middle == pytest.approx([0.5, 0.0], abs=0.012)
    assert all(kind == room.EDGE for _, kind, _ in first.rooms) and "cm to the edge" in said
    # a thing as large as that top goes on its middle, over the edge by nothing worth a word
    ok, (best,), said = ask(cameras, (0.52, 0.02, 0.1), length_cm=14, width_cm=12, yaw=20)
    assert ok and best.middle == pytest.approx([0.5, 0.0], abs=0.002)
    assert all(abs(free) <= 0.005 and kind == room.EDGE for free, kind, _ in best.rooms), said
    # and a longer one sticks out to both sides
    ok, (best,), said = ask(cameras, (0.52, 0.02, 0.1), length_cm=20, width_cm=8, yaw=20)
    assert ok and best.middle == pytest.approx([0.5, 0.0], abs=0.012)
    assert "There 20 by 8 cm, sticks out over the edge, ahead being along yaw:" in said
    ends = re.search(r"ahead (\S+) cm out over the edge, behind (\S+) cm out over the edge", said)
    assert ends is not None and [float(n) for n in ends.groups()] == pytest.approx([3, 3], abs=1.2)


def size_and_middle(said: str, start: str) -> tuple[list[float], list[float], list[float]]:
    """How large it says that the surface is, and its yaw, where its middle is, and its pixel."""
    found = re.search(
        start + r": (\d+) by (\d+) cm, its length along yaw (-?\d+), its middle at "
        r"\((\S+), (\S+)\)(?:, \[(\d+), (\d+)\])?\.",
        said,
    )
    assert found is not None, said
    some = [float(n) for n in found.groups() if n is not None]
    return some[:3], some[3:5], some[5:]


@pytest.mark.parametrize("on", [(), (((0.46, 0.05, 0.13), (0.06, 0.06, 0.06), 0.0),)])
def test_of_a_surface_whose_edges_are_all_seen_it_tells_the_size_and_the_middle(on: Any) -> None:
    """A pilot that was to put something in the middle of a table took a spot 16 cm beside that."""
    cameras = scene(((0.5, 0.0, 0.05), (0.4, 0.26, 0.1), 20.0), *on, eyes=(ABOVE, SHOULDER))
    said = ask(cameras, (0.55, 0.0, 0.1), length_cm=5, width_cm=5)[2]
    sizes, middle, _ = size_and_middle(said, r"level at z 0\.100\. All of it")
    assert sizes == pytest.approx([40, 26, 20], abs=1.5) and middle == pytest.approx(
        [0.5, 0], abs=5e-3
    )
    # not where the picture ends before it does, nor where something hides one of its ends
    assert "All of it" not in ask(scene(eyes=(ABOVE,)), (0.5, 0.0, 0.0), length_cm=5)[2]
    wall = ((0.5, 0.0, 0.15), (0.03, 0.4, 0.3), 20.0)
    halves = scene(((0.5, 0.0, 0.05), (0.4, 0.26, 0.1), 20.0), wall, eyes=(ABOVE, SHOULDER))
    assert "All of it" not in ask(halves, (0.6, 0.03, 0.1), length_cm=5)[2]


def test_the_middle_of_a_table_that_is_larger_than_what_is_near_the_pixel_is_told() -> None:
    table = ((0.55, 0.0, 0.05), (0.7, 0.9, 0.1), 0.0)
    cameras = scene(
        table, eyes=(((0.05, -0.6, 1.2), (0.55, 0.0, 0.0)), ((1.2, 0.7, 1.2), (0.55, 0, 0)))
    )
    said = ask(cameras, (0.35, 0.25, 0.1), length_cm=5, width_cm=5)[2]
    sizes, middle, _ = size_and_middle(said, "All of it")
    assert sizes == pytest.approx([90, 70, 90], abs=2) and middle == pytest.approx(
        [0.55, 0], abs=0.01
    )


def test_the_inside_of_something_has_its_middle_too() -> None:
    cameras = scene(FLOOR, *WALLS, eyes=(ABOVE, SHOULDER))
    said = ask(cameras, (0.46, 0.03, 0.006), length_cm=5, width_cm=5)[2]
    sizes, middle, _ = size_and_middle(said, r"Inside walls up to z 0\.0\d\d")
    assert sizes == pytest.approx([18, 14, 0], abs=1.1) and middle == pytest.approx(
        [0.5, 0], abs=5e-3
    )


def test_what_is_seen_out_of_reach_may_go_on_nearer_to_the_arm_and_the_answer_says_where() -> None:
    """A shelf of which the picture showed the far end alone was "not within the arm's reach", and
    the pilot took a bin for the shelf."""
    shelf = ((0.75, -0.5, 0.05), (0.7, 0.2, 0.1), 0.0)
    far = ((1.3, -0.6, 0.35), (1.08, -0.5, 0.1))
    _, found, said = ask(scene(shelf, eyes=(far,)), (1.05, -0.5, 0.1), length_cm=6, width_cm=6)
    assert not found and "Nothing of what is seen of it is within the arm's reach." in said, said
    round_ = re.search(r"It may go round \((\S+), (\S+)\), where no camera has seen the surf", said)
    assert round_ is not None and math.hypot(*map(float, round_.groups())) <= room.OUT_M + 0.01
    # and the plain words where it is seen to end before that, or where no hand gets down to it
    stand = ((1.05, -0.5, 0.05), (0.2, 0.2, 0.1), 0.0)
    all_ = (far, ((0.4, -0.5, 0.9), (0.95, -0.5, 0.0)))
    said = ask(scene(stand, eyes=all_), (1.05, -0.5, 0.1), length_cm=6, width_cm=6)[2]
    assert "Nothing of it is within the arm's reach." in said and "It may go round" not in said, (
        said
    )


def test_a_surface_as_high_beside_it_is_another_and_not_one_that_nobody_sees() -> None:
    cameras = scene(*WALLS, eyes=(ABOVE, SHOULDER))
    clouds = {name: room._cloud(camera) for name, camera in cameras.items()}
    ground = room.survey(cameras, clouds, np.array([0.5, 0.0, 0.0]), 0.16, 0.4, None)
    assert isinstance(ground, room.Ground)
    outside = ground.kind[ground.far() > 0.16]
    assert (outside == room.APART).mean() > 0.6 and not (outside == room.FREE).any()


def test_what_hangs_over_a_place_is_in_the_way_of_what_is_as_high() -> None:
    board = ((0.5, 0.0, 0.16), (0.1, 0.3, 0.02), 0.0)
    cameras = scene(board, eyes=(((-0.2, 0.3, 0.25), (0.5, 0.0, 0.0)), SHOULDER))
    under = (0.5, 0.0, 0.0)
    low = ask(cameras, under, length_cm=6, width_cm=4, height_cm=10)
    assert low[1][-1].middle == pytest.approx(under[:2], abs=0.004)
    assert low[1][-1].hand is False, "and the hand from above has no room"
    assert low[2].count("No room for the open hand.") == 1
    high = ask(cameras, under, length_cm=6, width_cm=4, height_cm=20)
    assert all(abs(place.middle[0] - 0.5) > 0.07 for place in high[1])


def test_what_no_camera_sees_is_not_offered_and_the_answer_says_where_to_look() -> None:
    tall = ((0.5, 0.0, 0.1), (0.05, 0.3, 0.2), 0.0)
    one = scene(tall, eyes=(((0.0, 0.0, 0.4), (0.5, 0.0, 0.0)),))
    _, found, said = ask(one, (0.4, 0.0, 0.0), length_cm=8, width_cm=8)
    assert found and all(place.middle[0] < 0.5 for place in found if abs(place.middle[1]) < 0.15)
    assert "no camera has seen" not in said, "it has places enough"
    # a wall hides half of the floor behind it, and the rest is too narrow
    low = scene(FLOOR, *WALLS, eyes=(((0.5, -0.5, 0.45), (0.5, 0.0, 0.0)),))
    ok, _, said = ask(low, (0.5, 0.03, 0.006), length_cm=14, width_cm=11)
    hidden = re.search(r"It may go round \((.*?), (.*?)\), where no camera has seen the surf", said)
    assert not ok and hidden is not None, said
    assert [float(n) for n in hidden.groups()] == pytest.approx([0.5, 0.0], abs=0.03)
    # with a second one on the other side it is seen, and there is a place there
    two = scene(tall, eyes=(((0.0, 0.0, 0.4), (0.5, 0.0, 0.0)), ((1.0, 0.0, 0.4), (0.5, 0.0, 0.0))))
    _, found, said = ask(two, (0.6, 0.0, 0.0), "eye1", length_cm=8, width_cm=8)
    assert found[0].middle[0] == pytest.approx(0.6, abs=0.03)


def test_places_with_room_for_the_open_hand_come_first() -> None:
    sides = [((0.5, y, 0.03), (0.3, 0.02, 0.06), 0.0) for y in (-0.06, 0.06)]
    cameras = scene(*sides, eyes=(ABOVE, SHOULDER))
    _, found, said = ask(cameras, (0.5, 0.0, 0.0), length_cm=5, width_cm=5)
    # between two walls 10 cm apart the hand goes in along them alone
    assert found[0].hand is True and abs(abs(found[0].yaw) - 90) <= 35
    _, found, said = ask(cameras, (0.5, 0.0, 0.0), length_cm=5, width_cm=5, yaw=0)
    assert found[0].hand is True and abs(found[0].middle[1]) > 0.1, "outside of them"
    assert found[-1].hand is False and abs(found[-1].middle[1]) < 0.02
    cameras = scene(FLOOR, *WALLS, eyes=(ABOVE, SHOULDER))
    _, found, said = ask(cameras, (0.5, 0.0, 0.006), length_cm=5, width_cm=5, yaw=0)
    assert found[0].hand is False and "No room for the open hand." in said


def test_the_arm_and_what_the_hand_holds_are_not_in_the_way() -> None:
    held, link = (
        ((0.5, 0.0, 0.08), (0.06, 0.04, 0.04), 0.0),
        ((0.4, 0.0, 0.3), (0.2, 0.08, 0.08), 0.0),
    )
    cameras = scene(held, link)
    own = np.array([[0.3, 0.0, 0.3], [0.5, 0.0, 0.3], [0.5, 0.0, 0.09]])
    near = (0.5, 0.06, 0.0)
    _, blocked, there = ask(cameras, near, length_cm=10, width_cm=8)
    _, free, said = ask(cameras, near, own=own, length_cm=10, width_cm=8)
    assert np.hypot(*(free[0].middle - near[:2])) < np.hypot(*(blocked[0].middle - near[:2])) - 0.01
    assert "something up to z" in there and "something" not in said


def test_the_skin_of_the_arm_is_not_in_the_way_either() -> None:
    """It is up to 13 cm off the line through the joints, on both sides here."""
    skin = ((0.4, 0.0, 0.2), (0.2, 0.26, 0.02), 0.0)
    own = np.array([[0.2, 0.0, 0.2], [0.5, 0.0, 0.2], [0.65, 0.0, 0.2]])
    given = {"length_cm": 10, "width_cm": 8, "height_cm": 30}
    _, _, there = ask(scene(skin), (0.4, 0.22, 0.0), **given)
    _, _, said = ask(scene(skin), (0.4, 0.22, 0.0), own=own, **given)
    assert "something up to z 0.210" in there and "something" not in said


def test_a_round_thing_has_no_length_and_the_yaw_is_the_hands() -> None:
    cameras = scene(FLOOR, *WALLS, eyes=(ABOVE, SHOULDER))
    ok, (first, *_), said = ask(cameras, (0.5, 0.0, 0.006), length_cm=8)
    assert ok and "Free for 8 cm round, with 1 cm round it" in said
    assert first.middle == pytest.approx([0.5, 0.0], abs=0.004)
    assert first.hand is True and abs(abs(first.yaw) - 90) <= 35, "17 cm go along the box alone"
    assert first.rooms[0][0] == pytest.approx(0.03, abs=0.01)


def test_a_pixel_on_nothing_level_stands_for_the_surface_beside_it() -> None:
    cameras = scene(((0.5, 0.0, 0.0), 0.1), ((0.5, 0.2, 0.05), (0.06, 0.06, 0.1), 0.0))
    ok, found, said = ask(cameras, (0.5, 0.08, 0.06), length_cm=3)
    assert ok and found[0].middle[1] > 0.1
    told_ = re.match(
        r"The pixel is on nothing level: this is the surface (\d+) cm beside it\. "
        r"Level at z (\S+)\.",
        said,
    )
    assert told_, said
    assert float(told_[2]) == pytest.approx(0.0, abs=0.001), (
        "the table, and not the box farther off"
    )
    assert 6 <= int(told_[1]) <= 9, "6 cm up from the table"


@pytest.mark.parametrize("at", [(0.5, 0.075, 0.06), (0.5, -0.07, 0.04), (0.595, 0.02, 0.06)])
def test_a_pixel_on_a_wall_or_a_rim_stands_for_the_floor_inside(at: Any) -> None:
    lies = ((0.53, 0.02, 0.026), (0.05, 0.05, 0.04), 0.0)  # its top is nearer, and is not the floor
    cameras = scene(FLOOR, *WALLS, lies, eyes=(ABOVE, SHOULDER))
    _, found, said = ask(cameras, at, length_cm=5, width_cm=3)
    assert said.startswith("The pixel is on a wall or a rim: this is the floor inside. ")
    assert (
        "Level at z 0.006. Inside walls up to z 0.060: 18 by 14 cm, its length along yaw 0, "
        in said
    )
    assert found and (np.abs(found[0].middle - [0.5, 0.0]) < [0.09, 0.07]).all()


def test_the_floor_inside_may_be_in_another_picture_than_the_pixel() -> None:
    """In the first flights that asked for it, 3 of 3 answers told the table round something hollow
    as the floor inside: the picture that the pixel is in shows a wall of it and no floor."""
    cameras = scene(FLOOR, *DEEP, eyes=(ASIDE, ABOVE))
    _, found, said = ask(cameras, (0.5, 0.08, 0.1), length_cm=5, width_cm=3)
    assert said.startswith(
        "The pixel is on a wall or a rim: this is the floor inside. Level at z 0.006. "
        "Inside walls up to z 0.150: 18 by 14 cm"
    ), said
    assert found and (np.abs(found[0].middle - [0.5, 0.0]) < [0.09, 0.07]).all()


def test_what_a_thing_stands_on_is_no_floor_inside_and_the_answer_says_to_look_into_it() -> None:
    _, found, said = ask(scene(FLOOR, *DEEP, eyes=[ASIDE]), (0.5, 0.08, 0.1), length_cm=5)
    assert re.match(
        r"The pixel is on the side of something: this is the surface \d+ cm beside it\. "
        r"Level at z 0\.000\.",
        said,
    ), said
    assert found and "no picture shows a floor in it" in said
    low = ((0.5, 0.0, 0.01), (0.2, 0.15, 0.02), 0.0)
    slim = ((0.5, 0.0, 0.075), (0.2, 0.04, 0.15), 0.0)
    for one, at in ((low, (0.5, 0.075, 0.01)), (slim, (0.5, 0.02, 0.1))):  # neither is open
        said = ask(scene(one, eyes=[ASIDE]), at, length_cm=5)[2]
        assert "may be open" not in said, said


def test_a_pilot_gets_the_look_into_what_may_be_open_and_then_the_floor_inside() -> None:
    fly = shown(FLOOR, *DEEP, at={"x": 0.4, "y": -0.3, "z": 0.3}, eyes=[ASIDE], hand=True)
    u, w = pixel(fly.arm.cameras["eye0"], (0.5, 0.08, 0.1))
    asked = {"camera": "eye0", "u": u, "v": w, "length_cm": 5, "width_cm": 3}
    said = fly.ok("room", **asked)
    found = re.search(r" look into it and ask again there: `look_at` (\{.*\})\.", said)
    assert found is not None, said
    look = json.loads(found[1])
    assert look["pitch"] == 90, "a wall of it may hide the floor from the side"
    fly.ok("look_at", **look)
    fly.arm.hand, fly.arm.cameras = False, scene(FLOOR, *DEEP, eyes=[ASIDE, hand_eye(look)])
    fly.ok("observe")
    assert "this is the floor inside. Level at z 0.006. Inside walls" in fly.ok("room", **asked)


def test_the_inside_of_what_is_open_to_one_side_says_to_which() -> None:
    cameras = scene(FLOOR, *WALLS[:3], eyes=(ABOVE, SHOULDER))
    said = ask(cameras, (0.5, 0.0, 0.006), length_cm=5, width_cm=3)[2]
    assert "Inside walls up to z 0.060, open towards yaw 0: 19 by 14 cm" in said
    assert "Inside" not in ask(scene(), (0.5, 0.0, 0.0), length_cm=5, width_cm=3)[2]


def test_where_nothing_goes_near_the_pixel_all_of_the_surface_is_looked_at() -> None:
    rows = [
        ((x, y, 0.03), (0.05, 0.05, 0.06), 0.0)
        for x in (0.3, 0.42, 0.54)
        for y in np.arange(-0.36, 0.4, 0.12)
    ]
    cameras = scene(*rows, eyes=(((0.45, 0.0, 1.6), (0.5, 0.0, 0.0)), SHOULDER))
    ok, found, said = ask(cameras, (0.48, 0.06, 0.0), length_cm=16, width_cm=10)
    assert ok and np.hypot(*(found[0].middle - [0.48, 0.06])) > 0.12
    assert np.hypot(*found[0].middle) <= room.OUT_M
    ok, found, said = ask(cameras, (0.48, 0.06, 0.0), length_cm=60, width_cm=60)
    assert not ok and "It has no room for 60 by 60 cm" in said


def test_as_many_places_as_are_needed_go_there_together_side_by_side() -> None:
    cameras = scene(FLOOR, *WALLS, eyes=(ABOVE, SHOULDER))
    _, three, _ = ask(cameras, (0.5, 0.0, 0.006), length_cm=7, width_cm=4)
    _, found, said = ask(
        cameras, (0.5, 0.0, 0.006), length_cm=7, width_cm=3.6, many=8, clear_cm=0.5
    )
    assert len(three) <= 3 and len(found) == 6, "two by three"
    assert len({one.yaw for one in found}) == 1 and said.count("Place ") == 6
    a = math.radians(found[0].yaw)
    turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    for i, one in enumerate(found):
        inside = np.abs(corners(one, 0.07, 0.036) - np.array([0.5, 0.0]))
        assert (inside <= np.array([0.09, 0.07]) + 0.002).all()
        for other in found[:i]:
            off = np.abs((one.middle - other.middle) @ turn)
            assert off[0] >= 0.07 or off[1] >= 0.036, "no two of them touch"


# ── what hangs over a place ──────────────────────────────────────────────────────────────────

LOW_EYE = ((-0.1, 0.1, 0.3), (0.6, 0.1, 0.12))
"""A camera that sees under a board from the front, and what is 45 cm over the table no more."""
FAR_EYE = ((-0.4, 0.1, 0.45), (0.65, 0.1, 0.3))
"""One that sees all that the arm needs over a place."""
SIDE_EYE = ((0.62, -0.9, 0.5), (0.62, 0.1, 0.05))
"""And one that sees the table under a board from the side."""


def board(z: float, *, posts: float = 0.0) -> list[Any]:
    """A board whose lower side is at z, 25 cm wide and 50 cm long, on two posts so high."""
    legs = [((0.54, y, posts / 2), (0.02, 0.02, posts), 0.0) for y in (-0.14, 0.34) if posts]
    return [((0.65, 0.1, z + 0.01), (0.25, 0.5, 0.02), 0.0), *legs]


def under(*things: Any, eyes: Any = (LOW_EYE,), high: float = 15.0) -> list[room.Place]:
    """The places on the table round (0.62, 0.1), by the last of these cameras, with what one look
    says is over them."""
    seen, name = hands.look(*things, eyes=eyes), f"eye{len(eyes) - 1}"
    column, row = pixel(seen.cameras[name], (0.62, 0.1, 0.0))
    p = room.Params(camera=name, u=column, v=row, length_cm=10, width_cm=6, height_cm=high)
    thing = room.meant(nothing_known(), p, np.array([0.62, 0.1, 0.0]))
    assert isinstance(thing, room.Thing)
    hand = partial(room.Hand, [seen], thing.ways, (0.0, 90.0, 0.0))
    found = room.find(seen.cameras, name, column, row, p, thing, hand=hand)
    assert isinstance(found, room.Found) and found.goes
    said = room.words(p, thing, found)
    assert all(f". {one.over}" in said for one in found.places if one.over), said
    return found.places


def test_what_hangs_over_a_place_is_told_with_a_hand_that_gets_in_under_it() -> None:
    """What is higher than the thing leaves room for that, and none for the wrist and the arm behind
    a hand that points straight down."""
    roof = board(0.34)
    first = under(*roof)[0]
    assert first.middle == pytest.approx([0.62, 0.1], abs=0.01)
    told = re.fullmatch(
        r"Something hangs over it from z 0\.34 on, and it is open towards yaw -1[67]\d: the hand "
        r"goes in level\. Straight down, the tool point at z 0\.13, the "
        r"hand has no room: its ([a-z ]+) would stand in what is at \((\S+), (\S+), (\S+)\)\. "
        r"Gripped at pitch (\d+) and set down at yaw (-?\d+) it gets in\.",
        first.over,
    )
    assert told is not None, first.over
    at = (*first.middle, 0.13)
    assert hands.room(float(first.yaw), 90, at, roof[0]) < -0.004, "it is as the answer says"
    leans = hands.room(float(told[6]), float(told[5]), at, roof[0], hands.TABLE)
    assert float(told[5]) < 90 and leans > -0.005


def test_a_hand_that_nothing_touches_goes_before_one_that_may_just_get_in() -> None:
    """Under this board one that leans less would stand in it by 2 mm, by the true shapes. That is
    less than the looks tell for sure, so such a hand is named only where no other goes."""
    roof = board(0.245)
    first = under(*roof, eyes=(FAR_EYE,))[0]
    told = re.search(r"Gripped at pitch (\d+) and set down at yaw (-?\d+) it gets in\.", first.over)
    assert told is not None, first.over
    at = (*first.middle, 0.13)
    assert hands.room(float(told[2]), float(told[1]), at, roof[0]) > 0.01
    assert hands.room(float(told[2]), float(told[1]) + 15, at, roof[0]) < 0


def test_a_hand_that_leans_stays_off_what_stands_low_beside_the_place_as_well() -> None:
    """Lower than the thing goes, that is in the way of no hand that points straight down."""
    roof, low = board(0.245), ((0.49, 0.1, 0.065), (0.06, 0.4, 0.13), 0.0)
    first = under(*roof, low, eyes=(FAR_EYE, SIDE_EYE))[0]
    told = re.search(r"Gripped at pitch (\d+) and set down at yaw (-?\d+) it gets in\.", first.over)
    assert told is not None, first.over
    way = float(told[2]), float(told[1]), (*first.middle, 0.13)
    assert min(hands.room(*way, roof[0]), hands.room(*way, low)) > 0.01


def test_a_board_that_hangs_high_enough_leaves_room_and_a_bare_table_says_nothing() -> None:
    first = under(*board(0.6), eyes=(FAR_EYE,))[0]
    assert first.over == (
        "Something hangs over it from z 0.60 on. Straight down, the tool point at z 0.13, the hand "
        "has room under that."
    )
    low = ((0.62, -0.1, 0.05), (0.1, 0.1, 0.1), 0.0)
    for things in ((), (low,)):
        assert [one.over for one in under(*things, eyes=(FAR_EYE,))] == [""] * 3


def test_where_no_picture_goes_up_so_far_the_answer_says_from_which_height_on() -> None:
    """A board over a place that no look had shown met the arm over and over in a practice flight
    in Isaac Sim, and `room` had said nothing of it."""
    first = under(*board(0.8, posts=0.8))[0]
    told = re.fullmatch(r"No look shows what is over z (\S+) there\.", first.over)
    assert told is not None and 0.2 < float(told[1]) < 0.45, first.over
    known = over.Over([hands.look(*board(0.8, posts=0.8), eyes=[LOW_EYE])]).known
    up = np.array([[*first.middle, float(told[1]) + by] for by in (-0.02, 0.02)])
    assert list(known(up)) == [True, False]


# ── the verb ─────────────────────────────────────────────────────────────────────────────────


def test_a_pilot_asks_for_room_and_nothing_moves() -> None:
    fly = Pilot()
    assert "There is no picture yet: observe first." in fly.no(
        "room", camera="top", u=1, v=1, length_cm=5
    )
    fly.ok("observe")
    before, at = fly.arm.t, pixel(fly.arm.cameras["top"], (0.45, 0.02, 0.0))
    said = fly.ok("room", camera="top", u=at[0], v=at[1], length_cm=6, width_cm=4)
    assert said.startswith(f"[{at[0]}, {at[1]}]: level at z 0.000. Free for 6 by 4 cm")
    place = re.search(r"^Place 1: x (\S+), y (\S+), (?:any )?yaw", said, re.M)
    assert place is not None, said
    assert [float(n) for n in place.groups()[:2]] == pytest.approx([0.45, 0.02], abs=0.05)
    assert said.endswith("60.0 of 60 s left.") and fly.arm.t == before and not fly.arm.sent
    assert "yaw 30, " in fly.ok(
        "room", camera="top", u=at[0], v=at[1], length_cm=6, width_cm=4, yaw=30
    )


def test_a_pilot_gets_the_look_at_what_is_over_a_place_and_then_the_hand_that_gets_in() -> None:
    """And no place before that: told both, a pilot went to one. But only once: where that look does
    not show it either, the places are named with that said."""
    fly = shown(*board(0.42), at={"x": 0.4, "y": -0.2, "z": 0.3}, eyes=[LOW_EYE], hand=True)
    u, w = pixel(fly.arm.cameras["eye0"], (0.62, 0.1, 0.0))
    asked = {"camera": "eye0", "u": u, "v": w, "length_cm": 10, "width_cm": 6}
    said = fly.no("room", **asked)
    assert "there is room for 10 by 6 cm, " in said and "\nPlace " not in said, said
    found = re.search(r"But no look shows what is over z (\S+) there, .* `robot_run_verbs` ", said)
    assert found is not None and 0.2 < float(found[1]) < 0.42, said
    steps = json.JSONDecoder().raw_decode(said[found.end() :])[0]["steps"]
    assert [one["verb"] for one in steps] == ["look_at", "observe", "room"]
    look, again = steps[0]["params"], steps[2]["params"]
    assert again == asked
    fly.ok("look_at", **look)
    eyes = fly.arm.cameras
    fly.arm.cameras = scene(*board(0.42), eyes=[LOW_EYE, hand_eye(look)])
    fly.ok("observe")
    line = next(one for one in fly.ok("room", **again).splitlines() if one.startswith("Place "))
    assert re.search(r"Something hangs over it from z 0\.4\d on, .* it gets in\.", line), line
    fly.arm.cameras = eyes
    fly.ok("move_tool", x=0.4, y=-0.2, z=0.3, yaw=0, pitch=90)
    fly.ok("observe")
    v._MEMORIES[fly.arm.move_lock].looks = ()
    said = fly.ok("room", **asked)
    assert "No look shows what is over z 0." in said, said
    assert re.search(r"\n`look_at` \{.*\} shows what is over place \d+\. Then ask again\.", said)


@pytest.mark.parametrize("holds", [True, False])
def test_what_the_hand_itself_holds_does_not_hang_over_a_place(holds: bool) -> None:
    """It goes away with the hand. The same thing on something else stays where it is."""
    high = 0.0 if holds else 0.25
    fly = shown(
        ((0.5, 0.1, high + 0.06), (0.05, 0.05, 0.12), 0.0),
        at={"x": 0.5, "y": 0.1, "z": high + 0.1},
        eyes=[FAR_EYE],
        thing_mm=50 if holds else 0,
    )
    if holds:
        fly.ok("gripper", action="close")
        fly.ok("move_tool", z=0.35)
        fly.arm.cameras = scene(((0.5, 0.1, 0.31), (0.05, 0.05, 0.12), 0.0), eyes=[FAR_EYE])
        fly.ok("observe")
    u, w = pixel(fly.arm.cameras["eye0"], (0.5, 0.1, 0.0))
    said = fly.ok("room", camera="eye0", u=u, v=w, length_cm=9, width_cm=9, height_cm=12)
    assert ("in what is at (0.4" in said) == (not holds), said
    assert ("the hand has no room" in said) == (not holds), said


def test_room_says_what_it_cannot_answer() -> None:
    fly = Pilot()
    fly.ok("observe")
    assert "There is no camera 'left'" in fly.no("room", camera="left", u=1, v=1, length_cm=5)
    assert "outside the picture" in fly.no("room", camera="top", u=400, v=1, length_cm=5)
    top = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    said = fly.ok("room", camera="top", u=top[0], v=top[1], length_cm=12, width_cm=8)
    assert "level at z 0.050. All of it: " in said and "[159, 90]. There 12 by 8 cm, sticks" in said
    assert "Name length_cm and width_cm, or `measure` first what is to go there." in fly.no(
        "room", camera="top", u=top[0], v=top[1]
    )
    fly.ok("wait", seconds=1)
    at = pixel(fly.arm.cameras["top"], (0.45, 0.02, 0.0))
    said = fly.ok("room", camera="top", u=at[0], v=at[1], length_cm=5, width_cm=5)
    assert said.startswith("The picture is 1.0 s old: what moved since is no longer there.")


def test_where_it_may_go_unseen_the_answer_has_the_call_that_looks_there() -> None:
    fly = Pilot()
    fly.arm.cameras = scene(FLOOR, *WALLS, eyes=(((0.5, -0.5, 0.45), (0.5, 0.0, 0.0)),))
    fly.ok("observe")
    u, w = pixel(fly.arm.cameras["eye0"], (0.5, 0.03, 0.006))
    said = fly.no("room", camera="eye0", u=u, v=w, length_cm=14, width_cm=11)
    call = re.search(r"Look there from above, and ask again: `look_at` (\{.*?\})\.", said)
    assert call is not None, said
    view = json.loads(call[1])
    assert view["pitch"] == 90 and [view["x"], view["y"]] == pytest.approx([0.5, 0.0], abs=0.03)


def test_the_size_is_that_of_what_was_measured_and_the_answer_says_by_which_grips_it_goes() -> None:
    fly = Pilot()
    fly.ok("observe")
    first = told(fly)
    grips = [int(n) for n in re.findall(r"^Grip (\d+), ", first, re.M)]
    u, w = pixel(fly.arm.cameras["top"], (0.45, -0.02, 0.0))
    said = fly.ok("room", camera="top", u=u, v=w)
    size = re.search(r"Free for what is at \((\S+), (\S+)\), (\S+) by (\S+) cm and 5 high", said)
    assert size is not None, said
    assert [float(n) for n in size.groups()[:2]] == pytest.approx([0.5, 0.1], abs=0.01)
    by = re.search(r"^Place 1: .*, for grip (\d+(?: or \d+)*)\.$", said, re.M)
    assert by is not None and {int(n) for n in by[1].split(" or ")} <= set(grips)
    # and on top of itself it is not put, so there the size has to be told
    u, w = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    assert "Name length_cm and width_cm" in fly.no("room", camera="top", u=u, v=w)


def test_the_size_of_what_the_hand_holds_goes_before_what_was_measured_last() -> None:
    held = SimpleNamespace(
        middle=np.array([0.5, -0.1]), yaw=0.0, length=0.12, width=0.05, round_=False
    )
    held.end = held.opens = None
    held.low = held.stands = 0.0
    held.top, held.points = 0.07, box([0.5, -0.1, 0.0], (0.12, 0.05, 0.07))
    other = SimpleNamespace(**vars(held) | {"middle": np.array([0.3, 0.2]), "length": 0.3})
    other.points = held.points + np.array([-0.2, 0.3, 0.0])
    of = nothing_known()
    for thing in (held, other):
        placed.remember(of, thing, 1.0)
    p = room.Params(camera="eye", u=1, v=1)
    far = np.array([0.6, 0.3, 0.0])
    last = room.meant(of, p, far)
    assert isinstance(last, room.Thing) and last.shape.length == 0.3 and not last.ways
    assert last.said == "what is at (0.300, 0.200), 30 by 5 cm and 7 high"
    of.closed = np.array([0.5, -0.1, 0.05]), v.rotation_of(0.0, 90.0, 0.0), 2.0
    its = room.meant(of, p, far)
    assert isinstance(its, room.Thing) and its.shape.length == 0.12 and list(its.ways) == [0]
    assert its.said == "what the hand holds, 12 by 5 cm and 7 high" and its.high == pytest.approx(
        0.07
    )
    named = room.meant(of, room.Params(camera="eye", u=1, v=1, length_cm=20), far)
    assert isinstance(named, room.Thing) and named.shape == room.Shape(0.2, None)
    assert named.said == "20 cm round" and not named.ways
    # a size that was measured stands for the thing that has it, whichever side is named first
    same = room.meant(of, room.Params(camera="eye", u=1, v=1, length_cm=5.3, width_cm=12), far)
    assert isinstance(same, room.Thing) and list(same.ways) == [0]
    assert same.said == "what the hand holds, 5.3 by 12 cm and 7 high"
    assert room.meant(of, room.Params(camera="eye", u=1, v=1, grip=4), far) == (
        "there is no grip 4: `measure` names them"
    )
    # what the hand holds and nobody measured is not taken for what was measured last
    of.closed = np.array([0.1, 0.4, 0.05]), v.rotation_of(0.0, 90.0, 0.0), 2.0
    assert room.meant(of, p, far) == (
        "what the hand holds was not measured before: name length_cm and width_cm"
    )
