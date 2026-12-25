"""`room` against scenes whose sizes are known: where a thing of a size goes beside others, inside
walls, on top of another and under a board, as one or two cameras see them."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import room
from tests.test_robolab_measure import SHOULDER, scene
from tests.test_robolab_verbs import Pilot, _loops_closed, pixel

__all__ = ["_loops_closed"]

ABOVE = ((0.45, -0.02, 0.7), (0.5, 0.0, 0.0))
"""A camera nearly straight over the middle, which sees into hollows."""
WALLS = [((0.5, y, 0.03), (0.2, 0.01, 0.06), 0.0) for y in (-0.075, 0.075)]
WALLS += [((x, 0.0, 0.03), (0.01, 0.14, 0.06), 0.0) for x in (0.405, 0.595)]
FLOOR = ((0.5, 0.0, 0.003), (0.2, 0.16, 0.006), 0.0)
"""A low box without a lid: inside its walls the floor is 18 by 14 cm, 6 mm over the table."""


def ask(
    cameras: dict[str, Camera], point: Any, eye: str = "eye0", own: Any = None, **given: float
) -> tuple[bool, list[room.Place], str]:
    """What `room` finds from the pixel that shows a point, and what it says."""
    column, row = pixel(cameras[eye], point)
    p = room.Params(camera=eye, u=column, v=row, **given)  # type: ignore[arg-type]
    found = room.find(cameras, eye, column, row, p, own)
    if isinstance(found, str):
        return False, [], room.words(p, found)
    return found.goes, found.places, room.words(p, found)


def corners(place: room.Place, length: float, width: float, more: float = 0.0) -> np.ndarray:
    c, s = math.cos(math.radians(place.yaw)), math.sin(math.radians(place.yaw))
    a, b = length / 2 + more, width / 2 + more
    ends = np.array([(a, b), (a, -b), (-a, -b), (-a, b)])
    return np.asarray(place.middle + ends @ np.array([[c, s], [-s, c]]))


def test_a_place_beside_a_thing_is_clear_of_it_by_what_was_asked_and_as_near_as_that_goes() -> None:
    cameras = scene(((0.5, 0.0, 0.03), (0.12, 0.05, 0.06), 0.0))
    ok, found, said = ask(cameras, (0.5, 0.05, 0.0), length_cm=12, width_cm=5, yaw=0)
    assert ok and said.startswith("level at z 0.000. Free for 12 by 5 cm with 1 cm round it")
    first = found[0]
    # the open hand reaches 8.5 cm to each side, and without it half of each and what is between
    assert first.middle == pytest.approx([0.5, 0.11], abs=0.006) and first.hand is True
    near = found[-1]
    assert near.middle == pytest.approx([0.5, 0.06], abs=0.005) and near.hand is False
    assert corners(near, 0.12, 0.05, 0.01)[:, 1].min() >= 0.025 - 0.002
    right = near.rooms[3]
    assert right[0] == pytest.approx(0.01, abs=0.005) and right[1] == room.HIGH
    assert right[2] == pytest.approx(0.06, abs=0.001)
    assert re.search(r"right [01]\.\d cm to something up to z 0\.060\. No room for the open", said)
    # and where nothing is near, at the pixel itself
    far = ask(cameras, (0.35, 0.2, 0.0), length_cm=12, width_cm=5)[1][0]
    assert far.middle == pytest.approx([0.35, 0.2], abs=0.003) and far.turns is None
    assert far.hand is True


def test_three_places_do_not_touch_each_other() -> None:
    _, found, said = ask(scene(), (0.45, 0.0, 0.0), length_cm=10, width_cm=6)
    assert len(found) == 3 and re.findall(r"^(\d)\. x ", said, re.M) == ["1", "2", "3"]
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
    assert re.search(r"Nowhere within 30 cm of it is there room for 20 by 5 cm", said)
    assert re.search(r"(ahead|behind) \d\.\d cm too little, to something up to z 0\.060", said)
    # it says so too where only the room round it is missing
    ok, (best,), said = ask(cameras, (0.5, 0.0, z), length_cm=17, width_cm=5)
    assert not ok and "too little" not in said and min(one[0] for one in best.rooms) >= 0


def test_the_top_of_another_ends_at_its_edge() -> None:
    cameras = scene(((0.5, 0.0, 0.05), (0.14, 0.12, 0.1), 20.0))
    ok, (first, *more), said = ask(cameras, (0.5, 0.0, 0.1), length_cm=9, width_cm=7)
    assert ok and not more and said.startswith("level at z 0.100.")
    assert first.middle == pytest.approx([0.5, 0.0], abs=0.012)
    assert all(kind == room.EDGE for _, kind, _ in first.rooms) and "cm to the edge" in said
    # a thing as large as that top goes on its middle, over the edge by nothing worth a word
    ok, (best,), said = ask(cameras, (0.52, 0.02, 0.1), length_cm=14, width_cm=12, yaw=20)
    assert not ok and best.middle == pytest.approx([0.5, 0.0], abs=0.002)
    assert all(abs(free) <= 0.005 and kind == room.EDGE for free, kind, _ in best.rooms), said


def test_a_surface_as_high_beside_it_is_another_and_not_one_that_nobody_sees() -> None:
    cameras = scene(*WALLS, eyes=(ABOVE, SHOULDER))
    column, row = pixel(cameras["eye0"], (0.5, 0.0, 0.0))
    ground = room.survey(cameras, "eye0", column, row, 0.16, 0.4, None)
    assert isinstance(ground, room.Ground)
    outside = ground.kind[ground.far() > 0.16]
    assert (outside == room.APART).mean() > 0.6 and not (outside == room.FREE).any()
    assert room.unseen(ground)[0] < 0.004


def test_what_hangs_over_a_place_is_in_the_way_of_what_is_as_high() -> None:
    board = ((0.5, 0.0, 0.16), (0.1, 0.3, 0.02), 0.0)
    cameras = scene(board, eyes=(((-0.2, 0.3, 0.25), (0.5, 0.0, 0.0)), SHOULDER))
    under = (0.5, 0.0, 0.0)
    low = ask(cameras, under, length_cm=6, width_cm=4, height_cm=10)
    assert low[1][-1].middle == pytest.approx(under[:2], abs=0.004)
    assert low[1][-1].hand is False, "and the hand from above has no room"
    assert low[2].count("No room for the open hand across it.") == 1
    high = ask(cameras, under, length_cm=6, width_cm=4, height_cm=20)
    assert all(abs(place.middle[0] - 0.5) > 0.07 for place in high[1])


def test_what_no_camera_sees_is_not_offered_and_the_answer_says_how_much_that_is() -> None:
    tall = ((0.5, 0.0, 0.1), (0.05, 0.3, 0.2), 0.0)
    one = scene(tall, eyes=(((0.0, 0.0, 0.4), (0.5, 0.0, 0.0)),))
    _, found, said = ask(one, (0.4, 0.0, 0.0), length_cm=8, width_cm=8)
    assert found and all(place.middle[0] < 0.5 for place in found if abs(place.middle[1]) < 0.15)
    hidden = re.search(
        r"No camera sees (\d+) cm2 beside that, most of it round \((.*?), (.*?)\)", said
    )
    assert hidden is not None and int(hidden[1]) > 200 and float(hidden[2]) > 0.55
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
    assert found[0].hand is False and "No room for the open hand across it." in said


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
    assert ok and "Free for 8 cm round with 1 cm round it" in said
    assert first.middle == pytest.approx([0.5, 0.0], abs=0.004)
    assert first.hand is True and abs(abs(first.yaw) - 90) <= 35, "17 cm go along the box alone"
    assert first.rooms[0][0] == pytest.approx(0.03, abs=0.01)


def test_a_surface_that_is_not_level_is_none_and_the_nearest_that_is_gets_named() -> None:
    cameras = scene(((0.5, 0.0, 0.0), 0.1), ((0.5, 0.2, 0.05), (0.06, 0.06, 0.1), 0.0))
    ok, found, said = ask(cameras, (0.5, 0.08, 0.06), length_cm=3)
    assert not ok and not found
    told = re.fullmatch(
        r"the surface there is not level, but (\d+) cm from it one is, "
        r"at \[(\d+), (\d+)\] of eye0, z (\S+)\.",
        said,
    )
    assert told, said
    assert float(told[4]) == pytest.approx(0.0, abs=0.001), "the table, and not the box farther off"
    assert 6 <= int(told[1]) <= 9, "6 cm up from the table"
    p = room.Params(camera="eye0", u=int(told[2]), v=int(told[3]), length_cm=3)
    there = room.find(cameras, "eye0", int(told[2]), int(told[3]), p)
    assert not isinstance(there, str) and there.goes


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
    place = re.search(r"^1\. x (\S+), y (\S+), yaw (-?\d+)", said, re.M)
    assert place is not None, said
    assert [float(n) for n in place.groups()[:2]] == pytest.approx([0.45, 0.02], abs=0.05)
    assert said.endswith("60.0 of 60 s left.") and fly.arm.t == before and not fly.arm.sent
    assert "yaw 30." in fly.ok(
        "room", camera="top", u=at[0], v=at[1], length_cm=6, width_cm=4, yaw=30
    )


def test_room_says_what_it_cannot_answer() -> None:
    fly = Pilot()
    fly.ok("observe")
    assert "There is no camera 'left'" in fly.no("room", camera="left", u=1, v=1, length_cm=5)
    assert "outside the picture" in fly.no("room", camera="top", u=400, v=1, length_cm=5)
    top = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    said = fly.no("room", camera="top", u=top[0], v=top[1], length_cm=12, width_cm=8)
    assert "level at z 0.050. Nowhere within 30 cm" in said and "too little, to the edge" in said
    fly.ok("wait", seconds=1)
    at = pixel(fly.arm.cameras["top"], (0.45, 0.02, 0.0))
    said = fly.ok("room", camera="top", u=at[0], v=at[1], length_cm=5, width_cm=5)
    assert said.startswith("The picture is 1.0 s old: what moved since is no longer there.")
