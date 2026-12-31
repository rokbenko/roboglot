"""`travel` and the space it goes through: what the map keeps and what it leaves out, and ways past
things whose places are known, gone by the stand-in arm of `test_robolab_verbs.py`."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.wirecodec import State
from roboglot_robolab.movements import space, travel
from roboglot_robolab.transport import Seen
from tests.test_robolab_measure import Box, scene
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, floor, point_in, slides

__all__ = ["_loops_closed"]

NEAR, FAR = ((-0.3, 0.9, 0.9), (0.45, 0.0, 0.25)), ((1.2, -0.9, 0.9), (0.45, 0.0, 0.25))
"""Two cameras that see all the space over the table, from two sides of what stands on it."""
TALL: Box = (0.5, 0.0, 0.15), (0.08, 0.08, 0.30), 0.0
"""It stands between the two sides of the table, higher than the fingertips are."""
LEFT = {"x": 0.5, "y": 0.25, "z": 0.12}
RIGHT = {"x": 0.5, "y": -0.25, "z": 0.12}


def pilot(*things: Any, eyes: Sequence[Any] = (NEAR, FAR), **options: Any) -> Pilot:
    """One whose cameras show these things on a table, and who has not looked yet."""
    fly = Pilot(SolvedArm("joint", **options))
    fly.arm.cameras = scene(*things, eyes=eyes)
    fly.stood = []  # type: ignore[attr-defined]

    async def beside() -> None:
        fly.stood.append((fly.arm.tool.copy(), fly.arm.closure))  # type: ignore[attr-defined]

    fly.arm.beside = beside
    return fly


def at(fly: Pilot, **pose: float) -> Pilot:
    """The same with the hand brought there by a plain move, and a look from there."""
    fly.ok("move_tool", z=0.4)
    fly.ok("move_tool", **{**pose, "z": 0.4})
    fly.ok("move_tool", **pose)
    fly.ok("observe")
    fly.stood.clear()  # type: ignore[attr-defined]
    return fly


def points(fly: Pilot) -> np.ndarray:
    """Where the tool point was in every step since the last look."""
    stood = fly.stood  # type: ignore[attr-defined]
    return np.array([g.point_ahead(tool, g.pad_forward(closure)) for tool, closure in stood])


def gaps(fly: Pilot, box: Box) -> np.ndarray:
    """How far the skin of the hand was from a box in every step since the last look."""
    middle, size, yaw = box
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    out = []
    for tool, closure in fly.stood:  # type: ignore[attr-defined]
        hand, turn = space.Hand.of(closure), g.matrix(tool[3:])
        point = tool[:3] + g.pad_forward(closure) * turn[:, 0]
        off = hand.stands(point[None], turn[None])[0] - np.array(middle)
        off = np.column_stack((off[:, :2] @ np.array([[c, -s], [s, c]]), off[:, 2]))
        beyond = np.maximum(np.abs(off) - np.array(size) / 2, 0.0)
        out.append(float((np.linalg.norm(beyond, axis=1) - hand.radii).min()))
    return np.array(out)


# ── the map ──────────────────────────────────────────────────────────────────────────────────


def looked(*things: Any, tool: Any, eyes: Sequence[Any] = (NEAR, FAR)) -> Seen:
    q = kinematics.inverse(tool, kinematics.START_RAD)
    assert isinstance(q, kinematics.Solved)
    return Seen(State(0.0, 0, np.array(tool), q.q, 0.0), scene(*things, eyes=eyes))


def test_a_bar_between_the_open_fingers_stays_in_the_map_and_the_hand_round_it_does_not() -> None:
    bar: Box = (0.5, 0.0, 0.1), (0.02, 0.02, 0.2), 0.0
    tool = g.base_for_point(np.array([0.5, 0.0, 0.12]), verbs.rotation_of(0, 0, 0), 0.13)
    look = looked(tool=tool)
    arm = space.body_of(look.state.q, tool, 0.0, None)
    look = looked(bar, *((tuple(at), r) for *at, r in arm.tolist()), tool=tool)
    room = space.Space.seen([look], arm)
    off = np.abs(room.points - [0.5, 0.0, 0.1]) - [0.01, 0.01, 0.1]
    on_it = (off < 0.004).all(axis=1) & (room.points[:, 2] > 0.01)
    assert (np.abs(room.points[on_it][:, 2] - 0.12) < 0.02).sum() >= 3, "between the fingers"
    beside = ~on_it & (room.points[:, 2] > 0.01)
    assert not beside.any(), room.points[beside]
    # the air beside it is known to be free, and what is behind the hand from both cameras is not
    assert room.known(np.array([[0.3, 0.2, 0.3], [0.5, 0.0, 0.05]])).tolist() == [True, False]


def test_what_a_newer_look_sees_through_is_gone_and_what_it_cannot_see_stays() -> None:
    tool = g.base_for_point(np.array([0.4, 0.0, 0.6]), g.DOWN, 0.13)
    box: Box = (0.5, 0.2, 0.05), (0.06, 0.06, 0.1), 0.0
    older, newer = looked(box, tool=tool, eyes=(FAR,)), looked(tool=tool, eyes=(NEAR,))
    arm = space.body_of(older.state.q, tool, 0.0, None)

    def high(*looks: Seen) -> int:
        points = space.Space.seen(looks, arm).points
        near = np.linalg.norm(points[:, :2] - [0.5, 0.2], axis=1) < 0.05
        return int((near & (points[:, 2] > 0.03)).sum())

    assert high(older) > 20 and high(newer, older) == 0
    # something before the lens hides the place where it stood
    hides: Box = (0.1, 0.55, 0.475), (0.2, 0.2, 0.2), 0.0
    assert high(looked(hides, tool=tool, eyes=(NEAR,)), older) > 20


# ── ways ─────────────────────────────────────────────────────────────────────────────────────


def test_it_goes_past_what_stands_in_the_way_and_says_how_near_it_came() -> None:
    fly = at(pilot(TALL), **RIGHT)
    said = fly.ok("travel", **LEFT)
    assert fly.arm.point == pytest.approx(list(LEFT.values()), abs=0.01)
    near = re.search(
        r"^Reached, took \d\.\d s\. (\d+) cm by way of \(.*\)\. Nearest the [a-z ]+ came within "
        r"(\d+\.\d) cm of \((-?\d\.\d{3}), (-?\d\.\d{3}), (-?\d\.\d{3})\)\.",
        said,
    )
    assert near is not None, said
    assert 50 < float(near[1]) < 110 and gaps(fly, TALL).min() > 0.02
    assert 100 * gaps(fly, TALL).min() == pytest.approx(float(near[2]), abs=1.0)
    # a plain straight move would have hit it
    plain = at(pilot(TALL), **RIGHT)
    plain.ok("move_tool", **LEFT, anyway=True)
    assert gaps(plain, TALL).min() < 0


def test_with_nothing_near_it_goes_straight_and_keeps_what_was_left_out() -> None:
    fly = at(pilot(), x=0.45, y=-0.2, z=0.3, yaw=30)
    said = fly.ok("travel", y=0.2)
    assert said.startswith("Reached, took ") and " 40 cm straight. " in said, said
    assert "pitch 90, yaw 30" in said
    assert fly.arm.point == pytest.approx([0.45, 0.2, 0.3], abs=0.01)
    assert np.abs(points(fly)[:, [0, 2]] - [0.45, 0.3]).max() < 0.02


def test_fingers_that_were_pressed_shut_open_on_the_way_and_the_hand_gets_there_all_the_same() -> (
    None
):
    fly = at(pilot(), x=0.45, y=-0.2, z=0.3)
    fly.arm.closure = 0.98  # as after a plain move that ran into something
    fly.ok("observe")
    assert fly.ok("travel", x=0.45, y=0.2, z=0.2).startswith("Reached, took ")
    assert fly.arm.closure == 0.0
    assert fly.arm.point == pytest.approx([0.45, 0.2, 0.2], abs=0.005)


def test_it_leaves_a_bar_between_its_fingers_back_along_them() -> None:
    bar: Box = (0.6, 0.0, 0.3), (0.02, 0.02, 0.6), 0.0
    fly = pilot(bar)
    fly.ok("move_tool", x=0.45, y=0.0, z=0.4, pitch=20)
    fly.ok("move_tool", x=0.6)
    fly.ok("observe")
    fly.stood.clear()  # type: ignore[attr-defined]
    fly.ok("travel", x=0.5, y=0.3)
    assert gaps(fly, bar).min() > 0.01
    aside = np.flatnonzero(np.abs(points(fly)[:, 1]) > 0.03)[0]
    assert points(fly)[aside, 0] < 0.6 - 0.02, "back first, then to the side"


def test_it_ends_close_over_a_thing_that_it_may_not_come_so_near_to_on_the_way() -> None:
    box: Box = (0.5, 0.2, 0.05), (0.06, 0.06, 0.10), 0.0
    fly = at(pilot(box), x=0.5, y=-0.1, z=0.1)
    # the fingertips end 1 cm over it, and 3 cm is what it keeps off otherwise
    fly.ok("travel", x=0.5, y=0.2, z=0.13)
    assert fly.arm.point == pytest.approx([0.5, 0.2, 0.13], abs=0.01)
    assert gaps(fly, box).min() > 0.0


def test_it_comes_round_a_thing_straight_along_its_fingers() -> None:
    box: Box = (0.5, 0.2, 0.05), (0.05, 0.05, 0.10), 0.0
    fly = at(pilot(box), x=0.5, y=-0.1, z=0.1)
    fly.ok("travel", x=0.5, y=0.2, z=0.08)
    near = gaps(fly, box) < 0.025
    assert near.sum() > 3 and gaps(fly, box).min() > 0.0
    assert np.abs(points(fly)[near][:, :2] - [0.5, 0.2]).max() < 0.01


def test_into_what_no_look_has_seen_it_goes_straight_along_its_fingers() -> None:
    wall: Box = (0.45, 0.0, 0.2), (0.6, 0.02, 0.4), 0.0
    fly = at(pilot(wall, eyes=(NEAR,)), x=0.45, y=0.25, z=0.3)
    fly.ok("travel", x=0.45, y=-0.2, z=0.12)
    low = points(fly)[:, 2] < 0.2
    assert low.sum() > 3
    assert np.abs(points(fly)[low][:, :2] - [0.45, -0.2]).max() < 0.01


def test_it_turns_the_hand_only_where_it_is_clear_of_what_stands_beside_it_at_the_ends() -> None:
    bar: Box = (0.6, 0.0, 0.3), (0.02, 0.02, 0.6), 0.0
    box: Box = (0.45, -0.3, 0.04), (0.04, 0.04, 0.08), 0.0
    fly = pilot(bar, box)
    fly.ok("move_tool", x=0.45, y=0.0, z=0.4, pitch=20)
    fly.ok("move_tool", x=0.6)
    fly.ok("observe")
    fly.stood.clear()  # type: ignore[attr-defined]
    begins = fly.arm.tool[3:].copy()
    fly.ok("travel", x=0.45, y=-0.3, z=0.05, pitch=90)  # from round the bar to round the box
    assert min(gaps(fly, bar).min(), gaps(fly, box).min()) > 0.0
    turning = [
        min(g.angle_between(tool[3:], one) for one in (begins, fly.arm.tool[3:])) > 0.1
        for tool, _ in fly.stood  # type: ignore[attr-defined]
    ]
    assert sum(turning) > 5
    assert min(gaps(fly, bar)[turning].min(), gaps(fly, box)[turning].min()) > 0.02


def test_the_next_way_keeps_off_where_the_arm_got_stuck_and_turns_all_the_way_there() -> None:
    begins, ends = verbs.rotation_of(0, 90, 0), verbs.rotation_of(90, 90, 0)
    tool = g.base_for_point(np.array([0.5, -0.25, 0.12]), begins, 0.13)
    look = looked(TALL, tool=tool)
    room = space.Space.seen([look], space.body_of(look.state.q, tool, 0.0, None))
    here, there = (np.array([0.5, y, 0.12]) for y in (-0.25, 0.25))
    search = travel.Search(
        room, space.Hand.of(0.0), travel._End(here, begins), travel._End(there, ends), 0.03
    )
    first, _ = search.ways()
    # nothing stands beside its two ends but the table, so it turns from 1 cm over them on
    turned = np.interp([0.1, 0.5, 0.9], *_along(first))
    assert turned == pytest.approx([0.1, 0.5, 0.9], abs=0.1), first
    place = search.rounded(first)
    middle = len(place.at) // 2
    stuck = np.append(place.at[middle], place.share[middle])
    search.sticks(stuck)
    for way in search.ways():
        at = search.rounded(way)
        near = np.abs(at.share - stuck[3]) * search.angle < travel.TURN_RAD
        assert np.linalg.norm(at.at[near] - stuck[:3], axis=1).min() > 0.05, way


def _along(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much of a way is behind the hand at each corner, and how much of its turn."""
    far = np.cumsum(np.linalg.norm(np.diff(corners[:, :3], axis=0), axis=1))
    return np.append(0.0, far / far[-1]), corners[:, 3]


def test_a_way_takes_longer_only_where_a_joint_would_have_to_turn_too_fast() -> None:
    times = np.linspace(0.0, 2.0, 21)
    way = travel.Way(np.zeros((21, 3)), np.zeros(21))
    plan = travel._Plan(None, way, np.zeros((2, 4)), times)  # type: ignore[arg-type]
    joints = np.zeros((31, 7))
    joints[15:, 4] = 3 * kinematics._STRIDE[4]  # in one of 30 steps three times as far as it may
    plan.slow(joints)
    steps = np.diff(plan.times)
    assert steps[:6] == pytest.approx(0.1) and steps[-7:] == pytest.approx(0.1)
    assert 0.3 < steps.max() <= 0.1 * 3 / travel.EASE + 1e-9
    assert 2.0 < plan.times[-1] < 4.0


def test_a_pose_in_a_thing_is_refused_with_the_part_and_the_point_and_nothing_moves() -> None:
    box: Box = (0.5, 0.2, 0.05), (0.06, 0.06, 0.10), 0.0
    fly = at(pilot(box), x=0.5, y=-0.1, z=0.3)
    sent = len(fly.arm.sent)
    said = fly.no("travel", x=0.5, y=0.235, z=0.06)
    assert re.match(r"Not moved: at that pose the (left|right) finger would be in what", said), said
    assert point_in(said) == pytest.approx([0.5, 0.2, 0.06], abs=0.05)
    assert len(fly.arm.sent) == sent


def test_where_no_way_goes_it_stays_and_says_so() -> None:
    wall: Box = (0.5, 0.0, 0.6), (2.0, 0.02, 1.2), 0.0
    fly = at(pilot(wall, eyes=(NEAR,)), x=0.45, y=0.25, z=0.3)
    sent = len(fly.arm.sent)
    said = fly.no("travel", y=-0.25)
    assert said.startswith("Not moved: "), said
    assert len(fly.arm.sent) == sent


def test_it_wants_a_look_first_and_a_new_one_once_something_was_touched() -> None:
    fly = pilot(thing_mm=40)
    assert "Not moved. There is no picture yet: observe first." in fly.no("travel", y=0.2)
    fly.ok("observe")
    fly.ok("gripper", action="close")
    fly.ok("gripper", action="open")
    said = fly.no("travel", y=0.2)
    assert "since the last look something was touched" in said and "Look first." in said
    fly.ok("observe")
    fly.ok("travel", y=0.2)


def test_what_no_look_has_seen_is_gone_through_only_where_it_has_to_be_and_is_told() -> None:
    wall: Box = (0.45, 0.0, 0.2), (0.6, 0.02, 0.4), 0.0
    fly = at(pilot(wall, eyes=(NEAR,)), x=0.45, y=0.25, z=0.3)
    said = fly.ok("travel", x=0.45, y=-0.15, z=0.2)
    assert re.search(r"On \d+ cm of it, round \(.*\), a part of the hand went where no look", said)
    assert gaps(fly, wall).min() > 0.02
    seen = at(pilot(wall), x=0.45, y=0.25, z=0.3).ok("travel", x=0.45, y=-0.15, z=0.2)
    assert "no look has seen" not in seen


def test_it_stops_at_the_first_touch_of_what_no_look_has_shown() -> None:
    fly = at(pilot(), x=0.45, y=0.0, z=0.35)
    fly.arm.wall = floor(0.25)
    said = fly.no("travel", z=0.12)
    found = re.match(r"Stopped at the first touch, (\d+) cm from where it began, at \(", said)
    assert found is not None and 8 <= int(found[1]) <= 13, said
    assert point_in(said)[2] == pytest.approx(0.25, abs=0.02)
    assert "Look first." in fly.no("travel", z=0.35)


@pytest.mark.parametrize(("newtons", "told"), [(1.3, True), (0.7, False)])
def test_something_light_that_slides_away_is_a_touch_too(newtons: float, told: bool) -> None:
    """A push reads as about three times as hard as it begins. So 1.3 N are read as over 3, which is
    a touch, though not one of 5 N, and 0.7 are not."""
    fly = at(pilot(), x=0.45, y=0.0, z=0.35)
    fly.arm.wall = slides(fly.arm, np.array([0.0, 0.0, -1.0]), -0.25, newtons)
    if told:
        assert fly.no("travel", z=0.12).startswith("Stopped at the first touch, 1")
    else:
        assert fly.ok("travel", z=0.12).startswith("Reached, took ")


def turns(said: str) -> list[dict[str, float]]:
    """The other turns of the hand that a refusal names."""
    assert "At that place the hand has room and a way with" in said, said
    found = re.findall(r"pitch (-?\d+), yaw (-?\d+)(?= and|\.)", said)
    return [{"pitch": float(pitch), "yaw": float(yaw)} for pitch, yaw in found]


def test_a_turn_the_arm_cannot_hold_there_is_refused_with_two_that_go() -> None:
    begin = {"x": 0.45, "y": 0.0, "z": 0.35}
    asked = {"x": 0.7, "y": 0.0, "z": 0.12, "yaw": 180.0, "pitch": 0.0}
    others = turns(at(pilot(), **begin).no("travel", **asked))
    assert len(others) == 2
    for turned in others:
        at(pilot(), **begin).ok("travel", **{**asked, **turned})


def test_where_the_wrist_runs_out_of_turn_it_names_the_same_grip_with_the_pads_changed_over() -> (
    None
):
    fly = at(pilot(), x=0.53, y=0.25, z=0.08, yaw=58.0)
    asked = {"x": 0.615, "y": -0.025, "z": 0.16, "yaw": -15.0, "pitch": 5.0}
    sent = len(fly.arm.sent)
    said = fly.no("travel", **asked)
    assert "the wrist runs out of turn" in said and len(fly.arm.sent) == sent
    same = " With roll 180, the same grip with the pads changed over, there is a way."
    assert same in said and "At that place" not in said, said
    fly.ok("travel", **asked, roll=180.0)
    assert verbs.angle_between(fly.arm.tool[3:], verbs.rotation_of(-15.0, 5.0, 180.0)) < 0.1


def test_a_pose_from_above_under_a_roof_is_refused_with_one_from_the_side() -> None:
    roof: Box = (0.7, 0.0, 0.33), (0.28, 0.5, 0.02), 0.0
    fly = at(
        pilot(roof, eyes=(NEAR, FAR, ((-0.3, 0.3, 0.4), (0.6, 0.0, 0.1)))), x=0.4, y=0.0, z=0.45
    )
    asked = {"x": 0.65, "y": 0.0, "z": 0.15}
    sent = len(fly.arm.sent)
    said = fly.no("travel", **asked)
    others = turns(said)
    assert others and all(one["pitch"] < 90 for one in others), said
    assert len(fly.arm.sent) == sent
    fly.ok("travel", **asked, **others[0])
    assert gaps(fly, roof).min() > 0


def test_where_the_hand_has_no_room_however_it_is_turned_it_says_so() -> None:
    block: Box = (0.6, 0.0, 0.15), (0.2, 0.2, 0.3), 0.0
    said = at(pilot(block), x=0.4, y=-0.2, z=0.45).no("travel", x=0.6, y=0.0, z=0.27)
    assert "would be in what stands at" in said
    assert "Nor has it room at that place turned otherwise, in steps of 45 degrees." in said


def test_it_is_for_the_empty_hand() -> None:
    fly = pilot(thing_mm=40)
    fly.ok("gripper", action="close")
    fly.ok("observe")
    sent = len(fly.arm.sent)
    assert "this is for the empty hand" in fly.no("travel", y=0.2)
    assert len(fly.arm.sent) == sent


def test_the_card_is_as_short_as_the_others() -> None:
    assert len(travel.CARD) <= 450
