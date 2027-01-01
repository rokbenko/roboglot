"""A move looks before it goes: `move_tool`, `move_tool_path` and `look_at` through a real
`Executor`, over the arm of `test_robolab_verbs.py`, whose cameras see made things that nothing of
it can touch. So whether it went round them is told by where the hand was at every step."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics, play, tabletop
from roboglot_robolab.movements import over, space
from roboglot_robolab.transport import Seen
from tests.test_robolab_measure import Box, scene
from tests.test_robolab_over import SIDES, WALL, room
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, floor

__all__ = ["_loops_closed"]

RIM = 0.11
"""How high the walls of the container are that the hand stands in."""


def container(x: float, y: float, long: float = 0.28, wide: float = 0.24) -> list[Box]:
    """Its four walls, 15 mm thick, and its floor."""
    sides = [((x + by, y, RIM / 2), (0.015, wide, RIM), 0.0) for by in (-long / 2, long / 2)]
    sides += [((x, y + by, RIM / 2), (long, 0.015, RIM), 0.0) for by in (-wide / 2, wide / 2)]
    return [*sides, ((x, y, 0.004), (long, wide, 0.008), 0.0)]


def shown(*things: Box, at: dict[str, float], eyes: Sequence[Any] = SIDES, **options: Any) -> Pilot:
    """The hand at a place, after a look at these things."""
    fly = Pilot(SolvedArm("joint", **options))
    fly.ok("move_tool", **at)
    fly.arm.cameras = scene(*things, eyes=eyes)
    fly.ok("observe")
    return fly


def points(fly: Pilot) -> list[np.ndarray]:
    """Where the tool point is after each step from here on."""
    seen: list[np.ndarray] = []
    step = fly.arm._step

    def watched(target: np.ndarray) -> None:
        step(target)
        seen.append(fly.arm.point.copy())

    fly.arm._step = watched  # type: ignore[method-assign]
    return seen


def spare(way: Sequence[np.ndarray], things: Sequence[Box], pitch: float = 90.0) -> float:
    """How far the open hand at yaw 0 stays off these things on a way, metres."""
    return min(room(0.0, pitch, at, *things) for at in way)


def named(said: str, verb: str) -> dict[str, Any]:
    """The one call that an answer writes out ready to send, which is of this tool."""
    found = re.findall(r"`(\w+)` (\{.*?\}) goes\.", said.replace("}, {", "}; {"))
    assert [name for name, _ in found] == [verb], said
    params = json.loads(found[0][1].replace("}; {", "}, {"))
    assert isinstance(params, dict)
    return params


@pytest.mark.parametrize("tips", [-0.03, -0.01, 0.01, 0.03])
@pytest.mark.parametrize(("x", "y"), [(0.5, 0.0), (0.45, -0.17), (0.5, -0.35)])
def test_an_open_hand_leaves_a_container_over_its_wall_from_wherever_its_tips_are(
    tips: float, x: float, y: float
) -> None:
    """In Isaac Sim it hooked the wall and drew the container along in 4 of 4 ways that were to
    pass the rim by a millimetre or less, and the looks had shown that rim."""
    walls = container(0.5, 0.25)
    start, goal = np.array([0.5, 0.25, RIM + tips + verbs.TIP_M]), np.array([x, y, 0.08])
    fly = shown(*walls, at=dict(zip("xyz", map(float, start), strict=True)))
    assert spare([start], walls) > 0, "it stands free in there"
    way = points(fly)
    said = fly.ok("move_tool", x=x, y=y, z=0.08)
    assert np.linalg.norm(fly.arm.point - goal) < verbs.ARRIVED_M
    assert spare(way, walls) > 0.005, said
    told = re.match(
        r"Reached, took \d\.\d s, not straight: over what stands at \(0\.\d\d, 0\.1[2-4]\), "
        r"z 0\.1[01], by z 0\.1[5-7]\. Tool point ",
        said,
    )
    assert told is not None, said
    assert spare(np.linspace(start, goal, 60), walls) < 0.03, "or the straight way was free"


def test_a_free_way_is_gone_straight_and_nothing_is_said_of_it() -> None:
    fly = shown(*container(0.5, 0.25), at={"x": 0.5, "y": 0.25, "z": RIM + 0.07})
    way = points(fly)
    said = fly.ok("move_tool", x=0.45, y=-0.3)
    assert re.match(r"Reached, took \d\.\d s\. Tool point ", said), said
    assert np.ptp([at[2] for at in way]) < 0.005


def test_a_path_goes_as_it_was_told_or_not_at_all_and_names_one_that_goes() -> None:
    walls = container(0.5, 0.25)
    fly = shown(*walls, at={"x": 0.5, "y": 0.25, "z": 0.08})
    sent, asked = len(fly.arm.sent), [{"z": 0.1}, {"x": 0.45, "y": -0.2, "yaw": 0.0}]
    said = fly.no("move_tool_path", waypoints=asked)
    assert re.match(
        r"Not moved\. Waypoint 2: what stands at \(0\.\d\d, 0\.1[2-4]\) is 0\.1[01] m high, and "
        r"the lowest of the hand goes [2-5] cm under that on this way\. `move_tool_path` ",
        said,
    ), said
    assert "} goes. With anyway true it goes there even so. Tool point " in said
    assert len(fly.arm.sent) == sent
    other, way = named(said, "move_tool_path"), points(fly)
    assert other["waypoints"][0] == asked[0]
    fly.ok("move_tool_path", **other)
    assert np.linalg.norm(fly.arm.point - [0.45, -0.2, 0.1]) < verbs.ARRIVED_M
    assert spare(way, walls) > 0.005


def test_a_path_counts_up_to_where_it_grips_since_nobody_knows_what_the_hand_has_then() -> None:
    wall: Box = (0.5, 0.0, 0.15), (0.3, 0.05, 0.3), 0.0
    fly = shown(wall, at={"x": 0.5, "y": 0.25, "z": 0.2}, thing_mm=40)
    way = [{"z": 0.15, "grip": "close"}, {"y": -0.25}]
    assert fly.ok("move_tool_path", waypoints=way).startswith("All 2 reached, ")


def test_where_the_place_itself_is_taken_it_stays_and_names_the_nearest_that_is_not() -> None:
    tall: Box = (0.5, -0.1, 0.05), (0.04, 0.04, 0.1), 0.0
    fly = shown(tall, at={"x": 0.5, "y": 0.2, "z": 0.25})
    sent, asked = len(fly.arm.sent), {"x": 0.5, "y": -0.145, "z": 0.05}
    said = fly.no("move_tool", **asked, speed=0.4)
    assert re.match(
        r"Not moved: there the left finger would stand in what is \d cm to its left, at "
        r"\(0\.\d+, -0\.\d+\), up to z 0\.\d+\. `move_tool` ",
        said,
    ), said
    assert len(fly.arm.sent) == sent
    other = named(said, "move_tool")
    assert other != {**asked, "speed": 0.4} and other["speed"] == 0.4
    said = fly.ok("move_tool", **asked, anyway=True)
    assert re.search(
        r"^Reached, took \d\.\d s\. It went anyway, though by the looks there the left finger "
        r"would stand in what is \d cm to its left, at \(.*?\), up to z 0\.\d+\. Tool point ",
        said,
    ), said
    fly = shown(tall, at={"x": 0.5, "y": 0.2, "z": 0.25})
    fly.ok("move_tool", **other)


def test_with_something_between_its_open_fingers_a_hand_comes_down_as_it_was_told() -> None:
    fly = shown(((0.5, -0.1, 0.04), (0.04, 0.05, 0.08), 0.0), at={"x": 0.5, "y": -0.1, "z": 0.25})
    assert re.match(r"Reached, took \d\.\d s\. Tool", fly.ok("move_tool", z=0.05, speed=0.1))


BOARD: Box = (0.6, 0.2, 0.46), (0.4, 0.3, 0.02), 0.0
"""Over a hand that has gone in under it."""
UPRIGHT: Box = (0.55, 0.0, 0.18), (0.3, 0.02, 0.36), 0.0
FROM_BELOW = (0.1, -0.7, 0.1), (0.5, 0.2, 0.45)
"""A camera that sees the lower side of the board."""


def under_a_board(**options: Any) -> Pilot:
    at = {"x": 0.55, "y": 0.2, "z": 0.3, "pitch": 20.0, "yaw": 0.0}
    return shown(BOARD, UPRIGHT, at=at, eyes=(*SIDES, FROM_BELOW), **options)


def test_with_no_room_to_rise_it_stays_says_both_and_names_a_way_out_and_over() -> None:
    fly = under_a_board()
    said = fly.no("move_tool", y=-0.2)
    assert re.match(
        r"Not moved: what stands at \(0\.\d\d, 0\.0\d\) is 0\.36 m high, and the lowest of the "
        r"hand goes \d+ cm under that on this way, and straight up from here it would meet what is "
        r"at \(0\.\d+, 0\.\d+, 0\.4\d+\)\. `move_tool_path` ",
        said,
    ), said
    other, way = named(said, "move_tool_path"), points(fly)
    assert other["waypoints"][0]["x"] < 0.5, "first out from under it"
    assert spare([fly.arm.point], [BOARD], pitch=20.0) > 0.01, "it stands free there"
    fly.ok("move_tool_path", **other)
    assert np.linalg.norm(fly.arm.point - [0.55, -0.2, 0.3]) < verbs.ARRIVED_M
    assert spare(way, [BOARD, UPRIGHT], pitch=20.0) > 0.005


def test_the_start_pose_is_held_against_the_looks_like_every_other() -> None:
    """It went once although they showed a container right over the arm, and took that along."""
    fly = under_a_board()
    sent, said = len(fly.arm.sent), fly.no("move_tool", **verbs.START)
    assert said.startswith("Not moved: what stands at ") and len(fly.arm.sent) == sent, said
    assert "With anyway true it goes there even so." in said
    other, way = named(said, "move_tool_path"), points(fly)
    fly.ok("move_tool_path", **other)
    assert fly.arm.point == pytest.approx(verbs.START_AT, abs=verbs.ARRIVED_M)
    assert spare(way[: len(way) // 2], [BOARD, UPRIGHT], pitch=20.0) > 0.005
    said = under_a_board().ok("move_tool", **verbs.START, anyway=True)
    assert " It went anyway, though by the looks " in said


def test_an_answer_names_the_start_pose_only_by_a_way_that_is_free() -> None:
    far = {"x": 1.4, "y": 0.0, "z": 0.02, "yaw": 180.0, "pitch": 20.0}
    fly = shown(UPRIGHT, at={"x": 0.55, "y": 0.2, "z": 0.3}, hand=True)
    said = fly.no("look_at", **far)
    found = re.search(r"Nothing near it goes from here\. (.*?)\. Tool point", said)
    assert found is not None, said
    called = re.search(r"`(\w+)` (\{.*\})", found[1])
    assert called is not None, said
    fly.ok(called[1], **json.loads(called[2]))
    assert fly.arm.point == pytest.approx(verbs.START_AT, abs=verbs.ARRIVED_M)


def test_a_hand_that_holds_something_is_sent_nowhere_else_and_told_what_goes() -> None:
    """What it holds goes over the wall no lower than the pilot says: `carry` is for more."""
    thing: Box = (0.5, 0.25, 0.26), (0.05, 0.05, 0.12), 0.0
    fly = shown(thing, WALL, at={"x": 0.5, "y": 0.25, "z": 0.3}, thing_mm=50)
    fly.ok("gripper", action="close")
    sent = len(fly.arm.sent)
    said = fly.no("move_tool", y=-0.25)
    assert re.match(
        r"Not moved: what stands at \(0\.\d\d, -?0\.0\d\) is 0\.30 m high, and the lowest of what "
        r"you hold goes \d+ cm under that on this way\. `move_tool_path` ",
        said,
    ), said
    assert len(fly.arm.sent) == sent
    other = named(said, "move_tool_path")
    fly.ok("move_tool_path", **other)
    assert max(point["z"] for point in other["waypoints"]) - 0.12 > 0.3


def test_the_arm_is_held_against_what_may_be_of_the_thing_in_the_hand_as_well() -> None:
    """What hangs together with that is for sure of nothing else, so the hand is not held against
    it. How high it goes is told all the same."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.25, z=0.3)
    at, turn, here = fly.arm.point.copy(), verbs.rotation_of(0.0, 90.0, 0.0), fly.arm.q
    fly.ok("move_tool", y=-0.25)
    there = fly.arm.q
    arm = verbs.Arm(
        t=0.0, at=at, turn=turn, sent_at=at, sent_turn=turn, closure=0.0, closed=False, q=here
    )
    none, sure = np.empty((0, 3)), np.array([[0.9, 0.5, 0.0]])
    in_it = space.skin(there)[-1, :3]
    load = over._Load(sure, arm, none, [], np.vstack((sure, in_it)), np.empty(0))
    met = over.Free(load, arm).arm_meets([(0, there)])
    assert met is not None and met.part == "arm"
    assert met.top == in_it[2]


@pytest.mark.parametrize("opened", ["set_down", "gripper"])
def test_after_a_thing_was_set_down_the_look_before_still_tells_what_stands_there(
    opened: str,
) -> None:
    """All but that thing, which stands where the hand let go of it: and where nobody knows where
    that is, after it was dropped, it stands nowhere, and all else as before."""
    thing: Box = (0.5, 0.25, 0.06), (0.05, 0.05, 0.12), 0.0
    wall: Box = (0.5, 0.05, 0.1), (0.3, 0.03, 0.2), 0.0
    fly = shown(thing, wall, at={"x": 0.5, "y": 0.25, "z": 0.1}, thing_mm=50)
    fly.arm.wall = floor(0.1)  # what it holds stands on the table
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=0.35)
    fly.ok("move_tool", y=-0.2)
    if opened == "set_down":
        fly.ok("set_down", down_cm=27)
    else:
        fly.ok("gripper", action="open")
        fly.ok("move_tool", z=0.1)
    way = points(fly)
    said = fly.ok("move_tool", x=0.5, y=0.25, z=0.1)  # where the thing stood before
    over = re.search(r", not straight: over what stands at \(0\.\d\d, (-?0\.\d\d)\), z ", said)
    assert over is not None, said
    assert spare(way, [wall]) > 0.005
    still: Box = (0.5, -0.2, 0.06), (0.05, 0.05, 0.12), 0.0
    assert spare(way[1:], [still]) > 0.005 or opened != "set_down"


PAST = (((0.45, -0.35, 0.4), (0.5, -0.6, 0.0)),)
"""A camera that looks past all that stands on the table, at a place where nothing does."""
ITS: Box = (0.5, 0.25, 0.06), (0.05, 0.05, 0.12), 0.0
BESIDE: Box = (0.5, 0.05, 0.1), (0.3, 0.03, 0.2), 0.0


def taken(*things: Box) -> Pilot:
    """What the hand has closed on and lifted by 6 cm, after a look at all of these."""
    fly = shown(ITS, *things, at={"x": 0.5, "y": 0.25, "z": 0.1}, thing_mm=50)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=0.16)
    return fly


def sees(fly: Pilot, *things: Box, eyes: Sequence[Any] = SIDES) -> None:
    fly.arm.cameras = scene(*things, eyes=eyes)
    fly.ok("wait", seconds=0.5)
    fly.ok("observe")


def test_what_only_an_earlier_look_has_shown_still_stands_there_for_what_the_hand_holds() -> None:
    """All looks but the last used to be forgotten once the hand had closed on something."""
    fly = taken(BESIDE)
    sees(fly, eyes=PAST)
    sent = len(fly.arm.sent)
    said = fly.no("move_tool", y=-0.2)
    assert re.match(
        r"Not moved: by an earlier look what stands at \(0\.\d\d, 0\.0\d\) is 0\.20 m high, and "
        r"the lowest of the hand goes \d+ cm under that on this way\. `move_tool_path` ",
        said,
    ), said
    assert len(fly.arm.sent) == sent
    way = points(fly)
    fly.ok("move_tool_path", **named(said, "move_tool_path"))
    assert spare(way, [BESIDE]) > 0.02
    fly = taken(BESIDE)
    sees(fly, eyes=PAST)
    fly.ok("move_tool", y=-0.2, anyway=True)


def test_and_for_an_open_hand_that_has_let_go_of_it() -> None:
    fly = taken(BESIDE)
    fly.ok("move_tool", z=0.35)
    fly.ok("gripper", action="open")
    sees(fly, eyes=PAST)
    fly.ok("move_tool", z=0.1)
    way = points(fly)
    said = fly.ok("move_tool", y=-0.2)
    assert ", not straight: over what stands at (0." in said
    assert spare(way, [BESIDE]) > 0.005


def test_what_a_later_look_sees_through_stands_there_no_more() -> None:
    fly = taken(BESIDE)
    sees(fly)
    way = points(fly)
    said = fly.ok("move_tool", y=-0.2)
    assert re.match(r"Reached, took \d\.\d s\. Tool point ", said), said
    assert np.ptp([at[2] for at in way]) < 0.005


@pytest.mark.parametrize("looked", [False, True])
def test_what_the_hand_has_taken_leaves_nothing_behind_where_it_stood_or_hung(looked: bool) -> None:
    """Neither where it stood in a look from before the hand closed on it nor where it hung in one
    from after that, though no look since has shown that it is gone from there."""
    fly = taken()
    if looked:
        sees(fly, ((0.5, 0.25, 0.12), (0.05, 0.05, 0.12), 0.0))
    fly.ok("move_tool", z=0.3)
    fly.ok("move_tool", y=-0.2)
    fly.ok("gripper", action="open")
    fly.ok("move_tool", z=0.1, x=0.4)
    sees(fly, eyes=PAST)
    way = points(fly)
    said = fly.ok("move_tool", x=0.5, y=0.25)
    assert re.match(r"Reached, took \d\.\d s\. Tool point ", said), said
    assert np.ptp([at[2] for at in way]) < 0.005


def test_the_mocks_own_arm_is_nothing_that_stands_in_its_way() -> None:
    """The looks tell the arm from what stands round it by the robot's own skin. The mock drew its
    arm up to 6 cm outside of that, and its first move straight down was refused."""
    world, places = play.World(next(iter(tabletop.TASKS))), []
    for at, yaw, pitch, shut in (
        (None, 0.0, 90.0, 0.0),
        ((0.45, 0.2, 0.05), 45.0, 90.0, 0.0),
        ((0.55, 0.1, 0.2), 90.0, 30.0, 1.0),
    ):
        if at is not None:
            turn = verbs.rotation_of(yaw, pitch, 0.0)
            hand = g.base_for_point(np.array(at), turn, g.pad_forward(shut))
            joints = kinematics.inverse(hand, world.q)
            assert isinstance(joints, kinematics.Solved)
            for _ in range(60):
                world.step([*joints.q, shut])
        seen = Seen(world.state(), {camera.name: camera for camera in world.look()})
        own = space.body_of(seen.state.q, seen.state.tool, shut, space.lens_of(seen))
        places.append(space.Space.seen([seen], own).points)
    tallest = max(thing.at[2] + thing.reach for thing in world.things.values())
    assert [int((points[:, 2] > tallest).sum()) for points in places] == [0, 0, 0]


# ── look_at ──────────────────────────────────────────────────────────────────────────────────


def test_a_look_goes_over_what_stands_in_its_way() -> None:
    wall: Box = (0.5, 0.05, 0.12), (0.3, 0.03, 0.24), 0.0
    fly = shown(wall, at={"x": 0.45, "y": 0.25, "z": 0.2}, hand=True)
    said = fly.ok("look_at", x=0.55, y=-0.2, z=0.0, yaw=0, pitch=60)
    assert re.match(
        r"Reached, took \d\.\d s, not straight: over what stands at \(0\.\d\d, 0\.0\d\), "
        r"z 0\.2[34], by z 0\.\d\d\. In the next picture of hand, ",
        said,
    ), said


def test_where_a_look_would_end_in_something_it_names_the_nearest_that_does_not() -> None:
    tall: Box = (0.42, -0.2, 0.2), (0.12, 0.2, 0.4), 0.0
    fly = shown(tall, at={"x": 0.45, "y": 0.25, "z": 0.3}, hand=True)
    sent, asked = len(fly.arm.sent), {"x": 0.62, "y": -0.2, "z": 0.02, "yaw": 0.0, "pitch": 45.0}
    said = fly.no("look_at", **asked)
    assert re.match(r"Not moved: there the \w+(?: \w+)* would stand in what is ", said), said
    assert " goes. With anyway true it goes there even so. Tool point " in said
    assert len(fly.arm.sent) == sent
    other = named(said, "look_at")
    assert {name for name in asked if other[name] != asked[name]} | ({"distance"} & set(other)), (
        "it is another one"
    )
    fly.ok("look_at", **other)
    fly = shown(tall, at={"x": 0.45, "y": 0.25, "z": 0.3}, hand=True)
    said = fly.ok("look_at", **asked, anyway=True)
    assert " It went anyway, though by the looks there the " in said, said
