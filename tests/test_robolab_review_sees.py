"""What a reviewer found in the code that sees by trying to prove it wrong, on drawn scenes: each of
these answers was once a wrong one."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend.geometry import DOWN, base_for_point, pad_forward
from roboglot_robolab.movements import measure, over, space
from roboglot_robolab.movements.opening import End
from roboglot_robolab.movements.own import Own
from tests.test_robolab_earlier import BOX, FAR, before, grown
from tests.test_robolab_measure import SHOULDER, Ball, Box, scene, under
from tests.test_robolab_over import ABOVE, FRONT, LOW, TABLE, found, look, room
from tests.test_robolab_verbs import FakeArm, Pilot, _loops_closed, pixel

__all__ = ["_loops_closed"]

HIGH_M = 0.09
STANDS = (
    ((0.5, 0.0, HIGH_M / 2), (0.06, 0.06, HIGH_M), 0.0),
    ((0.445, 0.0, 0.055), (0.03, 0.03, 0.11), 0.0),
    ((0.5, -0.055, 0.055), (0.03, 0.03, 0.11), 0.0),
)
"""A box that stands, and beside two of its sides something else, 1 cm off and higher than it."""


def hand_over(x: float, y: float, tip: float) -> Own:
    """The arm with its open hand straight down, the tool point there."""
    mount = np.eye(4)
    mount[:3, :3], mount[:3, 3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], (x, y, tip + 0.16)
    return Own(np.array([(x, y, 0.8), (x, y, tip + 0.3)]), mount, 0.16, holds=False)


# ── an open end where there is none ──────────────────────────────────────────────────────────


def test_a_box_is_not_open_where_a_camera_sees_its_sides_fall_away_beside_its_front() -> None:
    """That camera sees the box's face all along its upper edge, but for the corners."""
    front = (0.66, 0.0, 0.36), (0.5, 0.0, 0.05)
    thing = under(scene(*STANDS, eyes=(SHOULDER, front)), (0.5, 0.0, HIGH_M))
    assert thing.end is None and thing.grips
    assert "opening" not in measure.words(thing)


def test_a_box_is_not_open_where_the_hand_stood_over_it_in_an_earlier_look() -> None:
    x, tip = 0.555, HIGH_M + 0.015
    fingers = [((x, y, tip + 0.045), (0.02, 0.012, 0.09), 0.0) for y in (-0.048, 0.048)]
    now, then = scene(*STANDS, eyes=(SHOULDER,)), scene(*STANDS, *fingers, eyes=(FAR,))
    at = pixel(now["eye0"], (0.5, 0.0, HIGH_M))
    thing = measure.grow(now, "eye0", *at, None, before(then, own=hand_over(x, 0.0, tip)))
    assert isinstance(thing, measure.Thing) and thing.looks == 2 and not thing.moved
    assert thing.end is None and thing.grips
    assert "opening" not in measure.words(thing)


# ── what is right beside a thing ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("deep", [0.06, 0.008])
def test_what_only_another_camera_sees_begin_beside_a_thing_is_told_if_it_goes_on(
    deep: float,
) -> None:
    """It lies behind the box for the camera whose pixel it is."""
    low = (0.5, -0.025 - deep / 2, 0.01), (0.1, deep, 0.02), 0.0
    thing = under(scene(BOX, low, eyes=(SHOULDER, FAR)), (0.5, 0.0, 0.1))
    assert (thing.length, thing.width) == pytest.approx((0.12, 0.05), abs=0.003)
    said = "something begins right beside it, another thing or more of it: with that"
    assert (said in measure.words(thing)) == (deep > 0.01), "a little more is not worth a word"
    if deep > 0.01:
        assert thing.meets == pytest.approx([0.5, -0.025, 0.02], abs=0.06)
        assert thing.both is not None and thing.both[:2] == pytest.approx((0.12, 0.11), abs=0.004)


def test_a_side_of_the_thing_that_only_another_camera_sees_is_nothing_beside_it() -> None:
    over, lid = ((0.5, 0.0, 1.2), (0.5, 0.01, 0.0)), ((0.5, 0.0, 0.103), (0.116, 0.046, 0.006), 0.0)
    thing = under(scene(BOX, lid, eyes=(over, FAR)), (0.5, 0.0, 0.106))
    assert thing.meets is not None, "which begins at the step round its lid"
    assert "begins right beside it" not in measure.words(thing)


# ── how far a grip is from the middle of the whole ───────────────────────────────────────────


def test_a_grip_far_from_the_middle_of_the_whole_says_how_far_and_which_way_that_is() -> None:
    """One across an arm of something flat, 106 mm from its middle, brought it up and lost it on the
    way. The answer had said that both fingers have room there, and nothing else."""
    plate: Box = (0.5, 0.0, 0.02), (0.16, 0.16, 0.04), 0.0
    arm: Box = (0.62, 0.0, 0.02), (0.08, 0.02, 0.04), 0.0
    said = measure.words(under(scene(plate, arm, eyes=(SHOULDER, ABOVE)), (0.64, 0.0, 0.04)))
    assert re.search(
        r"With the hand at yaw 0 the pads close on 2\d mm at \(0\.6[34]\d, -?0\.00\d\), "
        r"(9[5-9]|10\d) mm from the middle of the whole, which is towards yaw -?1(79|80), and both "
        r"fingers have room\.",
        said,
    ), said


def test_a_grip_at_the_rim_of_something_hollow_says_nothing_of_the_middle() -> None:
    """There is nothing to close on there, and held by the rim such things came up well enough."""
    walls: list[Box] = [((0.5, y, 0.03), (0.2, 0.01, 0.06), 0.0) for y in (-0.075, 0.075)]
    walls += [((x, 0.0, 0.03), (0.01, 0.14, 0.06), 0.0) for x in (0.405, 0.595)]
    floor: Box = (0.5, 0.0, 0.003), (0.2, 0.16, 0.006), 0.0
    thing = under(scene(floor, *walls, eyes=(SHOULDER, ABOVE)), (0.595, 0.0, 0.06))
    assert thing.grips and thing.grips[0].at == pytest.approx([0.595, 0.0], abs=0.003)
    assert thing.middle == pytest.approx([0.5, 0.0], abs=0.003)
    assert "from the middle of the whole" not in measure.words(thing)


def test_a_grip_moved_along_a_part_is_not_said_to_be_near_where_the_whole_balances() -> None:
    """It said how far it had been moved, 1 cm, where the middle of the whole was 6 cm off."""
    body: Box = (0.5, 0.0, 0.0275), (0.12, 0.11, 0.055), 0.0
    handle: Box = (0.5, 0.075, 0.07), (0.02, 0.06, 0.04), 0.0
    thing = under(scene(body, handle, eyes=(SHOULDER, ABOVE)), (0.47, -0.02, 0.055))
    first = thing.grips[0]
    assert first.at == pytest.approx([0.5, 0.075], abs=0.002) and thing.shifted is not None
    moved = [one for by in (-0.01, 0.01) if (one := thing.shifted(first, by, False)) is not None]
    thing.grips = [max(moved, key=lambda one: float(one.at[1]))]
    said = measure.words(thing)
    assert re.search(
        r"at \(0\.500, 0\.08\d\), (59|6[01]) mm from the middle of the whole, which is towards "
        r"yaw -?(89|9[01]), ",
        said,
    ), said
    assert "beside where it balances" not in said


# ── the robot's own hand in the picture ──────────────────────────────────────────────────────


def test_the_robots_own_hand_round_a_thing_is_told_and_is_no_thing_itself() -> None:
    """`take` leaves the open hand round what is too heavy to lift. In the picture a finger hangs
    together with the box there, and the answer named grips on that finger."""
    tool = base_for_point((0.5, 0.0, 0.06), DOWN, pad_forward(0.0))
    hand: list[Ball] = [
        ((x, y, z), size) for x, y, z, size in space.body_of(None, tool, 0.0, None).tolist()
    ]
    (x, y, z), size = max(hand, key=lambda ball: ball[0][1] - ball[0][2])  # of its left fingertip
    now, alone = (scene(BOX, *some, eyes=(SHOULDER,))["eye0"] for some in (hand, ()))
    on_box, on_finger = pixel(now, (0.45, 0.0, 0.1)), pixel(now, (x, y + size, z))
    fly = Pilot(FakeArm())
    fly.ok("move_tool", x=0.5, y=0.0, z=0.06)
    fly.arm.cameras = {"top": replace(now, name="top")}
    fly.ok("observe")
    said = fly.ok("measure", camera="top", u=on_box[0], v=on_box[1])
    assert "by 50 mm" not in said and "The robot's own hand is right at it" in said, said
    said = fly.no("measure", camera="top", u=on_finger[0], v=on_finger[1])
    assert "mostly the robot's own hand" in said, said
    fly.ok("move_tool", z=0.2)
    fly.arm.cameras = {"top": replace(alone, name="top")}
    fly.ok("observe")
    assert "own hand" not in fly.ok("measure", camera="top", u=on_box[0], v=on_box[1])


# ── looks before the last that still count ───────────────────────────────────────────────────


def test_no_strip_of_the_arms_skin_makes_an_earlier_look_not_count() -> None:
    """The skin of the forearm is up to 13 cm off the line between its joints (`space.UPPER_M`).
    The next look sees through what is left of it in the one before, and the answer said that
    something has moved."""
    mount, elbow, wrist = np.eye(4), np.array((0.15, 0.25, 0.42)), np.array((0.45, 0.25, 0.42))
    mount[:3, :3], mount[:3, 3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], (0.5, 0.6, 0.7)
    arm = Own(np.array([elbow, wrist]), mount, 0.16, holds=False)
    skin: Box = tuple((elbow + wrist) / 2), (0.3, 0.02, 2 * space.UPPER_M - 0.002), 0.0
    now, then = scene(BOX, eyes=(SHOULDER,)), scene(BOX, skin, eyes=(SHOULDER, FAR))
    thing = grown(now, before(then, own=arm))
    assert "Something has moved" not in measure.words(thing)
    assert thing.looks == 2 and all(side.hidden < 0.004 for side in thing.sides)


# ── a grip that has no room for all of the hand ──────────────────────────────────────────────


NONE = r"Straight down at yaw 0 there is no room: the [a-z ]+ would stand in what is .*, up to z "
"""How such a grip is told, after the others: what is in its way and how high that is, and neither
its place nor how wide the thing is there."""


def told(thing: measure.Thing, *things: Box, eyes: Any = None) -> list[str]:
    """What the pilot reads of the small box, line by line, with these things round it."""
    seen = look(LOW, *things) if eyes is None else look(LOW, *things, eyes=eyes)
    thing.sides = [measure.Side(0.0, 0.0)] * 4  # nothing of it is hidden
    more = over.whole_hand([seen], thing)
    return [*measure.words(thing).split("\n"), *more]


def test_a_grip_with_room_for_all_of_the_hand_is_named_first_and_in_full() -> None:
    """The answer named one that has none, as wide as the thing is there and at its place, and took
    it back two lines on. Of 26 grips that came next 17 were the one that was taken back."""
    roof: Box = (0.65, 0.0, 0.26), (0.24, 0.4, 0.02), 0.0
    _, first, second = told(found(0), roof)
    said = re.fullmatch(
        r"With the hand at pitch (\d+), yaw (-?\d+), roll 0 the pads close on 50 mm at \((.*)\), "
        r"straight in from \((.*)\), and all of the hand has room\.",
        first,
    )
    assert said is not None, first
    pitch, yaw = float(said[1]), float(said[2])
    at, before_ = ([float(x) for x in said[i].split(",")] for i in (3, 4))
    assert at[:2] == pytest.approx([0.6, 0.0], abs=0.001)
    for place in (before_, at):
        assert room(yaw, pitch, place, roof, TABLE) > -0.005
    assert re.fullmatch(NONE + r"0\.270, and turned by 180 degrees too\.", second), second


def test_a_grip_without_room_comes_after_one_that_has_it() -> None:
    near: Box = (0.6, -0.11, 0.12), (0.3, 0.1, 0.24), 0.0  # 6 cm to the right at yaw 0
    _, first, second = told(found(0, 90), near)
    assert first.startswith("With the hand at yaw 90 the pads close on 50 mm at (0.600, 0.000), ")
    assert re.fullmatch(NONE + r"0\.24\d, and turned by 180 degrees too\.", second), second


def test_where_no_grip_has_room_the_answer_begins_with_that_and_with_what_would_help() -> None:
    walls: list[Box] = [((0.6, y, 0.2), (0.4, 0.1, 0.4), 0.0) for y in (-0.11, 0.11)]
    walls += [((x, 0.0, 0.2), (0.1, 0.3, 0.4), 0.0) for x in (0.49, 0.71)]
    eyes = ((0.55, 0.05, 1.0), (0.6, 0.0, 0.0)), ABOVE
    first, second, *others = told(found(0), *walls, eyes=eyes)
    assert re.fullmatch(
        r"no grip found here has room for all of the hand: straight down at yaw 0 the [a-z ]+ "
        r"would stand in what is .*, up to z 0\.40\d, and turned by 180 degrees too\. If that is "
        r"another thing, it has to go first, or `push` this one out from beside it\.",
        first,
    ), first
    assert second.startswith("0 by 0 mm from above, ") and not others, "and no grip is offered"


def grips_told(thing: measure.Thing) -> list[str]:
    """What the answer says of each grip, in its order."""
    starts = ("With the hand at yaw ", "Straight down at yaw ")
    return [line for line in measure.words(thing).split("\n") if line.startswith(starts)]


def test_a_little_farther_along_a_thing_all_of_the_hand_may_have_room() -> None:
    """Something tall beside a bar leaves none for the palm over its middle."""
    bar: Box = (0.55, 0.0, 0.02), (0.24, 0.02, 0.04), 0.0
    post: Box = (0.61, -0.05, 0.2), (0.04, 0.04, 0.4), 0.0
    cameras = scene(bar, post, eyes=(ABOVE, FRONT))
    seen = replace(look(LOW), cameras=cameras)
    thing = under(cameras, (0.45, 0.0, 0.04))
    assert over.whole_hand([seen], thing) == []
    first, second = grips_told(thing)
    said = re.fullmatch(
        r"With the hand at yaw -?(0|180) the pads close on 2\d mm at \((0\.\d+), -?0\.00\d\), and "
        r"both fingers have room, (\d+) mm beside where it balances, since all of the hand has "
        r"none there\.",
        first,
    )
    assert said is not None, first
    x, off = float(said[2]), float(said[3])
    assert 0.55 - x == pytest.approx(off / 1000, abs=0.002) and 8 <= off <= 22
    assert room(float(said[1]), 90, (x, 0.0, 0.021), post) > -0.005
    assert re.match(r"Straight down at yaw -?(0|180) there is no room: the ", second), second


def test_a_grip_with_no_room_for_a_finger_is_not_offered_either() -> None:
    """The answer gave its place and its width, and that a finger would come down on something. Of
    32 such grips that were taken all the same 18 were stopped on the way, and 7 held."""
    block: Box = (0.6, 0.0, 0.03), (0.09, 0.05, 0.06), 0.0
    stick: Box = (0.6, 0.052, 0.04), (0.006, 0.006, 0.08), 0.0
    cameras = scene(block, stick, eyes=(ABOVE, FRONT))
    seen, thing = replace(look(LOW), cameras=cameras), under(cameras, (0.6, 0.0, 0.06))
    assert [grip.free for grip in thing.grips] == [2]
    refused = r"a finger would come down on what stands 2\d mm to its left, up to z 0\.08\d\."
    first = measure.words(thing).split("\n")[0]
    assert re.match(
        r"no grip found here has room for all of the hand: straight down at yaw 0 " + refused, first
    ), first
    assert over.whole_hand([seen], thing) == []
    first, second = grips_told(thing)
    said = re.fullmatch(
        r"With the hand at yaw -?(0|180) the pads close on 5\d mm at \((0\.\d+), -?0\.00\d\), and "
        r"both fingers have room, [12]\d mm beside where it balances, since all of the hand has "
        r"none there\.",
        first,
    )
    assert said is not None, first
    assert room(float(said[1]), 90, (float(said[2]), 0.0, 0.04), stick) > -0.003
    assert re.fullmatch(r"Straight down at yaw 0 there is no room: " + refused, second), second


@pytest.mark.parametrize("kind", ["rim", "rim that leans", "wall", "end", "part"])
def test_nothing_is_announced_where_every_grip_is_refused(kind: str) -> None:
    """What the answer says of a rim, a wall, an open end or a part leads up to the grip there."""
    (grip,), spot = found(0).grips, np.array([0.6, 0.0, 0.04])
    grip.stuck = over.NO_ROOM + "the palm would stand in what is right over it"
    hold = measure.Hold(grip, spot, (90.0, 70.0, 90.0), ("below", "above"))
    thing = replace(found(), slope=0.35, sides=[measure.Side(0.0, 0.0)] * 4, length=0.2, width=0.2)
    if kind == "rim":
        thing.grips, thing.here = [grip], True
    elif kind == "part":
        thing.part = measure.Piece(0.02, 0.01, 0.0, 0.05, 0.03, 0.05, [hold])
    else:
        thing.along, thing.here = [hold], kind == "rim that leans"
        if kind == "end":
            thing.end = End(np.array([1.0, 0.0]), spot, spot, np.empty((0, 3)))
    first, *others = measure.words(thing).split("\n")
    assert first.startswith("no grip found here has room for all of the hand: ")
    assert not any(line.endswith(":") for line in others), others
    assert not any("With the hand" in line or "one finger in" in line for line in others), others
