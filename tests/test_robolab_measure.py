"""`measure` against scenes whose sizes are known: boxes and balls on a table, as two cameras see
them, one from over a shoulder and one from close by."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import measure, opening
from roboglot_robolab.movements.own import Own
from tests.test_robolab_verbs import Pilot, _loops_closed, looking, pixel

__all__ = ["_loops_closed"]

SHOULDER, HAND = ((-0.1, 0.45, 0.65), (0.45, 0.0, 0.0)), ((0.45, -0.1, 0.35), (0.5, 0.02, 0.0))
"""Where the two cameras are and what each looks at."""

Box = tuple[Any, ...]
"""The middle of a box, its length, width and height, its yaw in degrees, and by how much its length
points up, if it does."""
Ball = tuple[tuple[float, float, float], float]


def scene(*things: Box | Ball, eyes: Sequence[Any] = (SHOULDER, HAND)) -> dict[str, Camera]:
    """What cameras see of some things on a table at z 0, 2 m each way."""
    return {f"eye{i}": _seen(f"eye{i}", eye, things) for i, eye in enumerate(eyes)}


def _seen(name: str, eye_at: Any, things: Sequence[Box | Ball]) -> Camera:
    bare = looking(name, *eye_at)
    wide, high, f = 640, 360, 500.0
    k = np.array([[f, 0.0, wide / 2], [0.0, f, high / 2], [0.0, 0.0, 1.0]])
    u, w = np.meshgrid(np.arange(wide), np.arange(high))
    rays = np.stack(((u - wide / 2 + 0.5) / f, (w - high / 2 + 0.5) / f, np.ones(u.shape)), axis=-1)
    ways, eye = rays @ bare.pose[:3, :3].T, bare.pose[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = -eye[2] / ways[..., 2]
        on = np.abs(eye[:2] + depth[..., None] * ways[..., :2]) < 1.0
        depth = np.where((depth > 0) & on.all(axis=-1), depth, np.inf)
        for middle, size, *turn in things:
            if not turn:
                b = ways @ (np.array(middle) - eye)
                a, c = (ways * ways).sum(axis=-1), float(((np.array(middle) - eye) ** 2).sum())
                root = b * b - a * (c - size**2)  # type: ignore[operator]
                enters = np.where(root > 0, (b - np.sqrt(np.maximum(root, 0.0))) / a, np.inf)
            else:
                cos, sin = math.cos(math.radians(turn[0])), math.sin(math.radians(turn[0]))
                into = np.array([[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]])
                if len(turn) > 1:
                    cos, sin = math.cos(math.radians(turn[1])), math.sin(math.radians(turn[1]))
                    into = np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]]) @ into
                if len(turn) > 2:
                    cos, sin = math.cos(math.radians(turn[2])), math.sin(math.radians(turn[2]))
                    into = np.array([[1.0, 0.0, 0.0], [0.0, cos, sin], [0.0, -sin, cos]]) @ into
                start, go = into @ (eye - np.array(middle)), ways @ into.T
                one, two = (np.array(size) / -2 - start) / go, (np.array(size) / 2 - start) / go
                enters, leaves = (
                    np.minimum(one, two).max(axis=-1),
                    np.maximum(one, two).min(axis=-1),
                )
                enters = np.where((enters > 0) & (enters < leaves), enters, np.inf)
            depth = np.minimum(depth, enters)
    rgb = np.zeros((high, wide, 3), np.uint8)
    return Camera(name, rgb, depth.astype(np.float32), k, bare.pose)


def under(cameras: dict[str, Camera], point: Any, eye: str = "eye0") -> measure.Thing:
    """What `measure` makes of the pixel that shows a point."""
    column, row = pixel(cameras[eye], point)
    thing = measure.grow(cameras, eye, column, row)
    assert isinstance(thing, measure.Thing), thing
    return thing


def yaw_off(thing: measure.Thing, yaw: float) -> float:
    return abs((math.degrees(thing.yaw) - yaw + 90) % 180 - 90)


def box_open_above(at: Any, size: Any, yaw: float, wall: float = 0.006) -> list[Box]:
    """A floor and four walls round so much room."""
    (long, wide, high), a = size, math.radians(yaw)
    x, y = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
    middle, up = np.array([*at, 0.0]), np.array([0.0, 0.0, 1.0])
    out = [(tuple(middle + wall / 2 * up), (long, wide, wall), yaw)]
    for s in (-0.5, 0.5):
        end, side = (
            middle + high / 2 * up + s * (n + wall) * way for n, way in ((long, x), (wide, y))
        )
        out.append((tuple(end), (wall, wide + 2 * wall, high), yaw))
        out.append((tuple(side), (long + 2 * wall, wall, high), yaw))
    return out


def test_a_board_that_leans_out_of_a_box_is_no_handle_of_it() -> None:
    """It is held up by that alone and sticks out of its side, as a handle does. But a hand cannot
    close round it: it is as wide as the box is, both ways, so it is a thing of its own."""
    lean, yaw, (long, wide, thick) = math.radians(45.0), math.radians(140.0), (0.30, 0.20, 0.02)
    level = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = math.cos(lean) * level + [0.0, 0.0, math.sin(lean)]
    rim = np.array([0.52, -0.05, 0.13]) + 0.16 * level
    foot = rim - (0.13 - 0.006) / math.sin(lean) * up
    middle = (
        foot
        + long / 2 * up
        + thick / 2 * (math.cos(lean) * np.array([0.0, 0.0, 1.0]) - math.sin(lean) * level)
    )
    board = (tuple(middle), (long, wide, thick), 140.0, 45.0)
    box = box_open_above((0.52, -0.05), (0.32, 0.26, 0.13), 140.0)
    thing = under(scene(*box, board, eyes=(SHOULDER,)), middle + long / 2 * up)
    assert thing.part is None or thing.part.alone
    assert thing.length == pytest.approx(wide, abs=0.01) and thing.width < 0.12


@pytest.mark.parametrize("eye", ["eye0", "eye1"])
@pytest.mark.parametrize("yaw", [0.0, 25.0, -60.0])
def test_a_box_that_two_cameras_see_is_as_large_as_it_is_wherever_it_is_pointed_at(
    eye: str, yaw: float
) -> None:
    cameras = scene(((0.5, 0.02, 0.03), (0.12, 0.05, 0.06), yaw))
    for along in (-0.045, 0.0, 0.05):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        thing = under(cameras, (0.5 + along * c, 0.02 + along * s, 0.06), eye)
        assert thing.middle == pytest.approx([0.5, 0.02], abs=0.0015)
        assert (thing.length, thing.width) == pytest.approx((0.12, 0.05), abs=0.003)
        (grip,) = thing.grips  # its length does not go between the pads
        assert (grip.size, thing.top) == pytest.approx((0.05, 0.06), abs=0.003)
        assert thing.stands == pytest.approx(0.0, abs=0.0005) and yaw_off(thing, yaw) < 1.0
        assert grip.at == pytest.approx([0.5, 0.02], abs=0.0015)
        assert math.cos(2 * (grip.yaw - thing.yaw)) == pytest.approx(1) and abs(grip.yaw) < 1.6
        assert thing.upper is None and thing.on is None
        assert not thing.cut and thing.meets is None and not thing.round_


def test_what_one_camera_cannot_see_is_told_with_how_far_it_may_go() -> None:
    box = ((0.5, 0.0, 0.05), (0.12, 0.05, 0.1), 0.0)
    thing = under(scene(box, eyes=(SHOULDER,)), (0.5, 0.0, 0.1))
    # from over the left shoulder its right side and its far end are behind it
    ahead, back, left, right = thing.sides
    assert min(ahead.hidden, right.hidden) > 0.03 and max(back.hidden, left.hidden) < 0.004
    assert (thing.length, thing.width) == pytest.approx((0.12, 0.05), abs=0.003)
    said = measure.words(thing)
    assert re.search(
        r"Hidden, so it may go on there: up to \d+ mm beyond its end towards yaw 0; up to \d+ mm "
        r"beyond its right side\.",
        said,
    )
    # one on the other side sees them
    both = scene(box, eyes=(SHOULDER, ((0.85, -0.3, 0.5), (0.5, 0.0, 0.0))))
    assert all(side.hidden < 0.004 for side in under(both, (0.5, 0.0, 0.1)).sides)


def test_how_far_it_may_go_on_is_told_of_two_walls_with_nothing_between_them_too() -> None:
    box = (0.5, 0.0, 0.025), (0.2, 0.1, 0.05), 0.0
    walls = np.array([[x, y, 0.05] for x in np.linspace(0.4, 0.6, 41) for y in (-0.05, 0.05)])
    eyes = list(scene(box).values())
    far = measure._hidden(eyes, walls, np.array([1.0, 0.0]), 0.0)
    last = measure._hidden(eyes, walls[-1:], np.array([1.0, 0.0]), 0.0)
    assert far == pytest.approx(last) and 0.0 <= far < 0.25


def test_a_ball_is_taken_to_go_on_as_round_as_it_began_and_the_answer_says_so() -> None:
    thing = under(scene(((0.5, 0.0, 0.04), 0.04), eyes=(SHOULDER,)), (0.49, 0.01, 0.075))
    seen = np.ptp(thing.points[:, :2], axis=0).min()
    assert seen < 0.074, "one camera sees no more of it than this"
    assert (thing.length, thing.width) == pytest.approx((0.08, 0.08), abs=0.004)
    assert thing.middle == pytest.approx([0.5, 0.0], abs=0.003)
    assert "of them counted in, as if it were round" in measure.words(thing)


def test_two_things_that_meet_in_a_crease_are_two_and_the_answer_has_both() -> None:
    long, flat = (
        ((0.5, 0.0, 0.03), (0.12, 0.05, 0.06), 0.0),
        ((0.5, 0.055, 0.01), (0.1, 0.06, 0.02), 0.0),
    )
    cameras = scene(long, flat)
    thing = under(cameras, (0.5, 0.0, 0.06))
    assert (thing.length, thing.width) == pytest.approx((0.12, 0.05), abs=0.003)
    low = under(cameras, (0.5, 0.06, 0.02))
    assert (low.length, low.width, low.top) == pytest.approx((0.1, 0.06, 0.02), abs=0.003)
    for one in (thing, low):
        assert one.meets is not None and one.both is not None
        assert one.meets[1] == pytest.approx(0.025, abs=0.004)
        size, middle, ends = one.both[:2], one.both[2], one.both[3:]
        assert (*size, *ends) == pytest.approx((0.12, 0.11, 0.06, 0.0), abs=0.004)
        assert middle == pytest.approx([0.5, 0.03], abs=0.004)  # and that of neither one
        there = f"middle ({middle[0]:.3f}, {middle[1]:.3f}), z "
        assert re.search(r"with that 1\d\d by 1\d\d mm, " + re.escape(there), measure.words(one))


def test_two_things_that_touch_flush_are_one_as_the_card_says() -> None:
    cameras = scene(
        ((0.5, 0.0, 0.03), (0.06, 0.05, 0.06), 0.0), ((0.5, 0.05, 0.03), (0.06, 0.05, 0.06), 0.0)
    )
    thing = under(cameras, (0.5, 0.0, 0.06))
    assert (thing.length, thing.width) == pytest.approx((0.1, 0.06), abs=0.002)
    assert "two that touch flush are one" in measure.CARD


def test_a_thing_on_another_ends_where_it_stands() -> None:
    cameras = scene(
        ((0.5, 0.0, 0.03), (0.2, 0.16, 0.06), 10.0), ((0.5, 0.0, 0.08), (0.06, 0.04, 0.04), 40.0)
    )
    small = under(cameras, (0.5, 0.0, 0.1))
    assert (small.length, small.width) == pytest.approx((0.06, 0.04), abs=0.002)
    assert small.stands == pytest.approx(0.06, abs=0.0005) and yaw_off(small, 40.0) < 1.0
    large = under(cameras, (0.57, 0.02, 0.06))
    assert (large.length, large.width) == pytest.approx((0.2, 0.16), abs=0.003)
    assert large.stands == pytest.approx(0.0, abs=0.0005)


def test_a_handle_belongs_to_what_holds_it_up_and_what_stands_by_itself_does_not() -> None:
    body = ((0.5, 0.0, 0.05), (0.08, 0.08, 0.1), 0.0)
    handle = under(scene(body, ((0.5, 0.055, 0.06), (0.012, 0.03, 0.05), 0.0)), (0.5, 0.0, 0.1))
    assert (handle.length, handle.width) == pytest.approx((0.11, 0.08), abs=0.003)
    alone = under(scene(body, ((0.5, 0.055, 0.02), (0.012, 0.03, 0.04), 0.0)), (0.5, 0.0, 0.1))
    assert (alone.length, alone.width) == pytest.approx((0.08, 0.08), abs=0.003)


def test_the_floor_of_a_hollow_is_measured_with_the_walls_round_it() -> None:
    walls = [((0.5, y, 0.03), (0.2, 0.01, 0.06), 0.0) for y in (-0.075, 0.075)]
    walls += [((x, 0.0, 0.03), (0.01, 0.14, 0.06), 0.0) for x in (0.405, 0.595)]
    thing = under(scene(((0.5, 0.0, 0.003), (0.2, 0.16, 0.006), 0.0), *walls), (0.5, 0.0, 0.006))
    assert (thing.length, thing.width, thing.top) == pytest.approx((0.2, 0.16, 0.06), abs=0.004)
    assert thing.stands == pytest.approx(0.0, abs=0.0005)


THING: Box = ((0.5, 0.0, 0.03), (0.12, 0.04, 0.06), 0.0)
ABOVE = ((0.5, 0.02, 0.6), (0.5, 0.0, 0.0))
"""A thing whose sides go between the pads one way alone, and a camera over it."""


def beside(edge: float, wide: float, high: float) -> Box:
    """What stands so far to the right of `THING`, so wide and so high."""
    return (0.5, -0.02 - edge - wide / 2, high / 2), (0.1, wide, high), 0.0


@pytest.mark.parametrize(
    ("edge", "wide", "high", "said"),
    [
        (0.05, 0.02, 0.04, "and both fingers have room"),
        (0.025, 0.02, 0.055, "a finger would come down on what stands 2[456] mm to its right"),
        (0.014, 0.004, 0.05, "the pads would close on what stands 1[345] mm to its right"),
        (0.01, 0.06, 0.05, "a finger would come down on what stands (9|10|11) mm to its right"),
        # the hand is wider from 2 cm over its pads on, and its tips end 2 cm over the table
        (0.045, 0.03, 0.05, "and both fingers have room"),
        (0.045, 0.03, 0.09, "a finger would come down on what stands 4[456] mm to its right"),
        (0.025, 0.02, 0.028, "and both fingers have room"),
    ],
)
def test_the_answer_says_what_a_finger_of_the_open_hand_would_come_down_on(
    edge: float, wide: float, high: float, said: str
) -> None:
    cameras = scene(THING, beside(edge, wide, high), eyes=(SHOULDER, ABOVE))
    thing = under(cameras, (0.5, 0.0, 0.06))
    (grip,) = thing.grips
    assert grip.size == pytest.approx(0.04, abs=0.002) and grip.left is None
    words, up_to = measure.words(thing), ""
    start = r"With the hand at yaw 0 the pads close on 4\d mm at \(0\.50\d, -?0\.00\d\), "
    if "both" not in said:
        start = "no grip found here has room for all of the hand: straight down at yaw 0 "
        up_to = rf", up to z 0\.0{1000 * high:.0f}"
    assert re.search(start + said + up_to, words), words
    assert grip.free == (0 if "both" in said else 2)


def test_what_begins_right_beside_a_thing_and_goes_between_the_pads_is_gripped_with_it() -> None:
    body, cap = (
        ((0.5, 0.0, 0.03), (0.05, 0.05, 0.06), 0.0),
        ((0.5, 0.0, 0.066), (0.036, 0.036, 0.012), 0),
    )
    thing = under(scene(body, cap, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.072))
    assert thing.width == pytest.approx(0.036, abs=0.002), "the crease parts it from what is below"
    first = thing.grips[0]
    assert first.size == pytest.approx(0.05, abs=0.002) and first.free == 0
    assert first.at == pytest.approx([0.5, 0.0], abs=0.002)
    assert [one is not None and one.top for one in first.also] == pytest.approx(
        [0.06] * 2, abs=0.001
    )
    assert re.search(
        r"at yaw -?\d+ the pads close on (49|50|51) mm at \(0\.50\d, -?0\.00\d\), with what stands "
        r"\d mm to its left, up to z 0\.060 and \d mm to its right, up to z 0\.060, and both "
        r"fingers have room\.",
        measure.words(thing),
    )


def test_a_grip_on_a_thing_alone_comes_before_one_on_what_is_beside_it_too() -> None:
    block, slip = (
        ((0.5, 0.0, 0.03), (0.05, 0.05, 0.06), 0.0),
        ((0.5, -0.034, 0.0275), (0.05, 0.01, 0.055), 0),
    )
    alone, both = under(scene(block, slip, eyes=(ABOVE,)), (0.5, 0.0, 0.06)).grips
    assert (round(math.degrees(alone.yaw)) % 180, round(math.degrees(both.yaw)) % 180) == (90, 0)
    assert not any(alone.also) and alone.size == pytest.approx(0.05, abs=0.002)
    assert both.also[0] is None and both.also[1] is not None and both.free == 0
    # 4 mm beside it, 10 mm wide: the hand stands over the middle of the two
    assert both.size == pytest.approx(0.064, abs=0.002)
    assert both.at[1] == pytest.approx(-0.007, abs=0.002)
    # so it does where a finger over the middle of the first alone would come down on the second
    wider = (0.5, -0.04, 0.0275), (0.05, 0.022, 0.055), 0.0
    _, both = (thing := under(scene(block, wider, eyes=(ABOVE,)), (0.5, 0.0, 0.06))).grips
    assert both.size == pytest.approx(0.076, abs=0.002) and both.free == 0
    assert re.search(
        r"on 7\d mm at \(0\.500, -0\.01\d\), with what stands \d mm to its right, up to z 0\.055, "
        r"and both fingers have room\.",
        measure.words(thing),
    )
    # and where the two together do not go between the pads there is no such grip
    wide = (0.5, -0.047, 0.0275), (0.04, 0.036, 0.055), 0.0
    _, shut = under(scene(block, wide, eyes=(ABOVE,)), (0.5, 0.0, 0.06)).grips
    assert shut.free == 2 and not any(shut.also)


def test_a_finger_that_goes_where_no_camera_sees_is_told_too() -> None:
    low = ((-0.1, 0.5, 0.2), (0.5, 0.0, 0.0))
    thing = under(scene(THING, eyes=(low,)), (0.5, 0.0, 0.06))
    (grip,) = thing.grips
    assert grip.free == 1 and grip.left is None
    said = measure.words(thing)
    assert ", but no camera sees whether the finger to its right has room." in said


def test_the_yaw_with_room_for_both_fingers_comes_first() -> None:
    block = (0.5, 0.0, 0.03), (0.06, 0.05, 0.06), 0.0
    wall = (0.5, -0.06, 0.04), (0.2, 0.02, 0.08), 0.0
    free = under(scene(block, eyes=(ABOVE,)), (0.5, 0.0, 0.06))
    assert [round(math.degrees(grip.yaw)) % 180 for grip in free.grips] == [0, 90]
    shut = under(scene(block, wall, eyes=(ABOVE,)), (0.5, 0.0, 0.06))
    assert [round(math.degrees(grip.yaw)) % 180 for grip in shut.grips] == [90, 0]
    assert [grip.free for grip in shut.grips] == [0, 2]
    first, second = (line for line in measure.words(shut).splitlines() if " at yaw " in line)
    assert first.endswith("and both fingers have room.") and "at yaw 90 " in first
    assert second.startswith("Straight down at yaw 0 there is no room: a finger would come down ")


def test_the_hand_itself_is_not_in_its_own_way() -> None:
    fingers = [((0.5, y, 0.12), (0.02, 0.012, 0.09), 0.0) for y in (-0.048, 0.048)]
    cameras = scene(THING, *fingers, eyes=(((0.1, 0.0, 0.3), (0.5, 0.0, 0.0)),))
    column, row = pixel(cameras["eye0"], (0.45, 0.0, 0.06))
    mount = np.eye(4)
    mount[:3, :3], mount[:3, 3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], (0.5, 0.0, 0.25)
    own = Own(np.array([(0.5, 0.0, 0.5), (0.5, 0.0, 0.4)]), mount, 0.16, holds=False)
    for arm, free in ((None, 2), (own, 0)):
        thing = measure.grow(cameras, "eye0", column, row, arm)
        assert isinstance(thing, measure.Thing)
        assert thing.grips[-1].free == free, "over where it balances, which comes last"


def straight_down(yaw: float) -> Own:
    """The arm with its hand pointing down beside the scene."""
    a, at = math.radians(yaw), (0.2, 0.3, 0.3)
    down, left = np.array([0.0, 0.0, -1.0]), np.array([-math.sin(a), math.cos(a), 0.0])
    mount = np.eye(4)
    mount[:3, :3], mount[:3, 3] = np.column_stack((down, left, np.cross(down, left))), at
    return Own(np.array([(0.2, 0.3, 0.6), at]), mount, 0.16, holds=False)


@pytest.mark.parametrize(
    ("hand", "yaw", "side"),
    [(0, 0, "right"), (80, 0, "right"), (170, 180, "left"), (-100, 180, "left")],
)
def test_a_grip_goes_by_that_one_of_its_two_yaws_to_which_the_hand_has_less_to_turn(
    hand: float, yaw: float, side: str
) -> None:
    cameras = scene(THING, beside(0.025, 0.02, 0.04), eyes=(SHOULDER, ABOVE))
    column, row = pixel(cameras["eye0"], (0.5, 0.0, 0.06))
    thing = measure.grow(cameras, "eye0", column, row, straight_down(hand))
    assert isinstance(thing, measure.Thing)
    said = next(line for line in measure.words(thing).splitlines() if "With the hand" in line)
    named = re.search(r"With the hand at yaw (-?\d+) the pads", said)
    assert named is not None and abs((int(named[1]) - yaw + 180) % 360 - 180) <= 1
    assert f"mm to its {side}, up to" in said


@pytest.mark.parametrize("point", [(0.46, 0.02, 0.1), (0.5, 0.03, 0.05)])
def test_the_pads_close_on_the_upper_part_where_the_whole_is_too_wide(point: Any) -> None:
    body = (0.5, 0.0, 0.05), (0.1, 0.095, 0.1), 0.0
    cap = (0.51, 0.0, 0.11), (0.05, 0.03, 0.02), 20.0
    assert not under(scene(body), point if point[2] == 0.1 else (0.5, 0.0475, 0.05)).grips
    thing = under(scene(body, cap), point if point[2] == 0.1 else (0.5, 0.0475, 0.05))
    assert (thing.length, thing.width, thing.top) == pytest.approx((0.1, 0.095, 0.1), abs=0.003)
    assert thing.on == pytest.approx(0.12, abs=0.0005) and thing.meets is None
    said = measure.words(thing)
    assert "Something stands on it, a part of it or another thing, up to z 0.120." in said
    assert re.search(r"The top 3 cm of that are 5\d by 3\d mm, wider from z 0.10\d down\.", said)
    grip = thing.grips[0]
    assert (grip.size, *grip.at) == pytest.approx((0.03, 0.51, 0.0), abs=0.003)
    assert round(math.degrees(grip.yaw)) % 180 == pytest.approx(20, abs=2)


def test_what_goes_between_the_pads_itself_is_gripped_itself_whatever_stands_on_it() -> None:
    body = (0.5, 0.0, 0.05), (0.06, 0.05, 0.1), 0.0
    thing = under(scene(body, ((0.5, 0.0, 0.115), (0.02, 0.03, 0.03), 0.0)), (0.48, 0.0, 0.1))
    grip = thing.grips[0]
    assert (grip.size, *grip.at) == pytest.approx((0.05, 0.5, 0.0), abs=0.003)
    assert thing.on == pytest.approx(0.13, abs=0.0005) and not thing.of_that
    said = measure.words(thing)
    assert "Something stands on it, a part of it or another thing, up to z 0.130." in said
    assert "The top 3 cm" not in said


def test_what_sticks_out_over_the_edge_of_a_wide_thing_is_gripped_out_there() -> None:
    body, stick = (0.2, 0.2, 0.06), (0.23, 0.02, 0.012)
    both = ((0.5, 0.0, 0.03), body, 0.0), ((0.555, 0.0, 0.103), stick, 0.0, 20.0)
    thing = under(scene(*both, eyes=(SHOULDER, ABOVE)), (0.45, 0.05, 0.06))
    grip = thing.grips[0]
    assert thing.of_that and (grip.size, *grip.at) == pytest.approx((0.02, 0.62, 0.0), abs=0.003)
    # between those pads is nothing of the wide one
    assert np.abs(thing.points[:, 0] - grip.at[0]).min() > measure.PAD_M
    thing.slides = math.radians(41)
    said = measure.words(thing)
    assert "Left out: a grip from above on sides that lean in by 41 degrees" in said
    assert "would only meet" not in said


def test_a_thin_thing_on_a_wide_round_one_is_not_told_from_it_and_the_answer_says_so() -> None:
    dome = (0.5, 0.0, -0.25), 0.3  # 33 cm wide on the table and 5 cm high
    thin, thick = (((0.5, 0.0, z - 0.01), (0.04, 0.02, 0.02), 30.0) for z in (0.0515, 0.056))
    thing = under(scene(dome, thin), (0.5, 0.0, 0.0515))
    assert min(thing.length, thing.width) > 0.3 and not thing.grips
    assert (
        "From above it is too wide for the open hand, 85 mm: to hold it by a rim, a wall or a "
        "handle, point at that. If the pixel is on something under 3 mm thin that lies on it, "
        "depth may not part the two" in measure.words(thing)
    )
    alone = under(scene(dome, thick), (0.5, 0.0, 0.056))
    assert (alone.length, alone.width) == pytest.approx((0.04, 0.02), abs=0.01)


def test_a_handle_that_rises_over_what_holds_it_is_what_the_pads_close_on() -> None:
    body = (0.5, 0.0, 0.0275), (0.12, 0.11, 0.055), 0.0
    handle = (0.5, 0.075, 0.07), (0.02, 0.06, 0.04), 0.0
    thing = under(scene(body, handle, eyes=(SHOULDER, ABOVE)), (0.47, -0.02, 0.055))
    assert (thing.length, thing.top) == pytest.approx((0.16, 0.09), abs=0.003)
    assert thing.upper == pytest.approx((0.06, 0.02, 0.055), abs=0.003) and thing.on is None
    first, second = thing.grips
    assert (first.size, second.size) == pytest.approx((0.02, 0.06), abs=0.003)
    assert first.at == pytest.approx([0.5, 0.075], abs=0.002)
    assert round(math.degrees(first.yaw)) % 180 == 90
    said = measure.words(thing)
    assert re.search(r"The top 3 cm are \d+ by \d+ mm, wider from z 0.05\d down\.", said)
    assert "With the hand at yaw 90 the pads close on 20 mm at (0.500, 0.075), " in said


def test_a_long_thing_is_gripped_where_it_should_balance_which_is_nearer_to_its_wide_end() -> None:
    shaft = (0.5, 0.0, 0.01), (0.2, 0.02, 0.02), 0.0
    head = (0.62, 0.0, 0.01), (0.04, 0.08, 0.02), 0.0
    thing = under(scene(shaft, head, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.02))
    assert thing.middle == pytest.approx([0.52, 0.0], abs=0.002)
    # as flat as it is it balances at 0.553, and were it round at 0.591
    assert thing.balance == pytest.approx(0.0538, abs=0.005)
    (grip,) = thing.grips
    assert (grip.size, *grip.at) == pytest.approx((0.02, 0.574, 0.0), abs=0.005)
    assert re.search(
        r"By its width all along it should balance at \(0\.57\d, -?0\.00\d\), 5\d mm from its "
        r"middle towards yaw 0\.",
        measure.words(thing),
    )
    plain = under(scene(shaft, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.02))
    assert plain.balance == 0.0 and "balance" not in measure.words(plain)
    assert plain.grips[0].at == pytest.approx([0.5, 0.0], abs=0.002)


@pytest.mark.parametrize(("wide", "told"), [(0.036, 0.0), (0.05, 0.03)])
def test_where_a_long_thing_should_balance_is_told_only_far_from_its_middle(
    wide: float, told: float
) -> None:
    shaft = (0.5, 0.0, 0.01), (0.2, 0.02, 0.02), 0.0
    head = (0.58, 0.0, 0.01), (0.04, wide, 0.02), 0.0
    thing = under(scene(shaft, head, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.02))
    # by its width it balances 18 mm beside its middle, which says nothing, and 30 mm
    assert thing.balance == pytest.approx(told, abs=0.004)
    assert thing.grips[0].at == pytest.approx([0.5 + told, 0.0], abs=0.004)
    assert ("it should balance at" in measure.words(thing)) == bool(told)


SHAFT: Box = ((0.5, 0.0, 0.01), (0.2, 0.025, 0.02), 0.0)


@pytest.mark.parametrize("on_head", [False, True])
@pytest.mark.parametrize("step", [-0.009, -0.004, 0.004, 0.009])
def test_a_wider_end_across_a_step_is_counted_in_whichever_of_the_two_is_pointed_at(
    step: float, on_head: bool
) -> None:
    high = 0.02 + step
    head = (0.62, 0.01, high / 2), (0.04, 0.12, high), 0.0
    point = (0.62, 0.04, high) if on_head else (0.45, 0.0, 0.02)
    thing = under(scene(SHAFT, head, eyes=(SHOULDER, ABOVE)), point)
    assert (thing.length, thing.width) == pytest.approx((0.24, 0.12), abs=0.003)
    assert thing.middle == pytest.approx([0.52, 0.01], abs=0.003) and yaw_off(thing, 0.0) < 1.0
    assert (thing.stands, thing.top) == pytest.approx((0.0, max(0.02, high)), abs=0.001)
    # by its width all along it balances at 0.583, and the shaft alone at 0.5
    ahead = math.cos(thing.yaw)
    assert thing.middle[0] + ahead * thing.balance == pytest.approx(0.583, abs=0.005)
    assert (thing.grips[0].size, thing.grips[0].at[0]) == pytest.approx((0.025, 0.583), abs=0.005)
    assert thing.head is not None
    assert (thing.head[0][2], *thing.head[1:]) == pytest.approx((high, 0.04, 0.12), abs=0.005)
    assert thing.head[0][0] == pytest.approx(0.6, abs=0.004)
    said = measure.words(thing)
    assert re.search(
        r"Its wider end, \d\d by 1[12]\d mm from \(0\.(59|60)\d, \S+ 0\.0\d\d\) on, lies across "
        r"a step and is counted in\.",
        said,
    )
    assert "something begins right beside it" not in said


@pytest.mark.parametrize(
    "others",
    [
        pytest.param(
            [
                ((0.62, 0.02, 0.012), (0.04, 0.12, 0.024), 0.0),
                ((0.56, 0.05, 0.012), (0.1, 0.06, 0.024), 0.0),
            ],
            id="round its end and along its side",
        ),
        pytest.param([((0.64, 0.0, 0.012), (0.06, 0.1, 0.024), 0.0)], id="with a gap between"),
        pytest.param([((0.625, 0.0, 0.012), (0.05, 0.26, 0.024), 0.0)], id="longer than it is"),
        pytest.param([((0.62, 0.035, 0.012), (0.04, 0.08, 0.024), 0.0)], id="not all over its end"),
        pytest.param([((0.65, 0.0, 0.012), (0.1, 0.03, 0.024), 0.0)], id="hardly any wider"),
        pytest.param([((0.62, 0.0, 0.03), (0.04, 0.12, 0.06), 0.0)], id="much higher"),
    ],
)
def test_what_lies_beside_a_long_thing_is_none_of_it(others: list[Box]) -> None:
    thing = under(scene(SHAFT, *others, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.02))
    assert (thing.length, thing.width) == pytest.approx((0.2, 0.025), abs=0.007)
    assert "counted in" not in measure.words(thing)


def test_a_step_of_5_mm_parts_two_things_though_a_wider_look_would_not_see_it() -> None:
    shaft, wide = (
        ((0.5, 0.0, 0.01), (0.2, 0.02, 0.02), 0.0),
        ((0.42, 0.0, 0.01), (0.04, 0.06, 0.02), 0.0),
    )
    # it goes on out of what is looked at first, as the stick of a wider end would, and is none
    other = (0.65, 0.0, 0.0125), (0.1, 0.03, 0.025), 0.0
    thing = under(scene(shaft, wide, other, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.02))
    assert (thing.length, thing.width) == pytest.approx((0.2, 0.06), abs=0.004)
    assert thing.meets is not None and thing.balance == 0.0


def test_two_walls_that_meet_are_no_stick_with_a_wider_end() -> None:
    wall = (0.5, 0.0, 0.05), (0.2, 0.014, 0.1), 0.0
    across = (0.61, 0.0, 0.053), (0.02, 0.15, 0.106), 0.0
    thing = under(scene(wall, across, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.1))
    assert (thing.length, thing.width) == pytest.approx((0.2, 0.014), abs=0.006)
    assert "counted in" not in measure.words(thing)


def test_what_is_no_wider_than_the_other_end_of_a_long_thing_is_no_wider_end() -> None:
    grip = (0.43, 0.0, 0.01), (0.06, 0.05, 0.02), 0.0
    neck = (0.53, 0.0, 0.01), (0.14, 0.02, 0.02), 0.0
    cube = (0.62, 0.0, 0.013), (0.04, 0.044, 0.026), 0.0  # over twice as wide as the neck
    thing = under(scene(grip, neck, cube, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.02))
    assert (thing.length, thing.width) == pytest.approx((0.2, 0.05), abs=0.004)
    assert "counted in" not in measure.words(thing)


@pytest.mark.parametrize("step", [0.0, -0.006, 0.006])
def test_what_balances_in_its_wide_end_is_gripped_right_beside_that_and_told_so(
    step: float,
) -> None:
    high = 0.02 + step
    plate = (0.67, 0.0, high / 2), (0.14, 0.14, high), 0.0
    thing = under(scene(SHAFT, plate, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.02))
    assert (thing.length, thing.width) == pytest.approx((0.34, 0.14), abs=0.005)
    # by its width all along it balances 5 cm within the plate, which no hand closes on
    at = thing.middle[0] + math.cos(thing.yaw) * thing.balance
    assert at == pytest.approx(0.655, abs=0.005)
    (grip,) = thing.grips
    assert grip.size == pytest.approx(0.025, abs=0.003) and grip.free == 0
    assert 0.57 < grip.at[0] < 0.59 and grip.aside == pytest.approx(at - grip.at[0], abs=0.001)
    assert re.search(
        r"both fingers have room, [78]\d mm beside where it balances, since it is too wide for the "
        r"hand there\.",
        measure.words(thing),
    )


def test_where_something_begins_at_the_end_of_a_long_thing_no_balance_is_told() -> None:
    shaft = (0.5, 0.0, 0.01), (0.2, 0.02, 0.02), 0.0
    wide = (0.42, 0.0, 0.01), (0.04, 0.06, 0.02), 0.0
    head = (0.625, 0.0, 0.03), (0.05, 0.1, 0.06), 0.0  # it meets the shaft in a crease
    point = (0.5, 0.0, 0.02)
    alone = under(scene(shaft, wide, eyes=(SHOULDER, ABOVE)), point)
    assert alone.balance < -0.015 and "it should balance at" in measure.words(alone)
    thing = under(scene(shaft, wide, head, eyes=(SHOULDER, ABOVE)), point)
    assert thing.meets is not None and thing.meets[0] == pytest.approx(0.6, abs=0.01)
    # with the head it balances beyond that end, and without it on the other side of the middle
    assert thing.balance == 0.0 and "balance" not in measure.words(thing)
    assert thing.grips and thing.grips[0].free == 0
    # what begins beside it, and not at an end, does not count
    other = (0.52, 0.04, 0.03), (0.06, 0.06, 0.06), 0.0
    beside = under(scene(shaft, wide, other, eyes=(SHOULDER, ABOVE)), point)
    assert beside.meets is not None and beside.balance < -0.015
    # but where something goes on beyond the other end too, it may balance over there
    along = (0.52, -0.03, 0.0125), (0.1, 0.04, 0.025), 0.0
    on = (0.65, 0.0, 0.007), (0.1, 0.03, 0.014), 0.0
    longer = under(scene(shaft, wide, along, on, eyes=(SHOULDER, ABOVE)), point)
    assert longer.meets is not None and longer.meets[0] < 0.56
    assert longer.balance == 0.0 and "balance" not in measure.words(longer)
    # it is gripped as near to the middle of its box as a finger has room beside the other
    assert longer.grips[0].at[0] == pytest.approx(0.457, abs=0.004)
    # and of a grip that is beside that point, since the sides widen there, that is not said either
    handle = (0.5, 0.0, 0.01), (0.16, 0.012, 0.02), 0.0
    wedge = (0.6, 0.0, 0.01), (0.05, 0.05, 0.02), 45.0
    block = (0.66, 0.0, 0.03), (0.06, 0.08, 0.06), 0.0
    tool = under(scene(handle, wedge, block, eyes=(SHOULDER, ABOVE)), (0.47, 0.0, 0.02))
    assert tool.meets is not None and tool.meets[0] == pytest.approx(0.63, abs=0.01)
    assert tool.grips[0].at[0] == pytest.approx(0.56, abs=0.006)
    assert "balance" not in measure.words(tool)


def test_a_long_thing_is_gripped_beside_where_it_balances_if_its_sides_widen_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = (0.5, 0.0, 0.01), (0.16, 0.012, 0.02), 0.0
    head = (0.6, 0.0, 0.01), (0.05, 0.05, 0.02), 45.0  # its corner is at 0.565
    cameras = scene(handle, head, eyes=(SHOULDER, ABOVE))
    thing = under(cameras, (0.47, 0.0, 0.02))
    # it should balance at 0.572, where 22 mm of pads reach from 12 mm of handle to 36 of head
    assert thing.middle[0] + thing.balance == pytest.approx(0.572, abs=0.004)
    (grip,) = thing.grips
    assert (grip.at[0], grip.size) == pytest.approx((0.56, 0.018), abs=0.006)
    assert not grip.widens and grip.aside == pytest.approx(0.01, abs=0.001)
    said = measure.words(thing)
    assert ", and both fingers have room, 10 mm beside where it balances, since its sides " in said
    assert "so the pads may slide off along it" not in said
    # with no such place as near as pads go it is gripped where it balances, and the answer says so
    monkeypatch.setattr(measure, "FARTHER_M", 0.0)
    thing = under(cameras, (0.47, 0.0, 0.02))
    (grip,) = thing.grips
    assert grip.widens and not grip.aside and grip.at[0] == pytest.approx(0.572, abs=0.004)
    said = measure.words(thing)
    assert "room.\nIts sides widen there, so the pads may slide off along it." in said


def test_a_place_with_room_where_the_sides_widen_is_named_only_if_there_is_no_other() -> None:
    def across(on: float, wide: float = 0.0) -> measure.Grip:
        at = np.array([on, 0.0])
        met = measure.Beside(0.01, 0.1) if abs(on) < 0.02 else None
        return measure.Grip(0.0, 0.03, at, at, 0.1, 0.08, met, aside=abs(on), widens=on > wide)

    even = measure._farther(across, 0.0, 0.1)
    assert even is not None and even.at[0] == pytest.approx(-0.028) and not even.widens
    slides = measure._farther(lambda on: across(on, -1.0), 0.0, 0.1)
    assert slides is not None and slides.at[0] == pytest.approx(0.028) and slides.widens


def test_where_a_finger_has_no_room_the_nearest_place_along_a_long_thing_is_named_first() -> None:
    bar = (0.5, 0.0, 0.015), (0.24, 0.03, 0.03), 0.0
    post = (0.49, 0.055, 0.04), (0.02, 0.03, 0.08), 0.0
    thing = under(scene(bar, post, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.03))
    beside, balanced = thing.grips
    assert balanced.at == pytest.approx([0.5, 0.0], abs=0.003) and balanced.free == 2
    # the post ends at 0.5, and half the hand's 38 mm have to go beside it: the nearer side
    assert beside.at[0] == pytest.approx(0.5 + beside.aside, abs=0.003) and beside.free == 0
    assert 0.019 <= beside.aside < 0.026 and beside.size == pytest.approx(0.03, abs=0.003)
    assert re.search(
        r"mm at \(0\.5\d\d, -?0\.00\d\), and both fingers have room, \d\d mm beside where it "
        r"balances, since they have none there\.",
        measure.words(thing),
    )
    # where there is no such place, or where there is room, one place is enough
    wall = (0.5, 0.055, 0.04), (0.24, 0.03, 0.08), 0.0
    for more, free in (((wall,), 2), ((), 0)):
        (only,) = under(scene(bar, *more, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.03)).grips
        assert only.free == free and not only.aside


@pytest.mark.parametrize(("inner", "at"), [(0.005, -0.003), (-0.01, 0.068)])
def test_room_is_looked_for_towards_a_long_things_middle_first(inner: float, at: float) -> None:
    def across(on: float) -> measure.Grip:
        """Room begins 2 cm on from the balance towards the heavy end, and somewhere before it."""
        met = None if on > 0.0599 or on < inner + 0.0001 else measure.Beside(0.01, 0.1)
        return measure.Grip(0.0, 0.03, np.zeros(2), np.array([on, 0.0]), 0.1, 0.08, met)

    grip = measure._farther(across, 0.04, 0.1)
    # 35 mm on is near enough to come before 20 on the heavy side, and 50 is not
    assert grip is not None and grip.at[0] == pytest.approx(at)


def test_the_hand_is_held_higher_where_what_is_in_a_fingers_way_ends_well_under_the_top() -> None:
    bar, turned = ((0.5, 0.0, 0.03), (0.24, 0.03, 0.06), 0.0), (0.24, 0.0424, 0.0424)
    eyes = SHOULDER, ABOVE

    def blocks(high: float) -> list[Box]:
        return [((0.5, y, high / 2), (0.24, 0.03, high), 0.0) for y in (-0.055, 0.055)]

    thing = under(scene(bar, *blocks(0.04), eyes=eyes), (0.45, 0.0, 0.06))
    (grip,) = thing.grips
    assert grip.free == 0 and grip.at == pytest.approx([0.5, 0.0], abs=0.003)
    # its fingertips, 19 mm under the tool point, pass 3 mm over what stands there
    assert grip.z == pytest.approx(0.062, abs=0.001)
    assert re.search(
        r"and both fingers have room\. That is with the tool point at z 0\.06[12] and no lower, "
        r"over what stands 2\d mm to its left, up to z 0\.040 and 2\d mm to its right, up to z "
        r"0\.040: the ends of the pads hold its top 1[678] mm\.",
        measure.words(thing),
    )
    # not where hardly any of it would be between the pads, nor where its sides widen at their ends
    ridge = (0.5, 0.0, 0.03), turned, 0.0, 0.0, 45.0
    for what, high in ((bar, 0.055), (ridge, 0.04)):
        (low,) = under(scene(what, *blocks(high), eyes=eyes), (0.45, 0.0, 0.06)).grips
        assert low.free == 2 and low.z == pytest.approx(0.04, abs=0.002)
    # and what is under it, wider and still between the pads as they go, is left alone
    foot, cap = (
        ((0.5, 0.0, 0.03), (0.05, 0.05, 0.06), 0.0),
        ((0.5, 0.0, 0.07), (0.036, 0.036, 0.02), 0.0),
    )
    first = under(scene(foot, cap, eyes=eyes), (0.5, 0.0, 0.08)).grips[0]
    assert first.size == pytest.approx(0.036, abs=0.002) and not any(first.also)


def test_sides_that_lean_in_come_after_upright_ones_and_are_told_with_where_they_stand() -> None:
    body = (0.5, 0.0, 0.05), (0.07, 0.07, 0.1), 0.0
    gable = (0.5, 0.0, 0.1), (0.0495, 0.07, 0.0495), 90.0, 45.0  # a square bar on its edge
    thing = under(scene(body, gable, eyes=(SHOULDER, ABOVE)), (0.5, 0.01, 0.125))
    assert (thing.length, thing.width, thing.top) == pytest.approx((0.07, 0.07, 0.135), abs=0.003)
    upright, steep = thing.grips
    assert (upright.size, steep.size) == pytest.approx((0.07, 0.06), abs=0.003)
    assert abs(round(math.degrees(upright.yaw))) == 90 and upright.leans is None
    lean = steep.leans
    assert lean is not None and lean.upright is not None
    assert math.degrees(lean.by) == pytest.approx(45, abs=3)
    assert (lean.upright, lean.size) == pytest.approx((0.1, 0.07), abs=0.004)
    said = measure.words(thing)
    assert re.search(
        r"Its sides lean in there by 4\d degrees, so the pads may slide off upwards: upright from "
        r"z 0\.(09|10)\d down, (6[7-9]|7[0-3]) mm apart\.",
        said,
    )
    assert said.count("lean in") == 1


@pytest.mark.parametrize("neck", [0.012, 0.024])
def test_a_shoulder_is_no_side_that_leans(neck: float) -> None:
    body = (0.5, 0.0, 0.05), (0.07, 0.06, 0.1), 0.0
    cap = (0.5, 0.0, 0.1 + neck / 2), (0.03, 0.03, neck), 0.0
    thing = under(scene(body, cap, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.1 + neck))
    assert thing.grips and all(grip.leans is None for grip in thing.grips)


def test_a_ball_that_is_gripped_far_over_its_middle_is_told_to_lean_in_and_a_small_one_not() -> (
    None
):
    large = under(scene(((0.5, 0.0, 0.035), 0.035), eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.07))
    lean = large.grips[0].leans
    assert lean is not None and lean.upright == pytest.approx(0.044, abs=0.005)
    small = under(scene(((0.5, 0.0, 0.024), 0.024), eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.048))
    assert small.grips and all(grip.leans is None for grip in small.grips)


def test_a_long_thing_that_leans_is_gripped_at_the_height_it_has_there() -> None:
    lean = (0.5, 0.0, 0.05), (0.2, 0.03, 0.02), 0.0, 20.0
    thing = under(scene(lean, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.0606))
    assert thing.top == pytest.approx(0.0936, abs=0.002) and thing.upper is None
    (grip,) = thing.grips
    # the middle one of the pads' 22 mm is as high as the thing there, their edges 4 mm more or less
    assert (grip.size, grip.top) == pytest.approx((0.03, 0.0646), abs=0.002)
    assert grip.at == pytest.approx([0.5, 0.0], abs=0.004)
    assert re.search(
        r"mm at \(0\.\d+, -?0\.\d+\), top z 0\.06\d there, and both", measure.words(thing)
    )


def test_what_is_too_wide_is_gripped_by_what_the_pixel_is_on_where_that_goes() -> None:
    walls = [((0.5, y, 0.03), (0.2, 0.01, 0.06), 0.0) for y in (-0.075, 0.075)]
    walls += [((x, 0.0, 0.03), (0.01, 0.14, 0.06), 0.0) for x in (0.405, 0.595)]
    bar = (0.5, 0.0, 0.0525), (0.02, 0.14, 0.015), 0.0
    floor = (0.5, 0.0, 0.003), (0.2, 0.16, 0.006), 0.0
    cameras = scene(floor, bar, *walls, eyes=(SHOULDER, ABOVE))
    thing = under(cameras, (0.5, 0.01, 0.06))
    assert (thing.length, thing.width) == pytest.approx((0.2, 0.16), abs=0.004) and thing.here
    (grip,) = thing.grips
    assert (grip.size, *grip.at) == pytest.approx((0.02, 0.5, 0.01), abs=0.003)
    assert round(math.degrees(grip.yaw)) % 180 == pytest.approx(90, abs=4) and grip.free == 0
    assert (
        "From above it is too wide for the open hand, 85 mm, but not where the pixel is, on a rim, "
        "a wall or a handle:\nWith the hand at yaw " in measure.words(thing)
    )
    # the floor inside goes nowhere between the pads
    assert not under(cameras, (0.47, 0.0, 0.006)).grips


def ring(lean: float, high: float, sides: int = 12, thick: float = 0.005) -> list[Box]:
    """A ring of so many walls, so thick, whose tops lean out by so many degrees, are 7 cm from the
    middle and so high."""
    out, up = math.sin(math.radians(lean)), math.cos(math.radians(lean))
    long, wide = high / up, 0.14 * math.tan(math.pi / sides) + 0.002
    far, turns = 0.07 - long / 2 * out, [math.tau * i / sides for i in range(sides)]
    return [
        (
            (0.5 + far * math.cos(a), far * math.sin(a), high / 2),
            (long, wide, thick),
            math.degrees(a),
            90.0 - lean,
        )
        for a in turns
    ]


@pytest.mark.parametrize(
    ("high", "leans", "under_mm"), [(0.07, 20, 20), (0.05, 19, 15), (0.043, 11, 13), (0.04, 6, 13)]
)
@pytest.mark.parametrize("side", [-1, 1])
def test_a_hand_leans_along_a_wall_and_goes_less_deep_where_that_gives_it_room(
    high: float, leans: int, under_mm: int, side: int
) -> None:
    # of the nearer side the one camera sees the top alone: it leans as the rest of the ring does
    thing = under(scene(*ring(20.0, high), eyes=(SHOULDER,)), (0.5, side * 0.07, high))
    assert thing.here and thing.slope is not None and thing.along and not thing.grips
    assert math.degrees(thing.slope) == pytest.approx(20, abs=2)
    yaw, pitch, roll = thing.along[0].angles  # in over the rim, with one finger under the wall
    assert (yaw, pitch, abs(roll)) == pytest.approx((-90 * side, 90 - leans, 90), abs=2.1)
    deep = under_mm / 1000
    middle = 0.07 - deep * math.tan(math.radians(20))  # of the wall, so far under its top
    assert thing.along[0].at == pytest.approx([0.5, side * middle, high - deep], abs=0.003)
    a = math.radians(pitch)
    low = thing.along[0].at[2] - measure.v.TIP_M * math.sin(a) - measure.OPEN_M / 2 * math.cos(a)
    assert low >= 0.0025 and (low < 0.005 or high == 0.07)  # and no higher than it has to be
    said = re.search(
        r"on a rim, a wall or a handle\. That leans (\d+) degrees off upright, and the hand(.*):\n"
        r"With the hand at pitch (\d+), yaw (-?\d+), roll (-?\d+) the pads close on \d+ mm at "
        r"\((.*?)\), (?:and|but) ",
        measure.words(thing),
    )
    assert said is not None, measure.words(thing)
    slope, how, *angles, at = said.groups()
    assert int(slope) == pytest.approx(20, abs=2)
    assert [int(a) for a in angles] == pytest.approx([pitch, yaw, roll], abs=0.51)
    assert [float(x) for x in at.split(", ")] == pytest.approx(thing.along[0].at, abs=0.0006)
    less = math.degrees(thing.slope) - 90 + pitch
    off = f", for its room, {less:.0f} degrees less, so the pads may slide off"
    assert how == (" along it" if leans > 14 else off)


def lying(yaw: float, tilt: float, far: float, long: float, sides: int = 16) -> list[Box]:
    """A tube on its side, 4 mm thick, so far from its axis to its outer side and so long, whose
    axis is so far off level, as that of one that lies on its handle."""
    (c, s), (up, down) = ((math.cos(a), math.sin(a)) for a in map(math.radians, (yaw, tilt)))
    wide, middle = 2 * far * math.tan(math.pi / sides), far * up + long / 2 * down
    walls = []
    for i in range(sides):
        a = math.tau * i / sides
        side, over = -(far - 0.002) * math.sin(a), (far - 0.002) * math.cos(a)
        at = 0.5 - over * down * c - side * s, side * c - over * down * s, middle + over * up
        walls.append((at, (long, wide, 0.004), yaw, tilt, math.degrees(a)))
    return walls


def end(yaw: float, tilt: float, far: float, long: float, by: int, sides: int = 16) -> list[Box]:
    """What closes that tube at its one end or the other, by 1 or -1."""
    (c, s), (up, down) = ((math.cos(a), math.sin(a)) for a in map(math.radians, (yaw, tilt)))
    off = by * (long / 2 - 0.002)
    at = 0.5 + off * up * c, off * up * s, far * up + (long / 2 + off) * down
    size = 0.004, 2 * far - 0.002, 2 * far * math.tan(math.pi / sides)
    return [(at, size, yaw, tilt, 360.0 * i / sides) for i in range(sides // 2)]


@pytest.mark.parametrize("yaw", [-30, 40, 110])
def test_what_is_round_and_lies_is_gripped_from_above_and_not_as_a_wall(yaw: int) -> None:
    # its top slants, and of a thin wall that leans so the pads would close on 3 mm
    can = [
        *lying(yaw, 17.0, 0.05, 0.072),
        *(b for by in (-1, 1) for b in end(yaw, 17.0, 0.05, 0.072, by)),
    ]
    thing = under(scene(*can), (0.5, 0.0, 0.11))
    assert not thing.here and (thing.end is not None or not thing.along)
    assert thing.end is None or not thing.end.seen  # its lower end leans in under its edge
    assert thing.slides or any(0.065 < one.size < 0.085 and one.free < 2 for one in thing.grips)
    assert "off upright" not in measure.words(thing)


def hollow(yaw: float, far: float = 0.046, long: float = 0.09) -> list[Box]:
    """One that lies with its open end towards a yaw, 8 degrees up, and its foot the other way."""
    return [*lying(yaw, 8.0, far, long), *end(yaw, 8.0, far, long, -1)]


@pytest.mark.parametrize(("yaw", "inside"), [(143, False), (100, False), (175, True)])
def test_what_lies_hollow_is_taken_by_the_upper_wall_at_its_open_end(
    yaw: int, inside: bool
) -> None:
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    point = (0.5 + 0.02 * c, 0.02 * s, 0.012) if inside else (0.5, 0.0, 0.0975)
    thing = under(scene(*hollow(yaw), eyes=(SHOULDER, ABOVE)), point)
    assert thing.end is not None and thing.end.seen and not thing.grips
    assert float(thing.end.out @ [c, s]) > math.cos(math.radians(4))
    # 22 mm in from the rim, in the middle of the wall's thickness
    up, down = math.cos(math.radians(8)), math.sin(math.radians(8))
    rim = 0.045 * up - 0.046 * down
    deep, high = rim - 0.022, 2 * 0.046 * up + 0.09 * down - 0.022 * down / up - 0.002
    assert thing.along[0].at == pytest.approx([0.5 + deep * c, deep * s, high], abs=0.003)
    turned, pitch, roll = thing.along[0].angles
    assert (pitch, abs(roll)) == pytest.approx((55, 90), abs=0.1) and thing.along[0].grip.free == 0
    assert math.cos(math.radians(turned - yaw)) < -math.cos(math.radians(4))  # into it
    foot = thing.end.foot - [0.5 - rim * c, -rim * s]  # its lower edge, and rather too far out
    assert -0.015 < float(foot @ [c, s]) < 0.0 and abs(float(foot @ [-s, c])) < 0.004
    looks = round(math.degrees(math.atan2(*thing.end.out[::-1])))
    said = measure.words(thing)
    assert (
        f"It lies with an open end towards yaw {looks}: hold it by the upper wall there, one "
        f"finger in the opening. The foot, at its other end: ({thing.end.foot[0]:.3f}, "
    ) in said
    assert "z 0.000.\nWith the hand at pitch 55, yaw " in said and "too wide" not in said


def test_an_open_end_that_no_camera_sees_is_told_as_one_that_may_be() -> None:
    thing = under(scene(*hollow(-37), eyes=(SHOULDER,)), (0.5, 0.0, 0.0975))
    assert thing.end is not None and not thing.end.seen and thing.along
    said = measure.words(thing)
    assert re.search(r"If its end towards yaw -3\d is open, which no camera sees, hold it by", said)
    # where the other end is not seen to be closed either, nobody knows which one it may be
    thing = under(scene(*hollow(-37), eyes=(ABOVE,)), (0.5, 0.0, 0.0975))
    assert thing.end is None and not thing.along
    assert re.search(
        r"From above the pads would only meet sides that lean in by 3\d degrees, and slide off "
        r"them\.\nIf it is hollow, look into its open end: the upper wall there goes between the "
        r"pads\.",
        measure.words(thing),
    )


def headdown(far: float = 0.045, high: float = 0.08, cut: float = 0.01) -> list[Box]:
    """A round that stands on its open end, whose closed one is on top, its edge cut off so far."""
    turns, wide = [22.5 * i for i in range(16)], 2 * far * math.tan(math.pi / 16) + 0.001
    parts: list[Box] = []
    for turn in turns:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        for off, up, size, tilt in (
            (far - 0.002, (high - cut) / 2, (0.004, wide, high - cut), 0.0),
            (far - cut / 2 - 0.0014, high - cut / 2 - 0.0014, (1.414 * cut, wide, 0.004), 45.0),
        ):
            parts.append(((0.5 + off * c, off * s, up), size, turn + 180 * (tilt > 0), tilt))
    lid = 2 * (far - cut), 2 * (far - cut) * math.tan(math.pi / 16), 0.004
    return [*parts, *(((0.5, 0.0, high - 0.002), lid, turn) for turn in turns[:8])]


def test_what_stands_on_its_open_end_is_not_told_as_one_that_lies() -> None:
    """Its worn edge looks like that of a round that lies, and where nobody sees whether the end of
    such a one is open that is guessed. So a mug on its head was told with a call that fails."""
    thing = under(scene(*headdown(), eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.08))
    assert thing.level is not None and thing.end is None and thing.opens is None
    assert "It lies" not in (said := measure.words(thing)) and "open end" not in said


def test_the_edge_of_a_closed_box_is_no_round_one_though_a_circle_goes_near_it() -> None:
    across = np.linspace(-0.021, 0.021, 29)
    # as level as the upper edge of a box whose corners are a little worn, over 42 mm
    edge = 0.2 - 0.0009 * (np.abs(across) > 0.018)
    top, high, radius = opening._top(across, edge)
    assert radius == 0.0 and (top, high) == pytest.approx((0.0, 0.2), abs=1e-6)
    # and one of a round that lies, 9 cm wide, of which less is seen, with as much noise
    round_ = 0.155 + np.sqrt(0.045**2 - across**2) + 0.0004 * np.sin(1000 * across)
    top, high, radius = opening._top(across, round_)
    assert radius == pytest.approx(0.045, abs=0.006)
    assert (top, high) == pytest.approx((0.0, 0.2), abs=0.0015)


@pytest.mark.parametrize(("across", "seen", "told"), [(0.1, False, True), (0.14, False, False)])
def test_an_open_end_that_nobody_sees_is_guessed_only_on_what_is_as_high_as_it_is_round(
    monkeypatch: pytest.MonkeyPatch, across: float, seen: bool, told: bool
) -> None:
    """Something closed that is flat has blunt corners too, and a wide circle goes through those.
    Where a camera looks in, the end is open whatever its edge is like."""
    at = np.array([0.5, 0.0, 0.083])
    end = opening.End(np.array([1.0, 0.0]), at, at[:2], at[None], seen, across)
    monkeypatch.setattr(measure, "open_end", lambda *_: end)
    lies = measure.Thing(at[None], ["wrist_cam"])
    lies.stands = 0.003
    assert (measure._opens({}, {}, lies) is end) is told
    monkeypatch.setattr(end, "seen", True)
    assert measure._opens({}, {}, lies) is end


@pytest.mark.parametrize("neck", [0, 1, -1], ids=["none", "beyond that edge", "at its other end"])
def test_nor_is_an_open_end_guessed_on_what_has_a_neck(
    monkeypatch: pytest.MonkeyPatch, neck: int
) -> None:
    """Its shoulder ends in the air too, and so does the edge of its foot."""
    x, y = np.meshgrid(np.arange(0.4, 0.6, 0.004), np.arange(-0.048, 0.049, 0.004))
    its = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.098)))
    if neck:
        its = its[(neck * (its[:, 0] - 0.5) < 0.05) | (np.abs(its[:, 1]) < 0.018)]
    rim = 0.55 if neck > 0 else 0.6
    wall, foot = np.array([rim - 0.022, 0.0, 0.098]), np.array([0.4, 0.0])
    end = opening.End(np.array([1.0, 0.0]), wall, foot, wall[None], False, 0.098)
    monkeypatch.setattr(measure, "open_end", lambda *_: end)
    lies = measure.Thing(its, ["wrist_cam"])
    lies.stands, lies.width = 0.0, 0.1
    assert (measure._opens({}, {}, lies) is end) is (neck == 0)


def test_what_lies_and_goes_well_between_the_pads_is_taken_from_above() -> None:
    thing = under(scene(*hollow(143, 0.03), eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.066))
    assert thing.end is None and thing.grips and thing.slides is None


def test_no_last_bit_decides_whether_a_hand_leans_along_a_wall_or_the_pads_may_slide() -> None:
    thing = under(scene(*ring(20.0, 0.07), eyes=(SHOULDER,)), (0.5, 0.07, 0.07))
    assert thing.along and thing.slope is not None
    yaw, _, roll = thing.along[0].angles
    for less, slides in ((4.5, False), (5.0, False), (5.5, True), (6.0, True)):  # all it can be
        for bit in (-1e-12, 0.0, 1e-12):
            pitch = 90 - math.degrees(thing.slope) + less + bit
            thing.along = [replace(thing.along[0], angles=(yaw, pitch, roll))]
            assert ("6 degrees less, so the pads may slide off" in measure.words(thing)) == slides


def test_a_wall_seen_from_one_side_alone_is_taken_all_round() -> None:
    # it shows less than the 3 mm that a wall is taken to have at the least
    seen = scene(*ring(20.0, 0.07, thick=0.0015), eyes=(SHOULDER,))
    for turn in range(280, 381, 10):  # the farther part, whose inner side the camera sees
        a = math.radians(turn)
        thing = under(seen, (0.5 + 0.0695 * math.cos(a), 0.0695 * math.sin(a), 0.07))
        assert thing.here and thing.along, turn
        assert thing.along[0].grip.size == pytest.approx(0.003, abs=0.0005)


def test_a_wall_by_itself_that_leans_is_taken_by_a_hand_that_leans_along_it() -> None:
    wall = (0.5, 0.0, 0.035), (0.0745, 0.14, 0.005), 90.0, 70.0
    thing = under(scene(wall, eyes=(SHOULDER, ABOVE)), (0.5, 0.0125, 0.07))
    assert not thing.here and thing.along
    assert thing.along[0].angles[1] == pytest.approx(70, abs=2)
    assert "Where the pads go it leans 20 degrees off upright, and the hand along it:\nWith " in (
        measure.words(thing)
    )
    # what stands upright, is thick or leans in from both sides is not such a wall
    for other in (
        ((0.5, 0.0, 0.035), (0.005, 0.14, 0.07), 0.0),
        ((0.5, 0.0, 0.035), (0.07, 0.05, 0.07), 0.0),
        ((0.5, 0.0, 0.035), 0.035),
    ):
        assert not under(scene(other, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.07)).along


@pytest.mark.parametrize(("floor", "leans"), [(0.0, 20), (0.025, 12), (0.035, None)])
def test_a_hand_leans_into_a_hollow_only_as_far_as_the_floor_in_there_gives_it_room(
    floor: float, leans: int | None
) -> None:
    # its tops lean in by 20 degrees, so that the lower finger is the one inside
    more = [((0.5, 0.0, floor / 2), (0.12, 0.12, floor), 0.0)] if floor else []
    thing = under(scene(*ring(-20.0, 0.07), *more, eyes=(SHOULDER, ABOVE)), (0.5, -0.07, 0.07))
    assert thing.here and thing.slope is not None and not thing.grips
    assert math.degrees(thing.slope) == pytest.approx(20, abs=2)
    if leans is None:
        assert not thing.along and "a hand has no room to lean along it." in measure.words(thing)
    else:  # it points outwards, down along the wall
        assert thing.along
        assert thing.along[0].angles[:2] == pytest.approx((-90, 90 - leans), abs=2)


def test_what_hides_under_a_lip_may_lean_and_the_answer_says_so() -> None:
    wide = 0.14 * math.tan(math.pi / 12) + 0.01
    lip = [
        (
            (0.5 + 0.07 * math.cos(a), 0.07 * math.sin(a), 0.072),
            (0.03, wide, 0.004),
            math.degrees(a),
        )
        for a in (math.tau * i / 12 for i in range(12))
    ]
    thing = under(scene(*ring(0.0, 0.07), *lip, eyes=(ABOVE,)), (0.5, -0.07, 0.074))
    assert thing.here and thing.slope is None and not thing.along and thing.grips
    assert (
        "Whether that leans is not seen, and the pads slide off what does:\nWith the hand at "
        in (measure.words(thing))
    )


def test_the_rim_of_what_is_flat_gives_no_grip_and_the_answer_says_why() -> None:
    thing = under(scene(*ring(60.0, 0.027), eyes=(SHOULDER, ABOVE)), (0.5, -0.066, 0.025))
    assert thing.here and not thing.grips and not thing.along
    assert re.search(
        r"leans (5\d|6\d) degrees off upright: the pads slide off it, and a hand has no room to "
        r"lean along it\.",
        measure.words(thing),
    )


FRONT: Box = (0.65, 0.0, 0.12), (0.02, 0.3, 0.24), 0.0
"""An upright board that faces the robot."""


@pytest.mark.parametrize("behind", [False, True])
def test_a_handle_on_an_upright_front_is_told_by_itself_with_how_a_level_hand_takes_it(
    behind: bool,
) -> None:
    bar = (0.58, 0.0, 0.15), (0.016, 0.09, 0.02), 0.0
    posts = [((0.614, y, 0.15), (0.052, 0.012, 0.02), 0.0) for y in (-0.039, 0.039)]
    more = [((0.76, 0.0, 0.12), (0.2, 0.3, 0.24), 0.0)] if behind else []
    thing = under(scene(FRONT, bar, *posts, *more), (0.58, 0.01, 0.16))
    assert thing.length >= 0.299 and thing.top == pytest.approx(0.24, abs=0.001)
    part = thing.part
    assert part is not None and not part.alone
    assert (part.low, part.top, part.off) == pytest.approx((0.14, 0.16, 0.068), abs=0.004)
    ways = {round(hold.angles[1]): hold for hold in part.holds}
    assert set(ways) == {0, 90}
    level, down = ways[0], ways[90]
    assert (level.grip.size, *level.at) == pytest.approx((0.02, 0.58, 0.0, 0.15), abs=0.004)
    assert abs(level.angles[0]) < 2 and abs(level.angles[2]) == pytest.approx(90, abs=2)
    assert set(level.sides) == {"above", "below"}
    assert thing.part.holds == [level, down], "the front goes up beside a hand from above"
    assert (down.grip.size, *down.at) == pytest.approx((0.016, 0.58, 0.0, 0.15), abs=0.004)
    assert abs(down.angles[0]) == pytest.approx(90, abs=2)
    said = measure.words(thing)
    assert re.search(r"The pixel is on a part that sticks out of it by (6[5-9]|7[0-2]) mm: ", said)
    assert re.search(
        r"With the hand at pitch 0, yaw 0, roll -?90 the pads close on (19|20|21) mm at "
        r"\(0\.5\d\d, -?0\.00\d, 0\.1\d\d\), ",
        said,
    )


def test_a_bar_near_a_fronts_upper_edge_is_taken_from_above_first_with_the_hand_moved_off_it() -> (
    None
):
    bar = (0.585, 0.0, 0.22), (0.016, 0.09, 0.02), 0.0  # its side is 47 mm from the front
    posts = [((0.6165, y, 0.22), (0.047, 0.012, 0.02), 0.0) for y in (-0.039, 0.039)]
    drawer = (0.76, 0.0, 0.12), (0.2, 0.3, 0.24), 0.0
    thing = under(scene(FRONT, drawer, bar, *posts), (0.585, 0.01, 0.23))
    assert thing.part is not None and not thing.grips
    down, level = thing.part.holds
    assert (round(down.angles[1]), round(level.angles[1])) == (90, 0)
    assert down.grip.free == level.grip.free == 0
    # half the open tips, 55 mm, and 2 more off the front's face, where the bar's middle is 55 off
    assert (down.grip.size, *down.at) == pytest.approx((0.016, 0.583, 0.0, 0.22), abs=0.0025)
    assert down.at[0] < 0.584 and np.linalg.norm(down.grip.at - down.grip.middle) >= 0.0015
    said = measure.words(thing)
    first = said.index("With the hand at pitch 90")
    assert 0 < first < said.index("With the hand at pitch 0") and "too wide" not in said
    assert re.search(
        r"mm at \(0\.58\d, -?0\.00\d, 0\.22\d\), [2-5] mm off its middle, away from what stands "
        r"beside it, 1[12]\d mm from the middle of the whole, which is towards yaw 2\d, and both "
        r"fingers have room\.",
        said,
    )


@pytest.mark.parametrize(("off", "free"), [(0.044, 0), (0.034, 2)])
def test_a_hand_is_moved_off_the_middle_as_far_as_a_finger_lacks_and_no_farther(
    off: float, free: int
) -> None:
    bar = (0.5, 0.0, 0.03), (0.2, 0.016, 0.06), 0.0
    wall = (0.5, 0.008 + off + 0.02, 0.025), (0.3, 0.04, 0.05), 0.0
    thing = under(scene(bar, wall, eyes=(SHOULDER, ABOVE)), (0.45, 0.0, 0.06))
    (grip,) = thing.grips
    assert grip.free == free and grip.middle == pytest.approx([0.5, 0.0], abs=0.002)
    moved = 0.055 - 0.008 - off + 0.002 if not free else 0.0
    assert grip.at == pytest.approx([0.5, -moved], abs=0.002)
    assert ("off its middle, away from what stands" in measure.words(thing)) == (not free)


@pytest.mark.parametrize(("high", "free"), [(0.03, 0), (0.06, 2)])
def test_beside_a_flat_thing_only_what_reaches_the_wide_part_of_the_open_hand_is_in_its_way(
    high: float, free: int
) -> None:
    flat = (0.5, 0.0, 0.005), (0.08, 0.03, 0.01), 0.0  # the pads are 2 cm over the table there
    block = (0.5, 0.08, high / 2), (0.1, 0.04, high), 0.0  # 45 mm beside it, the tips need 40
    thing = under(scene(flat, block, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.01))
    (across,) = [grip for grip in thing.grips if grip.size < 0.05]
    assert (across.free, across.at[1]) == pytest.approx((free, 0.0), abs=0.002)


def test_an_upright_plate_on_a_front_goes_between_pads_that_shut_from_the_sides() -> None:
    plate = (0.615, 0.05, 0.14), (0.05, 0.016, 0.06), 0.0
    thing = under(scene(FRONT, plate), (0.6, 0.05, 0.17))
    assert thing.part is not None
    level = next(hold for hold in thing.part.holds if abs(hold.angles[1]) < 45)
    assert (level.grip.size, *level.at) == pytest.approx((0.016, 0.61, 0.05, 0.14), abs=0.006)
    assert level.angles == pytest.approx((0, 0, 0), abs=2)
    assert set(level.sides) == {"to the left of", "to the right of"}


def test_a_handle_on_a_level_lid_is_taken_from_above_alone() -> None:
    lid, knob = (
        ((0.5, 0.0, 0.05), (0.2, 0.2, 0.1), 0.0),
        ((0.5, 0.0, 0.115), (0.02, 0.05, 0.03), 0.0),
    )
    thing = under(scene(lid, knob), (0.5, 0.0, 0.13))
    assert (thing.length, thing.width) == pytest.approx((0.05, 0.02), abs=0.003)
    assert thing.part is None or not [h for h in thing.part.holds if abs(h.angles[1]) < 45]
    assert "at pitch 0" not in measure.words(thing)


def test_a_thing_that_leaves_the_picture_says_that_it_is_at_least_so_large() -> None:
    cameras = scene(((0.5, 0.02, 0.03), (0.5, 0.05, 0.06), 90.0), eyes=(HAND,))
    thing = under(cameras, (0.5, 0.02, 0.06))
    assert thing.cut and thing.length < 0.45
    assert "It goes on outside a picture: these sizes are the least." in measure.words(thing)


def test_a_low_rim_does_not_make_ground_of_what_is_inside_it() -> None:
    rim = [((0.5, y, 0.031), (0.1, 0.004, 0.002), 0.0) for y in (-0.043, 0.043)]
    rim += [((x, 0.0, 0.031), (0.004, 0.09, 0.002), 0.0) for x in (0.452, 0.548)]
    cameras = scene(((0.5, 0.0, 0.015), (0.1, 0.09, 0.03), 0.0), *rim)
    thing = under(cameras, (0.5, 0.043, 0.032), "eye1")
    assert (thing.length, thing.width) == pytest.approx((0.1, 0.09), abs=0.003)
    assert thing.stands == pytest.approx(0.0, abs=0.0005)


def test_a_pixel_in_a_crease_is_the_nearer_sides_and_the_answer_says_so() -> None:
    cameras = scene(
        ((0.5, 0.0, 0.03), (0.12, 0.05, 0.06), 0.0), ((0.5, 0.055, 0.01), (0.1, 0.06, 0.02), 0.0)
    )
    column, row = pixel(cameras["eye0"], (0.5, 0.0255, 0.0205))
    thing = measure.grow(cameras, "eye0", column, row)
    assert isinstance(thing, measure.Thing)
    assert min(abs(thing.top - 0.06), abs(thing.top - 0.02)) < 0.0005
    assert "The pixel is in a crease between two surfaces" in measure.words(thing)
    assert "The pixel" not in measure.words(under(cameras, (0.5, 0.0, 0.06)))


def test_a_table_is_no_thing() -> None:
    cameras = scene(((0.5, 0.0, 0.03), (0.12, 0.05, 0.06), 0.0))
    column, row = pixel(cameras["eye0"], (0.35, 0.05, 0.0))
    said = measure.grow(cameras, "eye0", column, row)
    assert said == "a level surface at z 0.000 that goes on for 40 cm and more"


# ── the verb ─────────────────────────────────────────────────────────────────────────────────


def test_a_pilot_measures_what_it_points_at_and_nothing_moves() -> None:
    fly = Pilot()
    fly.ok("observe")
    at = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    before = fly.arm.t
    said = fly.ok("measure", camera="top", u=at[0], v=at[1])
    assert said.startswith(f"[{at[0]}, {at[1]}]: ") and said.endswith("60.0 of 60 s left.")
    size = re.search(r": (\d+) by (\d+) mm from above, its length along yaw (-?\d+); middle", said)
    assert size is not None, said
    assert [int(n) for n in size.groups()] == pytest.approx([60, 40, 0], abs=3)
    middle = re.search(r"middle \((.*), (.*)\), top z 0.050, stands on z 0.000\.", said)
    assert middle is not None, said
    assert [float(n) for n in middle.groups()] == pytest.approx([0.5, 0.1], abs=0.002)
    assert fly.arm.t == before and not fly.arm.sent


def test_of_what_lies_where_the_arm_does_not_get_to_no_grip_is_looked_for() -> None:
    """As of a thing that has fallen off the table. The answer still says where it is."""
    fly = Pilot()
    eye = (0.5, 0.6, 0.9), (0.5, 0.9, 0.0)
    fly.arm.cameras = scene(((0.5, 0.92, 0.03), (0.06, 0.12, 0.06), 0.0), eyes=(eye,))
    fly.ok("observe")
    u, w = pixel(fly.arm.cameras["eye0"], (0.5, 0.92, 0.06))
    said = fly.ok("measure", camera="eye0", u=u, v=w)
    assert "middle (0.500, 0.920), top z 0.060" in said
    assert "The arm does not get to all of it." in said and "Grip" not in said


def test_a_pixel_of_the_close_up_is_the_one_it_shows() -> None:
    fly = Pilot()
    fly.ok("observe")
    u, w = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    fly.ok("zoom", camera="top", u=u, v=w)
    fly.ok("observe")
    whole = fly.ok("measure", camera="top", u=u, v=w).split("]: ")[1]
    window = verbs_window(fly)
    a, b = (u - window.left + 0.5) * window.scale, (w - window.top + 0.5) * window.scale
    assert fly.ok("measure", camera="close_up", u=a, v=b).split("]: ")[1] == whole


def verbs_window(fly: Pilot) -> Any:
    from roboglot_robolab import verbs

    (memory,) = [m for m in verbs._MEMORIES.values() if m.close_up is not None]
    return memory.close_up


def test_measure_says_what_it_cannot_answer() -> None:
    fly = Pilot()
    assert "There is no picture yet: observe first." in fly.no("measure", camera="top", u=1, v=1)
    fly.ok("observe")
    assert "There is no camera 'left'" in fly.no("measure", camera="left", u=1, v=1)
    assert "[400, 1] is outside the picture, which is" in fly.no(
        "measure", camera="top", u=400, v=1
    )
    table = pixel(fly.arm.cameras["top"], (0.42, 0.02, 0.0))
    said = fly.no("measure", camera="top", u=table[0], v=table[1])
    assert "a level surface at z 0.000 that goes on for 40 cm and more" in said
    fly.ok("wait", seconds=1)
    at = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    assert "The picture is 1.0 s old" in fly.ok("measure", camera="top", u=at[0], v=at[1])
