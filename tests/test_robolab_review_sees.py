"""What a reviewer found in the code that sees by trying to prove it wrong, on drawn scenes: each of
these answers was once a wrong one."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend.geometry import DOWN, base_for_point, pad_forward
from roboglot_robolab.movements import measure, space
from roboglot_robolab.movements.own import Own
from tests.test_robolab_earlier import BOX, FAR, before
from tests.test_robolab_measure import SHOULDER, Ball, scene, under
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
