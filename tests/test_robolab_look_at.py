"""`look_at` through a real `Executor`, over the arm of `test_robolab_verbs.py` with a camera on its
hand."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements.body import call
from tests.test_robolab_verbs import (
    HAND_CAMERA,
    Loses,
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    holding,
    misreads,
)

__all__ = ["_loops_closed"]

POINT = {"x": 0.5, "y": 0.1, "z": 0.05}


def pilot(space: str = "joint", **options: Any) -> Pilot:
    """One who has looked once, which is what tells where on the hand the camera is."""
    fly = Pilot(SolvedArm(space, hand=True, **options))
    fly.ok("observe")
    return fly


def next_picture(fly: Pilot) -> Camera:
    fly.ok("observe")
    assert fly.arm.last_look is not None
    return fly.arm.last_look.cameras["hand"]


@pytest.mark.parametrize(
    ("space", "yaw", "pitch", "distance"),
    [
        ("joint", 0, 60, 0.25),
        ("joint", 180, 60, 0.3),
        ("joint", 90, 45, 0.25),
        ("joint", -70, 30, 0.35),
        ("joint", -160, 90, 0.2),
        ("abs_ik", 0, 60, 0.25),
        ("abs_ik", 90, 45, 0.25),
    ],
)
def test_the_next_picture_has_the_point_in_its_middle_from_the_side_that_was_asked_for(
    space: str, yaw: float, pitch: float, distance: float
) -> None:
    fly = pilot(space)
    said = fly.ok("look_at", **POINT, yaw=yaw, pitch=pitch, distance=distance)
    camera, point = next_picture(fly), np.array(list(POINT.values()))
    u, w, _ = g.pixel_of(camera, point)
    assert [u, w] == pytest.approx([159.5, 89.5], abs=8)
    assert f"the point is at [{u:.0f}, {w:.0f}]." in said
    assert np.linalg.norm(camera.pose[:3, 3] - point) == pytest.approx(distance, abs=0.006)
    a, b = math.radians(yaw), math.radians(pitch)
    asked = [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), -math.sin(b)]
    right, down, looks = camera.pose[:3, :3].T
    assert float(looks @ asked) > math.cos(math.radians(3)) and abs(right[2]) < 0.06
    up = [math.cos(a) * math.sin(b), math.sin(a) * math.sin(b), math.cos(b)]
    assert ("hand, the right way up," in said) is bool(-down @ up > 0)


def test_the_hand_turns_the_shorter_of_the_two_ways() -> None:
    """Once it stands turned round, the picture that was turned by half a turn is not."""
    said = []
    for yaw in (0, 180):
        fly = pilot()
        fly.ok("move_tool", x=0.5, y=0.0, z=0.3, yaw=yaw)
        began = fly.arm.tool[3:].copy()
        said.append(fly.ok("look_at", **POINT, yaw=0, pitch=60))
        assert g.angle_between(fly.arm.tool[3:], began) < math.pi / 2
    assert ["hand, the right way up," in words for words in said] == [False, True]


def test_a_side_the_arm_cannot_get_to_is_refused_with_ones_it_can() -> None:
    fly = pilot()
    asked = {"x": 0.72, "y": 0.0, "z": 0.02, "yaw": 180.0, "pitch": 20.0}
    sent = len(fly.arm.sent)
    said = fly.no("look_at", **asked)
    found = re.match(
        r"Not moved: the hand would be 0\.\d\d m past the arm's reach\. `look_at` (\{.*\}) goes\. ",
        said,
    )
    assert found is not None and len(fly.arm.sent) == sent, said
    other = json.loads(found[1])
    assert sum(other[name] != value for name, value in asked.items()) <= 1, "one number is another"
    assert pilot()("look_at", **other).ok, other
    far = {**asked, "x": 1.4}
    home = f"The start pose does: {call('move_tool', **verbs.START)}."
    assert f"Nothing near it goes from here. {home}" in fly.no("look_at", **far)


def test_where_only_the_way_there_is_closed_it_goes_from_the_start_pose() -> None:
    fly = pilot()
    aim = {"x": 0.5, "y": 0.2, "z": 0.1, "pitch": 45}
    for yaw in (180, 0):
        fly.ok("look_at", **aim, yaw=yaw)
    said = fly.no("look_at", **aim, yaw=90)
    home = call("move_tool", **verbs.START)
    way = f", or from the start pose: {home}, then ask for this again."
    assert "along the straight line" in said and way in said, said
    fly.ok("move_tool", **verbs.START)
    fly.ok("look_at", **aim, yaw=90)


def test_it_takes_a_look_with_a_camera_on_the_hand() -> None:
    fly = Pilot(SolvedArm("joint", hand=True))
    aim = {**POINT, "yaw": 0, "pitch": 60}
    assert "Not moved. There is no picture yet: observe first." in fly.no("look_at", **aim)
    fly = Pilot()  # whose cameras stand beside the table
    fly.ok("observe")
    assert "no camera is known to ride on the hand" in fly.no("look_at", **aim)
    assert not fly.arm.sent


def test_what_stands_in_the_way_ends_it_and_the_answer_says_where_the_point_is_now() -> None:
    fly = pilot(wall=floor(0.3))
    said = fly.no("look_at", **POINT, yaw=0, pitch=60)
    found = re.match(
        r"Stopped (\d+) cm short of there: the arm goes no further\. By the looks nothing stands "
        r"against the hand: what stopped it may be under or beside the arm, .*\. In the next ",
        said,
    )
    assert found is not None and 5 < int(found[1]) < 20, said
    u, w, _ = g.pixel_of(next_picture(fly), np.array(list(POINT.values())))
    inside = 0 <= u < 320 and 0 <= w < 180
    assert (f"the point is at [{u:.0f}, {w:.0f}]." in said) is inside


def test_it_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses, hand=True)
    fly.ok("observe")
    said = fly.no("look_at", x=0.5, y=0.0, z=0.4, yaw=0, pitch=60)
    assert said.startswith("Stopped on the way: what the hand held is gone.")


def test_nothing_is_gone_from_a_hand_that_was_shut_on_nothing() -> None:
    """Two of our practice flights had this answer, after a move whose own had something thin in the
    hand, which had been shut on nothing."""
    fly = pilot()
    fly.ok("gripper", action="close")
    misreads(fly.arm, range(4, 1000))
    assert "thin" not in fly.ok("move_tool", x=0.45, z=0.35)
    misreads(fly.arm, range(4))
    fly.ok("observe")
    said = fly.ok("look_at", x=0.5, y=0.0, z=0.1, yaw=0, pitch=60)
    assert "gone" not in said and "thin" not in said, said


def test_how_much_nearer_the_fingertips_come_is_what_the_card_says() -> None:
    """The figure is of the hand in RoboLab, measured from its lens along the way it looks."""
    tips = np.array([[g.pad_forward(0.0) + verbs.TIP_M, 0.0, 0.0]])
    camera = np.linalg.inv(HAND_CAMERA)
    ahead = float((tips @ camera[:3, :3].T + camera[:3, 3])[0, 2])
    card = verbs.robolab_verbs()["look_at"].description
    assert f"the fingertips come {100 * ahead:.0f} cm nearer" in card
