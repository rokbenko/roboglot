"""What a movement puts right by itself and then says, where it once refused the call, and with it
the whole chain that the call stood in: `take`, `carry` and `set_down`."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend.geometry import angle_between
from roboglot_robolab.movements import set_down
from tests.test_robolab_held import FLAT, looked, named, seen
from tests.test_robolab_movements import above
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, holding

__all__ = ["_loops_closed"]

BESIDE = (0.5, -0.155, 0.025), (0.2, 0.06, 0.05), 0.0
"""What stands beside `FLAT`, where the right finger of the hand over that would go in."""
AT_ITS_LIMIT = -0.406, 0.563, 0.802, -1.782, 2.813, 3.626, 2.896
"""The hand at (0.573, 0.188, 0.160), pitch 60 and yaw 41, its last joint all but at its end."""


def test_a_hand_that_is_shut_on_nothing_opens_for_the_take_and_the_looks_still_count() -> None:
    """After 14 such refusals the pilot opened the hand each time, and sent the same call again."""
    fly = seen(FLAT)
    fly.arm.wall, stands = (lambda point: point), fly.arm.wall
    fly.arm.thing_mm, wide = 0.0, fly.arm.thing_mm
    fly.ok("gripper", action="close")
    fly.arm.wall, fly.arm.thing_mm = stands, wide
    looked(fly, FLAT)
    said = fly.ok("take", z=0.02)
    assert said.startswith("Opened the hand, which was shut on nothing, closed on 36 mm at ("), said
    assert "heavy, so the hand leans" in said, "which it does only by what a look tells"


def test_a_hand_that_holds_something_does_not_open_for_a_take() -> None:
    fly = holding(0.3)
    sent = len(fly.arm.sent)
    said = fly.no("take", x=0.6, z=0.04)
    assert said.startswith("Not moved: the hand is closed on something. Set that down first. "), (
        said
    )
    assert len(fly.arm.sent) == sent


@pytest.mark.parametrize(
    ("asked", "goes"), [(0, 3), (2.5, 3), (3, 3), (12, 12), (20, 20), (25, 20)]
)
def test_a_lift_out_of_its_bounds_goes_to_the_nearest_of_them_and_says_so(
    asked: float, goes: int
) -> None:
    """11 chains were refused whole for it."""
    fly = above(kilos=0.3, thing_mm=36, stands=True)
    said = fly.ok("take", z=0.04, lift_cm=asked)
    bent = "" if asked == goes else ", as it goes from 3 to 20"
    assert f", lifted {goes} cm{bent}, carries about 0.3 kg, " in said, said
    assert fly.arm.point[2] == pytest.approx(0.04 + goes / 100, abs=0.007)


def test_a_lift_ends_where_the_arm_gets_no_higher_and_says_so() -> None:
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.8, y=-0.1, z=0.1)
    said = fly.ok("take", z=0.04, lift_cm=20)
    told = re.search(
        r", lifted (\d+) cm, as far as the arm gets up there, carries about 0\.3 ", said
    )
    assert told is not None and 5 <= int(told[1]) <= 9, said
    assert 100 * (fly.arm.point[2] - 0.04) == pytest.approx(int(told[1]), abs=1.0)


def test_a_grip_that_goes_only_turned_half_round_is_taken_so_and_that_is_told() -> None:
    """It is the same grip with the two pads changed over."""
    fly = Pilot(SolvedArm("joint", q=AT_ITS_LIMIT, kilos=0.3, thing_mm=36, stands=True))
    turn = fly.arm.tool[3:].copy()
    said = fly.ok("take", x=0.573, y=0.248, z=0.04)
    assert said.startswith("Turned half round, as only so the arm gets there, closed on 36 mm at ")
    assert angle_between(fly.arm.tool[3:], turn) == pytest.approx(np.pi, abs=0.05)
    assert fly.arm.point == pytest.approx([0.573, 0.248, 0.07], abs=0.006)


def test_where_the_arm_does_not_get_in_the_calls_that_do_are_named() -> None:
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.282, y=0.172, z=0.211, pitch=60)
    sent = len(fly.arm.sent)
    said = fly.no("take", x=0.311, y=0.172, z=0.1, lift_cm=6)
    assert re.match(
        r"Not moved: 0\.0\d m along the straight line the arm runs into a joint's ", said
    )
    assert len(fly.arm.sent) == sent
    found = re.search(r" It goes with pitch 75: `robot_run_verbs` (\{.*\})\. Tool point ", said)
    assert found is not None, said
    turn, take, look = json.loads(found[1])["steps"]
    assert turn == {"verb": "move_tool", "params": {"pitch": 75}} and look == {"verb": "observe"}
    assert take == {"verb": "take", "params": {"x": 0.311, "y": 0.172, "z": 0.1, "lift_cm": 6}}
    fly.ok("move_tool", **turn["params"])
    assert "closed on 36 mm" in fly.ok("take", **take["params"]).lower()


def test_a_finger_that_would_stand_in_something_is_told_before_the_hand_goes_in() -> None:
    """17 of 18 takes that went in all the same brought nothing up."""
    fly = seen(((0.5, -0.1, 0.02), (0.06, 0.036, 0.04), 0.0), BESIDE, kilos=0.3)
    sent = len(fly.arm.sent)
    said = fly.no("take", z=0.02)
    assert re.match(
        r"Not moved: by the looks so far the right finger would stand in what is [4-6] cm to its "
        r"right, at \(0\.\d+, -0\.1\d+\), up to z 0\.05\d\. Of 18 such takes 17 failed\. Which "
        r"grips on it have room: `measure` \{[^}]*\}\. With anyway true it goes there even so\. ",
        said,
    ), said
    assert len(fly.arm.sent) == sent
    [call] = named(said, "measure")
    fly.ok("measure", **call)
    best = verbs._MEMORIES[fly.arm.move_lock].grips[0]
    assert abs(best.angles[0]) == pytest.approx(90, abs=15), "by its other sides there is room"
    assert "Closed on 36 mm at (" in fly.ok("take", z=0.02, anyway=True)


def test_a_lean_is_left_out_by_a_hand_that_leans_already() -> None:
    """None of 17 such takes held."""
    fly = above(kilos=0.3, thing_mm=36, stands=True)
    fly.ok("move_tool", y=0.1, pitch=45, yaw=90, roll=90)
    turn = fly.arm.tool[3:].copy()
    said = fly.ok("take", z=0.04, lean=30)
    assert said.startswith("The hand leans 45 degrees already, so lean was left out, closed on 36 ")
    assert "lifted 3 cm, carries about 0.3 kg" in said and "leaning" not in said
    assert angle_between(fly.arm.tool[3:], turn) < 0.03


def test_a_carry_to_a_lower_place_goes_across_first_and_then_down() -> None:
    """27 were refused, and 24 of the next calls had the height that the hand had."""
    fly = holding(0.3)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", z=0.3)
    began, trail = len(fly.arm.sent), []

    async def beside() -> None:
        trail.append(fly.arm.point.copy())

    fly.arm.beside = beside
    said = fly.ok("carry", y=0.2, z=0.15)
    across = r"(29|30) cm across, 15 cm down, took \d\.\d s, felt no touch; carries about "
    assert re.match(across, said), said
    assert fly.arm.point == pytest.approx([0.5, 0.2, 0.15], abs=0.004) and len(fly.arm.sent) > began
    across = [point for point in trail if point[1] < 0.18]
    assert min(point[2] for point in across) > 0.29, "it went down on the way"


def test_what_a_carry_meets_on_its_way_down_ends_it_and_the_next_call_is_named() -> None:
    fly = holding(0.3)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", z=0.3)
    fly.arm.wall = lambda point: np.array([*point[:2], max(point[2], 0.2)])
    said = fly.no("carry", y=0.2, z=0.15)
    assert re.search("(29|30) cm across", said), said
    assert "If that is what it is to stand on: `set_down` {}." in said
    assert fly.arm.grips and fly.arm.point[2] == pytest.approx(0.2, abs=0.01)


def test_a_hand_that_leans_is_level_as_it_was_asked_for_after_a_touch_on_the_way_down() -> None:
    """It had turned to yaw 90 on the way across, and `set_down` goes by that."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.arm.wall = lambda point: point
    fly.ok("carry", z=0.3)
    fly.arm.wall = lambda point: np.array([*point[:2], max(point[2], 0.2)])
    said = fly.no("carry", y=0.1, z=0.15, yaw=90)
    assert "to stand on: `set_down` {}. The hand is leaning 30 degrees " in said, said
    fly.ok("set_down")
    assert angle_between(fly.arm.tool[3:], verbs.rotation_of(90, 90, 0)) < set_down.LEVEL_RAD


def test_a_carry_only_down_goes_down() -> None:
    fly = holding(0.3)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", z=0.3)
    assert re.match(r"10 cm down, took \d\.\d s, felt no touch; ", fly.ok("carry", z=0.2))
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.2], abs=0.004)


def test_a_carry_faster_than_it_goes_is_as_fast_as_it_goes_and_says_so() -> None:
    fly = holding(0.3)
    fly.ok("move_tool", z=0.3)
    said = fly.ok("carry", y=0.3, speed=0.8)
    assert ", at speed 0.5, the most, took " in said, said
    assert "at speed" not in fly.ok("carry", y=0.0, speed=0.5)


def test_a_way_down_longer_than_the_most_goes_the_most_and_says_so() -> None:
    fly = holding(0.3)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", z=0.55)
    said = fly.no("set_down", down_cm=60)
    assert "it felt no touch on 40 cm down, the most at once. " in said, said
    assert fly.arm.point[2] == pytest.approx(0.15, abs=0.01)


def test_the_bounds_that_no_longer_refuse_are_still_told_to_the_pilot() -> None:
    def bounds(verb: str, name: str) -> dict[str, Any]:
        schema = verbs.robolab_verbs()[verb].tool_schema()["input_schema"]
        found = json.dumps(schema["properties"][name])
        return {key: json.loads(n) for key, n in re.findall(r'"(\w+imum)": ([\d.]+)', found)}

    assert bounds("take", "lift_cm") == {"minimum": 3, "maximum": 20}
    assert bounds("carry", "speed") == {"minimum": 0.05, "maximum": 0.5}
    assert bounds("set_down", "down_cm") == {"minimum": 0.5, "maximum": 40}
