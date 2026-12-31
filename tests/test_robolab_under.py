"""What is under what the hand holds, by the looks, and what `set_down` does with that: against
scenes whose shapes are known."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.movements import placed
from tests.test_robolab_grips import memory
from tests.test_robolab_hangs import bar, hung, over_it
from tests.test_robolab_held import FLAT
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, floor

__all__ = ["_loops_closed"]

STAND = (0.5, 0.1, 0.05), (0.12, 0.12, 0.1), 0.0
"""Something 10 cm high for `FLAT` to stand on."""
LEAVES = r" To let go of it as it stands there, name z 0\.\d{3}\. Tool point "


def over_there(*things: Any, stopped: float) -> Pilot:
    """What lies flat in the hand, 28 cm over the table and over the point (0.5, 0.1), once the arm
    is stopped with the tool point at this height there. It lay on the table with that at 2 cm."""
    fly = over_it(FLAT, *things)
    fly.ok("take", z=0.02)
    fly.ok("carry", y=0.1, z=0.3)
    fly.arm.wall = floor(stopped)
    return fly


def steps(said: str) -> list[dict[str, Any]]:
    _, _, sent = said.partition("`robot_run_verbs` ")
    return list(json.JSONDecoder().raw_decode(sent)[0]["steps"])


def test_what_stands_on_what_is_under_its_middle_is_let_go_of() -> None:
    fly = over_there(stopped=0.02)
    assert " cm down, opened to 85 mm, " in fly.ok("set_down", down_cm=30)
    fly = over_there(STAND, stopped=0.12)
    assert " cm down, opened to 85 mm, " in fly.ok("set_down", down_cm=30)
    assert not fly.arm.closed


def test_what_is_stopped_far_over_what_is_under_its_middle_is_kept_without_a_z_too() -> None:
    """Nobody had said how high its place is, so it was let go of at the first touch. In a test on
    RoboLab's own simulator something so 26 cm over what was under it fell from the table."""
    fly = over_there(stopped=0.12)
    said = fly.no("set_down", down_cm=30)
    assert re.search(
        r"^Not let go: something stopped it from below with the tool point at \(0\.\d+, 0\.\d+, "
        r"0\.12\d\), 18 cm down and still 10 cm over where it stands by the looks so far\. "
        r"Something higher is under a part of it\. Go up and past that: `robot_run_verbs` \{.*\}\."
        + LEAVES,
        said,
    ), said
    up, look = steps(said)
    assert up["verb"] == "carry" and up["params"]["z"] == pytest.approx(0.17, abs=0.01)
    assert look == {"verb": "observe"} and fly.arm.closed
    fly.ok("carry", **up["params"])
    fly.ok("set_down", z=0.12)
    assert not fly.arm.closed, "whoever names that height has it let go of"


def test_what_stands_in_a_numbered_place_is_let_go_of_whatever_the_looks_show_there() -> None:
    """Such as on two things that stand apart: what is under its middle is lower."""
    spot = placed.Spot(1, np.array([0.505, 0.095]), 0.1, None, 0.0)
    for one, stays in ((spot, False), (replace(spot, fits=False), True)):
        fly = over_there(stopped=0.12)
        memory(fly).places = (one,)
        said = fly("set_down", down_cm=30).summary
        assert fly.arm.closed is stays, said


def test_what_stands_on_an_end_that_hangs_is_laid_down(monkeypatch: pytest.MonkeyPatch) -> None:
    fly = over_it()
    hung(monkeypatch, fly, bar(84))
    fly.ok("take", z=0.02, lift_cm=20)
    fly.ok("carry", y=0.1, z=0.3)
    fly.arm.wall = floor(0.195)
    said = fly.no("set_down", down_cm=30)
    assert re.search(
        r" cm down and still 1[678] cm over where it stands by the looks so far\. It stands on its "
        r"lower end: `lay_down` \{\"z\": 0\.0\d+\}\." + LEAVES,
        said,
    ), said


def test_with_a_z_far_too_low_the_answer_says_whether_it_stands_there() -> None:
    """It said that `z` be left out then, whatever was under it. In that test the pilot did so 13
    times of 19, and what it let go of so fell over in 3 of 4 cases."""
    fly = over_there(STAND, stopped=0.12)
    said = fly.no("set_down", z=0.02)
    assert re.search(
        r" cm down and still 10 cm over that z\. By the looks so far it stands there on what is "
        r"under its middle\." + LEAVES,
        said,
    ), said
    said = over_there(stopped=0.12).no("set_down", z=0.02)
    assert "over that z. Something higher is under a part of it. Go up and past that: " in said


def test_where_nobody_knows_what_is_under_it_a_look_from_higher_up_is_named() -> None:
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.3)
    fly.ok("gripper", action="close")
    fly.arm.wall = floor(0.12)
    said = fly.no("set_down", z=0.02)
    assert (
        "over that z. An end of it may stand there, or a part of it on something higher. Go up and "
        "look how it hangs: `robot_run_verbs` {" in said
    ), said
    fly.ok("set_down")
    assert not fly.arm.closed, "and without a z it is let go of where it is stopped"


def test_where_it_felt_no_touch_the_answer_says_how_far_it_has_to_go_still() -> None:
    fly = over_there(stopped=0.02)
    said = fly.no("set_down")
    told = re.search(
        r"^Not let go: it felt no touch on 10 cm down\. By the looks so far it is still 18 cm over "
        r"what is under it: `set_down` (\{.*?\})\. Tool point ",
        said,
    )
    assert told, said
    asked = json.loads(told[1])
    assert asked == {"z": pytest.approx(0.02, abs=0.006)} and len(str(asked["z"])) <= 5
    fly.ok("set_down", **asked)
    assert not fly.arm.closed


def test_where_the_arm_gets_no_farther_back_it_lets_go_all_the_same() -> None:
    """The answer named the arm's reach, with the thing at its place and kept in the hand."""
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.62, y=0.35, z=0.4, yaw=-43, pitch=90)
    fly.ok("gripper", action="close")
    fly.arm.wall = floor(0.384)
    said = fly.ok("set_down", down_cm=10)
    assert re.search(r", drew back [2-7] cm, as far as the arm gets, took ", said), said
    assert not fly.arm.closed
