"""What a movement says is gone from the hand is gone: fingers that run shut may have come to where
the thing is thin, and that the wrist tells, some steps later."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from tests.test_robolab_lay_down import hanging
from tests.test_robolab_movements import THIN, above
from tests.test_robolab_verbs import Pilot, _loops_closed, holding

__all__ = ["_loops_closed"]


def slides(fly: Pilot, when: Callable[[Any], bool], kilos: float = 0.3, mm: float = 1.0) -> Pilot:
    """What the hand holds slides down in it once that is so: to where it is thin, or out of it."""

    async def beside() -> None:
        if fly.arm.grips and fly.arm.thing_mm > 1 and when(fly.arm):
            fly.arm.kilos, fly.arm.thing_mm = kilos, mm
            fly.arm.wrist = np.array([0.0, 0.0, 0.0, 0.0, *THIN]) * (mm > 0)

    fly.arm.beside = beside
    return fly


def loses(fly: Pilot, when: Callable[[Any], bool]) -> Pilot:
    return slides(fly, when, 0.0, 0.0)


def test_what_slides_down_to_its_thin_part_on_the_way_is_carried_on() -> None:
    """In a test on RoboLab's own simulator it was told as gone, and let fall to free the hand."""
    fly = slides(holding(0.3), lambda arm: arm.point[2] > 0.2)
    said = fly.ok("carry", y=0.2, z=0.35)
    assert "On the way the gap went from 36 to 2 mm. " in said and ", on something thin, " in said
    assert "carries about 0.3 kg" in said
    assert fly.arm.point == pytest.approx([0.5, 0.2, 0.35], abs=0.005)


@pytest.mark.parametrize("lean", [{}, {"lean": 0}, {"lean": 30}])
def test_a_lift_goes_on_with_what_is_held_by_its_thin_part_by_then(lean: dict[str, int]) -> None:
    fly = slides(above(kilos=0.3, thing_mm=36, stands=True), lambda arm: arm.point[2] > 0.052)
    said = fly.ok("take", z=0.04, lift_cm=8, **lean)
    assert re.match(r"Closed on 36 mm at \(.*\), lifted 8 cm, .*the gap went from 36 to 2 mm", said)
    assert "carries about 0.3 kg" in said and "on something thin" in said
    assert fly.arm.point[2] == pytest.approx(0.12, abs=0.008)


def test_what_is_laid_down_by_its_thin_part_is_let_go_where_it_lies() -> None:
    fly, place = hanging(0.5, 60, 1)
    slides(fly, lambda arm: arm.point[2] < 0.12, 0.5)
    assert "laid down" in fly.ok("lay_down", z=float(place[2]))
    assert fly.arm.thing_mm == 1 and not fly.arm.closed


def test_what_is_gone_is_told_from_where_the_fingers_last_stood_still_on_it() -> None:
    """The hand goes on until the wrist has told, which is over 10 cm at this speed."""
    fly = loses(holding(0.3), lambda arm: arm.point[2] > 0.2)
    said = fly.no("carry", z=0.5, speed=0.5)
    told = re.match(r"What the hand held is gone, (\d+) cm up\. ", said)
    assert told is not None and 13 <= int(told[1]) <= 18, said
    assert fly.arm.point[2] > 0.25


def test_a_hand_that_has_lost_it_on_the_way_down_opens_and_draws_back_all_the_same() -> None:
    """So that the next look shows the place, and nothing thin stays in it unseen."""
    fly = holding(0.3)
    fly.ok("move_tool", z=0.2)
    said = loses(fly, lambda arm: arm.point[2] < 0.15).no("set_down", z=0.05)
    assert re.match(
        r"What the hand held is gone, [4-9] cm further down\. It opened all the same and drew back "
        r"8 cm: look where it lies\. Tool point .*, gripper open at 85 mm, ",
        said,
    ), said


def test_a_hand_shut_on_nothing_that_is_to_set_down_opens_and_draws_back() -> None:
    fly = holding(0.3)
    fly.ok("move_tool", z=0.2)
    loses(fly, lambda arm: True).no("carry", y=0.0)
    x, y, z = map(float, fly.arm.point)
    said = fly.no("set_down", z=0.05, back_cm=5)
    start = "The hand is closed on nothing. It opened all the same and drew back 5 cm: look where "
    assert said.startswith(start), said
    assert not fly.arm.closed and fly.arm.point == pytest.approx([x, y, z + 0.05], abs=0.01)
