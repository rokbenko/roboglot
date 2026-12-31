"""What a move that did not arrive says of what stopped it, by the looks so far: over the arm of
`test_robolab_verbs.py`, which something of a test's own stops, where the cameras see it or not."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot.transport.base import RobotState
from roboglot_robolab import verbs
from roboglot_robolab.movements import over, space
from tests.test_robolab_free_way import named, shown
from tests.test_robolab_measure import Box
from tests.test_robolab_over import SIDES, WALL, room
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, point_in

__all__ = ["_loops_closed"]

START = {"x": 0.5, "y": 0.25, "z": 0.2}
HOLDS = (
    r"^NOT reached, took \d\.\d s: the arm stopped [^.]* from there(, turned \d+ degrees off)?, "
)
HOLDS += r"and holds there\. "
ROOF: Box = (0.45, 0.25, 0.86), (0.6, 0.5, 0.02), 0.0
"""A board over the arm behind a hand that points down."""
FROM_BELOW = (0.2, -0.6, 0.2), (0.45, 0.2, 0.86)
LOW = (0.5, 0.9, 0.5), (0.5, 0.0, 0.1)
"""A camera beside the table that does not see up to there."""


def at_the_wall() -> Callable[[np.ndarray], np.ndarray]:
    """Stops the open hand where its finger comes to the wall, and lets it go over that."""
    y, high = WALL[0][1], WALL[0][2] + WALL[1][2] / 2 + verbs.TIP_M
    ways = np.arange(0.2, 0.0, -0.001)
    near = next(by for by in ways if room(0.0, 90.0, (0.5, y + by, 0.2), WALL) <= 0)
    return lambda p: p if abs(p[1] - y) > near or p[2] > high else np.array([p[0], y + near, p[2]])


def under_the_roof(fly: Pilot) -> Callable[[np.ndarray], np.ndarray]:
    """Stops the hand where the arm behind it comes to the board from below."""

    def wall(point: np.ndarray) -> np.ndarray:
        skin = space.skin(fly.arm.q)
        tops = skin[:, 2] + skin[:, 3] - over.ARM_IN_M
        into = float(tops.max()) - (ROOF[0][2] - ROOF[1][2] / 2)
        return point - max(0.0, into) * verbs._Z

    return wall


def test_a_stop_names_the_finger_what_it_stands_against_and_a_way_past_that() -> None:
    fly = shown(WALL, at=START)
    fly.arm.wall = at_the_wall()
    said = fly.no("move_tool", y=-0.25, anyway=True)
    met = re.search(
        HOLDS
        + r"By the looks the right finger stands against what is at (\(.*?\)), up to z 0\.300",
        said,
    )
    assert met is not None, said
    assert abs(point_in(met[2])[1] - WALL[0][1]) <= WALL[1][1] / 2 + 0.01
    fly.ok("move_tool_path", **named(said, "move_tool_path"))
    assert np.linalg.norm(fly.arm.point - [0.5, -0.25, 0.2]) < verbs.ARRIVED_M


def test_the_last_look_still_tells_of_it_after_the_arm_has_met_something() -> None:
    fly = shown(WALL, at=START)
    fly.arm.wall = at_the_wall()
    fly.no("move_tool", y=-0.25, anyway=True)
    said = fly.no("move_tool", y=-0.25)
    assert " By the last look the right finger stands against what is at " in said, said


def test_where_the_arm_behind_the_hand_met_it_that_is_said_and_that_it_is_over_it() -> None:
    fly = shown(ROOF, at={**START, "z": 0.3}, eyes=(*SIDES, FROM_BELOW))
    fly.arm.wall = under_the_roof(fly)
    said = fly.no("move_tool", z=0.6, anyway=True)
    met = re.search(
        HOLDS
        + r"By the looks the arm, (\d+) cm behind the fingertips, stands against what is over "
        r"it, at (\(.*?\))\. ",
        said,
    )
    assert met is not None, said
    assert 20 <= int(met[2]) <= 70
    assert abs(point_in(met[3])[2] - 0.86) < 0.03


def test_what_no_look_has_shown_is_said_and_a_look_at_it_named_that_goes() -> None:
    """In a practice flight in Isaac Sim that was a board over the arm, 11 times in a row, and the
    answers said to go up, or that the arm is weak to the side."""
    fly = shown(at={**START, "z": 0.3}, hand=True)
    fly.arm.wall = under_the_roof(fly)
    said = fly.no("move_tool", z=0.6)
    met = re.search(
        HOLDS + r"By the looks nothing stands against the hand: what stopped it may be above "
        r"(?:or beside )?the arm, (\d+) to (\d+) cm behind the fingertips, where no look shows "
        r"anything\. `look_at` ",
        said,
    )
    assert met is not None, said
    assert 10 <= int(met[2]) < int(met[3]) <= 40
    look = named(said.replace(" shows that place.", " goes."), "look_at")
    said = fly.ok("look_at", **look)
    assert re.search(r" the point is at \[\d+, \d+\]\.", said)


def test_a_look_from_where_the_arm_stands_against_it_does_not_clear_that_place() -> None:
    """What is within a centimetre of the arm counts as the arm in a look."""
    fly = shown(at={**START, "z": 0.3}, eyes=[LOW], hand=True)
    fly.arm.wall = under_the_roof(fly)
    fly.no("move_tool", z=0.6)
    fly.ok("observe")
    said = fly.no("move_tool", z=0.6)
    assert re.search(r" what stopped it may be above (?:or beside )?the arm, \d+", said), said


def test_a_hand_that_met_what_no_look_shows_is_told_so() -> None:
    """It went down behind something tall, which hides what is under the arm as well."""
    tall: Box = (0.5, 0.0, 0.15), (0.3, 0.2, 0.3), 0.0
    fly = shown(tall, at=START, eyes=[LOW], hand=True)
    fly.arm.wall = lambda p: np.array([p[0], p[1], max(p[2], 0.17)]) if p[1] < -0.15 else p
    said = fly.no("move_tool_path", waypoints=[{"z": 0.4}, {"y": -0.22}, {"z": 0.08}])
    met = re.search(
        r"^Waypoint 3 NOT reached, .* and holds there\. No look shows what stands there, at about "
        r"\((0\.\d\d), (-0\.\d\d), (0\.\d\d)\), nor what is under or beside the arm, \d+",
        said,
    )
    assert met is not None, said
    assert np.linalg.norm(np.array([float(a) for a in met.groups()]) - [0.5, -0.22, 0.17]) < 0.12


class Loose(SolvedArm):
    """One that says it has little hold to the side wherever it is."""

    async def get_state(self) -> RobotState:
        state = await super().get_state()
        state.extras["loose"] = True
        return state


@pytest.mark.parametrize("seen", [True, False])
def test_weakness_is_named_as_the_cause_only_where_all_was_seen_and_nothing_stood_there(
    seen: bool,
) -> None:
    fly = Pilot(Loose("joint"))
    fly.ok("move_tool", **START)
    if seen:
        fly.arm.cameras = shown(at=START).arm.cameras
    fly.ok("observe")
    fly.arm.wall = lambda p: np.array([p[0], max(p[1], 0.1), p[2]])
    said = fly.no("move_tool", y=-0.25)
    assert ("It is weak to the side at this reach." in said) is seen, said
    assert ("By the looks nothing stands there: it may have come along" in said) is seen, said
    assert "`observe` {} shows how it is now. Tool point " in said
