"""The small general movements, each through a real `Executor` over the arm of
`test_robolab_verbs.py`: seven joints on springs, that something may stand in the way of."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import kinematics
from roboglot_robolab.movements import MOVEMENTS
from roboglot_robolab.movements.body import Body, movement
from tests.test_robolab_verbs import (
    Loses,
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    holding,
    point_in,
)

__all__ = ["_loops_closed"]


def beside(y: float) -> Callable[[np.ndarray], np.ndarray]:
    """Something as high as the arm reaches, that ends the way to the right."""
    return lambda point: np.array([point[0], max(point[1], y), point[2]])


def test_a_card_is_short_and_a_name_is_nobody_elses() -> None:
    assert [one.name for one in MOVEMENTS if len(one.card) > 450] == []
    offered = list(verbs.robolab_verbs())
    assert len(offered) == len(set(offered)) and offered[-len(MOVEMENTS) :] == [
        one.name for one in MOVEMENTS
    ]


# ── feel ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("to", "wall", "at"),
    [({"z": 0.02}, floor(0.1), [0.5, 0.1, 0.1]), ({"y": -0.3}, beside(-0.05), [0.5, -0.05, 0.25])],
)
@pytest.mark.parametrize("speed", [0.03, 0.2])
def test_feeling_ends_at_what_is_in_the_way_and_presses_no_more(
    to: dict[str, float], wall: Any, at: list[float], speed: float
) -> None:
    fly = Pilot(SolvedArm("joint", wall=wall))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.25)
    said = fly.ok("feel", **to, speed=speed)
    assert said.startswith("Touched at (") and point_in(said) == pytest.approx(at, abs=0.002)
    assert "after 15.0 cm, with " in said
    fly.arm.wall = lambda point: point
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(at, abs=0.003), "it had gone on pressing"


def test_an_arm_whose_joints_nobody_knows_stops_where_it_goes_no_further() -> None:
    fly = Pilot(SolvedArm("abs_ik", wall=floor(0.1)))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.25)
    said = fly.ok("feel", z=0.02)
    assert said.startswith("Stopped at (0.500, 0.100, 0.100) after 15.0 cm, took ")


@pytest.mark.parametrize(
    ("kilos", "inertia", "lag"),
    [(0.0, 0.0, 0.2), (0.0, 1.0, 0.2), (1.5, 1.0, 0.2), (1.5, 1.0, 0.155)],
)
def test_the_arms_own_weight_and_what_it_carries_are_no_touch(
    kilos: float, inertia: float, lag: float
) -> None:
    arm: dict[str, float] = {"inertia": inertia, "lag": lag}
    fly = holding(kilos, **arm) if kilos else Pilot(SolvedArm("joint", **arm))
    fly.ok("move_tool", z=0.25)
    for x, y, z, speed in ((0.6, 0.2, 0.15, 0.2), (0.45, -0.2, 0.35, 0.1), (0.5, 0.1, 0.2, 0.05)):
        said = fly.ok("feel", x=x, y=y, z=z, speed=speed)
        assert said.startswith("Touched nothing on "), said
        assert fly.arm.point == pytest.approx([x, y, z], abs=verbs.ARRIVED_M)


@pytest.mark.parametrize("kilos", [0.3, 2.3])
def test_what_the_hand_holds_touches_for_it(kilos: float) -> None:
    fly = holding(kilos)
    stood = fly.arm.point.copy()
    fly.ok("move_tool", z=0.25)
    said = fly.ok("feel", z=0.02)
    assert said.startswith("Touched at (") and "gripper closed at 36 mm" in said
    assert fly.arm.point[2] == pytest.approx(stood[2], abs=0.004)


def test_feeling_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.15)
    said = fly.no("feel", z=0.4)
    assert re.match(r"What the hand held is gone, after \d+ cm\. Tool point \(", said), said
    assert fly.arm.point[2] < 0.25, "it was gone at 0.2, and the hand had not shut before 0.23"


def test_a_way_that_cannot_be_gone_is_refused_before_anything_moves() -> None:
    fly = Pilot(SolvedArm("joint"))
    sent = len(fly.arm.sent)
    assert fly.no("feel", x=1.4).startswith("Not moved: ")
    assert fly.no("feel").startswith("Not moved: the tool point is there already.")
    assert len(fly.arm.sent) == sent


def test_joints_stand_as_a_drive_holds_them() -> None:
    """What a touch is reckoned by: RoboLab's own spring and damper."""
    assert kinematics.STIFFNESS_NM == 400 and pytest.approx(0.2) == kinematics.LAG_S


# ── what a movement moves with ───────────────────────────────────────────────────────────────


def test_a_hand_goes_along_a_wall_and_presses_on_it() -> None:
    """Sent 10 mm aside into a wall, on a way along it: it gets to the end, and feels the wall on
    the side where it is, about as hard as the arm's springs say."""
    fly = Pilot(SolvedArm("joint", wall=beside(-0.1)))
    fly.ok("move_tool", x=0.45, y=-0.1, z=0.25)
    felt: list[np.ndarray] = []

    async def run(body: Body, _: Any) -> str:
        def press(body: Body) -> bool:
            felt.append(body.felt)
            body.aside = np.array([0.0, max(body.aside[1] - 0.002, -0.01), 0.0])
            return False

        return await body.line(np.array([0.6, -0.1, 0.25]), speed=0.05, until=press, most_n=60)

    said = fly.run(movement(run)(fly.executor.context(), None))
    assert said.summary.startswith("there "), said.summary
    assert fly.arm.point == pytest.approx([0.6, -0.1, 0.25], abs=verbs.ARRIVED_M)
    pushes = np.array(felt[8:-4])
    assert np.all((pushes[:, 1] > 5) & (pushes[:, 1] < 12)), pushes[:, 1]
    assert np.all(pushes[:, 1] > np.abs(pushes[:, [0, 2]]).max(axis=1))
