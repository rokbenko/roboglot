"""The movements that press, each through a real `Executor` over the arm of
`test_robolab_verbs.py`, and under its hand something that pushes back as a spring does."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements.body import Body
from tests.test_robolab_verbs import (
    STEP,
    Loses,
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    holding,
    point_in,
)

__all__ = ["_loops_closed"]

FIRM = 50_000.0
"""Newtons a metre."""


class Cushion:
    """Under the tool point, `top` metres high: it pushes back by `stiff` newtons for every metre it
    is pressed in, and is firm from `gives` metres on. In a step the arm gives way to that by a
    share of what it would in the end, and a little to a side."""

    def __init__(self, arm: SolvedArm, top: Any, stiff: float = FIRM, gives: float = math.inf):
        self.arm, self.stiff, self.gives = arm, stiff, gives
        self.top = top if callable(top) else lambda point: top
        self.pushes: list[float] = []

    def __call__(self, point: np.ndarray) -> np.ndarray:
        deep = float(self.top(point) - point[2])
        if deep <= 0:
            self.pushes.append(0.0)
            return point
        moves = self.arm.levers(np.array(self.arm.q))
        eases = (1 - math.exp(-STEP / kinematics.LAG_S)) * moves @ moves[2] / 400
        push = deep / (1 / self.stiff + eases[2])
        if push / self.stiff > self.gives:
            push = (deep - self.gives + self.stiff * self.gives / FIRM) / (1 / FIRM + eases[2])
        self.pushes.append(push)
        return np.asarray(point + push * eases)


def over(top: Any, stiff: float = FIRM, gives: float = math.inf) -> tuple[Pilot, Cushion]:
    """The shut hand 4 cm over it, fingers straight down."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.14)
    fly.ok("gripper", action="close")
    thing = Cushion(fly.arm, top, stiff, gives)  # type: ignore[arg-type]
    fly.arm.wall = thing
    return fly, thing


# ── press ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("newtons", "stiff", "gives", "yields_mm"),
    [
        (4, FIRM, math.inf, 0),
        (10, FIRM, math.inf, 0),
        (35, FIRM, math.inf, 1),
        (20, 2000.0, math.inf, 10),
        (15, 1500.0, 0.004, 4),
    ],
)
def test_it_presses_as_hard_as_it_was_told_on_what_is_firm_and_what_is_soft(
    newtons: float, stiff: float, gives: float, yields_mm: float
) -> None:
    fly, thing = over(0.1, stiff, gives)
    said = fly.ok("press", z=0.08, newtons=newtons, seconds=1)
    found = re.match(
        r"Touched at \(.*\) after [34]\.\d cm, pressed with (\d+) N, (\d+) to (\d+), for 1 s, and "
        r"that gave way by (\d+) mm\. Drew back 3 cm, took \d\.\d s\. Tool point \(",
        said,
    )
    assert found is not None, said
    middle, least, most, gave = (float(number) for number in found.groups())
    assert point_in(said) == pytest.approx([0.5, 0.1, 0.1], abs=0.003)
    near = max(1.0, 0.2 * newtons)
    assert middle == pytest.approx(newtons, abs=near) and most - least <= 2 * near
    assert gave == pytest.approx(yields_mm, abs=1.5)
    pressed = [push for push in thing.pushes if abs(push - newtons) <= near]
    assert len(pressed) >= 15, "for a second, by what it really felt"
    assert max(thing.pushes) <= max(1.25 * newtons, newtons + 3), "and never much harder"
    assert thing.pushes[-1] == 0 and fly.arm.point[2] == pytest.approx(0.13, abs=0.012)


def test_what_gives_way_as_far_as_the_point_was_not_pressed_as_told() -> None:
    fly, thing = over(0.1, 400.0)
    said = fly.no("press", z=0.08, newtons=20)
    found = re.match(
        r"Not pressed as told: touched at \(.*\) after \d\.\d cm, it gave way as far as the point, "
        r"by (\d+) mm at (\d+) N\. Drew back 3 cm, took ",
        said,
    )
    assert found is not None, said
    assert float(found[1]) == pytest.approx(20, abs=4) and 4 <= float(found[2]) <= 9
    assert max(thing.pushes) == pytest.approx(8, abs=1.5) and thing.pushes[-1] == 0
    assert fly.arm.point[2] == pytest.approx(0.126, abs=0.012)


def test_a_press_goes_back_no_further_than_where_it_began() -> None:
    fly, _ = over(0.13)
    said = fly.ok("press", z=0.11, seconds=0, back_cm=10)
    assert "for 0 s" in said and "Drew back 1 cm, took " in said
    assert fly.arm.point[2] == pytest.approx(0.14, abs=verbs.ARRIVED_M)


def test_a_press_at_nothing_says_so_and_one_that_cannot_be_gone_moves_nothing() -> None:
    fly = Pilot(SolvedArm("joint"))
    sent = len(fly.arm.sent)
    assert fly.no("press").startswith("Not moved: the tool point is there already. Name a point be")
    assert fly.no("press", x=1.4).startswith("Not moved: ")
    assert len(fly.arm.sent) == sent
    said = fly.no("press", z=0.3)
    assert re.match(r"Touched nothing on 4\.\d cm, took \d\.\d s\. Tool point \(", said), said


def test_an_arm_whose_joints_nobody_knows_presses_no_named_push() -> None:
    fly = Pilot(SolvedArm("abs_ik", wall=floor(0.1)))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.14)
    assert fly.no("press", z=0.06).startswith("Stopped, it goes no further: after 4.0 cm, took ")


def test_a_press_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.17)
    said = fly.no("press", z=0.24)
    assert re.match(r"What the hand held is gone, after \d\.\d cm, took ", said), said


@pytest.mark.parametrize("newtons", [5.0, 20.0])
def test_a_light_push_stays_as_hard_where_the_hand_is_pushed_from_a_side(
    newtons: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The arm gives way aslant, so that lifts the hand off what it presses on. It is made up for in
    full, however light the push and however slowly it may go: 5 N had come to rest at 3 or 4."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2, pitch=50)
    body = fly.run(Body.of(fly.executor.context()))
    way = matrix(body.arm.turn)[:, 0]
    gives = body._moves @ body._moves.T / kinematics.STIFFNESS_NM
    aslant = gives @ way - (way @ gives @ way) * way
    push = -newtons * way - 0.8 * newtons * aslant / np.linalg.norm(aslant)
    monkeypatch.setattr(Body, "felt", property(lambda _: push))
    body.leans(way, newtons, body.arm.at, 0.005)
    assert way @ gives @ (body.presses + push) == pytest.approx(0, abs=1e-6), "it stays there"

    monkeypatch.setattr(Body, "felt", property(lambda _: np.zeros(3)))
    body.leans(way, newtons, body.arm.at, 0.005)
    ahead = 0.005 * kinematics.LAG_S  # where nothing pushes yet, no faster than it may
    assert way @ gives @ body.presses == pytest.approx(min(newtons * way @ gives @ way, ahead))
