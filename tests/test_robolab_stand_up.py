"""The movement that stands up what lies, through a real `Executor` over the arm of
`test_robolab_verbs.py`, with something stiff in its hand whose far end lies on the ground."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.movements import stand_up
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed

__all__ = ["_loops_closed"]

GROUND, AXIS = 0.05, 0.03
"""How high the ground is, and how high over it the middle line of what lies there, metres."""


class Lies:
    """What the hand holds, as stiff as the grip on it: its far end does not go under the ground.
    It slides up between the pads once it pushes on them with more than `bears` newtons."""

    def __init__(self, arm: SolvedArm, foot: np.ndarray, bears: float) -> None:
        self.arm, self.foot, self.bears = arm, foot, bears
        self.out = g.matrix(arm.tool[3:]).T @ (foot - arm.point)
        self.went: list[float] = []
        self.let_go: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def now(self) -> np.ndarray:
        """From the tool point to that end."""
        return np.asarray(g.matrix(self.arm.tool[3:]) @ self.out)

    def __call__(self, point: np.ndarray) -> np.ndarray:
        if not self.arm.grips:
            self.let_go = self.let_go or (point.copy(), self.now)
            return point
        under = max(0.0, GROUND - float(point[2] + self.now[2]))
        lifts = kinematics.levers(self.arm.q, g.pad_forward(self.arm.closure))[2]
        gives = self.bears * float(lifts @ lifts) / kinematics.STIFFNESS_NM
        if under > gives:
            up = np.array([0.0, 0.0, under - gives])
            self.out, under = self.out + g.matrix(self.arm.tool[3:]).T @ up, gives
        point = point + np.array([0.0, 0.0, under])
        self.went.append(float(np.linalg.norm(point + self.now - self.foot)))
        return point


def lying(
    heading: float,
    far: float,
    arm: type[SolvedArm] = SolvedArm,
    *,
    by_wall: bool = False,
    bears: float = math.inf,
) -> tuple[Pilot, Lies, dict[str, float]]:
    """A pilot whose hand has closed on something near the end that points to `heading`, `far`
    from its other end: across it from above, or on its upper wall from its opening."""
    fly = Pilot(arm("joint", kilos=0.3, thing_mm=5 if by_wall else 40))
    a = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading)), 0.0])
    turned = {"yaw": heading + 180, "pitch": 30, "roll": 90} if by_wall else {"yaw": heading}
    fly.ok("move_tool", x=0.5, y=0.0, z=GROUND + (0.09 if by_wall else AXIS), **turned)
    fly.ok("gripper", action="close")
    foot = np.array([*(fly.arm.point - far * a)[:2], GROUND])
    thing = Lies(fly.arm, foot, bears)
    fly.arm.wall = thing
    return fly, thing, dict(zip("xyz", (float(one) for one in foot), strict=True))


@pytest.mark.parametrize(
    ("heading", "far", "aside"),
    [(0, 0.1, r", turning \d+ degrees aside"), (90, 0.1, ""), (200, 0.2, r", turning .*aside")],
)
def test_what_lies_is_stood_up_and_its_far_end_stays_where_it_is(
    heading: int, far: float, aside: str
) -> None:
    """The hand turns aside only where the wrist has no other way: straight ahead of the robot, or
    straight back to it."""
    fly, thing, foot = lying(heading, far)
    said = fly.ok("stand_up", **foot, back_cm=6)
    assert re.match(rf"Went 90 degrees round its foot{aside}, it was ", said), said
    assert " hangs on the hand: look whether it stands. Tool point (" in said
    assert max(thing.went) < 0.02, "its far end went away"
    assert thing.let_go is not None
    at, out = thing.let_go
    assert abs(out[2] + far) < 0.005, "it leaned as it was let go"
    assert abs(at[2] + out[2] - GROUND) < 0.006, "it was let go in the air, or pressed"
    assert np.linalg.norm(fly.arm.point - at) == pytest.approx(0.06, abs=0.015)


def test_something_held_by_its_upper_wall_is_up_once_the_fingers_point_down() -> None:
    fly, thing, foot = lying(180, 0.07, by_wall=True)
    said = fly.ok("stand_up", **foot)
    assert said.startswith("Went 60 degrees round its foot")
    assert g.matrix(fly.arm.tool[3:])[2, 0] < -0.999
    assert max(thing.went) < 0.02


Turns = dict[int, tuple[float, float]]
"""By how many degrees aside: how far the hand can draw back there, metres, and how far over it the
wrist ends. One that is not named goes no way."""


@pytest.mark.parametrize(
    ("turns", "takes"),
    [
        ({0: (0.2, 0.08), 30: (0.2, 0.08)}, 0),
        ({0: (0.1, 0.08), 30: (0.2, 0.08)}, 30),
        ({0: (0.2, -0.06), -30: (0.2, 0.08)}, -30),
        ({30: (0.1, 0.08), -45: (0.2, -0.06)}, 30),
    ],
    ids=["the least", "more room to draw back", "the wrist out of the ground", "what else goes"],
)
def test_which_turn_aside_it_takes(
    turns: Turns, takes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = g.from_matrix(np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    begin, asked = (np.array([0.6, 0.0, 0.08]), down, None), iter(2 * stand_up.SPINS)

    def goes_by(lays: Any, speed: float) -> tuple[None, None, float]:
        room, wrist = turns.get(next(asked), (0.0, 0.0))
        low, out = (lay(begin)[0](1.0)[0] for lay in lays[1:])
        if float(np.linalg.norm(out - low)) > room:
            raise verbs._No("the wrist runs out of turn")
        return None, None, wrist

    def link_points(q: float) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.0]] * 5 + [[0.0, 0.0, q], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    monkeypatch.setattr(stand_up.kinematics, "link_points", link_points)
    body: Any = SimpleNamespace(
        arm=SimpleNamespace(leaves=lambda: begin),
        joint=True,
        goes_by=goes_by,
        level=lambda: None,
    )
    way = stand_up._Up(body, np.array([0.5, 0.0, 0.05]))
    assert math.degrees(way.finds(body, 0.08)) == pytest.approx(takes)


@pytest.mark.parametrize("lifted", [0.03, 0.09])
def test_what_was_lifted_first_is_let_go_where_it_stands(lifted: float) -> None:
    """`take` lifts what it closes on, and of that stays on top what a hand that goes round by less
    than a quarter does not turn aside. The ground was looked for 4 cm under where it should be."""
    fly, thing, foot = lying(180, 0.07, by_wall=True)
    fly.ok("move_tool", z=float(fly.arm.point[2]) + lifted)
    said = fly.ok("stand_up", **foot)
    assert said.startswith("Went 60 degrees round its foot, it was stopped from below ")
    assert thing.let_go is not None
    at, out = thing.let_go
    assert abs(at[2] + out[2] - GROUND) < 0.006, "it was let go in the air, or pressed"


@pytest.mark.parametrize("near", [0.025, -0.02])
def test_a_foot_that_was_named_beside_its_place_is_borne(near: float) -> None:
    """Too near, and the far end is in the ground by so much, though nothing slides in the hand;
    too far, and it hangs so high over it."""
    fly, thing, foot = lying(90, 0.12)
    fly.ok("stand_up", **{**foot, "y": foot["y"] + near})
    assert thing.let_go is not None
    at, out = thing.let_go
    assert abs(at[2] + out[2] - GROUND) < 0.006, "it was let go in the air, or pressed"


def test_what_slides_up_in_a_weak_grip_as_it_stands_is_let_go_of_all_the_same() -> None:
    """It pushes on the hand with little over 1 N, which reads as 2 and more as it begins, but not
    as the 5 of a touch."""
    fly, _, foot = lying(90, 0.1, bears=1.2)
    said = fly.ok("stand_up", **foot)
    assert ", it was stopped from below with the tool point at " in said


def test_the_hand_does_not_slide_down_along_what_stood_before_it_was_set_down() -> None:
    """Its end was named too near, so it is on the ground before the way round is over, and pushes
    on the hand from there on as hard as the grip bears. No push is new on the way down."""
    fly, thing, foot = lying(90, 0.12, bears=4.0)
    said = fly.ok("stand_up", **{**foot, "y": foot["y"] + 0.02})
    told = re.search(r", it was stopped from below with the tool point at \(.*?\), (.*?) cm", said)
    assert told and float(told[1]) < 2.5, said
    assert thing.let_go is not None


def test_what_cannot_be_stood_up_so_is_said_and_nothing_moves() -> None:
    fly, _, foot = lying(90, 0.1)
    steps = fly.arm.steps
    said = fly.no("stand_up", **{**foot, "y": float(fly.arm.point[1])})
    assert said.startswith("Not moved: that point is 0 cm beside the tool point and 3 cm under it.")
    assert fly.arm.steps == steps
    fly.ok("gripper", action="open")
    said = fly.no("stand_up", **foot)
    assert said.startswith("Not moved: the hand holds nothing. Close it near the end that is to ")


class Slips(SolvedArm):
    """One out of whose hand it slips on the way round."""

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        if self.grips and self.point[2] > 0.12:
            self.kilos, self.thing_mm = 0.0, 0.0


def test_what_slips_out_or_meets_something_on_the_way_round_is_said() -> None:
    fly, _, foot = lying(90, 0.15, Slips)
    said = fly.no("stand_up", **foot)
    assert re.match(r"What the hand held is gone, \d\d of 90 degrees round\. ", said), said
    fly, thing, foot = lying(90, 0.15)

    def under(point: np.ndarray) -> np.ndarray:
        return np.minimum(thing(point), [9.0, 9.0, 0.12])

    fly.arm.wall = under
    said = fly.no("stand_up", **foot)
    assert re.match(r"Stopped \d\d of 90 degrees round, with \d+ N: something is in the ", said)
    assert "gripper closed at 40 mm" in said
