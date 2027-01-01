"""The movement that stands up what lies, or what hangs askew in the hand, through a real
`Executor` over the arm of `test_robolab_verbs.py`, with something stiff in its hand."""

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
from roboglot_robolab.movements import grips, lies, named, placed, set_down, stand_up, tilts
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, floor, point_in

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
    """That wall comes to lie flat between the pads, so the hand turns only by the 60 degrees that
    it is off straight down. It stands with its rim as high as it is long, and as far beyond its
    foot as that wall was over the ground."""
    fly, _, foot = lying(180, 0.07, by_wall=True)
    fly.arm.wall = floor(GROUND + 0.07)
    said = fly.ok("stand_up", **foot)
    assert said.startswith("Went 90 degrees round its foot")
    assert point_in(said) == pytest.approx([foot["x"] + 0.09, 0.0, GROUND + 0.07], abs=0.012)
    assert g.matrix(fly.arm.tool[3:])[2, 0] < -0.999


Turns = dict[int, tuple[float, float]]
"""By how many degrees aside: how far the hand can draw back there, metres, and how far over it the
wrist ends. One that is not named goes no way."""


@pytest.mark.parametrize(
    ("turns", "takes", "first"),
    [
        ({0: (0.2, 0.08), 30: (0.2, 0.08)}, 0, None),
        ({0: (0.1, 0.08), 30: (0.2, 0.08)}, 30, None),
        ({0: (0.2, -0.06), -30: (0.2, 0.08)}, -30, None),
        ({30: (0.1, 0.08), -45: (0.2, -0.06)}, 30, None),
        ({0: (0.2, 0.08), 60: (0.2, 0.08)}, 60, 60),
        ({0: (0.2, 0.08), 60: (0.1, 0.08)}, 0, 60),
    ],
    ids=[
        "the least",
        "more room to draw back",
        "the wrist out of the ground",
        "what else goes",
        "that it was named with",
        "but not where that goes badly",
    ],
)
def test_which_turn_aside_it_takes(
    turns: Turns, takes: int, first: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = g.from_matrix(np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    spins = [*(() if first is None else (first,)), *stand_up.SPINS]
    begin, asked = (np.array([0.6, 0.0, 0.08]), down, None), iter(2 * spins)

    def goes_by(lays: Any, speed: float, begin: Any) -> tuple[None, None, float]:
        room, wrist = turns.get(next(asked), (0.0, 0.0))
        low, out = (lay(begin)[0](1.0)[0] for lay in lays[1:])
        if float(np.linalg.norm(out - low)) > room:
            raise verbs._No("the wrist runs out of turn")
        return None, None, wrist

    def link_points(q: float) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.0]] * 5 + [[0.0, 0.0, q], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    monkeypatch.setattr(stand_up.kinematics, "link_points", link_points)
    body: Any = SimpleNamespace(
        arm=SimpleNamespace(leaves=lambda: begin), joint=True, goes_by=goes_by
    )
    line = np.cross(verbs._Z, [1.0, 0.0, 0.0])
    way = lies.Up(begin[0], down, np.array([0.5, 0.0, 0.05]), line)
    named_with = None if first is None else math.radians(first)
    assert math.degrees(stand_up._finds(body, way, 0.08, named_with)) == pytest.approx(takes)


@pytest.mark.parametrize("lifted", [0.03, 0.09])
def test_what_was_lifted_first_is_let_go_where_it_stands(lifted: float) -> None:
    """`take` lifts what it closes on, and a quarter of a turn takes that aside: the hand ends as
    high over the foot as it was beside it."""
    fly, thing, foot = lying(90, 0.1)
    fly.ok("move_tool", z=float(fly.arm.point[2]) + lifted)
    said = fly.ok("stand_up", **foot)
    assert re.match(r"Went 90 degrees round its foot(, turning .*)?, it was stopped from be", said)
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
    said = fly.no("stand_up", x=foot["x"])
    assert said.startswith("Not moved: name all of x, y and z of its foot, or none of them.")
    assert fly.arm.steps == steps
    fly.ok("gripper", action="open")
    said = fly.no("stand_up", **foot)
    assert said.startswith("Not moved: the hand holds nothing. `measure` what lies there: its ")


def by_number(fly: Pilot, *its: named.Named) -> None:
    """The grips that `measure` has named, as it leaves them."""
    fly.ok("report_state")
    verbs._MEMORIES[fly.arm.move_lock].grips = its


def grip(kind: Any, number: int, **more: Any) -> Any:
    """One from straight above, 10 cm from the foot of what lies along y."""
    at, angles = np.array([0.5, 0.06, GROUND + AXIS]), (90.0, 90.0, 0.0)
    marks = grips.Marks(0.9, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.3)
    rated = grips.Rated(at, named.hand_of(angles), marks)
    return kind(number, at, angles, at + 0.1 * verbs._Z, rated, 0.0, AXIS, **more)


FOOT, OUT = np.array([0.5, -0.04, GROUND]), np.array([0.0, 1.0, 0.0])


def test_a_grip_by_its_number_is_gone_to_and_closed_on_and_the_thing_stood_up_in_one_go() -> None:
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=40))
    by_number(fly, grip(lies.Upright, 4, foot=FOOT, up=OUT))
    some: list[Lies] = []

    def wall(point: np.ndarray) -> np.ndarray:
        if fly.arm.grips and not some:
            some.append(Lies(fly.arm, FOOT, math.inf))
        return some[0](point) if some else point

    fly.arm.wall = wall
    said = fly.ok("stand_up", grip=4)
    assert re.match(
        r"Went to grip 4, closed on 40 mm at \(0\.\d+, 0\.06\d, 0\.08\d\), went 90 degrees round "
        r"its foot, .*it was stopped from below with the tool point at ",
        said,
    ), said
    [thing] = some
    assert thing.let_go is not None and max(thing.went) < 0.02, "its foot went away"
    at, out = thing.let_go
    assert abs(out[2] + 0.1) < 0.006, "it leaned as it was let go"
    assert abs(at[2] + out[2] - GROUND) < 0.006, "it was let go in the air, or pressed"


def test_a_grip_to_take_it_by_is_none_to_stand_it_up_by_and_nothing_moves() -> None:
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=40))
    by_number(fly, grip(named.Named, 4))
    steps = fly.arm.steps
    assert fly.no("stand_up", grip=4).startswith("Not moved: grip 4 is one to take it by. To stan")
    assert fly.no("stand_up", grip=5).startswith("Not moved: there is no grip 5: `measure` names ")
    assert fly.arm.steps == steps


def hanging(
    monkeypatch: pytest.MonkeyPatch, *turned: float, up: np.ndarray | None = None
) -> tuple[Pilot, tilts.Hung]:
    """A hand that has lifted a box that lay along x by 12 cm. It closed 3 cm beside its middle, and
    by each look from there on the box has turned in it by so many degrees about its pads. `up`: the
    way to its open end, if it has one."""
    fly = Pilot(SolvedArm("joint", kilos=0.3, thing_mm=40))
    fly.ok("move_tool", x=0.53, y=0.0, z=GROUND + AXIS, yaw=0)
    fly.ok("gripper", action="close")
    memory, at = verbs._MEMORIES[fly.arm.move_lock], np.array([0.53, 0.0, GROUND + AXIS])
    lines = np.linspace(0.44, 0.56, 13), (-0.03, 0.03), np.linspace(0.05, 0.11, 7)
    own = np.array([[x, y, z] for x in lines[0] for y in lines[1] for z in lines[2]])
    size = placed.Size(np.array([0.5, 0.0]), 0.0, 0.12, 0.06, GROUND, 0.06, own, False, 0.0, up)
    memory.measured, memory.closed = (size,), (at, verbs.rotation_of(0, 90, 0), 1.0)
    some = [
        tilts.Hung(
            placed.Held(size, *memory.closed[:2]),
            g.matrix(g.turned([0.0, 1.0, 0.0], math.radians(degrees))),
            np.zeros(3),
        )
        for degrees in turned
    ]
    looks = iter(some)
    monkeypatch.setattr(tilts, "hung", lambda memory, look: next(looks))
    monkeypatch.setattr(tilts.Hung, "ground", lambda its, look: GROUND)

    def wall(point: np.ndarray) -> np.ndarray:
        if not fly.arm.grips:
            return point
        under = GROUND - float(some[0].now(point, fly.arm.tool[3:])[:, 2].min())
        return np.asarray(point + max(0.0, under) * verbs._Z)

    fly.arm.wall = wall
    fly.ok("move_tool", z=GROUND + AXIS + 0.12)
    return fly, some[0]


def test_what_hangs_askew_is_turned_upright_by_a_look_and_let_go_of_as_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly, its = hanging(monkeypatch, 35, 35)
    up = its.line(fly.arm.point, fly.arm.tool[3:])
    before = fly.arm.tool[3:].copy()
    said = fly.ok("stand_up")
    assert re.match(
        r"Turned it by 55 degrees.*, by a look it is 0 degrees off upright, though no look told "
        "which of its ends is to be on top, it was s",
        said,
    )
    turned = g.matrix(fly.arm.tool[3:]) @ g.matrix(before).T
    assert turned @ up == pytest.approx([0.0, 0.0, 1.0], abs=0.02)
    lowest = its.now(point_in(said), fly.arm.tool[3:])[:, 2].min()
    assert lowest == pytest.approx(GROUND, abs=0.006), "it was let go in the air, or pressed"


def test_a_grip_to_stand_it_up_by_goes_for_what_was_taken_by_another_one_since(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It hangs in the hand already, so the hand does not go back to that grip: it turns it up from
    there, as it does without a number."""
    fly, _ = hanging(monkeypatch, 35, 35)
    [size] = verbs._MEMORIES[fly.arm.move_lock].measured
    foot, out = np.array([0.56, 0.0, GROUND]), np.array([-1.0, 0.0, 0.0])
    verbs._MEMORIES[fly.arm.move_lock].grips = (grip(lies.Upright, 4, foot=foot, up=out, of=size),)
    assert fly.ok("stand_up", grip=4).startswith("Turned it by 55 degrees")


def test_what_still_leans_by_the_look_after_that_is_not_let_go_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly, _ = hanging(monkeypatch, 35, 15)
    said = fly.no("stand_up")
    assert re.match(
        r"Not let go: by a look it is still 20 degrees off upright\. `stand_up` \{\} turns it by "
        r"that\. Before that: turned it by 55 degrees.*gripper closed at 40 mm",
        said,
    ), said


def test_what_did_not_come_up_with_the_hand_by_the_look_is_not_let_go_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hand went round its foot by the number of a grip, and it turned back between the pads."""
    fly, its = hanging(monkeypatch, 90)
    fly.ok("gripper", action="open")
    fly.arm.wall = lambda point: point
    monkeypatch.setattr(tilts, "hung", lambda memory, look: its)
    of = its.its.size
    by_number(fly, grip(lies.Upright, 4, foot=FOOT, up=OUT, of=of))
    said = fly.no("stand_up", grip=4)
    assert re.match(
        r"Not let go: by a look it is still (8\d|90) degrees off upright\. `stand_up` \{\} turns "
        r"it by that\. Before that: went to grip 4; closed on 40 mm .*; went 90 degrees round its ",
        said,
    ), said
    assert "gripper closed at 40 mm" in said


def test_the_hand_goes_no_deeper_than_the_look_says_that_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Something light stands before the hand feels it. That slid down along it, 3 cm far once,
    until it lay on the ground itself and could not draw back."""
    fly, its = hanging(monkeypatch, 0)
    fly.ok("gripper", action="open")
    low: list[float] = []

    def wall(point: np.ndarray) -> np.ndarray:
        if fly.arm.grips:
            low.append(float(its.now(point, fly.arm.tool[3:])[:, 2].min()))
        return point

    fly.arm.wall = wall
    monkeypatch.setattr(tilts, "hung", lambda memory, look: its)
    by_number(fly, grip(lies.Upright, 4, foot=FOOT, up=OUT, of=its.its.size))
    said = fly.ok("stand_up", grip=4)
    assert re.search(r", by a look it is 0 degrees off upright, \S+ cm down it felt no touch", said)
    assert "but stands by what was measured, opened to 85 mm" in said
    assert low[-1] == pytest.approx(GROUND - set_down.KNOWN_M, abs=0.006)


@pytest.mark.parametrize("opens", [True, False])
def test_what_hangs_askew_as_it_is_set_down_may_lie_then_and_that_is_said(
    opens: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of something closed that lay nobody knows whether it is to stand."""
    fly, _ = hanging(monkeypatch, 0, up=np.array([1.0, 0.0, 0.0]) if opens else None)
    said = fly.ok("set_down", down_cm=14)
    asked = " It hung 90 degrees off upright before that: if it lies there now, `measure` it, and "
    assert (asked in said) == opens


def test_what_nobody_has_measured_is_set_down_and_measured_first() -> None:
    fly, _, _ = lying(90, 0.1)
    fly.ok("move_tool", z=0.2)
    steps = fly.arm.steps
    said = fly.no("stand_up")
    assert said.startswith("Not moved: how it hangs is not known, since nobody has measured it. ")
    assert "Set it down, `set_down` {}, and `measure` it there: " in said
    assert fly.arm.steps == steps


class Slips(SolvedArm):
    """One out of whose hand it slips on the way round."""

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        if self.grips and self.point[2] > 0.12:
            self.kilos, self.thing_mm = 0.0, 0.0


@pytest.mark.parametrize("measured", [False, True])
def test_what_slips_out_or_meets_something_on_the_way_round_is_said(measured: bool) -> None:
    """And what goes on from there: a look at how it hangs, which only what was measured tells."""
    fly, _, foot = lying(90, 0.15, Slips)
    said = fly.no("stand_up", **foot)
    assert re.match(
        r"Nothing hangs in the hand: what it held is gone, \d\d of 90 degrees round\. The hand is "
        r"open and \d+ cm from there, took \d+\.\d s\. Look what is there now: `",
        said,
    ), said
    fly, thing, foot = lying(90, 0.15)
    if measured:
        memory, lines = verbs._MEMORIES[fly.arm.move_lock], np.linspace(-0.15, 0.03, 19)
        highs = (0.05, 0.08, 0.11)
        own = np.array([[x, y, z] for x in (0.47, 0.53) for y in lines for z in highs])
        box = np.array([0.5, -0.06]), 90.0, 0.18, 0.06, GROUND, 0.06
        memory.measured = (placed.Size(*box, own, False, 0.0),)
        memory.closed = fly.arm.point.copy(), fly.arm.tool[3:].copy(), 1.0

    def under(point: np.ndarray) -> np.ndarray:
        return np.minimum(thing(point), [9.0, 9.0, 0.12])

    fly.arm.wall = under
    said = fly.no("stand_up", **foot)
    assert re.match(r"Stopped \d\d of 90 degrees round, with \d+ N: something is in the ", said)
    assert "gripper closed at 40 mm" in said
    then = "`stand_up` {} turns it by the rest, by" if measured else "Set it down, `set_down` {}, "
    assert f"and it is still held. {then}" in said


def test_what_is_stopped_so_near_the_end_that_it_comes_to_stand_by_itself_is_let_go_of() -> None:
    """Something beside it ends the way 5 to 10 degrees before its end."""
    fly, thing, foot = lying(90, 0.15)

    def beside(point: np.ndarray) -> np.ndarray:
        return np.maximum(thing(point), [-9.0, -0.11 if fly.arm.grips else -9.0, -9.0])

    fly.arm.wall = beside
    said = fly.ok("stand_up", **foot)
    found = re.match(r"Went (\d\d) of 90 degrees round its foot", said)
    assert found and 80 <= int(found[1]) < 85, said
    assert thing.let_go is not None and not fly.arm.closed
