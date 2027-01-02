"""The movement that sets something heavy over before it slides out of the hand, through a real
`Executor` over the arm of `test_robolab_verbs.py`, with a thing in it that does slide."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.evalrun import pilot
from roboglot_robolab.farend import kinematics
from roboglot_robolab.movements import hop
from roboglot_robolab.movements.body import Body
from tests.test_robolab_measure import scene
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import STEP, THIN, Loses, Pilot, SolvedArm, _loops_closed, point_in

__all__ = ["_loops_closed"]

GRIP = 0.04
"""How high over the ground under it the thing is gripped, metres."""


class Heavy:
    """What the hand has closed on stands on the ground, which is as high as `ground` says at each
    place, and there it slides on by no more than a third of the way it is pulled. In the air it
    slides down between the pads by so many metres a second while the hand moves."""

    def __init__(
        self, arm: SolvedArm, ground: Callable[[np.ndarray], float], slides: float
    ) -> None:
        self.arm, self.ground, self.slides = arm, ground, slides
        self.under = GRIP
        """How far the lower side of the thing is under the tool point."""
        self.last = arm.point
        self.slid = 0.0
        """How far it had slid by the time the hand opened last."""

    def __call__(self, point: np.ndarray) -> np.ndarray:
        if not self.arm.grips:
            self.slid = max(self.slid, self.under - GRIP)
            self.under, self.last = GRIP, point
            return point
        stands, went = self.ground(point) + self.under, np.linalg.norm(point - self.last)
        if point[2] > stands:
            self.under += self.slides * STEP * bool(went > 0.02 * STEP)
            self.last = point
            return point
        rubs = self.last + (point - self.last) / 3
        self.last = np.array([*rubs[:2], stands])
        return self.last


class Along(Heavy):
    """The same held from the side: no palm is over its top. So where it stands the hand goes on
    down along it, and is pushed up on that way by so many newtons, or still bears as many of what
    it weighs, where they are below 0."""

    rubs_n = -3.0

    def __call__(self, point: np.ndarray) -> np.ndarray:
        stood = super().__call__(point)
        if not self.arm.grips or stood[2] <= point[2]:
            return stood
        moves = self.arm.levers(self.arm.q)[2]
        up_n = 9.81 * self.arm.kilos + self.rubs_n  # its weight, which hangs on the arm all along
        height = min(stood[2], point[2] + up_n * float(moves @ moves) / kinematics.STIFFNESS_NM)
        self.under -= stood[2] - height
        self.last = np.array([*stood[:2], height])
        return self.last


def level(_: np.ndarray) -> float:
    return 0.0


def round_it(
    ground: Callable[[np.ndarray], float] = level,
    *,
    kilos: float = 1.0,
    slides: float = 0.017,
    arm: type[SolvedArm] = SolvedArm,
    held: type[Heavy] = Heavy,
    **options: Any,
) -> Pilot:
    """The open hand round something heavy that stands on the ground."""
    made = arm("joint", **{"kilos": kilos, "thing_mm": 36, **options})
    made.wall = held(made, ground, slides)
    fly = Pilot(made)
    fly.ok("move_tool", x=0.5, y=0.1, z=GRIP)
    return fly


def ready(said: str) -> list[dict[str, Any]]:
    """The hops that an answer gives, one after the other, as `robot_run_verbs` takes them. A look
    ends each such chain."""
    _, _, sent = said.partition("`robot_run_verbs` ")
    steps = json.JSONDecoder().raw_decode(sent)[0]["steps"]
    assert steps.pop() == {"verb": "observe"}
    assert {step.pop("verb") for step in steps} == {"hop"}
    return [step["params"] for step in steps]


def chain(fly: Pilot, **asked: Any) -> list[str]:
    """What each hop of a longer way said, by the calls that its refusal gives, as they are."""
    return [fly.ok("hop", **one) for one in ready(fly.no("hop", **asked))]


def test_it_is_over_before_the_thing_has_slid_out_and_the_next_follows_at_once() -> None:
    """At 17 mm a second, as 1 kg did in what others recorded, it is a matter of the time in the
    air. The hand stays round the thing, open and as high as it was."""
    fly = round_it()
    for y in (-0.15, 0.08):
        was = fly.arm.point.copy()
        fly.arm.wall.slid = 0.0
        said = fly.ok("hop", y=y, each_cm=30)
        assert re.match(
            r"Closed on 36 mm, 2[2-5] cm on, stood with the tool point at \(0\.\d+, -?0\.\d+, "
            r"0\.0\d\d\).*, opened to 85 mm, took [23]\.\d s\. The hand is open round it still: "
            r"look whether it stands\. Tool point \(",
            said,
        ), said
        assert 0.005 < fly.arm.wall.slid < 0.02
        assert not fly.arm.closed and abs(fly.arm.point[1] - was[1]) > 0.2
        assert fly.arm.point[2] == pytest.approx(GRIP, abs=0.006), "as low as it was gripped"
        assert fly.arm.point[:2] == pytest.approx([0.5, y], abs=0.03), "and round it, not at x, y"


def test_a_way_longer_than_one_hop_is_answered_with_the_calls_that_lead_there() -> None:
    """Nothing moves, and every number that the call had stands in each of them. The leaderboard's
    form takes no motion that code repeats by a rule of its own."""
    fly = round_it()
    was, sent = fly.arm.point.copy(), len(fly.arm.sent)
    said = fly.no("hop", y=-0.15)
    assert said.startswith(
        "Not moved: that is 25 cm, and one hop goes 8 at most. In several: `robot_run_verbs` "
        '{"steps": [{"verb": "hop", "params": {"x": 0.5, "y": 0.038}}, {"verb": "hop", '
    ), said
    assert 'observe"}]}. Or name each_cm 25 to go there in one, which loses what is heavy ' in said
    assert ready(said) == [{"x": 0.5, "y": y} for y in (0.038, -0.025, -0.087, -0.15)]
    assert len(fly.arm.sent) == sent and fly.arm.point == pytest.approx(was, abs=1e-6)
    kept = {"each_cm": 9.0, "over_cm": 4.0, "speed": 0.5}
    asked = ready(fly.no("hop", x=0.55, y=-0.1, z=GRIP + 0.01, **kept))
    assert [one.items() >= kept.items() for one in asked] == [True] * 3
    assert [one.get("z") for one in asked] == [None, None, GRIP + 0.01]
    # as many as go into one such call, and a longest one that can be named
    said = fly.no("hop", y=-0.35, each_cm=3)
    assert len(ready(said)) + 1 == hop.MOST == pilot.CHAIN_MAX, "with the look at its end"
    assert "}, and so on from there." in said
    assert "Or name each_cm 45 " in said and "Or name" not in fly.no("hop", x=0.4, y=-0.42)


def test_a_long_way_is_a_chain_of_hops_and_it_stands_between_them() -> None:
    """So it never slides for longer than one of them takes."""
    fly, stood = round_it(), []

    async def beside() -> None:
        if not fly.arm.grips:
            stood.append(round(float(fly.arm.point[1]), 2))

    fly.arm.beside = beside
    told = chain(fly, y=-0.15)
    one = (
        r"Closed on 36 mm, [5-8] cm on, stood with the tool point at \(0\.\d+, -?0\.\d+, "
        r"0\.0\d\d\).*, opened to 85 mm, took [23]\.\d s\. The hand is open round it still"
    )
    assert len(told) == 4 and all(re.match(one, said) for said in told), told
    assert fly.arm.wall.slid < 0.013, "no more than in one of them"
    assert {0.04, -0.02, -0.09, -0.15} <= {round(y + d, 2) for y in stood for d in (-0.01, 0, 0.01)}
    assert fly.arm.point == pytest.approx([0.5, -0.15, GRIP], abs=0.03)
    assert len(chain(fly, y=-0.03, each_cm=6)) == 2


@pytest.mark.parametrize(("up", "first"), [(0.0, ""), (0.03, "Lowered it 3 cm until it stood, ")])
def test_it_begins_with_what_hangs_in_the_hand_already(up: float, first: str) -> None:
    """As after a `take`, or a `carry` that did not go."""
    fly = round_it(slides=0.0)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=GRIP + up)
    said, *_ = chain(fly, y=-0.1)
    assert said.startswith(f"{first or 'C'}{'closed' if first else 'losed'} on 36 mm, 7 cm on, "), (
        said
    )
    assert fly.arm.point == pytest.approx([0.5, -0.1, GRIP], abs=0.03) and not fly.arm.closed


def test_what_is_held_from_the_side_stands_although_the_hand_can_go_on_down() -> None:
    """It slides down in the hand on its way up, and stands before the quick way down is over. The
    hand goes on down along it, pushed evenly. That is no touch, so the hop went 4 cm down along it,
    said that nothing bore it, and let go of nothing: in 5 of 7 ways of things of 0.6 to 1.1 kg."""
    fly = round_it(held=Along)
    told = chain(fly, y=-0.15)
    assert len(told) == 4 and all(", stood with the tool point at (" in said for said in told), told
    assert not fly.arm.closed and fly.arm.point == pytest.approx([0.5, -0.15, GRIP], abs=0.03)


def test_what_take_left_standing_is_not_lowered_along_the_hand_first() -> None:
    """`take` weighs what is heavy, puts it back and stays closed on it. The hop after it went on
    down until 8 N more pushed: 4 and 7 cm along what stood there already, and off its balance."""
    fly = round_it(held=Along, slides=0.005)
    said = fly.ok("take")
    assert "not lifted: it weighs about 1.0 kg" in said, said
    assert '"over_cm" 3 more than a wall is high.' in said and "drop" not in said, said
    was = fly.arm.point.copy()
    lowest = [was[2]]

    async def beside() -> None:
        lowest.append(float(fly.arm.point[2]))

    fly.arm.beside = beside
    said = fly.ok("hop", y=0.03)
    assert said.startswith("Closed on 36 mm, ") and "owered it" not in said, said
    assert min(lowest) > GRIP - 0.01, "nor did the hand go down along it anywhere"
    # but what hangs in the air has to stand first, as heavy as it may be
    fly.arm.wall.rubs_n = 8.0
    fly.ok("take", lean=0)
    said = fly.ok("hop", y=-0.04)
    assert re.match(r"Lowered it [23] cm until it stood, closed on 36 mm, [6-8] cm ", said), said


def test_what_was_weighed_as_light_is_lowered_until_something_bears_it() -> None:
    """In the air it hangs with as little as what is heavy bears once it stands. So a hop let go of
    0.3 kg 2 cm over a lower ground, or 6 cm over the one that z was named too high for."""
    fly = round_it(lambda point: -0.02 if point[1] < 0.06 else 0.0, kilos=0.3, slides=0.0)
    assert "lifted" in fly.ok("take")
    fly.ok("hop", y=0.03)
    assert not fly.arm.closed and fly.arm.point[2] == pytest.approx(GRIP - 0.02, abs=0.014)
    fly = round_it(kilos=0.3, slides=0.0)
    fly.ok("take")
    said = fly.no("hop", y=0.03, z=GRIP + 0.06, each_cm=20)
    assert "Not let go: nothing stopped it from below" in said and fly.arm.closed, said


def test_what_nothing_bears_does_not_hop() -> None:
    fly = round_it(ground=lambda _: -0.2)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=GRIP + 0.03)
    said = fly.no("hop", y=-0.1, each_cm=20)
    assert said.startswith(
        "Not set over: a hop begins where the thing stands, and 10 cm further down nothing bears "
        "it yet. `set_down` goes on down with it."
    )
    assert fly.arm.closed and fly.arm.point[:2] == pytest.approx([0.5, 0.1], abs=0.01)


def test_the_hand_does_not_lean_more_with_every_hop() -> None:
    """A weight bends the arm, by a degree or so each time, and what is tall falls over once that
    has added up."""
    fly = round_it(kilos=1.8)
    for y in (-0.15, 0.1):
        *_, said = chain(fly, y=y, each_cm=5)
        assert re.search(
            r"Tool point \(0\.\d+, -?0\.\d+, 0\.0\d+\), pitch (89|90|91), yaw ", said
        ), said


def test_once_the_thing_stands_the_hand_goes_straight_down_along_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The weight has bent the arm to a side too. To make up for that along what stands already
    holds it further off its balance, and with each hop a little more: 1 kg was lost after four.
    What has not slid in the hand hangs there yet as the quick way down is over."""
    beside: list[np.ndarray] = []
    seek = Body.seek

    async def spied(body: Body, at: np.ndarray, **more: Any) -> str:
        beside.append(at[:2] - body.arm.at[:2])
        return await seek(body, at, **more)

    monkeypatch.setattr(Body, "seek", spied)
    chain(round_it(kilos=1.8, slides=0.0), y=-0.15)
    assert beside and np.abs(beside).max() < 1e-6


def test_between_two_hops_nobody_has_said_how_high_the_ground_is() -> None:
    """So each looks for it, where it differs by a little. Where by more, the last way goes there in
    one, from where the thing stands on ground as high as at the beginning."""
    fly = round_it(lambda at: 0.015 if at[1] < -0.05 else 0.0, slides=0.0, kilos=0.3)
    *_, before, said = chain(fly, y=-0.15, z=GRIP + 0.015)
    assert " mm over that height: " in before and "over that height" not in said, said
    assert fly.arm.point[2] == pytest.approx(GRIP + 0.015, abs=0.006)
    was = fly.arm.point.copy()
    said = fly.no("hop", x=0.5, y=0.1, z=GRIP + 0.1)
    first, last = ready(said)
    assert first == {"x": pytest.approx(0.5, abs=0.01), "y": -0.1}
    assert last == {"x": 0.5, "y": 0.1, "z": GRIP + 0.1, "each_cm": 20}
    assert "}, if the ground before the last of them is as high as here. Or name each_cm 25" in said
    said = fly.no("hop", x=0.5, y=0.0, z=GRIP + 0.1)
    assert said.startswith(
        "Not moved: that is 15 cm, and one hop goes 8 at most. To go there in one: "
        '`robot_run_verbs` {"steps": [{"verb": "hop", "params": {"x": 0.5, "y": 0.0, "z": 0.14, '
        '"each_cm": 15}}, {"verb": "observe"}]}. Tool point ('
    ), said
    assert not fly.arm.closed and fly.arm.point == pytest.approx(was, abs=1e-6)


def test_a_thing_that_slid_far_stands_sooner_and_the_answer_says_by_how_much() -> None:
    fly = round_it(slides=0.03)
    said = fly.no("hop", y=-0.15, each_cm=30)
    told = re.search(r", (\d+) mm over that height: it slid down so far, or stands higher, ", said)
    assert told and 10 <= int(told[1]) <= 40, said
    assert fly.arm.point[2] == pytest.approx(GRIP, abs=0.006), "the next grips it as this one did"


@pytest.mark.parametrize("up", [0.04, -0.03])
def test_it_goes_over_the_higher_of_the_two_grounds(up: float) -> None:
    """`z` is the tool point's height there, so it knows both, and rises by `over_cm` over that."""
    fly = round_it(lambda at: up if at[1] < 0.0 else 0.0, slides=0.0, kilos=0.3)
    points: list[np.ndarray] = []

    async def beside() -> None:
        points.append(fly.arm.point.copy())

    fly.arm.beside = beside
    said = fly.ok("hop", y=-0.15, z=GRIP + up, over_cm=5, each_cm=30)
    assert point_in(said)[2] == pytest.approx(GRIP + up, abs=0.005)
    assert max(z for *_, z in points) == pytest.approx(GRIP + max(0.0, up) + 0.05, abs=0.012)


def test_where_it_does_not_stand_it_is_not_let_go() -> None:
    """Nothing there at that height, or something much higher: the hand holds on, and says so."""
    fly = round_it(lambda at: -0.2 if at[1] < 0.0 else 0.0)
    said = fly.no("hop", y=-0.15, each_cm=30)
    assert "Not let go: nothing stopped it from below, with the tool point at (" in said, said
    assert fly.arm.closed and fly.arm.grips and point_in(said)[2] < GRIP - 0.03
    fly = round_it(lambda at: 0.09 if at[1] < -0.13 else 0.0)
    said = fly.no("hop", y=-0.15, over_cm=12, each_cm=30)
    assert re.search(r"Not let go: something stopped it from below .*, still 1[01] cm over ", said)
    assert fly.arm.closed and fly.arm.grips


async def _falls_over(fly: Pilot) -> None:
    """Once the hand has opened round it after the first hop, there is nothing between the pads."""
    if not fly.arm.grips and fly.arm.point[1] < 0.06:
        fly.arm.thing_mm = 0


def test_over_a_wall_it_lets_go_up_there_and_the_hand_never_goes_down() -> None:
    """There is often no room for the open hand between two walls, and the thing falls in."""
    fly = round_it(lambda at: 0.0 if at[1] > 0.0 else -0.05)
    points: list[np.ndarray] = []

    async def beside() -> None:
        points.append(fly.arm.point.copy())

    fly.arm.beside = beside
    said = fly.ok("hop", y=-0.15, over_cm=15, each_cm=30, drop=True)
    assert re.match(
        r"Closed on 36 mm, 2[45] cm on, let go up there, with the tool point at \(0\.\d+, "
        r"-0\.1\d+, 0\.1\d\d\), opened to 85 mm, took [23]\.\d s\. It fell from there: look "
        r"where it lies\. Tool point \(",
        said,
    ), said
    assert not fly.arm.closed and fly.arm.point == pytest.approx(
        [0.5, -0.15, GRIP + 0.15], abs=0.02
    )
    beyond = [z for _, y, z in points if y < 0.05]
    assert beyond and min(beyond) > GRIP + 0.13, "once up it stays up"


def test_of_a_chain_only_the_last_hop_lets_go_up_there_and_that_one_goes_in_one() -> None:
    """Between two hops it has to stand."""
    fly = round_it(slides=0.008)
    said = fly.no("hop", y=-0.15, over_cm=15, drop=True)
    assert ready(said) == [
        {"x": 0.5, "y": 0.05, "over_cm": 15.0},
        {"x": 0.5, "y": -0.15, "over_cm": 15.0, "drop": True, "each_cm": 20},
    ]
    assert "It fell from there" in [fly.ok("hop", **one) for one in ready(said)][-1]


@pytest.mark.parametrize("drop", [False, True])
def test_what_slips_out_is_looked_for_from_where_the_fingers_began_to_shut(drop: bool) -> None:
    """They take a third of a second to run shut on nothing, and the hand goes on meanwhile. In a
    practice flight it was 6 cm on as the thing slipped out, and 20 cm on, over its place, as
    nothing was between the pads any more. The answer said that it fell there."""
    fly = round_it(arm=Loses, thing_mm=67, shuts=0.14)

    async def beside() -> None:
        if fly.arm.point[1] < 0.09:
            fly.arm.above = 0.0

    fly.arm.above, fly.arm.beside = 9.0, beside
    said = fly.no("hop", y=-0.1, over_cm=8, each_cm=21, drop=drop)
    told = re.match(
        r"What the hand held is gone, (\d+) cm on\. Its fingers began to shut (\d+) cm on, at "
        r"\(0\.(?:49|50), (-?0\.\d\d)\), so look from there to here\. Before that: closed on 67 ",
        said,
    )
    assert told and "over its place" not in said, said
    here, there, y = float(told[1]), float(told[2]), float(told[3])
    assert here >= 18 and there <= here - 7 and y == pytest.approx(0.1 - there / 100, abs=0.011)


@pytest.mark.parametrize("drop", [False, True])
def test_of_something_thin_the_hop_does_not_know_where_it_was_lost(drop: bool) -> None:
    """The fingers read wholly shut on it from the start, and the wrist says only some steps later
    that it is gone. The hand was over its place by then, and the answer said to look there alone:
    it had lost it 15 cm before."""
    fly = round_it(kilos=0.8, slides=0.0, thing_mm=1.0, wrist=THIN)

    async def beside() -> None:
        if fly.arm.point[1] < 0.05:
            fly.arm.thing_mm, fly.arm.kilos, fly.arm.wrist = 0.0, 0.0, np.zeros(7)

    fly.arm.beside = beside
    said = fly.no("hop", y=-0.1, over_cm=8, each_cm=21, drop=drop)
    assert re.match(
        r"What the hand held is gone, (19|20) cm on or sooner, so look from where the hop began to "
        r"here\. Before that: closed on something thin\. ",
        said,
    ), said


def test_what_slips_out_as_the_hand_stands_is_looked_for_there() -> None:
    fly = round_it(arm=Loses, kilos=0.3, slides=0.0)

    async def beside() -> None:
        if fly.arm.point[1] < -0.09 and fly.arm.point[2] < GRIP + 0.01:
            fly.arm.above = 0.0

    fly.arm.above, fly.arm.beside = 9.0, beside
    said = fly.no("hop", y=-0.1, each_cm=21)
    assert re.match(r"What the hand held is gone, (19|20) cm on, so look there\. Before ", said), (
        said
    )


def test_where_the_gap_went_on_the_way_the_hand_may_stand_there_alone() -> None:
    """What is round and lies slips out from between the pads: 9 times in one practice flight it
    stayed where it was, while the hand went 7 to 11 cm and its fingers ran on shut. The answer
    said how far on it stood, and that the hand was open round it. And the hops after it in the same
    chain went on: so this ends the chain."""
    fly = round_it(thing_mm=80, slides=0.0)

    async def beside() -> None:
        if fly.arm.grips and fly.arm.point[1] < 0.07:
            fly.arm.thing_mm = 37

    fly.arm.beside = beside
    said = fly.no("hop", y=0.0, each_cm=10)
    assert re.match(
        r"Closed on 80 mm, (9|10) cm on, on the way the gap went from 80 to 37 mm, stood with the "
        r"tool point at \(.*, opened to 85 mm, took [23]\.\d s\. The hand is open\. Look before "
        r"you go on: by that gap it may lean, or have stayed behind\. Tool point \(",
        said,
    ), said
    fly.arm.beside, fly.arm.thing_mm = None, 37
    said = fly.ok("hop", y=0.08)
    assert "gap" not in said and "open round it still: look whether it stands." in said, said


def test_where_the_gap_went_the_hand_does_not_say_that_it_went_down_round_it() -> None:
    """What pushes the open hand up there may be the thing itself, half over the fingers. The answer
    said that it had gone back down round it, and in the same breath that it may stand elsewhere."""
    fly = round_it(thing_mm=80, slides=0.0)
    ground = fly.arm.wall

    async def beside() -> None:
        if fly.arm.grips and fly.arm.point[1] < 0.07:
            fly.arm.thing_mm = 37

    def wall(point: np.ndarray) -> np.ndarray:
        x, y, z = ground(point)
        up = not fly.arm.closed and point[1] < 0.02
        return np.array([x, y, max(z, GRIP + 0.012) if up else z])

    fly.arm.beside, fly.arm.wall = beside, wall
    said = fly.no("hop", y=0.0, each_cm=10)
    assert re.search(
        r"The hand is open, and was pushed up with \d+ N as it went back down\. Look before you go "
        r"on: by that gap it may lean, or have stayed behind\. Tool point \(",
        said,
    ), said


@pytest.mark.parametrize(("edge", "goes_on"), [(0.012, True), (0.024, False)])
def test_what_comes_down_plainly_higher_than_it_stood_ends_the_hop(
    edge: float, goes_on: bool
) -> None:
    """On an edge it leans. In a test on RoboLab's own simulator the hops after such a one went on
    with something that leaned by 14 and by 19 degrees, and it was gone within two of them."""
    fly = round_it(lambda point: edge if point[1] < 0.06 else 0.0, slides=0.0)
    said = fly("hop", y=0.03)
    assert said.ok == goes_on, said.summary
    if not goes_on:
        assert re.search(
            r", 2\d mm over that height: it slid down so far, or stands higher, .*The hand is open "
            r"round it still\. Look before you go on: so high it may lean, or have stayed behind\.",
            said.summary,
        ), said.summary


def test_what_is_lost_on_the_way_and_a_hand_that_holds_nothing() -> None:
    fly = round_it(arm=Loses)
    fly.arm.above = GRIP + 0.012
    said = fly.no("hop", y=-0.15, each_cm=30, speed=0.2)
    assert re.match(
        r"What the hand held is gone, \d+ cm on\. Its fingers began to shut [0-2] cm on, at \("
        r"0\.\d\d, 0\.\d\d\), so look from there to here\. Before that: closed on 36 mm\.",
        said,
    ), said
    fly = round_it()
    fly.arm.beside = lambda: _falls_over(fly)
    first, second, *_ = ready(fly.no("hop", y=-0.15))
    fly.ok("hop", **first)
    said = fly.no("hop", **second)
    assert re.match(r"Not set over: the hand closed on nothing at \(0\.[45]\d\d, 0\.0", said), said


@pytest.mark.parametrize("shut", [False, True])
def test_a_hop_with_nothing_in_the_hand_says_where_the_thing_is(shut: bool) -> None:
    """It left the hand shut where the thing had been, and the pilot with nothing to go on by."""
    fly = round_it(thing_mm=0)
    if shut:
        fly.ok("gripper", action="close")
    fly.arm.cameras = scene(((0.55, 0.1, 0.03), (0.05, 0.036, 0.06), 0.0), eyes=(FRONT, ABOVE))
    fly.ok("observe")
    said = fly.no("hop", y=0.03)
    start = "was closed on nothing" if shut else "closed on nothing at (0.500, 0.100, 0.040)"
    assert said.startswith(f"Not set over: the hand {start}. The hand is open and 10 cm from there")
    assert re.search(
        r"The nearest thing there now is at \(0\.5[45]\d, 0\.[01]\d\d\), its top at z 0\.0[56]\d: "
        r"`measure` \{",
        said,
    ), said
    assert not fly.arm.closed


def test_what_it_cannot_do_is_refused_before_anything_is_gripped() -> None:
    fly = round_it()
    was = fly.arm.point.copy()
    assert fly.no("hop").startswith("Not moved: name x, y, the tool point where the thing is to ")
    said = fly.no("hop", x=1.4)
    assert said.startswith("Not moved: ") and "`robot_run_verbs`" not in said, "nor named"
    assert not fly.arm.closed and fly.arm.point == pytest.approx(was, abs=1e-6)


def test_it_does_not_set_out_where_the_looks_show_something_on_its_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The thing stays where it was and the hand opens again. What the looks showed still holds."""
    asked: list[Any] = []

    def shows(_: Any, way: Any, over: Any, *, low: bool) -> str:
        asked.append([at for at, _ in way])
        assert low
        return f"it is 0.12 m high. Go over it {over(0.15)}, or {over(0.41)}."

    monkeypatch.setattr("roboglot_robolab.movements.hop.in_the_way", shows)
    fly = round_it()
    fly.ok("observe")
    memory = verbs._MEMORIES[fly.arm.move_lock]
    shown = memory.shown
    said = fly.no("hop", y=-0.15, z=0.06, each_cm=30)
    assert said.startswith(
        "Not moved: it is 0.12 m high. Go over it with over_cm 9, or with `carry`, lean 0. If it "
        "is to stand on that, name z for there. It had closed on it, and opened again. With anyway "
        "true it goes there even so. Tool point (0.500, 0.100, "
    ), said
    assert not fly.arm.closed and memory.shown is shown and not memory.touched
    assert fly.arm.point == pytest.approx([0.5, 0.1, GRIP], abs=0.006), "to grip it as deep again"
    [[here, up, across, down]] = asked
    assert here == pytest.approx([0.5, 0.1, GRIP], abs=0.004)
    assert up == pytest.approx([0.5, 0.1, 0.09], abs=0.004)
    assert across == pytest.approx([0.5, -0.15, 0.09], abs=0.004)
    assert down == pytest.approx([0.5, -0.15, 0.06], abs=0.004)
    said = fly.no("hop", y=-0.15, over_cm=5, each_cm=30, drop=True)
    assert len(asked.pop()) == 3, "nobody goes down there"
    assert "lean 0. It had closed" in said and "name z" not in said, "nor does it stand on that"


def test_where_a_hop_has_set_the_thing_down_is_known_after_it_as_long_as_it_stands() -> None:
    fly = round_it(lambda point: 0.024 if point[1] < 0.0 else 0.0, slides=0.0)
    fly.ok("observe")
    memory = verbs._MEMORIES[fly.arm.move_lock]
    for y in (0.06, 0.02):  # as if it had been set over in one
        fly.ok("hop", y=y)
        [last] = memory.taken or ()
        assert last.grip is not None and last.stands is not None
        assert last.grip[0] == pytest.approx([0.5, 0.1, GRIP], abs=0.004)
        assert last.stands[0] == pytest.approx([0.5, y, GRIP], abs=0.02)
    fly.no("hop", y=-0.03)
    assert memory.taken is None or memory.taken[-1].stands is None, "it may lean, or have fallen"


def test_every_hop_of_a_chain_is_held_against_the_looks() -> None:
    """Between two hops the thing alone stands elsewhere than the last look showed it. The hops
    after the first one went into what stood there without a word."""
    fly = round_it(slides=0.0)
    thing, wall = (
        ((0.5, 0.1, 0.05), (0.09, 0.036, 0.1), 0.0),
        ((0.5, -0.11, 0.1), (0.3, 0.02, 0.2), 0.0),
    )
    fly.arm.cameras = scene(thing, wall, eyes=(FRONT, ABOVE))
    fly.ok("move_tool", z=0.3)
    fly.ok("observe")
    fly.ok("move_tool", z=GRIP, anyway=True)
    first, second, third, _ = ready(fly.no("hop", y=-0.15))
    fly.ok("hop", **first)
    fly.ok("hop", **second)
    for _ in range(2):  # and it knows as much after it has refused
        said = fly.no("hop", **third)
        assert re.match(r"Not moved: what stands at \(0\.\d+, -0\.1\d\) is 0\.20 m high, ", said), (
            said
        )
    assert not fly.arm.closed and "It had closed on it, and opened again." in said
    # once more than that has been touched nobody knows what stands where
    fly.ok("gripper", action="close")
    fly.ok("gripper", action="open")
    fly.ok("hop", **third)
