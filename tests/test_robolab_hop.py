"""The movement that sets something heavy over before it slides out of the hand, through a real
`Executor` over the arm of `test_robolab_verbs.py`, with a thing in it that does slide."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.movements.body import Body
from tests.test_robolab_verbs import STEP, Loses, Pilot, SolvedArm, _loops_closed, point_in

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


def level(_: np.ndarray) -> float:
    return 0.0


def round_it(
    ground: Callable[[np.ndarray], float] = level,
    *,
    kilos: float = 1.0,
    slides: float = 0.017,
    arm: type[SolvedArm] = SolvedArm,
    **options: Any,
) -> Pilot:
    """The open hand round something heavy that stands on the ground."""
    made = arm("joint", **{"kilos": kilos, "thing_mm": 36, **options})
    made.wall = Heavy(made, ground, slides)
    fly = Pilot(made)
    fly.ok("move_tool", x=0.5, y=0.1, z=GRIP)
    return fly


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


def test_a_long_way_is_several_hops_and_it_stands_between_them() -> None:
    """So it never slides for longer than one of them takes, and nobody names the places."""
    fly, stood = round_it(), []

    async def beside() -> None:
        if not fly.arm.grips:
            stood.append(round(float(fly.arm.point[1]), 2))

    fly.arm.beside = beside
    said = fly.ok("hop", y=-0.15)
    assert re.match(
        r"Closed on 36 mm, 4 of 4 hops, 2[3-6] cm on, stood with the tool point at \(0\.\d+, "
        r"-0\.1\d+, 0\.0\d\d\).*, opened to 85 mm, took 1[0-4]\.\d s\. The hand is ",
        said,
    ), said
    assert fly.arm.wall.slid < 0.013, "no more than in one of them"
    assert {0.04, -0.02, -0.09, -0.15} <= {round(y + d, 2) for y in stood for d in (-0.01, 0, 0.01)}
    assert fly.arm.point == pytest.approx([0.5, -0.15, GRIP], abs=0.03)
    said = fly.ok("hop", y=-0.03, each_cm=6)
    assert ", 2 of 2 hops, 1" in said, said


@pytest.mark.parametrize(("up", "first"), [(0.0, ""), (0.03, "Lowered it 3 cm until it stood, ")])
def test_it_begins_with_what_hangs_in_the_hand_already(up: float, first: str) -> None:
    """As after a `take`, or a `carry` that did not go."""
    fly = round_it(slides=0.0)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=GRIP + up)
    said = fly.ok("hop", y=-0.1)
    assert said.startswith(f"{first or 'C'}{'closed' if first else 'losed'} on 36 mm, 3 of 3 hops")
    assert fly.arm.point == pytest.approx([0.5, -0.1, GRIP], abs=0.03) and not fly.arm.closed


def test_what_nothing_bears_does_not_hop() -> None:
    fly = round_it(ground=lambda _: -0.2)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=GRIP + 0.03)
    said = fly.no("hop", y=-0.1)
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
        said = fly.ok("hop", y=y, each_cm=5)
        assert re.search(
            r"Tool point \(0\.\d+, -?0\.\d+, 0\.0\d+\), pitch (89|90|91), yaw ", said
        ), said


def test_once_the_thing_stands_the_hand_goes_straight_down_along_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The weight has bent the arm to a side too. To make up for that along what stands already
    holds it further off its balance, and with each hop a little more: 1 kg was lost after four."""
    beside: list[np.ndarray] = []
    seek = Body.seek

    async def spied(body: Body, at: np.ndarray, **more: Any) -> str:
        beside.append(at[:2] - body.arm.at[:2])
        return await seek(body, at, **more)

    monkeypatch.setattr(Body, "seek", spied)
    round_it(kilos=1.8).ok("hop", y=-0.15)
    assert beside and np.abs(beside).max() < 1e-6


def test_between_two_hops_nobody_has_said_how_high_the_ground_is() -> None:
    """So it looks for it, where it differs by a little, and does not set out where by more."""
    fly = round_it(lambda at: 0.02 if at[1] < -0.05 else 0.0, slides=0.0, kilos=0.3)
    said = fly.ok("hop", y=-0.15, z=GRIP + 0.02)
    assert ", 4 of 4 hops, " in said and "over that height" not in said, said
    assert fly.arm.point[2] == pytest.approx(GRIP + 0.02, abs=0.006)
    was = fly.arm.point.copy()
    said = fly.no("hop", y=0.1, z=GRIP + 0.1)
    assert said.startswith(
        "Not moved: the ground there is 8 cm higher, and between two hops the thing has to stand. "
        "Hop close to there first, and that last way in one, with each_cm as long. Tool point ("
    ), said
    assert not fly.arm.closed and fly.arm.point == pytest.approx(was, abs=1e-6)


def test_a_thing_that_slid_far_stands_sooner_and_the_answer_says_by_how_much() -> None:
    fly = round_it(slides=0.03)
    said = fly.ok("hop", y=-0.15, each_cm=30)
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


def test_what_is_to_fall_goes_there_in_one_hop_or_not_at_all() -> None:
    """Between two hops it would have to stand, and only the last one lets go in the air."""
    fly = round_it()
    was = fly.arm.point.copy()
    said = fly.no("hop", y=-0.15, over_cm=15, drop=True)
    assert said.startswith(
        "Not moved: with drop it goes there in one hop, and that is 25 cm. Hop close to there "
        "first, and then name each_cm as long as what is left. Tool point ("
    ), said
    assert not fly.arm.closed and fly.arm.point == pytest.approx(was, abs=1e-6)


@pytest.mark.parametrize(("drop", "from_y"), [(False, -0.1), (True, 0.0)])
def test_what_slips_out_over_its_place_may_lie_there(drop: bool, from_y: float) -> None:
    """In practice 1 kg slipped out above the bin that it was meant for, and lay in it. The fingers
    take half a second to run shut on nothing."""
    fly = round_it(arm=Loses)

    async def beside() -> None:
        if fly.arm.point[1] < from_y:
            fly.arm.above = 0.0

    fly.arm.above, fly.arm.beside = 9.0, beside
    said = fly.no("hop", y=-0.15, over_cm=15, each_cm=30, drop=drop, speed=0.3)
    assert re.match(
        r"What the hand held is gone, 2[2-6] cm on, over its place: it fell there or shortly "
        r"before, so look\. Before that: closed on 36 mm\. ",
        said,
    ), said


def test_what_is_lost_on_the_way_and_a_hand_that_holds_nothing() -> None:
    fly = round_it(arm=Loses)
    fly.arm.above = GRIP + 0.012
    said = fly.no("hop", y=-0.15)
    assert re.match(r"What the hand held is gone, \d+ cm on\. Before that: closed on 36 mm\.", said)
    fly = round_it()
    fly.arm.beside = lambda: _falls_over(fly)
    said = fly.no("hop", y=-0.15)
    assert re.match(
        r"What it set over does not stand between the fingers: the hand closed on nothing, to 2 mm"
        r"\. Before that: closed on 36 mm; 1 of 4 hops, [67] cm on\. ",
        said,
    ), said
    fly = round_it(thing_mm=0)
    said = fly.no("hop", y=-0.15)
    assert said.startswith("Not moved: the hand closed on nothing, to 2 mm. Tool point (0.500, 0.")
    said = fly.no("hop", y=-0.15)
    assert said.startswith("Not moved: the hand is closed on nothing. Open it round the thing fir")


def test_what_it_cannot_do_is_refused_before_anything_is_gripped() -> None:
    fly = round_it()
    was = fly.arm.point.copy()
    assert fly.no("hop").startswith("Not moved: name x, y, the tool point where the thing is to ")
    assert fly.no("hop", x=1.4).startswith("Not moved: ")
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
        "Not moved: it is 0.12 m high. Go over it with over_cm 9, or with `take`, lean 30, and "
        "`carry`. If it is to stand on that, name z for there. It had closed on it, and opened "
        "again. Tool point (0.500, 0.100, "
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
    assert "`carry`. It had closed" in said and "name z" not in said, "nor does it stand on that"
    fly.no("hop", y=-0.05)
    ways = asked[1]
    assert len(ways) == 7, "both hops, and where it stands between them"
    assert ways[3][:2] == pytest.approx([0.5, 0.025], abs=0.004)
    assert ways[3][2] == pytest.approx(ways[0][2], abs=0.004) and ways[3][2] < ways[2][2] - 0.02
