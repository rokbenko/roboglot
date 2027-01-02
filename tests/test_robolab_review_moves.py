"""What one review of the movements found, each fault as the flight that shows it: through a real
`Executor` over the arm of `test_robolab_verbs.py`, as in the tests of each movement."""

from __future__ import annotations

import json
import math
import re
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.movements import body, carry, hop, space, travel
from tests.test_robolab_hop import Heavy, round_it
from tests.test_robolab_movements import Edge, Jams, above, tilts
from tests.test_robolab_press import over
from tests.test_robolab_stand_up import lying
from tests.test_robolab_travel import LEFT, RIGHT, TALL, at, looked, pilot
from tests.test_robolab_verbs import (
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    holding,
    slides,
    watched,
)

__all__ = ["_loops_closed"]


def test_a_hop_that_does_not_set_out_lets_go_of_nothing_it_was_given_in_the_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`take` leaves what it took hanging in the hand, and `hop` goes on from there as well. Where
    the looks show something on its way it had opened the hand up there."""
    fly = round_it(kilos=0.5, slides=0.0)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=0.12)
    x, y, _ = fly.arm.point
    monkeypatch.setattr(hop, "in_the_way", lambda *_, **__: "something stands there.")
    said = fly.no("hop", y=-0.15, each_cm=30)
    assert said.startswith("Not set over: something stands there."), said
    assert "Before that: lowered it 8 cm until it stood." in said
    assert fly.arm.closed and fly.arm.grips, "it was let go of in the air"
    assert fly.arm.point == pytest.approx([x, y, 0.04], abs=0.004)


PALM_M = 0.05
"""How far in front of its mount the palm of the hand is, about: 10 cm behind the open pads."""


class Beside(SolvedArm):
    """An arm whose palm does not go past what stands beside it. The walls of the other tests act on
    the tool point alone, and a hand that turns about that swings all the rest of it to a side."""

    shelf: tuple[np.ndarray, float] | None = None
    """Which way the palm goes no further, and how far along that it stands."""

    @property
    def palm(self) -> np.ndarray:
        return g.point_ahead(self.tool, PALM_M)

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        for _ in range(4 if self.shelf else 0):  # and every joint yields, as at a wall
            way, at = self.shelf or (np.zeros(3), 0.0)
            moves = way @ kinematics.levers(self.q, PALM_M)
            self.q = self.q - max(0.0, float(self.palm @ way) - at) / float(moves @ moves) * moves
            self.tool = kinematics.forward(self.q)


def test_a_hand_that_something_keeps_from_levelling_holds_on_and_names_the_calls() -> None:
    """A hand that leans comes down as it is and is levelled once what it holds stands. Its palm
    swings back meanwhile and meets what stands beside it. That it got no further there is not read
    as `stopped from below`, and the answer has the two calls ready that go on from there."""
    fly = Pilot(Beside("joint", kilos=0.9, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.1, z=0.25)
    fly.arm.wall = Edge(fly.arm)
    back = (fly.arm.point - fly.arm.palm) * [1.0, 1.0, 0.0] / 0.05
    fly.arm.shelf = back, float(fly.arm.palm @ back) + 0.005
    said = fly.no("set_down", down_cm=30)
    assert fly.arm.closed and fly.arm.grips, f"let go of aslant: {said}"
    stopped = "Not let go: something stopped the hand as it levelled, and it leans by "
    assert re.match(rf"{stopped}\d+ degrees still\. 1 cm higher it may have room: ", said), said
    assert "Before that" not in said, "it did nothing else"
    fly.arm.shelf, fly.arm.wall = None, Edge(fly.arm, slides=True)
    seen, calls = tilts(fly), re.findall(r"`(\w+)` ({.*?})", said)
    assert [name for name, _ in calls] == ["move_tool", "set_down"]
    said = [fly.ok(name, **json.loads(params)) for name, params in calls][-1]
    assert said.startswith("It was stopped from below with the tool point at ("), said
    assert [lean for _, lean, shut in seen if shut][-1] < 5 and not fly.arm.closed


def test_without_a_height_a_leaning_hand_comes_down_as_it_is_and_levels_down_there() -> None:
    """It was levelled in the air first, 18 cm over the table, and a box of 1 kg that had not moved
    in the hand all the way slid out of it within a second, in 4 of 4 tries on our practice
    engine."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.3)
    fly.arm.wall = Edge(fly.arm, slides=True)
    seen = tilts(fly)
    said = fly.ok("set_down", down_cm=30)
    assert "It was stopped from below with the tool point at (" in said, said
    stands = 0.1 + 0.04 * math.cos(math.radians(30)) + 0.018 * 0.5
    high = [lean for z, lean, shut in seen if shut and z > stands + 0.01]
    assert len(high) > 5 and min(high) > 28, "it was levelled in the air"
    let_go = next(i for i, (*_, shut) in enumerate(seen) if not shut)
    assert seen[let_go - 1][:2] == pytest.approx((0.14, 0), abs=5)
    assert seen[let_go - 1][0] == pytest.approx(0.14, abs=0.008)


def test_a_leaning_hand_that_nothing_stops_stays_as_it_is() -> None:
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.3)
    fly.arm.wall = floor(-0.5)
    said = fly.no("set_down", down_cm=8)
    assert said.startswith("Not let go: it felt no touch on 8 cm down") and "pitch 60" in said, said
    assert fly.arm.closed and fly.arm.point[2] == pytest.approx(0.22, abs=0.006)


def test_what_stands_already_is_let_go_of_though_it_keeps_the_hand_from_levelling() -> None:
    """Held near its top a thing stands higher in a level hand than in one that leans, so the table
    stops the hand there. That pushes up on it, and what stands beside it does not."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.3)
    fly.arm.wall = Edge(fly.arm, 0.12, slides=True)
    fly.ok("move_tool", z=0.213)
    assert fly.ok("set_down").startswith("It was stopped from below with the tool point at (")


@pytest.mark.parametrize("lean", [30, 45])
def test_what_a_leaning_hand_holds_is_stood_up_all_the_way(lean: int) -> None:
    """`take` leans the hand over one finger for what is heavy, which rolls the thing about its own
    long line. That read as pads that hold a wall, and those go round by as much as the fingers
    point off straight down: the thing was let go of 30 or 45 degrees over the ground."""
    fly, thing, foot = lying(45, 0.12)
    fly.ok("carry", z=0.12, lean=lean)
    said = fly.ok("stand_up", **foot)
    assert said.startswith("Went 90 degrees round its foot"), said
    assert thing.let_go is not None
    assert thing.let_go[1][2] == pytest.approx(-0.12, abs=0.006), "it leaned as it was let go"


class Drops(SolvedArm):
    """What it holds slips out of the pads as the hand goes down with it."""

    highest = 0.0

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        self.highest = max(self.highest, float(self.point[2])) if self.grips else 0.0
        if self.grips and self.point[2] < self.highest - 0.004:
            self.kilos, self.thing_mm = 0.0, 0.0


def test_what_slips_out_as_it_is_put_back_is_not_said_to_stand_where_it_stood() -> None:
    """Something heavy that `take` has weighed goes down again to where it was, for 1.5 cm in a hand
    that does not lean. Nobody asked whether it was still in it by then: it was said to stand there
    in the open hand, and the looks from before went on counting."""
    fly = Pilot(Drops("joint", kilos=1.0, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.no("take", z=0.04)
    assert "It stands where it stood" not in said, said
    assert re.match(
        r"Nothing hangs in the hand: closed on 36 mm at \(.*\), it slipped out as it was weighed, "
        r"with about 1\.0 kg\. The hand is open and (9|10) cm from there, ",
        said,
    ), said


def test_a_wipe_that_does_not_draw_back_presses_no_more_once_it_is_over() -> None:
    """Where the way ended at its point the arm was still sent into the surface, and with back_cm 0
    nothing came after it: it pressed on with all that was named for as long as time passed."""
    fly, thing = over(0.1)
    fly.ok("wipe", y=-0.05, newtons=20, back_cm=0)
    many = len(thing.pushes)
    fly.ok("wait", seconds=1)
    assert max(thing.pushes[many + 5 :]) < 5, "it presses on after the answer"


HALF_TURNS = [
    ((30, 75), (-150, 80)),
    ((30, 90), (-150, 80)),
    ((-150, 80), (30, 75)),
    ((-105, 45), (75, 75)),
]
"""Yaw and pitch at the two ends of half a turn, as a pilot names them."""


@pytest.mark.parametrize(("begins", "ends"), HALF_TURNS)
def test_a_way_turns_half_round_by_the_side_that_was_held_against_the_looks(
    begins: tuple[float, float], ends: tuple[float, float]
) -> None:
    """Both ways round are as long, so the last bit of a sum says which one it is. The search did
    one sum and the flight another, and where they differed the hand turned through what nobody had
    looked at: for its palm and its fingers nothing else asks."""
    here, there = np.array([0.5, -0.1, 0.3]), np.array([0.5, 0.1, 0.3])
    tool = g.base_for_point(np.array([0.45, 0.0, 0.4]), g.DOWN, 0.13)
    look = looked(tool=tool)
    room = space.Space.seen([look], space.body_of(look.state.q, tool, 0.0, None))
    one, other = (verbs.rotation_of(*angles, 0) for angles in (begins, ends))
    search = travel.Search(
        room, space.Hand.of(0.0), travel._End(here, one), travel._End(there, other), 0.03
    )
    corners = np.array([[*here, 0.0], [*there, 1.0]])
    way = travel.Way(corners[:, :3], corners[:, 3])
    plan = travel._Plan(search, way, corners, np.array([0.0, 1.0]))
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        flown = g.matrix(plan.where(share)[1])
        assert flown == pytest.approx(search.turns(np.array([share]))[0], abs=1e-6), share


@pytest.mark.parametrize(
    ("at", "begins", "asks"),
    [
        ((0.45, 0.09), {"pitch": 0, "yaw": -90}, {"roll": 180}),
        ((0.65, -0.01), {"pitch": 0, "yaw": -77}, {"roll": 180}),
        ((0.45, 0.09), {"yaw": 150}, {"yaw": -30, "lean": 30}),
    ],
)
def test_a_carry_asks_the_looks_about_the_side_by_which_it_turns_half_round(
    at: tuple[float, float],
    begins: dict[str, float],
    asks: dict[str, float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The arm can go round by one side only here. What stands in the way was looked for on the
    other, up to 90 degrees from where the hand and what hangs from it went."""
    fly, asked = holding(0.3), list[Any]()

    def in_the_way(_: Any, way: Any, **__: Any) -> str:
        asked.extend(way)
        return ""

    monkeypatch.setattr(carry, "in_the_way", in_the_way)
    fly.ok("move_tool", x=at[0], y=at[1], z=0.3, **begins)
    turns = watched(fly.arm)
    assert "turned there by way of" in fly.ok("carry", z=0.4, **asks)
    held = [g.slerp(a, b, s) for (_, a), (_, b) in pairwise(asked) for s in np.linspace(0, 1, 61)]
    assert max(min(g.angle_between(turn, one) for one in held) for turn in turns) < 0.2


def test_a_way_says_on_which_part_of_it_it_could_tell_no_light_touch() -> None:
    """Where the hand turns on a way with bends hardly a step is even, and something light went
    along with it to the end of the way. What the movement cannot tell there it says."""
    fly = at(pilot(TALL), **RIGHT)
    fly.arm.wall = slides(fly.arm, np.array([0.0, 1.0, 0.0]), -0.05, 3.0)
    said = fly.no("travel", **LEFT, yaw=90)
    blind = (
        r" On \d\d cm of the way, round \(0\.\d+, -?0\.\d+, 0\.\d+\), the hand turned in a bend "
        r"and could tell no touch of under 20 N\."
    )
    assert re.match(rf"The arm got no further, \d+ cm .*\.{blind} Look before anything", said), said
    assert re.search(blind, at(pilot(TALL), **RIGHT).ok("travel", **LEFT, yaw=90))
    assert "could tell no touch" not in at(pilot(TALL), **RIGHT).ok("travel", **LEFT)


class Tips(Heavy):
    """And the ground is firm under the tips of the open hand too: every joint yields to it."""

    def __call__(self, point: np.ndarray) -> np.ndarray:
        point = super().__call__(point)
        deep = self.ground(point) + verbs.TIP_M - point[2]
        if self.arm.grips or deep <= 0:
            return point
        moves = self.arm.levers(self.arm.q)
        gives = moves @ moves[2]
        return np.asarray(point + deep / gives[2] * gives)


@pytest.mark.parametrize("up", [0.0, 0.045])
def test_a_hop_says_so_when_the_ground_pushed_the_open_hand_up(up: float) -> None:
    """It goes down round the thing as deep as it was gripped, by the height that it was told."""
    fly = round_it(slides=0.0)
    fly.arm.wall = Tips(fly.arm, lambda at: up if at[1] < 0 else 0.0, 0.0)
    said = (fly.no if up else fly.ok)("hop", y=-0.15, each_cm=30, over_cm=8)
    pushed = re.search(
        r"\. The hand is open round it still, and was pushed up with (\d+) N as it went back down "
        r"round it\. Look before you go on: so high it may lean, or have stayed behind\. Tool ",
        said,
    )
    assert (pushed is not None) == (up > 0), said
    assert pushed is None or int(pushed[1]) >= 5


def test_a_hand_levels_over_what_ends_in_a_point_and_lower_than_was_reckoned_too() -> None:
    """That stands higher in a level hand than the sum for a flat end has it, and the table pushes
    it up between the pads as the hand levels."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.25)
    fly.arm.wall = edge = Edge(fly.arm, 0.06)
    edge.half = 0.0
    seen = tilts(fly)
    said = fly.ok("set_down", z=0.14)
    assert said.startswith("It was stopped from below with the tool point at ("), said
    assert [lean for _, lean, shut in seen if shut][-1] < 5 and not fly.arm.closed


def test_a_hand_that_leans_on_the_way_up_and_not_before_it_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """So it does where the arm cannot lean it round the lower finger first."""

    def cannot(*_: Any, **__: Any) -> Any:
        raise verbs._No("the arm cannot go on")

    monkeypatch.setattr(body, "rolling", cannot)
    said = above(kilos=0.9, thing_mm=36, stands=True).ok("take", z=0.04, lean=30)
    assert ", leaned on the way up and not before it, lifted 5 cm, leaning 30 degrees " in said


def test_a_way_that_takes_much_longer_than_the_speed_that_was_named_says_so() -> None:
    """The hand turns no faster than the arm can follow, and nobody had asked for a slower way."""
    fly, slower = holding(0.3), " It went slower than speed 0.5, so that the arm could follow."
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.3)
    said = fly.ok("carry", x=0.5, y=0.0, z=0.35, yaw=180, speed=0.5)
    assert f".{slower} Tool point (" in said, said
    assert "slower" not in fly.ok("carry", x=0.5, y=0.2, z=0.45, speed=0.5)
    assert "slower" not in fly.ok("carry", z=0.5, yaw=90, speed=0.5), "it turns on the spot"
    assert "slower" not in fly.ok("carry", x=0.5, y=0.1, z=0.5, yaw=0), "it was told no speed"
    said = fly.ok("swing", x=0.5, y=0.1, z=0.47, yaw=0, degrees=40, speed=0.4)
    assert slower.replace("0.5", "0.4") in said, said


@pytest.mark.parametrize("asks", [{"down_cm": 25}, {"z": 0.14}])
def test_a_leaning_hand_that_was_turned_to_another_yaw_since_is_levelled_too(
    asks: dict[str, float],
) -> None:
    """`carry` says of its lean that `set_down` levels it. Once `move_tool` had turned the hand
    about an upright line, which leaves it leaning as much, nobody knew of that any more: the thing
    was let go of 30 degrees aslant, without a word."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    assert "leaning 30 degrees right, which `set_down` levels" in fly.ok("carry", y=0.1, z=0.25)
    fly.ok("move_tool", yaw=45)
    seen, fly.arm.wall = tilts(fly), Edge(fly.arm, slides=True)
    fly.ok("set_down", **asks)
    assert [lean for _, lean, shut in seen if shut][-1] < 5, "it leaned as it was let go"
    # that turned it by 45 degrees, from the yaw of 90 by which the leaning hand goes
    assert g.angle_between(fly.arm.tool[3:], verbs.rotation_of(-45, 90, 0)) < 0.1


@pytest.mark.parametrize(
    ("drop", "first", "leans"), [(False, "Levelled the hand, ", 0), (True, "Closed on 36 mm", 30)]
)
def test_a_hop_levels_a_hand_that_leans_before_it_sets_down_what_that_holds(
    drop: bool, first: str, leans: float
) -> None:
    """`take` and `carry` lean the hand for what is heavy. A `hop` from there let go of it 30
    degrees aslant and said that it stood. What it lets fall it holds leaning until then."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    edge = Edge(fly.arm, slides=True)
    edge.table, fly.arm.wall, seen = 0.0, edge, tilts(fly)
    said = fly.ok("hop", y=0.1, z=0.045, each_cm=30, drop=drop)
    assert said.startswith(first) and "losed on 36 mm, 20 cm on, " in said, said
    at_last = [lean for _, lean, shut in seen if shut][-1]
    assert at_last == pytest.approx(leans, abs=3), "so far it leaned as it was let go"


def test_a_hand_that_something_keeps_from_levelling_does_not_hop() -> None:
    fly = holding(0.3, Jams)
    assert "The hand is leaning 30 degrees" in fly.no("carry", z=0.2, yaw=180, lean=30)
    said = fly.no("hop", y=0.1, z=0.2, each_cm=30)
    assert said.startswith("Not set over: something kept the hand from levelling, "), said
    assert fly.arm.closed and fly.arm.grips


@pytest.mark.parametrize(("verb", "asked"), [("hop", {"each_cm": 30}), ("carry", {"z": 0.2})])
def test_where_the_looks_show_something_in_the_way_the_pilot_can_have_it_go_anyway(
    verb: str, asked: dict[str, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """They can be wrong, or what stands there may give way. The refusal was a rule of ours that
    left the LLM no way to insist."""
    seen = "what stands at (0.50, 0.00) is 0.20 m high, 12 cm higher than the fingertips."
    for movement in (carry, hop):
        monkeypatch.setattr(movement, "in_the_way", lambda *_, **__: f"{seen} Go round it.")
    fly = round_it(slides=0.0, kilos=0.3)
    fly.ok("gripper", action="close")
    said = fly.no(verb, y=-0.1, **asked)
    assert said.startswith(f"Not moved: {seen} Go round it.") and "It went" not in said, said
    assert ". With anyway true it goes there even so. Tool point (" in said, said
    said = fly.ok(verb, y=-0.1, anyway=True, **asked)
    assert f" It went anyway, though by the looks {seen} Tool point (" in said, said
    assert fly.arm.point[1] == pytest.approx(-0.1, abs=0.02)
