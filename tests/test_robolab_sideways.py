"""RoboLab's own arm where it has little hold to the side, and one that has hold there too."""

from __future__ import annotations

import asyncio
import itertools
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from roboglot.verbs.registry import STOPPED, VerbContext
from roboglot_robolab import verbs
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import DOWN, base_for_point, pad_forward, point_ahead
from roboglot_robolab.movements.body import Body, movement
from roboglot_robolab.sideways import _AHEAD, HOLD, NEAR_RAD, TRY_RAD, WEAK, Sideways
from tests.test_robolab_adapter import (
    Far,
    Trailing,
    at_once,  # noqa: F401
    piloted,
    refusing,
    truth,
)

STEP_S = 1 / 15
SHARE = 1 - math.exp(-STEP_S / kinematics.LAG_S)


def joints_at(*at: float) -> np.ndarray:
    """The arm with its hand straight down over a place, metres."""
    found = kinematics.inverse(base_for_point(at, DOWN, pad_forward(0.0)), kinematics.START_RAD)
    assert isinstance(found, kinematics.Solved)
    return found.q


class Loose(Trailing):
    """RoboLab's own arm: its joints follow what they are sent, but where joint 2 is near 0 all that
    is beyond joints 1 and 3 turns by the law of `sideways.py`, here in a hundred small steps, with
    so many times the hold. At `wall` radians to its left something stands that nothing moves."""

    wall = math.inf

    def __init__(self, at: tuple[float, float, float], times: float = 1.0) -> None:
        super().__init__("joint")
        self.q = joints_at(*at)
        self.tool = kinematics.forward(self.q)
        self.times, self.turns = times, 0.0
        self.way = [self.point]

    @property
    def point(self) -> np.ndarray:
        return point_ahead(self.tool, pad_forward(0.0))

    def step(self, row: np.ndarray) -> np.ndarray:
        there, at, tick = self.q + SHARE * (row[:7] - self.q), self.q[0] + self.q[2], STEP_S / 100
        for n in range(100):
            q2 = self.q[1] + (there[1] - self.q[1]) * (n + 0.5) / 100
            pull = self.times * HOLD * q2**2 * tick
            drives = (row[0] + row[2] - at) / kinematics.LAG_S
            self.turns = (self.turns + pull * drives) / (1 + pull)
            at += tick * self.turns
            if at > self.wall:
                at, self.turns = self.wall, 0.0
        there[2] = at - there[0]
        said = super(Trailing, self).step(np.append(there, row[7]))
        self.way.append(self.point)
        return said

    def beside(self, since: int, until: int) -> float:
        """How far the tool point went beside the straight line between two steps, metres."""
        way = np.array(self.way[since : until + 1])
        line = way[-1] - way[0]
        shares = np.clip((way - way[0]) @ line / (line @ line), 0, 1)
        return float(np.linalg.norm(way - way[0] - shares[:, None] * line, axis=1).max())


async def moves(
    arm: Trailing, *calls: tuple[str, dict[str, Any]], known: bool = False
) -> list[tuple[str, int]]:
    """What the tools answer that are called one after the other, and after how many steps. `known`:
    that the arm has little hold there has been seen before the first of them."""
    far, said = Far(), []
    far.arm = arm
    async with piloted(far) as (_, robot, executor):
        robot.transport._sideways.loose = known
        for verb, params in calls:
            said.append(((await executor.run_verb(verb, params)).summary, arm.steps))
    return said


def to(*at: float) -> tuple[str, dict[str, Any]]:
    return "move_tool", dict(zip("xyz", at, strict=True))


def test_the_hand_straight_down_goes_through_a_ring_in_which_joint_2_is_near_0() -> None:
    for out, up in ((0.44, 0.1), (0.52, 0.2)):
        assert abs(joints_at(out, 0.0, up)[1]) < 0.03
        assert abs(joints_at(out + 0.06, 0.0, up)[1]) > NEAR_RAD


@pytest.mark.parametrize("times", [0.5, 1.0, 2.0])
async def test_an_arm_that_ran_on_once_keeps_to_its_line_from_then_on(times: float) -> None:
    """With the hold that was read off RoboLab's arm, with half of it and with twice as much."""
    arm = Loose((0.55, 0.2, 0.1), times)
    said = await moves(arm, to(0.45, 0.0, 0.1), to(0.46, -0.12, 0.1), to(0.45, 0.1, 0.1))
    assert all(one.startswith("Reached") for one, _ in said)
    (_, first), (_, second), (_, third) = said
    assert arm.beside(first, second) < 0.02 and arm.beside(second, third) < 0.02


async def flown_by(
    engine: str, arm: Loose, *calls: tuple[str, dict[str, Any]]
) -> tuple[Sideways, list[int]]:
    """What is known at the end of an arm whose far end calls its engine so, and after how many
    steps each call was done."""
    far, done = Far(), []
    far.arm, far.welcome["engine"] = arm, engine
    async with piloted(far) as (_, robot, executor):
        for verb, params in calls:
            assert (await executor.run_verb(verb, params)).ok
            done.append(arm.steps)
        return robot.transport._sideways, done


@pytest.mark.parametrize("engine", [WEAK, f"{WEAK}-practice", "mujoco", "world"])
async def test_only_robolabs_own_arm_keeps_to_its_line_from_the_first_step_on(engine: str) -> None:
    """It is known for it by the name that its far end gives. Any other has to be found out, as that
    of the engine we practise on and of the small world here."""
    arm, calls = Loose((0.55, 0.2, 0.1)), (to(0.45, 0.0, 0.1), to(0.46, -0.12, 0.1))
    knows, (first, second) = await flown_by(engine, arm, *calls)
    assert knows.loose and arm.beside(first, second) < 0.005
    beside = arm.beside(0, first)
    assert beside < 0.005 if engine.startswith(WEAK) else beside > 0.01


async def test_one_of_that_name_that_has_hold_is_taken_for_one_within_3_steps(
    monkeypatch: Any,
) -> None:
    """There is no such arm. The faster it sets out in the middle of the ring, the farther its first
    step throws it. Near the edge that takes longer, and it is sent nearly the same."""
    plain, other = Sideways.against, []

    def counted(self: Sideways, sent: np.ndarray, now: np.ndarray, step_s: float) -> np.ndarray:
        out = plain(self, sent, now, step_s)
        other.append(not np.array_equal(out, sent))
        return out

    monkeypatch.setattr(Sideways, "against", counted)
    arm = Loose((0.44, 0.15, 0.1), 1e4)  # with ten thousand times the hold
    ways = (("move_tool", {"x": 0.44, "y": y, "z": 0.1, "speed": 0.3}) for y in (-0.15, 0.15))
    knows, (first, second) = await flown_by(WEAK, arm, *ways)
    assert not knows.loose and len(other) > 20 and 0 < sum(other) <= 3
    assert arm.beside(0, first) < 0.005 and arm.beside(first, second) < 0.002


def test_that_name_is_the_one_that_robolabs_far_end_gives() -> None:
    run = Path(__file__).parents[1] / "bridge" / "robolab" / "run.py"
    assert f'\nENGINE = "{WEAK}"\n' in run.read_text("utf-8")


async def test_an_arm_with_hold_is_sent_what_it_always_was(monkeypatch: Any) -> None:
    async def sent() -> np.ndarray:
        far = Far()
        far.arm = Trailing("joint")
        far.arm.q = joints_at(0.55, 0.2, 0.1)
        far.arm.tool = kinematics.forward(far.arm.q)
        async with piloted(far) as (_, _, executor):
            for verb, params in (to(0.45, 0.0, 0.1), to(0.46, -0.12, 0.1), to(0.6, -0.1, 0.2)):
                assert (await executor.run_verb(verb, params)).ok
        return np.concatenate(far.acts)

    rows = await sent()
    monkeypatch.setattr(Sideways, "against", lambda self, row, now, step_s: row)
    assert np.array_equal(rows, await sent())


NEAR = joints_at(0.45, 0.0, 0.1)


def flown(knows: Sideways, targets: np.ndarray, turns: Any) -> list[np.ndarray]:
    """What an arm with hold is sent for these targets of joint 1, near 0 all the way, when besides
    what its drives do something turns it by so much in each step."""
    q, sent = NEAR.copy(), []
    for n, target in enumerate(targets):
        row = NEAR.copy()
        row[0] += target
        out = knows.against(row, q, STEP_S)
        sent.append(out - row)
        before = q.copy()
        q = q + SHARE * (out - q)
        q[0] += turns(n, q[0] - before[0])
        knows.feel(before, out, q, STEP_S)
    return sent


LINE = np.concatenate((np.linspace(0, 0.6, 20), np.full(20, 0.6), np.linspace(0.6, 0, 20)))
"""Out to a side, a stand and back, radians of joint 1."""


@pytest.mark.parametrize(
    "turns",
    [
        lambda n, went: 0.0,
        lambda n, went: -went,  # held fast
        lambda n, went: -went if n < 12 else 0.0,  # and let go
        lambda n, went: -0.02 if n > 5 else 0.0,  # pushed back
    ],
)
def test_an_arm_with_hold_that_something_stops_is_sent_what_it_always_was(turns: Any) -> None:
    knows = Sideways()
    assert not np.any(flown(knows, LINE, turns)) and not knows.loose


@pytest.mark.parametrize("push", [0.005, 0.01, 0.02, 0.03])
@pytest.mark.parametrize("since", [0, 5, 21, 25, 30])
def test_one_that_something_pushes_along_is_tried_with_little_at_the_most(
    push: float, since: int
) -> None:
    knows = Sideways()
    sent = flown(knows, LINE, lambda n, went: push if n >= since else 0.0)
    assert np.abs(sent).max() <= TRY_RAD / 2 + 1e-9 and not knows.loose
    assert np.count_nonzero(np.abs(sent).max(axis=1)) <= 6


def test_an_arm_that_has_hold_after_all_is_told_by_one_step() -> None:
    knows = Sideways()
    knows.loose = True  # as after a mistake, or where joint 2 is not what it reads
    sent = flown(knows, LINE, lambda n, went: 0.0)
    assert not knows.loose
    assert np.count_nonzero(np.abs(sent).max(axis=1)) == 1


def test_no_joint_is_sent_farther_ahead_than_it_trails_by_at_its_top_speed() -> None:
    some = np.random.default_rng(1)
    knows = Sideways()
    knows.loose = True
    for _ in range(500):
        now = NEAR + some.uniform(-0.1, 0.1, 7)
        knows.speed = float(some.uniform(-3, 3))
        out = knows.against(now + some.uniform(-0.3, 0.3, 7), now, STEP_S)
        assert np.all(np.abs(out - now)[[0, 2]] <= np.array(_AHEAD)[[0, 2]] + 1e-9)


async def test_no_push_is_read_from_an_arm_that_lags_and_runs_on_by_itself() -> None:
    arm = Loose((0.55, 0.2, 0.1))
    carry = ("carry", {"x": 0.46, "y": -0.12, "z": 0.1, "speed": 0.3})
    _, (said, _) = await moves(arm, to(0.45, 0.0, 0.1), carry)
    assert "felt no touch" in said
    assert "cm of its way the arm was weak to the side, and felt no push from there" in said


@pytest.mark.parametrize(
    ("begin", "end", "speed"),
    [
        ((0.426, -0.187, 0.139), (0.391, 0.218, 0.139), 0.2),
        ((0.388, 0.192, 0.15), (0.414, -0.215, 0.15), 0.3),
        ((0.356, 0.208, 0.106), (0.383, -0.149, 0.106), 0.3),
        ((0.439, 0.16, 0.137), (0.422, -0.102, 0.137), 0.3),
        ((0.439, 0.16, 0.137), (0.422, -0.102, 0.137), 0.5),
    ],
)
async def test_nor_where_its_way_goes_along_the_edge_of_that_ring(
    begin: tuple[float, float, float], end: tuple[float, float, float], speed: float
) -> None:
    """In and out of it: 3 to 6 N were read there from nothing."""
    carry = ("carry", dict(zip("xyz", end, strict=True), speed=speed))
    [(said, _)] = await moves(Loose(begin), carry, known=True)
    assert "felt no touch" in said


async def test_a_push_in_that_ring_does_not_say_that_nothing_was_there() -> None:
    """There it feels nothing from the side. In three of four such pushes in practice flights the
    thing had moved."""
    push = ("push", {"x": 0.44, "y": 0.0, "z": 0.1, "by_cm": 2})
    [(said, _)] = await moves(Loose((0.42, -0.13, 0.1)), push, known=True)
    assert re.match(
        r"Felt no touch on 13 cm, took \d\.\d s\. For 1[23] cm of its way the arm was weak to the "
        r"side, and felt no push from there\. Tool point \(",
        said,
    ), said


IN_IT = (0.1, 0.4312), (0.3, 0.5519)
"""How far out the middle of that ring is, at two heights."""


async def ends_there(up: float, out: float) -> list[tuple[str, float, float]]:
    """Moves from the side to places up to 3 mm off the middle of the ring: what each answered, how
    far off 0 joint 2 is then, and how far from the place the hand is."""
    found = []
    for off, degrees, speed in itertools.product((-0.003, 0.0, 0.003), (-35, 50), (0.25, 0.5)):
        a, arm = math.radians(degrees), Loose((0.5, 0.1, up + 0.1))
        at = round((out + off) * math.cos(a), 4), round((out + off) * math.sin(a), 4), up
        verb, asked = to(*at)
        [(said, _)] = await moves(arm, (verb, asked | {"speed": speed}), known=True)
        found.append((said, abs(float(arm.q[1])), float(np.linalg.norm(arm.point - at))))
    return found


@pytest.mark.parametrize(("up", "out"), IN_IT)
async def test_a_hand_that_comes_from_the_side_rests_a_few_millimetres_beside_that_ring(
    monkeypatch: Any, up: float, out: float
) -> None:
    """With joint 2 at 0 as it ends nothing stops it there, and most of these moves ran on."""
    assert abs(joints_at(out, 0.0, up)[1]) < 0.002
    for said, off, beside in await ends_there(up, out):
        told = re.match(
            r"Reached, took \d\.\d s; it rests (\d+) mm (?:farther out|nearer to the base): right "
            r"there the arm has no hold to the side\. ",
            said,
        )
        assert told is not None, said
        assert off > 0.8 * verbs.LIMP_RAD and beside < int(told[1]) / 1000 + 0.004 < 0.017
    monkeypatch.setattr(verbs, "_beside", lambda leg: 0.0)
    some = [said.startswith("Reached") for said, _, _ in await ends_there(up, out)]
    assert sum(some) < len(some) / 2


async def test_a_hand_that_goes_straight_down_in_that_ring_comes_to_rest_right_there() -> None:
    (up, out), way = IN_IT[0], Loose((IN_IT[0][1], 0.0, 0.2))
    [(said, _)] = await moves(way, to(out, 0.0, up), known=True)
    assert said.startswith("Reached, took ") and " rests " not in said, said
    assert abs(way.q[1]) < verbs.LIMP_RAD
    assert way.point == pytest.approx((out, 0.0, up), abs=verbs.ARRIVED_M)


async def test_the_next_way_begins_where_the_hand_came_to_rest_beside_that_ring() -> None:
    (up, out), arm = IN_IT[1], Loose((0.5, 0.1, 0.4))
    a = math.radians(-35)
    there = {"x": round(out * math.cos(a), 4), "y": round(out * math.sin(a), 4), "z": up}
    path = [{**there, "grip": "open"}, {**there, "z": 0.2}]
    [(said, _)] = await moves(arm, ("move_tool_path", {"waypoints": path}), known=True)
    assert "All 2 reached" in said and "at 1 it rests " in said and "at 2 it" not in said, said
    assert arm.point == pytest.approx((there["x"], there["y"], 0.2), abs=verbs.ARRIVED_M)


RUNS_ON = "It is weak to the side at this reach, and 2 cm nearer or farther it holds."


@pytest.mark.parametrize("verb", ["move_tool", "carry"])
async def test_no_place_counts_as_reached_while_the_arm_runs_on_past_it(
    monkeypatch: Any, verb: str
) -> None:
    """To the middle of that ring, where nothing stops an arm that goes right there, and to 1 cm
    beside it."""
    monkeypatch.setattr(verbs, "_beside", lambda leg: 0.0)

    async def goes(out: float) -> tuple[bool, str, Loose, np.ndarray]:
        begin, end = ((out * math.cos(a), out * math.sin(a), 0.1) for a in (-0.35, 0.2))
        far = Far()
        far.arm = arm = Loose(begin)
        async with piloted(far) as (_, robot, executor):
            robot.transport._sideways.loose = True
            result = await executor.run_verb(verb, dict(zip("xyz", end, strict=True), speed=0.4))
            assert (await executor.run_verb("wait", {"seconds": 1.5})).ok
        return result.ok, result.summary, arm, np.array(end)

    assert abs(joints_at(0.4312, 0.0, 0.1)[1]) < 1e-3
    ok, said, arm, end = await goes(0.4312)
    assert not ok and "NOT reached" in said and "still turns left at " in said and RUNS_ON in said
    assert np.linalg.norm(arm.point - end) > 0.3  # by then
    for out in (0.4212, 0.4412):
        ok, said, arm, end = await goes(out)
        assert ok and "turns" not in said
        assert np.linalg.norm(arm.point - end) < 0.002


async def test_an_arm_that_is_about_to_come_back_is_not_said_to_hold_there() -> None:
    """It ran 6 cm past its place, and stands for a step or two before it comes back."""
    arm = Loose((0.4272 * math.cos(0.45), -0.4272 * math.sin(0.45), 0.1))
    end = 0.4272 * math.cos(0.25), 0.4272 * math.sin(0.25), 0.1
    way = dict(zip("xyz", end, strict=True), speed=0.4)
    ((said, _),) = await moves(arm, ("move_tool", way), known=True)
    off = [float(np.linalg.norm(at - end)) for at in arm.way]
    assert "holds there" not in said and off[-1] < 0.03 < 0.05 < max(off[-15:])


class Swings(Loose):
    """One that goes to and fro in the ring by a centimetre, a step each way, as that of our
    practice engine does there."""

    def step(self, row: np.ndarray) -> np.ndarray:
        if abs(self.q[1]) < 0.05:
            self.turns += 0.3 if self.steps % 2 else -0.3
        return super().step(row)


@pytest.mark.parametrize(("verb", "out", "up"), [("move_tool", 0.426, 0.1), ("carry", 0.466, 0.15)])
async def test_what_goes_to_and_fro_about_its_place_has_arrived(
    verb: str, out: float, up: float
) -> None:
    far = Far()
    far.arm = arm = Swings((out * math.cos(0.45), -out * math.sin(0.45), 0.1))
    end = out * math.cos(0.25), out * math.sin(0.25), up
    async with piloted(far) as (_, robot, executor):
        robot.transport._sideways.loose = True
        result = await executor.run_verb(verb, dict(zip("xyz", end, strict=True), speed=0.2))
    assert result.ok and "turns" not in result.summary
    assert np.linalg.norm(arm.point - end) < 0.015


async def test_what_has_done_its_job_is_ok_and_says_that_the_arm_still_turns(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(verbs, "_beside", lambda leg: 0.0)

    def into(share: float) -> tuple[np.ndarray, np.ndarray]:  # the middle of the ring, and on in it
        out, angle = 0.4312 + 0.08 * max(0.0, 1 - 2 * share), 0.8 * share - 0.4
        return np.array([out * math.cos(angle), out * math.sin(angle), 0.1]), DOWN

    async def goes(body: Body, _: Any) -> str:
        await body.way(into, 0.35, 0.0, speed=0.4, until=lambda body: body.arm.at[1] > 0.03)
        return "It is done."

    far = Far()
    far.arm = Loose((0.5112 * math.cos(0.4), -0.5112 * math.sin(0.4), 0.1))
    async with piloted(far) as (_, robot, _executor):
        robot.transport._sideways.loose = True
        result = await movement(goes)(VerbContext(transport=robot), None)
    assert result.ok and result.summary.startswith("It is done. ")
    assert "The arm still turns left at " in result.summary and RUNS_ON in result.summary


async def test_a_move_that_does_not_get_there_says_that_the_arm_still_turns() -> None:
    arm = Loose((0.55, 0.2, 0.1), 0.1)  # with a tenth of its hold
    said = await moves(arm, to(0.45, 0.0, 0.1), to(0.43, 0.15, 0.1), to(0.43, -0.1, 0.1))
    late = [one for one, _ in said if "NOT reached" in one]
    assert late and "still turns left" in late[0] and "holds there" not in late[0]
    assert RUNS_ON in late[0]


class Blown(Loose):
    """One whose joints read no numbers from its second step on, as RoboLab's own do where the
    physics blow up as the hand closes."""

    def step(self, row: np.ndarray) -> np.ndarray:
        said = super().step(row)
        if self.steps > 1:
            said[9:16] = math.nan
        return said


async def test_an_arm_that_something_holds_up_there_is_not_said_to_turn() -> None:
    arm = Loose((0.55, 0.2, 0.1))
    arm.wall = 0.4  # which only the last move goes to
    said = await moves(arm, to(0.45, 0.0, 0.1), to(0.46, -0.12, 0.1), to(0.39, 0.23, 0.1))
    last, _ = said[-1]
    assert "NOT reached" in last and "It is weak to the side at this reach." in last
    assert "still turns" not in last and ", and holds there. It is weak " in last


async def test_joints_that_read_no_numbers_in_the_ring_stop_nothing() -> None:
    far = Far()
    far.arm = arm = Blown((0.45, 0.0, 0.1))
    async with asyncio.timeout(30), piloted(far) as (_, _, executor):
        assert (await executor.run_verb("wait", {"seconds": 1.0})).ok
    assert arm.steps == 15 and all(len(rows) for rows in far.acts)


async def test_a_segment_that_is_refused_on_its_way_leaves_the_books_right() -> None:
    far = Far()
    far.arm = arm = Loose((0.45, 0.1, 0.1))
    async with piloted(far) as (_, robot, executor):
        far.script["act"] = [truth, truth, refusing("busy", "another one moves it")]
        result = await executor.run_verb(*to(0.46, -0.1, 0.1))
        assert not result.ok
        state = await robot.transport.get_state()
        assert state.t == pytest.approx(2 * STEP_S) and arm.steps == 2
        assert np.allclose(state.extras["q"], arm.q)


async def test_after_a_stop_no_further_step_goes_out_and_the_books_have_what_was_played() -> None:
    far = Far()
    far.arm = arm = Loose((0.45, 0.1, 0.1))
    async with piloted(far) as (_, robot, executor):

        def stopped(_message: Any) -> None:  # with this step in the air, as `stop` does it
            executor.stops += 1
            robot.transport.let_off()

        far.script["act"] = [truth, truth, stopped]
        result = await executor.run_verb(*to(0.46, -0.1, 0.1))
        assert not result.ok and STOPPED in result.summary
        state = await robot.transport.get_state()
        assert state.t == pytest.approx(3 * STEP_S) and arm.steps == len(far.acts) == 3
        assert np.allclose(state.extras["commanded"], arm.tool)
