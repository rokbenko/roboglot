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
    WRIST,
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
    share of what it would in the end, and a little to a side. Its push goes `out`, which is up."""

    out = np.array([0.0, 0.0, 1.0])

    def __init__(self, arm: SolvedArm, top: Any, stiff: float = FIRM, gives: float = math.inf):
        self.arm, self.stiff, self.gives = arm, stiff, gives
        self.top = top if callable(top) else lambda point: top
        self.pushes: list[float] = []

    def __call__(self, point: np.ndarray) -> np.ndarray:
        deep = float(self.top(point) - point[2]) * self.out[2]
        if deep <= 0:
            self.pushes.append(0.0)
            return point
        moves = self.arm.levers(np.array(self.arm.q))
        eases = (1 - math.exp(-STEP / kinematics.LAG_S)) * moves @ (self.out @ moves) / 400
        lets = self.out @ eases
        push = deep / (1 / self.stiff + lets)
        if push / self.stiff > self.gives:
            push = (deep - self.gives + self.stiff * self.gives / FIRM) / (1 / FIRM + lets)
        self.pushes.append(push)
        return np.asarray(point + push * eases)


def over(
    top: Any,
    stiff: float = FIRM,
    gives: float = math.inf,
    turn: tuple[float, float] = (90, 0),
    **arm: Any,
) -> tuple[Pilot, Cushion]:
    """The shut hand 4 cm over it, fingers straight down if its pitch and yaw are not given."""
    fly = Pilot(SolvedArm("joint", **arm))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.14, pitch=turn[0], yaw=turn[1])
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


def test_it_presses_as_hard_with_something_in_a_hand_whose_wrist_turns_by_itself() -> None:
    """By all seven joints a level hand pressed 2 N harder or less hard than it said."""
    fly, thing = over(0.1, turn=(0, 45), thing_mm=36, wrist=WRIST)
    assert "pressed with 10 N" in fly.ok("press", z=0.08, newtons=10, seconds=1)
    pressed = [push for push in thing.pushes if push > 1]
    assert np.median(pressed) == pytest.approx(10, abs=1), pressed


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


@pytest.mark.parametrize("hand", ["open", "close"])
@pytest.mark.parametrize(
    ("to", "side"), [({"z": 0.08}, "back"), ({"x": 0.6}, "up")], ids=["down", "forward"]
)
def test_a_press_that_comes_back_aslant_says_which_way_it_pushed_the_hand(
    hand: str, to: dict[str, float], side: str
) -> None:
    """With a knob between the open fingers a lid stood still under what it told as 20 N."""
    fly, thing = over(lambda point: 0.1 + (point[0] - 0.5))
    fly.ok("gripper", action=hand)
    thing.out = np.array([-1.0, 0.0, 1.0]) / math.sqrt(2)
    said = fly.ok("press", newtons=10, **to)
    found = re.search(
        rf"\. Besides, something pushed {side} with (\d+) N: the hand is on an edge or a slope "
        r"there(, or something stands between its open fingers)?\. Press where it is flat\. Drew ",
        said,
    )
    assert found is not None and (found[2] is not None) == (hand == "open"), said
    assert float(found[1]) == pytest.approx(10, abs=2)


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
    assert re.match(r"Felt no touch on 4\.\d cm, took \d\.\d s\. Tool point \(", said), said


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


def test_a_press_with_something_held_says_that_the_tips_may_have_pressed() -> None:
    """What it felt is the push on the hand, and only at first that of what it holds."""
    slid = r" \(by the hand: what it holds may have slid up, and the tips pressed\)"
    fly = holding(0.2)
    fly.ok("move_tool", z=0.17)
    fly.arm.wall = Cushion(fly.arm, 0.15)
    said = fly.ok("press", z=0.13)
    assert re.search(
        r"pressed with 10 N, \d+ to \d+, for 1 s" + slid + ", and that gave way", said
    ), said
    fly.ok("move_tool", z=0.17)
    fly.arm.wall = Cushion(fly.arm, 0.15, 400, 0.05)
    said = fly.no("press", z=0.14)
    assert re.search(r"it gave way as far as the point, by \d+ mm at \d N" + slid, said), said
    empty, _ = over(0.1)
    assert "slid up" not in empty.ok("press", z=0.08)


# ── wipe ─────────────────────────────────────────────────────────────────────────────────────

WIPED = re.compile(
    r"touched at \(.*?\)[,;] went (\d+\.\d) cm along in touch[,;] pressed with (\d+) N, (\d+) to "
    r"(\d+)[,;] drew back 3 cm, took \d+\.\d s\. "
)


@pytest.mark.parametrize("speed", [0.05, 0.12])
@pytest.mark.parametrize(
    "top",
    [
        0.1,
        lambda point: 0.1 + 0.12 * (0.1 - point[1]),
        lambda point: 0.1 + 0.008 * math.sin((0.1 - point[1]) * 30),
    ],
    ids=["level", "rising", "wavy"],
)
def test_it_follows_a_surface_and_presses_as_it_was_told_all_the_way(
    top: Any, speed: float
) -> None:
    fly, thing = over(top)
    said = fly.ok("wipe", y=-0.1, newtons=8, speed=speed)
    found = WIPED.search(said.replace("Touched", "touched"))
    assert found is not None, said
    went, middle, least, most = (float(number) for number in found.groups())
    assert went == pytest.approx(20, abs=1) and middle == pytest.approx(8, abs=1.5)
    assert least > 2 and most < 16
    on = [push for push in thing.pushes if push]
    assert np.median(on) == pytest.approx(8, abs=1.5), "by what it really felt"
    first, last = (thing.pushes.index(on[0]), len(thing.pushes) - thing.pushes[::-1].index(on[-1]))
    assert min(thing.pushes[first + 8 : last]) > 0, "it never came off it"
    assert thing.pushes[-1] == 0 and fly.arm.point[1] == pytest.approx(-0.1, abs=0.012)


def test_a_wipe_ends_where_the_surface_does_and_says_where_that_is() -> None:
    fly, thing = over(lambda point: 0.1 if point[1] > 0.0 else -1.0)
    said = fly.no("wipe", y=-0.1)
    found = re.match(r"The touch was lost at (\(.*?\)): it ends there, or falls away\. ", said)
    assert found is not None and WIPED.search(said) is not None, said
    assert point_in(found[1])[1] == pytest.approx(0, abs=0.012)
    assert -0.06 < fly.arm.point[1] < 0.0 and thing.pushes[-1] == 0


@pytest.mark.parametrize("own", [-1.6, 1.6])
def test_a_wipe_counts_from_what_the_hand_read_before_it_touched(own: float) -> None:
    """So many newtons a shut hand read along its fingers in free air, in what others recorded of
    RoboLab's own arm. An edge was not told then, or it pressed by so much harder or less hard."""
    fly, thing = over(lambda point: 0.1 if point[1] > 0.0 else -1.0, hung=-own / 9.81)
    said = fly.no("wipe", y=-0.1)
    found = re.match(r"The touch was lost at (\(.*?\)): it ends there, or falls away\. ", said)
    assert found is not None, said
    assert point_in(found[1])[1] == pytest.approx(0, abs=0.012)
    pressed = [push for push in thing.pushes[1::2] if push]  # asked twice a step, and goes by that
    assert np.median(pressed) == pytest.approx(5, abs=0.5), said


def test_a_wipe_ends_at_what_stands_in_its_way_and_says_where_and_how_hard() -> None:
    fly, thing = over(0.1)

    def wall(point: np.ndarray) -> np.ndarray:
        point = thing(point)
        return point if point[2] > 0.115 else np.array([point[0], max(point[1], 0.0), point[2]])

    fly.arm.wall = wall
    said = fly.no("wipe", y=-0.1)
    found = re.match(
        r"Held up at (\(.*?\)) by (\d+) N: something stands in the way there, or the tips stick\. "
        r"If they do, go the other way along, or turn the hand\. Before that: ",
        said,
    )
    assert found is not None and WIPED.search(said) is not None, said
    assert point_in(found[1])[1] == pytest.approx(0, abs=0.004) and 15 < float(found[2]) < 45
    assert fly.arm.point[2] == pytest.approx(0.13, abs=0.012), "and it drew back"


def test_a_wipe_goes_slowly_where_the_arm_would_press_tips_that_stick_on_the_harder() -> None:
    """Away from the robot it gives way aslant, and towards it the other way."""
    took = {}
    for name, begins, ends in (("away", 0.45, 0.6), ("back", 0.6, 0.45)):
        fly, thing = over(0.1)
        fly.ok("move_tool", x=begins, y=0)
        said = fly.ok("wipe", x=ends, newtons=8, speed=0.12)
        assert ("cm along in touch, slowly, as tips stick that way" in said) == (name == "away")
        assert np.median([push for push in thing.pushes if push]) == pytest.approx(8, abs=1.5)
        took[name] = float(re.findall(r"took (\d+\.\d) s", said)[-1])
    assert took["away"] > took["back"] + 2


def grooved(*places: float) -> Pilot:
    """A shut hand over a surface with a groove a centimetre wide beyond each of these along y."""
    return over(lambda point: 0.05 if any(y - 0.01 < point[1] < y for y in places) else 0.1)[0]


def test_a_wipe_goes_on_over_a_groove_and_says_how_much_of_its_way_it_was_in_touch() -> None:
    """The tips are over it in a step or two."""
    said = grooved(0.0).ok("wipe", y=-0.1)
    found = re.search(
        r"went (\d+\.\d) cm along, in touch on (\d+) % of it, pressed with 5 N, 0 to ", said
    )
    assert found is not None and float(found[1]) == pytest.approx(20, abs=1), said
    assert 91 <= int(found[2]) <= 97, said


def test_a_wipe_that_was_off_for_a_tenth_of_its_way_and_more_was_not_done() -> None:
    said = grooved(0.06, 0.03, 0.0, -0.03, -0.06).no("wipe", y=-0.1)
    found = re.match(
        r"In touch on only (\d+) % of the way: go over it once more, or the other way along\. "
        r"Before that: touched at \(.*?\); went \d+\.\d cm along, in touch on (\d+) % of it; ",
        said,
    )
    assert found is not None and found[1] == found[2] and 65 <= int(found[1]) < 90, said


def test_a_wipe_over_nothing_says_so_and_one_that_cannot_be_gone_moves_nothing() -> None:
    fly = Pilot(SolvedArm("joint"))
    sent = len(fly.arm.sent)
    said = fly.no("wipe", z=0.05)
    assert said.startswith("Not moved: name a point to the side of the fingers and not along them.")
    assert fly.no("wipe", x=1.4).startswith("Not moved: ")
    assert len(fly.arm.sent) == sent
    said = fly.no("wipe", y=0.1)
    assert re.match(r"Felt no touch on [45]\.\d cm along the fingers, took \d", said), said


def test_a_wipe_with_something_held_says_that_the_tips_may_have_pressed() -> None:
    """What it felt is the push on the hand, and not that of what it holds."""
    fly = holding(0.2)
    fly.ok("move_tool", z=0.17)
    fly.arm.wall = Cushion(fly.arm, 0.15)
    said = fly.ok("wipe", y=0.05)
    assert re.search(
        r"pressed with \d+ N, \d+ to \d+ \(by the hand: what it holds may have slid up, and the "
        r"tips pressed\), drew back 3 cm",
        said,
    ), said
    empty, _ = over(0.1)
    assert "slid up" not in empty.ok("wipe", y=-0.05)


def test_a_wipe_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.17)
    rising = lambda y: 0.155 + 0.3 * (y + 0.1)  # noqa: E731
    fly.arm.wall = lambda point: np.array([*point[:2], max(point[2], rising(point[1]))])
    said = fly.no("wipe", y=0.3)
    assert re.match(r"What the hand held is gone, took .*? Before that: touched at ", said), said


# ── give ─────────────────────────────────────────────────────────────────────────────────────


def pushed(arm: SolvedArm, push: Any, begins: float, ends: float = math.inf) -> None:
    """Something that pushes on the hand, or draws at it, with so many newtons along x, y and z from
    so many seconds from now on. They may be a function of the seconds since then."""
    now = arm.t

    def gives_way(point: np.ndarray) -> np.ndarray:
        if not begins <= arm.t - now < ends:
            return point
        moves = arm.levers(np.array(arm.q))
        share = 1 - math.exp(-STEP / kinematics.LAG_S)
        newtons = push(arm.t - now - begins) if callable(push) else push
        return np.asarray(point + share * moves @ moves.T @ np.array(newtons) / 400)

    arm.wall = gives_way


def held_out(arm: type[SolvedArm] = SolvedArm) -> Pilot:
    """The hand holds 300 g up in the air."""
    fly = holding(0.3, arm)
    fly.ok("move_tool", z=0.18)
    return fly


@pytest.mark.parametrize(
    ("push", "side"),
    [
        ([0, 0, 7], "up"),
        ([0, -9, 0], "right"),
        ([-8, 0, 0], "back"),
        ([6, 6, 0], "forward and left"),
    ],
)
def test_the_hand_opens_as_somebody_takes_hold_of_what_it_gives(push: Any, side: str) -> None:
    fly = held_out()
    pushed(fly.arm, push, 2.0)
    said = fly.ok("give")
    found = re.match(
        r"The push on the hand changed by (\d+) N ([a-z ]+) after (\d\.\d) s, and the hand "
        r"is open to (\d+) mm\. ",
        said,
    )
    assert found is not None and found[2] == side and int(found[4]) > 80, said
    assert float(found[1]) == pytest.approx(np.linalg.norm(push), abs=2)
    assert 2 < float(found[3]) < 3.5 and not fly.arm.closed


def test_what_somebody_has_hold_of_already_is_given_at_once() -> None:
    fly = held_out()
    pushed(fly.arm, [0, 8, 0], 0.0)
    found = re.match(r"The push on the hand changed by \d N left after (\d\.\d) s", fly.ok("give"))
    assert found is not None and float(found[1]) < 2


@pytest.mark.parametrize(
    ("push", "begins", "ends"),
    [
        ([20, 0, 0], 1.0, 1.15),
        ([0, 2.5, 0], 1.0, math.inf),
        (lambda t: [0, 6 * math.cos(5.3 * t), 0], 0.0, math.inf),
    ],
    ids=["a knock", "a light touch", "a thing that swings"],
)
def test_nothing_but_somebody_who_draws_at_it_opens_a_hand_that_gives(
    push: Any, begins: float, ends: float
) -> None:
    fly = held_out()
    stood = fly.arm.point
    pushed(fly.arm, push, begins, ends)
    said = fly.no("give", seconds=4)
    assert said.startswith("Nobody took it within 4 s: it is still held.")
    assert fly.arm.grips, "it holds it as before"
    assert np.linalg.norm(fly.arm.point - stood) < 0.01


def test_what_slid_in_a_hand_that_nobody_took_it_from_is_not_as_it_was() -> None:
    fly = held_out(Loses)
    fly.arm.left, fly.arm.above = (0.3, 24.0), 0.0  # type: ignore[attr-defined]
    said = fly.no("give", seconds=2)
    slid = "On the way the gap went from 36 to 24 mm."
    assert said.startswith(f"Nobody took it within 2 s: it is still held. {slid} Tool "), said


def test_what_is_drawn_out_of_a_hand_that_gives_is_said_to_be_gone() -> None:
    fly = held_out(Loses)
    pushed(fly.arm, [0, 0, 40], 1.0)
    said = fly.no("give", newtons=30)
    assert re.match(r"What the hand held is gone after \d\.\d s: drawn out, or it slid\. ", said)


@pytest.mark.parametrize("hand", ["open", "close"])
def test_a_hand_with_nothing_in_it_has_nothing_to_give(hand: str) -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("gripper", action=hand)
    sent = len(fly.arm.sent)
    assert fly.no("give").startswith("Not moved: nothing is in the hand to give.")
    assert len(fly.arm.sent) == sent
