"""The movement that lays down something long, through a real `Executor` over the arm of
`test_robolab_verbs.py`, with something in its hand that hangs with an end down."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from tests.test_robolab_measure import scene
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, floor, holding

__all__ = ["_loops_closed"]

FAR = 0.15
"""How far from its end the hand holds it, in metres."""


class Hangs:
    """Something long that hangs with an end down, held so far from that end. The end stays where it
    touched until all of it lies, and pushes on the hand along the thing: the hand goes round it."""

    def __init__(self, arm: SolvedArm, end: list[float]) -> None:
        self.arm, self.end, self.lies = arm, np.array(end), False

    def __call__(self, point: np.ndarray) -> np.ndarray:
        self.lies = self.lies or point[2] <= self.end[2] + 0.002
        if not self.lies:
            moves = self.arm.levers(self.arm.q)
            for _ in range(8):  # the arm gives way to such a push until it is far enough
                off = point - self.end
                if (short := FAR - float(np.linalg.norm(off))) <= 1e-6:
                    break
                gives = moves @ moves.T @ off
                point = point + gives * (short * FAR / float(gives @ off))
        return np.array([point[0], point[1], max(point[2], self.end[2])])


def hanging(
    kilos: float, slant: float, side: int, arm: type[SolvedArm] = SolvedArm
) -> tuple[Pilot, np.ndarray]:
    """A pilot whose hand is 17 cm over the table with something that hangs so many degrees down to
    one side of it, and where the tool point is when that lies under it."""
    fly = holding(kilos, arm)
    foot = float(fly.arm.point[2])
    fly.ok("move_tool", z=foot + 0.17)
    x, y, _ = (float(one) for one in fly.arm.point)
    end = [x + side * FAR * math.cos(math.radians(slant)), y, foot]
    fly.arm.wall = Hangs(fly.arm, end)
    return fly, np.array([x, y, foot])


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("slant", [30, 60, 75])
@pytest.mark.parametrize("kilos", [0.15, 0.8])
def test_what_hangs_with_an_end_down_is_laid_down_at_its_place(
    kilos: float, slant: float, side: int
) -> None:
    fly, place = hanging(kilos, slant, side)
    seen: list[tuple[bool, np.ndarray]] = []

    async def beside() -> None:
        seen.append((fly.arm.closed, fly.arm.point.copy()))

    fly.arm.beside = beside
    said = fly.ok("lay_down", z=float(place[2]))
    assert re.search(r" cm down, \d+ cm over that z, laid down on \d+ cm more, ", said), said
    assert " hangs on the hand: look how it lies. Tool point (" in said
    let_go = next(point for closed, point in seen if not closed)
    x, y, z = map(float, re.findall(r" mm at \((.+?), (.+?), (.+?)\), drew back ", said)[0])
    assert np.linalg.norm(let_go - [x, y, z]) < 0.002, "and it says where"
    assert abs(let_go[2] - place[2]) < 0.004, "it was dropped"
    assert np.linalg.norm((let_go - place)[:2]) < 0.012, "it lies beside its place"


def test_set_down_keeps_it_and_names_a_look_at_how_it_hangs() -> None:
    """No look has shown it yet. Where one has, the answer names this movement (`under.py`)."""
    fly, place = hanging(0.3, 60, 1)
    said = fly.no("set_down", z=float(place[2]))
    assert said.startswith("Not let go: something stopped it from below with the tool point at (")
    assert " cm over that z. An end of it may stand there, or a part of it on something " in said
    assert ' Go up and look how it hangs: `robot_run_verbs` {"steps": [{"verb": "carry", ' in said
    assert "gripper closed at 36 mm" in said
    assert ", laid down on " in fly.ok("lay_down", z=float(place[2]))


@pytest.mark.parametrize("under", [0.08, FAR])
def test_what_does_not_come_to_lie_is_not_let_go(under: float) -> None:
    """Something else lies under it, or it does not turn between the fingers and stands on its end:
    the hand comes no lower than so far over the height that is given."""
    fly, place = hanging(0.3, 90, 1)
    hangs, low = fly.arm.wall, float(place[2]) + under

    def rests(point: np.ndarray) -> np.ndarray:
        x, y, z = hangs(point)
        return np.array([x, y, max(z, low)])

    fly.arm.wall = rests
    said = fly.no("lay_down", z=float(place[2]), back_cm=6)
    height = float(fly.arm.point[2])
    told = r"^Not let go: .* no lower than \(.+?, .+?, (.+?)\), still (\d+) cm over that z\. "
    assert (ends := re.search(told, said)) and abs(height - low) < 0.01, said
    assert abs(float(ends[1]) - height) < 0.004 and int(ends[2]) == round(100 * under)
    # with its height, since without one it may be kept there as well
    [z] = re.findall(
        r' look\. `set_down` \{"z": (.+?), "back_cm": 6\.0\} lets go of it there, ', said
    )
    assert abs(float(z) - height) < 0.001
    assert "gripper closed at 36 mm" in said and "opened" not in said
    assert " cm down, opened to 85 mm, drew back 6 cm, " in fly.ok("set_down", back_cm=6)


def test_what_hangs_level_is_let_go_where_it_stands() -> None:
    fly = holding(0.5)
    foot = float(fly.arm.point[2])
    fly.ok("move_tool", z=foot + 0.12)
    said = fly.ok("lay_down", z=foot, back_cm=5)
    assert said.startswith("It was stopped from below with the tool point at (")
    assert "laid down" not in said and " mm, drew back 5 cm, took " in said


class Slips(SolvedArm):
    """One that has had it up, and out of whose hand it slips on the way down."""

    up = False

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        self.up = self.grips and (self.up or self.point[2] > 0.2)
        if self.grips and self.up and self.point[2] < 0.12:
            self.kilos, self.thing_mm = 0.0, 0.0


def test_where_the_fingers_run_shut_on_the_way_round_it_lets_go_and_draws_back_all_the_same() -> (
    None
):
    """In our practice flights 5 of 11 answers told that the thing was gone, and once it was: the
    others were thin, and stayed in a hand that nobody had opened."""
    fly, place = hanging(0.5, 60, 1, Slips)
    said = fly.ok("lay_down", z=float(place[2]))
    assert re.match(
        r"It was stopped from below with .*, the fingers ran shut on the way round, so it may have "
        r"slid out, opened to 85 mm( at \(.*?\))?, drew back 8 cm, took \d+\.\d s\. Nothing of ",
        said,
    ), said
    assert "look how it lies. " in said and not fly.arm.closed


class Slides(Hangs):
    """One whose end slides along on what it touches by most of the way that the hand goes aside."""

    def __init__(self, arm: SolvedArm, end: list[float]) -> None:
        super().__init__(arm, end)
        self.was = arm.point.copy()

    def __call__(self, point: np.ndarray) -> np.ndarray:
        held = super().__call__(point)
        self.end[:2] += np.clip(0.75 * (held - self.was)[:2], -0.004, 0.004)
        self.was = held.copy()
        return held


def test_the_hand_goes_no_farther_aside_than_the_thing_is_long() -> None:
    """Once it went 26 cm so, with something 19 cm long, whose end had slid along."""
    fly, place = hanging(0.3, 75, 1)
    end = fly.arm.wall.end.tolist()  # type: ignore[attr-defined]
    fly.arm.wall, aside = Slides(fly.arm, end), list[float]()

    async def beside() -> None:
        aside.append(float(np.linalg.norm((fly.arm.point - place)[:2])))

    fly.arm.beside = beside
    said = fly.no("lay_down", z=float(place[2]))
    assert FAR < max(aside) < FAR + 0.06
    assert "The end that touched slides along with the hand, which went 20 cm aside: look." in said


UNDER = (0.62, 0.0, 0.03), (0.06, 0.2, 0.06), 0.0
"""Something that stands under one end of what the hand holds."""


def held_over(*things: Any) -> Pilot:
    """The hand high over the table with something 24 cm long, held at its middle, as a look shows
    it there with these under it."""
    fly = Pilot(SolvedArm("joint", thing_mm=30))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.25, yaw=0)
    fly.ok("gripper", action="close")
    long = (0.5, 0.0, 0.24), (0.24, 0.03, 0.03), 0.0
    fly.arm.cameras = scene(long, *things, eyes=(FRONT, ABOVE))
    fly.ok("observe")
    return fly


def test_it_is_laid_only_onto_what_is_level_for_its_length_unless_anyway() -> None:
    """In our practice flights something long that was laid across something round slid off the
    table with it."""
    fly = held_over(UNDER)
    sent = len(fly.arm.sent)
    said = fly.no("lay_down", z=0.02)
    assert re.match(
        r"Not moved: by the looks the place under it, along its yaw, is not level: it goes from z "
        r"-?0\.00 up to 0\.06, at \(0\.(5[89]|6[0-4]), -?0\.00\)\. Turn the hand by yaw, or go to "
        r"where it is level\. With anyway true it goes there even so\.",
        said,
    ), said
    assert len(fly.arm.sent) == sent
    fly.arm.wall = floor(0.02)
    said = fly("lay_down", z=0.02, anyway=True).summary
    assert "It went anyway, though by the looks the place under it, along its yaw, is not " in said
    aside = (0.5, 0.2, 0.03), (0.06, 0.06, 0.06), 0.0
    for some in ((), (aside,)):
        fly = held_over(*some)
        fly.arm.wall = floor(0.02)
        assert "not level" not in fly("lay_down", z=0.02).summary
