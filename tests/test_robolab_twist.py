"""The movement that turns a knob, a tap or a cap, through a real `Executor` over the arm of
`test_robolab_verbs.py`, with something between its fingers that turns with them and rubs."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend import kinematics
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed

__all__ = ["_loops_closed"]

STOP_NM = 0.3
"""How much harder it turns from its stop on, where the pads slip round it."""


class Turns(SolvedArm):
    """What the hand has closed on turns with it, against a joint's spring of 400 N m a radian: with
    so many newton metres, and with more from a stop on, so many degrees from where it was. Besides,
    the arm may make a moment of its own as the hand turns: one that swings, as a weight beside the
    line makes, and one that goes up and down so fast that it jumps from step to step."""

    def __init__(
        self,
        *,
        rubs: float = 0.1,
        stop: float = math.inf,
        thing_mm: float = 36,
        swings: float = 0.0,
        jumps: float = 0.0,
    ) -> None:
        super().__init__("joint", thing_mm=thing_mm)
        self.rubs, self.stop, self.turned = rubs, stop, 0.0
        self.swings, self.jumps = swings, jumps

    def _step(self, target: np.ndarray) -> None:
        was = float(self.q[6])
        super()._step(target)
        goes = float(self.q[6]) - was
        if self.grips and abs(goes) > 1e-4:
            self.turned += math.degrees(goes)  # clockwise as one looks along the fingers
            hard = self.rubs + STOP_NM * (abs(self.turned) > self.stop)
            own = self.swings * math.sin(self.q[6]) + self.jumps * math.sin(40 * self.q[6])
            share = 1.0 - (1.0 - 1.0 / (120 * self.lag)) ** 8
            self.q[6] += share * (own - math.copysign(hard, goes)) / kinematics.STIFFNESS_NM
            self.tool = kinematics.forward(self.q)


def over_it(**options: Any) -> Pilot:
    """A pilot whose open hand is round something that turns."""
    fly = Pilot(Turns(**options))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.1)
    return fly


@pytest.mark.parametrize("degrees", [90, -60, 200, -360])
def test_it_turns_so_far_and_grips_anew_where_the_wrist_runs_out(degrees: int) -> None:
    fly = over_it()
    said = fly.ok("twist", degrees=degrees)
    way = "clockwise" if degrees > 0 else "anticlockwise"
    anew = r" in [23] grips" if abs(degrees) > 180 else ""
    words = rf"The hand turned {abs(degrees)} degrees {way}{anew}, took \d+\.\d s, and it got "
    assert re.match(words + r"harder by 0\.0[0-3] N m at the most\. Tool point \(", said), said
    assert fly.arm.turned == pytest.approx(degrees, abs=4)
    assert fly.arm.closed, "it lets go only to grip anew"
    assert np.linalg.norm(fly.arm.point - [0.5, 0.0, 0.1]) < 0.005


@pytest.mark.parametrize("way", [1, -1])
@pytest.mark.parametrize("stop", [25, 100, 250])
def test_it_ends_where_what_it_turns_has_stopped(stop: int, way: int) -> None:
    fly = over_it(stop=stop)
    said = fly.no("twist", degrees=way * 400)
    words = r"Stopped, it got harder by 0\.(\d\d) N m: the hand turned (\d+) degrees (\w+)"
    found = re.match(words, said)
    assert found and 15 <= int(found[1]) <= 35, said
    assert abs(int(found[2]) - stop) <= 15 and found[3] == ("clockwise", "anticlockwise")[way < 0]
    assert abs(fly.arm.turned) < stop + 40, "it went on"


@pytest.mark.parametrize("degrees", [200, -360])
@pytest.mark.parametrize("swings", [0.5, -1.5])
def test_what_drifts_as_the_hand_turns_is_no_stop(swings: float, degrees: int) -> None:
    """In others' recordings of RoboLab's own arm that was up to 0.1 N m more in every step."""
    fly = over_it(swings=swings)
    assert fly.ok("twist", degrees=degrees).startswith(f"The hand turned {abs(degrees)} degrees")
    assert fly.arm.turned == pytest.approx(degrees, abs=5)


@pytest.mark.parametrize("stop", [40, 100, 130])
def test_a_stop_is_told_while_something_drifts(stop: int) -> None:
    fly = over_it(stop=stop, swings=0.5)
    said = fly.no("twist", degrees=170)
    found = re.match(r"Stopped, it got harder by 0\.\d\d N m: the hand turned (\d+) degrees", said)
    assert found and abs(int(found[1]) - stop) <= 15, said


def test_a_stop_where_it_grips_anew_is_told_only_if_it_felt_alike_all_round() -> None:
    fly = over_it(stop=150)
    assert re.match(
        r"Stopped, it got .* degrees clockwise in 2 grips", fly.no("twist", degrees=200)
    )
    fly = over_it(stop=150, swings=0.5)
    assert fly.ok("twist", degrees=200).startswith("The hand turned 200 degrees"), (
        "as the card says"
    )


def test_an_arm_that_jumps_hides_a_stop_and_the_answer_says_so() -> None:
    fly = over_it(jumps=0.2, stop=60)
    said = fly.ok("twist", degrees=170)
    restless = r"The arm is restless: no stop under (\d\.\d\d) N m could be told\. Tool point"
    found = re.search(restless, said)
    assert found and 0.3 <= float(found[1]) <= 1.6, said
    assert "restless" not in over_it().ok("twist", degrees=170)


def test_the_pilot_says_how_much_harder_it_may_get() -> None:
    fly = over_it(stop=60)
    assert fly.ok("twist", degrees=120, most_nm=0.6).startswith("The hand turned 120 degrees")


def test_a_short_way_is_no_proof_that_there_is_no_stop() -> None:
    fly = over_it()
    said = fly.ok("twist", degrees=10)
    assert re.match(r"The hand turned 10 degrees clockwise, took \d\.\d s: too short a way", said)
    assert fly.no("twist", degrees=2).startswith("Not moved: name 3 degrees or more.")


def test_a_hand_that_has_nothing_between_its_fingers_turns_nothing() -> None:
    fly = over_it(thing_mm=0)
    assert fly.no("twist", degrees=90).startswith("Not turned: the hand closed on nothing.")
    assert fly.arm.turned == 0

    fly = over_it()

    async def beside() -> None:
        if fly.arm.turned > 90 and not fly.arm.closed:
            fly.arm.thing_mm = 0

    fly.arm.beside = beside
    said = fly.no("twist", degrees=300)
    assert re.match(r"What it turned is gone from between the fingers after 1\d\d degrees", said)
