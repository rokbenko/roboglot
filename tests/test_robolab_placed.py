"""Where the hand has to be for what it holds to stand in a place: on boxes that go along with the
hand, held off their middle, turned to it and by a hand that leans."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import placed
from tests.test_robolab_grips import box, memory
from tests.test_robolab_verbs import Pilot, _loops_closed, pixel

__all__ = ["_loops_closed"]

SIZE = (0.16, 0.06, 0.09)
BOX = SimpleNamespace(
    middle=np.array([0.5, -0.1]), yaw=math.radians(25.0), length=0.16, width=0.06, round_=False
)
"""A box that stands 2 cm over the table, as `measure` has it."""
BOX.low, BOX.stands, BOX.top = 0.02, 0.02, 0.11
BOX.end = BOX.opens = None
BOX.points = box([0.5, -0.1, 0.02], SIZE, 25.0)
DOWN = (25.0, 90.0, 0.0)


def memory_of(*things: Any, closed: Any = None) -> Any:
    out = SimpleNamespace(measured=(), places=(), grips=(), closed=closed)
    for t, thing in enumerate(things):
        placed.remember(out, thing, float(t))
    return out


def held(at: Any, angles: v.Angles, *things: Any) -> placed.Held | None:
    closed = np.asarray(at, dtype=float), v.rotation_of(*angles), 10.0
    return placed.held(memory_of(*things or (BOX,), closed=closed))


def moved(its: placed.Held, at: np.ndarray, angles: v.Angles, points: np.ndarray) -> np.ndarray:
    """Points of the thing once the hand is there and turned so."""
    hangs = (points - its.at) @ matrix(its.turn)
    return np.asarray(at + hangs @ matrix(v.rotation_of(*angles)).T)


@pytest.mark.parametrize("yaw", [0.0, 25.0, -80.0, 150.0])
@pytest.mark.parametrize(
    "off, angles",
    [(0.0, DOWN), (0.05, DOWN), (-0.04, (-155.0, 90.0, 0.0)), (0.03, (25.0, 65.0, 0.0))],
)
def test_the_thing_ends_in_the_middle_of_its_place_and_along_it(
    off: float, angles: v.Angles, yaw: float
) -> None:
    along = np.array([math.cos(BOX.yaw), math.sin(BOX.yaw)])
    its = held([*(BOX.middle + off * along), 0.08], angles)
    assert its is not None
    spot = placed.Spot(1, np.array([0.4, 0.2]), 0.013, yaw, 0.0)
    goals = placed.goals(its, spot, angles)
    assert len(goals) == 2
    for at, turned in goals:
        assert turned[1:] == pytest.approx(angles[1:])
        there = moved(its, at, turned, BOX.points)
        assert there[:, 2].min() == pytest.approx(0.013, abs=1e-6)
        a = math.radians(yaw)
        way = np.array([math.cos(a), math.sin(a)])
        across = np.array([-way[1], way[0]])
        for size, axis in ((0.16, way), (0.06, across)):
            ends = (there[:, :2] - spot.middle) @ axis
            assert [ends.min(), ends.max()] == pytest.approx([-size / 2, size / 2], abs=0.002)


def test_the_way_round_for_which_the_hand_turns_least_comes_first() -> None:
    its = held([*BOX.middle, 0.08], DOWN)
    assert its is not None
    spot = placed.Spot(1, np.array([0.4, 0.2]), 0.0, 190.0, 0.0)
    yaws = [round(angles[0]) for _, angles in placed.goals(its, spot, DOWN)]
    assert yaws == [10, -170]
    # and as the hand is turned now, wherever it has been since it closed
    yaws = [round(angles[0]) for _, angles in placed.goals(its, spot, (-150.0, 90.0, 0.0))]
    assert yaws == [-170, 10]


def test_where_it_goes_any_way_the_hand_first_stays_as_it_is_turned() -> None:
    its = held([*BOX.middle, 0.08], DOWN)
    assert its is not None
    spot = placed.Spot(1, np.array([0.4, 0.2]), 0.0, None, 0.0)
    yaws = [round(angles[0]) for _, angles in placed.goals(its, spot, DOWN)]
    assert yaws[0] == 25 and len(yaws) == 8 and set(yaws[1:3]) == {70, -20}
    can = SimpleNamespace(**vars(BOX) | {"round_": True})
    its = held([*BOX.middle, 0.08], DOWN, can)
    assert its is not None
    fixed = placed.Spot(1, np.array([0.4, 0.2]), 0.0, 90.0, 0.0)
    assert round(placed.goals(its, fixed, DOWN)[0][1][0]) == 25


def test_what_is_as_wide_as_long_stands_a_quarter_turned_too() -> None:
    cube = SimpleNamespace(**vars(BOX) | {"length": 0.062})
    its = held([*BOX.middle, 0.08], DOWN, cube)
    assert its is not None
    spot = placed.Spot(1, np.array([0.4, 0.2]), 0.0, 110.0, 0.0)
    assert round(placed.goals(its, spot, DOWN)[0][1][0]) == 20


def test_only_what_was_between_the_pads_is_held() -> None:
    apple = SimpleNamespace(**vars(BOX))
    apple.points = box([0.5, -0.1, 0.05], (0.05, 0.05, 0.05))
    bowl = SimpleNamespace(**vars(BOX) | {"length": 0.3, "width": 0.3})
    bowl.points = box([0.5, -0.1, 0.0], (0.3, 0.3, 0.02))
    # the bowl was measured last and lies all round the grip, but the pads are on the other
    its = held([0.5, -0.1, 0.08], DOWN, apple, bowl)
    assert its is not None and its.size.points is apple.points
    assert held([0.5, -0.1, 0.08], DOWN, bowl) is None
    assert held([0.7, 0.1, 0.08], DOWN) is None
    assert placed.held(memory_of(BOX)) is None
    # and what was measured after the hand had closed is something else
    late = memory_of(BOX, closed=(np.array([0.5, -0.1, 0.08]), v.rotation_of(*DOWN), -1.0))
    assert placed.held(late) is None


def test_what_a_numbered_grip_is_on_is_held_where_no_camera_saw_it_so_deep_down() -> None:
    """Of what is round and closed on deep down they show the top alone, and that is over the
    pads."""
    deep = np.array([0.5, -0.1, 0.05])
    top = SimpleNamespace(**vars(BOX))
    top.points = BOX.points[BOX.points[:, 2] > 0.09]
    its = memory_of(top, closed=(deep, v.rotation_of(*DOWN), 10.0))
    assert placed.held(its) is None
    for off, holds in ((0.008, True), (0.03, False)):
        at, size = deep + np.array([0.0, 0.0, off]), its.measured[0]
        its.grips = SimpleNamespace(at=at, size=None), SimpleNamespace(at=at, size=size)
        assert (placed.held(its) is not None) == holds
    its.grips = (SimpleNamespace(at=deep, size=replace(its.measured[0], t=11.0)),)
    assert placed.held(its) is None, "that was measured after the hand had closed"


def test_a_place_keeps_its_number_and_others_go_on_from_there() -> None:
    of = memory_of()
    one, two = (
        SimpleNamespace(middle=np.array([x, 0.1]), yaw=30, turns=(30, 60)) for x in (0.4, 0.5)
    )
    assert placed.find(of, 1) == "there is no place 1: `room` names them"
    assert placed.keep(of, [one, two], 0.0, False, 1.0) == [1, 2]
    assert placed.keep(of, [two], 0.001, False, 2.0) == [2]
    assert placed.keep(of, [two], 0.05, False, 3.0) == [3]  # on top of something
    two.yaw = 90
    assert placed.keep(of, [two], 0.05, True, 4.0) == [4]
    spot = placed.find(of, 2)
    assert isinstance(spot, placed.Spot) and spot.t == 2.0 and spot.yaw == 30
    assert placed.find(of, 9) == "there is no place 9: `room` names them, the last was 4"
    two.turns = None
    assert placed.keep(of, [two], 0.05, False, 5.0) == [5]
    spot = placed.find(of, 5)
    assert isinstance(spot, placed.Spot) and spot.yaw is None


# ── in flight ────────────────────────────────────────────────────────────────────────────────


def ask(fly: Pilot, point: Any = (0.45, 0.02, 0.0), **given: Any) -> list[int]:
    u, w = pixel(fly.arm.cameras["top"], point)
    said = fly.ok("room", camera="top", u=u, v=w, length_cm=6, width_cm=4, **given)
    return [int(one) for one in re.findall(r"^Place (\d+): x ", said, re.M)]


def test_the_places_that_a_pilot_is_told_are_found_by_their_numbers() -> None:
    fly = Pilot()
    fly.ok("observe")
    first = ask(fly)
    assert first == list(range(1, len(first) + 1)) and ask(fly) == first
    assert min(ask(fly, yaw=30)) > first[-1]
    spot = placed.find(memory(fly), first[-1] + 1)
    assert isinstance(spot, placed.Spot) and spot.yaw == 30
    assert spot.middle == pytest.approx([0.45, 0.02], abs=0.05)


def test_what_was_measured_is_held_from_when_the_hand_closes_on_it_until_it_opens() -> None:
    fly = Pilot()
    fly.arm.thing_mm = 40.0
    fly.ok("observe")
    u, w = pixel(fly.arm.cameras["top"], (0.5, 0.1, 0.05))
    fly.ok("measure", camera="top", u=u, v=w)
    assert placed.held(memory(fly)) is None
    fly.ok("move_tool", x=0.5, y=0.1, z=0.03)
    fly.ok("gripper", action="close")
    its = placed.held(memory(fly))
    assert its is not None and its.at == pytest.approx([0.5, 0.1, 0.03], abs=0.003)
    assert its.size.middle == pytest.approx([0.5, 0.1], abs=0.01)
    fly.ok("observe")  # a look with it in the hand changes nothing
    assert placed.held(memory(fly)) is not None
    fly.ok("gripper", action="open")
    assert placed.held(memory(fly)) is None
