"""How much of the episode's time a movement takes: fast where nothing is in its way, slow where
something may be, and no wait longer than what it waits for."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from tests.test_robolab_movements import above, tipping
from tests.test_robolab_under import STAND, over_there
from tests.test_robolab_verbs import STEP, Pilot, SolvedArm, _loops_closed, holding

__all__ = ["_loops_closed"]


def points(fly: Pilot) -> list[np.ndarray]:
    """Where the tool point is now and after each step from here on."""
    seen, goes = [fly.arm.point], fly.arm._step

    def step(target: np.ndarray) -> None:
        goes(target)
        seen.append(fly.arm.point)

    fly.arm._step = step
    return seen


def fastest(seen: list[np.ndarray], low: float = -math.inf, high: float = math.inf) -> float:
    """The most it went in a step that began between those heights, metres a second."""
    strides = np.linalg.norm(np.diff(seen, axis=0), axis=1) / STEP
    return max(float(went) for at, went in zip(seen, strides, strict=False) if low <= at[2] <= high)


def way_up(seen: list[np.ndarray]) -> np.ndarray:
    """The heights from the lowest before the highest until that."""
    heights = np.array(seen)[:, 2]
    low = int(np.argmin(heights[: len(heights) // 2]))
    return heights[low : low + int(np.argmax(heights[low:])) + 1]


# ── the gripper ──────────────────────────────────────────────────────────────────────────────


def test_a_grip_is_over_two_steps_after_the_fingers_stopped() -> None:
    """It was four. In 177 closings of our flights on RoboLab's own simulator the fingers went on
    after two in 2, both on nothing."""
    fly = Pilot(SolvedArm("joint", thing_mm=36, shuts=0.14))
    began = fly.arm.steps
    fly.ok("gripper", action="close")
    assert fly.arm.steps - began == math.ceil(fly.arm.closure / 0.14) + 2


def test_a_hand_that_is_open_is_waited_for_no_longer() -> None:
    """It stood for four steps more, in each opening. One goes to see whether anything hangs."""
    fly = Pilot(SolvedArm("joint", thing_mm=36, shuts=0.14))
    fly.ok("gripper", action="close")
    began, closure = fly.arm.steps, fly.arm.closure
    assert "Opened to 85 mm" in fly.ok("gripper", action="open")
    assert fly.arm.steps - began <= math.ceil(closure / 0.14) + 1


# ── take ─────────────────────────────────────────────────────────────────────────────────────


def test_the_open_hand_goes_in_at_a_fifth_of_a_metre_a_second_and_slower_where_asked() -> None:
    for asked, speed in (({}, 0.2), ({"speed": 0.1}, 0.1)):
        fly = above(kilos=0.3, thing_mm=36, stands=True)
        fly.ok("move_tool", z=0.24)
        seen = points(fly)
        fly.ok("take", z=0.04, **asked)
        assert fastest(seen, 0.05) == pytest.approx(speed, rel=0.1)


def test_what_is_light_is_weighed_on_its_way_up_without_a_stop() -> None:
    """It stood still 1.5 cm up to be weighed, half a second in each take."""
    fly = above(kilos=0.4, thing_mm=36, stands=True)
    seen = points(fly)
    assert "lifted 3 cm, carries about 0.4 kg" in fly.ok("take", z=0.04)
    up = way_up(seen)
    assert min(b - a for a, b in pairwise(up) if 0.045 < a < 0.07) > 0.003


def test_what_is_heavy_is_set_back_before_it_is_all_the_way_up_and_so_again() -> None:
    """The second time the hand is closed on it already, and weighs it as if for the first."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("move_tool", z=0.05)
    for _ in range(2):
        seen = points(fly)
        said = fly.ok("take", z=0.04)
        assert "not lifted: it weighs about 0.9 kg" in said and "at first" not in said, said
        assert 0.05 < max(at[2] for at in seen[5:]) < 0.065
        assert fly.arm.grips and fly.arm.point[2] == pytest.approx(0.04, abs=0.004)


@pytest.mark.parametrize(("kilos", "speed"), [(0.1, 0.2), (0.4, 0.1)])
def test_only_what_is_very_light_goes_on_up_faster(kilos: float, speed: float) -> None:
    fly = tipping(kilos=kilos)
    seen = points(fly)
    assert "as an end of it still stood" in fly.ok("take", z=0.04)
    closed = int(np.argmin(np.array(seen)[:, 2]))
    assert fastest(seen[closed:], 0.1, 0.2) == pytest.approx(speed, rel=0.15)


# ── set_down and carry ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("things", "stands", "asked"),
    [((), 0.02, {"down_cm": 30}), ((STAND,), 0.12, {"down_cm": 30}), ((STAND,), 0.12, {"z": 0.02})],
)
def test_by_the_looks_it_goes_down_fast_until_2_cm_over_what_is_there(
    things: tuple[Any, ...], stands: float, asked: dict[str, float]
) -> None:
    """It went all of that at 5 cm/s wherever nobody had named the height. And where that is lower
    than what is there, it came down on it at 0.2 m/s."""
    fly = over_there(*things, stopped=stands)
    seen = points(fly)
    assert fly("set_down", **asked).ok == ("z" not in asked)
    met = int(np.argmin(np.array(seen)[:, 2]))
    assert fastest(seen[:met], stands + 0.06) == pytest.approx(0.2, rel=0.1)
    assert fastest(seen[:met], high=stands + 0.012) < 0.06


@pytest.mark.parametrize(
    ("kilos", "asked", "speed"),
    [(0.3, {}, 0.3), (0.9, {}, 0.2), (0.3, {"speed": 0.15}, 0.15), (0.9, {"speed": 0.3}, 0.3)],
)
def test_what_is_known_to_be_light_is_carried_faster_unless_a_speed_is_named(
    kilos: float, asked: dict[str, float], speed: float
) -> None:
    fly = above(kilos=kilos, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=0)
    fly.ok("carry", z=0.25, lean=0)
    seen = points(fly)
    fly.ok("carry", y=0.25, lean=0, **asked)
    assert fastest(seen) == pytest.approx(speed, rel=0.1)


def test_what_nobody_has_weighed_is_carried_as_if_it_were_heavy() -> None:
    fly = holding(0.3)
    seen = points(fly)
    fly.ok("carry", y=0.2, z=0.25, lean=0)
    assert fastest(seen) == pytest.approx(0.2, rel=0.1)
