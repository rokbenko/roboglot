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
