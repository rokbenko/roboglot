"""What turns the wrist of RoboLab's own arm by itself, read on joints that are springs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import pad_forward
from roboglot_robolab.wrist import MOST_NM, STEPS, Wrist

STEP_S = 1 / 15
LINE = kinematics.START_RAD + np.array([0.2, 0.1, -0.1, 0.15, 0.1, -0.2, 0.3])
LEVERS = kinematics.levers(LINE, pad_forward(1.0))
OWN = np.array([33.0, 5.0, -12.0])
"""In N m, as in the middle one of others' carries of something thin."""


class Springs:
    """An arm that is to stand at `LINE`, and what turns its joints, N m. Its drives make up the
    same share of what is left in every step."""

    def __init__(self) -> None:
        self.q, self.wrist, self.turns = LINE.copy(), Wrist(), np.zeros(7)

    def go(self, steps: int, shut: float = 1.0) -> float:
        """How far off its place the tool point is after so many, metres."""
        for _ in range(steps):
            before, sent = self.q, self.wrist.against(LINE)
            rest = sent + self.turns / kinematics.STIFFNESS_NM
            self.q = before + (1 - math.exp(-STEP_S / kinematics.LAG_S)) * (rest - before)
            self.wrist.feel(before, sent, self.q, shut, STEP_S)
        return float(np.linalg.norm(LEVERS @ (self.q - LINE)))

    def pushed(self, newtons: list[float]) -> None:
        """Something pushes on its tool point besides."""
        self.turns = self.turns + LEVERS.T @ newtons


def test_a_wrist_that_turns_by_itself_is_brought_back_and_tells_of_something_thin() -> None:
    arm = Springs()
    arm.turns[4:] = OWN
    assert arm.go(STEPS - 1) > 0.008 and arm.wrist.pinches is None
    assert arm.go(1) > 0.010 and arm.wrist.pinches is True
    assert arm.go(20) < 0.0005
    assert arm.wrist.nm == pytest.approx(OWN, abs=0.1)
    arm.pushed([0.0, 0.0, -2.0])  # and as well with a weight of 200 g
    assert arm.go(20) < 0.0035 and arm.wrist.pinches is True


def test_it_is_told_to_be_gone_after_as_many_steps_and_the_hand_comes_back_from_that() -> None:
    arm = Springs()
    arm.turns[4:] = OWN
    arm.go(30)
    arm.turns[4:] = 0.0
    arm.go(STEPS - 1)
    assert arm.wrist.pinches is True
    arm.go(1)
    assert arm.wrist.pinches is False and not arm.wrist.nm.any()
    assert arm.go(25) < 0.0005


@pytest.mark.parametrize("newtons", [[0, 0, -15], [20, 0, 0], [0, -20, 0], [6, 12, 9]])
def test_what_pushes_on_the_hand_is_no_turn_of_its_own(newtons: list[float]) -> None:
    arm = Springs()
    arm.pushed(newtons)
    off = arm.go(30)
    assert arm.wrist.pinches is False
    assert arm.wrist.against(LINE) is LINE
    assert off == pytest.approx(np.linalg.norm(LEVERS @ arm.turns) / 400, rel=0.01)


def test_what_pushes_on_it_beside_the_tool_point_is_none_either() -> None:
    """10 N on what the hand holds, 10 cm off its fingers to any side."""
    turned = kinematics.jacobian(LINE)[3:]
    for way in np.vstack((np.eye(3), -np.eye(3))):
        for beside in np.vstack((np.eye(3), -np.eye(3))):
            arm = Springs()
            arm.pushed(10 * way)
            arm.turns = arm.turns + turned.T @ np.cross(0.1 * beside, 10 * way)
            arm.go(30)
            assert not arm.wrist.pinches and not arm.wrist.nm.any()


def test_what_holds_the_hand_fast_and_askew_is_pushed_with_no_more_than_a_bound() -> None:
    """Joints that something keeps where they are look as if the wrist turned by itself."""
    wrist, held = Wrist(), LINE + np.array([0.0, 0.0, 0.0, 0.0, 0.05, 0.02, -0.03])
    for _ in range(200):
        wrist.feel(held, wrist.against(LINE), held, 1.0, STEP_S)
    assert np.linalg.norm(wrist.nm) <= MOST_NM + 1e-6


def test_it_is_read_with_fingers_that_are_wholly_shut_alone() -> None:
    arm = Springs()
    arm.turns[4:] = OWN
    arm.go(30, shut=0.9)
    assert arm.wrist.pinches is None and not arm.wrist.nm.any()
    arm.go(30)
    assert arm.wrist.pinches is True and arm.wrist.nm.any()
    arm.wrist.forget()
    assert arm.wrist.pinches is None and arm.wrist.against(LINE) is LINE
    arm.go(30)
    arm.wrist.feel(LINE, LINE, np.full(7, np.nan), 1.0, STEP_S)
    assert arm.wrist.pinches is None and not arm.wrist.nm.any()


def test_no_joint_is_sent_past_its_limit() -> None:
    wrist = Wrist()
    wrist.nm = np.array([60.0, -60.0, 60.0])
    low, high = kinematics.LIMITS_RAD.T
    for end in (low, high):
        sent = wrist.against(np.vstack((end, LINE)))
        assert (sent >= low).all() and (sent <= high).all()
    assert wrist.against(LINE)[4:] == pytest.approx(LINE[4:] - wrist.nm / 400)
