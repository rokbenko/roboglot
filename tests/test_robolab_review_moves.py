"""What one review of the movements found, each fault as the flight that shows it: through a real
`Executor` over the arm of `test_robolab_verbs.py`, as in the tests of each movement."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.movements import hop
from tests.test_robolab_hop import round_it
from tests.test_robolab_movements import Edge, above
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, floor

__all__ = ["_loops_closed"]


def test_a_hop_that_does_not_set_out_lets_go_of_nothing_it_was_given_in_the_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`take` leaves what it took hanging in the hand, and `hop` goes on from there as well. Where
    the looks show something on its way it says `Not moved`, and had opened the hand up there."""
    fly = round_it(kilos=0.5, slides=0.0)
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=0.12)
    at = fly.arm.point.copy()
    monkeypatch.setattr(hop, "in_the_way", lambda *_, **__: "something stands there.")
    said = fly.no("hop", y=-0.15, each_cm=30)
    assert said.startswith("Not moved: something stands there."), said
    assert fly.arm.closed and fly.arm.grips, "it was let go of in the air"
    assert fly.arm.point == pytest.approx(at, abs=0.003)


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


def test_a_hand_that_something_keeps_from_levelling_does_not_let_go_up_there() -> None:
    """Without `z` nobody says where the thing will stand, so a hand that leans is levelled where it
    is, 20 cm over the table here. Its palm swings back meanwhile and meets what stands beside it.
    That it got no further there was read as `stopped from below`, and it opened."""
    fly = Pilot(Beside("joint", kilos=0.9, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.1, z=0.25)
    fly.arm.wall = floor(0.05)
    back = (fly.arm.point - fly.arm.palm) * [1.0, 1.0, 0.0] / 0.05
    fly.arm.shelf = back, float(fly.arm.palm @ back) + 0.005
    said = fly.no("set_down")
    assert fly.arm.closed and fly.arm.grips, f"let go of in the air: {said}"
    assert said.startswith("Not let go: something kept the hand from levelling"), said
    fly.arm.shelf = None
    said = fly.ok("set_down", down_cm=30)
    assert "It was stopped from below" in said and abs(fly.arm.tool[3:] @ g.DOWN) > 0.999, said


def test_what_stands_already_is_let_go_of_though_it_keeps_the_hand_from_levelling() -> None:
    """Held near its top a thing stands higher in a level hand than in one that leans, so the table
    stops the hand there. That pushes up on it, and what stands beside it does not."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.3)
    fly.arm.wall = Edge(fly.arm, 0.12, slides=True)
    fly.ok("move_tool", z=0.213)
    assert fly.ok("set_down").startswith("It was stopped from below with the tool point at (")
