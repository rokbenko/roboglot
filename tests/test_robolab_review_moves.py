"""What one review of the movements found, each fault as the flight that shows it: through a real
`Executor` over the arm of `test_robolab_verbs.py`, as in the tests of each movement."""

from __future__ import annotations

import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.movements import hop
from tests.test_robolab_hop import round_it
from tests.test_robolab_verbs import _loops_closed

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
