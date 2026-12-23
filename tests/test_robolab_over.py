"""What `over.py` says of a grip whose fingers have room and the hand that follows them has not, in
scenes whose things are known."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.wirecodec import State
from roboglot_robolab.movements import over, space
from roboglot_robolab.transport import Seen
from tests.test_robolab_measure import Box, scene

FRONT, ABOVE = ((-0.1, 0.35, 0.3), (0.6, 0.0, 0.08)), ((0.1, 0.5, 1.0), (0.55, 0.0, 0.1))
"""One camera that sees under a roof from the front, and one that sees over what is tall."""
LOW: Box = (0.6, 0.0, 0.03), (0.05, 0.05, 0.06), 0.0
"""A small box on the table, and how a hand takes it from above."""
GRIP = over.Grip(np.array([0.6, 0.0, 0.04]), (0.0, 90.0, 0.0))


def look(*things: Any, eyes: Sequence[Any] = (FRONT, ABOVE)) -> Seen:
    """What the cameras see with the arm out of the way."""
    tool = g.base_for_point(np.array([0.36, 0.0, 0.6]), g.DOWN, g.pad_forward(0.0))
    q = kinematics.inverse(tool, kinematics.START_RAD)
    assert isinstance(q, kinematics.Solved)
    return Seen(State(0.0, 0, np.array(tool), q.q, 0.0), scene(*things, eyes=eyes))


def room(grip: over.Grip, *boxes: Box) -> float:
    """How far the skin of the hand is from these boxes, whose sides run along x and y."""
    turn = g.matrix(verbs.rotation_of(*grip.angles))
    hand = space.Hand.of(0.0)
    at = hand.stands(grip.at[None], turn[None])[0]
    gaps = []
    for middle, size, _ in boxes:
        beyond = np.maximum(np.abs(at - np.array(middle)) - np.array(size) / 2, 0.0)
        gaps.append(float((np.linalg.norm(beyond, axis=1) - hand.radii).min()))
    return min(gaps)


def named(text: str) -> over.Grip:
    """The grip that a sentence names."""
    found = re.search(
        r"with it at (?:pitch (\d+), )?yaw (-?\d+) and the tool point at \((.*?)\)", text
    )
    assert found is not None, text
    at = np.array([float(x) for x in found[3].split(",")])
    return over.Grip(at, (float(found[2]), float(found[1] or 90), 0.0))


def test_where_all_of_the_hand_has_room_nothing_is_added() -> None:
    assert over.said([look(LOW)], [GRIP], 0.0) == []


def test_under_a_roof_it_says_what_is_over_it_and_names_a_lean_that_goes() -> None:
    roof: Box = (0.65, 0.0, 0.26), (0.24, 0.4, 0.02), 0.0
    first, other = over.said([look(LOW, roof)], [GRIP], 0.0)
    assert re.match(r"But at yaw 0 the [a-z ]+ would stand in what is ", first), first
    assert first.endswith("goes up to z 0.270."), first
    table: Box = (0.5, 0.0, -0.05), (2.0, 2.0, 0.1), 0.0
    goes = named(other)
    assert goes.angles[1] <= 60 and room(goes, roof, table) > -0.005
    # from the front, where it is open, and the pads close on the same two sides of it
    assert abs(goes.angles[0]) < 1 and goes.at[:2] == pytest.approx(GRIP.at[:2], abs=0.001)


def test_beside_something_tall_it_says_how_near_that_is_and_leans_away_from_it() -> None:
    tall: Box = (0.6, 0.11, 0.2), (0.3, 0.1, 0.4), 0.0  # 6 cm to the left of the middle
    across = over.Grip(GRIP.at, (90.0, 90.0, 0.0))  # with the pads before it and behind it
    first, second, other = over.said([look(LOW, tall)], [GRIP, across], 0.0)
    assert re.match(r"But at yaw 0 the .* is [67] cm to its left and goes up to z 0\.4", first), (
        first
    )
    assert re.match(r"But at yaw 90 the .* is [67] cm ahead and goes up to z 0\.4", second), second
    assert room(named(other), tall) > -0.005


def test_where_no_lean_goes_either_it_says_so() -> None:
    walls = [((0.6, y, 0.2), (0.4, 0.1, 0.4), 0.0) for y in (-0.11, 0.11)]
    walls += [((x, 0.0, 0.2), (0.1, 0.3, 0.4), 0.0) for x in (0.49, 0.71)]
    eyes = (((0.55, 0.05, 1.0), (0.6, 0.0, 0.0)), ABOVE)
    *_, last = over.said([look(LOW, *walls, eyes=eyes)], [GRIP], 0.0)
    assert last == "Nor has it room when it leans to one side or the other over the same grip."
