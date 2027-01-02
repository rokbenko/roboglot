"""How something is turned in the hand by a look that shows it there, and the way of a hand that
turns it upright: against scenes whose shapes are known."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.movements import over, placed, space, tilts
from tests.test_robolab_held import DOWN, looked
from tests.test_robolab_measure import SHOULDER, scene, under
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed

__all__ = ["_loops_closed"]

EYES = SHOULDER, ABOVE, FRONT
LAY = (
    ((0.5, 0.0, 0.03), (0.12, 0.06, 0.06), 0.0),
    ((0.455, 0.0, 0.07), (0.03, 0.03, 0.02), 0.0),
)
"""A box that lies along x, with a smaller one on it at its one end."""
GRIP = np.array([0.53, 0.0, 0.03])
"""Where the hand has closed on it, from straight above, across it near its other end."""


def box(its: Any, turn: np.ndarray, start: np.ndarray, to: np.ndarray) -> Any:
    """One of these boxes once it is turned about `start`, which goes `to` somewhere else."""
    middle, sizes, _ = its
    long, wide, _ = turn.T
    yaw, tilt = math.atan2(long[1], long[0]), math.asin(float(np.clip(long[2], -1.0, 1.0)))
    level = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    third = np.cross(long, level)
    roll = math.atan2(float(wide @ third), float(wide @ level))
    angles = (math.degrees(a) for a in (yaw, tilt, roll))
    return tuple(to + turn @ (np.array(middle) - start)), sizes, *angles


def lifted(about: Any, degrees: float) -> tuple[Any, Any, np.ndarray]:
    """What was measured as it lay, a look after the hand has lifted it, in which it has turned by
    so much about a line of the hand's own frame, and which way it is turned there, a matrix."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.22)
    memory: Any = SimpleNamespace(measured=(), grips=(), closed=(GRIP, DOWN, 1.0), swung=None)
    placed.remember(memory, under(scene(*LAY, eyes=EYES), (0.5, 0.0, 0.06)), 0.5)
    hand = g.matrix(DOWN)
    by = g.matrix(g.turned(np.array(about, dtype=float), math.radians(degrees)))
    turn = g.matrix(fly.arm.tool[3:]) @ by @ hand.T
    now = [box(its, turn, GRIP, fly.arm.point) for its in LAY]
    return memory, looked(fly, *now, eyes=EYES).arm.last_look, turn


@pytest.mark.parametrize(
    ("about", "degrees"),
    [((0, 1, 0), 0), ((0, 1, 0), 55), ((0, 1, 0), -40), ((1, 0, 0), 30), ((0, 1, 1), 35)],
    ids=["as it lay", "one end down", "the other", "about the fingers", "about two lines"],
)
def test_how_far_it_has_turned_in_the_hand_is_told_by_a_look(about: Any, degrees: float) -> None:
    """Along its own line it may be a little off: the hand hides where it ends."""
    memory, look, turn = lifted(about, degrees)
    its = tilts.hung(memory, look)
    assert its is not None and tilts.SURE <= its.share <= 1
    at, hand = tilts._stood(look)
    line = its.line(at, hand)
    assert abs(float(line @ turn[:, 0])) > math.cos(math.radians(5)), "its own line is another"
    corners = np.array([[x, y, z] for x in (0.44, 0.56) for y in (-0.03, 0.03) for z in (0, 0.06)])
    lowest = float((at + (corners - GRIP) @ turn.T)[:, 2].min())
    assert float(its.now(at, hand)[:, 2].min()) == pytest.approx(lowest, abs=0.03)
    assert its.ground(look) == pytest.approx(0.0, abs=0.006)


def test_a_look_that_does_not_show_it_there_tells_nothing() -> None:
    memory, look, _ = lifted((0, 1, 0), 0)
    memory.measured = ()
    assert tilts.hung(memory, look) is None, "nobody has measured it"
    memory, _, _ = lifted((0, 1, 0), 0)
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.22)
    assert tilts.hung(memory, looked(fly, eyes=EYES).arm.last_look) is None, "it is not there"


CORNERS = np.array([[x, y, z] for x in (0.44, 0.56) for y in (-0.03, 0.03) for z in (0, 0.06)])


@pytest.mark.parametrize("degrees", [-30, -55])
def test_what_has_turned_is_carried_as_it_fits_a_look_that_shows_a_part_of_it(
    monkeypatch: pytest.MonkeyPatch, degrees: float
) -> None:
    """As it was measured it goes 3 cm under the hand, and as it hangs now 7 and 9."""
    memory, look, turn = lifted((0, 1, 0), degrees)
    at, hand = tilts._stood(look)
    mount, closure = g.as_pose(look.state.tool), float(look.state.gripper)
    shown = space.Space.seen([look], space.body_of(look.state.q, mount, closure, None)).points
    monkeypatch.setattr("roboglot_robolab.movements.hangs.Hangs.whole", lambda its, was: False)

    def lowest() -> float:
        its = over.Measured.of(memory)
        assert its is not None
        load = its.loads(memory, look, shown, at, hand, g.pad_gap(closure), True)[0]
        return float((load @ g.matrix(hand).T)[:, 2].min())

    its = float(((CORNERS - GRIP) @ turn.T)[:, 2].min())
    assert its < -0.06 and lowest() == pytest.approx(its, abs=0.012)
    monkeypatch.setattr(tilts, "hung", lambda *its: None)  # where not even that much is seen
    assert lowest() == pytest.approx(-0.03, abs=0.01)


def hangs(degrees: float) -> tilts.Hung:
    """That box, turned so far about the line on which the pads close."""
    own = np.array([[x, y, z] for x in (0.44, 0.56) for y in (-0.03, 0.03) for z in (0, 0.06)])
    size = placed.Size(np.array([0.5, 0.0]), 0.0, 0.12, 0.06, 0.0, 0.06, own, False, 0.0)
    by = g.matrix(g.turned([0.0, 1.0, 0.0], math.radians(degrees)))
    return tilts.Hung(placed.Held(size, GRIP, DOWN), by, np.zeros(3))


@pytest.mark.parametrize("degrees", [30, -30, 0])
def test_the_end_that_hangs_lower_is_the_foot_or_the_one_farther_from_the_hand(
    degrees: float,
) -> None:
    its, at = hangs(degrees), np.array([0.5, 0.0, 0.2])
    line = its.line(at, DOWN)
    assert line[2] == pytest.approx(math.sin(math.radians(abs(degrees))), abs=1e-6)
    if not degrees:  # the hand is 3 cm nearer to the end at the larger x
        assert line == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)


def test_the_foot_that_the_pilot_names_stays_down_though_it_hangs_higher() -> None:
    at, foot = np.array([0.5, 0.0, 0.2]), np.array([0.56, 0.0, 0.0])
    lines = [hangs(30).line(at, DOWN, foot), hangs(-30).line(at, DOWN, foot)]
    assert sorted(round(float(one[2]), 6) for one in lines) == [-0.5, 0.5]


@pytest.mark.parametrize("spin", [0.0, 60.0])
@pytest.mark.parametrize("high", [0.06, 0.3])
def test_the_hand_turns_what_hangs_upright_and_neither_comes_to_the_ground(
    high: float, spin: float
) -> None:
    its, at, ground = hangs(35), np.array([0.5, 0.0, high]), 0.01
    up = its.line(at, DOWN)
    way = its.rights(at, DOWN, up, ground)
    assert math.degrees(way.whole) == pytest.approx(55)
    where = way.pose(math.radians(spin))
    assert where(0.0)[0] == pytest.approx(at) and verbs.angle_between(where(0.0)[1], DOWN) < 1e-6
    for share in np.linspace(tilts.SOON, 1.0, 10):
        here, hand = where(float(share))
        assert float(its.now(here, hand)[:, 2].min()) > ground + 0.01
    here, hand = where(1.0)
    turned = g.matrix(hand) @ g.matrix(DOWN).T
    assert turned @ up == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    here[2] = way.stands(math.radians(spin))
    assert float(its.now(here, hand)[:, 2].min()) == pytest.approx(ground, abs=1e-6)


def test_a_hand_that_would_end_level_and_in_the_ground_does_not_clear_it() -> None:
    its, at = hangs(0), np.array([0.5, 0.0, 0.2])
    foot = np.array([0.56, 0.0, 0.0])
    # 9 cm from one end of it, and 3 cm from the other
    assert its.rights(at, DOWN, its.line(at, DOWN), 0.0).clears()
    assert not its.rights(at, DOWN, its.line(at, DOWN, foot), 0.0).clears()
