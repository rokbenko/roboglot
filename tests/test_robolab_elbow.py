"""The elbow out to one side (`movements/elbow.py`), before a way on which the hand presses where
the arm would have little hold to that side."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import base_for_point, pad_forward
from roboglot_robolab.movements import elbow, tip_over
from roboglot_robolab.movements.body import Body, Way, straight
from roboglot_robolab.sideways import NUMB_RAD
from tests.test_robolab_movements import AWAY, FLAT, OVER, looked, on_its_side, stands_there
from tests.test_robolab_verbs import SolvedArm, _loops_closed

__all__ = ["_loops_closed"]

DOWN = verbs.rotation_of(0, 90, 0)


def folded_at(at: np.ndarray, turn: np.ndarray = DOWN) -> np.ndarray:
    held = kinematics.inverse(base_for_point(at, turn, pad_forward(1.0)), kinematics.START_RAD)
    assert isinstance(held, kinematics.Solved), held
    return held.q


def standing(at: np.ndarray, *, weak: bool = True, joint: bool = True) -> Body:
    """The shut hand of an arm that has little hold to the side with joint 2 near 0, or not."""
    q = folded_at(at)
    arm = verbs.Arm(0.0, at, DOWN, at, DOWN, closure=1.0, closed=True, q=q, q_sent=q, weak=weak)
    ctx: Any = SimpleNamespace(transport=SimpleNamespace(step_s=kinematics.STEP_S))
    return Body(ctx, arm, arm, joint)


def behind(out: float, yaw: float) -> tuple[list[Way], list[Way]]:
    """The ways across and down behind something flat so far out whose far edge lies towards that
    yaw, and those up to its side and round that edge."""
    way = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
    turn, edge = verbs.rotation_of(yaw, 90, 0), np.array([out, 0.0, 0.0]) + 0.065 * way
    meets = edge - 0.14 * way + [0.0, 0.0, 0.045]
    low, high = meets - 0.03 * way, meets - 0.03 * way + [0.0, 0.0, 0.16]
    comes: list[Way] = [(straight(high, turn), 0.25), (straight(low, turn), 0.25)]
    return comes, [(straight(meets, turn), 0.05), (tip_over._arc(edge, way), 0.12)]


def laid(body: Body, ways: list[Way], folds: list[Any], times: float = 1.0) -> list[np.ndarray]:
    """The joints on each of these ways as `Body` lays them out one after the other."""
    begin, legs = body.arm.leaves(), []
    for i, ((lay, speed), fold) in enumerate(zip(ways, folds, strict=True)):
        leg = body._laid(*lay(begin), speed / (times if i == 0 else 1.0), begin, fold=fold)
        assert leg.joints is not None
        legs.append(leg.joints)
        begin = leg.goal.at, leg.goal.turn, leg.q
    return legs


def nearest(legs: list[np.ndarray]) -> float:
    """How near to 0 joint 2 comes from the end of the first of these ways on."""
    return float(np.abs(np.vstack((legs[0][-1:], *legs[1:]))[:, 1]).min())


@pytest.mark.parametrize("yaw", [90.0, -90.0, 45.0, 180.0])
@pytest.mark.parametrize("out", [0.42, 0.46, 0.5])
def test_the_elbow_goes_out_on_the_way_there_and_the_hand_goes_where_it_was_to_go(
    out: float, yaw: float
) -> None:
    body = standing(np.array([0.40, 0.0, 0.35]))
    comes, goes = behind(out, yaw)
    with pytest.MonkeyPatch.context() as patched:  # nor does it rest beside where it was to go
        patched.setattr(verbs, "_beside", lambda leg: 0.0)
        by_itself = laid(body, [*comes, *goes], [None] * 4)
    folded = elbow.out(body, comes, goes)
    if folded is None:
        assert nearest(by_itself) >= elbow.FIRM_RAD
        return
    assert nearest(by_itself) < elbow.FIRM_RAD
    legs = laid(body, [*comes, *goes], [*folded.ends, None, None], folded.times)
    assert nearest(legs) >= elbow.FIRM_RAD > NUMB_RAD
    for one, other in zip(by_itself, legs, strict=True):  # the same places, at the end of each
        same = kinematics.forward(one[-1]) - kinematics.forward(other[-1])
        assert np.linalg.norm(same[:3]) < 0.002
    turns = np.diff(np.vstack((body.arm.q, *legs)), axis=0) / kinematics.STEP_S
    assert (np.abs(turns) <= kinematics.SPEED_RAD_S * 1.001).all()
    assert folded.times <= 3.0


def test_in_the_middle_of_the_table_it_does_go_out() -> None:
    body = standing(np.array([0.40, 0.0, 0.35]))
    assert all(elbow.out(body, *behind(out, 90.0)) is not None for out in (0.42, 0.46))


def test_it_stays_in_where_the_arm_has_hold_anyway_or_has_no_room_beside_it() -> None:
    comes, goes = behind(0.44, 90.0)
    at = np.array([0.40, 0.0, 0.35])
    assert elbow.out(standing(at, weak=False), comes, goes) is None
    assert elbow.out(standing(at, joint=False), comes, goes) is None
    asked = []

    def meets(q: np.ndarray) -> bool:
        asked.append(q)
        return True

    assert elbow.out(standing(at), comes, goes, meets) is None and asked
    assert elbow.out(standing(np.array([0.62, 0.0, 0.35])), *behind(0.66, 90.0)) is None


def goes_round(weak: bool, monkeypatch: pytest.MonkeyPatch) -> tuple[list[float], str]:
    """How far off 0 joint 2 is while the hand goes round the far edge of a flat box."""
    plain: Callable[[SolvedArm], Any] = SolvedArm.get_state

    async def told(self: SolvedArm) -> Any:
        state = await plain(self)
        state.extras["weak"] = weak
        return state

    monkeypatch.setattr(SolvedArm, "get_state", told)
    (_, y, z), size, yaw = FLAT
    fly = looked(thing=((0.42, y, z), size, yaw))
    path = stands_there(fly, AWAY, high=0.045, after=on_its_side)
    joints = list[float]()
    wall = fly.arm.wall

    def seen(point: np.ndarray) -> np.ndarray:
        joints.append(abs(float(fly.arm.q[1])))
        return np.asarray(wall(point))

    fly.arm.wall = seen
    said = fly.ok("tip_over", **{**OVER, "x": 0.42}, yaw=90)
    touched = next(i for i, at in enumerate(path) if at[2] < 0.05)
    return joints[touched:], said


def test_tip_over_presses_with_the_elbow_out_on_an_arm_with_little_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In our practice engine the hand met a box in blows there and kicked it on."""
    as_it_folds, said = goes_round(False, monkeypatch)
    assert "it stands on its side now" in said and min(as_it_folds) < 0.1
    out, said = goes_round(True, monkeypatch)
    assert "it stands on its side now" in said and min(out) >= elbow.FIRM_RAD
