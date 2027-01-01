"""The elbow out to one side, where the arm would have little hold to the side.

RoboLab's own arm has little hold there with joint 2 near 0 (`sideways.py`), and with the hand low
that is 40 to 47 cm from its base, in the middle of most tables. What the hand pushes on there it
meets in blows: it falls behind, catches up, and kicks what it was to lift with care. But many
postures of the arm hold the same hand, and joint 2 is near 0 only in those whose elbow is right
over the line from the base to it. So before a way on which the hand presses to a side, the arm is
folded with its elbow out by so much that joint 2 stays well off 0 on all of that way. The elbow
stays some 45 cm up then and goes 20 to 30 cm aside. The hand goes where it was to go all the same.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from roboglot_robolab.farend import kinematics
from roboglot_robolab.movements.body import Body, Way

FIRM_RAD, OUT_RAD = 0.2, 0.25
"""With joint 2 this far off 0 the arm is firm to the side: it catches up within a control step. And
so far off it is to be with its elbow out on all of the way that presses, which gives way a little.
"""
APART_RAD, THERE_RAD = 0.3, 0.05
"""How unlike each other two postures are that are both tried, in one joint at the least, and how
near to one it counts as folded so."""
MANY = 8
"""So many are tried of those that it gets to soonest."""
SLOWER = (1.0, 1.5, 2.0, 3.0)
"""So many times as slowly it goes on the first of its ways, where the elbow needs that time."""


@dataclass(frozen=True)
class Folded:
    """How the arm gets its elbow out."""

    ends: list[np.ndarray]
    """The joints that it is to come to by the end of each of the ways that lead there."""
    times: float
    """So many times as slowly the first of them is gone, for the elbow to get out on it."""


def out(
    body: Body,
    ways: Sequence[Way],
    on: Sequence[Way],
    meets: Callable[[np.ndarray], bool] = lambda q: False,
) -> Folded | None:
    """How to fold the arm on these `ways` to have hold to the side from the end of the first of
    them on, also on those that go `on` from there: the elbow goes out on that one and stays as it
    is. None where the arm has hold there anyway, as it folds by itself, and where no such posture
    is found that it gets to in time and with which it `meets` nothing."""
    if not (body.joint and body.arm.weak):
        return None
    begin, legs = body.arm.leaves(), list[np.ndarray]()
    q, now, many = np.array(begin[2]), begin, len(ways)
    for lay, speed in (*ways, *on):
        legs.append(body._rows([(lay, speed)], now))
        now = *lay(now)[0](1.0), None
    if not all(map(len, legs[:many])) or not (goes := np.vstack(legs[many:])).size:
        return None
    if _by_itself(legs, q) >= FIRM_RAD:
        return None
    some, found = np.vstack((goes[3::4], goes[-1:])), list[list[np.ndarray]]()
    held = kinematics.postures(legs[many - 1][-1])
    for one in _apart(held[np.abs(held[:, 1]) >= OUT_RAD], q):
        rest = kinematics.along(some, one, pace=4.0)
        if len(rest) < len(some) or np.abs(rest[:, 1]).min() < OUT_RAD:
            continue
        if (ends := _back(legs[:many], one)) is not None:
            found.append(ends)
    found.sort(key=lambda ends: _time(ends[0], q))
    for times in SLOWER:
        rows = body._rows(ways[:1], begin, times)
        for ends in found[:MANY]:
            comes = kinematics.along(rows, q, ends[0])
            if len(comes) < len(rows) or np.abs(comes[-1] - ends[0]).max() > THERE_RAD:
                continue
            if not any(meets(at) for at in (*comes[::4], *ends)):
                return Folded(ends, times)
    return None


def _by_itself(legs: Sequence[np.ndarray], q: np.ndarray) -> float:
    """How near to 0 joint 2 comes from the end of the first of these ways on, as the arm folds by
    itself, and be it slower than they are laid out."""
    path = kinematics.along(np.vstack(legs), q, pace=4.0)
    if len(path) < sum(map(len, legs)):
        return 0.0
    return float(np.abs(path[len(legs[0]) - 1 :, 1]).min())


def _back(legs: Sequence[np.ndarray], end: np.ndarray) -> list[np.ndarray] | None:
    """The joints at the end of each of these ways, for an arm that is to come to these with its
    elbow held as it is since the end of the first. None where it does not, or is not firm there."""
    ends = [end]
    for leg, before in zip(legs[:0:-1], legs[-2::-1], strict=True):
        back = np.vstack((leg[-2::-1], before[-1:]))
        path = kinematics.along(back, ends[0], drift=0.0)
        if len(path) < len(back) or np.abs(path[:, 1]).min() < FIRM_RAD:
            return None
        ends.insert(0, path[-1])
    return ends


def _time(to: np.ndarray, q: np.ndarray) -> float:
    """How long the joints need for that, seconds."""
    return float((np.abs(to - q) / kinematics.SPEED_RAD_S).max())


def _apart(held: np.ndarray, q: np.ndarray) -> list[np.ndarray]:
    """Of these postures some that are unlike each other, those first that the arm gets to first."""
    some = list[np.ndarray]()
    for one in held[np.argsort((np.abs(held - q) / kinematics.SPEED_RAD_S).max(axis=1))]:
        if all(np.abs(one - other).max() >= APART_RAD for other in some):
            some.append(one)
    return some
