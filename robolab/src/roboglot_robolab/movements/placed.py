"""Where the hand has to be for what it holds to stand in a place that `room` found.

A place is told by where the middle of the thing is to stand and which way its length is to run. The
hand is seldom at that middle: it has a pan by its handle and a box by one end, turned to it, and
the foot of what it holds is somewhere under the tool point. The harness has all of that, the thing
as `measure` found it and the hand as it closed on it, so no pilot has to reckon it. What hangs from
the hand is taken to go along with it as it stood."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix

BETWEEN_M, WIDE_M, SOME = 0.015, 0.09, 3
"""A hand has closed on a thing where so many of its points are between the pads as they come
together: so far from the tool point, and as far apart as the hand opens."""
SQUARE_M = 0.01
"""A thing whose length and width differ by less than this stands as well a quarter turned."""
ROUND = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
"""How a thing may be turned that stands in its place whichever way it is."""
SAME_M, SAME_DEG = 0.004, 2.0
"""Places no farther apart than this, and turned no farther than so, are the same one."""
MANY = 24
"""So many things are remembered as they were measured, the newest first."""


@dataclass(frozen=True)
class Size:
    """A thing as it stood when it was measured: its box from above, and on what it stood."""

    middle: np.ndarray
    yaw: float
    """Which way its length runs, degrees."""
    length: float
    width: float
    foot: float
    """How high that is on which it stood."""
    points: np.ndarray
    round_: bool
    t: float
    """The simulated time of the look that it is from."""

    def between(self, at: np.ndarray, turn: np.ndarray) -> bool:
        """Whether some of it was between the pads there."""
        off = np.abs((self.points - at) @ matrix(turn))
        return int((off < [BETWEEN_M, WIDE_M / 2, BETWEEN_M]).all(axis=1).sum()) >= SOME


@dataclass(frozen=True)
class Held:
    """What the hand has closed on, and where the hand was as it did."""

    size: Size
    at: np.ndarray
    turn: np.ndarray


@dataclass(frozen=True)
class Spot:
    """A free place, as the pilot is told it."""

    number: int
    middle: np.ndarray
    height: float
    """How high the surface is there."""
    yaw: float | None
    """Which way the length of a thing runs that is to stand there, degrees, or None where it goes
    whichever way it is turned."""
    t: float


def remember(memory: Any, thing: Any, t: float) -> None:
    """Keep a thing as `measure` found it, for when the hand has it."""
    foot = thing.low if thing.stands is None else thing.stands
    yaw = math.degrees(thing.yaw)
    its = Size(thing.middle, yaw, thing.length, thing.width, foot, thing.points, thing.round_, t)
    memory.measured = (its, *memory.measured)[:MANY]


def held(memory: Any) -> Held | None:
    """What the hand holds, if that was measured before it closed on it."""
    if memory.closed is None:
        return None
    at, turn, t = memory.closed
    its = (size for size in memory.measured if size.t <= t and size.between(at, turn))
    size = next(its, None)
    return None if size is None else Held(size, at, turn)


def keep(memory: Any, some: Sequence[Any], height: float, given: bool, t: float) -> list[int]:
    """Give the places that `room` found numbers, which stay theirs for all of the episode. `given`
    is whether the pilot has said which way the length is to run."""
    out = []
    for one in some:
        yaw = float(one.yaw) if given or one.turns is not None else None
        spot = Spot(0, np.asarray(one.middle), height, yaw, t)
        old = next((its.number for its in memory.places if _same(its, spot)), None)
        number = 1 + max((its.number for its in memory.places), default=0) if old is None else old
        others = (its for its in memory.places if its.number != number)
        memory.places = (*others, replace(spot, number=number))
        out.append(number)
    return out


def _same(one: Spot, other: Spot) -> bool:
    if (one.yaw is None) != (other.yaw is None):
        return False
    turned = 0.0 if one.yaw is None or other.yaw is None else one.yaw - other.yaw
    near = float(np.hypot(*(one.middle - other.middle))) < SAME_M
    level = abs(one.height - other.height) < SAME_M
    return near and level and abs((turned + 180) % 360 - 180) < SAME_DEG


def find(memory: Any, number: int) -> Spot | str:
    """The place of this number, or what to say where there is none."""
    one = next((one for one in memory.places if one.number == number), None)
    if one is not None:
        return one
    last = max((one.number for one in memory.places), default=0)
    return f"there is no place {number}: `room` names them" + f", the last was {last}" * bool(last)


def goals(its: Held, spot: Spot, like: v.Angles) -> list[tuple[np.ndarray, v.Angles]]:
    """Where the tool point has to be, and how the hand is turned, for the thing to stand in the
    middle of a place and along it: once for each way round that it goes there, and first that for
    which the hand turns least from how it is turned now (`like`)."""
    size, (yaw, pitch, roll) = its.size, v.angles_of(its.turn, like)
    turns = list(ROUND)
    if spot.yaw is not None and not size.round_:
        quarters = (0, 90, 180, 270) if abs(size.length - size.width) < SQUARE_M else (0, 180)
        turns = [spot.yaw - size.yaw + quarter for quarter in quarters]
    out = []
    for turn in turns:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        x, y = its.at[:2] - size.middle
        beside = np.array([c * x - s * y, s * x + c * y])
        at = np.array([*(spot.middle + beside), spot.height + its.at[2] - size.foot])
        out.append((at, (v._wrapped(math.radians(yaw + turn)), pitch, roll)))
    return sorted(out, key=lambda one: -round(math.cos(math.radians(one[1][0] - like[0])), 6))
