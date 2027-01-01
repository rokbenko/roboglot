"""Where the hand has to be for what it holds to stand in a place that `room` found.

A place is told by where the middle of the thing is to stand and which way its length is to run. The
hand is seldom at that middle: it has a pan by its handle and a box by one end, turned to it, and
the foot of what it holds is somewhere under the tool point. The harness has all of that, the thing
as `measure` found it and the hand as it closed on it, so no pilot has to reckon it. What hangs from
the hand is taken to go along with it as it stood."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix

BETWEEN_M, WIDE_M, SOME = 0.015, 0.09, 3
"""A hand has closed on a thing where so many of its points are between the pads as they come
together: so far from the tool point, and as far apart as the hand opens."""
THERE_M = 0.02
"""And where no camera has seen any so deep down, it has closed on the thing of a numbered grip that
is no farther from there than this. In a practice flight the hand sank in by 8 mm as it closed round
a neck, had all that was seen of it 17 mm over the pads, and nobody knew what it held."""
SQUARE_M = 0.01
"""A thing whose length and width differ by less than this stands as well a quarter turned."""
ROUND = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
"""How a thing may be turned that stands in its place whichever way it is."""
FACES = (0.0, 20.0, -20.0, 40.0, -40.0)
"""And how far off that way the hand may point, where it goes in at an open side (`Spot.faces`)."""
LEVEL = math.cos(math.radians(85.0))
"""A hand points to a side where more than this share of its way does."""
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
    high: float
    """And how high it is itself."""
    points: np.ndarray
    round_: bool
    t: float
    """The simulated time of the look that it is from."""
    up: np.ndarray | None = None
    """For what lies on its side with an open end: the level way to that, which is up once it
    stands."""
    rest: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    """What else was seen round it."""
    fine: float = 0.003
    """How far apart its points are."""

    def between(self, at: np.ndarray, turn: np.ndarray) -> bool:
        """Whether some of it was between the pads there."""
        off = np.abs((self.points - at) @ matrix(turn))
        return int((off < [BETWEEN_M, WIDE_M / 2, BETWEEN_M]).all(axis=1).sum()) >= SOME

    def over(self, point: np.ndarray) -> bool:
        """Whether a point is within its outline from above."""
        c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        x, y = point[:2] - self.middle
        along, across = abs(c * x + s * y), abs(c * y - s * x)
        return bool(along <= self.length / 2 and across <= self.width / 2)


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
    of: Size | None = None
    """What was to go there, if that was measured."""
    fits: bool = True
    """Whether that has room there. Where it has not it leans or lies on what is round the place."""
    used: bool = False
    """Whether the hand has set something down there since."""
    under: bool = False
    """Whether something hangs so low over it that the hand goes in level (`into.py`)."""
    faces: float | None = None
    """And which way the hand points there if the thing goes with any turn: in at the open side."""
    grip: int = 0
    """The number of a grip by which what was to go there gets in, if that is known."""


def remember(memory: Any, thing: Any, t: float) -> Size:
    """Keep a thing as `measure` found it, for when the hand has it."""
    foot = thing.low if thing.stands is None else thing.stands
    yaw, high = math.degrees(thing.yaw), thing.top - foot
    box = thing.middle, yaw, thing.length, thing.width, foot, high
    more = getattr(thing, "rest", None), getattr(thing, "fine", None)
    end = thing.end or thing.opens
    up = None if end is None else np.array([*end.out, 0.0])
    its = Size(*box, thing.points, thing.round_, t, up)
    if more[0] is not None and more[1]:
        its = replace(its, rest=more[0], fine=float(more[1]))
    memory.measured = (its, *memory.measured)[:MANY]
    return its


def held(memory: Any) -> Held | None:
    """What the hand holds, if that was measured before it closed on it."""
    if memory.closed is None:
        return None
    at, turn, t = memory.closed
    its = (size for size in memory.measured if size.t <= t and size.between(at, turn))
    if (size := next(its, None)) is None:
        named = [one for one in memory.grips if one.size is not None and one.size.t <= t]
        off = [float(np.linalg.norm(one.at - at)) for one in named]
        size = named[int(np.argmin(off))].size if min(off, default=1.0) < THERE_M else None
    return None if size is None else Held(size, at, turn)


def keep(
    memory: Any,
    some: Sequence[Any],
    height: float,
    given: bool,
    t: float,
    of: Size | None = None,
    fits: bool = True,
) -> list[int]:
    """Give the places that `room` found numbers, which stay theirs for all of the episode. `given`
    is whether the pilot has said which way the length is to run."""
    out = []
    for one in some:
        spot = as_spot(one, height, given, t, of, fits)
        old = next((its.number for its in memory.places if _same(its, spot)), None)
        number = 1 + max((its.number for its in memory.places), default=0) if old is None else old
        others = (its for its in memory.places if its.number != number)
        memory.places = (*others, replace(spot, number=number))
        out.append(number)
    return out


def as_spot(
    one: Any, height: float, given: bool, t: float = 0.0, of: Size | None = None, fits: bool = True
) -> Spot:
    """A place that `room` has found, as it is kept (`keep`), but with no number yet."""
    yaw = float(one.yaw) if given or one.turns is not None or not fits else None
    return replace(
        Spot(0, np.asarray(one.middle), height, yaw, t, of, fits),
        under=bool(getattr(one, "under", False)),
        faces=getattr(one, "faces", None),
        grip=next(filter(None, getattr(one, "grips", ())), 0),
    )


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
    turns, level = list(ROUND), spot.faces is not None
    if spot.faces is not None:  # a hand turned half round points the other way than its yaw says
        ahead = matrix(its.turn)[:, 0]
        points = math.degrees(math.atan2(ahead[1], ahead[0]))
        points = points if math.hypot(ahead[0], ahead[1]) > LEVEL else yaw
        turns = [spot.faces - points + by for by in FACES]
    if spot.yaw is not None and not size.round_:
        quarters = (0, 90, 180, 270) if abs(size.length - size.width) < SQUARE_M else (0, 180)
        turns, level = [spot.yaw - size.yaw + quarter for quarter in quarters], False
    out = []
    for turn in turns:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        x, y = its.at[:2] - size.middle
        beside = np.array([c * x - s * y, s * x + c * y])
        at = np.array([*(spot.middle + beside), spot.height + its.at[2] - size.foot])
        out.append((at, (v._wrapped(math.radians(yaw + turn)), pitch, roll)))
    if level:
        return out
    return sorted(out, key=lambda one: -round(math.cos(math.radians(one[1][0] - like[0])), 6))
