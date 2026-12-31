"""Where what the hand holds comes to stand if it goes straight down from here, by the looks.

A touch from below says that something is there, and not what. In a test on RoboLab's own simulator
four things were let go of at one where nobody had said how high their place is. Three of them stood
on an end or on a part of them: one turned by 52 degrees and lay 14 cm from there, and two fell from
the table. What is under the middle of a thing the looks mostly show, and once it stands the hand is
as high over its foot as it was where it closed on it. Of 19 things that were let go of in that test
with the hand 1 cm under to 3 cm over that height 18 stayed within 3 cm of there. Of 4 with the hand
5 to 26 cm over it none did."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import bring, placed
from roboglot_robolab.movements.body import Body
from roboglot_robolab.movements.hangs import FEW, Hangs
from roboglot_robolab.movements.over import _level, loaded

ROUND_M, SOME = 0.025, 5
"""How far round a point the ground under it is looked for, and how many points at the least show
it."""
FOOT_M, ENDS_M = 0.015, 0.03
"""So much higher than where its foot has to be, what is there may still bear it. And an end is what
hangs so much lower than its foot, and stands where that is no farther from the ground."""
AS_IT_WAS = math.cos(math.radians(15.0))
"""A hand that is tilted by no more than so since it closed has the thing as it stood."""


@dataclass(frozen=True)
class Under:
    """What is under what the hand holds."""

    points: np.ndarray
    """All else that the looks show, (n, 3)."""
    middle: np.ndarray
    """Where the middle of the thing is, along x and y."""
    foot: float
    """How far the tool point is over the ground once it stands."""
    end: np.ndarray | None
    """From the tool point to its lowest point as it hangs now, or None where nobody knows."""
    places: tuple[placed.Spot, ...]
    """The numbered places in which it has room."""

    @classmethod
    def of(cls, body: Body) -> Under | None:
        """As the hand is, or as it will be levelled. None where nobody knows how the thing sits in
        it, or what of all that the looks show is the thing."""
        memory, (at, turn, _) = v._memory(body.ctx), body.arm.leaves()
        turn = turn if (level := body.level()) is None else level[0]
        if (its := bring.held(body)) is None or (load := loaded(body)) is None:
            return None
        size, now = its.size, matrix(turn)
        as_it_was = float(now[2] @ matrix(its.turn)[2]) >= AS_IT_WAS
        off = now @ ((np.array([*size.middle, size.foot]) - its.at) @ matrix(its.turn))
        places = tuple(one for one in memory.places if one.fits and not one.used)
        if memory.touched:  # no look since the hand closed on it
            known = load.points, (at + off)[:2], -float(off[2]), off, places
            return cls(*known) if as_it_was else None
        own = load.at[load.hand :]
        hangs = Hangs(at + own @ now.T, load.points, at, turn)
        if len(own) < FEW or not hangs.whole((size.length, size.width, size.high)):
            known = load.points, (at + off)[:2], -float(off[2]), None, places
            return cls(*known) if as_it_was else None
        foot = -float(off[2]) if as_it_was else -float(hangs.low[2])
        return cls(load.points, hangs.points[:, :2].mean(axis=0), foot, hangs.low, places)

    def stands(self, z: float) -> float | None:
        """How high the hand is once the thing stands on what is under its middle, of all that is
        lower than its foot with the hand at this height: in a numbered place, if one is there, and
        else on what the looks show. None where they show nothing."""
        for one in self.places:  # it may lie on two things that stand apart, or be hidden by now
            beside = float(np.linalg.norm(np.asarray(one.middle)[:2] - self.middle))
            if beside < bring.BESIDE_M and one.height < z - self.foot + FOOT_M:
                return one.height + self.foot
        ground = self._ground(self.middle, z - self.foot)
        return None if ground is None else ground + self.foot

    def touches(self, at: np.ndarray) -> float | None:
        """How high the hand is, down from there, once anything of the thing stands on what is under
        it."""
        some = [self.stands(float(at[2]))]
        if self.end is not None:
            low = at + self.end
            ground = self._ground(low[:2], float(low[2]))
            some.append(None if ground is None else ground - float(self.end[2]))
        return max((one for one in some if one is not None), default=None)

    def on_end(self, at: np.ndarray) -> bool:
        """Whether it stands on an end that hangs down, with the hand there."""
        if self.end is None or -float(self.end[2]) - self.foot < ENDS_M:
            return False
        low = at + self.end
        ground = self._ground(low[:2], float(low[2]))
        return ground is not None and float(low[2]) - ground < ENDS_M

    def _ground(self, xy: np.ndarray, foot: float) -> float | None:
        near = np.linalg.norm(self.points[:, :2] - xy, axis=1) < ROUND_M
        under = self.points[near & (self.points[:, 2] < foot + FOOT_M), 2]
        return _level(under) if len(under) >= SOME else None
