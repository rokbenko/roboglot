"""To which side a place is open that something hangs over, and how a thing is to be held for that.

A hand that has a thing from above has the arm over it, by 33 cm. In a cupboard, in a case on its
side or under a board there is no room for that, and the thing gets in there only in a hand that
comes level, or nearly so, from the side that is open. So how it is taken decides whether it goes
there at all, and `room`, which is asked before that or with the thing in the hand, says it with the
number of a grip that does both: it comes up by that where it stands, and gets in there.

All of it is worked out on what the looks show, and nothing moves."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import from_matrix
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements import into, named, placed
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.over import MEETS_M, SEEN_M, Grip, Measured, Over, _down_to

PITCHES = (60.0, 45.0, 30.0, 15.0)
"""How a hand may be turned that comes in from a side: the steeper the better it holds."""
SQUARE_DEG, ROUND_M = 50.0, 0.35
"""And how far off the way in it may point there. So far round all of the way in the arm behind the
hand may be."""
ROUND = (0.0, 30.0, -30.0, 60.0, -60.0)
"""From which sides something round is taken, by how far off the way from the robot to it."""
EACH, TRIED = 1, 24
"""How many grips are looked at for each turn of the hand, and for how many it is asked at the most
whether the arm gets there."""
BACKS_M = (0.0, 0.008, 0.016, 0.024)
"""By how much less deep the hand has the thing where it has no room otherwise: something nearly as
wide as it opens goes in only as far as its knuckles."""


class Level:
    """The hand with a thing in it, held against the looks on its level way in to a place."""

    def __init__(self, over: Over, like: v.Angles) -> None:
        self.over, self.like = over, like
        self.at, self.needs = into.of_hand()
        self.known = dict[int, tuple[Measured, np.ndarray]]()
        self.study: g.Study | None = None
        self.found = dict[float, list[tuple[g.Rated, list[Grip]]]]()
        """What was found already, by which way a hand points there."""
        self.held = dict[bytes, Grip | None]()

    def _own(self, held: placed.Held) -> tuple[np.ndarray, np.ndarray]:
        """The points of the thing round the tool point, and all else that the looks show."""
        size = held.size
        if id(size) not in self.known:
            own = s._thinned(size.points)
            foot, below = _down_to(own, size.foot + SEEN_M)
            hidden = np.append(np.zeros(len(own)), below)
            its = Measured(held, np.vstack((own, foot)), hidden)
            self.known[id(size)] = its, self.over.points[its._beside(self.over.points)]
        its, rest = self.known[id(size)]
        return Measured(held, its.own, its.hidden).hangs, rest

    def gets_in(self, held: placed.Held, spot: placed.Spot) -> bool:
        """Whether a hand that has the thing so gets in level to that place with it."""
        own, points = self._own(held)
        parts = np.vstack((self.at, into.thinned(own)))
        needs = np.append(self.needs, np.full(len(parts) - len(self.at), MEETS_M))
        near = np.abs(points[:, :2] - spot.middle).max(axis=1) < into.FAR_M + ROUND_M
        points = points[near]
        for at, angles in placed.goals(held, spot, self.like):
            turn = v.rotation_of(*angles)
            if not any(self._opens(out, spot) for out in into.outs(at, turn)):
                continue
            if not any(True for _ in into.arms(points, self.over.q, 0.0, [(at, turn)])):
                continue
            way = into.finds(points, parts, needs, at, turn)
            if way is not None and into.gets_in(points, self.over.q, way, at, turn):
                return True
        return False

    @staticmethod
    def _opens(out: np.ndarray, spot: placed.Spot) -> bool:
        """Whether a way out is one to the side to which a place is open, if that is known."""
        yaw = math.degrees(math.atan2(out[1], out[0])) + 180.0
        return spot.faces is None or abs(into.off(yaw, spot.faces)) <= SQUARE_DEG

    def reaches(self, to: Grip) -> bool:
        """Whether the arm holds the open hand at a grip, with nothing in its way there."""
        return self.over.arm_meets(to) is None and self.over.goes_in(to)

    def anew(
        self,
        looks: Any,
        size: placed.Size,
        spot: placed.Spot,
        reaches: Callable[[Grip], bool] | None = None,
    ) -> tuple[g.Rated, Grip] | None:
        """The grip of a hand that leans that holds best, of those by which the thing comes up where
        it stands and gets in to that place. `reaches`: whether the hand gets to such a one."""
        if spot.faces is None or not len(size.points):
            return None
        for one, both in self._grips(looks, size, list(_facing(size, spot)))[:TRIED]:
            if (to := self._first(both)) is None:
                continue
            its = placed.Held(size, to.at, v.rotation_of(*to.angles))
            if self.gets_in(its, spot) and (reaches is None or reaches(to)):
                return one, to
        return None

    def _first(self, both: list[Grip]) -> Grip | None:
        """That of the two ways round of a grip at which the arm holds the hand, if any is."""
        key = both[0].at.tobytes() + str(both[0].angles).encode()
        if key not in self.held:
            self.held[key] = next(filter(self.reaches, both), None)
        return self.held[key]

    def _grips(
        self, looks: Any, size: placed.Size, yaws: list[float]
    ) -> list[tuple[g.Rated, list[Grip]]]:
        """The grips of a hand that comes from these sides for which it has room, the best first,
        each with the two ways round. They are the same for all places."""
        if self.study is None:
            self.study = g.Study(g.Cloud(size.points, size.rest, size.foot, size.fine))
        study, room = self.study, named._Room(looks, size.foot + size.high, self.over)
        for yaw in (yaw for yaw in yaws if yaw not in self.found):
            some = list[g.Rated]()
            for way in (g._way(pitch, yaw) for pitch in PITCHES):
                some += g._one_way(study.cloud, way, [0.0], study.middle, study.kg, EACH)
            self.found[yaw] = room.free(list(self._drawn(study, some)))
        out = [one for yaw in yaws for one in self.found[yaw]]
        return sorted(out, key=lambda one: -one[0].rate)

    def _drawn(self, study: g.Study, some: list[g.Rated]) -> Iterator[g.Rated]:
        """These grips, each of them so deep over the thing as the open hand has room there."""
        backs = [
            Grip(one.at - back * one.hand[:, 0], v.angles_of(from_matrix(one.hand)), 0.0)
            for one in some
            for back in BACKS_M
        ]
        met = self.over.meets(backs)
        for n, one in enumerate(some):
            for k in range(n * len(BACKS_M), (n + 1) * len(BACKS_M)):
                if met[k] is None:
                    its = study.given(backs[k].at, one.hand)
                    yield from [its] if its is not None else []
                    break


def _facing(size: placed.Size, spot: placed.Spot) -> Iterator[float]:
    """Which ways a hand may point that comes from a side and closes across a thing, where that
    stands, for it to point in at the open side of the place then: in radians."""
    assert spot.faces is not None
    away = math.degrees(math.atan2(size.middle[1], size.middle[0]))
    if size.round_:
        yield from (math.radians(away + by) for by in ROUND)
        return
    for yaw in (size.yaw + quarter for quarter in (0.0, 90.0, 180.0, 270.0)):
        turns = [spot.faces - yaw]
        if spot.yaw is not None:
            square = abs(size.length - size.width) < placed.SQUARE_M
            halves = (0.0, 90.0, 180.0, 270.0) if square else (0.0, 180.0)
            turns = [spot.yaw - size.yaw + by for by in halves]
        if any(abs(into.off(yaw + turn, spot.faces)) <= SQUARE_DEG for turn in turns):
            yield math.radians(yaw)
