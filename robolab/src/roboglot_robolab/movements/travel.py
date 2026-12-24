"""Bring the hand to a pose by a way that keeps off all that the looks have shown.

The pilot names the pose and how far to keep off. The way is found here, for the whole hand and the
arm behind it, through what was seen since something was last touched (`space.py`). Where there is
none the hand does not move, and the answer says what stands in the way. Straight out of its start
and into its goal a way may come as near to a thing as the hand stands to it there, or it could
neither leave a handle nor come close to anything."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise, product
from typing import Any

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    base_for_point,
    matrix,
    multiply,
    pad_forward,
    slerp,
    turned,
)
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import (
    BACK_STEPS,
    LOST,
    THERE,
    TOUCHED,
    Body,
    Short,
    movement,
)
from roboglot_robolab.movements.carry import EVEN_STEPS, _met
from roboglot_robolab.movements.over import ARM_IN_M, IN_M, arm_in

NODE = 3
NODE_M = NODE * s.CELL_M
"""The places that a way is looked for on are so many cells apart."""
TURN_RAD = math.radians(24.0)
"""And so much of the turn that the hand makes on the way lies between two of its steps."""
BESIDE_M, OVER_M, UNDER_M = 0.30, 0.35, 0.10
"""How far beside the two ends, over the higher and under the lower one a way is looked for."""
REACH_M = 0.21
"""How far from the tool point the middle of any part of the hand is, at the most."""
OUT_M, DARK = 0.20, 0.5
"""How far a way straight out of a place is tried, back along the fingers and upwards, and into one
the same way backwards. And it goes no other way as long as more than such a share of the hand is
where no look has seen: a thing there is met by what the pilot meant to meet it with."""
UNSEEN, CLOSE = 4.0, 3.0
"""By how much a stretch of a way counts as longer than it is where all of the hand goes through
what nobody has seen, and where it all but touches a thing that is nearer to one of the ends."""
SPARE_M, ROUGH_M = 0.003, 0.006
"""How much nearer than at an end the hand may come to what stands beside it there: by the points,
and by the cells, which are only right to so much."""
ARM_SPARE_M = 0.005
"""And the arm behind the hand, whose spheres are larger than it is."""
TRIES, AGAIN, ONCE = (2, 1), (1, 1), (0, 1)
"""How many ways are laid out at the most for an arm that cannot go them: such that keep off all
there is but straight out of the start and into the goal, and then such that come as near as there
all along. For the hand turned as asked, with its two pads changed over, and turned otherwise."""
ROUNDS = 8
"""So often a way over the lattice is held against the points, which know better where a hand has
room than its cells do, and the next goes round where it has none. It costs a tenth of a second."""
PITCHES, YAWS = (0, 30, 60, 90), range(-135, 181, 45)
NAMED, SOUGHT = 2, 3
"""Where a pose is refused, so many other turns of the hand at the same place are named at the most,
and to so many of these a way is looked for: that takes over a second each."""
HURRY, EASE, SLOWER = 4.0, 0.7, 2
"""Where the arm cannot go a way in its time, it is tried with joints so many times as fast as they
may turn. If it goes like that, the way takes longer where one of them would, so that it turns at
such a share of its limit there. That is done so many times at the most."""
FINE_M, FINE_RAD = 0.012, math.radians(4.0)
"""How far apart the poses are at which a way is held against the points."""
STUCK = 2
"""How many places of the lattice round one where the arm got stuck the next way keeps off."""
ROUND_M = 0.10
"""How far before a corner a way begins to go round it, at the most."""
TOUCHES_N = 3.0
"""From how much push against its way the empty hand has touched something. In 1,042 free ways of an
open hand that others recorded of RoboLab's own arm 5 N were read in 7, 3 N in 16 and 2 N in 27. On
our practice engine such a hand met 26 things at 30 cm/s of which it had not been told, and told 13
of them from 5 N on and 20 from 2 N on."""
BLIND_M, BLIND_RAD, HELD_UP_N = 0.10, 0.01, 20.0
"""Such a touch is only told where the hand goes and turns evenly. Where it turns, by so much in a
step, on a way with bends it hardly ever does, and there the way ends only once something holds the
arm up (`verbs.STALL_M`), with about so many newtons. From so much of the way on that is told."""
TRAILS_M_S = 0.3
"""And no faster with an arm that does not tell its joints: that one counts as held up where it is 2
cm from where the way was a lag before, and it is so far ahead of that as it gathers more speed. At
this one 15 ways on our practice engine ended as at 0.2 m/s, and none was tried faster."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    yaw: float | None = Field(None, ge=-360, le=360)
    pitch: float | None = Field(None, ge=-90, le=180)
    roll: float | None = Field(None, ge=-180, le=180)
    clear_cm: float = Field(3.0, ge=0.5, le=10.0)
    speed: float = Field(0.3, ge=0.05, le=0.5)


CARD = (
    "Bring the empty hand to a pose by a way round all that was seen since something was last "
    "touched: look first. What you leave out stays. The hand and the arm keep off by clear_cm, "
    "near both ends by as much as there. It stops at the first touch, but where the hand turns in "
    "a bend only at 20 N. If no way goes it stays and says what is in the way. The answer has the "
    "way, how near it came to what, and how much nobody has seen. speed: 0.3 if left out."
)


@dataclass
class _End:
    """One end of a way: the tool point and the hand's turn."""

    at: np.ndarray
    turn: np.ndarray


@dataclass
class _Beside:
    """What is near the hand at one of the ends, or at both, and how far it keeps off that."""

    things: s.Things
    needs: tuple[float, float, float]
    """On the way, straight out of the start, and straight into the goal."""


@dataclass
class Way:
    """A way: the tool point at each of its places and how much of the turn is done by there."""

    at: np.ndarray
    share: np.ndarray


class Search:
    """All that is known for one way from a pose to another."""

    def __init__(
        self,
        room: s.Space,
        hand: s.Hand,
        start: _End,
        goal: _End,
        clear: float,
        near: bool = False,
    ) -> None:
        self.room, self.hand, self.start, self.goal = room, hand, start, goal
        self.clear, self.near = clear, near
        self.least = -0.001 if near else -SPARE_M
        """How much more room than it needs the hand has on the way at the least, by the points."""
        self.about = v._turn(start.turn, goal.turn)
        """What takes the hand from its turn at the start to that at the goal."""
        self.angle = float(np.linalg.norm(self.about))
        self.layers = 1 + (math.ceil(self.angle / TURN_RAD) if self.angle > 0.02 else 0)
        ends = np.array([start.at, goal.at])
        low = ends.min(axis=0) - np.array([BESIDE_M, BESIDE_M, UNDER_M])
        high = ends.max(axis=0) + np.array([BESIDE_M, BESIDE_M, OVER_M])
        before = np.ceil((start.at - low) / NODE_M).astype(int)
        self.first = start.at - before * NODE_M
        self.many = tuple((before + np.ceil((high - start.at) / NODE_M).astype(int) + 1).tolist())
        self.margin = NODE * math.ceil(REACH_M / NODE_M)
        self.low = self.first - self.margin * s.CELL_M
        self.shape = tuple(NODE * (n - 1) + 1 + 2 * self.margin for n in self.many)
        self._sort()
        self.shut = np.zeros((self.layers, *self.many), dtype=bool)
        """Where on the lattice no way goes, as has been found out on the way."""
        self.stuck: list[tuple[np.ndarray, float]] = []
        """Places, and the share of the turn there, where the arm could not take the hand on, and
        how near to each no way goes any more with the hand turned much like that."""
        self._weigh()

    # ── what is where ────────────────────────────────────────────────────────────────────────

    def _sort(self) -> None:
        """Part the points: those near the hand at one of the ends, and all the others. It comes as
        near to them as there straight out of that end and into it. On the way it keeps as far off
        them as off the others, unless `near`: then it may come as near all along."""
        points = self.room.points
        most = math.ceil((float(self.hand.radii.max()) + self.clear) / s.CELL_M) + 2
        gaps = [self.gaps_of(end, points) for end in (self.start, self.goal)]
        begins, ends = (gap < self.clear + s.CELL_M for gap in gaps)
        need = [min(self.clear, float(gap.min(initial=self.clear)) - SPARE_M) for gap in gaps]
        self.beside: list[_Beside] = []
        for some, at_start, at_goal in (
            (begins & ~ends, need[0], self.clear),
            (ends & ~begins, self.clear, need[1]),
            (begins & ends, need[0], need[1]),
        ):
            if some.any():
                needs = min(at_start, at_goal) if self.near else self.clear, at_start, at_goal
                things = s.Things.at(points[some], self.low, self.shape, most)
                self.beside.append(_Beside(things, needs))
        self.rest = s.Things.at(points[~begins & ~ends], self.low, self.shape, most)

    def gaps_of(self, end: _End, points: np.ndarray) -> np.ndarray:
        """How far each point is from the skin of the hand at an end, right where that is little."""
        spheres = self.hand.stands(end.at[None], matrix(end.turn)[None])[0]
        out = np.full(len(points), 1.0)
        far = REACH_M + 0.05 + 2 * self.clear
        some = np.flatnonzero(np.linalg.norm(points - end.at, axis=1) < far)
        if len(some):
            off = np.linalg.norm(points[some][:, None] - spheres, axis=2) - self.hand.radii
            out[some] = off.min(axis=1)
        return out

    def turns(self, share: np.ndarray) -> np.ndarray:
        """The hand's turn as matrices where so much of the way round is behind it."""
        first = matrix(self.start.turn)
        if self.layers == 1:
            return np.repeat(first[None], len(share), axis=0)
        x, y, z = self.about / self.angle
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        a = np.asarray(share)[:, None, None] * self.angle
        return np.asarray((np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)) @ first)

    def _weigh(self) -> None:
        """For every place on the lattice and every step of the turn whether the hand may be there,
        and how much a stretch of a way counts for there."""
        pads = self.margin // NODE
        wide = [n + 2 * pads for n in self.many]
        lattice = np.stack(np.meshgrid(*map(np.arange, wide), indexing="ij"), axis=-1)
        self.seen = self.room.known(self.first + (lattice - pads) * NODE_M)
        hidden = (~self.seen).astype(np.float32) / len(self.hand.radii)
        shape, radii = (self.layers, *self.many), self.hand.radii.tolist()
        self.free, self.price = np.ones(shape, dtype=bool), np.ones(shape, dtype=np.float32)
        for k, turn in enumerate(self.turns(np.linspace(0.0, 1.0, self.layers))):
            off = self.hand.at @ turn.T
            cells = (np.rint(off / s.CELL_M).astype(int) + self.margin).tolist()
            views = [
                tuple(
                    slice(a, a + NODE * (n - 1) + 1, NODE)
                    for a, n in zip(c, self.many, strict=True)
                )
                for c in cells
            ]

            def gap(things: s.Things, views: list[Any] = views) -> np.ndarray:
                out = np.full(self.many, np.inf, dtype=np.float32)
                for view, r in zip(views, radii, strict=True):
                    np.minimum(out, things.far[view] - np.float32(r), out=out)
                return out

            self.free[k] = gap(self.rest) >= self.clear + ROUGH_M / 2
            close = np.full(self.many, self.clear, dtype=np.float32)
            for beside in self.beside:
                one = gap(beside.things)
                self.free[k] &= one >= beside.needs[0] + (-ROUGH_M if self.near else ROUGH_M / 2)
                np.minimum(close, one, out=close)
            self.price[k] += CLOSE * np.clip(1.0 - close / self.clear, 0.0, 1.5)
            for at in (np.rint(off / NODE_M).astype(int) + pads).tolist():
                view = tuple(slice(a, a + n) for a, n in zip(at, self.many, strict=True))
                self.price[k] += np.float32(UNSEEN) * hidden[view]

    # ── poses against the points ─────────────────────────────────────────────────────────────

    def judge(
        self, at: np.ndarray, share: np.ndarray, run: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """For each pose how much more room it has than it needs, metres, and how much a stretch of
        a way counts for there: on the way, straight out of the start (1), or into the goal (2)."""
        spheres = self.hand.stands(at, self.turns(share))
        spare = self.rest.gaps(spheres, self.hand.radii, self.clear).min(axis=1) - self.clear
        close = np.full(len(at), self.clear)
        for beside in self.beside:
            gap = beside.things.gaps(spheres, self.hand.radii, self.clear).min(axis=1)
            spare = np.minimum(spare, gap - beside.needs[run])
            close = np.minimum(close, gap)
        for place, near in self.stuck:
            there = np.linalg.norm(at - place[:3], axis=1) < near
            spare[there & (np.abs(share - place[3]) * self.angle < 2 * TURN_RAD)] = -1.0
        price = 1.0 + CLOSE * np.clip(1.0 - close / self.clear, 0.0, 1.5)
        return spare, price + UNSEEN * (~self.was_seen(spheres)).mean(axis=1)

    def was_seen(self, at: np.ndarray) -> np.ndarray:
        """Which of these places some look has seen."""
        cells = np.rint((at - self.first) / NODE_M).astype(int) + self.margin // NODE
        cells = np.clip(cells, 0, np.array(self.seen.shape) - 1)
        return np.asarray(self.seen[tuple(np.moveaxis(cells, -1, 0))])

    def line(self, a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
        """Whether the hand can go straight from one place, (x, y, z, share), to another, and what
        that counts for."""
        far = float(np.linalg.norm(b[:3] - a[:3]))
        many = 1 + math.ceil(max(far / FINE_M, abs(b[3] - a[3]) * self.angle / FINE_RAD, 1.0))
        on = a + np.linspace(0.0, 1.0, many)[:, None] * (b - a)
        spare, price = self.judge(on[:, :3], on[:, 3])
        turn = 0.05 * abs(b[3] - a[3]) * self.angle
        return bool(spare.min() >= self.least), float(price.mean()) * (far + turn)

    # ── the way ──────────────────────────────────────────────────────────────────────────────

    def ways(self) -> list[np.ndarray]:
        """The best way there is, as corners, to try on the arm: with the turn spread over it, and
        with the turn where that costs the least."""
        if (best := self.way()) is None:
            return []
        return [one for one in (self.spread(best), best) if one is not None]

    def way(self) -> np.ndarray | None:
        """The best way there is, as corners, (n, 4): places and the share of the turn."""
        whole = np.array([[*self.start.at, 0.0], [*self.goal.at, 1.0]])
        goes, price = self.line(*whole)
        far = float(np.linalg.norm(self.goal.at - self.start.at))
        if goes and not self.shut.any() and price <= 1.3 * far + 0.05 * self.angle + 0.02:
            return whole
        out, into = self._runs(self.start, 0, 1), self._runs(self.goal, self.layers - 1, 2)
        for _ in range(ROUNDS):
            out, into = ([one for one in runs if not self.shut[one[1]]] for runs in (out, into))
            if not out or not into or (nodes := self._through(out, into)) is None:
                return None
            if not (bad := self._bad(nodes)):
                return self._straightened(nodes)
            for i in bad:
                self._close(nodes[i], 0)
        return None

    def _runs(
        self, end: _End, layer: int, run: int
    ) -> list[tuple[np.ndarray, tuple[int, ...], float]]:
        """Ways straight out of a place, back along the fingers or upwards, to places on the lattice
        from where it may go on: the corners, the place on the lattice, and what that counts for."""
        share = layer / max(self.layers - 1, 1)
        found: dict[tuple[int, ...], tuple[np.ndarray, tuple[int, ...], float]] = {}
        back = -matrix(end.turn)[:, 0]
        for way in (back, np.array([0.0, 0.0, 1.0])) if back[2] < 0.97 else (back,):
            steps = np.arange(0.0, OUT_M + 1e-9, s.CELL_M)
            on, shares = end.at + steps[:, None] * way, np.full(len(steps), share)
            spare, price = self.judge(on, shares, run)
            bad = np.flatnonzero(spare < -0.001)
            upto = int(bad[0]) if len(bad) else len(on)
            count = np.cumsum(price) * s.CELL_M
            seen = self.was_seen(self.hand.stands(on, self.turns(shares))).mean(axis=1)
            lit = np.flatnonzero(seen[:upto] >= 1.0 - DARK)
            clear = self.judge(on, shares)[0] >= self.least
            asks = []
            for i in range(int(lit[0]) if len(lit) else max(upto - 1, 0), upto):
                if not clear[i]:
                    continue
                base = np.floor((on[i] - self.first) / NODE_M + 1e-6).astype(int)
                for corner in product((0, 1), repeat=3):
                    node = (layer, *(base + corner).tolist())
                    inside = all(0 <= n < m for n, m in zip(node[1:], self.many, strict=True))
                    if inside and self.free[node] and not self.shut[node]:
                        asks.append((i, node))
            if not asks:
                continue
            ends = np.array([self.place(node)[:3] for _, node in asks])
            begins = on[[i for i, _ in asks]]
            both = np.concatenate(((ends + begins) / 2, ends))
            spare, price = self.judge(both, np.full(len(both), share))
            goes = np.asarray((spare.reshape(2, -1) >= self.least).all(axis=0))
            cost = price.reshape(2, -1).mean(axis=0) * np.linalg.norm(ends - begins, axis=1)
            for (i, node), ok, more in zip(asks, goes, cost, strict=True):
                much = float(count[i] - count[0] + more)
                if ok and (node not in found or much < found[node][2]):
                    corners = np.column_stack((np.array([end.at, on[i]]), [share, share]))
                    found[node] = corners, node, much
        return list(found.values())

    def place(self, node: tuple[int, ...]) -> np.ndarray:
        """Where a place of the lattice is, and the share of the turn there."""
        at = self.first + np.array(node[1:]) * NODE_M
        return np.append(at, node[0] / max(self.layers - 1, 1))

    def _through(self, out: list[Any], into: list[Any]) -> np.ndarray | None:
        """The cheapest way over the lattice from any of these places to any of those."""
        price = np.where(self.free & ~self.shut, self.price, np.float32(np.inf))
        far = _wave(price, {node: much for _, node, much in into}, out)
        first = min(out, key=lambda one: one[2] + float(far[one[1]]))
        if not math.isfinite(float(far[first[1]])):
            return None
        nodes, ends = [first[1]], {node: (corners, much) for corners, node, much in into}
        while len(nodes) < 500:
            node, best, then = nodes[-1], math.inf, nodes[-1]
            for step, length in _STEPS:
                to = tuple(n + d for n, d in zip(node, step, strict=True))
                if all(0 <= n < m for n, m in zip(to, far.shape, strict=True)):
                    much = float(far[to]) + length * float(price[node] + price[to]) / 2
                    if much < best:
                        best, then = much, to
            if node in ends and ends[node][1] <= best + 1e-6:
                break
            nodes.append(then)
        last = ends[nodes[-1]][0]
        return np.vstack((first[0], [self.place(node) for node in nodes], last[::-1]))

    def _bad(self, corners: np.ndarray) -> list[int]:
        """The places of the lattice that the hand does not get to or away from, by the points."""
        last = len(corners) - 3
        on = (i for i in range(2, last) if not self.line(corners[i], corners[i + 1])[0])
        return [min(i + 1, last - 1) for i in on]

    def sticks(self, place: np.ndarray) -> None:
        """The arm cannot take the hand on from this place: no other way comes by there."""
        ends = [float(np.linalg.norm(place[:3] - end.at)) for end in (self.start, self.goal)]
        self.stuck.append((place, min(STUCK * NODE_M, 0.7 * min(ends))))
        self._close(place, STUCK)

    def _close(self, place: np.ndarray, beside: int) -> None:
        """No way goes by there any more, nor by what is so many places beside it."""
        n = np.rint((place[:3] - self.first) / NODE_M).astype(int)
        k = round(place[3] * (self.layers - 1))
        near = tuple(slice(max(a - beside, 0), a + beside + 1) for a in (k, *n.tolist()))
        self.shut[near] = True

    def _straightened(self, corners: np.ndarray) -> np.ndarray:
        """The same way with as few corners as the points and what nobody has seen allow."""
        costs = [self.line(a, b)[1] for a, b in pairwise(corners)]
        upto, out, i = np.concatenate(([0.0], np.cumsum(costs))), [corners[0]], 0

        def shorter(j: int) -> bool:
            goes, price = self.line(corners[i], corners[j])
            return goes and price <= 1.02 * float(upto[j] - upto[i]) + 1e-6

        while i < len(corners) - 1:
            good, stride = i + 1, 2
            while i + stride < len(corners) and shorter(i + stride):
                good, stride = i + stride, 2 * stride
            bad = min(i + stride, len(corners))
            if bad == len(corners) and good < bad - 1 and shorter(bad - 1):
                good = bad - 1
            while bad - good > 1:
                middle = (good + bad) // 2
                good, bad = (middle, bad) if shorter(middle) else (good, middle)
            i = good
            out.append(corners[i])
        return np.array(out)

    def spread(self, corners: np.ndarray) -> np.ndarray | None:
        """The same places with the turn spread evenly over all of the way that is clear of what
        stands beside the hand at the two ends, or None where it has no room to turn like that. The
        search sees no joints, and an arm turns the hand the more easily the longer that takes."""
        if self.layers == 1:
            return None
        upto = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(corners[:, :3], axis=0), axis=1)))
        )
        along = np.linspace(0.0, upto[-1], 2 + math.ceil(upto[-1] / FINE_M))
        at = np.column_stack([np.interp(along, upto, corners[:, i]) for i in range(3)])
        begins, ends = (self.judge(at, np.full(len(at), x))[0] >= self.least for x in (0.0, 1.0))
        first, last = int(begins.argmax()), len(at) - 1 - int(ends[::-1].argmax())
        if not begins.any() or not ends.any() or along[last] - along[first] < 2 * FINE_M:
            return None
        places = np.unique(np.concatenate((upto, along[[first, last]])))
        share = np.clip((places - along[first]) / (along[last] - along[first]), 0.0, 1.0)
        out = np.column_stack([*(np.interp(places, upto, corners[:, i]) for i in range(3)), share])
        return out if all(self.line(a, b)[0] for a, b in pairwise(out)) else None

    def rounded(self, corners: np.ndarray) -> Way:
        """A way that goes round these corners, as far as the points let it, in even small steps."""
        parts, begun = [], corners[0]
        for before, at, after in zip(corners[:-2], corners[1:-1], corners[2:], strict=True):
            sides = [max(float(np.linalg.norm((x - at)[:3])), 1e-6) for x in (before, after)]
            by, bend = min(ROUND_M, 0.5 * sides[0], 0.5 * sides[1]), np.array([at, at])
            t = np.linspace(0.0, 1.0, 9)[:, None]
            for less in (1.0, 0.5, 0.25):
                a, b = (
                    at + less * by / d * (x - at)
                    for x, d in zip((before, after), sides, strict=True)
                )
                bend = (1 - t) ** 2 * a + 2 * t * (1 - t) * at + t**2 * b
                # straight out of an end and into one it does not turn, so not in the bend either
                bend[:, 3] = np.interp(t[:, 0], (0.0, 0.5, 1.0), (a[3], at[3], b[3]))
                if self.judge(bend[:, :3], bend[:, 3])[0].min() >= self.least:
                    break
            parts += [_fine(begun, bend[0], self.angle), bend[:-1]]
            begun = bend[-1]
        parts.append(_fine(begun, corners[-1], self.angle))
        whole = np.vstack((*parts, corners[-1:]))
        return Way(whole[:, :3], np.clip(whole[:, 3], 0.0, 1.0))


def _fine(a: np.ndarray, b: np.ndarray, angle: float) -> np.ndarray:
    """A straight stretch in small steps, without its end."""
    far = max(float(np.linalg.norm((b - a)[:3])) / 0.01, abs(float(b[3] - a[3])) * angle / 0.03)
    many = max(1, math.ceil(far))
    return np.asarray(a + np.arange(many)[:, None] / many * (b - a))


def _steps() -> list[tuple[tuple[int, ...], float]]:
    """From a place of the lattice to those beside it, without a turn, and with a step of it either
    on the spot or on the way along an axis; and how long that is."""
    out: list[tuple[tuple[int, ...], float]] = []
    for turn in (0, 1):
        for way in product((-1, 0, 1), repeat=3):
            many = sum(map(abs, way))
            if (many and not turn) or (turn and many <= 1):
                out.append(((turn, *way), NODE_M * math.sqrt(many) + 0.01 * turn))
    return out


_STEPS = _steps()


def _wave(price: np.ndarray, begins: dict[tuple[int, ...], float], ends: list[Any]) -> np.ndarray:
    """What the cheapest way from each place of a lattice to one of these begins counts for: it
    spreads from there one place at a time until it is at the ends and gets no cheaper there."""
    far = np.full(price.shape, np.inf, dtype=np.float32)
    for node, much in begins.items():
        far[node] = min(much, float(far[node]))
    moves = []
    for step, length in _STEPS:
        if any(abs(d) >= n for d, n in zip(step, price.shape, strict=True)):
            continue
        a = tuple(slice(max(-d, 0), n - max(d, 0)) for d, n in zip(step, price.shape, strict=True))
        b = tuple(slice(max(d, 0), n + min(d, 0)) for d, n in zip(step, price.shape, strict=True))
        weight = (price[a] + price[b]) * np.float32(length / 2)
        moves.append((far[a], far[b], weight, np.empty_like(weight)))
    where = tuple(np.array([node for _, node, _ in ends]).T)
    more, best = np.array([much for _, _, much in ends]), math.inf
    before = np.empty_like(far)
    for turn in range(240):
        if turn % 5 == 4:
            np.copyto(before, far)
        for here, there, weight, some in moves if turn % 2 else reversed(moves):
            np.add(there, weight, out=some)
            np.minimum(here, some, out=here)
        if turn % 5 == 4:
            was, best = best, float((far[where] + more).min())
            if best >= 0.99 * was if math.isfinite(best) else np.array_equal(before, far):
                break
    return far


# ── the movement ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _Plan:
    search: Search
    way: Way
    corners: np.ndarray
    times: np.ndarray
    """When the hand is due at each place, seconds from the start."""

    def place(self, share: float) -> np.ndarray:
        """Where the hand is after so much of the time, and how much of its turn is done."""
        rows = (*self.way.at.T, self.way.share)
        return np.array([np.interp(share * self.times[-1], self.times, row) for row in rows])

    def where(self, share: float) -> tuple[np.ndarray, np.ndarray]:
        (*at, done), search = self.place(share), self.search
        if search.layers == 1:
            return np.array(at), slerp(search.start.turn, search.goal.turn, float(done))
        # half a turn goes by the side that was held against the looks, and slerp may take the other
        by = turned(search.about, float(done) * search.angle)
        return np.array(at), multiply(by, search.start.turn)

    def slow(self, joints: np.ndarray) -> None:
        """Take more time there where these joints, one row for each of as many even parts of the
        time, turn faster than they may."""
        most = (np.abs(np.diff(joints, axis=0)) / kinematics._STRIDE).max(axis=1) / EASE
        many, edge = len(most), np.pad(np.maximum(most, 1.0), 4, mode="edge")
        wide = np.array([edge[i : i + 5].max() for i in range(many + 4)])
        parts = np.array([wide[i : i + 5].mean() for i in range(many)]) * self.times[-1] / many
        upto = np.concatenate(([0.0], np.cumsum(parts)))
        self.times = np.interp(self.times, np.linspace(0.0, self.times[-1], many + 1), upto)

    def lay(self, speed: float) -> tuple[Any, float, float]:
        """The way as `Body.way` takes it."""
        return self.where, max(speed * float(self.times[-1]), 1e-4), self.search.angle


def _looked(body: Body) -> list[Any]:
    """The looks that still hold, the newest first."""
    memory = v._memory(body.ctx)
    if memory.shown is None:
        raise Short(f"Not moved. {v.NO_PICTURE}")
    if memory.touched:
        raise Short(
            "Not moved: since the last look something was touched, gripped or let go, and nobody "
            "has seen where that stands now. Look first."
        )
    looks = [seen for seen in (memory.shown, *memory.looks) if seen.state.readable]
    if not looks:
        raise Short("Not moved: nobody knows where the arm stood in the last look. Look again.")
    return looks


def _goal(body: Body, p: Params) -> v._Goal:
    names = ("x", "y", "z", "yaw", "pitch", "roll")
    asked = {name: getattr(p, name) for name in names}
    if all(one is None for one in asked.values()):
        raise Short("Not moved: give at least one of x, y, z, yaw, pitch and roll.")
    return v._goals(body.arm, [v.MoveToolParams(**asked)], v._memory(body.ctx).angles)[0]


def planned(body: Body, goal: v._Goal, looks: list[Any], p: Params) -> _Plan:
    """The way, laid out and tried on the arm by reckoning, or `Short` with why there is none, and
    what goes instead: the same grip with the two pads changed over, or else another turn."""
    at, turn, q = body.arm.leaves()
    lens, mount = s.lens_of(looks[0]), base_for_point(at, turn, pad_forward(body.arm.closure))
    now = s.body_of(q, mount, body.arm.closure, lens)
    # a camera on the hand touches nothing in the robot's own file
    hand, room = s.Hand.of(body.arm.closure), s.Space.seen(looks, now)
    yaw, pitch, roll = goal.angles
    half = v._half_turned(goal)
    angles = half.get("yaw", yaw), pitch, half.get("roll", roll)
    goals = [goal, replace(goal, turn=v.rotation_of(*angles), angles=angles)]
    try:
        return _found(body, goal, room, hand, p, TRIES)
    except Short as short:
        why = str(short)
    try:
        _found(body, goals[1], room, hand, p, AGAIN)
    except Short:
        raise Short(f"{why}{_others(body, goals, room, hand, p)}") from None
    same = f"With {v._named(half)}, the same grip with the pads changed over, there is a way."
    raise Short(f"{why} {same}")


def _found(
    body: Body, goal: v._Goal, room: s.Space, hand: s.Hand, p: Params, tries: Sequence[int]
) -> _Plan:
    """The way to a pose that the hand has room at and the arm can hold."""
    at, turn, q = body.arm.leaves()
    mount = base_for_point(goal.at, goal.turn, pad_forward(body.arm.closure))
    no = kinematics.inverse(mount, kinematics.START_RAD if q is None else q)
    if isinstance(no, kinematics.Unreachable):
        raise Short(f"Not moved: {v._No(no.why).wrong}.")
    _taken(hand, room, goal)
    ends = _End(at, turn), _End(goal.at, goal.turn)
    why = None
    for near, many in enumerate(tries):
        if many:
            search = Search(room, hand, *ends, p.clear_cm / 100, bool(near))
        for _ in range(many):
            if not (some := search.ways()):
                break
            for laid in some:
                way = search.rounded(laid)
                plan = _Plan(search, way, laid, _times(search, way, p.speed))
                bad = _arm_goes(body, plan, p.speed)
                if bad is None:
                    return plan
                place, why = bad
            search.sticks(place)
    raise Short(f"Not moved: {_no_way(search, why)}")


def _times(search: Search, way: Way, speed: float) -> np.ndarray:
    """When the hand is due where: as fast as was asked for, and turning no faster than it may."""
    far = np.linalg.norm(np.diff(way.at, axis=0), axis=1)
    turn = np.abs(np.diff(way.share)) * search.angle
    return np.concatenate(([0.0], np.cumsum(np.maximum(far / speed, turn / v.TURN_RAD_S))))


def _arm_goes(body: Body, plan: _Plan, speed: float) -> tuple[np.ndarray, str] | None:
    """Where the arm cannot take the hand along a way, and why; None where it can."""
    points, first = plan.search.room.points, body.arm.leaves()[2]
    for slower in range(1 + SLOWER):
        try:
            leg = body._laid(*plan.lay(speed), speed)
            break
        except v._No as no:
            ahead = pad_forward(body.arm.closure)
            many = max(2, math.ceil(float(plan.times[-1]) / body.step_s))
            shares = np.arange(1, many + 1) / many
            rows = [kinematics._goal(base_for_point(*plan.where(x), ahead)) for x in shares]
            hurried = kinematics._find(rows, [float(a) for a in first], pace=HURRY, aims=2)
            if len(hurried) < many or slower == SLOWER:
                return plan.place(float(shares[min(len(hurried), many - 1)])), no.wrong
            plan.slow(np.array([first, *hurried]))
    if leg.joints is None or not len(points):
        return None
    some = np.vstack((first, leg.joints[:: max(1, len(leg.joints) // 24)], leg.joints[-1:]))
    skins = np.array([s.skin(q) for q in some])
    far, which = s.nearest(points, skins[..., :3].reshape(-1, 3), 0.15)
    gaps = far.reshape(skins.shape[:2]) - skins[..., 3]
    which = which.reshape(gaps.shape)
    if gaps[-1].min() < -ARM_IN_M:
        point = points[which[-1, int(gaps[-1].argmin())]]
        raise Short(
            "Not moved: at that pose the arm behind the hand would be in what stands at "
            f"{v._numbers(point)}."
        )
    least = np.minimum(np.minimum(gaps[0], gaps[-1]), 0.0) - ARM_SPARE_M
    bad = np.argwhere(gaps[1:-1] < least)
    if not len(bad):
        return None
    row, sphere = bad[len(bad) // 2]
    point = v._numbers(points[which[row + 1, sphere]])
    place = plan.place(float(row) / max(len(some) - 2, 1))
    return place, f"the arm behind the hand would meet what stands at {point}"


def _others(body: Body, tried: list[v._Goal], room: s.Space, hand: s.Hand, p: Params) -> str:
    """Up to two other turns of the hand at the place that was asked for at which all of it and the
    arm have room and to which there is a way, the nearest to the one asked for first."""
    goal = tried[0]
    ahead, roll = pad_forward(body.arm.closure), goal.angles[2]
    near = kinematics.START_RAD if (q := body.arm.leaves()[2]) is None else q
    angles = [(float(yaw), float(pitch), roll) for pitch in PITCHES for yaw in YAWS]
    goals = [v._Goal(goal.at, v.rotation_of(*a), a, goal.speed) for a in angles]
    for had in tried:
        goals = [one for one in goals if v.angle_between(one.turn, had.turn) > FINE_RAD]
    goals.sort(key=lambda one: v.angle_between(one.turn, goal.turn))
    turns = np.array([matrix(one.turn) for one in goals])
    held = kinematics._which_hold(turns, goal.at - ahead * turns[:, :, 0])
    gaps = np.ones(len(goals))
    if len(room.points):
        at = hand.stands(np.repeat(goal.at[None], len(goals), axis=0), turns)
        far, _ = s.nearest(room.points, at.reshape(-1, 3), 0.1)
        gaps = (far.reshape(len(goals), -1) - hand.radii).min(axis=1)
    fits: list[v._Goal] = []
    goes: list[v._Goal] = []
    for one, holds, gap in zip(goals, held, gaps, strict=True):
        if len(goes) == NAMED or len(fits) == SOUGHT:
            break
        if not holds or gap < 0:
            continue
        arm = kinematics.inverse(base_for_point(goal.at, one.turn, ahead), near)
        if not isinstance(arm, kinematics.Solved) or arm_in(room.points, arm.q)[0] > ARM_IN_M:
            continue
        fits.append(one)
        with contextlib.suppress(Short, v._No):
            _found(body, one, room, hand, p, ONCE)
            goes.append(one)
    if not fits:
        return " Nor has it room at that place turned otherwise, in steps of 45 degrees."
    turned = " and ".join(f"pitch {g.angles[1]:g}, yaw {g.angles[0]:g}" for g in goes or fits[:1])
    if not goes:
        return f" It has room at that place with {turned}, but no way there was found either."
    return f" At that place the hand has room and a way with {turned}."


def _taken(hand: s.Hand, room: s.Space, goal: v._Goal) -> None:
    """Raises which part of the hand would have no room at the goal, and beside what."""
    if not len(room.points):
        return
    at = hand.stands(goal.at[None], matrix(goal.turn)[None])[0]
    far, which = s.nearest(room.points, at, 0.1)
    worst = int((far - hand.radii).argmin())
    if far[worst] - hand.radii[worst] < -IN_M:
        raise Short(
            f"Not moved: at that pose the {hand.parts[worst]} would be in what stands at "
            f"{v._numbers(room.points[which[worst]])}."
        )


def _no_way(search: Search, why: str | None) -> str:
    """What stands in the way where no way was found."""
    if why is not None:
        return f"no way was found that the arm can go. On the last one tried {why}."
    return f"no way for the hand keeps {100 * search.clear:g} cm off what was seen."


class _Meets:
    """The rule that ends a way at the first touch: something pushes against the way that the hand
    goes by so much more than in the steps before, while it goes evenly."""

    def __init__(self) -> None:
        self.before: deque[float] = deque(maxlen=BACK_STEPS)
        self.felt: deque[np.ndarray] = deque(maxlen=BACK_STEPS + 1)
        self.was = self.pushes = 0.0
        self.turn: np.ndarray | None = None
        self.blind: list[tuple[np.ndarray, float]] = []
        """Where each step ended in which it turned, and not evenly, and how far that took it."""

    def __call__(self, body: Body) -> bool:
        way, last, self.turn = body._moved, self.turn, body.arm.turn
        turns = last is not None and v.angle_between(last, self.turn) > BLIND_RAD
        if turns and body.even < EVEN_STEPS:
            self.blind.append((body.arm.at, float(np.linalg.norm(way))))
        speed = float(np.linalg.norm(way)) / body.step_s
        gathers, self.was = speed > 1.1 * self.was + 0.005, speed
        against = body.against(way) if speed > 0.01 else 0.0
        self.felt.append(body.felt)
        full = len(self.before) == BACK_STEPS
        self.pushes = against - sorted(self.before)[BACK_STEPS // 2] if full else 0.0
        self.before.append(against)
        return self.pushes > TOUCHES_N and not gathers and body.even >= EVEN_STEPS

    def __str__(self) -> str:
        *before, now = self.felt
        return _met(now - np.median(before, axis=0), self.pushes)

    def missed(self) -> str:
        """On which part of the way it could tell no light touch, if that is much of it."""
        much = sum(far for _, far in self.blind)
        if much < BLIND_M:
            return ""
        at = v._numbers(self.blind[len(self.blind) // 2][0])
        return (
            f" On {100 * much:.0f} cm of the way, round {at}, the hand turned in a bend and could "
            f"tell no touch of under {HELD_UP_N:.0f} N."
        )


def _opened(arm: v.Arm) -> v.Arm:
    """The same arm with its fingers open. Where they were told to be and something presses them
    shut, they open once the hand is off it, and the tool point draws back by up to 14 mm."""
    by = pad_forward(0.0) - pad_forward(arm.closure)
    at, sent_at = (
        a + by * matrix(r)[:, 0] for a, r in ((arm.at, arm.turn), (arm.sent_at, arm.sent_turn))
    )
    return replace(arm, closure=0.0, at=at, sent_at=sent_at)


async def run(body: Body, p: Params) -> str:
    looks = _looked(body)
    if body.arm.holds:
        raise Short("Not moved: the hand holds something, and this is for the empty hand.")
    if not body.arm.closed:
        body.arm = _opened(body.arm)
    goal = _goal(body, p)
    here, turn, _ = body.arm.leaves()
    far = float(np.linalg.norm(goal.at - here))
    if far <= v.ARRIVED_M and v.angle_between(turn, goal.turn) <= v.ARRIVED_RAD:
        raise Short("Not moved: the hand is there already.")
    if not body.joint:
        p = p.model_copy(update={"speed": min(p.speed, TRAILS_M_S)})
    # in a thread, so that a heartbeat need not wait for the sums
    plan = await asyncio.to_thread(planned, body, goal, looks, p)
    metres = float(np.linalg.norm(np.diff(plan.way.at, axis=0), axis=1).sum())
    body.takes(float(plan.times[-1]), metres, body.named)
    meets = _Meets()
    end = await body.way(*plan.lay(p.speed), speed=p.speed, until=meets)
    if end == THERE:
        v._memory(body.ctx).angles = goal.angles  # its turn goes by the name that was asked for
        return f"Reached, took {body.took:.1f} s. {words(plan)}{meets.missed()}"
    went = 100 * float(np.linalg.norm(body.arm.at - here))
    where = f"{went:.0f} cm from where it began, at {v._numbers(body.arm.at)}"
    if end == TOUCHED:
        met = f"{where}: {meets}.{meets.missed()}"
        raise Short(f"Stopped at the first touch, {met} Look before anything else.")
    if end == LOST:
        raise Short(f"What the hand held is gone, {where}.")
    raise Short(f"The arm got no further, {where}.{meets.missed()} Look before anything else.")


def words(plan: _Plan) -> str:
    """Which way it went, how near it came to what, and how much of that nobody has seen."""
    search, way = plan.search, plan.way
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(way.at, axis=0), axis=1))))
    by = " and ".join(v._numbers(one) for one in plan.corners[1:-1, :3][:4])
    said = [f"{100 * along[-1]:.0f} cm {f'by way of {by}' if by else 'straight'}."]
    spheres, radii = search.hand.stands(way.at, search.turns(way.share)), search.hand.radii
    best: tuple[float, str, np.ndarray] | None = None
    for things in (search.rest, *(beside.things for beside in search.beside)):
        if len(things.points):
            i, j = np.unravel_index(
                int(things.gaps(spheres, radii, 0.0).argmin()), spheres.shape[:2]
            )
            far, which = s.nearest(things.points, spheres[i, j][None], 0.3)
            gap = float(far[0] - radii[j])
            if best is None or gap < best[0]:
                best = gap, search.hand.parts[j], things.points[which[0]]
    if best is not None and best[0] < search.clear + 0.05:
        near = f"{100 * max(best[0], 0.0):.1f} cm of {v._numbers(best[2])}"
        said.append(f"Nearest the {best[1]} came within {near}.")
    hidden = np.asarray(~search.was_seen(spheres).all(axis=1))
    much = float((np.diff(along) * (hidden[1:] | hidden[:-1])).sum())
    if much >= 0.02:
        middle = way.at[np.flatnonzero(hidden)[int(hidden.sum()) // 2]]
        said.append(
            f"On {100 * much:.0f} cm of it, round {v._numbers(middle)}, a part of the hand went "
            "where no look has seen."
        )
    return " ".join(said)


travel = movement(run)
