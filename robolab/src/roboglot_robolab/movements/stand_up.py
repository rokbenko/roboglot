"""Stand up what lies, round the foot of its far end, which stays on what it lies on.

What is gripped near one end and lifted hangs askew: its weight turns it between the pads by any
part of the way. In 23 such lifts that others recorded of RoboLab's own arm its middle came to hang
within 20 degrees of straight below in 5, 20 to 45 off in 7, and further off in 11. Set down like
that, it falls over. And a hand that turns by 90 degrees to right it runs out of wrist where it
points straight away from the robot or back to it.

So it is not lifted. The hand goes round the far end's lower edge and turns with the thing, so that
nothing has to turn between the pads, and that end stays where it was. Where the wrist has no way,
the hand turns about the upright line through that foot as well, by as little as it needs: what
stands is the same whichever way it was turned.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from itertools import product

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import angle_between, matrix, multiply, turned
from roboglot_robolab.movements import set_down
from roboglot_robolab.movements.body import (
    LOST,
    THERE,
    Body,
    Lay,
    Short,
    Where,
    movement,
    straight,
    touch,
)
from roboglot_robolab.movements.swing import NEAR_DEG

ROUND_M_S, MOST_N = 0.12, 40.0
"""How fast the hand goes round, and what push on it ends that."""
RISES_M = 0.01
"""How much higher the whole of it is at the end of the way, so that an end named too near by as
much is not pressed on the ground. Then it is set down."""
STANDS_N, STANDS_S = 2.0, 0.33
"""So much push from below is the ground: what hangs only lightly in the hand slides up in it and
never pushes with the 5 N of a touch. And it may stand before the way down begins, so that no push
is new there: what hangs pulls the hand down, so one that is pushed up for so long holds something
that stands. If that is wrong once, it is let go 1 cm over the ground. On our practice engine 11 of
19 stood by then. With the touch alone the hand slid down along 6 of them by 2 to 5 cm, and at 5 it
would have said that it touched nothing."""
GROUND_N, GIVES_M = 8.0, 0.04
"""An end that was named too near is pressed on the ground on the way. From so much push up on the
hand it gives way to that, by so far at the most."""
LEAST_M = 0.04
"""An end nearer than so to the tool point is not the far one, or there is no room between it and
the tool point for a level hand, which is 7 cm thick."""
WALL = 0.5
"""Pads that close on a line steeper than 30 degrees have a wall between them and not the thing: it
lies along them, so it is upright once the fingers point straight down."""
SPINS = (0, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120)
"""By how many degrees the hand turns about the upright line on its way, in the order in which they
are tried. By the kinematics alone, for things 8 and 20 cm long that lie in eight directions at
four places of a table, one of them went in 128 of 128 holds from above: none was needed in 67, 30
in 27, 45 or 60 in 23, more in 11."""
MORE_M, UNDER_M = 0.10, 0.02
"""Turns aside from which the arm could draw back by so much more, and with its wrist no further
under the hand than so, go before the others. What stands there pushes the arm a little off what was
reckoned: with 4 cm more or none, 2 of 60 flights on our practice engine ended with an arm that
could not draw back and held on to what stood already. And under a hand that ends level and low the
wrist would be in the ground: by the kinematics in 4 of 127 holds, and with another turn aside in
none."""


class Params(v._Params):
    x: float
    y: float
    z: float
    back_cm: float = Field(8.0, ge=1.0, le=30.0)


CARD = (
    "Stand up what lies. Close on it first, near the end that is to be up: across it from straight "
    "above, or on the upper wall of something hollow, one pad in the opening. x, y, z: the foot, "
    "its other end, low, 4 cm or more off. The hand goes round that, turning with it, sets it "
    "down, opens and goes back by back_cm, 8 if left out. It stops at 40 N, still holding. From "
    "above it ends level, beyond the foot: leave room there. Look whether it stands."
)


class _Up:
    """The way round the foot, and how the hand comes out of it."""

    def __init__(self, body: Body, foot: np.ndarray) -> None:
        self.at, self.turn, _ = body.arm.leaves()
        self.foot, off = foot, (self.at - foot) * [1.0, 1.0, 0.0]
        self.far = float(np.linalg.norm(off))
        self.line = np.cross(v._Z, off / max(self.far, 1e-6))
        upright, _ = body.level() or (self.turn, None)  # a lean for what is heavy makes no wall
        ahead, shuts = matrix(self.turn)[:, 0], matrix(upright)[:, 1]
        wall = abs(float(shuts[2])) > WALL
        self.whole = math.acos(float(np.clip(-ahead[2], -1.0, 1.0))) if wall else math.pi / 2

    def pose(self, spin: float) -> Where:
        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            by = multiply(turned(v._Z, spin * share), turned(self.line, -self.whole * share))
            at = self.foot + matrix(by) @ (self.at - self.foot) + share * RISES_M * v._Z
            return at, multiply(by, self.turn)

        return where

    def lay(self, spin: float) -> Lay:
        where = self.pose(spin)
        points = np.array([where(share)[0] for share in np.linspace(0.0, 1.0, 25)])
        metres = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        return lambda _: (where, metres, self.whole + abs(spin))

    def finds(self, body: Body, back: float) -> float:
        """The least turn about the upright line with which the arm can go all of the way, down to
        the ground and back from there, radians."""
        refused: v._No | None = None
        for well, degrees in product((True, False), SPINS):
            spin = math.radians(degrees)
            at, turn = self.pose(spin)(1.0)
            low = at - (RISES_M + 0.01) * v._Z
            out = low - (back + well * MORE_M) * matrix(turn)[:, 0]
            ways = self.lay(spin), straight(low, turn), straight(out, turn)
            try:
                _, _, q = body.goes_by(ways, ROUND_M_S)
            except v._No as no:
                refused = refused or no
                continue
            wrist, _, hand = kinematics.link_points(q)[5:, 2] if body.joint else np.zeros(3)
            if not well or wrist > hand - UNDER_M:
                return spin
        assert refused is not None
        raise refused


async def run(body: Body, p: Params) -> str:
    if not body.arm.closed or not body.arm.holds:
        raise Short("Not moved: the hand holds nothing. Close it near the end that is to be up.")
    foot = np.array([p.x, p.y, p.z])
    way = _Up(body, foot)
    if way.far < LEAST_M or way.at[2] < foot[2]:
        raise Short(
            f"Not moved: that point is {100 * way.far:.0f} cm beside the tool point and "
            f"{100 * (way.at[2] - foot[2]):.0f} cm under it. It is to be the lower edge of the end "
            f"that stays down, {100 * LEAST_M:.0f} cm or more beside."
        )
    try:
        spin = await asyncio.to_thread(way.finds, body, p.back_cm / 100)
    except v._No as no:
        raise Short(f"Not moved: the arm cannot go round that from here: {no.wrong}.") from None
    begun, up = body.arm, 0.0

    def gives(body: Body) -> bool:
        nonlocal up
        over = max(0.0, float(body.felt[2]) - GROUND_N)
        up = min(GIVES_M, up + float(body.yields(over * v._Z)[2]) / 2)
        body.aside = up * v._Z
        return False

    lay = way.lay(spin)(body.arm.leaves())
    end = await body.way(*lay, speed=ROUND_M_S, until=gives, most_n=MOST_N)
    whole, turns = math.degrees(way.whole), angle_between(way.turn, way.pose(spin)(1.0)[1])
    gone = whole * angle_between(begun.turn, body.arm.turn) / turns
    if end == LOST:
        raise Short(f"What the hand held is gone, {gone:.0f} of {whole:.0f} degrees round.")
    if end != THERE and whole - gone > NEAR_DEG:  # so near the end it is the ground that pushes
        hard = float(np.linalg.norm(body.felt))
        raise Short(
            f"Stopped {gone:.0f} of {whole:.0f} degrees round, with {hard:.0f} N: something is in "
            "the way of the hand or of the thing, and it is still held."
        )
    aside = f", turning {abs(math.degrees(spin)):.0f} degrees aside" if spin else ""
    body.done.append(f"went {whole:.0f} degrees round its foot{aside}")
    stood = float(way.pose(spin)(1.0)[0][2]) - RISES_M + up
    down = set_down.Params.model_validate({"z": stood, "back_cm": p.back_cm})
    met, ups = touch(-v._Z, STANDS_N), deque[float](maxlen=round(STANDS_S / body.step_s))

    def stands(body: Body) -> bool:
        ups.append(float(body.felt[2]))
        return met(body) or (len(ups) == ups.maxlen and float(np.median(ups)) > STANDS_N)

    # What `take` lifted before stays on top of that, and what has turned in the hand hangs higher.
    under = set_down.DOWN_CM / 100 - RISES_M
    return await set_down.put(body, down, by=stands, under=under)


stand_up = movement(run)
