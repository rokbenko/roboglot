"""Set something heavy over a little way, before it has slid out of the hand.

What is heavy slides out of the pads by the second and not by the metre, and at rest it hardly
does: in what others recorded of RoboLab's own arm a box of 1 kg was out of the hand after 1.3 to
2.4 s of moving. So a quick way loses less of it than a careful one. This closes, goes a few
centimetres up, across and down in about a second, and lets go where it stands. The open hand stays
round it, so that the next one can follow from there, and between two of them nothing slides.

On our practice engine, whose hand is as weak as in those recordings, 24 things with a wide head or
end, of 0.5 to 1 kg, stood 25 to 50 cm on after one hop, and after two. A hand that leans brought 16
of them there. Of 20 bars and boxes of 0.6 to 1.1 kg 19 stood after one hop and all after two, 16 by
a hand that leans. What is tall can only be gripped near its top from above, and swings: of 16
boxes 12 to 23 cm high, of 0.7 to 1.6 kg, one hop left 7 standing in their place, two 9 and three
14, and a hand that leans none.

It is for ground of about one height. Every centimetre up and down again is time in the air: 4 cm
high instead of 3 it lost 5 of 49 flat things and not 1 of 88. So over a wall a hand that leans is
the better way (`take`, `carry`)."""

from __future__ import annotations

import asyncio
import math

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import (
    LOST,
    THERE,
    Begin,
    Body,
    Lay,
    Short,
    Where,
    movement,
)
from roboglot_robolab.movements.over import in_the_way

UP_M_S, FALL_M_S = 0.5, 0.4
NEAR_M, DOWN_M_S, HELD_M = 0.006, 0.05, 0.003
"""So near over the height at which it is to stand it is quick, and from there on it goes slowly
until something bears it. What has slid down in the hand stands sooner: an arm that comes to rest by
so much over where it was sent is held up already."""
UNDER_M, HIGH_M = 0.04, 0.05
"""So far under that height it still looks for what it is to stand on. And stopped from below by so
much over it, it stands on something else, and is not let go."""
BESIDE_M = 0.04
"""An arm that ends so far beside its place was held up on the way. It does not know the weight yet
and gives way to it, by up to 1 cm for each kilogram to a side too."""
OVER_M_S = 0.2


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    over_cm: float = Field(3.0, ge=1.0, le=15.0)
    speed: float = Field(v.SPEED_MAX_M_S, ge=0.2, le=v.SPEED_MAX_M_S)


CARD = (
    "Set something over that is too heavy to carry, from where the open hand stands round it: "
    "close, over_cm up, 3 if left out, quickly to x, y, down until it stands, open. The hand stays "
    "round it, so hops chain: 25 cm each at most, 10 for what is tall or over 1 kg. z: the tool "
    "point's height there; left out, as it is now. On ground of about one height; over a wall, "
    "`take` it with lean 30. On the way it feels nothing. Look whether it stands."
)


def _way(at: np.ndarray, top: float, speed: float) -> Lay:
    """Up to that height, level until over the point, and down to it, as the hand is turned."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        start, turn, _ = begin
        corners = np.array([start, [*start[:2], top], [*at[:2], top], at])
        metres = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        ends = np.append(0.0, np.cumsum(metres / [UP_M_S, speed, FALL_M_S]))

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            now = share * ends[-1]
            return np.array([np.interp(now, ends, axis) for axis in corners.T]), turn

        return where, float(metres.sum()), float(ends[-1]) * v.TURN_RAD_S

    return lay


async def run(body: Body, p: Params) -> str:
    if body.arm.closed and not body.arm.holds:
        raise Short("Not moved: the hand is closed on nothing. Open it round the thing first.")
    (start, turn, _), memory = body.arm.leaves(), v._memory(body.ctx)
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    if float(np.linalg.norm((to - start)[:2])) < v.ARRIVED_M:
        raise Short("Not moved: name x, y, the tool point where the thing is to stand.")
    top = max(float(start[2]), float(to[2])) + p.over_cm / 100
    lay = _way(to + NEAR_M * v._Z, top, p.speed)
    await asyncio.to_thread(body.goes_by, [lay], p.speed)  # before anything is gripped
    known = memory.looks, memory.touched, memory.grip
    if not body.arm.closed:
        await body.close()
    if not body.arm.holds:
        raise Short(f"Not moved: the hand closed on nothing, to {body.arm.gap_mm:.0f} mm.")
    wide = "something thin" if body.arm.thin else f"{body.arm.gap_mm:.0f} mm"

    def over(z: float) -> str:
        cm = math.ceil(100 * (z - top) + p.over_cm)
        return f"with over_cm {cm}" if cm <= 15 else "with `take`, lean 30, and `carry`"

    poses = [(at, turn) for at in (start, [*start[:2], top], [*to[:2], top], to)]
    way = [(np.asarray(at), turn) for at, turn in poses]
    if met := await asyncio.to_thread(in_the_way, body, way, over, low=True):
        await body.open()
        memory.looks, memory.touched, memory.grip = known  # it stands where they showed it
        raise Short(f"Not moved: {met}")
    body.done.append(f"closed on {wide}")
    end = await body.way(*lay(body.arm.leaves()), speed=p.speed)
    here = body.arm.at
    went = f"{100 * float(np.linalg.norm((here - start)[:2])):.0f} cm on"
    if end == LOST:
        raise Short(f"What the hand held is gone, {went}.")
    if float(np.linalg.norm((here - to)[:2])) > BESIDE_M:
        raise Short(f"The arm got no further, {went}, at {v._numbers(here)}, and holds there.")
    if end == THERE or here[2] < to[2] + NEAR_M + HELD_M:
        end = await body.seek(to - UNDER_M * v._Z, speed=DOWN_M_S)
        await body.still()
    if end == LOST or not body.arm.holds:
        raise Short(f"What the hand held is gone, {went}.")
    stood = body.arm.at
    over_m, at = float(stood[2] - to[2]), f"with the tool point at {v._numbers(stood)}"
    body.done.append(went)
    if end == THERE:
        raise Short(f"Not let go: nothing stopped it from below, {at}. `set_down` goes on down.")
    if over_m > HIGH_M:
        raise Short(
            f"Not let go: something stopped it from below {at}, still {100 * over_m:.0f} cm over "
            "that height. Go up and past that, or name another z."
        )
    early = f", {1000 * over_m:.0f} mm over that height: it slid down so far, or stands higher"
    body.done.append(f"stood {at}{early if over_m > v.ARRIVED_M else ''}")
    await body.open()
    body.done.append(f"opened to {body.arm.gap_mm:.0f} mm")
    if body.arm.leaves()[0][2] > to[2] + v.ARRIVED_M:  # the pads draw back as they open
        await body.line(np.array([*stood[:2], to[2]]), speed=OVER_M_S)
    said = v._capital(", ".join([*body.done, f"took {body.took:.1f} s"]))
    return f"{said}. The hand is open round it still: look whether it stands."


hop = movement(run)
