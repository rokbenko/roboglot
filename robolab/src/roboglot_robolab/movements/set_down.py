"""Set down what the hand holds, or what hangs on it, and draw back from it.

Down until it stands, still, open, out: each of the four is where plain moves go wrong. In 1,268
releases that others recorded of RoboLab's own arm, 60 of 70 things that stood within 5 mm of their
place and leaned under 5 degrees stayed as they were let go. Of those let go while the hand still
moved it was 23 of 119, and of those pressed on as the hand opened 1 of 7. A finger that stands in
a thing or through it takes it along: with a turn of 45 degrees and more on the spot it came free in
25 of 45 such cases, with less in 26 of 172. What is as wide as the open hand no turn is known to
free, and on our practice engine it jams what has corners."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements.body import (
    BEARS_KG,
    LOST,
    THERE,
    Body,
    Short,
    movement,
    touch,
)

DOWN_M_S = 0.05
NEAR_M, NEAR_M_S = 0.03, 0.2
"""Where the height is known at which it will stand, the hand is this quick until so far over it."""
UNDER_M, OVER_M, HIGH_M = 0.04, 0.01, 0.05
"""So far under that height the hand still looks for what it is to stand on. From so far over it on
the answer says that something touched too early, and from `HIGH_M` on it is not let go: it met
something else, such as the rim of what it is to go into. On our practice engine what came to stand
was stopped at most 2 cm over that height, and what weighs over 600 g slides down by up to 5 cm in
the hand on its way."""
CLEAR_M, CLEAR_M_S, OUT_M_S = 0.03, 0.08, 0.25
"""The fingers leave what stands between them slowly for so far, so as not to draw it along."""


class Params(v._Params):
    z: float | None = None
    down_cm: float = Field(10.0, ge=0.5, le=40.0)
    back_cm: float = Field(8.0, ge=1.0, le=30.0)
    turn: float = Field(0.0, ge=-90.0, le=90.0)


CARD = (
    "Set down what the hand holds: down until something stops it, then still, open, and back along "
    "the fingers by back_cm, 8 if left out. z: the tool point's height when it stands: quickly to "
    "3 cm over it, slowly to 4 cm under it; over 5 cm above it, or in the air, not let go. "
    "Without z slowly, at most down_cm, 10 if left out. What leans over 5 degrees mostly tips: "
    "level it. turn: only where a finger stands in the thing: 45 to 90, the open hand turns."
)


Lays = Callable[[Body, np.ndarray, float], Awaitable[None]]
"""Brings the rest of something down, once an end of it has touched: from where the hand came from,
and to which height."""


async def run(body: Body, p: Params) -> str:
    return await put(body, p)


async def put(body: Body, p: Params, lays: Lays | None = None) -> str:
    """Down until something stops it, and let go of it there, or once `lays` has laid it down."""
    if body.arm.closed and not body.arm.holds:
        raise Short("Not moved: the hand is closed on nothing.")
    wide, (start, turn, _) = body.arm.holds and not body.arm.thin, body.arm.leaves()
    lowest = start[2] - p.down_cm / 100 if p.z is None else p.z - UNDER_M
    if lowest >= start[2]:
        raise Short("Not moved: the tool point is more than 4 cm under this z.")
    end = THERE
    if p.z is not None and start[2] > p.z + NEAR_M:
        near = np.array([*start[:2], p.z + NEAR_M])
        end = await body.line(near, speed=NEAR_M_S, until=touch(near - start))
    if end == THERE:
        here, _, _ = body.arm.leaves()
        end = await body.seek(np.array([*here[:2], lowest]), speed=DOWN_M_S)
    went = max(0.0, 100 * float(start[2] - body.arm.at[2]))
    if end == LOST:
        raise Short(f"What the hand held is gone, {went:z.0f} cm further down.")
    if end == THERE:
        raise Short(f"Not let go: it touched nothing on {went:z.0f} cm down.")
    await body.still()
    if wide and not body.arm.holds:  # what is pressed out as it touches goes by and by
        raise Short(f"What the hand held is gone, {went:z.0f} cm further down.")
    stood, out, back = body.arm.at, matrix(turn)[:, 0], p.back_cm / 100
    at = f"with the tool point at {v._numbers(stood)}"
    over = 0.0 if p.z is None else float(stood[2] - p.z)
    if over > HIGH_M and lays is None:
        raise Short(
            f"Not let go: something stopped it from below {at}, {went:z.0f} cm down and still "
            f"{100 * over:z.0f} cm over that z. Go up and past that; or `lay_down`, if an end of "
            "it hangs; or leave z out, if it is to stand there."
        )
    early = f", {100 * over:z.0f} cm over that z" if over >= OVER_M else ""
    body.done.append(f"it was stopped from below {at}, {went:z.1f} cm down{early}")
    if lays is not None and p.z is not None and over >= OVER_M:
        await lays(body, start, p.z)
        stood = body.arm.at
    spun = multiply(turned(out, math.radians(p.turn)), turn)
    body.goes(stood, spun)  # both before the thing is let go of
    body.goes(stood - back * out, spun)
    await body.open()
    body.done.append(f"opened to {body.arm.gap_mm:z.0f} mm")
    here, _, _ = body.arm.leaves()
    if p.turn:
        if await body.line(here, spun, speed=OUT_M_S) != THERE:
            raise Short("The open hand could not turn all the way.")
        body.done.append(f"turned {p.turn:g} degrees")
    ways = ((min(CLEAR_M, back), CLEAR_M_S), (back, OUT_M_S))
    for far, speed in ways:  # a wall beside may hold a finger up at first: the end counts
        end = await body.line(here - far * out, speed=speed)
    came = 100 * float((here - body.arm.at) @ out)
    said = v._capital(", ".join([*body.done, f"drew back {came:z.0f} cm"]))
    hung = await body.bears_kg()
    if hung or end != THERE:
        body.done.clear()
        left = f"and about {hung:.1f} kg still hangs on the hand" if hung else "and got no further"
        raise Short(f"{said}, {left}.")
    light = f"Nothing of {1000 * BEARS_KG:.0f} g or more hangs on the hand"
    now = "whether it stands" if lays is None else "how it lies"
    return f"{said}, took {body.took:.1f} s. {light}: look {now}."


set_down = movement(run)
