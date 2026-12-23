"""Take something: straight in, close, a little up, and say whether it hangs in the hand.

A move into a grip pushes with all it has where a finger comes down on the thing and not beside it,
shoves it or tips it over, and then closes on nothing. This one ends at the first touch on the way
in, with the hand still open and the thing still where it was. After the grip it lifts and weighs,
since fingers that have stopped say little: some stop on nothing until the arm moves.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import (
    THERE,
    TOUCH_N,
    TOUCHED,
    Body,
    Short,
    movement,
    touch,
)

NEAR_M = 0.006
"""A touch so near to its point is no reason not to close: the tips stand on what the thing stands
on, or the palm on its top."""
LIFT_M_S = 0.1


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    lift_cm: float = Field(3.0, ge=1.0, le=20.0)
    speed: float = Field(0.06, ge=v.SPEED_MIN_M_S, le=0.2)
    newtons: float = Field(TOUCH_N, ge=2.0, le=30.0)


CARD = (
    "Take what is between the fingers once the tool point is at x, y, z: straight in with the open "
    "hand as it is turned, close, and lift_cm straight up, 3 if left out. At a touch on the way in "
    "it stops, still open: a finger came down on something. speed in: 0.02 to 0.2, 0.06 if left "
    "out. newtons: how hard a touch is, 5. Done only if something hangs in the hand after the "
    "lift, and says how wide and heavy it is. A look tells whether it is the right one."
)


async def run(body: Body, p: Params) -> str:
    if body.arm.closed:
        raise Short("Not moved: the hand is closed. Open it first, where nothing is in its way.")
    start, _, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    if (far := float(np.linalg.norm(to - start))) > v.ARRIVED_M:
        way = (to - start) / far
        end = await body.line(to, speed=p.speed, until=touch(way, p.newtons))
        left = float((to - body.arm.at) @ way)
        if end != THERE and left > NEAR_M:
            hard = f" with {-float(body.felt @ way):.0f} N" if end == TOUCHED else ""
            raise Short(
                f"Not closed: something stands against the hand{hard}, {100 * left:.1f} cm before "
                f"the point, at {v._numbers(body.arm.at)}, took {body.took:.1f} s. The hand is "
                "still open."
            )
    at = body.arm.at
    await body.close()
    closed = body.arm
    onto = "on" if closed.holds else "to"
    body.done.append(f"closed {onto} {closed.gap_mm:.0f} mm at {v._numbers(at)}")
    there = await body.lift(p.lift_cm / 100, speed=LIFT_M_S)
    arm, bears, took = body.arm, body.bears(), f"took {body.took:.1f} s"
    up = 100 * float(arm.at[2] - closed.at[2])
    if not (bears or (arm.holds and arm.gap_mm <= v.OPEN_MM)):
        thin = "" if body.joint or arm.holds else ", or something thinner than the reading can tell"
        raise Short(
            f"Nothing hangs in the hand{thin}: {up:.0f} cm further up its fingers are "
            f"{arm.gap_mm:.0f} mm apart, {took}."
        )
    if not there:
        raise Short(f"The hand came only {up:.1f} of {p.lift_cm:g} cm up with it, {took}.")
    weighs = bears or ("weighs under 100 g" if body.joint else None)
    said = [*body.done, f"lifted {p.lift_cm:g} cm", v._slipped(closed, arm), weighs, took]
    return v._capital(", ".join(filter(None, said))) + "."


take = movement(run)
