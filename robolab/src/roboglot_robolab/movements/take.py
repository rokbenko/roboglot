"""Take something: straight in, close, a little up, and say whether it hangs in the hand.

Fingers that have stopped say little. Some stop on nothing until the arm moves, and some slide up on
a thing that stays where it is, and the arm feels a weight as they do. So after the grip it lifts,
weighs, and goes a centimetre down again: what hangs goes along, and what does not pushes up.

Something in the way in is told, and is no reason not to close. Of 4,393 closings on a thing that
others recorded of RoboLab's own hand 301 came after a push of 5 N and more with over 6 mm still to
go, and 158 of them held; no harder push parted good ones from bad. Where they failed, they left the
thing no worse than the others that did.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import LOST, THERE, Body, Short, movement

LIFT_M_S = 0.1
NOD_M, NOD_M_S, STAYS_N = 0.01, 0.05, 3.0
"""How far down it goes again after the lift, how fast, and what push up on the standing hand,
before or after, says that the thing does not come along. On our practice engine what hung, of 0.05
to 0.9 kg, left 0 to 1 N down on it. What stayed where it was had read as a weight of up to 1.8 kg
on the lift, and pushed up with 4 to 13 N: blocks of 1.5 to 4 kg, a fixed rim, a bar whose far end
was caught."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    lift_cm: float = Field(3.0, ge=3.0, le=20.0)
    speed: float = Field(0.1, ge=v.SPEED_MIN_M_S, le=0.2)


CARD = (
    "Take what is between the fingers with the tool point at x, y, z: straight in with the open "
    "hand as it is turned, to there or until something stops it, close, and lift_cm straight up, 3 "
    "to 20, 3 if left out. speed in: 0.02 to 0.2, 0.1 if left out. Done only if something hangs "
    "free in the hand: it says how wide and heavy, and how far short the hand was. Look if it is "
    "the right one. Not for what is fixed, as a handle is: the lift draws the hand off."
)


async def run(body: Body, p: Params) -> str:
    if body.arm.closed:
        raise Short("Not moved: the hand is closed. Open it first, where nothing is in its way.")
    start, _, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start)) > v.ARRIVED_M
    if far and await body.line(to, speed=p.speed) != THERE:
        left = 100 * float(np.linalg.norm(to - body.arm.at))
        body.done.append(f"something stopped it {left:.1f} cm before the point")
    at = body.arm.at
    await body.close()
    closed = body.arm
    onto = "on" if closed.holds else "to"
    body.done.append(f"closed {onto} {closed.gap_mm:.0f} mm at {v._numbers(at)}")
    there = await body.lift(p.lift_cm / 100 + NOD_M, speed=LIFT_M_S)
    up = f"{100 * float(body.arm.at[2] - closed.at[2]):.0f} cm"
    if (why := _empty(body)) is not None:
        raise Short(f"{why}, {up} further up, took {body.took:.1f} s.")
    if not there:
        raise Short(f"It does not come along: the hand got no further than {up} up. {_stays(body)}")
    pushed = (await body.still())[2]
    ends = await body.line(body.arm.leaves()[0] - [0.0, 0.0, NOD_M], speed=NOD_M_S)
    pushed = max(pushed, (await body.still())[2] if ends == THERE else body.felt[2])
    if ends == LOST or (closed.holds and not body.arm.holds):  # what is heavy slides on for a while
        await body.let_off()
        v._memory(body.ctx).weight = None
        raise Short(f"It slipped out of the hand after the lift, took {body.took:.1f} s.")
    if ends != THERE or pushed > STAYS_N:
        up = f"up to {pushed:.0f} N push up on the hand after the lift and 1 cm down again"
        raise Short(f"It does not hang free: {up}. {_stays(body)}")
    weighs = body.bears() or ("weighs under 200 g" if body.joint else None)
    took = f"took {body.took:.1f} s"
    said = [*body.done, f"lifted {p.lift_cm:g} cm", v._slipped(closed, body.arm), weighs, took]
    return v._capital(", ".join(filter(None, said))) + "."


def _empty(body: Body) -> str | None:
    """Why nothing seems to hang in the hand."""
    arm = body.arm
    apart = f"its fingers are {arm.gap_mm:.0f} mm apart"
    if body.bears() or (arm.holds and arm.gap_mm <= v.OPEN_MM):
        return None
    if arm.holds:
        return f"Nothing of 200 g or more hangs in the hand: {apart}, as wide as open"
    return f"Nothing hangs in the hand, or it is light and under 3 mm thin: {apart}"


def _stays(body: Body) -> str:
    return (
        "The fingers slide on something that stays where it is, or what they hold is too heavy, "
        "stands on something, is caught or rubs on its neighbours. If it has tipped, its heavier "
        "side is the one still down, and it lies elsewhere now: measure it again, and grip nearer "
        f"to that side. Took {body.took:.1f} s."
    )


take = movement(run)
