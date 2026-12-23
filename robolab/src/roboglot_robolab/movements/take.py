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

import math

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements.body import LOST, THERE, Body, Short, movement

LIFT_M_S = 0.1
NOD_M, NOD_M_S, STAYS_N = 0.01, 0.05, 3.0
"""How far down it goes again after the lift, how fast, and what push up on the standing hand,
before or after, says that the thing does not come along. On our practice engine what hung, of 0.05
to 0.9 kg, left 0 to 1 N down on it. What stayed where it was had read as a weight of up to 1.8 kg
on the lift, and pushed up with 4 to 13 N: blocks of 1.5 to 4 kg, a fixed rim, a bar whose far end
was caught."""
TURNED = 0.5
"""Less than this share of the gap at the closing is left where what the pads hold by its wall has
turned until that lies along them. It was so in 5 of 11 such grips that did not hang free, in our
practice flights and on our practice engine, and in none of 23 others, which kept two thirds and
more."""
AGAIN_M, AGAIN_DEG = 0.03, 20.0
"""What counts as the same grip. In our practice flights the next `take` after one that failed went
that near to it in 26 of 70 cases and brought something up in 4 of them, and the others in 17 of
44."""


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
    grips: list[v.Arm] = []
    try:
        said = await _takes(body, p, grips)
    except Short as short:
        raise Short(f"{short}{_again(body, *grips)}") from None
    memory, at = v._memory(body.ctx), grips[0].at
    memory.missed = tuple(one for one in memory.missed if np.linalg.norm(one[0] - at) > AGAIN_M)
    return said


def _again(body: Body, grip: v.Arm | None = None) -> str:
    """That grips like this one have brought nothing up here before, if one has."""
    if grip is None:
        return ""
    memory, shuts = v._memory(body.ctx), matrix(grip.turn)[:, 1]
    alike = 1
    for at, turn in memory.missed:
        near = float(np.linalg.norm(at - grip.at)) <= AGAIN_M
        turned = abs(float(matrix(turn)[:, 1] @ shuts)) < math.cos(math.radians(AGAIN_DEG))
        alike += near and not turned
    memory.missed += ((grip.at, grip.turn),)
    if alike == 1:
        return ""
    return (
        f" That makes {alike} grips here, within {100 * AGAIN_M:.0f} cm and turned alike, that "
        "brought nothing up, and one more seldom does: measure anew what is there now, and take "
        "another part or side of it."
    )


async def _takes(body: Body, p: Params, grips: list[v.Arm]) -> str:
    """The movement. What the arm was as the hand had closed goes into `grips`."""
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
    wide = "something thin" if closed.thin else f"{closed.gap_mm:.0f} mm"
    body.done.append(f"closed {onto} {wide} at {v._numbers(at)}")
    there = await body.lift(p.lift_cm / 100 + NOD_M, speed=LIFT_M_S)
    up = f"{100 * float(body.arm.at[2] - closed.at[2]):.0f} cm"
    grips.append(closed)
    if (why := _empty(body)) is not None:
        raise Short(f"{why}, {up} further up, took {body.took:.1f} s.")
    if not there:
        raise Short(
            f"It does not come along: the hand got no further than {up} up. {_stays(body, closed)}"
        )
    pushed = (await body.still())[2]
    ends = await body.line(body.arm.leaves()[0] - [0.0, 0.0, NOD_M], speed=NOD_M_S)
    pushed = max(pushed, (await body.still())[2] if ends == THERE else body.felt[2])
    if ends == LOST or (closed.holds and not body.arm.holds):  # what is heavy slides on for a while
        await body.let_off()
        v._memory(body.ctx).weight = None
        raise Short(f"It slipped out of the hand after the lift, took {body.took:.1f} s.")
    if ends != THERE or pushed > STAYS_N:
        up = f"up to {pushed:.0f} N push up on the hand after the lift and 1 cm down again"
        raise Short(f"It does not hang free: {up}. {_stays(body, closed)}")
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
    return f"Nothing hangs in the hand, or it is light and thin: {apart}"


def _stays(body: Body, closed: v.Arm) -> str:
    """What may hold it down, and what to do about it."""
    was, now, took = closed.gap_mm, body.arm.gap_mm, f"Took {body.took:.1f} s."
    if now < TURNED * was:
        return (
            "It seems to have turned until its wall lies along the pads, "
            f"{was:.0f} mm apart as they closed and {now:.0f} mm now, and its other side is still "
            "down. It lies elsewhere once they open: open where it is, measure it anew, and take "
            f"it by its wall with the hand leaning as that wall leans. {took}"
        )
    return (
        "The fingers slide on something that stays where it is, or what they hold is too heavy, "
        "stands on something, is caught or rubs on its neighbours. If it has tipped, the side "
        "still down is the heavier one, and it lies elsewhere once they open: open where it is, "
        "measure it anew, and grip it nearer to that side, or something hollow by its wall. "
        f"{took}"
    )


take = movement(run)
