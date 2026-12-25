"""Lay down something long that hangs from the hand with an end down.

What is gripped beside its balance turns between the pads on its way up, until an end of it hangs.
That end touches first, 7 to 16 cm before the rest lies on our practice engine: what was let go of
there came to lie 10 to 20 cm beside its place. So the end stays where it touched and the hand goes
down round it, the thing turning back between the pads, until it lies.

It is a movement of its own because the arm cannot tell such an end from the rim of what something
is to go into: both push up from below and from beside. Who has seen that it hangs says so."""

from __future__ import annotations

import math
from collections import deque
from functools import partial

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import set_down
from roboglot_robolab.movements.body import LOST, Body, Place, Short, _one, call, movement, touch
from roboglot_robolab.movements.set_down import DOWN_M_S, HIGH_M, OVER_M, UNDER_M

LAY_M_S, LOW_M, BACK_M_S, OFF_M = 0.08, 0.015, 0.12, 0.004
"""How fast the hand goes round the end, until so far over the height that is given; and how fast it
then draws the thing back to its place, so much higher than it lay, not to press on it."""
PROBE_M, PROBE_STEPS = 0.008, 6
"""It presses so far on the end that has touched and stands so long, to feel how the thing leans."""
KNOWN_N, SHARE, TRUST = 2.0, 0.35, 0.15
"""From how many newtons on a push has a side; what a new reading counts in the mean of them; and
what that mean counts against the way the hand has gone round the end."""
STANDS_M, UPRIGHT = 0.05, math.radians(80)
"""What touches less than so far over the height that is given may stand or lie already: then it
pushes straight up, or as good as that."""
FIRM_N, RESTS_M, RESTS_STEPS = 10.0, 0.002, 9
"""It lies where it bears so much and the weight of what the hand holds besides, or where the hand
comes no lower than so in so many steps."""


class Params(v._Params):
    z: float
    back_cm: float = Field(8.0, ge=1.0, le=30.0)


CARD = (
    "Lay down something long that hangs from the hand with an end down, as a look shows: quickly "
    "down until that end touches, then round it, the thing turning between the fingers, until it "
    "lies; back over its place, open, and back along the fingers by back_cm, 8 if left out. z: the "
    "tool point's height when it lies; over 5 cm above it, not let go. Its whole length needs room "
    "there. Not for what hangs level, nor over a rim: it would be tipped over that."
)


async def run(body: Body, p: Params) -> str:
    lets_go = call("set_down", **p.model_dump(exclude={"z"}, exclude_unset=True))
    lays = partial(_round, lets_go=lets_go)
    return await set_down.put(body, set_down.Params.model_validate(p.model_dump()), lays)


async def _round(body: Body, start: np.ndarray, z: float, *, lets_go: str) -> None:
    """Go down round the end that has touched, and draw the thing back to its place.

    Which way the thing leans, the push says that comes up along it: first of a hand that presses
    and stands, then of one that goes. So the way ends where something bears the thing or the hand
    comes no lower. Drawn back to under where the hand came from, it comes to lie as if it had hung
    level. What pushes straight up no more than 5 cm over the height that is given, stands or lies
    already, and is left as it is. What ends higher than that is not let go of, as `set_down` has
    it: it does not turn between the fingers and still stands, or something else is under it."""
    met, turn, _ = body.arm.leaves()
    up, shuts = np.array([0.0, 0.0, 1.0]), matrix(turn)[:, 1]
    leans = _one(np.cross(up, shuts))
    weight = v._memory(body.ctx).weight
    firm_n = FIRM_N + (weight[1] if weight else 0.0)
    push: np.ndarray = np.zeros(3)
    count, side, slant, far = 0, 0.0, 0.0, math.inf
    heights: deque[float] = deque(maxlen=RESTS_STEPS + 1)

    def onto(body: Body) -> Place | None:
        nonlocal push, count, side, slant, far
        at, count = body.arm.at, count + 1
        if count <= PROBE_STEPS:
            push = push + (body.felt - push) * (0.5 if count > PROBE_STEPS - 2 else 1.0)
            return Place(met - min(1.0, count / 3) * PROBE_M * up, turn, np.zeros(3), np.zeros(3))
        push = push + SHARE * (body.felt - push)
        aside, along = float(push @ leans), float(push[2])
        seen = math.atan2(max(0.0, along), abs(aside))
        known = along > KNOWN_N
        if known and not side:  # now it knows which way the thing leans
            if count == PROBE_STEPS + 1 and seen > UPRIGHT and at[2] < z + STANDS_M:
                return None
            side, slant = math.copysign(1.0, aside), seen
            far = max(at[2] - z, OVER_M) / math.sin(slant)
        elif known:
            seen = seen if aside * side > 0 else math.pi / 2
            slant += TRUST * (min(seen, slant + 0.5) - slant)
        heights.append(float(at[2]))
        rests = len(heights) > RESTS_STEPS and heights[0] - min(heights) < RESTS_M
        low, pushed = at[2] < z + LOW_M, along if at[2] > z + LOW_M else float(body.felt[2])
        if rests or (pushed > firm_n and at[2] < z + STANDS_M) or at[2] <= z - UNDER_M:
            return None
        pace = DOWN_M_S if low else LAY_M_S
        slant = max(0.0, slant - pace * body.step_s / far)
        way = pace * (side * math.sin(slant) * leans - math.cos(slant) * up)
        # From where the hand is, so that no push piles up, but in the plane in which it leans.
        here = at + body.step_s * way - float((at - met) @ shuts) * shuts
        return Place(here, turn, way, np.zeros(3))

    if await body.led(onto) == LOST:
        raise Short("What the hand held is gone as it was laid down.")
    lies = body.arm.at
    if (over := float(lies[2]) - z) > HIGH_M:
        raise Short(
            f"Not let go: the hand came no lower than {v._numbers(lies)}, still {100 * over:.0f} "
            "cm over that z. What it holds still stands on its end, or something else is under it: "
            f"look. {lets_go} lets go of it there, and what stands tips over. Else go up again."
        )
    if (down := float(met[2] - lies[2])) < OVER_M:
        return
    body.done.append(f"laid down on {100 * down:z.0f} cm more")
    back = np.array([*start[:2], lies[2] + OFF_M])
    if (aside := float(np.linalg.norm((start - lies)[:2]))) > OVER_M:
        end = await body.line(back, speed=BACK_M_S, until=touch((back - lies) * [1, 1, 0]))
        drawn = 100 * (aside - float(np.linalg.norm((start - body.arm.at)[:2])))
        said = f"drawn back {drawn:.0f} of the {100 * aside:z.0f} cm it had gone aside"
        slid = ", where it slid out of the hand and lies" if end == LOST else ""
        body.done.append(said + slid)
        if end != LOST:
            here, _, _ = body.arm.leaves()
            await body.seek(here - 2 * OFF_M * up, speed=DOWN_M_S)
        await body.still()


lay_down = movement(run)
