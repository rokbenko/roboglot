"""Lay down something long that hangs from the hand with an end down.

What is gripped beside its balance turns between the pads on its way up, until an end of it hangs.
That end touches first, 7 to 16 cm before the rest lies on our practice engine: what was let go of
there came to lie 10 to 20 cm beside its place. So the end stays where it touched and the hand goes
down round it, the thing turning back between the pads, until it lies.

It is a movement of its own because the arm cannot tell such an end from the rim of what something
is to go into: both push up from below and from beside. Who has seen that it hangs says so."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from functools import partial
from typing import Any

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import set_down
from roboglot_robolab.movements.body import LOST, Body, Place, Short, _one, call, movement, touch
from roboglot_robolab.movements.over import loaded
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
ASIDE_M = 0.05
"""The hand goes no farther aside than it is from the end that has touched, and this. In our
practice flights it went up to 19 cm so, and once 26, with something 19 cm long that slid along."""
TELLS_STEPS = 6
"""So many steps after its fingers have run shut the wrist tells whether something thin is left."""
ACROSS_M, UNEVEN_M, CELL_M, FEW = 0.025, 0.025, 0.02, 4
"""The strip on which it comes to lie is so wide to both sides, and level where what stands highest
in each piece of it that a look shows, so long, goes up and down by no more. In our practice flights
something long that was laid down across something round slid off the table with it."""
HANGS_M = 0.02
"""From how far on its lower end is under the hand, or to a side of it, for sure."""


class Params(v._Params):
    z: float
    back_cm: float = Field(8.0, ge=1.0, le=30.0)
    anyway: bool = False


CARD = (
    "Lay down something long that hangs from the hand with an end down, as a look shows: down "
    "until that end touches, then round it, the thing turning between the fingers, until it lies "
    "along the hand's yaw; back over its place, open, and back along the fingers by back_cm, 8 if "
    "left out. z: the tool point's height when it lies; over 5 cm above it, not let go. Only onto "
    "what is level for its whole length, unless anyway. Not for what hangs level."
)


async def run(body: Body, p: Params) -> str:
    # in a thread, so that a heartbeat need not wait for the sums
    if why := await asyncio.to_thread(_uneven, body):
        if not p.anyway:
            raise Short(
                f"Not moved: by the looks {why}. Turn the hand by yaw, or go to where it is level. "
                "With anyway true it goes there even so."
            )
        body.shown = why
    lays = partial(_round, given=p.model_dump(exclude={"z", "anyway"}, exclude_unset=True))
    downs = set_down.Params.model_validate(p.model_dump(exclude={"anyway"}))
    return await set_down.put(body, downs, lays)


def _uneven(body: Body) -> str:
    """Why the place where it comes to lie is not level, by the looks so far, or nothing: along the
    hand's yaw, with the end that hangs to the side to which it leans, or to either side where
    nobody can tell."""
    if not body.arm.holds or (load := loaded(body)) is None:
        return ""
    at, turn, _ = body.arm.leaves()
    own = at + load.at[load.hand :] @ matrix(turn).T
    if len(own) < FEW:
        return ""
    low, high = own[np.argmin(own[:, 2])], own[np.argmax(own[:, 2])]
    down, up = float(np.linalg.norm(low - at)), float(np.linalg.norm(high - at))
    leans = _one(np.cross([0.0, 0.0, 1.0], matrix(turn)[:, 1]))
    aside, sides = float((low - at) @ leans), [-1.0, 1.0]
    if at[2] - low[2] < HANGS_M:  # no look since it hangs: either end may
        down = up = max(down, up)
    elif abs(aside) > HANGS_M:
        sides = [math.copysign(1.0, aside)]
    off = load.points - at
    on, across = off @ leans, off @ np.array([-leans[1], leans[0], 0.0])
    under = np.zeros(len(on), dtype=bool)
    for side in sides:
        under |= (side * on > -up) & (side * on < down)
    under &= (np.abs(across) < ACROSS_M) & (off[:, 2] < 0.0)
    cells, z = np.rint(on[under] / CELL_M).astype(int), load.points[under, 2]
    tops = {int(cell): float(z[cells == cell].max()) for cell in np.unique(cells)}
    if len(tops) < FEW or max(tops.values()) - min(tops.values()) <= UNEVEN_M:
        return ""
    x, y, _ = at + CELL_M * max(tops, key=lambda cell: tops[cell]) * leans
    return (
        f"the place under it, along its yaw, is not level: it goes from z {min(tops.values()):.2f} "
        f"up to {max(tops.values()):.2f}, at ({x:.2f}, {y:.2f})"
    )


async def _round(body: Body, start: np.ndarray, z: float, *, given: dict[str, Any]) -> None:
    """Go down round the end that has touched, and draw the thing back to its place.

    Which way the thing leans, the push says that comes up along it: first of a hand that presses
    and stands, then of one that goes. So the way ends where something bears the thing or the hand
    comes no lower. Drawn back to under where the hand came from, it comes to lie as if it had hung
    level. What pushes straight up no more than 5 cm over the height that is given, stands or lies
    already, and is left as it is. What ends higher than that is not let go of, as `set_down` has
    it: it does not turn between the fingers and still stands, or something else is under it.
    `given`: how the call was to let go of it, for the one that does so there."""
    met, turn, _ = body.arm.leaves()
    up, shuts = np.array([0.0, 0.0, 1.0]), matrix(turn)[:, 1]
    leans = _one(np.cross(up, shuts))
    weight = v._memory(body.ctx).weight
    firm_n = FIRM_N + (weight[1] if weight else 0.0)
    push: np.ndarray = np.zeros(3)
    count, side, slant, far, slides = 0, 0.0, 0.0, math.inf, False
    heights: deque[float] = deque(maxlen=RESTS_STEPS + 1)

    def onto(body: Body) -> Place | None:
        nonlocal push, count, side, slant, far, slides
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
        if slides := bool(side) and abs(float((at - met) @ leans)) > far + ASIDE_M:
            return None
        pace = DOWN_M_S if low else LAY_M_S
        slant = max(0.0, slant - pace * body.step_s / far)
        way = pace * (side * math.sin(slant) * leans - math.cos(slant) * up)
        # From where the hand is, so that no push piles up, but in the plane in which it leans.
        here = at + body.step_s * way - float((at - met) @ shuts) * shuts
        return Place(here, turn, way, np.zeros(3))

    if await body.led(onto) == LOST:
        for _ in range(TELLS_STEPS):
            await body.still()
        if not body.arm.holds:  # let go of it all the same: something thin may be left, and lie
            body.done.append("the fingers ran shut on the way round, so it may have slid out")
            return
    lies = body.arm.at
    if (over := float(lies[2]) - z) > HIGH_M:
        why = "What it holds still stands on its end, or something else is under it"
        if slides:
            aside = 100 * abs(float((lies - met) @ leans))
            why = (
                f"The end that touched slides along with the hand, which went {aside:.0f} cm aside"
            )
        lets_go = call("set_down", z=round(float(lies[2]), 3), **given)
        raise Short(
            f"Not let go: the hand came no lower than {v._numbers(lies)}, still {100 * over:.0f} "
            f"cm over that z. {why}: look. {lets_go} lets go of it there, and what stands tips "
            "over. Else go up again."
        )
    if (down := float(met[2] - lies[2])) < OVER_M:
        return
    body.done.append(f"laid down on {100 * down:z.0f} cm more")
    back = np.array([*start[:2], lies[2] + OFF_M])
    if (aside := float(np.linalg.norm((start - lies)[:2]))) > OVER_M:
        end = await body.line(back, speed=BACK_M_S, until=touch((back - lies) * [1, 1, 0]))
        drawn = 100 * (aside - float(np.linalg.norm((start - body.arm.at)[:2])))
        said = f"drawn back {drawn:z.0f} of the {100 * aside:z.0f} cm it had gone aside"
        slid = ", where it slid out of the hand and lies" if end == LOST else ""
        body.done.append(said + slid)
        if end != LOST:
            here, _, _ = body.arm.leaves()
            await body.seek(here - 2 * OFF_M * up, speed=DOWN_M_S)
        await body.still()


lay_down = movement(run)
