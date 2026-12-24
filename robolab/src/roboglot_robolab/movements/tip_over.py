"""Tip something over that cannot be gripped where it balances, or up on its side.

What stands tall is held from above only near its top, since the palm is on it before the pads are
at its middle. There something heavy slides out of them, whether the hand leans or not. Once it lies
on its side the same hand closes on it right where it balances. And what lies flat is often too wide
for the hand, and on its narrow side it is not.

That takes no grip, only a push at one side: the thing turns about the lower edge of its other side,
and once its middle is over that it goes on by itself. So all that has to be named is that edge.
About which line to go, which way round and how far follow from where the hand is. A pilot that had
to name them all to `swing` went down into the table in 3 of 20 calls of one flight.

On our practice engine a box of 1 kg, 18 cm high and among other things, came to its place behind a
wall of 19 cm in 7 of 12 tries that began so, and in 1 of 12 by hops. The five fell off the table or
against what stood there: where it falls has to be free. What lies flat is carried up by nothing but
what rubs at its side, so that takes a push of more than its weight. The same box, 9 cm wide and
4 high as it lay, stayed as it was in 6 of 6 tries with 5 and 8 N, and came up in 3 of 3 with 12.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements import swing
from roboglot_robolab.movements.body import FINGER_M, THERE, Body, Short, movement

FEELS_M_S, FEELS_N = 0.05, 2.0
"""How it comes up to the side. What stands is moved by little more than that, high up."""
THIN_M = FINGER_M + 0.005
"""An edge so near behind the tool point at the touch is on the side that was touched, and not on
the other one: the shut hand reaches a finger's thickness ahead of its tool point. What stands as
high as the palm meets that first, 3 to 4 cm ahead. So the answer says how far it was, for a pilot
who knows how wide the thing is."""
MOST_N = 25.0
"""At this push it gives up, or at twice what it is to press with, where that is more."""
PAST_DEG = 10.0
"""Where the place that it pushes is straight over the edge, the middle of the thing, which is
higher or as high, is over it or past it. And so much further it goes for what is not even."""


class Params(v._Params):
    x: float
    y: float
    z: float
    degrees: float | None = Field(None, ge=10.0, le=120.0)
    press_n: float = Field(5.0, ge=2.0, le=40.0)


CARD = (
    "Tip over what stands, or up on its side what lies, by a push. First bring the hand, straight "
    "down, beside it: high up at what stands, just over the table at what lies. It shuts, goes "
    "level towards x, y, z, the lower edge of the thing's other side, until it touches, and then "
    "round that edge as far as that takes, or degrees. press_n: 5 if left out, and 12 for each "
    "kilogram of what lies. What falls needs its height free behind that edge. Look after."
)


async def run(body: Body, p: Params) -> str:
    if body.arm.holds:
        raise Short("Not moved: the hand holds something. Put that down first.")
    start, _, _ = body.arm.leaves()
    edge = np.array([p.x, p.y, p.z])
    way = (edge - start) * [1.0, 1.0, 0.0]
    far = float(np.linalg.norm(way))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the hand is over that edge. Begin beside the thing's near side.")
    way /= far
    if not body.arm.closed:
        await body.close()
        if body.arm.holds:
            raise Short(f"Not moved on: the hand closed on something, {body.arm.gap_mm:.0f} mm.")
        start, _, _ = body.arm.leaves()
    end = await body.seek(np.array([*edge[:2], start[2]]), speed=FEELS_M_S, newtons=FEELS_N)
    at = body.arm.at
    if end == THERE:
        went = 100 * float(np.linalg.norm(at - start))
        raise Short(
            f"Felt no push of {FEELS_N:g} N on {went:.0f} cm, up to over that edge. Look: what is "
            "light may lie there all the same, or that is its near edge."
        )
    wide, high = float((edge - at) @ way), float(at[2] - v.TIP_M - p.z)
    body.done.append(f"touched at {v._numbers(at)}, {100 * wide:.0f} cm before that edge")
    if wide < THIN_M:
        raise Short("Not gone round: that is its near edge. Name the one on its other side.")
    needs = min(120, round(math.degrees(math.atan2(wide, high)) + PAST_DEG))
    round_it = {
        **{"x": p.x, "y": p.y, "z": p.z, "yaw": math.degrees(math.atan2(way[0], -way[1]))},
        **{"degrees": p.degrees or needs, "turn_hand": False},
        **{"press_n": p.press_n, "most_n": max(MOST_N, 2 * p.press_n)},
    }
    said = await swing.run(body, swing.Params.model_validate(round_it))
    return f"{v._capital(body.done[0])}, {said[0].lower()}{said[1:]} Look what became of it."


tip_over = movement(run)
