"""Push something along: go until it is touched, and from there so far on.

A move to a point knows nothing of what it meets on the way. It ends short of its point by about a
millimetre for every newton it pushes with, and an arm that is pushed back gives way downwards too,
where it is stretched out: then the hand holds the thing down with what it rubs, and it jams. This
one counts its way from where it touched, by where the arm is and not by where it was sent, and
gives way up and down, so what is pushed goes as far as it was told, light or heavy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import BLOCKED, LOST, Body, Short, movement, touch

MET_N, MET_STEPS = 1.0, 4
"""It has touched something too where it feels so much more than before in so many steps running:
that is what a thing of 100 g needs to slide. In the first of them it did."""
RUBS_N, YIELDS, YIELDS_M = 2.0, 0.001 / 3, 0.02
"""From how much on it gives way up or down to what it feels there, how far in a step for a newton,
metres, a third of what the arm itself gives, and how far at the most."""
HARD_STEPS, KNOCK_N = 4, 70.0
"""It gives up where it has pushed harder than it may for so many steps running, or by so much
harder in one. As it meets something it knocks on it for a step or two, stretched out and at 6 cm a
second with up to 90 N on what weighs a kilogram."""
BEHIND_M = 0.04
"""How far beyond its point the way goes on, for an arm that is behind by what it pushes with."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    by_cm: float | None = Field(None, gt=0.0, le=80.0)
    speed: float = Field(0.06, ge=v.SPEED_MIN_M_S, le=0.2)
    most_n: float = Field(30.0, ge=5.0, le=80.0)


CARD = (
    "Push something along: go straight towards x, y, z with the hand as it is until it touches, "
    "and from there by_cm further, or if left out, to the point. What you leave out of the point "
    "stays. Push low on a tall thing and through its middle, or it tips or turns. speed: 0.02 to "
    "0.2, 0.06 if left out. Gives up at most_n, 30 if left out. It says where it touched, how far "
    "it went from there and how hard it pushed. Whether the thing came along, look."
)


def _touches(way: np.ndarray, speed: float) -> Callable[[Body], np.ndarray | None]:
    """Asked after every step: where the tool point was as it touched something, once it has."""
    hard, free, even = touch(way), deque([0.0] * 3, maxlen=3), False
    over: list[np.ndarray] = []

    def rule(body: Body) -> np.ndarray | None:
        nonlocal even
        against, goes = body.against(way), body.speed(way)
        before = body.arm.at - goes * body.step_s * way
        even = even or goes > 0.9 * speed  # until then what it trails by reads as a push
        if hard(body):
            return over[0] if over else before
        if even and against - sorted(free)[1] > MET_N:
            over.append(before)
        else:
            free.append(against if even else 0.0)
            over.clear()
        return over[0] if len(over) == MET_STEPS else None

    return rule


async def run(body: Body, p: Params) -> str:
    start, _, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Name a point beyond the thing.")
    way, touches = (to - start) / far, _touches((to - start) / far, p.speed)
    up = np.array([0.0, 0.0, 1.0]) - way[2] * way
    met: np.ndarray | None = None
    pushes: list[float] = []
    gave_up = False

    def past(at: np.ndarray) -> float:
        return 0.0 if met is None else 100 * float((at - met) @ way)

    def enough(body: Body) -> bool:
        nonlocal met, gave_up
        if met is None:
            met = touches(body)
        else:
            pushes.append(-float(body.felt @ way))
            gave_up = len(pushes) >= HARD_STEPS and min(pushes[-HARD_STEPS:]) > p.most_n
        if abs(rubs := float(body.felt @ up)) > RUBS_N:
            gives = float(body.aside @ up) + YIELDS * rubs
            body.aside = float(np.clip(gives, -YIELDS_M, YIELDS_M)) * up
        there = float((body.arm.at - start) @ way) >= far
        done = p.by_cm is not None and past(body.arm.at) >= p.by_cm
        return gave_up or there or done

    async def go(to: np.ndarray) -> str:
        return await body.line(to, speed=p.speed, until=enough, most_n=p.most_n + KNOCK_N)

    try:  # the arm is behind by what it pushes with, so its way goes on beyond the point by that
        end = await go(to + BEHIND_M * way)
    except v._No:
        end = await go(to)
    took = f"took {body.took:.1f} s"
    if end == LOST:
        raise Short(f"What the hand held is gone, {took}.")
    ended = "Stopped, it goes no further: " if end == BLOCKED else ""
    if gave_up or (ended and float(np.linalg.norm(body.felt)) > p.most_n):
        ended = "Stopped at most_n: "
    if met is None:
        said = f"touched nothing on {100 * float((body.arm.at - start) @ way):.0f} cm"
    else:
        said = f"touched at {v._numbers(met)}, went {past(body.arm.at):.1f} cm on from there"
    if pushes:
        said += f" with {np.median(pushes):.0f} N, up to {max(pushes):.0f}"
    if ended:
        raise Short(f"{ended}{said}, {took}.")
    return f"{said[0].upper()}{said[1:]}, {took}."


push = movement(run)
