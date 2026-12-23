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
YIELDS, YIELDS_M = 0.001 / 3, 0.02
"""How far it gives way up or down in a step for a newton it feels there, metres, a third of what
the arm itself gives, and how far at the most."""
BEHIND_M = 0.04
"""How far beyond its point the way goes on, for an arm that is behind by what it pushes with."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    by_cm: float | None = Field(None, gt=0.0, le=80.0)
    speed: float = Field(0.06, ge=v.SPEED_MIN_M_S, le=0.2)
    most_n: float = Field(25.0, ge=5.0, le=80.0)


CARD = (
    "Push something along: go straight towards x, y, z with the hand as it is until it touches, "
    "and from there by_cm further, or if that is left out to the point. What you leave out of the "
    "point stays. speed: 0.02 to 0.2, 0.06 if left out. Gives up at a push of most_n, 25 if left "
    "out. The answer has where it touched, how far it went from there and how hard it pushed. "
    "Whether the thing came along or slipped aside only a look tells."
)


def _touches(way: np.ndarray) -> Callable[[Body], np.ndarray | None]:
    """Asked after every step: where the tool point was as it touched something, once it has."""
    hard, free, was = touch(way), deque([0.0] * 3, maxlen=3), 0.0
    over: list[np.ndarray] = []

    def rule(body: Body) -> np.ndarray | None:
        nonlocal was
        against, speed = body.against(way), body.speed(way)
        gathers, was = speed > 1.1 * was + 0.005, speed
        before = body.arm.at - speed * body.step_s * way
        if hard(body):
            return over[0] if over else before
        if against - sorted(free)[1] > MET_N and not gathers:
            over.append(before)
        else:
            free.append(against)
            over.clear()
        return over[0] if len(over) == MET_STEPS else None

    return rule


async def run(body: Body, p: Params) -> str:
    start, _, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Name a point beyond the thing.")
    way, touches = (to - start) / far, _touches((to - start) / far)
    up = np.array([0.0, 0.0, 1.0]) - way[2] * way
    met: np.ndarray | None = None
    pushes: list[float] = []

    def past(at: np.ndarray) -> float:
        return 0.0 if met is None else 100 * float((at - met) @ way)

    def enough(body: Body) -> bool:
        nonlocal met
        if met is None:
            met = touches(body)
        else:
            pushes.append(-float(body.felt @ way))
            gives = float(body.aside @ up + YIELDS * body.felt @ up)
            body.aside = float(np.clip(gives, -YIELDS_M, YIELDS_M)) * up
        there = float((body.arm.at - start) @ way) >= far
        return there or (p.by_cm is not None and past(body.arm.at) >= p.by_cm)

    ends = {"speed": p.speed, "until": enough, "most_n": p.most_n}
    try:  # the arm is behind by what it pushes with, so its way goes on beyond the point by that
        end = await body.line(to + BEHIND_M * way, **ends)
    except v._No:
        end = await body.line(to, **ends)
    took = f"took {body.took:.1f} s"
    if end == LOST:
        raise Short(f"What the hand held is gone, {took}.")
    ended = "" if end != BLOCKED else "Stopped, it goes no further: "
    if ended and float(np.linalg.norm(body.felt)) > p.most_n:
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
