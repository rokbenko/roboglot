"""Press on something: go until it is touched, push as hard as named, hold that, and draw back.

A plain move cannot be told how hard. It is sent to a point behind the surface, and what it pushes
with is what the arm's springs make of the millimetres between the two: about 1 N for each where the
tips can slide aside, 3 to 8 where they rub and cannot. Then it has not arrived, and lets off.

This one sends every joint ahead of where it stands by what its spring gives way to so many newtons
(`Body.leans`). So it presses as hard on what is soft as on what is firm, and follows what gives
way until that pushes back as hard.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import (
    BLOCKED,
    LOST,
    THERE,
    Body,
    Short,
    movement,
)
from roboglot_robolab.movements.carry import _met

NEAR_M_S, LIGHT_N, BACK_M_S = 0.02, 10.0, 0.2
"""How fast it goes until it touches, and at the most after what gives way, slower by as much as it
is to press with less than so many newtons, and how fast back. Tips that rub knock on what is firm
with up to 8 N for each millimetre the drives are ahead, which is a fifth of a second of its way: at
this speed with some 30."""
RISES_N, RISES_STEPS, KNOCK_N, FREE_STEPS = 2.0, 3, 8.0, 15
"""A touch is a push along the way that is so much harder for so many steps running, or by the third
of these in one, than so many steps before. What a soft thing pushes back with grows by some tenths
of a newton in a step, so the steps just before tell nothing."""
OFF_N, OFF = 1.0, 0.2
"""It presses as told where it is off by no more than so many newtons, or by this share of them."""
COMES_S = 3.0
"""How long the push may take to come to what was named, besides the way up to the point."""
ASLANT, ASLANT_N = 0.5, 3.0
"""What pushes the hand across its way is told from this share on of what pushes against it, and
from so many newtons. A lid stood still under 20 N once, with its knob between the open fingers: 13
to 17 N pushed the hand back from it. In free air a shut hand of RoboLab's own arm read under 2.3 N
to its sides in 99 steps of 100, by its first four joints, in what others recorded."""
SLID = " (by the hand: what it holds may have slid up, and the tips pressed)"
"""What a hand holds it holds by rubbing. In our own engine something light that stood out by 1.4 mm
under the tips slid up by that in half a second of 10 N, and from then on the tips stood on the
board; under 5 N it slid by 0.3 mm in a second. That was with a hand that stands. As one goes along
(`wipe`) it slides on until the tips stand on the surface: in 6 of 6 tries with 3 and 5 N, and then
the thing had pressed on 0 to 25 % of the way."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    newtons: float = Field(10.0, ge=3.0, le=40.0)
    seconds: float = Field(1.0, ge=0.0, le=10.0)
    back_cm: float = Field(3.0, ge=0.0, le=20.0)


CARD = (
    "Press on something: straight and slowly towards x, y, z (what you leave out stays) until it "
    "touches, push on with newtons (10 if left out), hold that for seconds (1), and go back by "
    "back_cm (3). Shut the gripper first, empty: what is small goes between open fingers, what is "
    "held slides up. It goes no deeper than the point: name one 1 to 3 cm behind the surface. It "
    "says how hard it pressed and how far that gave way. Whether that did it, look."
)


def usual(free: Iterable[float]) -> float:
    """What the hand read along its way before it touched: the middle one of the first third of its
    last steps. The later ones may be of the touch by then."""
    before = sorted(list(free)[: FREE_STEPS // 3])
    return before[len(before) // 2] if before else 0.0


def rises(way: np.ndarray, free: deque[float]) -> Callable[[Body], np.ndarray | None]:
    """Asked after every step of an even way: where the tool point was as it began to press on
    something, once it does. By all of the push along the way: what the tips rub on and cannot
    slide aside from `against` hardly feels, or not at all. `free` takes what it read until then."""
    over = list[np.ndarray]()

    def rule(body: Body) -> np.ndarray | None:
        push = -float(body.felt @ way)
        more = push - usual(free)
        even = body.even >= RISES_STEPS  # until then the arm's own gathering of speed reads as one
        if more > (RISES_N if even else KNOCK_N):
            over.append(body.arm.at - body._moved)
        else:
            over.clear()
            if even:
                free.append(push)
        return over[0] if over and (len(over) == RISES_STEPS or more > KNOCK_N) else None

    return rule


async def run(body: Body, p: Params) -> str:
    start, turn, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Name a point behind the surface.")
    way, speed = (to - start) / far, NEAR_M_S * min(1.0, p.newtons / LIGHT_N)
    touches = rises(way, deque(maxlen=FREE_STEPS))
    met: np.ndarray | None = None

    def deep_enough(body: Body) -> bool:
        return float((body.arm.at - start) @ way) >= far

    def meets(body: Body) -> bool:
        nonlocal met
        met = touches(body)
        return met is not None or deep_enough(body)

    end = await body.past(to, speed=speed, until=meets)
    if met is None:
        went = f"{100 * float((body.arm.at - start) @ way):z.1f} cm, took {body.took:.1f} s"
        if end == LOST:
            raise Short(f"What the hand held is gone, after {went}.")
        ends = "Stopped, it goes no further: after" if end == BLOCKED else "Touched nothing on"
        raise Short(f"{ends} {went}.")

    at, now, _ = body.arm.leaves()  # turned as the touch left it: turning back would press too
    near, slid = max(OFF_N, OFF * p.newtons), SLID if body.arm.holds else ""
    pushes, felt = list[float](), list[np.ndarray]()
    deep, last = False, at  # as it was pressed: what is soft pushes the hand back as that ends

    def holds(body: Body) -> bool:
        nonlocal met, deep, last
        push = -float(body.felt @ way)
        if push < RISES_N / 2 and body.presses.any() and not pushes:
            met = body.arm.at  # that was no touch yet
        if pushes or abs(push - p.newtons) <= near:
            pushes.append(push)
            felt.append(body.felt)
        body.leans(way, p.newtons, at, speed)
        deep, last = deep_enough(body), body.arm.at
        return deep or len(pushes) > p.seconds / body.step_s

    seconds = (far - float((at - start) @ way)) / speed + COMES_S + p.seconds
    most_n = 3 * p.newtons + 30.0
    end = await body.way(lambda _: (at, now), seconds, 0.0, speed=1.0, until=holds, most_n=most_n)
    gave = 1000 * float((last - met) @ way)
    touched = f"touched at {v._numbers(met)} after {100 * float((met - start) @ way):z.1f} cm"
    if end == LOST:
        raise Short(f"What the hand held is gone: {touched}.")
    middle = float(np.median(pushes)) if pushes else -float(body.felt @ way)
    as_told = len(pushes) > p.seconds / body.step_s and abs(middle - p.newtons) <= near
    if as_told:
        hard = f"{middle:z.0f} N, {min(pushes):.0f} to {max(pushes):.0f}, for {p.seconds:g} s"
        gave = max(0.0, gave)
        said = f"{touched}, pressed with {hard}{slid}, and that gave way by {gave:z.0f} mm"
    else:
        why = "it gave way as far as the point" if deep else "the push did not stay"
        said = f"not pressed as told: {touched}, {why}, by {gave:z.0f} mm at {middle:z.0f} N{slid}"
    said += _aslant(np.median(felt, axis=0) if felt else body.felt, way, body.arm.closed)
    back = min(p.back_cm / 100, float((at - start) @ way))
    if back > v.ARRIVED_M and await body.line(at - back * way, turn, speed=BACK_M_S) != THERE:
        body.done.append(said)
        raise Short("The hand got no further on its way back.")
    said = f"{v._capital(said)}. Drew back {100 * back:z.0f} cm, took {body.took:.1f} s."
    if not as_told:
        raise Short(said)
    return said


def _aslant(felt: np.ndarray, way: np.ndarray, closed: bool) -> str:
    """What pushed the hand across its way, where that is a good part of all that pushed it."""
    along = float(felt @ way)
    side = felt - along * way
    hard = float(np.linalg.norm(side))
    if hard <= max(ASLANT_N, ASLANT * abs(along)):
        return ""
    between = "" if closed else ", or something stands between its open fingers"
    return (
        f". Besides, {_met(side, hard)}: the hand is on an edge or a slope there{between}. Press "
        "where it is flat"
    )


press = movement(run)
