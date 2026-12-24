"""Go along something in touch with it: press on it the way the fingers point, and follow it.

No surface is quite where a picture has it, nor quite flat. A plain move along one is a millimetre
over it and touches nothing, or one under it and presses with up to 8 N more. This one lays its way
square to the fingers and lets the surface say how deep it goes: in every step it presses with what
was named from where the tips stand by then.

It is for the hand that is shut and empty. What a hand holds, it holds by rubbing: that slides up
between the pads as the hand goes along, until the tips stand on the surface and press instead.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements.body import BLOCKED, LOST, THERE, Body, Short, movement
from roboglot_robolab.movements.press import BACK_M_S, LIGHT_N, NEAR_M_S, SLID, rises

REACH_M = 0.05
"""How far along the fingers it looks for something to touch."""
STANDS_S, GATHERS_S, SLOWS_S = 0.5, 1.0, 0.33
"""How long it stands and presses first, and how long it takes to gather speed and to lose it. Tips
that rub stick at first, and the faster they are drawn on by then the further they spring."""
FOLLOWS_M_S, AHEAD, SANK_STEPS = 0.1, 0.7, 2
"""How fast it goes after a surface that falls away, and how much of what it sank or rose by in each
of so many last steps it is sent on by for the next: the drives take a fifth of a second to come
after."""
EASES, EASES_STEP = 0.7, 0.1
"""How much of what rubs it is sent ahead by, too: else it stays as far behind as that bends it. So
much of it comes on in a step: all at once, it would push tips that stick until they spring."""
RUBBER, JAMS, ADDS = 0.8, 0.5, 0.5
"""On some ways, and on most that lead away from the robot, the arm gives way aslant: every
millimetre that it is sent on presses tips that stick on the harder, until they spring off. Rubber
rubs by about the first of these. Where that makes the second of the push that it comes from, it
goes only so fast that the lag of the drives adds no more than the third of what was named."""
GONE_STEPS, GONE = 4, 0.2
"""The touch is lost where less than this share of the push is left for so many steps running. That,
and how hard it presses, counts from what the hand read before it touched. By its first four joints
a shut hand of RoboLab's own arm read up to 2 N too much or too little along its fingers in free
air, in what others recorded, and at 5 N a lost touch was not told in 5 of 44 calm stretches."""
RUBS, STANDS_N = 1.5, 10.0
"""What rubs holds the tips back by up to about as much as they press, and a slope by a part of it
more. It ends where they are held back by so many times the push and so many newtons more."""
NEAR_M, WHOLE = 0.01, 90
"""It went all the way where so little is left: what rubs holds the tips a few millimetres back. And
it did what it was asked where it was in touch on so many percent of that or more."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    newtons: float = Field(5.0, ge=3.0, le=30.0)
    speed: float = Field(0.08, ge=v.SPEED_MIN_M_S, le=0.2)
    back_cm: float = Field(3.0, ge=0.0, le=20.0)


CARD = (
    "With the gripper shut and empty, follow a surface: up to 5 cm along the fingers until they "
    "touch, then across to x, y, z as deep as it is, pressing with newtons (5 if left out), and "
    "back by back_cm (3). speed: 0.02 to 0.2 (0.08). It ends where the touch is lost, as at an "
    "edge, or something holds it up, and says where. Go towards the robot or sideways: pushed "
    "away, tips stick. What is held slides up in the hand: lay it down and push it along."
)


class _Along:
    """The way across at each share of it: first it stands, to press, then it gathers speed."""

    def __init__(self, at: np.ndarray, turn: np.ndarray, across: np.ndarray, speed: float) -> None:
        self.at, self.turn, self.across = at, turn, across
        far = float(np.linalg.norm(across))
        fast = min(speed, 2 * far / (GATHERS_S + SLOWS_S))
        self.goes = far / fast
        self.seconds = STANDS_S + self.goes + (GATHERS_S + SLOWS_S) / 2

    def pose(self, share: float) -> tuple[np.ndarray, np.ndarray]:
        t, left = max(0.0, share * self.seconds - STANDS_S), (1.0 - share) * self.seconds
        gone = t * t / (2 * GATHERS_S) if t < GATHERS_S else t - GATHERS_S / 2
        gone = self.goes - left * left / (2 * SLOWS_S) if left < SLOWS_S else gone
        return self.at + gone / self.goes * self.across, self.turn


def _fast(gives: np.ndarray, into: np.ndarray, along: np.ndarray, p: Params) -> float:
    """How fast it goes along: as named, or slower where tips that stick would be pressed on."""
    jams = -RUBBER * float(along @ gives @ into) / float(into @ gives @ into)
    adds = float(np.linalg.solve(gives, along) @ into) * kinematics.LAG_S  # newtons for each m/s
    if jams < JAMS or adds * p.speed <= ADDS * p.newtons:
        return p.speed
    return max(v.SPEED_MIN_M_S, ADDS * p.newtons / adds)


async def run(body: Body, p: Params) -> str:
    start, turn, _ = body.arm.leaves()
    slid = SLID if body.arm.holds else ""
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    into = matrix(turn)[:, 0]
    across = to - start - float((to - start) @ into) * into
    far = float(np.linalg.norm(across))
    if far < v.ARRIVED_M:
        raise Short("Not moved: name a point to the side of the fingers and not along them.")
    body.goes(start + across)
    touches = rises(into)
    met: np.ndarray | None = None

    def meets(body: Body) -> bool:
        nonlocal met
        met = touches(body)
        return met is not None or float((body.arm.at - start) @ into) >= REACH_M

    near = NEAR_M_S * min(1.0, p.newtons / LIGHT_N)
    end = await body.past(start + REACH_M * into, speed=near, until=meets)
    if met is None:
        way_in = f"{100 * float((body.arm.at - start) @ into):z.1f} cm along the fingers"
        if end == LOST:
            raise Short(f"What the hand held is gone, after {way_in}.")
        ends = "Stopped, it goes no further: after" if end == BLOCKED else "Touched nothing on"
        raise Short(f"{ends} {way_in}, took {body.took:.1f} s.")
    body.done.append(f"touched at {v._numbers(met)}")

    at, now, _ = body.arm.leaves()
    along = across / far
    speed = _fast(body._gives, into, along, p)
    way = _Along(at, now, across, speed)
    share = 1.0 - math.exp(-body.step_s / kinematics.LAG_S)
    pushes, sank = list[float](), deque[float](maxlen=SANK_STEPS)
    last, gone, held, eased = at, 0, 0.0, 0.0
    own, deep, off = -float(body.usual() @ into), 0.0, 0.0

    def follows(body: Body) -> bool:
        nonlocal last, gone, held, eased, deep, off
        hard, rubs = -float(body.felt @ into) - own, -float(body.felt @ along)
        goes = len(pushes) * body.step_s > STANDS_S
        was, gone = gone, gone + 1 if goes and hard < GONE * p.newtons else 0
        if was and not gone:  # it is back: so much of the way it was off
            off += float((body.arm.at - body._moved - last) @ along)
        last = last if gone else body.arm.at
        if rubs > RUBS * p.newtons + STANDS_N:
            held = rubs
            return True
        pushes.append(hard)
        sank.append(float(body._moved @ into))
        if goes:
            eased += EASES_STEP * (EASES * max(0.0, rubs) - eased)
        body.leans(into, p.newtons + own, at, FOLLOWS_M_S, eased * along)
        here = float((body.arm.at - at) @ into)
        if gone:  # the tips may have sprung off it: back to where it was, and on from there
            body.aside = max(here, deep) * into
        else:
            deep = here
            body.aside = body.aside + AHEAD * float(np.mean(sank)) / share * into
        return gone == GONE_STEPS

    metres, most_n = way.seconds * speed, 6 * p.newtons + 60.0
    end = await body.way(way.pose, metres, 0.0, speed=speed, until=follows, most_n=most_n)
    went = float((last - at) @ along)
    whole = round(100 * (1 - off / max(went, off, 1e-6)))
    touch = " in touch" if whole == 100 else f", in touch on {whole} % of it"
    slowly = ", slowly, as tips stick that way" if speed < p.speed else ""
    body.done.append(f"went {100 * went:z.1f} cm along{touch}{slowly}")
    if on := pushes[round(STANDS_S / body.step_s) : len(pushes) - gone]:
        hard = f"{np.median(on):z.0f} N, {max(0.0, min(on)):.0f} to {max(on):.0f}"
        body.done.append(f"pressed with {hard}{slid}")
    if end == LOST:
        raise Short(f"What the hand held is gone, took {body.took:.1f} s.")
    here = body.arm.at
    if end == THERE and not p.back_cm:
        await body.let_off()  # nothing comes after this, and it would press on
    if p.back_cm and await body.line(here - p.back_cm / 100 * into, turn, speed=BACK_M_S) != THERE:
        raise Short("The hand got no further on its way back.")
    body.done.append(f"drew back {p.back_cm:g} cm, took {body.took:.1f} s")
    if held:
        raise Short(
            f"Held up at {v._numbers(here)} by {held:.0f} N: something stands in the way there, or "
            f"the tips stick. If they do, go the other way along, or turn the hand."
        )
    if gone == GONE_STEPS:
        hops = ", or the tips sprang off: go the other way along" if slowly else ""
        raise Short(
            f"The touch was lost at {v._numbers(last)}: it ends there, or falls away{hops}."
        )
    if went < far - NEAR_M:
        raise Short(f"The arm got no further than {v._numbers(here)}.")
    if whole < WHOLE:
        raise Short(
            f"In touch on only {whole} % of the way: go over it once more, or the other way along."
        )
    return f"{v._capital(', '.join(body.done))}."


wipe = movement(run)
