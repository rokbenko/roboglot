"""Go round a line in space: an edge, a hinge, a rim.

One movement for whatever turns about something. A flat thing pushed up onto its narrow side goes
round its far lower edge, a tall one laid down round its near one, what is poured round the rim it
runs over, a lid round its hinge.

Straight moves do it badly. The way is an arc, and what is pushed and not held has to be pressed all
along it, since nothing but rubbing carries its side up. So round the line the hand is led, and
towards the line it gives way: it goes closer until it feels `press_n`, and backs off from more.
That makes up for a line that was named some millimetres beside where it is.
"""

from __future__ import annotations

import asyncio
import math
import re

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import conjugate, matrix, multiply, turned
from roboglot_robolab.movements.body import (
    BLOCKED,
    LOST,
    THERE,
    Body,
    Short,
    Where,
    movement,
)

GIVES_M_N = 0.001
"""About how far the arm gives way to a newton."""
SLACK_M, WIDER_M = 0.02, 0.03
"""The furthest it goes off its circle towards the line, past what the arm itself gives way, and
away from it. What is still not felt so hard slides, and is not chased."""
PRESS_GAIN = 1 / 3
"""How much of what is missing of the press it makes up for in a step. The drives trail by three
steps, so it comes to what it presses with no more way ahead of the arm than the press is worth."""
PRESS_S, RAMP_S = 0.8, 0.33
"""How long it stands and presses before it goes round, and how long it takes to gather speed and to
lose it: what starts sooner reads as a push."""
SLOWS_S = 0.5
"""A push that begins so shortly before the end is none. On our practice engine 2 to 2.4 N were read
0.4 s before it, with nothing at the tips, as the arm slowed down."""
NEAR_DEG = 5.0
"""It went all the way round when so little is left of it: what it holds or presses on pushes the
hand a few millimetres off its place, and that is no failure."""
PRESSED_N, FELT_N = 2.0, 6.0
"""From how much on something is felt: towards the line, and from anywhere, which the arm's own
speeding up can read as."""


class Params(v._Params):
    x: float
    y: float
    z: float
    yaw: float | None = Field(None, ge=-360, le=360)
    degrees: float = Field(ge=-180, le=180)
    turn_hand: bool = True
    press_n: float = Field(0.0, ge=0.0, le=40.0)
    speed: float = Field(0.12, ge=v.SPEED_MIN_M_S, le=0.4)
    most_n: float = Field(25.0, ge=5.0, le=80.0)


CARD = (
    "Go round a line, the hand turning with it: open a lid, lay down or pour what you hold (pads "
    "closing across the line, or it hangs). x, y, z: on the line. yaw: its way, level; left out, "
    "straight up. degrees: looking along yaw, over 0 is clockwise: left goes up. turn_hand false: "
    "only the fingertips go round. press_n: how hard they press towards the line on the way, 0 if "
    "left out. Gives up at most_n. Look after. To push something over: `tip_over`."
)


class _Round:
    """The way round, at each share of it: first it stands, to press, then it gathers speed."""

    def __init__(self, body: Body, p: Params) -> None:
        self.at, self.turn, _ = body.arm.leaves()
        self.on, self.whole = np.array([p.x, p.y, p.z]), math.radians(p.degrees)
        a = math.radians(p.yaw or 0.0)
        level = np.array([math.cos(a), math.sin(a), 0.0])
        self.axis = np.array([0.0, 0.0, 1.0]) if p.yaw is None else level
        past = 0.0 if p.turn_hand or body.arm.holds else v.TIP_M
        self.tips = past * matrix(self.turn)[:, 0]
        self.out = self.beside(self.at)
        self.radius = float(np.linalg.norm(self.out))
        self.radians = abs(self.whole) if p.turn_hand else 0.0
        going = max(self.radius * abs(self.whole) / p.speed, self.radians / v.TURN_RAD_S)
        self.stands = PRESS_S if p.press_n else 0.0
        self.seconds = self.stands + going + RAMP_S

    def beside(self, at: np.ndarray) -> np.ndarray:
        """From the line to what goes round it, square to the line: to the tool point, or to the
        fingertips of an empty hand that keeps its angles."""
        far = at + self.tips - self.on
        return np.asarray(far - (far @ self.axis) * self.axis)

    def pose(self, share: float) -> tuple[np.ndarray, np.ndarray]:
        stands, ramp = self.stands / self.seconds, RAMP_S / self.seconds
        t, left, most = max(0.0, share - stands), 1.0 - share, 1.0 - stands - ramp
        gone = t * t / (2 * ramp) if t < ramp else t - ramp / 2
        gone = most - left * left / (2 * ramp) if left < ramp else gone
        spin = turned(self.axis, min(1.0, gone / most) * self.whole)
        at = self.on + matrix(spin) @ (self.at + self.tips - self.on) - self.tips
        return at, multiply(spin, self.turn) if self.radians else self.turn

    def falls(self, at: np.ndarray) -> bool:
        """Whether it goes down there, and not level or up."""
        out = self.beside(at) / max(self.radius, 1e-6)
        return bool(np.cross(self.axis, out)[2] * math.copysign(1.0, self.whole) < -0.2)

    def degrees(self, at: np.ndarray, turn: np.ndarray) -> float:
        """How far round it has got with the tool point there and the hand turned so."""
        if self.radians:
            by = multiply(turn, conjugate(self.turn))
            got = 2 * math.atan2(float(by[1:] @ self.axis), float(by[0]))
        else:
            now = self.beside(at)
            got = math.atan2(float(np.cross(self.out, now) @ self.axis), float(self.out @ now))
        return math.degrees(got + math.tau * round((self.whole / 2 - got) / math.tau))


def _part(way: _Round, share: float) -> Where:
    """The first part of a way, as a way of its own."""
    return lambda s: way.pose(share * s)


def _reaches(body: Body, way: _Round) -> float:
    """How many of the degrees the arm can go from where it is."""
    low, high = 0.0, 1.0
    for _ in range(6):
        half = (low + high) / 2
        try:
            body._laid(_part(way, half), half * way.seconds, 0.0, 1.0)
            low = half
        except v._No:
            high = half
    return abs(way.degrees(*way.pose(low)))


async def run(body: Body, p: Params) -> str:
    way = _Round(body, p)
    if way.radius * abs(way.whole) < v.ARRIVED_M and way.radians < v.ARRIVED_RAD:
        raise Short("Not moved: what goes round is on the line, or degrees is 0.")
    least = PRESSED_N if p.press_n else FELT_N
    closer, push, most, felt_at, feels, began = 0.0, 0.0, 0.0, 0.0, False, body.took

    def feel(body: Body) -> bool:
        nonlocal closer, push, most, felt_at, feels
        out = way.beside(body.arm.at)
        inward = -out / max(float(np.linalg.norm(out)), 1e-6)
        push = float(-body.felt @ inward if p.press_n else np.linalg.norm(body.felt))
        feels = push >= least and (feels or body.took - began < way.seconds - SLOWS_S)
        if feels:
            most, felt_at = max(most, push), way.degrees(body.arm.at, body.arm.turn)
        if p.press_n:
            closer += PRESS_GAIN * GIVES_M_N * (p.press_n - push)
            closer = float(np.clip(closer, -WIDER_M, SLACK_M + GIVES_M_N * p.press_n))
            body.aside = closer * inward
        return False

    metres = p.speed * way.seconds
    body.takes(way.seconds - way.stands, way.radius * abs(way.whole), p.speed)
    try:
        end = await body.way(
            way.pose, metres, way.radians, speed=p.speed, until=feel, most_n=p.most_n
        )
    except v._No as no:
        goes = await asyncio.to_thread(_reaches, body, way)
        why = re.sub(r"^\S+ (m along the straight line|degrees into the turn) ", "", no.wrong)
        of = f"{goes:.0f} of the {abs(p.degrees):g} degrees"
        raise Short(f"Not moved: from here the arm goes only {of} round: {why}.") from no
    hard, far = float(np.linalg.norm(body.felt)), way.degrees(body.arm.at, body.arm.turn)
    if p.press_n and end == THERE:
        await body.let_off()
    took = f"took {body.took:.1f} s"
    if end == LOST:
        raise Short(f"What the hand held is gone, {far:z.0f} degrees round, {took}.")
    if end == BLOCKED and abs(far) < abs(p.degrees) - NEAR_DEG:
        over = f"{hard:.0f} N, over most_n" if hard > p.most_n else f"{hard:.0f} N, no further"
        over += ", on its way down" if way.falls(body.arm.at) else ""
        raise Short(f"Stopped {far:z.0f} of {p.degrees:g} degrees round, {took}: {over}.")
    felt = f"felt nothing over {least:g} N"
    if most:
        felt = f"{'pressed with' if p.press_n else 'felt'} up to {most:.0f} N, and "
        if feels:
            felt += f"{push:.0f} N at the end"
        elif p.press_n:
            felt += f"under {least:g} N from {felt_at:z.0f} degrees on: "
            felt += "what it pushed slid, fell, stands or is light"
        else:
            felt += f"nothing from {felt_at:z.0f} degrees on"
    return f"Went {far:z.0f} degrees round, {took}: {felt}."


swing = movement(run)
