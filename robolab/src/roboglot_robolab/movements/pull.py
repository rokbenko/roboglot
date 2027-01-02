"""Pull what the hand holds, or push it, and let it lead the way.

What is fixed to something goes one way only: a drawer straight, a door or a lid round its hinge, a
sliding door aside. Nobody has to know where the hinge is. The hand starts the way it is told, goes
on the way it went in the last centimetres, gives way to what it feels square to that, and turns as
much as the way has turned where it is told that it goes round. At the end it says what the way
was, so that the hand can come back on it.

What is caught, or too heavy to lift, or long and under something, it draws out: straight along its
own length, which the looks know, its nearer end first. In our practice flights something 1 kg heavy
came along by 8 to 15 cm with 4 to 12 N so where no lift had brought it out, and what was lifted by
one end slid out of the hand.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements import anew, bring, edges, tilts
from roboglot_robolab.movements.body import (
    BLOCKED,
    LOST,
    THERE,
    Body,
    Lay,
    Place,
    Short,
    _one,
    call,
    movement,
)
from roboglot_robolab.movements.hangs import Hangs
from roboglot_robolab.movements.over import _stood, loaded

GIVES = 1 / 3
"""How much of what it feels square to its way it lets go of in a step."""
RAMP_S = 0.33
"""How long it takes to gather speed: what starts sooner reads as a push."""
HARD_STEPS = 4
"""It gives up where it has felt more than it may for so many steps running."""
BACK_M = 0.08
"""How much of the way behind it says where the way goes next. As much of its beginning says where
it began to go. A handle that turns between the pads shifts by a millimetre or two, so a shorter
way says little, and what shifted long ago is better forgotten."""
OFF_M, OFF_RAD, BEND_1_M = 0.001, 0.15, 5.0
"""What is known before anything has moved: how far the tool point may be off the way that the thing
goes, how far off that way the named one is, and how sharply it may bend, one over the metres to
its hinge."""
TURNS_1_M = 12.0
"""By how much the hand's turn may change on a metre of the way, radians: more than it bends round
the nearest hinge, and less than a first guess at the bend jumps by."""
STRAIGHT_M, LEAST_RAD, LINE_RAD = 0.005, math.radians(5), math.radians(10)
"""What bends off a straight line by no more than this is called straight, since the hand may have
slipped by as much, and so is less than this of a way that was to go round. The last is how far off
level or upright the line may be that it went round and still be called so."""
SHUT_M = 0.01
"""What has come no further than this has not given at all."""
STANDS_RAD = math.radians(20)
"""What has gone round by so much is out of its place, and stands where the hand may want to go
next. The hand moves it back with 2 to 3 N, which it does not feel."""
LONG, FEW, EVEN = 1.8, 30, 0.7
"""What is so many times as long as it is wide has a length to go along, if a look shows so many
points of it. It goes with its nearer end first, unless that is more than so much of the way to the
other one off: then nobody knows which it is to be."""
LEVEL = 0.5
"""Where less than this of that way is level or up, it goes down by more than 60 degrees."""
DRAGS_N = 2.0
"""A hand that holds nothing and never felt so much on its way has moved nothing."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    by_cm: float | None = Field(None, gt=0.0, le=120.0)
    degrees: float | None = Field(None, ge=10.0, le=170.0)
    turn_hand: bool | None = None
    speed: float = Field(0.08, ge=v.SPEED_MIN_M_S, le=0.2)
    most_n: float = Field(30.0, ge=5.0, le=80.0)


CARD = (
    "Pull or push what you hold and let it lead: a drawer goes straight, a door or lid round its "
    "hinge. It starts towards x, y, z (left out: stays) and follows the thing: by_cm, or degrees "
    "round its hinge, or to the point. With degrees the hand turns with it, or as turn_hand says. "
    "by_cm alone draws what is caught, too heavy or under something out along its length (10 to "
    "15), and what is held over its edge up over what it leans in. Gives up at most_n."
)


class _Way:
    """The way as far as it is known: at first what was named, then where the thing has been. Along
    its own length a thing is drawn `straight` on, wherever the hand has given way to."""

    def __init__(self, at: np.ndarray, first: np.ndarray, *, straight: bool = False) -> None:
        self.first, self.gone, self.straight = first, 0.0, straight
        self.points, self.shares = [at], [0.0]
        self.began, self.goes, self.bends = first, first, np.zeros(3)

    def add(self, at: np.ndarray) -> None:
        """The tool point after another step."""
        step = float((at - self.points[-1]) @ self.next())
        if step <= 0.0:
            return
        self.gone += step
        self.points.append(at)
        self.shares.append(self.gone)
        if self.straight:
            return
        young = self.gone <= BACK_M
        s = np.array(self.shares) - self.gone
        near = s >= -BACK_M
        rows = np.stack((np.ones_like(s), s, s * s / 2), axis=1)[near]
        sure = [[0.0, OFF_M / OFF_RAD * young, 0.0], [0.0, 0.0, OFF_M / BEND_1_M]]
        known = [OFF_M / OFF_RAD * young * self.first, np.zeros(3)]
        sums = np.vstack((rows, sure)), np.vstack((np.array(self.points)[near], known))
        _, self.goes, self.bends = np.linalg.lstsq(*sums, rcond=None)[0]
        if young:
            self.began = self.next(-self.gone)

    def next(self, metres: float = 0.0) -> np.ndarray:
        """The way it goes so much further on."""
        return _one(self.goes + metres * self.bends)

    def turned(self, metres: float = 0.0) -> np.ndarray:
        """How far the way has turned by there since it began, radians, about the line it turns
        round."""
        now = self.next(metres)
        across = np.cross(self.began, now)
        by = math.atan2(float(np.linalg.norm(across)), float(self.began @ now))
        return np.asarray(by * _one(across))

    def circle(self) -> tuple[np.ndarray, float, np.ndarray]:
        """The point it has gone round, how far off that is, and how far round it has gone by the
        circle through all of it, radians, about the line it goes round. A circle through a short
        way may be any circle: its angle counts for no more than half as much again as the way has
        turned."""
        by = self.turned()
        points = np.array([p for p, s in zip(self.points, self.shares, strict=True) if s > SHUT_M])
        if len(points) < 4:
            return self.points[0], 0.0, by
        mid = points.mean(axis=0)
        one, two, across = np.linalg.svd(points - mid, full_matrices=False)[2]
        flat = (points - mid) @ np.stack((one, two), axis=1)
        rows = np.column_stack((2 * flat, np.ones(len(flat))))
        x, y, c = np.linalg.lstsq(rows, (flat * flat).sum(axis=1), rcond=None)[0]
        middle, metres = mid + x * one + y * two, math.sqrt(max(c + x * x + y * y, 1e-9))
        angle = min(self.gone / metres, 1.5 * float(np.linalg.norm(by)))
        return middle, metres, np.asarray(angle * np.copysign(1.0, across @ by) * across)


@dataclass(frozen=True)
class _Own:
    """What the hand holds, as the looks show it: from the tool point, and as the hand is turned."""

    along: np.ndarray
    """The line of its length, towards the end that is nearer to the hand."""
    other: np.ndarray
    """The middle of its other end."""
    long: float
    """How many times as long as wide it is."""
    nearer: float
    """How far off that end is, as a share of how far off the other one is."""


def _own(body: Body) -> _Own | None:
    """None where no look shows it, or none that still holds."""
    if not body.arm.holds or (load := loaded(body)) is None:
        return None
    own = load.at[load.hand :]
    if len(own) < FEW:
        return None
    mid = own.mean(axis=0)
    lines = np.linalg.svd(own - mid, full_matrices=False)[2]
    low, high = np.percentile(own @ lines.T, (2, 98), axis=0)  # from the tool point
    along = lines[0] if abs(high[0]) < abs(low[0]) else -lines[0]
    other = own[own @ along < np.percentile(own @ along, 10)].mean(axis=0)
    near, far = sorted((abs(float(low[0])), abs(float(high[0]))))
    long, wide = (high - low)[:2]
    return _Own(along, other, float(long / max(wide, 1e-3)), near / max(far, 1e-3))


def _first(own: _Own | None, turn: np.ndarray) -> np.ndarray:
    """The way out along the length of what the hand holds, and never down."""
    if own is None:
        raise Short(
            "Not moved: no look since something was last touched shows the length of what the hand "
            "holds. Name a point it is to go towards."
        )
    if own.long < LONG:
        raise Short(
            "Not moved: by the looks what the hand holds is about as wide as long, so it has no "
            "way of its own. Name a point it is to go towards."
        )
    if own.nearer > EVEN:
        raise Short(
            "Not moved: by the looks the hand holds it near its middle, so either end may be the "
            "one to go first. Name a point it is to go towards."
        )
    along = matrix(turn) @ own.along
    way = np.array([*along[:2], max(0.0, float(along[2]))])
    if float(np.linalg.norm(way)) < LEVEL:
        raise Short(
            "Not moved: by the looks the end that is nearer to the hand points down, and there is "
            "no drawing it out that way. Name a point it is to go towards."
        )
    return _one(way)


async def run(body: Body, p: Params) -> str:
    start, turn, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    # in a thread, so that a heartbeat need not wait for the sums
    out = await asyncio.to_thread(edges.way_out, body) if far < v.ARRIVED_M else None
    if out is not None and p.by_cm is not None and p.degrees is None:
        return await _up_over(body, out, p)
    own = await asyncio.to_thread(_own, body)
    if far < v.ARRIVED_M and (p.by_cm is None or p.degrees is not None):
        raise Short("Not moved: the tool point is there already. Name a point it is to go towards.")
    first = (to - start) / far if far >= v.ARRIVED_M else _first(own, turn)
    whole = p.by_cm / 100 if p.by_cm else math.inf if p.degrees else far
    turns = p.degrees is not None if p.turn_hand is None else p.turn_hand
    way = _Way(start, first, straight=far < v.ARRIVED_M)
    sent, speed = start, 0.0
    by: np.ndarray = np.zeros(3)
    pulls: list[float] = []
    felt: list[float] = []
    ended = False

    def onto(body: Body) -> Place | None:
        nonlocal sent, speed, by, ended
        if body.arm is not body.began:
            way.add(body.arm.at)
            pulls.append(-float(body.felt @ way.next()))
            felt.append(float(np.linalg.norm(body.felt)))
        ended = len(felt) >= HARD_STEPS and min(felt[-HARD_STEPS:]) > p.most_n
        if ended or way.gone >= whole:
            return None
        if p.degrees and np.linalg.norm(way.circle()[2]) >= math.radians(p.degrees):
            return None
        speed = min(p.speed, speed + p.speed * body.step_s / RAMP_S)
        on = speed * body.step_s
        goes = way.next(on)
        side = np.eye(3) - np.outer(goes, goes)
        sent = sent + on * goes + GIVES * side @ body.yields(side @ body.felt)
        more = way.turned(on) - by
        if not turns or not (by.any() or more.any()):
            return Place(sent, turn, speed * goes, np.zeros(3))
        more *= min(1.0, TURNS_1_M * on / max(float(np.linalg.norm(more)), 1e-9))
        by = by + more
        spun = multiply(turned(_one(by), float(np.linalg.norm(by))), turn)
        return Place(sent, spun, speed * goes, more / body.step_s)

    why = ""
    try:
        end = await body.led(onto)
    except v._No as no:
        end, why = "", no.wrong
    way.add(body.arm.at)
    went = f"{100 * way.gone:.1f} cm"
    most, much = max([0.0, *pulls]), max(0.0, float(np.median(pulls or [0.0])))
    hard = f"with {much:.0f} N" + (f", up to {most:.0f}" if pulls else "")
    took = f"took {body.took:.1f} s"
    line = _line(way, p.degrees is not None)
    said, stands = f"{went} {_named(way, line)}, {hard}, {took}", _stands(line)
    if end == LOST:
        raise Short(f"What the hand held is gone. Until then the hand went {said}.")
    if (ended or end == BLOCKED) and way.gone < SHUT_M:
        raise Short(f"It does not give: {felt[-1]:.0f} N and only {went}, {took}.")
    if end == BLOCKED:
        raise Short(f"Stopped, it goes no further: {said}.{stands}")
    if ended:
        raise Short(f"Stopped at most_n, it gives no further: {said}.{stands}")
    if why:
        raise Short(f"Stopped, the arm goes no further: {why}. The hand went {said}.{stands}")
    if body.joint and not body.arm.holds and max(pulls, default=0.0) < DRAGS_N:
        shut = "is shut on nothing" if body.arm.closed else "is open"
        raise Short(f"Nothing came along: the hand {shut} and went {said}.")
    return f"The hand went {said}.{stands}{'' if line else _ended(body, own, start)}"


async def _up_over(body: Body, out: Lay, p: Params) -> str:
    """Draw what the hand has over its edge up over what it leans in, and say how it hangs then and
    which call comes next."""
    assert p.by_cm is not None
    where, metres, radians = out(body.arm.leaves())
    far = p.by_cm / 100
    share = 1.0 if far > metres - edges.NEARLY_M else far / metres
    speed = p.speed if "speed" in p.model_fields_set else edges.SPEED_M_S
    goes = [metres * share, radians * share]
    end = await body.way(lambda so_far: where(so_far * share), *goes, speed=speed)
    went = f"{100 * goes[0]:.0f} cm up over what it leans on, turned with it by "
    went += f"{math.degrees(goes[1]):.0f} degrees"
    if end == LOST:
        raise Short(f"What the hand held is gone on the way: {went}, took {body.took:.1f} s.")
    if end != THERE:
        raise Short(f"{body.stopped(went)}.")
    said = f"The hand went {went}, took {body.took:.1f} s."
    if share < 1.0:
        return f"{said} {await asyncio.to_thread(edges.comes_out, body)}".strip()
    hangs, under = await _as_it_hangs(body)
    said += f" {hangs.words}" if hangs.words else ""
    if under > 0.0:
        return (
            f"{said} So that still is {100 * under:.0f} cm under the top of what it leaned on, and "
            "pushes against it on the way across."
        )
    place = bring.next_place(v._memory(body.ctx))
    brings = "" if place is None else f" {call('carry', place=place)} brings it there."
    return (
        f"{said} That is over what it leaned on. Let go of on that end it tips over, to the side "
        f"of the hand.{brings}"
    )


async def _as_it_hangs(body: Body) -> tuple[Hangs, float]:
    """What the hand has drawn up so, as a look shows it, or as the hand closed on it where no look
    tells: so it is kept (`edges.keeps`). And how far its low end is under the top of what it leaned
    on."""
    memory, edge = v._memory(body.ctx), edges.closed_on(v._memory(body.ctx))
    look, now = await anew.picture(body), tilts.as_closed(memory)
    assert edge is not None and now is not None
    (at, turn, _), t = body.arm.leaves(), body.arm.t
    if look is not None:
        now = await asyncio.to_thread(tilts.hung, memory, look) or now
        (at, turn), t = _stood(look), float(look.state.t)
        anew.counts(body, look)
    points = edges.keeps(body, now, at, turn, t)
    return Hangs(points, points[:0], at, turn), edge.rim - float(points[:, 2].min())


def _ended(body: Body, own: _Own | None, start: np.ndarray) -> str:
    """Where the other end of what the hand holds is now, if that went along, and how far from
    where the hand began, on the way there: what was in something so far may still be."""
    if own is None:
        return " Look whether it came along."
    at, turn, _ = body.arm.leaves()
    other, goes = at + matrix(turn) @ own.other, _one(at - start)
    left = 100 * float((start - other) @ goes)
    how = f"{left:.0f} cm behind where the hand began" if left > 0 else "past where the hand began"
    return (
        f" If it came along, its other end is at {v._numbers(other)} now, by the looks before, "
        f"{how}: look."
    )


_Line = tuple[np.ndarray, float, np.ndarray]
"""What it went round, as `_Way.circle` has it: a point on it, how far off that is, and the turn."""


def _line(way: _Way, hinged: bool) -> _Line | None:
    """What it went round, or None where it went straight on."""
    middle, metres, by = way.circle()
    angle = float(np.linalg.norm(by))
    bent = angle > LEAST_RAD if hinged else way.gone * angle / 8 > STRAIGHT_M
    return (middle, metres, by) if metres and bent else None


def _stands(line: _Line | None) -> str:
    """Where what it moved stands now, if that went round by a good part of a turn."""
    if line is None or float(np.linalg.norm(line[2])) < STANDS_RAD:
        return ""
    return (
        f" What it moved now stands between {v._numbers(line[0])} and the tool point: going across "
        "there moves it back."
    )


def _named(way: _Way, round_it: _Line | None) -> str:
    """The way in the words that the next call can use."""
    if round_it is None:
        goes = _one(way.points[-1] - way.points[0])
        up = round(math.degrees(math.asin(float(np.clip(goes[2], -1, 1)))))
        if abs(up) > 80:
            return "straight up" if up > 0 else "straight down"
        return f"straight on, by yaw {_yaw(goes)}" + (f", {up} degrees up" if abs(up) > 5 else "")
    middle, metres, by = round_it
    angle = float(np.linalg.norm(by))
    axis, degrees = by / angle, math.degrees(angle)
    if abs(axis[2]) > math.cos(LINE_RAD):
        line, degrees = "a line straight up", math.copysign(degrees, axis[2])
    elif abs(axis[2]) < math.sin(LINE_RAD):
        line = f"a level line with yaw {_yaw(axis)}"
    else:
        line = f"a slanted line along {v._numbers(axis)}"
    far = f"{100 * metres:.0f} cm off"
    return f"round {v._numbers(middle)}, {far}, {degrees:.0f} degrees about {line}"


def _yaw(way: np.ndarray) -> int:
    return round(math.degrees(math.atan2(way[1], way[0])))


pull = movement(run)
