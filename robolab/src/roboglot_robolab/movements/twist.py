"""Turn what the hand holds round the line on which its fingers point, as a knob, a tap or a cap.

A thing that turns has a line of its own, a few millimetres and degrees off the hand's. A hand that
turns stiffly round its own drags at it twice a turn, so this one gives way to what it feels. And a
wrist turns by no more than its range: there the hand lets go, draws back, turns back by half a
turn, which is the same grip for two fingers, and goes on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements.body import LOST, THERE, Body, Place, Short, movement

TURNS_S = 1.5
"""How fast it turns, radians a second: 86 degrees."""
RAMP_S = 0.2
GIVES, GIVES_M = 1 / 3, 0.01
"""How much of what it feels it lets go of in a step, and how far it goes aside for that at the
most: pads that slide round a thing that has stopped hold nothing sideways either, and a hand that
only gives way walks off it."""
EVEN_STEPS, LATELY, HARD_STEPS = 1, 4, 2
"""Its own trailing reads as up to 2 N m while the wrist gathers speed, and as 0.4 once it turns
evenly, the same to 0.02 from one step to the next. So after so many steps of that it holds each
against the straight line through so many before it, and gives up where it was too far over that so
often running. A cap of 3 cm that stops got harder by 0.11 on our practice engine, wider ones by 0.2
to 0.35: then the pads slipped round them."""
RESTLESS = 4.0
"""In others' recordings of RoboLab's own arm the wrist feels up to 0.1 N m more in every step as
the hand turns, or jumps by 0.5 where the fingers are shut on something thin, with nothing in the
way. The line follows the one, and for the other a step has to be over it by so many times what the
steps so far were off it in the middle. That told a stop in 1 of 100 of those runs, and in 4 where
the hand held something thin. Held against the middle one of 8 steps it was 26 and 49."""
ALIKE_STEPS = 16
"""A new grip feels another moment of the arm's own, since the hand has turned back. Only where so
many steps, a quarter of a turn, have felt alike are its first ones held against those before it."""
SPARE_RAD = 0.35
"""How far from its limit the wrist ends a turn. It is sent ahead of its way by what it trails, and
nothing is sent past a limit, so nearer to it the wrist slows down, and that reads as a stop."""
LEAST_RAD, REST_RAD = 0.2, 0.05
"""It grips anew where the wrist has less than this left, and what is left of a turn is not worth it
where it is less than that."""
BACK_M, BACK_M_S, IN_M_S = 0.04, 0.2, 0.1
"""How far it draws back for a new grip: twice as far as its tips reach beyond the tool point."""


class Params(v._Params):
    degrees: float = Field(ge=-1080.0, le=1080.0)
    most_nm: float = Field(0.08, ge=0.05, le=5.0)


CARD = (
    "Close on a knob, tap or cap and turn it round the line the fingers point along: by so many "
    "degrees, 3 turns at most, clockwise as you look along them, which shuts a cap, below 0 the "
    "other way. Where the wrist runs out it lets go, draws back 4 cm, turns back and grips again. "
    "Ends at a stop, where it gets harder by most_nm, 0.08 if left out, more on a restless arm, "
    "but not in a grip's first 30 degrees. Says how far the hand turned, not the thing."
)


@dataclass
class _Felt:
    """What each step of a turn felt, newton metres against it, and what that says of a stop."""

    most_nm: float
    before: list[float] = field(default_factory=list)
    """All of the grips before this one."""
    steps: list[tuple[int, float]] = field(default_factory=list)
    """This grip's, each with its number."""
    off: list[float] = field(default_factory=list)
    """How far each was off what the ones before it had led to expect."""
    odd: list[float] = field(default_factory=list)
    """The same of the last ones running that were too hard, until the next tells what they are."""
    bounds: list[float] = field(default_factory=list)
    """By how much more each would have had to be over that to be told as a stop."""
    rose: float = 0.0
    """The most that one was over it."""

    def anew(self) -> None:
        """The hand has gripped again, turned otherwise, so the line begins anew."""
        self.before += [felt for _, felt in self.steps]
        self.steps, self.odd = [], []

    def over(self, step: int, felt: float) -> float:
        """By how much this one is too hard, or 0 where it is not, or where nothing tells yet."""
        if len(self.steps) >= 2:
            line = np.array(self.steps[-LATELY:])
            due = float(np.polyval(np.polyfit(line[:, 0], line[:, 1], 1), step))
        elif len(self.before) >= ALIKE_STEPS and np.ptp(self.before) <= self.most_nm:
            due = float(np.median(self.before))  # it has felt alike all round
        else:
            self.off += [abs(felt - last) for _, last in self.steps]
            self.steps.append((step, felt))
            return 0.0
        usual = float(np.median(self.off)) if len(self.off) > 2 else max(self.off, default=0.0)
        bound = max(self.most_nm, RESTLESS * usual)
        self.bounds.append(bound)
        self.rose = max(self.rose, more := felt - due)
        if more > bound:
            self.odd.append(more)
            return more
        self.off += [*self.odd, abs(more)]
        self.odd = []
        self.steps.append((step, felt))
        return 0.0


def _wrings(body: Body, fingers: np.ndarray) -> float:
    """What turns the hand clockwise round the line of its fingers, newton metres, by what each
    joint's spring gives way to. The last joint turns round that same line, so what pushes on the
    tool point adds nothing to it."""
    if not body.joint:
        return 0.0
    columns = np.vstack((body._moves, kinematics.jacobian(body.arm.q)[3:]))
    springs = kinematics.STIFFNESS_NM * body._rest[3:]
    return float(np.linalg.solve(columns @ columns.T, columns @ springs)[3:] @ fingers)


def _room(body: Body, fingers: np.ndarray, way: float) -> float:
    """How far the wrist can still turn the hand that way, radians."""
    q = body.arm.leaves()[2]
    goes = way * float(kinematics.jacobian(q)[3:, 6] @ fingers)
    low, high = kinematics.LIMITS_RAD[6]
    return float(high - q[6] if goes > 0 else q[6] - low) - SPARE_RAD


async def _turns(body: Body, by: float, way: float, felt: _Felt) -> tuple[float, float, str]:
    """Turn by so much: how far the hand had turned when it got too hard or at the end, by how much
    harder it got if that was too much, else 0, and how it ended."""
    at, turn, _ = body.arm.leaves()
    fingers = matrix(turn)[:, 0]
    aside: np.ndarray = np.zeros(3)
    told, gone, speed = 0.0, 0.0, 0.0
    waits, even, step, began, last = 0, 0, 0, body.arm, body.arm
    over: list[tuple[float, float]] = []

    def onto(body: Body) -> Place | None:
        nonlocal aside, told, gone, speed, waits, even, step, last
        if body.arm is not began:
            by_now = multiply(body.arm.turn, last.turn * [1, -1, -1, -1])
            turns = 2 * float(np.copysign(1.0, by_now[0]) * by_now[1:] @ fingers) * way
            was, gone, step, last = gone, gone + turns, step + 1, body.arm
            if even >= EVEN_STEPS and not waits:
                if more := felt.over(step, -way * _wrings(body, fingers)):
                    over.append((was, more))
                else:
                    over.clear()
        if len(over) >= HARD_STEPS or gone >= by - 0.01 or waits > 8:
            return None
        even = even + 1 if speed == TURNS_S else 0
        speed = min(TURNS_S, speed + TURNS_S * body.step_s / RAMP_S)
        on = min(speed * body.step_s, by - told)
        waits = waits + 1 if on < speed * body.step_s else 0
        told += on
        aside = aside + GIVES * body.yields(body.felt)
        aside *= min(1.0, GIVES_M / max(float(np.linalg.norm(aside)), 1e-9))
        spins = way * on / body.step_s * fingers
        return Place(at + aside, multiply(turned(fingers, way * told), turn), np.zeros(3), spins)

    end = await body.led(onto)
    return (over[0][0], over[-1][1], end) if len(over) >= HARD_STEPS else (gone, 0.0, end)


async def _anew(body: Body, way: float) -> None:
    """Let go, back along the fingers, half a turn back, and the same grip again."""
    at, turn, _ = body.arm.leaves()
    fingers = matrix(turn)[:, 0]
    await body.open()
    await body.line(at - BACK_M * fingers, speed=BACK_M_S)
    away, begun, _ = body.arm.leaves()

    def where(share: float) -> tuple[np.ndarray, np.ndarray]:
        return away, multiply(turned(fingers, -way * math.pi * share), begun)

    if await body.way(where, 0.0, math.pi, speed=BACK_M_S) != THERE:
        raise Short("Stopped: something is in the way of the open hand as it turns back.")
    if await body.line(at, speed=IN_M_S) != THERE:
        raise Short("Stopped: something is in the way of the open hand as it comes back.")
    await body.close()


async def run(body: Body, p: Params) -> str:
    asked, way = math.radians(abs(p.degrees)), math.copysign(1.0, p.degrees)
    if asked < v.ARRIVED_RAD:
        raise Short("Not moved: name 3 degrees or more.")
    if not body.arm.holds:
        await body.close()
        if not body.arm.holds:
            raise Short("Not turned: the hand closed on nothing.")
    done, grips, stops, end, felt = 0.0, 1, 0.0, "", _Felt(p.most_nm)
    while asked - done > REST_RAD and not stops and end != LOST:
        fingers = matrix(body.arm.leaves()[1])[:, 0]
        room = _room(body, fingers, way)
        if room < min(asked - done, LEAST_RAD):
            body.done.append(f"the hand turned {math.degrees(done):.0f} degrees in {grips} grips")
            await _anew(body, way)
            felt.anew()
            body.done.pop()
            grips += 1
            if not body.arm.holds:
                so_far = _said(done, way)
                raise Short(f"What it turned is gone from between the fingers after {so_far}.")
            continue
        gone, stops, end = await _turns(body, min(asked - done, room), way, felt)
        done += gone
        if end != LOST and not stops and gone < REST_RAD / 2:
            raise Short(f"Stopped, the hand turns no further: {_said(done, way)}.")
    said = f"{_said(done, way)}{'' if grips == 1 else f' in {grips} grips'}, took {body.took:.1f} s"
    if end == LOST:
        raise Short(f"What the hand held is gone. Until then it turned {said}.")
    if stops:
        raise Short(f"Stopped, it got harder by {stops:.2f} N m: the hand turned {said}.")
    if not felt.bounds:
        return f"The hand turned {said}: too short a way to feel a stop on."
    rests = f"The hand turned {said}, and it got harder by {felt.rose:.2f} N m at the most."
    if (least := float(np.median(felt.bounds))) <= p.most_nm:
        return rests
    return f"{rests} The arm is restless: no stop under {least:.2f} N m could be told."


def _said(radians: float, way: float) -> str:
    return f"{math.degrees(radians):.0f} degrees {'clockwise' if way > 0 else 'anticlockwise'}"


twist = movement(run)
