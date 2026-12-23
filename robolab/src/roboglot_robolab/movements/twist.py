"""Turn what the hand holds round the line on which its fingers point, as a knob, a tap or a cap.

A thing that turns has a line of its own, a few millimetres and degrees off the hand's. A hand that
turns stiffly round its own drags at it twice a turn, so this one gives way to what it feels. And a
wrist turns by no more than its range: there the hand lets go, draws back, turns back by half a
turn, which is the same grip for two fingers, and goes on.
"""

from __future__ import annotations

import math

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
EVEN_STEPS, LATELY, HARD_STEPS = 1, 8, 2
"""Its own trailing reads as up to 2 N m while the wrist gathers speed, and as 0.4 once it turns
evenly, the same to 0.02 from one step to the next. So after so many steps of that it goes by how
much harder it gets than in the middle one of so many steps before, and gives up where that has been
too much so often running. A cap of 3 cm that stops got harder by 0.11 on our practice engine, wider
ones by 0.2 to 0.35: then the pads slipped round them."""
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
    "Close on a knob, a tap or a cap and turn it round the line on which the fingers point: by so "
    "many degrees, 3 turns at most, clockwise as you look along them, which shuts a cap, below 0 "
    "the other way. Where the wrist runs out it lets go, draws back 4 cm, turns back and grips "
    "again. Ends where it gets harder by most_nm, 0.08 if left out, as at a stop, but misses one "
    "in the first 20 degrees. Says how far the hand turned: look whether the thing did."
)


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


async def _turns(
    body: Body, by: float, way: float, most_nm: float, before: list[tuple[float, float]]
) -> tuple[float, float, str]:
    """Turn by so much: how far the hand had turned when it got too hard or at the end, by how much
    harder it got if that was too much, else 0, and how it ended. `before` has what each step felt
    and by how much more that was than lately, from one grip to the next."""
    at, turn, _ = body.arm.leaves()
    fingers = matrix(turn)[:, 0]
    aside: np.ndarray = np.zeros(3)
    told, gone, speed = 0.0, 0.0, 0.0
    waits, even, began, last = 0, 0, body.arm, body.arm
    over: list[tuple[float, float]] = []

    def onto(body: Body) -> Place | None:
        nonlocal aside, told, gone, speed, waits, even, last
        if body.arm is not began:
            step = multiply(body.arm.turn, last.turn * [1, -1, -1, -1])
            was, gone = gone, gone + 2 * float(np.copysign(1.0, step[0]) * step[1:] @ fingers) * way
            last = body.arm
            hard = -way * _wrings(body, fingers)
            if even >= EVEN_STEPS and not waits:
                lately = [felt for felt, _ in before[-LATELY:]] or [hard]
                more = hard - float(np.median(lately))
                if more > most_nm:
                    over.append((was, more))
                else:
                    over.clear()
                    before.append((hard, more))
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
    done, grips, stops, end = 0.0, 1, 0.0, ""
    before: list[tuple[float, float]] = []
    while asked - done > REST_RAD and not stops and end != LOST:
        fingers = matrix(body.arm.leaves()[1])[:, 0]
        room = _room(body, fingers, way)
        if room < min(asked - done, LEAST_RAD):
            body.done.append(f"the hand turned {math.degrees(done):.0f} degrees in {grips} grips")
            await _anew(body, way)
            body.done.pop()
            grips += 1
            if not body.arm.holds:
                so_far = _said(done, way)
                raise Short(f"What it turned is gone from between the fingers after {so_far}.")
            continue
        gone, stops, end = await _turns(body, min(asked - done, room), way, p.most_nm, before)
        done += gone
        if end != LOST and not stops and gone < REST_RAD / 2:
            raise Short(f"Stopped, the hand turns no further: {_said(done, way)}.")
    said = f"{_said(done, way)}{'' if grips == 1 else f' in {grips} grips'}, took {body.took:.1f} s"
    if end == LOST:
        raise Short(f"What the hand held is gone. Until then it turned {said}.")
    if stops:
        raise Short(f"Stopped, it got harder by {stops:.2f} N m: the hand turned {said}.")
    if not before:
        return f"The hand turned {said}: too short a way to feel a stop on."
    rose = max(more for _, more in before)
    return f"The hand turned {said}, and it got harder by {rose:.2f} N m at the most."


def _said(radians: float, way: float) -> str:
    return f"{math.degrees(radians):.0f} degrees {'clockwise' if way > 0 else 'anticlockwise'}"


twist = movement(run)
