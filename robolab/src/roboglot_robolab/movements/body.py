"""What a movement moves with.

A movement is a small policy for one thing an arm does. It takes what the pilot chose, runs its own
loop at the control rate, stops by its own rule, and says what happened. It never picks a target,
changes a number it was given, or tries again: the pilot does, from what the answer says.

It knows the arm through a `Body` alone: read it, take it along a line or any other way while asking
what it feels, close the hand, open it, wait. What it feels is reckoned from the joints, which are
springs, as a real arm's are that is told its load: how far each is off where it is due is how hard
something pushes on the hand. So nothing here is about one arm, one job or one scene."""

from __future__ import annotations

import asyncio
import json
import math
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import wraps
from itertools import pairwise
from typing import Any

import numpy as np

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    base_for_point,
    conjugate,
    matrix,
    multiply,
    pad_forward,
    point_ahead,
    segment,
    slerp,
    turned,
)
from roboglot_robolab.wrist import STEPS

THERE, TOUCHED, BLOCKED, LOST = "there", "touched", "blocked", "lost"
"""How a way ends: at its end, where the movement's own rule stopped it, where the arm went no
further, or where what the hand held was gone."""

TOUCH_N = 5.0
"""A touch: so many newtons more against the way than on the way before (`touch`). In what others
recorded of RoboLab's own arm, at 1 to 40 cm a second, the push up and down stayed within about 1 N
of the middle one of the three steps before in 99 steps of 100 with an empty hand, and within 2 to
4 N with something in it. What the arm meets pushes with 1 N for each millimetre its drives are
ahead, which is a fifth of a second of its way, and does so from the first step on: 6 N at 3 cm a
second, 12 at 6, 40 at 20."""
BACK_STEPS, BACK_M_N = 3, 0.004
"""How far back a touch looks: over so much of its way for each of its newtons, and over three steps
at the least. A push grows by what the arm is sent on, 1 N or less for each millimetre. So at 2 cm a
second it never grows by 5 N in three steps; over 2 cm of way it does, in the second or third step
of a touch. What is read in free air stays as near to the middle of these as to that of three."""
FREE_FROM, FREE_STEPS, FREE_OLD, TOLD_STEPS = 3, 15, 5, 4
"""What pushes is counted from what the hand read in free air just before (`Body.usual`). From where
the arm has been sent on evenly for so many steps, and is at its speed, its last so many readings
are kept, and it goes by the middle one of the oldest so many of them. What a soft thing pushes back
with grows by some tenths of a newton in a step, so the newer ones tell nothing, and the last so
many never count: a touch is told within these. In what others recorded of RoboLab's own arm a shut
hand read between 1.6 N too little and 1 too much along its way there, in 98 steps of 100. What it
touches sooner counts from nothing: while the arm gathers speed a light touch is not told yet, so
what it reads by then may be the thing."""
STILL_M = 0.0005
BEARS_KG = 0.2
"""What hangs on an open hand is told from here on. On our practice engine 9 of 10 things of 200 g
were, and 5 of 12 of 100 to 150 g."""
PAST_M = 0.02
"""How far beyond its end a way is laid out that has to feel up to there (`Body.past`). Over the
last fifth of a second its drives make up what they trail by, and they push only as far as they are
ahead."""
EDGE_STEPS, EDGE_N = 3, 40.0
"""While the arm gathers speed and loses it, its own weight reads as a push, in free air too: in the
first steps of a way and from its last on, by as many newtons as this for each metre a second."""
LEANS_RAD = math.radians(1.0)
"""A hand that leans by so much more than it is to lean may lean over its other finger instead."""
STILL_LEANS_RAD = math.radians(5.0)
"""A hand that has turned by less than this since it was leaned for something heavy leans for it
still."""
FINGER_M = 0.01
"""How far a finger reaches beyond the face of its pad, about, which is what goes down with the pad
as the hand leans."""
NUMB_M = 0.02
"""From how far on an answer says that the arm went to a side where it has little hold to it."""
HOLDS = 0.4
"""What share of its push to the side gets through there. By the law of `sideways.py`, sent as far
ahead as that says, it is between 0.34 and 0.76 of what it is with full hold."""
OFF_M, OFF_M_S = 0.03, 0.1
"""How far and how fast at the most something is lifted before the arm knows its weight: it comes
off what it stands on, which pushes too. Of what weighed over 600 g in those recordings 12 of 14
stayed in the hand where its first 5 cm went slower than 0.12 m/s, and 51 of 95 where they went
faster. Under 250 g it made no difference."""

ASKS_STEPS = STEPS + 2
"""For so many steps, 0.4 s, a hand whose fingers have run shut on its way goes on before what it
held counts as gone. For it may have slid down in the hand to where it is thin, and that only the
wrist tells, after `wrist.STEPS` of them. In a test on RoboLab's own simulator 58 answers that said
"gone" could be held against where things were: 56 were true, and in both of the others something
thin hung there still. The pilot opened the hand in the air to free it."""


class Short(Exception):
    """A movement that ends before it has done what it was asked, with what it says of that."""


class Gone(Short):
    """The same on a lift, where nothing hangs in the hand any more. `how` says it in half a
    sentence, for a movement that knows more of why."""

    def __init__(self, said: str, how: str) -> None:
        super().__init__(said)
        self.how = how


def call(verb: str, **params: Any) -> str:
    """A call ready to send, for an answer that names what can go next. In our practice flights the
    small LLM sent its own call once more with the one number that the answer had named in 28 of 30
    cases, and the other movement that an answer had named without any in 2 of 64."""
    return f"`{verb}` {json.dumps(_short(params))}"


def _short(one: Any) -> Any:
    """The same with its numbers as long as a pilot writes them: a millimetre is enough."""
    if isinstance(one, dict):
        return {name: _short(value) for name, value in one.items()}
    if isinstance(one, list | tuple):
        return [_short(value) for value in one]
    return round(one, 3) + 0.0 if isinstance(one, float) else one


Where = Callable[[float], tuple[np.ndarray, np.ndarray]]
"""The tool point and the hand's turn at a share of a way, from 0 to 1."""
Begin = tuple[np.ndarray, np.ndarray, Any]
"""Where a way begins: the tool point, the hand's turn and the joints there."""
Lay = Callable[[Begin], tuple[Where, float, float]]
"""A way by where it begins, and how long it is, metres and radians."""
Way = tuple[Lay, float]
"""One with the speed that it is gone at, metres a second."""
SLOWER = (1.0, 2.0, 4.0)
"""So many times as slowly ways are tried on which a joint would have to turn too fast."""

LATE, LATE_S = 1.5, 0.5
"""A way takes markedly longer than its speed asks for: so many times as long, and so much more."""


@dataclass(frozen=True)
class Place:
    """Where one step of a way goes that is found as it is gone (`Body.led`)."""

    at: np.ndarray
    turn: np.ndarray
    goes: np.ndarray
    """How fast the way goes on there, metres a second. An arm is sent ahead by what it trails at
    that speed. What it only gives way by is not part of it."""
    spins: np.ndarray
    """And how fast it turns, radians a second."""


@dataclass
class Body:
    """The arm of one session while one movement has it."""

    ctx: VerbContext
    arm: v.Arm
    """The newest reading."""
    began: v.Arm
    joint: bool
    """Whether its joints are what it is sent, so that what they are told is known."""
    done: list[str] = field(default_factory=list)
    """What has been done so far, in the words of the answer."""
    named: float | None = None
    """The speed that the call names, metres a second, if it does."""
    shown: str = ""
    """What the looks showed in its way where it was told to go anyway (`over.in_the_way`)."""
    slower: bool = False
    """Whether a way at that speed took markedly longer, so that the arm could follow."""
    bare: bool = False
    """Whether the hand was shut on nothing as the movement began (`verbs._Memory.bare`), or holds
    nothing by the movement's own rule. 3 of 54 `tip_over` in our practice flights ended at once
    with something "gone" that was never there."""
    grips: bool = False
    """Whether the movement has told the hand to close or to open. It says itself then what came of
    that."""
    sticks: bool = False
    """Whether the fingers may only have stuck on nothing where something is lost on the way: no
    weight of it is known, and the movement does not say so itself (`verbs.STUCK`)."""
    aside: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """How far beside its way the tool point is sent, metres. The arm gives way by about 1 mm to a
    newton, so this is how a movement presses to a side while it goes: it sets it anew in `until`,
    by what it feels. Every way begins with none, from where the arm stands by then."""
    presses: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """How hard it presses besides, newtons along x, y and z: each joint is sent ahead of its place
    by what its spring gives way to that (`leans`). Every way begins with none of this either."""
    even: int = 0
    """For how many steps running a way has gone on, and round, by as much as in the one before."""
    free: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=FREE_STEPS))
    """What the hand read in the last of these steps, newtons along x, y and z."""
    numb_m: float = 0.0
    """How far it went to a side with little hold to that side, metres. It feels no push there."""
    turns_on: bool = False
    """Whether it did not get to its place there, since it still turned."""
    held_at: np.ndarray | None = None
    """Where the tool point was on a way as the fingers last stood still on something. What is lost
    slid out from there on: until they are shut on nothing the hand goes on. It stays None with
    something thin: they are shut on that all along, and the wrist says late that it is gone."""
    pressed: v.Arm | None = None
    """The arm as it was where a way ended before its time last: still sent on against what had
    stopped it."""
    _off: tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (np.zeros(10),) * 2)
    """How far the arm was off where it was due, one step ago and now: the tool point along x, y and
    z, metres, and then each joint, radians."""
    _moved: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """How far it went in the last step."""
    _asked: int = 0
    """For how many steps running the wrist has yet to tell whether something thin is held still."""

    @classmethod
    async def of(cls, ctx: VerbContext) -> Body:
        transport: Any = ctx.transport
        arm = await v._read(ctx)
        if not arm.as_sent:
            arm = await v._let_off(ctx, begins=True)
        extras = (await transport.get_state()).extras
        joint = arm.q is not None and extras.get("action_space") == "joint"
        sticks = v._sticks(v._memory(ctx), arm)
        return cls(ctx, arm, arm, joint, bare=arm.bare, sticks=sticks)

    @property
    def step_s(self) -> float:
        return v._step_s(self.ctx)

    @property
    def has(self) -> bool:
        """Whether the hand holds something that it can lose, as far as the movement can know."""
        return self.arm.holds and not self.bare

    @property
    def took(self) -> float:
        return self.arm.t - self.began.t

    def takes(self, seconds: float, metres: float, speed: float | None) -> None:
        """Remember for the answer a way that takes markedly longer than the speed of the call."""
        if speed is None or speed != self.named or metres <= v.ARRIVED_M:
            return
        self.slower = self.slower or seconds > LATE * metres / speed + LATE_S

    @property
    def _rest(self) -> np.ndarray:
        """How far off its place each joint would come to rest by what pushes on the arm now."""
        last, now = (off[3:] for off in self._off)
        return self.arm.rests(last, now, self.step_s)

    @property
    def _moves(self) -> np.ndarray:
        """How far the tool point goes with each joint, metres a radian, (3, 7)."""
        return kinematics.levers(self.arm.q, pad_forward(self.arm.closure))

    @property
    def _gives(self) -> np.ndarray:
        """How far the tool point gives way to a push on it, metres a newton, (3, 3)."""
        moves = self._moves
        return np.asarray(moves @ moves.T / kinematics.STIFFNESS_NM)

    @property
    def felt(self) -> np.ndarray:
        """What pushes on the hand, newtons, along x, y and z, by the last step of a way or by how
        it stands (`still`). Good where the arm goes slowly or stands: what it trails by itself
        reads as a push too, and from another side than it goes. Nothing once the fingers have
        moved or a lift, until it goes or stands again.

        By what each joint's spring gives way to, and not by how far the tool point is off: that
        turns with the hand as the arm gives way, and read 30 N where 38 pushed. And by those joints
        alone that tell it (`verbs.TELLS`)."""
        if not self.joint:
            return np.zeros(3)
        tell = self.arm.tells
        moves, turns = self._moves[:, :tell], kinematics.STIFFNESS_NM * self._rest[:tell]
        return np.asarray(np.linalg.solve(moves @ moves.T, moves @ turns))

    def usual(self) -> np.ndarray:
        """What the hand read in free air on this way, newtons along x, y and z, from which what
        pushes now is counted. Nothing where the way has not gone on evenly for long enough."""
        before = list(self.free)[:-TOLD_STEPS][:FREE_OLD]
        return np.asarray(np.median(before, axis=0)) if len(before) == FREE_OLD else np.zeros(3)

    def yields(self, push: np.ndarray) -> np.ndarray:
        """How far the tool point gives way to a push, metres: farther to the side where the arm has
        little hold to that (`sideways.py`), so that a push of so many newtons gets through."""
        if not self.joint:
            return np.zeros(3)
        moves, loose = self._moves, [self.arm.loose and n in (0, 2) for n in range(7)]
        gives = np.where(loose, 1.0 / HOLDS, 1.0) / kinematics.STIFFNESS_NM
        return np.asarray(moves * gives @ (moves.T @ push))

    def unfelt(self, way: np.ndarray) -> float:
        """What share of a push along a way of length 1 the hand does not feel: with little hold to
        the side the part to that side, and else none."""
        aside = _one(np.cross(v._Z, self.arm.at))
        return float(way @ aside) ** 2 if self.arm.loose else 0.0

    def against(self, way: np.ndarray) -> float:
        """How hard something pushes on the hand against this way, newtons, if the hand may slip to
        a side as it gives way. What it stands on with rubbing tips pushes three to four times as
        hard as this says (`felt` is right there), but this is the quieter of the two and tells a
        touch best. Below 0 the hand is pulled along. 0 where nobody knows what the joints were
        told, which is so in `abs_ik`."""
        along, tell = _one(way), self.arm.tells
        if not self.joint or not along.any():
            return 0.0
        goes = along @ self._moves[:, :tell]
        return -kinematics.STIFFNESS_NM * float(goes @ self._rest[:tell] / (goes @ goes))

    def speed(self, way: np.ndarray) -> float:
        """How fast the tool point went along this way in the last step, metres a second."""
        return float(self._moved @ _one(way)) / self.step_s

    def leans(
        self,
        way: np.ndarray,
        newtons: float,
        start: np.ndarray,
        speed: float,
        besides: np.ndarray | None = None,
    ) -> None:
        """Push along a way of length 1 with so many newtons in the next step, on what is firm and
        on what gives way alike: it is sent from where the arm stands by now, so far along the way
        from `start`, where its row is, and as far ahead as its springs give way to that. After what
        falls away it goes at this speed at the most. `besides` is what it presses with to a side.
        To be called again after every step: nothing adds up in it, so nothing winds up where a
        thing is soft or not there yet."""
        gives, felt = self._gives @ way, self.felt
        besides = np.zeros(3) if besides is None else besides
        hard, most = -float(felt @ way), speed * kinematics.LAG_S / float(gives @ way)
        # The arm gives way aslant: what pushes on it from a side presses it on or lifts it off.
        aslant = float(gives @ (felt + hard * way + besides)) / float(gives @ way)
        self.aside = float((self.arm.at - start) @ way) * way
        self.presses = (min(newtons, max(0.0, hard) + most) - aslant) * way + besides

    # ── going ────────────────────────────────────────────────────────────────────────────────

    async def line(
        self,
        at: np.ndarray,
        turn: np.ndarray | None = None,
        *,
        speed: float,
        until: Callable[[Body], bool] | None = None,
        most_n: float | None = None,
        on: Sequence[Way] = (),
        fold: np.ndarray | None = None,
    ) -> str:
        """Go straight to a point, with the hand as it is or turning to `turn` on the way. `until`
        is asked after every step, and ends the way where it says so. So does a push of more than
        `most_n` newtons, or where none is named, an arm that is 2 cm behind. Raises what the
        kinematics say where the arm cannot go there, before anything moves. `on`: the ways that
        go on from there, for which the arm is to be folded by then. `fold`: the joints that it is
        to come to by the end of it all, where it can."""
        start, begun, _ = self.arm.leaves()
        end = begun if turn is None else turn
        way = float(np.linalg.norm(at - start))

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            return start + share * (at - start), slerp(begun, end, share)

        turns = v.angle_between(begun, end)
        return await self.way(
            where, way, turns, speed=speed, until=until, most_n=most_n, on=on, fold=fold
        )

    async def past(
        self,
        at: np.ndarray,
        *,
        speed: float,
        until: Callable[[Body], bool],
        most_n: float | None = None,
        by: float = PAST_M,
    ) -> str:
        """Go straight to a point and on beyond it, at an even speed until `until` ends the way. One
        that comes to rest at the point hardly pushes on its last centimetre, so what it meets there
        is not felt. To the point and no further where the arm cannot go on."""
        start, _, _ = self.arm.leaves()
        beyond = at + by * _one(at - start)
        try:
            return await self.line(beyond, speed=speed, until=until, most_n=most_n)
        except v._No:
            return await self.line(at, speed=speed, until=until, most_n=most_n)

    async def seek(
        self,
        at: np.ndarray,
        *,
        speed: float,
        newtons: float = TOUCH_N,
        by: Callable[[Body], bool] | None = None,
    ) -> str:
        """Go straight towards a point until something is touched: `THERE` where nothing was. `by`:
        the rule that tells it, if it is not a touch of so many newtons."""
        start, _, _ = self.arm.leaves()
        way, met = at - start, False
        rule = by or touch(way, newtons)

        def until(body: Body) -> bool:
            nonlocal met
            met = rule(body)
            return met or float((body.arm.at - at) @ way) >= 0.0

        end = await self.past(at, speed=speed, until=until)
        return THERE if end == TOUCHED and not met else end

    def level(self) -> tuple[np.ndarray, v.Angles] | None:
        """How a hand that leans for what is heavy is to be turned where it lets go of it, and which
        name that goes by. One that was turned about an upright line since leans as much, and what
        is level for it went round with it. None for a hand that does not lean for that, or that has
        been turned otherwise since."""
        level, now = v._memory(self.ctx).level, self.arm.leaves()[1]
        if level is None or v.angle_between(now, level[2]) <= STILL_LEANS_RAD:
            return None if level is None else level[:2]
        since = matrix(multiply(now, conjugate(level[2])))
        if float(since[2, 2]) < math.cos(STILL_LEANS_RAD):
            return None
        turn = multiply(turned(v._Z, math.atan2(since[1, 0], since[0, 0])), level[0])
        return turn, v.angles_of(turn, level[1])

    def goes(self, at: np.ndarray, turn: np.ndarray | None = None) -> None:
        """Raises what the kinematics say where the arm cannot go straight there from here. Nothing
        moves."""
        start, begun, _ = self.arm.leaves()
        end = begun if turn is None else turn
        metres, turns = float(np.linalg.norm(at - start)), v.angle_between(begun, end)
        self._laid(lambda s: (start + s * (at - start), slerp(begun, end, s)), metres, turns, 0.1)

    def reaches(self, ways: Sequence[Way]) -> tuple[float, np.ndarray, bool]:
        """How many of these ways the arm can go, each from where the one before it ends, with the
        share of the one on which it stops, and the last point that it comes to: each laid out for
        itself, or where it gets farther so, for those after it as well (`way`), which is the last
        that comes back."""
        best, last, looks = -1.0, self.arm.leaves()[0], False
        for ahead in (False, True):
            begin, done = self.arm.leaves(), 0
            share, at = 0.0, begin[0]
            while done < len(ways):
                lay, speed = ways[done]
                try:
                    leg = self._laid(*lay(begin), speed, begin, ways[done + 1 :] if ahead else ())
                except v._No:
                    share, at = self.share(ways[done], begin)
                    break
                at, done = leg.goal.at, done + 1
                begin = at, leg.goal.turn, leg.q
            if done + share > best:
                best, last, looks = done + share, at, ahead
            if done == len(ways):
                break
        return best, last, looks

    def share(self, way: Way, begin: Begin) -> tuple[float, np.ndarray]:
        """Which share of a way the arm can go that it cannot go to its end, and to which point."""
        best, at = 0.0, begin[0]
        for times in SLOWER:
            rows = self._rows([way], begin, times)
            many = len(kinematics.along(rows, begin[2]))
            if many > best * len(rows):
                best, mount = many / len(rows), rows[many - 1]
                at = mount[:3] + pad_forward(self.arm.closure) * matrix(mount[3:])[:, 0]
        return best, at

    def _rows(self, ways: Sequence[Way], begin: Begin, times: float = 1.0) -> np.ndarray:
        """Where the mount is to be in every control step of these ways, each from where the one
        before it ends, and gone so many `times` as slowly."""
        ahead, rows = pad_forward(self.arm.closure), list[np.ndarray]()
        for lay, speed in ways:
            where, metres, radians = lay(begin)
            strides = max(metres / speed, radians / v.TURN_RAD_S) / self.step_s * times
            if strides > 1e-3:
                shares = v._segments(strides, 1, from_rest=True, to_rest=True)
                rows += [base_for_point(*where(upto), ahead) for upto, _ in shares]
            begin = *where(1.0), None
        return np.array(rows).reshape(-1, 7)

    def goes_by(self, lays: Sequence[Lay], speed: float, begin: Begin | None = None) -> Begin:
        """The same for ways of any kind, each from where the one before it ends, the first from
        here or from where it is named, and how the arm stands at the end of them all."""
        begin = self.arm.leaves() if begin is None else begin
        for lay in lays:
            leg = self._laid(*lay(begin), speed, begin)
            begin = leg.goal.at, leg.goal.turn, leg.q
        return begin

    def leans_over(
        self,
        degrees: float,
        lays: Callable[[float], Sequence[Lay]],
        speed: float,
        meets: Callable[[float, Begin], str] = lambda tilt, end: "",
    ) -> float:
        """By which `tilt` the hand leans so far on ways that `lays` names for one: over the finger
        that is lower already, if either is and the arm can go them so, and else over the one where
        it `meets` nothing at their end, and then for which its joints turn less. Raises what the
        kinematics say where it can over neither."""
        _, turn, q = self.arm.leaves()
        now, lean = tilt(turn), math.radians(degrees)
        lower, ends = math.copysign(1.0, now), dict[float, tuple[bool, float]]()
        refused: v._No | None = None
        for side in (lower, -lower) if lean and abs(now) < lean + LEANS_RAD else (lower,):
            try:
                end = self.goes_by(lays(side * lean), speed)
            except v._No as no:
                refused = refused or no
                continue
            known = q is not None and end[2] is not None
            turns = float(np.linalg.norm(np.subtract(end[2], q))) if known else 0.0
            ends[side * lean] = bool(meets(side * lean, end)), turns
            if abs(now) >= STILL_LEANS_RAD:
                break
        if ends:
            return min(ends, key=ends.__getitem__)
        assert refused is not None
        raise refused

    async def way(
        self,
        where: Where,
        metres: float,
        radians: float,
        *,
        speed: float,
        until: Callable[[Body], bool] | None = None,
        most_n: float | None = None,
        on: Sequence[Way] = (),
        fold: np.ndarray | None = None,
    ) -> str:
        """The same along any way: `where` says where the tool point is and how the hand is turned
        at each share of it, `metres` and `radians` how long it is."""
        leg = await asyncio.to_thread(self._laid, where, metres, radians, speed, on=on, fold=fold)
        self.takes(len(leg.parts) * self.step_s, metres, speed)
        if most_n is not None:  # it is to press on something, and may move that
            v._touched(self.ctx)
        end = await self._go(leg, until, most_n)
        if radians > v.ARRIVED_RAD:  # by which name the hand's turn goes from here on
            memory = v._memory(self.ctx)
            turn = leg.goal.turn if end == THERE else self.arm.turn
            memory.angles = v.angles_of(turn, memory.angles)
        return end

    async def led(self, onto: Callable[[Body], Place | None]) -> str:
        """Go a way that is only found as it is gone. Before every step `onto` says where the tool
        point and the hand's turn go in it, a step from where they were sent last, and how fast that
        is by the way itself, or None where the way ends. Where a joint would have to turn too fast
        for that, the way goes on slower: one step of it takes two or more. Raises what the
        kinematics say where the arm cannot go on, and it stands there. One that feels nothing, in
        `abs_ik`, is blocked where it stays behind."""
        held, (_, _, q) = self.has, self.arm.leaves()
        row, due, comes = q, q, self.arm.at
        self._forget()
        while (place := onto(self)) is not None:
            mounts = base_for_point(place.at, place.turn, pad_forward(self.arm.closure))[None]
            found = kinematics.follow(mounts, row) if self.joint else None
            if isinstance(found, kinematics.Unreachable) and found.slower is not None:
                steps = math.ceil(found.slower)
                mounts = segment(kinematics.forward(row), mounts[0], steps)
                found = kinematics.follow(mounts, row)
            if isinstance(found, kinematics.Unreachable):
                await self._end(BLOCKED)
                raise v._No(found.why)
            for i, mount in enumerate(mounts):
                last, joints, speeds = self.arm, None, None
                if found is not None:
                    joints, row = found[i : i + 1], found[i]
                    goes = place.goes + np.cross(place.spins, mount[:3] - place.at)
                    goes = np.append(goes, place.spins) / len(mounts)
                    speeds = _solved(kinematics.jacobian(row), goes)[None]
                    speeds /= max(1.0, float(np.abs(speeds / kinematics.SPEED_RAD_S).max()))
                intent = v._pose_intent(mount, last.closed, 1, joints, speeds, _dropped(last))
                self.arm = await v._played(self.ctx, intent)
                self._went(last)
                if joints is not None and speeds is not None:
                    sent = np.clip(joints + last.lead_s * speeds, *kinematics.LIMITS_RAD.T)
                    due = self.arm.due(v._driven(due, sent, self.step_s))
                    self._off = (self._off[1], self._behind(due))
                if held and self.arm.asks:  # it stands meanwhile, for nothing sure leads the hand
                    if await self.tells() == LOST:
                        return LOST
                    due = row
                if held and not self.arm.holds:
                    return await self._end(LOST)
            comes = self._comes(comes, place.at)
            late = self._late(comes, place.at)
            if not self.joint and float(np.linalg.norm(late)) > v.STALL_M:
                return await self._end(BLOCKED)
        await self._end(TOUCHED)
        await self.still()
        memory = v._memory(self.ctx)
        memory.angles = v.angles_of(self.arm.turn, memory.angles)
        return await self.tells(TOUCHED) if held else TOUCHED

    def _gone(self) -> bool:
        """Whether what the hand held is gone by this step, as far as its fingers and its wrist have
        told: they are asked for `ASKS_STEPS`."""
        self._asked = self._asked + 1 if self.arm.asks else 0
        return not self.arm.holds and not 0 < self._asked < ASKS_STEPS

    async def tells(self, end: str = THERE) -> str:
        """How a way ended with something in the hand: `end`, or `LOST` where nothing is in it any
        more. Where its fingers have run shut it stands until the wrist has told."""
        goal = self._goal_here()
        for _ in range(ASKS_STEPS):
            if not self.arm.asks:
                break
            self.arm = await v._played(self.ctx, v._held(self.arm, goal, _dropped(self.arm)))
        return end if self.arm.holds else await self._end(LOST)

    def _laid(
        self,
        where: Where,
        metres: float,
        radians: float,
        speed: float,
        begin: Begin | None = None,
        on: Sequence[Way] = (),
        fold: np.ndarray | None = None,
    ) -> v._Leg:
        """A way as one row for every control step, with the joints, or `_No`. It begins where the
        arm is, or at `begin`, and ends a few millimetres beside its end where the arm has no hold
        there to come to rest from the side (`verbs._beside`)."""
        begin = self.arm.leaves() if begin is None else begin
        leg = self._laid_to(where, metres, radians, speed, begin, on, fold)
        if by := v._beside(leg):
            to = by * v._outward(leg.goal.at)

            def beside(share: float) -> tuple[np.ndarray, np.ndarray]:
                at, turn = where(share)
                return at + share * to, turn

            with suppress(v._No):
                leg = self._laid_to(beside, metres, radians, speed, begin, on, fold)
        return leg

    def _laid_to(
        self,
        where: Where,
        metres: float,
        radians: float,
        speed: float,
        begin: Begin,
        on: Sequence[Way],
        fold: np.ndarray | None,
    ) -> v._Leg:
        """The same right to its end. For one pose there are many ways to fold the arm, and from
        some it cannot go on: so these are the joints of a way that goes `on`, as far as that
        goes."""
        at, turn, q = begin
        (begins, _), (end_at, end_turn) = where(0.0), where(1.0)
        if (off := float(np.linalg.norm(begins - at))) > v.ARRIVED_M:  # it would start with a jump
            raise v._No(f"its way begins {100 * off:.1f} cm from where the hand is")
        goal = v._Goal(end_at, end_turn, v.angles_of(end_turn), speed, holds=self.arm.holds)
        times, tried, why = 1.0, 1.0, ""
        for _ in range(1 + v.STRETCHES):
            strides = max(metres / speed, radians / v.TURN_RAD_S) / self.step_s * times
            if strides <= 1e-3:
                return v._Leg(at, turn, goal, self.arm.closure, 0.0, 0.0, (), (0.0, 0.0), q=q)
            shares = [upto for upto, _ in v._segments(strides, 1, from_rest=True, to_rest=True)]
            points, turns = (np.array(x) for x in zip(*map(where, shares), strict=True))
            leg = v._Leg(
                at,
                turn,
                goal,
                self.arm.closure,
                metres,
                radians,
                tuple(((i + 1) / len(shares), 1) for i in range(len(shares))),
                (metres / strides, radians / strides),
                q=q,
                curve=(points, turns),
            )
            if not self.joint:
                return leg
            ahead = pad_forward(self.arm.closure)
            rows = [base_for_point(p, r, ahead) for p, r in zip(points, turns, strict=True)]
            more = self._rows(on, (end_at, end_turn, None))
            given = len(on) > 0 or fold is not None
            whole = kinematics.along([*rows, *more], q, fold)[: len(rows)] if given else more
            joints = whole if len(whole) == len(rows) else kinematics.follow(np.array(rows), q)
            if not isinstance(joints, kinematics.Unreachable):
                leg = replace(leg, joints=joints, q=joints[-1])
                return v._led([leg], q, self.step_s)[0]
            why = joints.why
            if joints.slower is None:
                raise v._No(why)
            tried, times = times, times * joints.slower
        why, _, _ = why.partition(": take ")
        cure = "so turn the hand otherwise, or begin somewhere else"
        raise v._No(f"{why}, even {tried:.1f} times as slowly, {cure}")

    async def _go(
        self, leg: v._Leg, until: Callable[[Body], bool] | None, most_n: float | None
    ) -> str:
        held, end = self.has, await self._goes(leg, until, most_n)
        return await self.tells(end) if held and end != LOST else end

    async def _goes(
        self, leg: v._Leg, until: Callable[[Body], bool] | None, most_n: float | None
    ) -> str:
        held, goal, sends = self.has, leg.goal, leg.sends(self.arm.lead_s)
        due = np.array(self.arm.at if sends is None else self.arm.q)
        self._forget()
        self.aside, self.presses = np.zeros(3), np.zeros(3)
        still, i, by, runs_on = 0, 0, math.inf if leg.parts else -math.inf, 0
        aside = float(np.linalg.norm((goal.at - leg.from_at)[:2])) > v.ARRIVED_M
        seen = [self.arm]
        poses = [(leg.from_at, leg.from_turn), *zip(*(leg.curve or ((), ())), strict=True)]
        strides = [(0.0, 0.0), *(_stride(*pair) for pair in pairwise(poses))]
        self.even = 0
        self.free.clear()
        while still < v.STILL_STEPS and self.arm.t < by and runs_on < v.STILL_STEPS:
            on_the_way = i < len(leg.parts)
            if not on_the_way and self._there(goal, seen if aside else ()):
                return THERE
            row = min(i, len(leg.parts) - 1)
            beside = self._beside(leg, row)
            last, self.arm = self.arm, await self._step(leg, row, beside)
            seen.append(self.arm)
            self._went(last)
            if sends is not None:
                due = v._driven(due, sends[row : row + 1] + beside, self.step_s)
                due = self.arm.due(due)
                self._off = (self._off[1], self._behind(due))
            elif leg.curve is not None:
                sent = leg.curve[0][row] + self.aside
                due = self._comes(due, sent)
                self._off = (self._off[1], np.append(self._late(due, sent), np.zeros(7)))
            evenly = on_the_way and np.allclose(strides[i], strides[i + 1], rtol=0.01, atol=1e-6)
            self.even = self.even + 1 if evenly else 0
            if self.even >= FREE_FROM:
                self.free.append(self.felt)
            if held and self._gone():
                return await self._end(LOST)
            # what slides down in the hand bears on it less meanwhile, and that is no touch
            if until is not None and not self._asked and until(self):
                await self._end(TOUCHED)
                if held:  # a weight that slips off reads as a push before the fingers have shut
                    met = self._off
                    await self.still()
                    self._off = met
                return TOUCHED
            edge = i < EDGE_STEPS or i >= len(leg.parts) - 1
            gathers = EDGE_N * leg.stride[0] / self.step_s if edge else 0.0
            if self._too_hard(held, None if most_n is None else most_n + gathers):
                return await self._end(BLOCKED)
            if on_the_way:
                by = self.arm.t + v.SETTLE_S
            elif float(np.linalg.norm(self._moved)) < STILL_M and not v._turns_back(last, self.arm):
                still += 1
            runs_on = runs_on + 1 if not on_the_way and v._runs_on(last, self.arm, goal) else 0
            i += 1
        there = self._there(goal, seen if aside else ())
        return THERE if there else await self._end(BLOCKED)

    def stopped(self, went: str) -> str:
        """How an answer begins where the arm did not get to the end of a way, but so far. Whether
        it still turns there is said at the answer's end."""
        at = v._numbers(self.arm.at)
        if v._drifts(self.arm):
            self.turns_on = True
            return f"NOT reached, {went}, at {at}"
        return f"The arm got no further, {went}, at {at}, and holds there"

    def _went(self, last: v.Arm) -> None:
        """Take in how far the last step went, how much of it to a side without hold there, and
        whether the fingers stood still on what they hold."""
        self._moved, thick = self.arm.at - last.at, self.arm.holds and not self.arm.thin
        if thick and abs(self.arm.gap_mm - last.gap_mm) < v.SLIPPED_MM:
            self.held_at = self.arm.at
        if self.arm.loose:
            aside = _one(np.cross(v._Z, self.arm.at))
            self.numb_m += abs(float(self._moved @ aside))

    def _there(self, goal: v._Goal, seen: Sequence[v.Arm]) -> bool:
        """Whether the arm has arrived, or stands as far aside as what it presses on lets it. On a
        way to the side it has to stay there too, by the last readings of it (`seen`)."""
        if seen and not v._rests(seen, goal):
            return False
        far = float(np.linalg.norm(self.aside))
        by = float(np.clip((self.arm.at - goal.at) @ _one(self.aside), 0.0, far))
        return self.arm.there(goal.at + by * _one(self.aside), goal.turn)

    def _beside(self, leg: v._Leg, row: int) -> np.ndarray:
        """What the joints of a row take on for the tool point to go `aside`, turned as it is, and
        to press."""
        if leg.joints is None or not (self.aside.any() or self.presses.any()):
            return np.zeros(7)
        q, aside = leg.joints[row], np.append(self.aside, np.zeros(3))
        moves = _solved(kinematics.jacobian(q), aside)
        if not self.presses.any():
            return moves
        # That is over a millimetre off at 3 cm, so once more by how the hand moves halfway there.
        moves = _solved(kinematics.jacobian(q + moves / 2), aside)
        return np.asarray(moves + self._moves.T @ self.presses / kinematics.STIFFNESS_NM)

    async def _step(self, leg: v._Leg, row: int, beside: np.ndarray) -> v.Arm:
        """One control step of a way, or the last of it once more."""
        joints, speeds = (None if r is None else r[row : row + 1] for r in (leg.joints, leg.speeds))
        if joints is not None:
            joints = np.clip(joints + beside, *kinematics.LIMITS_RAD.T)
        mount, load = leg.mount(leg.parts[row][0]), _dropped(self.arm)
        mount = np.append(mount[:3] + self.aside, mount[3:])
        if joints is not None and beside.any():
            # Where they come to, and not where they were to: the transport takes no joints that are
            # 2 mm off, it lays its own without their lead, and the arm brakes. That read as a push
            # of 150 to 375 N where 0 to 3 were.
            mount = kinematics.forward(joints[0])
        intent = v._pose_intent(mount, self.arm.closed, 1, joints, speeds, load)
        return await v._played(self.ctx, intent)

    def _behind(self, due: Any, arm: v.Arm | None = None) -> np.ndarray:
        """How far the arm, or that reading of it, is off where its joints are due by now."""
        arm = self.arm if arm is None else arm
        there = point_ahead(kinematics.forward(due), pad_forward(arm.closure))
        return np.append(arm.at - there, np.subtract(arm.q, due))

    def _comes(self, due: np.ndarray, sent: np.ndarray) -> np.ndarray:
        """Where the tool point is due a step later if nobody knows what the joints are told: nearer
        to where it is sent by the share of what is left that the drives make up in a step. So the
        faster it goes the more it trails, by 8 cm at 0.5 m/s, and that is not held up."""
        share = 1.0 - math.exp(-self.step_s / kinematics.LAG_S)
        return np.asarray(due + share * (sent - due))

    def _late(self, due: np.ndarray, sent: np.ndarray) -> np.ndarray:
        """How far the tool point is behind where it is due then, or beside it. Ahead of it nothing
        holds it up: by what others recorded RoboLab's own drives lag by less (`LEAD_S`)."""
        off, way = self.arm.at - due, _one(sent - due)
        return np.asarray(off - max(0.0, float(off @ way)) * way)

    def _too_hard(self, held: bool, most_n: float | None) -> bool:
        if most_n is None or not self.joint:
            return float(np.linalg.norm(self._off[1][:3])) > v.STALL_M + v.SAG_M * held
        return float(np.linalg.norm(self.felt)) > most_n

    async def _end(self, how: str) -> str:
        """The arm presses no more."""
        if how == LOST:
            v.is_bare(self.ctx, self.arm)
        self.pressed, self.arm = self.arm, await v._let_off(self.ctx)
        return how

    async def let_off(self) -> None:
        """What was sent last comes back to where the arm stands, so that it presses no more."""
        self.arm = await v._let_off(self.ctx)

    async def stand(self, steps: int) -> None:
        """Hold the arm at its place for so many steps."""
        for _ in range(steps):
            held = v._held(self.arm, self._goal_here(), _dropped(self.arm))
            self.arm = await v._played(self.ctx, held)

    async def close(self) -> None:
        self.arm, self.bare = await v._grip(self.ctx, self.arm, opened=False), False
        self.grips, self.sticks = True, False
        self._forget()

    async def open(self) -> None:
        self.arm, self.bare = await v._grip(self.ctx, self.arm, opened=True), False
        self.grips, self.sticks = True, False
        self._forget()

    def _forget(self) -> None:
        """What it felt and how fast it went before is no reading of what comes now."""
        self._off, self._moved, self._asked = (np.zeros(10), np.zeros(10)), np.zeros(3), 0

    async def still(self) -> np.ndarray:
        """Stand where the arm is until it moves no more, nor do its fingers, for a second at the
        most. What pushes on the hand then, newtons, along x, y and z: on a hand that stands
        nothing of it is what the arm trails by. Nothing where nobody knows what its joints are
        told."""
        goal = self._goal_here()
        for _ in range(round(1.0 / self.step_s)):
            last = self.arm
            intent = v._held(last, goal, _dropped(last))
            self.arm = await v._played(self.ctx, intent)
            if self.joint and self.arm.q_sent is not None:
                self._off = self._behind(self.arm.q_sent, last), self._behind(self.arm.q_sent)
            shuts = abs(self.arm.closure - last.closure) >= v.GRIP_STILL
            if not shuts and float(np.linalg.norm(self.arm.at - last.at)) < STILL_M:
                break
        return self.felt

    async def lift(
        self,
        metres: float,
        *,
        speed: float,
        turn: np.ndarray | None = None,
        clear: float | None = None,
        out_m: float = 0.0,
        began: np.ndarray | None = None,
    ) -> bool:
        """Go straight up with what the hand holds, until the arm bears it and knows its weight.
        Where it is to turn to `turn` meanwhile, it does so from `clear` metres on, as `turning`
        does, or first of all, as `rolling` does with something that goes `out_m` beside the tool
        point. Whether it got there. `began`: where the tool point was as a way of several such
        lifts began, if this is not the first of them."""
        start, memory = self.arm.leaves()[0] if began is None else began, v._memory(self.ctx)
        held, leg = self.has, await asyncio.to_thread(self._up, metres, speed, turn, clear, out_m)
        self.takes(len(leg.parts) * self.step_s, metres, speed)
        if turn is not None:
            memory.angles = v.angles_of(turn, memory.angles)
        self._forget()
        try:
            self.arm, there = await v._go(self.ctx, self.arm, leg)
        except v._Lost as lost:
            await self.let_off()
            memory.weight = None
            if await self.tells() == LOST:
                rose = float(lost.firm.at[2] - start[2])
                raise self.ran_shut(rose, lost.firm.thin) from None
            left = max(0.0, float(leg.goal.at[2] - self.arm.leaves()[0][2]))
            turns = None if turn is None else 0.0
            return await self.lift(left, speed=speed, turn=turn, clear=turns, began=start)
        if held and await self.tells() == LOST:
            raise self.ran_shut(float(self.arm.at[2] - start[2]), False)
        self.sticks = self.sticks and v._sticks(memory, self.arm)
        if not there:
            await self.let_off()
        up = float(leg.goal.at[2] - self.arm.at[2]) <= v.ARRIVED_M
        return there or (up and v._drifts(self.arm) != 0.0)  # what still turns there has come up

    def ran_shut(self, rose_m: float, thin: bool) -> Gone:
        """What is said where a hand had nothing any more so far up on a lift."""
        v._memory(self.ctx).weight, self.sticks = None, False
        gone = "its fingers ran shut"
        if thin:
            gone = "its wrist read nothing thin between the fingers any more"
        how = f"{gone} {100 * rose_m:.0f} cm further up"
        return Gone(
            f"Nothing hangs in the hand: {how}, took {self.took:.1f} s. It slipped out, or they "
            "had stopped on nothing.",
            how,
        )

    def _up(
        self,
        metres: float,
        speed: float,
        turn: np.ndarray | None,
        clear: float | None,
        out_m: float,
    ) -> v._Leg:
        """The way of `lift`. Where the arm cannot lean first, it leans on the way up."""
        start, begun, _ = begin = self.arm.leaves()
        at = start + np.array([0.0, 0.0, metres])
        first = turn is not None and clear is None
        if turn is not None and first:
            with suppress(v._No):
                half_m = max(self.arm.gap_mm / 2000, out_m)
                lay = rolling(at, turn, speed=speed, half_m=half_m)
                return self._laid(*lay(begin), speed)
        lay = turning(at, begun if turn is None else turn, speed=speed, clear=clear or 0.0)
        leg = self._laid(*lay(begin), speed)
        self.done += ["leaned on the way up and not before it"] if first else []
        return leg

    def bears(self) -> str | None:
        """What hangs in the hand, by the weight the arm bears, in the words of an answer: from
        100 g on, and None where nobody knows it, which is so in `abs_ik`."""
        return v._carries(v._memory(self.ctx).weight, self.arm, self.began.t)

    async def bears_kg(self) -> float:
        """What hangs on a hand that grips nothing, by how the arm stands at the end of its way, or
        0: something of `BEARS_KG` and more. What the arm knew of a weight before is forgotten."""
        await self.still()
        memory = v._memory(self.ctx)
        memory.weight = None
        self.arm = await v._hung(self.ctx, self.arm, self._goal_here())
        return 0.0 if memory.weight is None else round(memory.weight[1] / v.G_M_S2, 1)

    def _goal_here(self) -> v._Goal:
        at, turn, _ = self.arm.leaves()
        return v._Goal(at, turn, v.angles_of(turn), v.SPEED_MIN_M_S)


def straight(at: np.ndarray, turn: np.ndarray, about: np.ndarray | None = None) -> Lay:
    """The straight way to a point on which the hand turns evenly, if at all: the shorter way round,
    or the one that goes `about` a line, by the right hand."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        start, begun, _ = begin
        far, askew = float(np.linalg.norm(at - start)), v.angle_between(begun, turn)
        if about is None or (short := shorter(begun, turn)) @ about >= 0:
            return lambda s: (start + s * (at - start), slerp(begun, turn, s)), far, askew
        rest = math.tau - askew

        def where(s: float) -> tuple[np.ndarray, np.ndarray]:
            return start + s * (at - start), multiply(turned(-short, s * rest), begun)

        return where, far, rest

    return lay


def shorter(begun: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """The line that a hand turns about from one turn to another, the shorter way round."""
    return v._turn(begun, slerp(begun, turn, 0.5))


def half_round(begun: np.ndarray, turn: np.ndarray) -> bool:
    """Whether it is so near half a turn from one to the other that both ways round are as long."""
    return bool(math.pi - v.angle_between(begun, turn) <= v.HALF_TURN_RAD)


def turning(at: np.ndarray, turn: np.ndarray, *, speed: float, clear: float = 0.0) -> Lay:
    """The straight way to a point on which the hand turns as fast as it may, and not evenly over
    the whole of it: from `clear` metres on, and up to there it goes at `OFF_M_S` at the most."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        start, begun, _ = begin
        metres, slow = float(np.linalg.norm(at - start)), min(speed, OFF_M_S)
        off = min(clear, metres)
        first, turns = off / slow, 1.5 * v.angle_between(begun, turn) / v.TURN_RAD_S
        whole = first + max((metres - off) / speed, turns)

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            now = share * whole
            along = now * slow if now < first else min(metres, off + (now - first) * speed)
            done = min(max(now - first, 0.0) / turns, 1.0) if turns else 1.0
            done *= done * (3.0 - 2.0 * done)
            return start + along * _one(at - start), slerp(begun, turn, done)

        return where, metres, whole * v.TURN_RAD_S

    return lay


def rolling(at: np.ndarray, turn: np.ndarray, *, speed: float, half_m: float) -> Lay:
    """The straight way up to a point on which the hand first leans where it is, and rises meanwhile
    by no more than its lower finger goes down, or the lower side of what it holds, `half_m` from
    the middle between the pads. So that rolls over one of its own lower edges, and what it stands
    on bears it until the hand leans."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        start, begun, _ = begin
        metres, angle = float(np.linalg.norm(at - start)), v.angle_between(begun, turn)
        turns = 1.5 * angle / v.TURN_RAD_S

        def rise(done: float) -> float:
            return min(metres, (half_m + FINGER_M) * math.sin(angle * done))

        whole = turns + (metres - rise(1.0)) / speed

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            now = share * whole
            done = min(now / turns, 1.0) if turns else 1.0
            done *= done * (3.0 - 2.0 * done)
            along = min(metres, rise(done) + max(now - turns, 0.0) * speed)
            return start + along * _one(at - start), slerp(begun, turn, done)

        return where, metres, whole * v.TURN_RAD_S

    return lay


def tilt(turn: np.ndarray) -> float:
    """How far off level the line is on which the pads close, radians: over 0 where the finger on
    its near side is the lower one."""
    return math.asin(float(np.clip(matrix(turn)[2, 1], -1.0, 1.0)))


def leaning(turn: np.ndarray, to: float) -> np.ndarray:
    """The hand turned the shortest way to such a `tilt`, or as it is, if it leans that far."""
    level, now = np.cross(matrix(turn)[:, 1], v._Z), tilt(turn)
    if not to or math.copysign(1.0, to) * now >= abs(to) or not level.any():
        return turn
    return multiply(turned(level, to - now), turn)


def lower_side(turn: np.ndarray) -> str:
    """Which way the hand leans: where its lower finger is, seen from the tool point."""
    return ways_of(-math.copysign(1.0, tilt(turn)) * matrix(turn)[:2, 1])


def ways_of(push: np.ndarray) -> str:
    """The way or the two that the most of it goes, in words."""
    most = float(np.abs(push).max())
    ways = [way[int(n < 0)] for n, way in zip(push, v._WAYS, strict=False) if abs(n) > most / 2]
    return " and ".join(ways)


def _dropped(arm: v.Arm) -> float | None:
    """What the drives are to be told of a weight that the hand has lost, and nothing before its
    wrist has told that: the arm would come down by it, and read that as a push."""
    return None if arm.asks else v._dropped(arm)


def _stride(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> Any:
    """How far it is from one point and turn to the next, metres and radians."""
    return float(np.linalg.norm(b[0] - a[0])), v.angle_between(a[1], b[1])


def _solved(columns: np.ndarray, way: np.ndarray) -> np.ndarray:
    """How far each joint turns for the hand to go so far and to turn so much."""
    return np.asarray(columns.T @ np.linalg.solve(columns @ columns.T + 1e-6 * np.eye(6), way))


def _one(way: np.ndarray) -> np.ndarray:
    return np.asarray(way / max(float(np.linalg.norm(way)), 1e-9))


class touch:
    """A rule for `until`: something stands against the way by so many newtons more than in the
    middle one of the steps before, as far as it looks back (`BACK_M_N`). So what pushes all the
    time, which is a weight or the arm itself, is no touch, and one odd step before does not hide
    one. Neither is what an arm trails by while it gathers speed."""

    def __init__(self, way: np.ndarray, newtons: float = TOUCH_N) -> None:
        self.way, self.newtons = way, newtons
        self.before: deque[tuple[float, float, np.ndarray]] = deque()
        self.was, self.gone, self.numb = 0.0, 0.0, False
        self.pushes, self.push = 0.0, np.zeros(3)
        """By how many newtons more it stood against the way in the last step than in that middle
        one, which is what the rule goes by, and by how much more it pushed then along x, y, z."""

    def __call__(self, body: Body) -> bool:
        before, felt = self.before, body.felt
        against, speed = body.against(self.way), body.speed(self.way)
        gathers, self.was = speed > 1.1 * self.was + 0.005, speed
        if self.numb != body.arm.loose:  # it feels less from here on, or more, and that is no push
            self.numb, self.pushes = body.arm.loose, 0.0
            before.clear()
        self.gone += speed * body.step_s
        while len(before) > BACK_STEPS and self.gone - before[0][0] > BACK_M_N * self.newtons:
            before.popleft()
        if len(before) > 1:
            self.pushes = against - sorted(n for _, n, _ in before)[len(before) // 2]
            self.push = felt - np.median([one for *_, one in before], axis=0)
        before.append((self.gone, against, felt))
        return self.pushes > self.newtons and not gathers


def movement(
    run: Callable[[Body, Any], Awaitable[str]],
) -> Callable[[VerbContext, Any], Awaitable[VerbResult]]:
    """A verb out of a movement's own loop: it has the arm to itself, and its answer ends with the
    state line. The loop returns what it says, or raises `Short` with why it ended early."""

    @wraps(run)
    async def execute(ctx: VerbContext, p: Any) -> VerbResult:
        transport: Any = ctx.transport
        async with transport.move_lock:
            body: Body | None = None
            try:
                body = await Body.of(ctx)
                body.named = p.speed if "speed" in getattr(p, "model_fields_set", ()) else None
                said = await run(body, p)
                if v._unheld(body.arm):  # after a touch, say
                    await body.still()
                said += _besides(body)
                return VerbResult.success(f"{said} {v._line(ctx, await transport.get_state())}")
            except Short as short:
                return await v._failed(ctx, f"{short}{_so_far(body)}")
            except v._No as no:
                first = body is None or body.arm is body.began
                where = "Not moved" if first else "Stopped, since from here the arm cannot go on"
                return await v._failed(ctx, f"{where}: {no.wrong}.{_so_far(body)}")
            except v._Cut as cut:
                return await v._stopped(ctx, cut, f"Stopped: {cut.why}.{_so_far(body)}")

    return execute


def _so_far(body: Body | None) -> str:
    if body is None:
        return ""
    lost = body.sticks and body.arm.closed and not body.arm.holds
    return f"{v._before(body.done)}{v.STUCK if lost else ''}{_besides(body)}"


def _besides(body: Body) -> str:
    """What an answer says at its end, however the movement went."""
    said, held = "", body.began.holds and body.arm.holds and not body.grips
    if held and (gap := v._slipped(body.began, body.arm)) is not None:
        said += f" {v._capital(gap)}."
    if body.shown:  # and not what would have gone instead
        said += f" It went anyway, though by the looks {body.shown.partition('. ')[0].rstrip('.')}."
    if body.slower:
        said += f" It went slower than speed {body.named:g}, so that the arm could follow."
    if body.numb_m >= NUMB_M:
        said += f" For {100 * body.numb_m:.0f} cm of its way the arm was weak to the side,"
        said += " and felt no push from there."
    if v._drifts(body.arm) and (body.turns_on or v._unheld(body.arm)):
        said += f" The arm {v._still_turns(body.arm)}"
    return said
