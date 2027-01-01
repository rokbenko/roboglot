"""How something hangs in the hand, by a look that shows it there.

An answer that only says that it is lifted leaves out what comes next: of 15 long things that hung
in the hand after such an answer, in a test on RoboLab's own simulator, 13 hung 20 degrees and more
off level, 10 of them 45 and more, and nobody said so. Where the lower end is decides how high it
has to go to clear something, and how high the tool point is once it stands. A look costs the arm no
time. Held against where things were in those flights, about 80 such looks told the lowest point
within 1 cm and the slant within a few degrees, wherever they showed the whole of the thing. A part
of it, or something else with it, was off by 8 to 25 cm, so its size has to be what it was before
(`Hangs.whole`), and where that is not known nothing is said."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import as_pose, matrix, pad_gap
from roboglot_robolab.movements import anew, bring, lies, tilts
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Body, call, ways_of
from roboglot_robolab.movements.over import Measured, _hangs, _stood

MOST, FEW = 3000, 12
"""So many points a thing may have here at the most: one of 20 by 30 cm has 2,000. And of so few
nobody can tell how long they are."""
LONG_M, SLIM = 0.12, 1.7
"""From which length on it counts as long, and by how many times that has to be more than what it is
across: the lean of what is shorter or stouter tells nothing."""
LOWER_M, LEAST_M = 0.004, 0.025
"""How much lower its lowest point is than the lowest that a look shows of it, and from how far
under the tool point on that is worth a word: the fingertips are nearly as low."""
AS_LONG, AS_WIDE, OFF_M = 0.2, 0.3, 0.025
"""By which share, and by how much besides, it may seem longer or shorter, and wider or narrower,
than it was before: past that the look shows a part of it, or something else with it."""
SLANTS_DEG, DOWN_DEG = 15.0, 75.0
"""From how far off level on that is said, and from where on it hangs straight down."""
SWUNG = math.cos(math.radians(SLANTS_DEG))
"""What hangs otherwise in the hand than before by more than the first has swung there."""
ASIDE_M = 0.02
"""And from how far beside the tool point on an answer says to which side that lower end is."""
ASKEW_DEG = 15.0
"""From so far off upright on an answer says so of what has an end to stand on: with less it comes
to stand by itself where it is let go."""
SPARE_M = 0.007
"""So much room over the ground the hand that turns it upright has at the end, or an answer names
another way: each look tells within that how low something hangs, and `stand_up` takes its own."""


@dataclass(frozen=True)
class Was:
    """What the hand holds, as it was known before."""

    sizes: tuple[float, ...]
    """How long, how wide and, where it stood, how high, metres."""
    along: np.ndarray
    """The way along which it is longest, as the hand is turned."""


@dataclass(frozen=True)
class Hangs:
    """What hangs from the hand in one look."""

    points: np.ndarray
    """What that shows of it, (n, 3)."""
    others: np.ndarray
    """And of all else."""
    at: np.ndarray
    """The tool point."""
    turn: np.ndarray

    @cached_property
    def low(self) -> np.ndarray:
        """From the tool point to its lowest point, or to the middle of an edge that is as low."""
        lowest = float(self.points[:, 2].min())
        end = self.points[self.points[:, 2] < lowest + s.CELL_M].mean(axis=0) - self.at
        return np.array([*end[:2], lowest - LOWER_M - self.at[2]])

    @cached_property
    def _line(self) -> tuple[np.ndarray, float, float]:
        off = self.points - self.points.mean(axis=0)
        axes = np.linalg.eigh(off.T @ off)[1].T[::-1]  # three of them for a single point as well
        long, wide, _ = np.ptp(off @ axes.T, axis=0) + s.CELL_M / 2
        return (axes[0] if axes[0][2] <= 0 else -axes[0]), float(long), float(wide)

    @property
    def longest(self) -> np.ndarray:
        """The way along which it is longest, down to its lower end."""
        return self._line[0]

    @property
    def sizes(self) -> tuple[float, ...]:
        """How long it is along that and how wide across, metres."""
        return self._line[1:]

    @cached_property
    def slant(self) -> float | None:
        """How far off level that way is, degrees, or None for what is not long."""
        long, wide = self.sizes
        if long < LONG_M or long < SLIM * wide:
            return None
        return math.degrees(math.asin(min(1.0, -float(self.longest[2]))))

    def whole(self, sizes: Sequence[float]) -> bool:
        """Whether it is as long and as wide as it was by other looks."""
        was = sorted(sizes, reverse=True)[:2]
        return all(
            abs(now - then) <= OFF_M + share * then
            for now, then, share in zip(self.sizes, was, (AS_LONG, AS_WIDE), strict=True)
        )

    def swung(self, was: Was) -> bool:
        """Whether something long hangs otherwise in the hand than it did."""
        now = self.longest @ matrix(self.turn)
        return self.slant is not None and abs(float(was.along @ now)) < SWUNG

    @property
    def words(self) -> str:
        """How it hangs, in one sentence, or nothing where that is no more than the fingertips."""
        down, beside = -float(self.low[2]), self.low[:2]
        if down < LEAST_M:
            return ""
        under = f"{100 * down:.0f} cm under the tool point"
        if self.slant is None or self.slant < SLANTS_DEG:
            return f"Its lowest point is {under}."
        far = float(np.linalg.norm(beside))
        side = f" and {100 * far:.0f} cm {ways_of(beside)}" if far >= ASIDE_M else ""
        slants = (
            "straight down" if self.slant >= DOWN_DEG else f"{self.slant:.0f} degrees off level"
        )
        return f"It hangs {slants}: its lower end is {under}{side}."


def seen(look: Any) -> Hangs | None:
    """What hangs in the hand in a look, or None where that does not show it."""
    if look is None or not look.state.readable:
        return None
    at, turn = _stood(look)
    mount, closure = as_pose(look.state.tool), float(look.state.gripper)
    space = s.Space.seen([look], s.body_of(look.state.q, mount, closure, s.lens_of(look)))
    with np.errstate(all="ignore"):
        told = _hangs(look, space.points, at, turn, float(pad_gap(closure)), True, MOST)
    if told is None or len(told[0]) < FEW:
        return None
    return Hangs(at + told[0] @ matrix(turn).T, space.points[told[1]], at, turn)


def as_measured(memory: Any, look: Any) -> Hangs | None:
    """The same as it was measured before the hand closed on it, or None where nobody has, or where
    a look shows that it hangs otherwise. The hand hides much of what it holds, and beside something
    else a look takes that for a part of it."""
    its = Measured.of(memory)
    if its is None or look is None or not look.state.readable or its.swung(look):
        return None
    at, turn = _stood(look)
    return Hangs(its.now(at, turn), its.own[:0], at, turn)


def known(body: Body) -> Was | None:
    """What the hand holds, as it was before: as it hung there in the last look, if nothing was
    touched since, or as it was measured where the hand has closed on it."""
    memory = v._memory(body.ctx)
    if not body.arm.holds:
        return None
    if not memory.touched:
        hung = seen(memory.shown)
        return None if hung is None else Was(hung.sizes, hung.longest @ matrix(hung.turn))
    if (its := bring.held(body)) is None:
        return None
    size, yaw = its.size, math.radians(its.size.yaw)
    level = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    along = v._Z if size.high > size.length else level
    return Was((size.length, size.width, size.high), along @ matrix(its.turn))


async def how_it_hangs(body: Body, was: Was | None) -> str:
    """The sentence for an answer, by a look at the hand as it is now: as it was measured if it
    still hangs so, else by that look if it shows the whole of what the hand held before, and
    nothing where it does not. What has swung in the hand meanwhile goes by this look from here on:
    a way with it is reckoned by the last one, and a bar that hangs down needs other room than one
    that lies level."""
    if was is None or (look := await anew.picture(body)) is None:
        return ""
    memory, (at, turn) = v._memory(body.ctx), _stood(look)
    its, hung = await asyncio.to_thread(_by_measure, memory, look)
    if its is None and hung is not None:
        its = Hangs(hung.now(at, turn), np.empty((0, 3)), at, turn)
    elif its is None:
        its = await asyncio.to_thread(seen, look)
        if its is None or not its.whole(was.sizes):
            return ""
    if (hung is None or hung.share < 1) and its.swung(was):
        anew.counts(body, look)
    said = [its.words, "" if hung is None else askew(hung, at, turn)]
    return "".join(f" {one}" for one in said if one)


def _by_measure(memory: Any, look: Any) -> tuple[Hangs | None, tilts.Hung | None]:
    """How it hangs by how it was measured: as the hand closed on it, if it still hangs so, or as a
    look shows that it has turned in the hand since."""
    if (its := as_measured(memory, look)) is not None:
        return its, tilts.as_closed(memory)
    return None, tilts.hung(memory, look)


def askew(hung: tilts.Hung, at: np.ndarray, turn: np.ndarray) -> str:
    """How far off upright something hangs, or off how it stood, and the call that turns it so, or
    what goes instead where the hand would end level and in the ground."""
    if (off := _off(hung, at, turn)) is None:
        return ""
    if not hung.rights(at, turn, hung.line(at, turn), 0.0).clears(SPARE_M):
        return (
            f"It hangs {off}, and the hand holds it too near to its foot to turn it up. Where it "
            f"is to stand, {call('set_down')} and `measure` it there: the answer names the call "
            "that stands it up, if one goes."
        )
    turns = "upright" if hung.its.size.up is not None else "back"
    return (
        f"It hangs {off}: where it is to stand, {call('stand_up')} turns it {turns} and sets it "
        "down under there."
    )


def _off(hung: tilts.Hung, at: np.ndarray, turn: np.ndarray) -> str | None:
    """How far off upright it hangs, or off how it stood, in words, or None where that is little."""
    off = math.degrees(math.acos(float(np.clip(hung.line(at, turn)[2], -1.0, 1.0))))
    if not _stands(hung.its.size) or off < ASKEW_DEG:
        return None
    return f"{off:.0f} degrees off {'upright' if hung.its.size.up is not None else 'how it was'}"


def _stands(size: Any) -> bool:
    """Whether one end of a thing is its foot, and it is no slim or low one: what is closed and lay
    may be meant to lie."""
    return len(lies.uprights(size)) == 1 and (size.up is not None or size.high >= lies.FOOT_M)


async def leans(body: Body) -> str:
    """What is to be said of what the hand lets go of as it hangs now: that it may lie there then,
    and how it comes to stand. Nothing where it hangs upright, or where that is not known."""
    its = await asyncio.to_thread(bring.held, body) if body.arm.holds else None
    if its is None or not _stands(its.size) or (look := await anew.picture(body)) is None:
        return ""
    _, hung = await asyncio.to_thread(_by_measure, v._memory(body.ctx), look)
    off = None if hung is None else _off(hung, *_stood(look))
    if off is None:
        return ""
    return (
        f" It hung {off} before that: if it lies there now, `measure` it, and the answer names the "
        "call that stands it up, if one goes."
    )
