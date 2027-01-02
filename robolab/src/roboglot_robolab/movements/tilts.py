"""How what hangs in the hand is turned in it by now: its measured points, laid into a look at it.

What is taken beside where it balances turns between the pads as it comes up, by any part of the way
and about any line, and a hand that is to set it upright has to know by how much. `measure` has its
points as it lay or stood before that, and a look shows it in the hand. The turn between the two is
the one with which most of its points lie on what the cameras see, and the fewest where they see
through it: from many turns on, each time a few steps closer to what is seen, and the best counts.
Of 14 hollow things that lay and hung in the hand on our practice engine, turned in it by 0 to 58
degrees, it told the upright line within 2 degrees and the lowest point within 7 mm.

What is round shows no turn about its own line, so of that this tells nothing, and nobody needs it:
what stands is the same whichever way it was turned."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import as_pose, matrix, multiply, turned
from roboglot_robolab.movements import lies, placed
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Where
from roboglot_robolab.movements.over import IN_M, _ground, _stood
from roboglot_robolab.movements.own import Own

EVERY, OVER_M, JUMP_M = 4, 0.006, 0.03
"""One pixel in so many each way is held against it. What is no higher over the ground than this is
that, and between two pixels that are farther apart than this an edge is seen and no surface."""
FROM_DEG = ((-50, 0, 50), (-60, -30, 0, 30, 60), (-50, -25, 0, 25, 50))
"""The turns that it begins from: about the way the fingers point, about the line on which the pads
close, and about the third. A thing turns most easily about the second."""
FIRST, LAST, LESS = (6, 0.03), (8, 0.012), 0.6
"""How many steps from each of these, and then from the best, and how far off a point may be from
what is seen for that to pull at it: less by this share of it at the end of the steps."""
NEXT, ALIKE, FEW, MOST_RAD = 12, 0.6, 6, 0.35
"""A point faces as so many of the nearest lie. What is seen pulls only where both face the same
way, by the cosine, and only where so many points say so. And no step turns it by more than this."""
ON_M, THROUGH_M = 0.006, 0.012
"""A point lies on what is seen if it is no farther behind or before that, and is seen through where
that is so much farther off."""
SURE = 0.25
"""How much of it has to lie on what is seen, less what is seen through, for this to count: of those
14 it was 0.28 to 0.64, the hand hides the rest."""


@dataclass(frozen=True)
class Hung:
    """What the hand holds, and how that is turned in it."""

    its: placed.Held
    by: np.ndarray
    """By how much it has turned since the hand closed on it, a matrix in the hand's own frame."""
    off: np.ndarray
    """And how far it has slid there, metres."""
    share: float = 1.0

    def now(self, at: np.ndarray, turn: np.ndarray) -> np.ndarray:
        """Where its points are with the hand there."""
        own = (self.its.size.points - self.its.at) @ matrix(self.its.turn)
        return np.asarray(at + (own @ self.by.T + self.off) @ matrix(turn).T)

    def line(self, at: np.ndarray, turn: np.ndarray, foot: np.ndarray | None = None) -> np.ndarray:
        """Which way that line of it points now, with the hand there, which is upright once it
        stands. Of something closed that lay either end may be its foot: here that is the lower one,
        or where it hangs about level the one farther from the hand, which needs the room. Or it is
        the end at the `foot` that the pilot has named, where that was as it was measured."""
        now, size = matrix(turn) @ self.by @ matrix(self.its.turn).T, self.its.size
        some = lies.uprights(size)
        if foot is not None and abs(float(some[0][2])) < 0.5:
            some = [some[0], -some[0]]
            return np.asarray(now @ max(some, key=lambda one: (size.middle - foot[:2]) @ one[:2]))
        beside = at - self.now(at, turn).mean(axis=0)
        beside /= max(float(np.linalg.norm(beside)), 1e-9)
        each = [now @ one for one in some]
        return np.asarray(max(each, key=lambda one: float(one[2] + HAND * (one @ beside))))

    def ground(self, look: Any) -> float:
        """How high that is which is under it in a look, or what it stood on where none shows it."""
        mount, closure = as_pose(look.state.tool), float(look.state.gripper)
        own = s.body_of(look.state.q, mount, closure, s.lens_of(look))
        ground = _ground(s.Space.seen([look], own).points, self.now(*_stood(look)))
        return self.its.size.foot if ground is None else ground

    def rights(self, at: np.ndarray, turn: np.ndarray, up: np.ndarray, ground: float) -> Rights:
        """The way of the hand that turns the line `up` of it upright."""
        line = np.cross(up, v._Z)
        if (level := float(np.linalg.norm(line))) < 1e-6:
            line, level = matrix(turn)[:, 1] * [1.0, 1.0, 0.0] + [1e-9, 0.0, 0.0], 1.0
        whole = math.acos(float(np.clip(up[2], -1.0, 1.0)))
        return Rights(at, turn, self.now(at, turn), line / level, whole, ground)


HAND = 0.25
"""How much the side of the hand counts there against which end is lower: up to 15 degrees."""
CLEARS_M, SOON = 0.015, 0.1
"""How far over the ground the thing and the hand stay as they turn, and after which share of the
way they are up there."""


@dataclass(frozen=True)
class Rights:
    """The way of a hand that turns what hangs in it upright, over the middle of that, and so high
    that neither of the two comes to the ground."""

    at: np.ndarray
    turn: np.ndarray
    hangs: np.ndarray
    """The points of what hangs there, (n, 3)."""
    line: np.ndarray
    """What it goes round: level, and square to the line that is to be upright."""
    whole: float
    """By how much, radians."""
    ground: float

    @property
    def turns(self) -> float:
        """By how much the hand turns, radians: all of it."""
        return self.whole

    def _goes(self, spin: float, share: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Where the tool point is at this share of the way and how the hand is turned, if there
        were no ground, and how high the lowest of the thing and of the open hand are there."""
        by = multiply(turned(v._Z, spin * share), turned(self.line, self.whole * share))
        middle, hand = self.hangs.mean(axis=0), multiply(by, self.turn)
        at = middle + matrix(by) @ (self.at - middle)
        thing = float(middle[2] + ((self.hangs - middle) @ matrix(by)[2]).min())
        return at, hand, thing, float(at[2]) + lies.under(hand)

    def pose(self, spin: float) -> Where:
        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            at, hand, *lows = self._goes(spin, share)
            rises = max(0.0, self.ground + CLEARS_M - min(lows)) * min(1.0, share / SOON)
            return at + rises * v._Z, hand

        return where

    def stands(self, spin: float) -> float:
        """How high the tool point is once the thing stands."""
        at, _, thing, _ = self._goes(spin, 1.0)
        return float(at[2]) - thing + self.ground

    def clears(self, by: float = -IN_M) -> bool:
        """Whether the open hand is over the ground then, by so much."""
        _, _, thing, hand = self._goes(0.0, 1.0)
        return hand - thing > by


def as_closed(memory: Any) -> Hung | None:
    """The same for what has not turned in the hand since that closed on it."""
    its = placed.held(memory)
    return None if its is None else Hung(its, np.eye(3), np.zeros(3))


def hung(memory: Any, look: Any) -> Hung | None:
    """How it is turned in the hand in this look, or None where nobody has measured it, or where the
    look does not show enough of it. That takes half a second, so the last one is kept."""
    if (its := placed.held(memory)) is None or look is None or not look.state.readable:
        return None
    asked, last = (look, memory.closed, its.size), memory.swung
    if last is None or any(one is not other for one, other in zip(asked, last[0], strict=True)):
        last = memory.swung = asked, _fitted(its, look)
    found: Hung | None = last[1]
    return found


def _fitted(its: placed.Held, look: Any) -> Hung | None:
    with np.errstate(all="ignore"):
        own = (s._thinned(its.size.points) - its.at) @ matrix(its.turn)
        if len(own) < 2 * FEW:
            return None
        fit = _Fit(_Eyes(look, its.size.foot + OVER_M), own, *_stood(look))
        some = []
        for degrees in product(*FROM_DEG):
            by, off = fit.steps(_matrix(np.radians(degrees)), np.zeros(3), *FIRST)
            some.append((fit.share(by, off), by, off))
        _, by, off = max(some, key=lambda one: one[0])
        by, off = fit.steps(by, off, *LAST)
        share = fit.share(by, off)
    return Hung(its, by, off, share) if share >= SURE else None


def _matrix(by: np.ndarray) -> np.ndarray:
    """The turn about a line by the length of that, radians."""
    angle = float(np.linalg.norm(by))
    return np.eye(3) if angle < 1e-9 else matrix(turned(by / angle, angle))


class _Eyes:
    """What each camera sees: how far off, where and which way it faces, and whether that is
    neither the hand nor the ground."""

    def __init__(self, look: Any, ground: float) -> None:
        self.each, own = list[tuple[Any, ...]](), Own.of(look)
        for camera in look.cameras.values():
            if not v._placed(camera):
                continue
            first, k = EVERY // 2, camera.k
            deep = camera.depth[first::EVERY, first::EVERY].astype(float)
            deep = np.where(np.isfinite(deep) & (deep > 0), deep, np.nan)
            rows, columns = (np.arange(many) * EVERY + first + 0.5 for many in deep.shape)
            x = (columns - k[0, 2]) / k[0, 0] * deep
            y = ((rows - k[1, 2]) / k[1, 1])[:, None] * deep
            eye = camera.pose[:3, 3]
            at = np.stack((x, y, deep), axis=-1) @ camera.pose[:3, :3].T + eye
            along, down = np.full_like(at, np.nan), np.full_like(at, np.nan)
            along[:, 1:-1], down[1:-1] = at[:, 2:] - at[:, :-2], at[2:] - at[:-2]
            faces = np.cross(along, down)
            faces /= np.maximum(np.linalg.norm(faces, axis=-1), 1e-12)[..., None]
            faces *= np.sign(((eye - at) * faces).sum(axis=-1))[..., None]
            its = np.isfinite(at).all(axis=-1) & np.isfinite(faces).all(axis=-1)
            for step in (along, down):
                its &= np.linalg.norm(step, axis=-1) <= JUMP_M
            its &= at[..., 2] > ground
            hand = np.zeros_like(its)
            if own is not None:
                hand[its] = own.skin(at[its])
            self.each.append((k, camera.pose, deep, at, faces, its & ~hand, hand))

    def at(self, points: np.ndarray) -> Iterator[tuple[np.ndarray, ...]]:
        """What each camera sees where these points are: which of them are in the picture, how far
        off they are, and how far off, where and how turned that is which is seen there."""
        for k, pose, deep, at, faces, its, hand in self.each:
            x, y, far = ((points - pose[:3, 3]) @ pose[:3, :3]).T
            inside = far > JUMP_M
            ahead = np.where(inside, far, 1.0)
            half = EVERY // 2 + 0.5
            column = np.rint((x / ahead * k[0, 0] + k[0, 2] - half) / EVERY)
            row = np.rint((y / ahead * k[1, 1] + k[1, 2] - half) / EVERY)
            inside &= (row >= 0) & (column >= 0)
            inside &= (row < deep.shape[0]) & (column < deep.shape[1])
            i, j = (np.where(inside, one, 0).astype(int) for one in (row, column))
            yield inside, far, deep[i, j], at[i, j], faces[i, j], its[i, j], hand[i, j]


class _Fit:
    """The points of a thing in the hand's frame, as it closed on them, and what is seen now."""

    def __init__(self, eyes: _Eyes, own: np.ndarray, tool: np.ndarray, turn: np.ndarray) -> None:
        self.eyes, self.own, self.tool, self.hand = eyes, own, tool, matrix(turn)
        near = ((own[:, None] - own[None]) ** 2).sum(axis=-1).argsort(axis=1)[:, :NEXT]
        apart = own[near] - own[near].mean(axis=1, keepdims=True)
        self.faces = np.linalg.svd(apart, full_matrices=False)[2][:, 2]
        """Which way each of them faces, or the way back from there."""

    def steps(
        self, by: np.ndarray, off: np.ndarray, many: int, far: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The turn and the shift from there on, each step so that its points come closer to the
        surfaces that are seen where they are."""
        hand = self.hand
        for step in range(many):
            points = self.tool + (self.own @ by.T + off) @ hand.T
            faces, limit = self.faces @ by.T @ hand.T, far * (1 - LESS * step / many)
            a, b = np.diag([1e-3] * 3 + [1e-3 * len(points)] * 3), np.zeros(6)
            pulled = False
            for inside, _, _, at, seen, its, _ in self.eyes.at(points):
                use = inside & its & (np.linalg.norm(at - points, axis=1) < limit)
                use &= np.abs((faces * seen).sum(axis=1)) > ALIKE
                if use.sum() < FEW:
                    continue
                rows = np.hstack((np.cross(points[use] - self.tool, seen[use]), seen[use]))
                a += rows.T @ rows
                b += rows.T @ ((at - points) * seen).sum(axis=1)[use]
                pulled = True
            if not pulled:
                break
            told = np.linalg.solve(a, b)
            most = MOST_RAD / max(float(np.linalg.norm(told[:3])), 1e-9)
            goes = _matrix(told[:3] * min(1.0, most))
            by = hand.T @ goes @ hand @ by
            off = hand.T @ (goes @ (hand @ off) + told[3:])
        return by, off

    def share(self, by: np.ndarray, off: np.ndarray) -> float:
        """How much of it lies on what is seen, less how much is seen through."""
        points = self.tool + (self.own @ by.T + off) @ self.hand.T
        on, through = np.zeros((2, len(points)), dtype=bool)
        for inside, far, deep, _, _, _, hand in self.eyes.at(points):
            on |= inside & (np.abs(deep - far) < ON_M) & ~hand
            through |= inside & ~(deep < far + THROUGH_M)
        return float(on.mean() - through.mean())
