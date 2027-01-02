"""What the looks before the hand closed show of the thing that is between its pads now.

The pads tell how wide something is where they have it, and the arm how heavy it reads. Whether they
hold it goes by more than that: how its sides stand there, how far beside the place where it
balances they have it, and what lies on it or begins right beside it. The looks know that, as long
as nothing but the closing has touched anything since. Geometry alone, as in `measure`, which grows
the thing here."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import islice
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import grips
from roboglot_robolab.movements.body import call
from roboglot_robolab.movements.earlier import Earlier
from roboglot_robolab.movements.measure import Thing, grow
from roboglot_robolab.movements.own import Own

PAD_M, BACK_M, AHEAD_M, OFF_M = 0.011, 0.03, 0.012, 0.01
"""Half the width of a finger, how far behind the tool point and ahead of it the pads have something
between them, and by how much more than they are apart the thing may have stood to a side before
they drew it or the hand to the middle."""
PALM_M = 0.04, 0.02
"""Half of what the palm covers, along the line on which the pads close and along their width."""
TRIED = 4
"""How many places between the pads are asked for what stands there, the one nearest to their middle
first."""
UPPER_M, MIDDLE_M, EDGE_M, LEAST_M = -0.018, -0.003, 0.002, 0.005
"""From where to where along the fingers, from the tool point on, the upper half of the pads is, how
thick the first layer of what ends lower than that is, whose edge may be rounded, and over how much
height at the least its sides are looked at."""
LEANS_DEG = 15.0
"""A side that gets wider by more than this from the upper end of the pads to their middle leans in.
Of takes of things of 0.7 to 1.1 kg by a level hand, in our practice flights and in a test on
RoboLab's own simulator, 8 of 14 came up by sides that did so by 11 degrees at the most, and none of
18 where one of the two did by 19 and more: round parts, and wedges."""
NEAR_M, HALF_M = 0.01, 0.02
"""How near to where it balances something heavy is held for a hand that leans to bear it, along its
length and in height, and how near for a level one: of things of 0.5 kg held so near 9 of 11 came up
and stayed in the hand. Up to 9 cm beside it 7 of 20 came up, and 2 of these stayed, and beyond that
2 of 18 and none."""
LONG_M, LONG, SLICE_M, HEAVIER = 0.1, 1.7, 0.005, 1.5
"""What is this long, and by so much longer than wide, balances by its width, slice by slice, each
of which weighs as its width to this power (`measure`), and anything else in the middle of its
box."""
LEVEL = 0.1
"""Of a way so little of which is level none of it counts as that."""
UNSEEN_M, CAUGHT_M = 0.06, 0.02
"""Where more behind an end is hidden than this nobody knows where it balances, and so much is where
another thing begins there as well: then it goes on under that."""
STEP_M, GRIP_M, WIDEST_M, ANEW_M = 0.005, 0.02, 0.08, 0.02
"""In what steps along a thing another place for the pads is looked for, how deep under its top
they close there, how wide it is there at the most, and how far from here that is at the least."""
SEEN_M = 0.004
"""A pixel shows a point that is no farther than this from what it shows."""


def between(looks: Sequence[Any], at: np.ndarray, turn: np.ndarray, gap_m: float) -> Held | None:
    """What the pads of a hand there, so far apart, have between them by the last of these looks
    that shows it, or None where none does."""
    known = [one for one in looks if one is not None and one.state.readable]
    for n, look in enumerate(known[:2]):
        for name, column, row in islice(_pixels(look, at, turn, gap_m), TRIED):
            cameras = {name: one for name, one in look.cameras.items() if v._placed(one)}
            before = _before(known[n + 1 :])
            with np.errstate(all="ignore"):
                thing = grow(cameras, name, column, row, Own.of(look), before)
            if isinstance(thing, Thing) and thing.length > LEAST_M:
                shown = {one: eye for one, eye in cameras.items() if n == 0}
                return Held(thing, at, turn, gap_m, shown)
    return None


def _before(looks: Sequence[Any]) -> list[Earlier]:
    """The pictures of the looks before, as `earlier.before` has them of all."""
    out = []
    for n, look in enumerate(looks, 1):
        if (own := Own.of(look)) is not None:
            out += [Earlier(one, own, n) for one in look.cameras.values() if v._placed(one)]
    return out


def _pixels(
    look: Any, at: np.ndarray, turn: np.ndarray, gap_m: float
) -> Iterator[tuple[str, int, int]]:
    """The pixels of a look that show something between the pads there, and not the arm itself, the
    nearest to their middle first. What is ahead of the tool point may be the ground."""
    axes, own = matrix(turn), Own.of(look)
    far = np.array([gap_m / 2 + OFF_M, PAD_M])
    corners = [
        (x, y, z) for x in (-BACK_M, AHEAD_M) for y in (-far[0], far[0]) for z in far[1] * _BOTH
    ]
    found: list[tuple[float, str, int, int]] = []
    for name, camera in look.cameras.items():
        if not v._placed(camera):
            continue
        u, w, deep = _seen(camera, at + np.array(corners) @ axes.T)
        high, wide = camera.depth.shape
        if (deep <= 0).any():
            continue
        columns = np.arange(max(0, int(u.min())), min(wide, int(u.max()) + 2))
        rows = np.arange(max(0, int(w.min())), min(high, int(w.max()) + 2))
        if not (len(columns) and len(rows)):
            continue
        c, r = (one.ravel() for one in np.meshgrid(columns, rows))
        points = _points(camera, c, r)
        off = (points - at) @ axes
        with np.errstate(invalid="ignore"):
            its = (off[:, 0] > -BACK_M) & (off[:, 0] < AHEAD_M)
            its &= (np.abs(off[:, 1:]) < far).all(axis=1)
        if own is not None:
            its[its] = ~own.has(points[its])
        far_off = np.linalg.norm(np.maximum(off, [0.0, -np.inf, -np.inf]), axis=1)
        for i in np.flatnonzero(its)[np.argsort(far_off[its])][:TRIED]:
            found.append((float(far_off[i]), name, int(c[i]), int(r[i])))
    yield from (one[1:] for one in sorted(found))


_BOTH = np.array([-1.0, 1.0])


def _seen(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column, row and depth of each point in a picture."""
    x, y, deep = ((points - camera.pose[:3, 3]) @ camera.pose[:3, :3]).T
    ahead, k = np.where(deep > 1e-6, deep, np.nan), camera.k
    u, w = k[0, 0] * x / ahead + k[0, 2] - 0.5, k[1, 1] * y / ahead + k[1, 2] - 0.5
    return u, w, np.nan_to_num(ahead)


def pixel(
    cameras: Mapping[str, Camera], points: np.ndarray, within_m: float = SEEN_M
) -> tuple[str, int, int] | None:
    """The camera, the column and the row that show the first of these points that any shows, or
    None: what is nearer hides it, or it is outside."""
    for name, camera in cameras.items():
        high, wide = camera.depth.shape
        for u, w, deep in zip(*_seen(camera, points), strict=True):
            if not (deep > 0 and 0 <= u <= wide - 1 and 0 <= w <= high - 1):
                continue
            if abs(float(camera.depth[round(w), round(u)]) - deep) <= within_m:
                return name, round(float(u)), round(float(w))
    return None


def _points(camera: Camera, columns: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """What these pixels show, in the robot's frame: nothing is nan."""
    deep, k = camera.depth[rows, columns].astype(np.float64), camera.k
    deep = np.where(np.isfinite(deep) & (deep > 0), deep, np.nan)
    x = (columns - k[0, 2] + 0.5) / k[0, 0] * deep
    y = (rows - k[1, 2] + 0.5) / k[1, 1] * deep
    return np.asarray(np.stack((x, y, deep), axis=1) @ camera.pose[:3, :3].T + camera.pose[:3, 3])


@dataclass(frozen=True)
class Held:
    """A thing, and the hand that is closed on it, or would be."""

    thing: Any
    """As `measure` grows it (`measure.Thing`)."""
    at: np.ndarray
    turn: np.ndarray
    gap_m: float
    cameras: Mapping[str, Camera]
    """Those of the last look, if that shows it."""

    @cached_property
    def leans(self) -> float | None:
        """By how many degrees its sides lean in between the pads, the one that does so more."""
        return leans(self.thing.points, self.at, self.turn, self.gap_m)

    @property
    def upright(self) -> bool:
        return self.leans is not None and self.leans < LEANS_DEG

    @cached_property
    def study(self) -> grips.Study:
        """The thing as `grips` rates what is asked of it."""
        its = self.thing
        foot = float(its.low if its.stands is None else its.stands)
        return grips.Study(grips.Cloud(its.points, its.rest, foot, its.fine))

    def rated(self, kg: float | None = None) -> grips.Rated | None:
        """This grip as the named ones are rated, but that its fingers have room, since they are
        there, or None where by the looks the pads have nothing of the thing between them. `kg`:
        what that weighs, if the arm knows it, and then for a hand that leans as it lifts."""
        if (one := self.study.given(self.at, matrix(self.turn))) is None:
            return None
        marks = replace(one.marks, unseen=0.0)
        return replace(one, marks=marks if kg is None else replace(marks, kg=kg, leans=True))

    @property
    def over_m(self) -> float:
        """How far over where it should balance the tool point is."""
        return float(self.at[2] - self.study.middle[2])

    @property
    def way(self) -> np.ndarray:
        """The way that its length runs, level."""
        yaw = float(self.thing.yaw)
        return np.array([math.cos(yaw), math.sin(yaw)])

    @property
    def long(self) -> bool:
        length, width = float(self.thing.length), float(self.thing.width)
        return length > LONG_M and length > LONG * width

    @property
    def tall_m(self) -> float:
        """How high it is, from what it stands on, or from the lowest of it that is seen."""
        foot = self.thing.low if self.thing.stands is None else self.thing.stands
        return float(self.thing.top - foot)

    @cached_property
    def unsure_m(self) -> float:
        """By how much where it balances may be off, since an end of it may go on where no camera
        sees."""
        its = self.thing
        hidden = [side.hidden - side.added for side in its.sides[:2]]
        return math.inf if its.cut or its.unsure or not hidden else max(hidden) / 2

    @cached_property
    def balances(self) -> np.ndarray | None:
        """Where it should balance, or None where the looks do not show it from end to end."""
        its = self.thing
        if self.unsure_m > UNSEEN_M / 2:
            return None
        middle = np.asarray(its.middle, dtype=float)
        if self.long:
            middle = middle + (_balance(its.points, self.way) - float(middle @ self.way)) * self.way
        return np.array([*middle, float(its.top) - self.tall_m / 2])

    @property
    def level(self) -> np.ndarray:
        """The level way square to the line on which the pads close. By how far off along it a thing
        balances its weight turns it between them, however the fingers come in."""
        fingers, closes, wide = matrix(self.turn).T
        way = np.array([-closes[1], closes[0], 0.0])
        if (far := float(np.linalg.norm(way))) < LEVEL:  # one finger over the other
            return np.asarray(wide)
        way /= far
        off = float(way @ wide)
        return np.asarray(way * math.copysign(1.0, off if abs(off) > LEVEL else way @ fingers))

    @property
    def beside(self) -> tuple[float, float] | None:
        """How far from the tool point it balances: beside it, level (`level`), and under it. Along
        the line on which the pads close it does not matter."""
        if self.balances is None:
            return None
        off = self.balances - self.at
        return float(off @ self.level), -float(off[2])

    @cached_property
    def had_m(self) -> float:
        """How far it reaches back between the pads from the tool point, along the fingers. Under 0
        it begins past that."""
        return self._reaches(self.gap_m / 2 + OFF_M, PAD_M)

    def palm_m(self) -> float:
        """The same for what is before the palm."""
        return self._reaches(*PALM_M)

    def _reaches(self, across_m: float, along_m: float) -> float:
        off = (np.asarray(self.thing.points) - self.at) @ matrix(self.turn)
        its = (np.abs(off[:, 1]) <= across_m) & (np.abs(off[:, 2]) <= along_m)
        return -float(off[its, 0].min()) if its.any() else -math.inf

    @property
    def line(self) -> np.ndarray | None:
        """The way on which it goes out by the end that the pads have: along its length, away from
        what holds it down where the looks show that, and never down. None for what is not long."""
        if not self.long:
            return None
        flat, its = self.way, self.thing
        off = its.points - its.points.mean(axis=0)
        along = np.linalg.eigh(off.T @ off)[1][:, 2]
        along = along * math.copysign(1.0, float(along[:2] @ flat))
        held = its.middle if its.meets is None else its.meets[:2]
        along = along * math.copysign(1.0, float((self.at[:2] - held) @ flat))
        along = np.array([*along[:2], max(0.0, float(along[2]))])
        return np.asarray(along / float(np.linalg.norm(along)))

    @property
    def caught(self) -> str:
        """What lies on it by the looks, or on its far end, so that the arm bears more than it.
        Nothing where they show no such thing."""
        its = self.thing
        if not self.long:
            return ""
        if its.on is not None:
            return f"something lies on it, up to z {its.on:.3f}"
        if its.meets is not None:
            ahead = float((its.meets[:2] - self.at[:2]) @ self.way) > 0
            end = its.sides[0 if ahead else 1]
            if end.hidden - end.added > CAUGHT_M:
                return f"its far end goes on under something, at {_place(its.meets)}"
        return ""

    @property
    def laden(self) -> str:
        """What stands on it, as words behind its weight: on what is not long that may be a part of
        it as well, as a cap is."""
        on = self.thing.on
        return "" if on is None else f" with what stands on it, up to z {on:.3f}"

    @property
    def against(self) -> str:
        """What begins right beside it, which may be a part of it as well."""
        its = self.thing.meets
        return "" if its is None else f"something begins right beside it, at {_place(its)}"

    def other(self, within: float = math.inf) -> str:
        """The `measure` of another part of it that has two flat upright sides and goes between the
        pads, the nearest to where it balances, or nothing where the last look shows none, or none
        so near to that."""
        its, points = self.thing, np.asarray(self.thing.points)
        goal = np.asarray(its.middle) if self.balances is None else self.balances[:2]
        foot = float(its.low if its.stands is None else its.stands)
        places: list[tuple[float, np.ndarray]] = []
        for yaw in (float(its.yaw), float(its.yaw) + math.pi / 2):
            ahead = np.array([math.cos(yaw), math.sin(yaw)])
            left, turn = np.array([-ahead[1], ahead[0]]), v.rotation_of(math.degrees(yaw), 90, 0)
            alike = abs(float(matrix(turn)[:, 1] @ matrix(self.turn)[:, 1])) > math.cos(ALIKE_RAD)
            along = points[:, :2] @ ahead
            for on in np.arange(float(along.min()) + PAD_M, float(along.max()) - PAD_M, STEP_M):
                strip = points[np.abs(along - on) <= PAD_M]
                if not len(strip):
                    continue
                top = float(strip[:, 2].max())
                across = strip[strip[:, 2] > top - GRIP_M, :2] @ left
                wide, middle = float(np.ptp(across)), float(across.max() + across.min()) / 2
                place = on * ahead + middle * left
                if wide > WIDEST_M or (alike and _far(place, self.at) < ANEW_M):
                    continue
                at = np.array([*place, max(top - GRIP_M, foot + v.TIP_M)])
                edges = np.array([-2.0, 2.0])[:, None] / 3 * PAD_M * np.array([*ahead, 0.0])
                sides = [leans(points, at + edge, turn, wide, PAD_M / 3) for edge in edges]
                if all(one is not None and one < LEANS_DEG for one in sides):
                    places.append((_far(place, goal), np.array([*place, top])))
        for far, place in sorted(places, key=lambda one: one[0]):
            if far < within and (said := self.measured(place)):
                return said
        return ""

    def measured(self, place: np.ndarray) -> str:
        """The `measure` of what is nearest to a place on it, if a camera of the last look shows
        that."""
        points = np.asarray(self.thing.points)
        near = np.argsort(np.linalg.norm(points - place, axis=1))[:TRIED]
        if (shown := pixel(self.cameras, points[near])) is None:
            return ""
        camera, column, row = shown
        return call("measure", camera=camera, u=column, v=row)


ALIKE_RAD = math.radians(20.0)
"""Up to so far a hand is turned alike, or half round."""


def _place(at: np.ndarray) -> str:
    x, y = (round(float(a), 3) + 0.0 for a in at[:2])
    return f"({x:.3f}, {y:.3f})"


def _far(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.linalg.norm(one[:2] - other[:2]))


def leans(
    points: np.ndarray, at: np.ndarray, turn: np.ndarray, gap_m: float, pad_m: float = PAD_M
) -> float | None:
    """By how many degrees what is between the pads of a hand there gets wider from their upper end
    to their middle, to the side to which it does so more. None where the looks do not tell: less
    than that what is seen from above goes down there, and it is as wide there as higher up.
    `pad_m`: half of the width of the pads, or of the part of it that is asked about."""
    deep, across, along = ((np.asarray(points) - at) @ matrix(turn)).T
    its = (np.abs(along) <= pad_m) & (np.abs(across) <= gap_m / 2 + OFF_M) & (deep <= MIDDLE_M)
    if not its.any():
        return None
    deep, across = deep[its], across[its]
    begins = max(UPPER_M, float(deep.min()) + EDGE_M)
    if MIDDLE_M - begins < LEAST_M:
        return None
    upper = across[deep <= begins]
    more = max(across.max() - upper.max(), upper.min() - across.min())
    return math.degrees(math.atan2(float(more), MIDDLE_M - begins))


def _balance(points: np.ndarray, way: np.ndarray) -> float:
    """How far along its length something long should balance, by its width."""
    along, across = points[:, :2] @ way, points[:, :2] @ np.array([-way[1], way[0]])
    slices = ((along - along.min()) / SLICE_M).astype(int)
    low, high = np.full(slices.max() + 1, np.inf), np.full(slices.max() + 1, -np.inf)
    np.minimum.at(low, slices, across)
    np.maximum.at(high, slices, across)
    seen = np.isfinite(low)
    at, weighs = along.min() + SLICE_M * (np.flatnonzero(seen) + 0.5), (high - low)[seen] ** HEAVIER
    return float((at * weighs).sum() / max(float(weighs.sum()), 1e-9))
