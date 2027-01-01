"""What the looks have shown of the space round the arm, and how near the hand comes to it.

Every pixel of a depth picture is a point on something, and all that lies before it is free. The
looks since something was last touched add up. Where a newer one sees through a place at which an
older one saw something, that is no longer there. Out of each go the arm and the hand as they stood
then, and nothing more: the hand is taken for what it is, finger by finger, so what stands between
its open fingers stays."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    as_pose,
    matrix,
    pad_forward,
    pad_gap,
    pose_matrix,
)
from roboglot_robolab.farend.wirecodec import Camera

CELL_M = 0.01
EVERY = 3
"""One pixel in so many each way becomes a point: 6 mm at 1 m."""
LESS = 4
"""And for what is free the nearest of so many each way counts, so that no edge is seen through."""
BEHIND_M = 0.015
"""A place is seen through where a camera shows something farther off than it by more than this."""
OWN_M = 0.01
"""What is this near to the skin of the arm in a picture is the arm."""
WORK_M = np.array([(-0.35, 1.1), (-0.9, 0.9), (-0.15, 1.15)])
"""Beyond this along x, y and z nothing is of interest: the arm does not get there."""
ON_HAND_M, LENS_M = 0.15, 0.03
"""A camera no farther than this from the hand's mount rides on it, and that is how large it is
round its lens."""

_FINGER = (
    (0.056, 0.056, 0.0, 0.0185),
    (0.074, 0.062, 0.0, 0.0170),
    (0.092, 0.063, 0.0, 0.0165),
    (0.068, 0.021, 0.0, 0.0205),
    (0.085, 0.034, 0.0, 0.0205),
    (0.101, 0.046, 0.0, 0.0185),
    (0.105, 0.059, 0.0, 0.0165),
    (0.1175, 0.0525, 0.0, 0.0135),
    (0.127, 0.048, 0.0055, 0.0085),
    (0.127, 0.048, -0.0055, 0.0085),
    (0.135, 0.046, 0.0055, 0.0075),
    (0.135, 0.046, -0.0055, 0.0075),
    (0.1425, 0.046, 0.0055, 0.0075),
    (0.1425, 0.046, -0.0055, 0.0075),
)
_SWINGS = 6
"""Of the spheres of a finger those from this one on go with the pad as the hand closes."""
_PALM = (
    (0.020, 0.023, 0.0, 0.030),
    (0.020, -0.023, 0.0, 0.030),
    (0.021, 0.0, 0.022, 0.030),
    (0.021, 0.0, -0.022, 0.030),
    (0.062, 0.017, 0.0, 0.032),
    (0.062, -0.017, 0.0, 0.032),
)
_WRIST = (
    (-0.047, 0.017, -0.018, 0.038),
    (-0.047, 0.009, 0.024, 0.038),
    (-0.047, -0.025, -0.006, 0.038),
    (-0.044, -0.039, 0.040, 0.039),
)
"""The open hand and the arm's last link as spheres: x, y and z in the frame of the hand's mount, x
along the fingers and y the way the pads part, and how large each is, metres. They cover the shapes
that touch in RoboLab's own robot file and in MuJoCo Menagerie's Panda, to 3 mm on the hand and to
6 mm on the arm's last link."""
_LINKS = (
    (
        3,
        (
            (-0.004, 0.087, 0.087, 0.071),
            (0.025, 0.051, 0.047, 0.072),
            (0.015, -0.005, 0.002, 0.066),
        ),
    ),
    (3, ((0.072, 0.005, 0.003, 0.062),)),
    (4, ((-0.221, -0.007, 0.0, 0.065), (-0.152, -0.070, 0.0, 0.055))),
    (4, ((-0.067, -0.088, 0.0, 0.054), (0.003, -0.065, 0.0, 0.066))),
    (5, ((-0.002, -0.040, 0.093, 0.053), (0.002, 0.023, 0.080, 0.057))),
    (5, ((0.010, -0.033, 0.036, 0.054), (0.014, 0.008, -0.002, 0.056))),
)
"""The arm from the elbow to the wrist in the same way, up to 3 cm too large: each in the frame at
one joint that its axis, the next one's and the line square to both make."""
HAND = 2 * len(_FINGER) + len(_PALM) + len(_WRIST)
UPPER_M = 0.13
"""How near to the lines between the joints the skin of the arm is before its elbow."""

FINGERS, PALM, WRIST, LENS = "finger", "palm", "wrist", "camera"


def skin(q: Any) -> np.ndarray:
    """The arm from the elbow to the wrist at these joints: spheres in the robot's frame."""
    arm = kinematics._walk([float(a) for a in q])
    out = []
    for joint, spheres in _LINKS:
        axis, next_ = np.array(arm.axes[joint]), np.array(arm.axes[joint + 1])
        frame = np.column_stack((axis, next_, np.cross(axis, next_)))
        for *at, radius in spheres:
            out.append((*(np.array(arm.origins[joint]) + frame @ np.array(at)), radius))
    return np.array(out)


@dataclass(frozen=True)
class Hand:
    """The hand as spheres round its tool point, in the frame of its mount."""

    at: np.ndarray
    """(n, 3): from the tool point."""
    radii: np.ndarray
    parts: tuple[str, ...]

    @classmethod
    def of(cls, closure: float, lens: np.ndarray | None = None) -> Hand:
        """At this closure, with the lens of a camera that rides on it, in the mount's frame."""
        ahead, spheres, parts = pad_forward(closure), [], []
        on, shut = ahead - pad_forward(0.0), (pad_gap(0.0) - pad_gap(closure)) / 2
        for side, name in ((1, "left"), (-1, "right")):
            for i, (x, y, z, r) in enumerate(_FINGER):
                swings = i >= _SWINGS
                spheres.append((x + on * swings, side * (y - shut * swings), z, r))
                parts.append(f"{name} {FINGERS}")
        for some, name in ((_PALM, PALM), (_WRIST, WRIST)):
            spheres += some
            parts += [name] * len(some)
        if lens is not None:
            spheres.append((*lens, LENS_M))
            parts.append(LENS)
        all_ = np.array(spheres)
        return cls(all_[:, :3] - [ahead, 0.0, 0.0], all_[:, 3], tuple(parts))

    def stands(self, at: np.ndarray, turns: np.ndarray) -> np.ndarray:
        """(m, n, 3): the middles of its spheres with the tool point at each of `m` places, turned
        as `m` matrices say."""
        return np.asarray(at[:, None] + np.einsum("mij,nj->mni", turns, self.at))


def lens_of(seen: Any) -> np.ndarray | None:
    """Where in the mount's frame the lens is of the camera that rides on the hand."""
    if not seen.state.readable:
        return None
    mount = np.linalg.inv(pose_matrix(as_pose(seen.state.tool)))
    for camera in seen.cameras.values():
        if v._placed(camera):
            at = (mount @ camera.pose)[:3, 3]
            if float(np.linalg.norm(at)) <= ON_HAND_M:
                return np.asarray(at)
    return None


def body_of(q: Any, tool: Any, closure: float, lens: np.ndarray | None) -> np.ndarray:
    """The hand as it stands, or stood at a look, and then the arm behind it from the elbow on, if
    its joints are known: spheres, (n, 4)."""
    pose, hand = as_pose(tool), Hand.of(closure, lens)
    turn = matrix(pose[3:])
    at = pose[:3] + pad_forward(closure) * turn[:, 0]
    spheres = np.column_stack((hand.stands(at[None], turn[None])[0], hand.radii))
    return spheres if q is None else np.vstack((spheres, skin(q)))


def _within(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Which points are in the box between these two corners."""
    out = np.ones(len(points), dtype=bool)
    for p, a, b in zip(points.T, low, high, strict=True):
        out &= (p > a) & (p < b)
    return out


def _one_each(points: np.ndarray) -> np.ndarray:
    """Which points to keep for one in each cell that has any: the first of each."""
    cells = np.rint((points - WORK_M[:, 0]) / CELL_M).astype(np.int64)
    many = np.rint((WORK_M[:, 1] - WORK_M[:, 0]) / CELL_M).astype(int) + 2
    _, first = np.unique(np.ravel_multi_index(tuple(cells.T), tuple(many)), return_index=True)
    return first


def _thinned(points: np.ndarray) -> np.ndarray:
    """One point for each cell that has any."""
    return np.asarray(points[_one_each(points)])


def _shown(camera: Camera) -> np.ndarray:
    """The points that a picture shows, one in `EVERY` pixels each way, in the robot's frame."""
    first, k = EVERY // 2, camera.k
    deep = camera.depth[first::EVERY, first::EVERY]
    r, c = np.nonzero(np.isfinite(deep) & (deep > 0))
    z = deep[r, c].astype(np.float32)
    x = (c * EVERY + first - k[0, 2] + 0.5) / k[0, 0] * z
    y = (r * EVERY + first - k[1, 2] + 0.5) / k[1, 1] * z
    points = np.column_stack((x, y, z)).astype(np.float32) @ camera.pose[:3, :3].T.astype(
        np.float32
    )
    points += camera.pose[:3, 3].astype(np.float32)
    return np.asarray(points[_within(points, *WORK_M.T)])


class _Eye:
    """What a camera sees through: up to the nearest thing in every few pixels."""

    def __init__(self, camera: Camera) -> None:
        self.camera, (h, w) = camera, (n // LESS for n in camera.depth.shape)
        nearest = np.full((h, w), np.inf, dtype=np.float32)
        for r in range(0, LESS, 2):
            for c in range(0, LESS, 2):
                np.minimum(nearest, camera.depth[r::LESS, c::LESS][:h, :w], out=nearest)
        self.up_to = np.where(nearest > 0, nearest, 0.0)  # what is no number is before the lens

    def through(self, points: np.ndarray) -> np.ndarray:
        """Which of these points it sees through."""
        camera, k = self.camera, self.camera.k
        p = (points - camera.pose[:3, 3].astype(np.float32)) @ camera.pose[:3, :3].astype(
            np.float32
        )
        z = np.where(p[:, 2] > 0.02, p[:, 2], np.nan)
        with np.errstate(invalid="ignore"):
            u = (k[0, 0] * p[:, 0] / z + k[0, 2]) / LESS
            w = (k[1, 1] * p[:, 1] / z + k[1, 2]) / LESS
            high, wide = self.up_to.shape
            inside = (u >= 0) & (w >= 0) & (u < wide) & (w < high)
        r, c = (np.where(inside, a, 0).astype(int) for a in (w, u))
        return np.asarray(inside & (self.up_to[r, c] > np.where(inside, z, np.inf) + BEHIND_M))


def near_any(points: np.ndarray, spheres: np.ndarray, by: float = 0.0) -> np.ndarray:
    """Which points are in any of the spheres, or no farther than `by` from one."""
    out = np.zeros(len(points), dtype=bool)
    reach = spheres[:, 3] + by
    low, high = (spheres[:, :3].T - reach).min(axis=1), (spheres[:, :3].T + reach).max(axis=1)
    some = np.flatnonzero(_within(points, low, high))
    for (x, y, z, _), r in zip(spheres.tolist(), reach.tolist(), strict=True):
        p = points[some]
        within = (p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2 + (p[:, 2] - z) ** 2 < r * r
        out[some[within]] = True
        some = some[~within]
    return out


def _foot(points: np.ndarray, q: Any) -> np.ndarray:
    """Which points are the arm's own from its base to its elbow."""
    out, links = np.zeros(len(points), dtype=bool), kinematics.link_points(q)[:5]
    near = _within(points, links.min(axis=0) - UPPER_M, links.max(axis=0) + UPPER_M)
    some = np.flatnonzero(near)
    for a, b in pairwise(links):
        way, off = b - a, points[some] - a
        share = np.clip(off @ way / max(float(way @ way), 1e-9), 0.0, 1.0)
        out[some] |= ((off - share[:, None] * way) ** 2).sum(axis=1) < UPPER_M**2
    return out


def far_from(taken: np.ndarray, most: int) -> np.ndarray:
    """How far each cell is from the nearest that is taken, in cells, up to `most`: the squares of
    that, brought along one axis after the other."""
    kind = np.uint8 if most <= 11 else np.uint16
    out = np.where(taken, 0, most * most).astype(kind)
    spare = np.empty_like(out)
    for axis in range(3):
        was, now = np.moveaxis(out.copy(), axis, 0), np.moveaxis(out, axis, 0)
        buffer = np.moveaxis(spare, axis, 0)
        for by in range(1, min(most, taken.shape[axis])):
            for a, b in ((slice(by, None), slice(None, -by)), (slice(None, -by), slice(by, None))):
                np.add(was[a], kind(by * by), out=buffer[b])
                np.minimum(now[b], buffer[b], out=now[b])
    return np.sqrt(out, dtype=np.float32)


@dataclass
class Things:
    """Points of what stands somewhere, one for each cell, and how far from them every cell is."""

    low: np.ndarray
    """The middle of the first cell."""
    points: np.ndarray
    far: np.ndarray
    """Metres, up to `most`."""
    most: float

    @classmethod
    def at(cls, points: np.ndarray, low: np.ndarray, shape: Sequence[int], most: int) -> Things:
        """These points in a space of so many cells. The distances are only worked out near them."""
        far = np.full(tuple(shape), most * CELL_M, dtype=np.float32)
        cells = np.rint((points - low) / CELL_M).astype(int)
        cells = cells[((cells >= 0) & (cells < np.array(shape))).all(axis=1)]
        if len(cells):
            a = np.maximum(cells.min(axis=0) - most, 0)
            b = np.minimum(cells.max(axis=0) + most + 1, shape)
            taken = np.zeros(tuple(b - a), dtype=bool)
            taken[tuple((cells - a).T)] = True
            near = tuple(slice(i, j) for i, j in zip(a, b, strict=True))
            far[near] = far_from(taken, most) * CELL_M
        return cls(low, np.asarray(points, dtype=np.float64), far, most * CELL_M)

    def cell(self, at: np.ndarray) -> tuple[np.ndarray, ...]:
        """The cell of each place, the nearest one for a place beyond them all."""
        cells = np.rint((at - self.low) / CELL_M).astype(int)
        return tuple(np.clip(cells, 0, np.array(self.far.shape) - 1).reshape(-1, 3).T)

    def gaps(self, at: np.ndarray, radii: np.ndarray, upto: float) -> np.ndarray:
        """How far the skin of spheres, (..., 3) and as many radii, is from the nearest point. Less
        than nothing is inside. To the millimetre up to `upto`, and about right beyond."""
        flat, size = at.reshape(-1, 3), np.broadcast_to(radii, at.shape[:-1]).reshape(-1)
        out = self.far[self.cell(flat)] - size
        some = np.flatnonzero(out < upto + CELL_M)
        if len(some):
            most = float(size.max()) + upto + 2 * CELL_M
            out[some] = nearest(self.points, flat[some], most)[0] - size[some]
        return np.asarray(out.reshape(at.shape[:-1]))


def nearest(points: np.ndarray, at: np.ndarray, most: float) -> tuple[np.ndarray, np.ndarray]:
    """How far the nearest of the points is from each place, up to `most`, and its number. Places
    that follow each other should be near each other: it goes by the points round some at a time."""
    far, which = np.full(len(at), most), np.zeros(len(at), dtype=int)
    for i in range(0, len(at), 128):
        some, now = at[i : i + 128], slice(i, i + 128)
        near = np.flatnonzero(_within(points, some.min(axis=0) - most, some.max(axis=0) + most))
        if not len(near):
            continue
        middle = some.mean(axis=0)
        own, others = some - middle, points[near] - middle
        square = (own**2).sum(axis=1)[:, None] + (others**2).sum(axis=1) - 2.0 * (own @ others.T)
        first = square.argmin(axis=1)
        which[now] = near[first]
        far[now] = np.sqrt(np.clip(square[np.arange(len(some)), first], 0.0, most * most))
    return far, which


def _of_look(seen: Any, newer: Sequence[_Eye] = ()) -> tuple[list[np.ndarray], list[_Eye], Any]:
    """What each camera of a look shows, but for the arm and for what the eyes of newer looks see
    through, its own eyes, and the arm as it stood then."""
    own = body_of(seen.state.q, seen.state.tool, float(seen.state.gripper), lens_of(seen))
    points, eyes = [], []
    for camera in seen.cameras.values():
        if not v._placed(camera):
            continue
        some = _shown(camera)
        some = _thinned(some[~near_any(some, own, OWN_M)])
        some = some[~_foot(some, seen.state.q)]
        for eye in newer:
            some = some[~eye.through(some)]
        points.append(some)
        eyes.append(_Eye(camera))
    return points, eyes, own


@dataclass(frozen=True)
class Stood:
    """What looks from before something was touched have shown, a point for each cell, and the
    number of the look that has shown it last."""

    points: np.ndarray
    looks: np.ndarray

    @classmethod
    def none(cls) -> Stood:
        return cls(np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=int))

    def then(
        self, number: int, seen: Any, of: Callable[[np.ndarray], np.ndarray] = lambda all_: all_
    ) -> Stood:
        """And a later look: what of it all stands somewhere (`of`), and nothing that it sees
        through."""
        some, eyes, _ = _of_look(seen)
        new, old = of(np.concatenate([*some, self.points[:0]])), self.without(eyes)
        points = np.concatenate([new.astype(np.float32), old.points])
        looks = np.concatenate([np.full(len(new), number), old.looks])
        keep = _one_each(points) if len(points) else slice(0)
        return Stood(points[keep], looks[keep])

    def without(self, eyes: Sequence[_Eye]) -> Stood:
        """But for what these eyes see through."""
        stays = np.ones(len(self.points), dtype=bool)
        for eye in eyes:
            stays[stays] = ~eye.through(self.points[stays])
        return Stood(self.points[stays], self.looks[stays])


@dataclass
class Space:
    """What the looks say of the space round the arm."""

    points: np.ndarray
    """(n, 3): a point of what stands somewhere, one for each cell that has any."""
    eyes: list[_Eye]
    stood: list[np.ndarray]
    """Where the arm is now and was at the looks, whose place was free then: spheres."""

    @classmethod
    def seen(cls, looks: Sequence[Any], now: np.ndarray) -> Space:
        """By these looks, the newest first, and with the arm as it stands now."""
        eyes: list[_Eye] = []
        stood, points = [now], []
        for seen in looks:
            if not seen.state.readable:
                continue
            some, mine, own = _of_look(seen, eyes)
            points += some
            eyes += mine
            stood.append(own)
        all_ = np.concatenate(points) if points else np.empty((0, 3), dtype=np.float32)
        # what stood where the hand itself is by now was moved by it
        all_ = all_[~near_any(all_, now[:HAND], -0.002)] if len(all_) else all_
        return cls(_thinned(all_).astype(np.float64), eyes, stood)

    def known(self, at: np.ndarray) -> np.ndarray:
        """Which places some look has seen, or the arm itself has stood in: (..., 3) to (...)."""
        flat = at.reshape(-1, 3).astype(np.float32)
        out = np.zeros(len(flat), dtype=bool)
        for eye in self.eyes:
            left = np.flatnonzero(~out)
            out[left] = eye.through(flat[left])
        for spheres in self.stood:
            left = np.flatnonzero(~out)
            out[left] = near_any(flat[left], spheres, OWN_M)
        return out.reshape(at.shape[:-1])
