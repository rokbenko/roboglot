"""What the looks before the last one have seen of things that still stand where they stood.

One look shows one side of a thing, and the next, from elsewhere, another. Every pixel is a point in
the robot's frame, so they add up as long as nothing has moved between them. The tools keep the
looks since the hand last closed or opened or the arm met something (`verbs._Memory.looks`). Out of
each go the arm, the hand and what that held, as they stood then. And each is held against the last
look before it counts: where one of the two sees through a place at which the other saw something,
one of them is of another time."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from roboglot.verbs.registry import VerbContext
from roboglot_robolab import verbs as v
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements.own import Own

GONE_M = 0.01
"""A camera sees through a place where what it shows is farther off by more than this."""


@dataclass(frozen=True)
class Earlier:
    """A picture of a look before the last."""

    camera: Camera
    own: Own
    look: int
    """How many looks before the last it was taken."""


def before(ctx: VerbContext) -> list[Earlier]:
    """The pictures of the looks since which nothing was touched, the newest first."""
    out = []
    for n, seen in enumerate(v._memory(ctx).looks, 1):
        if (own := Own.of(seen.state)) is not None:
            placed = [camera for camera in seen.cameras.values() if v._placed(camera)]
            out += [Earlier(camera, own, n) for camera in placed]
    return out


def sees_through(camera: Camera, points: np.ndarray) -> bool:
    """Whether a camera shows something farther off than these points, where they would be in its
    picture. A few at an edge do not count, where a pixel shows what is beside it."""
    p, k = (points - camera.pose[:3, 3]) @ camera.pose[:3, :3], camera.k
    p = p[p[:, 2] > 0.02]
    x, y, z = p.T
    u, w = k[0, 0] * x / z + k[0, 2] - 0.5, k[1, 1] * y / z + k[1, 2] - 0.5
    height, width = camera.depth.shape
    inside = (u >= 1) & (w >= 1) & (u <= width - 2) & (w <= height - 2)
    r, c, z = np.rint(w[inside]).astype(int), np.rint(u[inside]).astype(int), z[inside]
    least = np.full(len(z), np.inf, dtype=np.float32)
    for down in (-1, 0, 1):
        for right in (-1, 0, 1):
            np.fmin(least, camera.depth[r + down, c + right], out=least)
    return int((least > z + GONE_M).sum()) > max(12, 0.005 * len(z))


def same(one: Camera, points: np.ndarray, others: Iterable[tuple[Camera, np.ndarray]]) -> bool:
    """Whether a picture and the points it shows go with other pictures and the points they show:
    neither sees through what the other saw."""
    return not any(sees_through(one, seen) or sees_through(eye, points) for eye, seen in others)
