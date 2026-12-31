"""Poses, straight segments, the gripper's pads, and pixels to points: numpy, for both sides.

One convention throughout, RoboLab's own (its docs/frames.md): the robot-root frame, x forward from
the arm's base across the table, y to the arm's left, z up, metres. A pose is seven numbers,
`[x, y, z, qw, qx, qy, qz]`, of the gripper's `base_link`, which both action spaces control. A
camera's pose is 4 by 4 in that frame with x right in the picture, y down and z the way it looks.

The gripper points along `base_link`'s +x and its two pads part along its y. RoboLab states both,
with the table of where the pads' midpoint lies as they close, in
`policies/ai_native/common/prompts.py` at 364f1b88 (`DROID_GRIPPER_GEOMETRY_PROMPT`), as nominal
linkage geometry. `robolab/robots/droid.py` has a comment that puts the fingertips along +z, which
the table, the wrist camera's calibration and the start pose all contradict. From reading: the
simulator has not confirmed it yet.

Standard library and numpy, Python 3.11 on, since the far end runs it too.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .wirecodec import Camera

PAD_CLOSURE = (0.0, 0.25, 0.5, 0.75, 1.0)
PAD_FORWARD_M = (0.13010, 0.13651, 0.14101, 0.14343, 0.14366)
"""How far along `base_link`'s +x the pads' midpoint lies, by the gripper's closure."""
PAD_GAP_M = (0.0850, 0.0666, 0.0461, 0.0242, 0.0018)
"""The gap between the pads' inner faces, by the gripper's closure."""

DOWN = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
"""The quaternion that points the fingers straight down with the pads parting along y."""


# ── quaternions, w first ─────────────────────────────────────────────────────────────────────


def unit(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """`q` at length one with w not negative, which is the same rotation."""
    values: np.ndarray = np.asarray(q, dtype=np.float64).reshape(4)
    length = float(np.linalg.norm(values))
    if not math.isfinite(length) or length < 1e-9:
        raise ValueError(f"{values.tolist()} is no rotation")
    values = values / length
    return -values if values[0] < 0 else values


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation `b` and then `a`."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def matrix(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """The 3 by 3 rotation of a quaternion."""
    w, x, y, z = unit(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def from_matrix(r: np.ndarray) -> np.ndarray:
    """The quaternion of a 3 by 3 rotation, by its largest component, so none is divided by
    something near zero."""
    m = np.asarray(r, dtype=np.float64)
    squares = np.array(
        [
            1 + m[0, 0] + m[1, 1] + m[2, 2],
            1 + m[0, 0] - m[1, 1] - m[2, 2],
            1 - m[0, 0] + m[1, 1] - m[2, 2],
            1 - m[0, 0] - m[1, 1] + m[2, 2],
        ]
    )
    at = int(np.argmax(squares))
    rows = (
        (squares[0], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]),
        (m[2, 1] - m[1, 2], squares[1], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]),
        (m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], squares[2], m[1, 2] + m[2, 1]),
        (m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], squares[3]),
    )
    return unit(np.array(rows[at]))


def turned(axis: Sequence[float] | np.ndarray, radians: float) -> np.ndarray:
    """The quaternion of a turn about `axis`."""
    along = np.asarray(axis, dtype=np.float64).reshape(3)
    along = along / np.linalg.norm(along)
    return unit(np.concatenate(([math.cos(radians / 2)], math.sin(radians / 2) * along)))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """How far apart two rotations are, in radians, 0 to pi."""
    d = multiply(unit(a), conjugate(unit(b)))
    return 2.0 * math.atan2(float(np.linalg.norm(d[1:])), abs(float(d[0])))


def slerp(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The rotation `share` of the way from `a` to `b`, the short way round."""
    start, end = unit(a), unit(b)
    dot = float(np.dot(start, end))
    if dot < 0:
        end, dot = -end, -dot
    if dot > 0.9995:
        return unit(start + share * (end - start))
    theta = math.acos(min(1.0, dot))
    return unit(
        (math.sin((1 - share) * theta) * start + math.sin(share * theta) * end) / math.sin(theta)
    )


# ── poses ────────────────────────────────────────────────────────────────────────────────────


def as_pose(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Seven finite numbers as a pose, its quaternion made a unit one."""
    pose = np.asarray(values, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"a pose is seven finite numbers, and this is {pose.tolist()}")
    return np.concatenate((pose[:3], unit(pose[3:])))


def pose_matrix(pose: Sequence[float] | np.ndarray) -> np.ndarray:
    """A pose as 4 by 4."""
    values = as_pose(pose)
    out = np.eye(4)
    out[:3, :3] = matrix(values[3:])
    out[:3, 3] = values[:3]
    return out


def pose_from_matrix(m: np.ndarray) -> np.ndarray:
    return np.concatenate((np.asarray(m)[:3, 3], from_matrix(np.asarray(m)[:3, :3])))


def segment(start: np.ndarray, end: np.ndarray, steps: int) -> np.ndarray:
    """`steps` poses in equal strides from `start`, which is not among them, to `end`, which is
    the last: straight in position, the short way round in rotation."""
    if steps < 1:
        raise ValueError(f"a segment is at least one step, not {steps}")
    a, b = as_pose(start), as_pose(end)
    shares = np.arange(1, steps + 1) / steps
    out = np.empty((steps, 7))
    out[:, :3] = a[:3] + shares[:, None] * (b[:3] - a[:3])
    for i, share in enumerate(shares):
        out[i, 3:] = slerp(a[3:], b[3:], float(share))
    return out


# ── the gripper's pads ───────────────────────────────────────────────────────────────────────


def pad_forward(closure: float) -> float:
    """How far in front of `base_link` the pads' midpoint is at this closure, metres."""
    return float(np.interp(closure, PAD_CLOSURE, PAD_FORWARD_M))


def pad_gap(closure: float) -> float:
    """The gap between the pads at this closure, metres."""
    return float(np.interp(closure, PAD_CLOSURE, PAD_GAP_M))


def point_ahead(pose: np.ndarray, forward: float) -> np.ndarray:
    """The point `forward` metres in front of the gripper's base, along its fingers."""
    values = as_pose(pose)
    return values[:3] + matrix(values[3:])[:, 0] * forward


def base_for_point(point: np.ndarray, rotation: np.ndarray, forward: float) -> np.ndarray:
    """The pose of `base_link` that puts the point `forward` in front of it at `point`."""
    q = unit(rotation)
    return np.concatenate((np.asarray(point, dtype=np.float64) - matrix(q)[:, 0] * forward, q))


# ── cameras ──────────────────────────────────────────────────────────────────────────────────

_FROM_OPENGL = np.diag([1.0, -1.0, -1.0])


def camera_from_opengl(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """A camera's pose on this wire from an engine that gives it as OpenGL does: x right, y up,
    looking along -z."""
    out = np.eye(4)
    out[:3, :3] = matrix(rotation) @ _FROM_OPENGL
    out[:3, 3] = np.asarray(position, dtype=np.float64)
    return out


def point_at(camera: Camera, u: float, v: float, depth: float) -> np.ndarray:
    """The point in the robot-root frame that pixel (u, v) shows at `depth` metres along the
    camera's axis. Pixel (0, 0) is the middle of the top left pixel."""
    k = camera.k
    ray = np.array([(u - k[0, 2] + 0.5) / k[0, 0], (v - k[1, 2] + 0.5) / k[1, 1], 1.0])
    return camera.pose[:3, :3] @ (ray * depth) + camera.pose[:3, 3]


def pixel_of(camera: Camera, point: np.ndarray) -> tuple[float, float, float]:
    """Where `point` falls in the picture, and its depth, which is not positive for a point behind
    the camera. The inverse of `point_at`."""
    p = camera.pose[:3, :3].T @ (np.asarray(point, dtype=np.float64) - camera.pose[:3, 3])
    z = float(p[2])
    if z <= 1e-9:
        return math.nan, math.nan, z
    k = camera.k
    return (
        float(k[0, 0] * p[0] / z + k[0, 2] - 0.5),
        float(k[1, 1] * p[1] / z + k[1, 2] - 0.5),
        z,
    )


@dataclass(frozen=True)
class Window:
    """A close-up: a rectangle of one camera's picture, in its pixels, and how much it is
    enlarged."""

    camera: str
    left: int
    top: int
    width: int
    height: int
    scale: int

    def source(self, u: float, v: float) -> tuple[float, float]:
        """The pixel of the camera's own picture that the close-up's pixel (u, v) shows."""
        return (u + 0.5) / self.scale - 0.5 + self.left, (v + 0.5) / self.scale - 0.5 + self.top

    def shown(self, u: float, v: float) -> tuple[float, float]:
        """The close-up's pixel that shows the pixel (u, v) of the camera's own picture. The
        inverse of `source`."""
        return (u - self.left + 0.5) * self.scale - 0.5, (v - self.top + 0.5) * self.scale - 0.5


__all__ = [
    "DOWN",
    "PAD_CLOSURE",
    "PAD_FORWARD_M",
    "PAD_GAP_M",
    "Window",
    "angle_between",
    "as_pose",
    "base_for_point",
    "camera_from_opengl",
    "conjugate",
    "from_matrix",
    "matrix",
    "multiply",
    "pad_forward",
    "pad_gap",
    "pixel_of",
    "point_ahead",
    "point_at",
    "pose_from_matrix",
    "pose_matrix",
    "segment",
    "slerp",
    "turned",
    "unit",
]
