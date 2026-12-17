"""The SO-101 arm's kinematic chain as a table of numbers, and its kinematics without MuJoCo.

CaaP's planner and its simulator need little of the arm: where each joint sits and which way it
turns, how far each may go, the gripper's site, the wrist camera and the two jaw pads. CaaP read
all of it off the arm's description in MuJoCo, which wants the description's file and its meshes
wherever a plan is made. Roboglot commits no upstream asset (CONTRIBUTING.md), and on 2026-12-17
the owner decided that the numbers may sit in the tree with their source named while the file
and its meshes may not. So the numbers are here, and the functions below answer what the planner
and the simulator asked MuJoCo: forward kinematics, a point's Jacobian, where the site sits on the
gripper body, the camera's pose, the joints' ranges, and the jaws' gap that the simulator's grasp
stops at. `site_pose` gives the site's own frame besides, the frame CaaP's tool offset is given
in, though CaaP never asked MuJoCo for it.

Source: MuJoCo Menagerie (https://github.com/google-deepmind/mujoco_menagerie), the file
`robotstudio_so101/so101.xml` at commit `79a68d43c43bf2a2b281495be4c0fe7759506db2` (2026-11-27),
whose own changelog's newest entry, of 2026-09-27, set `wrist_roll`'s upper limit. It is under
the Apache License 2.0, and Menagerie derived it from The Robot Studio's `so101_new_calib.xml`
(TheRobotStudio/SO-ARM100). The copy read is CaaP's, `assets/so101/so101.xml` at CaaP's commit
`733c0ba` (git blob `38bd905c819c8c6d755fecb6394d166944262cce`), which CaaP's `SOURCE.md` says
is unmodified.

The numbers are the ones `scripts/caap_chain_check.py --table` printed with mujoco 4.2.0 on
2026-12-17 from the `MjModel` that `MjModel.from_xml_path` compiled, so they are the frames
MuJoCo computes with rather than the file's text. The two differ only in the quaternions, which
the compiler divides by their norm: the file's `1 0 0 1` is stored as (0.7071067811865475, 0, 0,
0.7071067811865475), and the gripper's and the camera's, which the file rounds, come out a little
off its digits, the gripper's 0.706897 as 0.7068973380865913. The compiled `MjModel` keeps
`camera_mount` as a body of its own, at the gripper's origin and unturned. The same script holds
every number here to that `MjModel` bit for bit, and every function below to MuJoCo's own over
thousands of configurations.

Which number is which:

- `BODIES`: each body's parent, then `body_pos` and `body_quat`, where its frame sits in its
  parent's: metres, and a unit quaternion w, x, y, z.
- `HINGES`: each joint in the order of CaaP's `JOINTS` (`caap/types.py`): the body it turns,
  then `jnt_axis` and `jnt_pos` in that body's frame, and `jnt_range` in radians. A joint turns
  its body about that axis through that point, after the body's own offset, and every angle
  counts from 0, which is `qpos0` for each.
- `SITE`: `gripperframe`, its body, `site_pos` and `site_quat`.
- `CAMERA`: `wrist_cam`, its body, `cam_pos` and `cam_quat`; and `CAMERA_FOVY_DEG`, `cam_fovy`.
  The camera's mode is fixed, so it rides on its body, and it is a plain perspective one with no
  sensor size, so `cam_fovy` alone gives its vertical field of view.
- `PADS`: `fixed_jaw_box4` and `moving_jaw_box2`, the thin boxes at the jaws' tips: their body,
  `geom_pos`, `geom_quat` and `geom_size`, the box's half sizes.

The base body sits at the description's origin, unturned, so every pose below is in the base's
frame, the frame CaaP's planner works in.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]
Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Matrix = tuple[float, ...]
"""A rotation as its nine entries, row by row. The walk below multiplies these in plain Python:
the planner calls it in its solver's inner loop, and on a 3 by 3 array most of numpy's time goes
on the call rather than the sum, which made a numpy walk about four times slower than this one."""


class Body(NamedTuple):
    """A body's frame in its parent's."""

    parent: str
    pos: Vec3
    quat: Quat


class Hinge(NamedTuple):
    """A joint: the body it turns, its axis and the point it turns about, and how far it goes."""

    body: str
    axis: Vec3
    pos: Vec3
    range: tuple[float, float]


class Frame(NamedTuple):
    """Something fixed on a body: the site or the camera."""

    body: str
    pos: Vec3
    quat: Quat


class Pad(NamedTuple):
    """A box fixed on a body, and its half sizes."""

    body: str
    pos: Vec3
    quat: Quat
    size: Vec3


BODIES: dict[str, Body] = {
    "base": Body("world", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    "shoulder": Body("base", (0.0388353, 0.0, 0.0624), (0.0, 0.0, -1.0, 0.0)),
    "upper_arm": Body("shoulder", (-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),
    "lower_arm": Body(
        "upper_arm", (-0.11257, -0.028, 0.0), (0.7071067811865475, 0.0, 0.0, 0.7071067811865475)
    ),
    "wrist": Body(
        "lower_arm", (-0.1349, 0.0052, 0.0), (0.7071067811865475, 0.0, 0.0, -0.7071067811865475)
    ),
    "gripper": Body(
        "wrist",
        (5.55112e-17, -0.0611, 0.0181),
        (0.017209108230571014, -0.017209108230571014, 0.7068973380865913, 0.7068973380865913),
    ),
    "camera_mount": Body("gripper", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    "moving_jaw_so101_v1": Body(
        "gripper", (0.0202, 0.0188, -0.0234), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)
    ),
}

HINGES: dict[str, Hinge] = {
    "shoulder_pan": Hinge("shoulder", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (-1.91986, 1.91986)),
    "shoulder_lift": Hinge("upper_arm", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (-1.7453293, 1.7453293)),
    "elbow_flex": Hinge("lower_arm", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (-1.69, 1.69)),
    "wrist_flex": Hinge("wrist", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (-1.658063, 1.658063)),
    "wrist_roll": Hinge("gripper", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (-2.7438473, 2.8412063)),
    "gripper": Hinge(
        "moving_jaw_so101_v1", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (-0.174533, 1.7453292)
    ),
}

SITE = Frame(
    "gripper", (0.012, -0.000218, -0.098127), (0.7071067811865475, 0.0, 0.7071067811865475, 0.0)
)
"""`gripperframe`: CaaP's planner puts its tool point at a fixed offset from it."""

CAMERA = Frame(
    "camera_mount",
    (-0.00296, 0.05436, -0.0531),
    (0.9582796540567949, -0.28579189682785777, -0.001555999438277302, 0.004546998358513426),
)
"""`wrist_cam`, the camera CaaP's simulator detects the cube through."""

CAMERA_FOVY_DEG = 61.0
"""The wrist camera's vertical field of view in degrees, which CaaP's simulated detection projects
with."""

PADS: dict[str, Pad] = {
    "fixed_jaw_box4": Pad(
        "gripper", (-0.009, 0.0, -0.0982), (1.0, 0.0, 0.0, 0.0), (0.001, 0.004, 0.004)
    ),
    "moving_jaw_box2": Pad(
        "moving_jaw_so101_v1",
        (-0.0113, -0.076, 0.01875),
        (1.0, 0.0, 0.0, 0.0),
        (0.001, 0.004, 0.004),
    ),
}

ARM: tuple[str, ...] = tuple(HINGES)[:5]
"""The five joints the planner moves, in the order every function here takes their angles."""


def _rotation(quat: Sequence[float]) -> Matrix:
    """A unit quaternion (w, x, y, z) as a rotation, written as `mju_quat2Mat` writes it."""
    w, x, y, z = quat
    return (
        w * w + x * x - y * y - z * z,
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    )


def _times(a: Matrix, b: Matrix) -> Matrix:
    """The rotation `a` then `b` in `a`'s frame: their product."""
    a0, a1, a2, a3, a4, a5, a6, a7, a8 = a
    b0, b1, b2, b3, b4, b5, b6, b7, b8 = b
    return (
        a0 * b0 + a1 * b3 + a2 * b6,
        a0 * b1 + a1 * b4 + a2 * b7,
        a0 * b2 + a1 * b5 + a2 * b8,
        a3 * b0 + a4 * b3 + a5 * b6,
        a3 * b1 + a4 * b4 + a5 * b7,
        a3 * b2 + a4 * b5 + a5 * b8,
        a6 * b0 + a7 * b3 + a8 * b6,
        a6 * b1 + a7 * b4 + a8 * b7,
        a6 * b2 + a7 * b5 + a8 * b8,
    )


def _apply(a: Matrix, v: Sequence[float]) -> Vec3:
    x, y, z = v
    return (
        a[0] * x + a[1] * y + a[2] * z,
        a[3] * x + a[4] * y + a[5] * z,
        a[6] * x + a[7] * y + a[8] * z,
    )


def _plus(u: Sequence[float], v: Sequence[float]) -> Vec3:
    return (u[0] + v[0], u[1] + v[1], u[2] + v[2])


def _minus(u: Sequence[float], v: Sequence[float]) -> Vec3:
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def _cross(u: Sequence[float], v: Sequence[float]) -> Vec3:
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def _path(body: str, root: str = "world") -> tuple[str, ...]:
    """The bodies from `root` out to `body`, each the parent of the next, `root` itself left out."""
    path: list[str] = []
    while body != root:
        path.append(body)
        body = BODIES[body].parent
    return tuple(reversed(path))


_IDENTITY = _rotation((1.0, 0.0, 0.0, 0.0))
_TURN = {name: _rotation(body.quat) for name, body in BODIES.items()}
_HINGE_ON = {hinge.body: name for name, hinge in HINGES.items()}
_TO_GRIPPER = _path("gripper")
_TO_CAMERA = _path(CAMERA.body)
_SITE_ROT = _rotation(SITE.quat)
_CAMERA_ROT = _rotation(CAMERA.quat)


@functools.lru_cache(maxsize=16)
def _walk(
    path: tuple[str, ...], angles: tuple[tuple[str, float], ...]
) -> tuple[Vec3, Matrix, tuple[tuple[Vec3, Vec3], ...]]:
    """The last body of `path` placed in the frame of the first one's parent, each hinge on the
    way turned to its angle in `angles`, as `mj_kinematics` places it: its position, its
    rotation, and each hinge's anchor and axis in that frame, in the order the path meets them.

    The last few walks are kept, because the planner asks for a pose and then for the Jacobian at
    the same angles, and what is kept is tuples, which nobody can change."""
    turned = dict(angles)
    pos: Vec3 = (0.0, 0.0, 0.0)
    rot = _IDENTITY
    hinges: list[tuple[Vec3, Vec3]] = []
    for body in path:
        pos = _plus(pos, _apply(rot, BODIES[body].pos))
        rot = _times(rot, _TURN[body])
        name = _HINGE_ON.get(body)
        if name is not None:
            hinge = HINGES[name]
            anchor = _plus(pos, _apply(rot, hinge.pos))
            hinges.append((anchor, _apply(rot, hinge.axis)))
            half = 0.5 * turned[name]
            x, y, z = hinge.axis
            sin = math.sin(half)
            rot = _times(rot, _rotation((math.cos(half), x * sin, y * sin, z * sin)))
            pos = _minus(anchor, _apply(rot, hinge.pos))
    return pos, rot, tuple(hinges)


def _arm(q: ArrayLike) -> tuple[tuple[str, float], ...]:
    angles = np.asarray(q, dtype=np.float64)
    if angles.shape != (len(ARM),):
        raise ValueError(f"expected the angles of the {len(ARM)} arm joints, got {angles.shape}")
    return tuple(zip(ARM, angles.tolist(), strict=True))


def _vec3(v: ArrayLike) -> Vec3:
    x, y, z = np.asarray(v, dtype=np.float64).reshape(3).tolist()
    return (x, y, z)


def _array(v: Sequence[float] | Sequence[Vec3]) -> Floats:
    return np.array(v, dtype=np.float64)


def _matrix(rot: Matrix) -> Floats:
    return np.array(rot, dtype=np.float64).reshape(3, 3)


def forward(q: ArrayLike) -> tuple[Floats, Floats]:
    """The gripper body's position (3,) and rotation (3, 3) in the base frame, for the five arm
    joints' angles in radians: `xpos` and `xmat` after `mj_kinematics`."""
    pos, rot, _ = _walk(_TO_GRIPPER, _arm(q))
    return _array(pos), _matrix(rot)


def point(q: ArrayLike, local: ArrayLike) -> Floats:
    """Where a point fixed on the gripper body, given in its frame, is in the base frame."""
    pos, rot, _ = _walk(_TO_GRIPPER, _arm(q))
    return _array(_plus(pos, _apply(rot, _vec3(local))))


def jacobian(q: ArrayLike, local: ArrayLike) -> tuple[Floats, Floats]:
    """How fast a point fixed on the gripper body moves and turns per radian of each arm joint:
    the positional and the rotational Jacobian, (3, 5) each, a column per joint of `ARM`.

    It is the arm's five columns of what `mj_jac` gives for that point and that body, which is
    what CaaP's solver reads. Each hinge turns everything outboard of it about its own axis, so
    its column is that axis, and the axis crossed with the lever from the hinge to the point."""
    pos, rot, hinges = _walk(_TO_GRIPPER, _arm(q))
    at = _plus(pos, _apply(rot, _vec3(local)))
    moves = [_cross(axis, _minus(at, anchor)) for anchor, axis in hinges]
    return _array(moves).T, _array([axis for _, axis in hinges]).T


def site_pose(q: ArrayLike) -> tuple[Floats, Floats]:
    """`gripperframe`'s position and rotation in the base frame: `site_xpos` and `site_xmat`."""
    pos, rot, _ = _walk(_TO_GRIPPER, _arm(q))
    return _array(_plus(pos, _apply(rot, SITE.pos))), _matrix(_times(rot, _SITE_ROT))


def site_point(offset: ArrayLike) -> Floats:
    """A point given in `gripperframe`'s own frame, in the gripper body's frame, where `point`
    and `jacobian` take it: how CaaP's planner turns its tool offset into a point on the body."""
    return _array(_plus(SITE.pos, _apply(_SITE_ROT, _vec3(offset))))


def camera_pose(q: ArrayLike) -> tuple[Floats, Floats]:
    """The wrist camera's position and rotation in the base frame, with MuJoCo's camera axes:
    x to the picture's right, y up it, and the camera looking along -z. These are `cam_xpos`
    and `cam_xmat` as `mj_camlight` leaves them for a camera in fixed mode."""
    pos, rot, _ = _walk(_TO_CAMERA, _arm(q))
    return _array(_plus(pos, _apply(rot, CAMERA.pos))), _matrix(_times(rot, _CAMERA_ROT))


def joint_ranges() -> Floats:
    """Each joint's lower and upper limit in radians, (6, 2), in the order of `HINGES`."""
    return np.array([hinge.range for hinge in HINGES.values()], dtype=np.float64)


def jaw_gap(gripper: float) -> float:
    """How far the jaws stand open, in metres, at the gripper joint's angle in radians, measured
    as CaaP's simulator measures it to find where its jaws stop on a cube: along the gripper
    body's x axis, from the fixed pad's centre to the moving pad's, less each pad's half
    thickness (`geom_size`'s first entry). The pads are parallel only at 0: the moving one turns
    with the joint, by about 11 degrees where they stop on a 30 mm cube, and the measure leaves
    that out, as CaaP's does.

    It needs no other joint, since both pads ride on the gripper body or outboard of it. It grows
    as the jaw opens, to within 0.03 rad of the top of the gripper's range, where the moving
    pad's swing starts to bring it back."""
    fixed, moving = PADS["fixed_jaw_box4"], PADS["moving_jaw_box2"]
    return _pad_x(moving, gripper) - _pad_x(fixed, gripper) - (fixed.size[0] + moving.size[0])


def _pad_x(pad: Pad, gripper: float) -> float:
    """A pad's centre along the gripper body's x axis, with the gripper joint at that angle."""
    pos, rot, _ = _walk(_path(pad.body, root="gripper"), (("gripper", float(gripper)),))
    return _plus(pos, _apply(rot, pad.pos))[0]
