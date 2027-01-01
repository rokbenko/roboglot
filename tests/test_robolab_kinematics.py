"""The simulated DROID arm's chain: where its gripper is, what puts it there, and what the pilot is
told where nothing does.

Nothing here takes the module's word for itself. Where the gripper is comes from the simulator's
own recording and from the chain written out a second time below, the way Franka and silos-0
publish it. An answer counts when that second chain puts the gripper where it was asked for, a
refusal when a search over that chain finds nothing either, and advice when taking it works.
"""

from __future__ import annotations

import ast
import math
import re
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

try:
    from roboglot_robolab.farend import geometry as G
    from roboglot_robolab.farend import kinematics as K
except ModuleNotFoundError:  # a simulator's Python, which has `farend` and no Roboglot
    from farend import geometry as G  # type: ignore[no-redef]
    from farend import kinematics as K  # type: ignore[no-redef]

LOW, HIGH = K.LIMITS_RAD.T
STILL = np.zeros(7)

RECORDED = (
    (
        (-0.0009349399, -0.6271109, -0.0001538357, -2.512664, 0.00022639, 1.88641, -0.002061352),
        (0.3601535, -0.0003731987, 0.471752, 0.7074095, -0.0002220685, 0.7068037, 0.0004369039),
    ),
    (
        (-0.06474077, -0.3162463, -0.05388503, -2.552547, -0.03549393, 2.251631, 0.006994317),
        (0.4199955, -0.05091988, 0.3627783, 0.7112885, 0.03149976, 0.7010626, -0.03984438),
    ),
    (
        (-0.03651425, 0.2908083, -0.1455586, -2.161688, 0.1088778, 2.321287, 0.8859038),
        (0.540178, -0.09678242, 0.2342, 0.5473217, 0.3774194, 0.6392546, -0.3864545),
    ),
    (
        (-0.01954735, 0.2738838, -0.1676631, -2.232295, 0.06935642, 2.429135, 0.9482706),
        (0.5282545, -0.1005841, 0.2252921, 0.5627653, 0.3845505, 0.6095775, -0.4047608),
    ),
    (
        (-0.1546069, 0.0658382, -0.09887382, -2.352724, 0.03781576, 2.282739, 0.6364644),
        (0.4739731, -0.1216176, 0.2737794, 0.5842872, 0.3101542, 0.680948, -0.3142019),
    ),
    (
        (-0.1008502, 0.1576687, -0.07509495, -2.495084, 0.05900054, 2.632026, -0.1176812),
        (0.4620773, -0.08418126, 0.2050845, 0.6998552, 0.04539675, 0.7121305, -0.03181045),
    ),
    (
        (-0.1248549, 0.2801235, -0.01299399, -2.262963, 0.03645965, 2.464207, -0.9117855),
        (0.5240378, -0.07250571, 0.2113987, 0.6371812, -0.2376404, 0.6789727, 0.2766283),
    ),
    (
        (0.1742473, 0.03754332, 0.1277506, -2.357548, -0.1010832, 2.275099, -0.830408),
        (0.4671746, 0.1416709, 0.2852781, 0.5346751, -0.4113558, 0.6286938, 0.3868503),
    ),
    (
        (0.01010059, -0.2284562, -0.02324916, -2.383542, 0.206027, 2.072028, -0.2503374),
        (0.4528305, 0.007850127, 0.3856621, 0.6814048, 0.02127971, 0.7227359, 0.1135231),
    ),
    (
        (0.1116061, -0.117026, 0.08464246, -2.482288, -0.05119784, 2.487697, -0.1387002),
        (0.4665895, 0.09208933, 0.3266185, 0.7367975, -0.1452015, 0.6498951, 0.1169714),
    ),
)
"""The seven joints and `base_link`'s pose, as Isaac Sim 5.0.0.0 wrote them at ten steps of the one
episode RoboLab publishes under its `examples/` (its `data.hdf5` at 364f1b88, whose sha256 starts
edf09c3f), to seven figures."""

FRANKA = (
    ((0.0, 0.0, 0.333), 0.0),
    ((0.0, 0.0, 0.0), -math.pi / 2),
    ((0.0, -0.316, 0.0), math.pi / 2),
    ((0.0825, 0.0, 0.0), math.pi / 2),
    ((-0.0825, 0.384, 0.0), -math.pi / 2),
    ((0.0, 0.0, 0.0), math.pi / 2),
    ((0.088, 0.0, 0.0), math.pi / 2),
)
"""Each joint's frame on the one before it, `xyz` and `roll`, and then the flange, as
franka_description has them in `robots/fer/kinematics.yaml` at 7aeeddc4."""
FLANGE = (0.0, 0.0, 0.107)
HAND_ON_FLANGE = (0.0, 0.0, 0.0, 0.92387950, 0.0, 0.0, -0.38268346)
HAND_ON_BASE_LINK = (-0.018174022, 0.0, 0.0, 0.27059817, 0.65328139, 0.27059805, 0.65328151)
"""The gripper's fixed joint as silos-0's `droid_kinematics.json` has it at e0f332ae: where it sits
on the flange, and where it sits on `base_link`."""


# ── the second chain ─────────────────────────────────────────────────────────────────────────


def _placed(xyz, roll=0.0) -> np.ndarray:
    out = np.eye(4)
    c, s = math.cos(roll), math.sin(roll)
    out[1:3, 1:3] = [[c, -s], [s, c]]
    out[:3, 3] = xyz
    return out


_MOUNT = (
    _placed(FLANGE)
    @ G.pose_matrix(HAND_ON_FLANGE)
    @ np.linalg.inv(G.pose_matrix(HAND_ON_BASE_LINK))
)


def frames(q) -> np.ndarray:
    """(..., 8, 4, 4): each joint's frame once it has turned, and `base_link`'s, for any number of
    arms `(..., 7)` at once."""
    q = np.asarray(q, dtype=float)
    now = np.eye(4)
    out = []
    for n, (xyz, roll) in enumerate(FRANKA):
        spin = np.zeros((*q.shape[:-1], 4, 4))
        c, s = np.cos(q[..., n]), np.sin(q[..., n])
        spin[..., 0, 0], spin[..., 0, 1], spin[..., 1, 0], spin[..., 1, 1] = c, -s, s, c
        spin[..., 2, 2] = spin[..., 3, 3] = 1.0
        now = now @ _placed(xyz, roll) @ spin
        out.append(now)
    out.append(now @ _MOUNT)
    return np.stack(out, axis=-3)


def matrices(poses) -> np.ndarray:
    return np.array([G.pose_matrix(p) for p in np.atleast_2d(poses)])


def apart(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far two sets of frames are from one another, metres and radians."""
    metres = np.linalg.norm(a[..., :3, 3] - b[..., :3, 3], axis=-1)
    chord = np.linalg.norm(a[..., :3, :3] - b[..., :3, :3], axis=(-1, -2)) / math.sqrt(8.0)
    return metres, 2.0 * np.arcsin(np.minimum(chord, 1.0))


def misses(q, poses) -> tuple[float, float]:
    """The farthest any of these arms holds its gripper from its pose, by the second chain."""
    metres, radians = apart(frames(np.atleast_2d(q))[:, 7], matrices(poses))
    return float(metres.max()), float(radians.max())


def searched(poses, *, starts=24, rounds=60) -> np.ndarray:
    """(k,): whether a search finds joints inside the limits for each of `k` poses. It shares no
    line with the module: from so many random postures at once it steps down what is missing, over
    the second chain, with every joint put back inside its limits after each step."""
    want = matrices(poses)
    low, high = LOW + K.INSIDE_RAD, HIGH - K.INSIDE_RAD
    q = np.random.default_rng(0).uniform(low, high, (starts, len(want), 7))
    found = np.zeros(len(want), dtype=bool)
    for _ in range(rounds):
        now = frames(q)
        hand, axes, origins = now[..., 7, :, :], now[..., :7, :3, 2], now[..., :7, :3, 3]
        metres, radians = apart(hand, want)
        found |= ((metres < 1e-5) & (radians < 1e-4)).any(axis=0)
        left = want[:, :3, :3] @ np.swapaxes(hand[..., :3, :3], -1, -2)
        turn = np.stack([left[..., 2, 1], left[..., 0, 2], left[..., 1, 0]], axis=-1)
        turn = turn - np.stack([left[..., 1, 2], left[..., 2, 0], left[..., 0, 1]], axis=-1)
        size = np.linalg.norm(turn, axis=-1)
        turn = turn * (radians / np.maximum(size, 1e-9))[..., None]
        missing = np.concatenate([want[:, :3, 3] - hand[..., :3, 3], 0.2 * turn], axis=-1)
        levers = np.cross(axes, hand[..., None, :3, 3] - origins)
        columns = np.concatenate([levers, 0.2 * axes], axis=-1)
        square = columns @ np.swapaxes(columns, -1, -2) + 1e-6 * np.eye(7)
        step = np.linalg.solve(square, columns @ missing[..., None])[..., 0]
        q = np.clip(q + np.clip(step, -0.5, 0.5), low, high)
    return found


# ── poses and lines to try ───────────────────────────────────────────────────────────────────


def tilted(yaw=0.0, tilt=0.0, bearing=0.0) -> np.ndarray:
    """The fingers `tilt` degrees from straight down towards `bearing`, the grasp turned `yaw`."""
    toward = math.radians(bearing)
    lean = G.turned((math.sin(toward), -math.cos(toward), 0.0), math.radians(tilt))
    return G.multiply(lean, G.multiply(G.turned((0.0, 0.0, 1.0), math.radians(yaw)), G.DOWN))


def pose(x, y, z, yaw=0.0, tilt=0.0, bearing=0.0) -> np.ndarray:
    return np.array([x, y, z, *tilted(yaw, tilt, bearing)])


def over_the_table(n: int, seed: int, *, tilt=60.0, yaw=180.0) -> np.ndarray:
    """(n, 7): random poses 0.25 to 0.75 m in front of the arm, 0.45 m to either side and up to half
    a metre high, the fingers within `tilt` degrees of straight down."""
    rng = np.random.default_rng(seed)
    least = math.cos(math.radians(tilt))
    return np.array(
        [
            pose(
                rng.uniform(0.25, 0.75),
                rng.uniform(-0.45, 0.45),
                rng.uniform(0.0, 0.5),
                rng.uniform(-yaw, yaw),
                math.degrees(math.acos(rng.uniform(least, 1.0))),
                rng.uniform(-180.0, 180.0),
            )
            for _ in range(n)
        ]
    )


def held_over_the_table(n: int, seed: int) -> np.ndarray:
    """(n, 7): poses of the same kind that the arm can hold for certain, since they are made from
    random joints inside the limits."""
    q = np.random.default_rng(seed).uniform(LOW + 0.01, HIGH - 0.01, (120 * n, 7))
    hand = frames(q)[:, 7]
    x, y, z = hand[:, 0, 3], hand[:, 1, 3], hand[:, 2, 3]
    there = (abs(x - 0.5) < 0.25) & (abs(y) < 0.45) & (abs(z - 0.25) < 0.25)
    there &= hand[:, 2, 0] < -0.5
    assert there.sum() >= n
    return np.array([G.pose_from_matrix(m) for m in hand[there][:n]])


def line(here, there, *, speed=0.25) -> np.ndarray:
    """The poses of a straight move, at so many metres and at most one radian a second."""
    here, there = np.asarray(here), np.asarray(there)
    seconds = max(math.dist(here[:3], there[:3]) / speed, G.angle_between(here[3:], there[3:]))
    return G.segment(here, there, max(1, math.ceil(seconds * 15)))


def joints_at(there) -> np.ndarray:
    found = K.inverse(there, K.START_RAD)
    assert isinstance(found, K.Solved), found
    return found.q


def inside(q) -> bool:
    """Whether every joint is inside its limits, and still is once it went over a wire as 32
    bits."""
    sent = np.asarray(q).astype(np.float32).astype(np.float64)
    return bool((sent > LOW).all() and (sent < HIGH).all())


def assert_follows(path, poses, start) -> None:
    """Every step on the line, inside the limits, and no joint asked to turn faster than it can."""
    assert not isinstance(path, K.Unreachable), path.why
    assert path.shape == (len(poses), 7)
    metres, radians = misses(path, poses)
    assert metres <= 0.001 and radians <= 0.01
    assert inside(path)
    speeds = np.abs(np.diff(np.array([start, *path]), axis=0)) * 15.0
    assert (speeds <= K.SPEED_RAD_S * (1 + 1e-9)).all()


# ── forward ──────────────────────────────────────────────────────────────────────────────────


def test_forward_gives_the_pose_the_simulator_recorded():
    for q, there in RECORDED:
        found = K.forward(q)
        assert found[:3] == pytest.approx(there[:3], abs=2e-6)
        assert G.angle_between(found[3:], there[3:]) < 2e-6


def test_forward_agrees_with_the_same_chain_written_the_way_it_is_published():
    q = np.random.default_rng(1).uniform(LOW, HIGH, (400, 7))
    found = np.array([K.forward(v) for v in q])
    metres, radians = misses(q, found)
    assert metres < 1e-8 and radians < 1e-6
    assert (found[:, 3] >= 0).all()
    assert np.linalg.norm(found[:, 3:], axis=1) == pytest.approx(1.0)


def test_the_arm_starts_with_the_fingers_straight_down():
    start = K.forward(K.START_RAD)
    assert start[:3] == pytest.approx((0.36, 0.0, 0.47), abs=0.003)
    assert G.angle_between(start[3:], G.DOWN) < 1e-6
    assert ((K.START_RAD > LOW + 0.5) & (K.START_RAD < HIGH - 0.5)).all()


def test_jacobian_is_how_the_gripper_moves_with_each_joint():
    for q in np.random.default_rng(2).uniform(LOW, HIGH, (50, 7)):
        found = K.jacobian(q)
        assert found.shape == (6, 7)
        h = 1e-6
        for joint in range(7):
            ahead, behind = (frames(q + s * h * np.eye(7)[joint])[7] for s in (1, -1))
            moved = (ahead[:3, 3] - behind[:3, 3]) / (2 * h)
            spin = (ahead[:3, :3] - behind[:3, :3]) / (2 * h) @ frames(q)[7][:3, :3].T
            turned = (spin[2, 1], spin[0, 2], spin[1, 0])
            assert found[:3, joint] == pytest.approx(moved, abs=1e-7)
            assert found[3:, joint] == pytest.approx(turned, abs=1e-7)


def test_link_points_run_along_the_arms_bones():
    bones = (0.333, 0.316, 0.0825, 0.0825, 0.384, 0.088, 0.107 + 0.018174022)
    for q in np.random.default_rng(3).uniform(LOW, HIGH, (50, 7)):
        points = K.link_points(q)
        assert np.linalg.norm(np.diff(points, axis=0), axis=1) == pytest.approx(bones)
        joints = frames(q)[:, :3, 3]  # joint 1's origin is joint 2's, and joint 5's is joint 6's
        assert points[[1, 2, 3, 5, 6, 7]] == pytest.approx(joints[[1, 2, 3, 4, 6, 7]], abs=1e-8)
        assert points[0] == pytest.approx((0.0, 0.0, 0.0))
        assert points[-1] == pytest.approx(K.forward(q)[:3])


# ── inverse ──────────────────────────────────────────────────────────────────────────────────


def test_every_pose_the_arm_can_hold_is_solved_from_where_it_starts():
    poses = held_over_the_table(500, seed=4)
    found = [K.inverse(p, K.START_RAD) for p in poses]
    refused = [f.why for f in found if isinstance(f, K.Unreachable)]
    assert not refused
    q = np.array([f.q for f in found])
    metres, radians = misses(q, poses)
    assert metres <= 0.001 and radians <= 0.01
    assert inside(q)
    assert max(f.position_error_m for f in found) == pytest.approx(metres, abs=1e-6)
    assert max(f.rotation_error_rad for f in found) == pytest.approx(radians, abs=1e-6)


def test_a_random_pose_over_the_table_is_solved_or_no_search_solves_it_either():
    poses = over_the_table(200, seed=5)
    found = [K.inverse(p, K.START_RAD) for p in poses]
    solved = np.array([isinstance(f, K.Solved) for f in found])
    assert solved.mean() > 0.85
    assert not searched(poses[~solved]).any()
    # and the search is worth asking: of what was solved it finds all but a few too
    assert searched(poses[solved][:40]).mean() > 0.9


def test_a_quaternion_may_have_either_sign_and_any_length():
    asked = pose(0.5, 0.1, 0.2, yaw=130, tilt=20)
    plain = joints_at(asked)
    for scale in (-1.0, 2.5, -0.01):
        other = np.concatenate((asked[:3], scale * asked[3:]))
        assert joints_at(other) == pytest.approx(plain, abs=1e-9)
        path = K.follow([other], plain)
        assert not isinstance(path, K.Unreachable)
        assert path[0] == pytest.approx(plain, abs=0.01)


def test_a_tighter_tolerance_is_kept():
    asked = pose(0.45, -0.2, 0.15, yaw=40, tilt=15, bearing=60)
    found = K.inverse(asked, K.START_RAD, tol_m=1e-6, tol_rad=1e-6)
    assert isinstance(found, K.Solved)
    metres, radians = misses(found.q, asked)
    assert metres <= 1.1e-6 and radians <= 1.1e-6


def test_the_spare_joint_keeps_the_arm_off_its_limits_and_near_its_start():
    """What a pilot asks for all day: the fingers near straight down, the grasp turned either
    way."""
    poses = over_the_table(150, seed=6, tilt=20, yaw=90)
    q = np.array(
        [f.q for f in (K.inverse(p, K.START_RAD) for p in poses) if isinstance(f, K.Solved)]
    )
    assert len(q) > 140
    room = np.minimum(q - LOW, HIGH - q).min(axis=1)
    assert (room > 0.15).mean() > 0.95
    # joint 3 swings the elbow out of the arm's own plane, which a far or a close pose may need
    assert (np.abs(q[:, 2]) < 0.6).mean() > 0.9


def test_the_arm_keeps_away_from_its_limits_whichever_way_the_grasp_is_turned():
    """Of these answers 1 in 20 comes within 0.15 rad of a limit. With nothing pushing the joints
    back from one it is 1 in 8, joint 7 for the most part."""
    found = [K.inverse(p, K.START_RAD) for p in over_the_table(150, seed=6, tilt=30)]
    q = np.array([f.q for f in found if isinstance(f, K.Solved)])
    assert len(q) > 130
    room = np.minimum(q - LOW, HIGH - q).min(axis=1)
    assert (room < 0.15).mean() < 0.08


def test_with_joint_7_given_the_closed_form_has_every_posture():
    """What "out of reach" rests on: the joints a pose was made from are among the eight it gives,
    and all of the eight that close hold the pose."""
    rng = np.random.default_rng(12)
    for q in rng.uniform(LOW + 0.01, HIGH - 0.01, (200, 7)):
        there = K.forward(q)
        found, over = K._postures(G.matrix(there[3:]), there[:3], q[6:])
        off = np.abs(found[:, 0] - q).max(axis=1)
        same = int(np.argmin(off))
        assert off[same] < 1e-6 and over[same, 0] <= 0
        metres, radians = apart(frames(found[over[:, 0] <= 0, 0])[:, 7], frames(q)[7])
        assert metres.max() < 1e-6 and radians.max() < 1e-6


def test_the_answer_is_the_same_from_wherever_it_is_asked():
    rng = np.random.default_rng(7)
    for asked in over_the_table(40, seed=8, tilt=20, yaw=60):
        plain = K.inverse(asked, K.START_RAD)
        if isinstance(plain, K.Unreachable):
            continue
        near = plain.q + rng.uniform(-0.3, 0.3, 7)
        again = K.inverse(asked, near)
        assert isinstance(again, K.Solved)
        assert np.abs(again.q - plain.q).max() < 0.05


@pytest.mark.parametrize("wrong", [STILL[:6], np.full(7, np.nan), np.zeros((7, 1)), [math.inf] * 7])
def test_what_is_not_seven_finite_numbers_is_an_error_and_no_answer(wrong):
    good = pose(0.5, 0.0, 0.2)
    for ask in (
        lambda: K.forward(wrong),
        lambda: K.jacobian(wrong),
        lambda: K.link_points(wrong),
        lambda: K.inverse(wrong, K.START_RAD),
        lambda: K.inverse(good, wrong),
        lambda: K.follow([wrong], K.START_RAD),
        lambda: K.follow([good], wrong),
        lambda: K.reach_refusal(wrong, K.START_RAD),
    ):
        with pytest.raises(ValueError):
            ask()


def test_no_rotation_and_no_poses_are_errors_too():
    with pytest.raises(ValueError):
        K.inverse([0.5, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0], K.START_RAD)
    with pytest.raises(ValueError):
        K.follow(np.empty((0, 7)), K.START_RAD)


# ── follow ───────────────────────────────────────────────────────────────────────────────────

LINES = {
    "outwards": (pose(0.3, 0.0, 0.15), pose(0.7, 0.0, 0.15)),
    "across": (pose(0.5, -0.3, 0.2), pose(0.5, 0.3, 0.2)),
    "down": (pose(0.5, 0.1, 0.5), pose(0.5, 0.1, 0.02)),
    "slanting": (pose(0.35, -0.3, 0.4), pose(0.6, 0.15, 0.1)),
    "turning": (pose(0.45, -0.2, 0.3, yaw=-45), pose(0.5, 0.2, 0.15, yaw=45)),
    "tilting": (pose(0.4, 0.2, 0.3), pose(0.6, -0.1, 0.1, tilt=30, bearing=0)),
    "turning on the spot": (pose(0.5, 0.0, 0.2, yaw=-80), pose(0.5, 0.0, 0.2, yaw=80)),
    # on past half a turn, where the quaternion's sign changes over
    "turning past half a turn": (pose(0.4, 0.35, 0.2, yaw=160), pose(0.45, 0.35, 0.15, yaw=200)),
    # letting the elbow drift does not follow this one: it has to make for a posture of the end
    "reaching out and turning": (pose(0.45, -0.25, 0.05), pose(0.7, -0.35, 0.1, yaw=-60)),
}


@pytest.mark.parametrize("name", LINES)
def test_a_straight_move_is_followed_step_by_step(name):
    here, there = LINES[name]
    start = joints_at(here)
    poses = line(here, there)
    assert_follows(K.follow(poses, start), poses, start)


def test_random_straight_moves_are_followed():
    """Up to 0.6 m at 0.25 m/s, the fingers within 25 degrees of straight down."""
    ends = over_the_table(120, seed=9, tilt=25, yaw=60)
    asked = followed = 0
    for here, there in zip(ends[::2], ends[1::2], strict=True):
        if math.dist(here[:3], there[:3]) > 0.6:
            continue
        start = K.inverse(here, K.START_RAD)
        if isinstance(start, K.Unreachable) or isinstance(K.inverse(there, start.q), K.Unreachable):
            continue
        asked += 1
        poses = line(here, there)
        path = K.follow(poses, start.q)
        if not isinstance(path, K.Unreachable):
            followed += 1
            assert_follows(path, poses, start.q)
    assert asked > 30
    assert followed / asked > 0.9


def test_a_move_in_pieces_is_followed_like_one_in_one():
    """The transport sends at most two seconds at a time, each piece from the joints it sent
    last."""
    here, there = LINES["slanting"]
    poses, start = line(here, there), joints_at(here)
    at, pieces = start, []
    for first in range(0, len(poses), 7):
        piece = K.follow(poses[first : first + 7], at)
        assert not isinstance(piece, K.Unreachable)
        pieces.append(piece)
        at = piece[-1]
    path = np.concatenate(pieces)
    assert_follows(path, poses, start)
    assert path == pytest.approx(K.follow(poses, start), abs=1e-6)


def test_going_round_and_round_does_not_wind_the_arm_up():
    corners = [pose(0.4, -0.25, 0.3), pose(0.6, 0.0, 0.1), pose(0.4, 0.25, 0.3, yaw=60)]
    at = joints_at(corners[-1])
    ends = []
    for _ in range(4):
        for there in corners:
            poses = line(K.forward(at), there)
            path = K.follow(poses, at)
            assert_follows(path, poses, at)
            at = path[-1]
        ends.append(at)
    assert np.abs(ends[-1] - ends[0]).max() < 0.02
    room = np.minimum(np.array(ends) - LOW, HIGH - np.array(ends))
    assert room.min() > 0.3


def test_a_held_pose_holds_every_joint_still():
    q = np.array(
        [0.4, 0.3, -0.9, -2.0, 0.8, 1.9, 0.3]
    )  # an elbow far from where it would rather be
    path = K.follow(np.repeat(K.forward(q)[None], 30, axis=0), q)
    assert not isinstance(path, K.Unreachable)
    assert np.abs(path - q).max() < 1e-6


def test_a_short_move_does_not_throw_the_elbow_however_slowly_it_is_made():
    q = np.array([0.4, 0.3, -0.9, -2.0, 0.8, 1.9, 0.3])
    here = K.forward(q)
    there = here + 0.01 * np.eye(7)[1]
    poses = G.segment(here, there, 30)
    path = K.follow(poses, q)
    assert_follows(path, poses, q)
    assert np.abs(path[-1] - q).max() < 0.05


def test_a_move_too_fast_for_a_joint_says_how_much_longer_it_needs():
    here, there = LINES["across"]
    start, steps = joints_at(here), 5  # 0.6 m in a third of a second
    answer = K.follow(G.segment(here, there, steps), start)
    assert isinstance(answer, K.Unreachable)
    said = re.search(
        r"joint (\d) would have to turn at ([\d.]+) rad/s and its limit is ([\d.]+)", answer.why
    )
    assert said, answer.why
    joint, asked, limit = int(said[1]), float(said[2]), float(said[3])
    assert asked > limit
    assert limit == pytest.approx(K.SPEED_RAD_S[joint - 1], abs=0.05)
    assert answer.slower is not None and answer.slower > 1
    assert f"take {answer.slower:g} times as long" in answer.why
    poses = G.segment(here, there, math.ceil(answer.slower * steps))
    assert_follows(K.follow(poses, start), poses, start)


def test_a_line_through_a_place_out_of_reach_says_where_and_why():
    """Straight down close in front of the shoulder: both ends can be held, and the middle not."""
    here, there = pose(0.15, 0.0, 0.7), pose(0.15, 0.0, 0.05)
    start = joints_at(here)
    answer = K.follow(line(here, there), start)
    assert isinstance(answer, K.Unreachable) and answer.slower is None
    said = re.match(
        r"([\d.]+) m along the straight line the point is ([\d.]+) m too close to the arm's base",
        answer.why,
    )
    assert said, answer.why
    place = here + float(said[1]) / 0.65 * (there - here)
    assert isinstance(K.inverse(place, start), K.Unreachable)
    place[0] += float(said[2]) + 0.01
    assert isinstance(K.inverse(place, start), K.Solved)


WAYS_ROUND = {
    "times as long for the move": (
        pose(0.7, -0.25, 0.1, yaw=-30, tilt=20, bearing=180),
        pose(0.3, -0.05, 0.45, yaw=-90),
    ),
    "go there first with the fingers as they are, then turn": (
        pose(0.4, 0.0, 0.3, yaw=30, tilt=45, bearing=0),
        pose(0.55, 0.25, 0.4, yaw=-150, tilt=60, bearing=-45),
    ),
    "go first to where the arm started": (pose(0.15, -0.3, 0.3), pose(0.15, 0.3, 0.3)),
}
"""Moves the arm does not make in one straight line, by what is suggested. A wrist at its stop has
its own test below."""


@pytest.mark.parametrize("how", WAYS_ROUND)
def test_the_way_round_that_a_refused_move_names_gets_there(how):
    here, there = WAYS_ROUND[how]
    start = joints_at(here)
    here = K.forward(start)
    poses = line(here, there)
    answer = K.follow(poses, start)
    assert isinstance(answer, K.Unreachable)
    assert re.match(r"[\d.]+ m along the straight line ", answer.why)
    assert how in answer.why
    if answer.slower is not None:
        longer = G.segment(here, there, math.ceil(answer.slower * len(poses)))
        assert_follows(K.follow(longer, start), longer, start)
    elif "then turn" in how:
        assert_goes_by_way_of([here, np.concatenate((there[:3], here[3:])), there], start)
    else:
        assert_goes_by_way_of([here, K.forward(K.START_RAD), there], start)
    # the place itself is refused only where the arm could not bend from here into holding it
    assert K.reach_refusal(there, start) in (None, answer.why)


def test_a_way_round_that_does_not_get_there_is_not_named(monkeypatch):
    here, there = WAYS_ROUND["go first to where the arm started"]
    start = joints_at(here)
    monkeypatch.setattr(K, "_by_way_of", lambda poses, start: False)
    answer = K.follow(line(here, there), start)
    assert isinstance(answer, K.Unreachable)
    assert "and no way round it was found: ask for another angle of the grasp" in answer.why


def test_where_it_is_only_asked_whether_the_arm_goes_no_way_round_is_looked_for(monkeypatch):
    """`room` asks it of one grip after another, and that took half of its time."""
    looked = list[object]()
    for here, there in WAYS_ROUND.values():
        start = joints_at(here)
        poses = line(K.forward(start), there)
        told = K.follow(poses, start)
        with monkeypatch.context() as patched, K.only_asked():
            patched.setattr(K, "_by_way_of", lambda *way: looked.append(way))
            asked = K.follow(poses, start)
        assert isinstance(told, K.Unreachable) and isinstance(asked, K.Unreachable)
        assert asked.slower == told.slower and told.why.startswith(asked.why)
    assert not looked


def assert_goes_by_way_of(poses, start) -> None:
    for here, there in pairwise(poses):
        steps = line(here, there)
        path = K.follow(steps, start)
        assert_follows(path, steps, start)
        start = path[-1]


def test_following_costs_a_few_walks_along_the_chain_a_step(monkeypatch):
    """The speed of both, counted and not timed, since the time is the machine's: these 60 steps
    took 65 ms on a laptop."""
    walks = [0]
    plain = K._walk

    def counted(q):
        walks[0] += 1
        return plain(q)

    here, there = LINES["across"]
    start = joints_at(here)
    monkeypatch.setattr(K, "_walk", counted)
    poses = G.segment(here, there, 60)
    assert not isinstance(K.follow(poses, start), K.Unreachable)
    assert walks[0] <= 5 * len(poses)
    walks[0] = 0
    assert isinstance(K.inverse(there, K.START_RAD), K.Solved)
    assert walks[0] <= 15


# ── refusals ─────────────────────────────────────────────────────────────────────────────────


def take(asked: np.ndarray, right: str) -> np.ndarray:
    """The pose a pilot would ask for next who read `right`, the second half of a refusal, and
    understood each turn as one about the point between the open pads."""
    point, turn = G.point_ahead(asked, G.pad_forward(0.0)), asked[3:]
    fingers = G.matrix(turn)[:, 0]
    if shift := re.search(r"\(x ([+-][\d.]+), y ([+-][\d.]+)\)", right):
        point += (float(shift[1]), float(shift[2]), 0.0)
    elif lower := re.search(r"(lower|raise) it by ([\d.]+) m", right):
        point[2] += float(lower[2]) * (-1 if lower[1] == "lower" else 1)
    if "turn the grasp by 180 degrees" in right:
        turn = G.multiply(G.turned(fingers, math.pi), turn)
    if by := re.search(r"bring them (\d+) degrees nearer to straight down", right):
        turn = _nearer_to_down(turn, float(by[1]))
    if "with the fingers straight down" in right:
        turn = _nearer_to_down(turn, 180.0)
    return G.base_for_point(point, turn, G.pad_forward(0.0))


def _nearer_to_down(turn: np.ndarray, degrees: float) -> np.ndarray:
    fingers = G.matrix(turn)[:, 0]
    left = math.acos(np.clip(-fingers[2], -1.0, 1.0))
    if left < 1e-9:
        return turn
    return G.multiply(
        G.turned(np.cross((0.0, 0.0, 1.0), fingers), min(left, math.radians(degrees))), turn
    )


REFUSED = {
    "past the arm's reach": pose(0.95, 0.15, 0.2),
    "too close to the arm's base": pose(0.1, 0.05, 0.25),
    "too high for the arm": pose(0.3, 0.0, 1.05),
    "too low for the arm": pose(0.3, 0.0, -0.75),
    "cannot tilt the fingers that far": pose(0.7, 0.0, 0.1, tilt=50, bearing=180),
}


@pytest.mark.parametrize("wrong", REFUSED)
def test_a_refusal_names_what_is_wrong_and_what_it_suggests_works(wrong):
    asked = REFUSED[wrong]
    answer = K.inverse(asked, K.START_RAD)
    assert isinstance(answer, K.Unreachable) and answer.slower is None
    says, right = answer.why.split(": ")
    assert wrong in says
    assert isinstance(K.inverse(take(asked, right), K.START_RAD), K.Solved)
    # and the other two say it in the same words
    assert K.reach_refusal(asked, K.START_RAD) == answer.why
    path = K.follow(line(K.forward(K.START_RAD), asked), K.START_RAD)
    assert isinstance(path, K.Unreachable) and path.why == answer.why


def test_how_far_past_reach_is_said_to_the_centimetre():
    asked = REFUSED["past the arm's reach"]
    why = K.inverse(asked, K.START_RAD).why
    far, back = re.search(r"([\d.]+) m past .+ bring it ([\d.]+) m back", why).groups()
    assert far == back
    towards = -asked[:2] / np.linalg.norm(asked[:2])
    for metres, there in ((float(far) - 0.02, False), (float(far) + 0.01, True)):
        moved = asked.copy()
        moved[:2] += metres * towards
        assert isinstance(K.inverse(moved, K.START_RAD), K.Solved) is there


def test_tilting_outward_reaches_farther_as_the_refusal_says():
    asked = REFUSED["past the arm's reach"]
    asked = asked - [0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    why = K.inverse(asked, K.START_RAD).why
    degrees = float(re.search(r"or tilt the fingers (\d+) degrees outward", why)[1])
    bearing = math.degrees(math.atan2(asked[1], asked[0]))
    point = G.point_ahead(asked, G.pad_forward(0.0))
    leaning = G.base_for_point(point, tilted(0, degrees, bearing), G.pad_forward(0.0))
    assert isinstance(K.inverse(leaning, K.START_RAD), K.Solved)


def test_a_tilt_is_tried_about_the_point_between_the_pads():
    """The point a pilot names stays where it is while the fingers lean another way."""
    asked = pose(0.6, 0.1, 0.2, yaw=30, tilt=40, bearing=-60)
    point = G.point_ahead(asked, G.pad_forward(0.0))
    turns, places = K._tilted(G.matrix(asked[3:]), asked[:3], np.array([0.0, 1.0, 0.0]), [10, 35])
    for degrees, turn, place in zip((10, 35), turns, places, strict=True):
        there = np.concatenate((place, G.from_matrix(turn)))
        assert G.point_ahead(there, G.pad_forward(0.0)) == pytest.approx(point)
        assert G.angle_between(there[3:], asked[3:]) == pytest.approx(math.radians(degrees))


def test_taking_the_advice_works_wherever_a_random_pose_is_refused():
    refused = 0
    for asked in over_the_table(150, seed=10):
        answer = K.inverse(asked, K.START_RAD)
        if isinstance(answer, K.Unreachable):
            refused += 1
            right = answer.why.split(": ")[1]
            assert isinstance(K.inverse(take(asked, right), K.START_RAD), K.Solved), answer.why
    assert refused > 5


def test_a_wrist_at_its_stop_is_told_of_the_same_grasp_the_other_way_round():
    """Joint 7 near its limit, and a turn on the spot that would take it on past it."""
    q = np.array([*K.START_RAD[:6], 2.6])
    here = K.forward(q)
    there = np.concatenate((here[:3], G.multiply(here[3:], G.turned((1.0, 0.0, 0.0), 2.2))))
    answer = K.follow(line(here, there), q)
    assert isinstance(answer, K.Unreachable) and answer.slower is None
    assert re.match(r"\d+ degrees into the turn the wrist runs out of turn: ", answer.why)
    assert answer.why.endswith(K.TWIN)
    other = take(there, answer.why)
    assert G.angle_between(other[3:], there[3:]) == pytest.approx(math.pi, abs=1e-6)
    poses = line(here, other)
    assert_follows(K.follow(poses, q), poses, q)
    # the arm holds that pose only with its wrist wound the other way, so the way there counts
    assert isinstance(K.inverse(there, q), K.Solved)
    assert K.reach_refusal(there, q) == answer.why
    assert K.reach_refusal(other, q) is None


@pytest.mark.parametrize("asked", [pose(3.0, 0.0, 0.2), pose(500.0, 100.0, 200.0)])
def test_a_place_no_arm_this_long_gets_to_says_how_far_it_is(asked):
    """Millimetres sent for metres, for one."""
    answer = K.inverse(asked, K.START_RAD)
    assert isinstance(answer, K.Unreachable)
    said = re.fullmatch(
        r"the gripper would be ([\d.]+) m from the arm's shoulder, and the whole arm is 0.87 m "
        r"long: choose a point 0.3 to 0.6 m in front of the base with the fingers straight down",
        answer.why,
    )
    assert said, answer.why
    assert float(said[1]) == pytest.approx(math.dist(asked[:3], (0.0, 0.0, 0.333)), abs=0.006)


def test_the_place_it_sends_a_lost_pilot_to_can_be_held():
    for x in (0.3, 0.45, 0.6):
        for z in (0.0, 0.2, 0.4, 0.55):
            assert isinstance(K.inverse(pose(x, 0.0, z), K.START_RAD), K.Solved), (x, z)


def test_a_place_that_only_takes_longer_to_get_to_is_not_refused():
    """The arm folds over on this way down, which takes longer than the pace the line is asked at.
    Said of the place, "take 3 times as long" would come back whatever speed the pilot asked for."""
    start = joints_at(pose(0.45, 0.0, 0.3))
    there = pose(0.5, 0.0, 0.1, tilt=45, bearing=0)
    way = K.follow(line(K.forward(start), there), start)
    assert isinstance(way, K.Unreachable) and way.slower is not None
    assert K.reach_refusal(there, start) is None


def test_reach_refusal_is_silent_where_the_arm_can_go():
    for asked in over_the_table(30, seed=11, tilt=20, yaw=60):
        found = K.inverse(asked, K.START_RAD)
        why = K.reach_refusal(asked, K.START_RAD)
        assert (why is None) == isinstance(found, K.Solved), why


# ── what it is built to be ───────────────────────────────────────────────────────────────────


def test_the_limits_are_the_ones_robolab_writes_itself():
    """The module has Franka's. These are out of RoboLab at 364f1b88: the angles in
    `policies/ai_native/direct_api/client.py`, the speeds and the start in
    `robolab/robots/droid.py`."""
    reach = 2.8973
    lower = [-reach, -1.7628, -reach, -3.0718, -reach, -0.0175, -reach]
    upper = [reach, 1.7628, reach, -0.0698, reach, 3.7525, reach]
    start = [0.0, -1 / 5 * np.pi, 0.0, -4 / 5 * np.pi, 0.0, 3 / 5 * np.pi, 0.0]
    assert np.array_equal(LOW, lower) and np.array_equal(HIGH, upper)
    assert np.array_equal(K.SPEED_RAD_S, [2.175] * 4 + [2.61] * 3)
    assert np.allclose(K.START_RAD, start, rtol=0.0, atol=1e-12)


def test_the_tables_cannot_be_written_to_and_have_the_shapes_they_say():
    assert [name[-6:] for name in K.JOINTS] == [f"joint{n}" for n in range(1, 8)]
    assert K.LIMITS_RAD.shape == (7, 2)
    assert K.SPEED_RAD_S.shape == K.START_RAD.shape == (7,)
    for table in (K.LIMITS_RAD, K.SPEED_RAD_S, K.START_RAD):
        with pytest.raises(ValueError):
            table[0] = 0.0


def test_it_runs_beside_the_simulator():
    """The far end loads this file in the simulator's own Python 3.11, where there is numpy and no
    Roboglot."""
    source = Path(K.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source, feature_version=(3, 11))):
        if isinstance(node, ast.Import):
            tops = {name.name.split(".")[0] for name in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            tops = {str(node.module).split(".")[0]}
        else:
            assert not isinstance(node, ast.ImportFrom) or node.level == 1
            continue
        assert tops <= {*sys.stdlib_module_names, "numpy"}
