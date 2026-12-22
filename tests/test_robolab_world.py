"""The small tabletop world behind `robolab:mock`: what it does like a simulator, held to numbers.

The hand in these tests is flown by scripts that read where things stand from the world itself. The
tools a pilot has may not do either, and nothing here is shown to one: a script is how a test makes
sure that a good grasp holds, a bad one does not, and the table stops a hand. The pictures are held
to distance formulas written out here, which share nothing with the ones that draw them.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.support import HANG_S

PACKAGE = Path(__file__).resolve().parents[1] / "robolab" / "src" / "roboglot_robolab"

try:
    from roboglot_robolab.farend import geometry, kinematics, play, solids, tabletop
    from roboglot_robolab.farend import wirecodec as wire
    from roboglot_robolab.farend.play import STEP_S, World
    from roboglot_robolab.farend.render import Shape, picture
    from roboglot_robolab.farend.tabletop import TASKS, Body, Task, a_bar, a_cylinder, a_tray
    from roboglot_robolab.farend.world import DIED, RESULTS, Engine, Faults
except ModuleNotFoundError:
    # the simulator's Python, where Roboglot is not installed
    sys.path.insert(0, str(PACKAGE))
    from farend import (  # type: ignore[no-redef]
        geometry,
        kinematics,
        play,
        solids,
        tabletop,
    )
    from farend import wirecodec as wire  # type: ignore[no-redef]
    from farend.play import STEP_S, World  # type: ignore[no-redef]
    from farend.render import Shape, picture  # type: ignore[no-redef]
    from farend.tabletop import (  # type: ignore[no-redef]
        TASKS,
        Body,
        Task,
        a_bar,
        a_cylinder,
        a_tray,
    )
    from farend.world import DIED, RESULTS, Engine, Faults  # type: ignore[no-redef]

OPEN, CLOSED = 0.0, 1.0
BLUE = (0.2, 0.3, 0.8)


# ── a hand on a script ───────────────────────────────────────────────────────────────────────


def facing_down(yaw: float = 0.0) -> np.ndarray:
    """The hand pointing down, its pads parting along y turned by `yaw`."""
    return geometry.multiply(geometry.turned((0.0, 0.0, 1.0), yaw), geometry.DOWN)


def play_rows(world: World, rows: Sequence[Any], grip: float, settle: float) -> None:
    for row in [*rows, *[rows[-1]] * round(settle / STEP_S)]:
        world.step([*row, grip])


def straight(world: World, goal: np.ndarray, steps: int) -> np.ndarray:
    """The rows that take the hand straight to a pose, as the world's action space has them."""
    rows = geometry.segment(world.tool, goal, steps)
    if world.action_space == "joint":
        rows = kinematics.follow(rows, world.q)
        assert isinstance(rows, np.ndarray), rows.why
    return rows


def fly(
    world: World,
    point: Sequence[float],
    *,
    yaw: float = 0.0,
    grip: float = OPEN,
    seconds: float = 1.0,
) -> None:
    """Take the pads' midpoint straight to `point`, in either action space, and wait there."""
    ahead = geometry.pad_forward(world.closure)
    goal = geometry.base_for_point(np.asarray(point, dtype=float), facing_down(yaw), ahead)
    play_rows(world, straight(world, goal, round(seconds / STEP_S)), grip, 0.8)


def squeeze(world: World, grip: float) -> None:
    """Close or open where the hand is."""
    hold = world.q if world.action_space == "joint" else world.tool
    play_rows(world, [hold], grip, 0.8)


def carry(
    world: World, name: str, to: Sequence[float], *, yaw: float = 0.0, turned: float = 0.0
) -> None:
    """Grip a thing from above, and let it go with its middle at `to`, the hand then at `turned`."""
    at = world.things[name].at.copy()
    fly(world, [at[0], at[1], 0.20], yaw=yaw)
    fly(world, at, yaw=yaw)
    squeeze(world, CLOSED)
    fly(world, [at[0], at[1], 0.22], yaw=yaw, grip=CLOSED)
    fly(world, [to[0], to[1], 0.22], yaw=turned, grip=CLOSED)
    fly(world, to, yaw=turned, grip=CLOSED)
    squeeze(world, OPEN)


def yaw_of(body: Body) -> float:
    """How far a thing is turned, or half a turn from it, which is the same to two pads."""
    yaw = math.atan2(body.turn[1, 0], body.turn[0, 0])
    return (yaw + math.pi / 2) % math.pi - math.pi / 2


def placed(body: Body, x: float, y: float, yaw: float = 0.0) -> Body:
    """The body standing on the table there."""
    body.put(np.array([x, y, 0.0]), tabletop.about(np.array([0.0, 0.0, 1.0]), yaw))
    body.put(np.array([x, y, -body.low]))
    return body


def on_the_table(*things: Body, action_space: str = "joint") -> World:
    """A world with these things where their own `at` and `turn` say, and nothing else."""
    task = Task(
        "of a test", "Nothing.", 60.0, tuple(lambda t=t: t for t in things), lambda _: False
    )
    places = [(t.at.copy(), t.turn.copy()) for t in things]
    world = World(task, action_space=action_space)
    for thing, (at, turn) in zip(things, places, strict=True):
        thing.put(at, turn)
    return world


# ── what the pads hold, and what they do not ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("task", "space"), [*((name, "joint") for name in TASKS), ("one-in-the-tray", "abs_ik")]
)
def test_a_good_grasp_from_above_does_every_task(task: str, space: str) -> None:
    """And in both action spaces, on the same arm."""
    world = World(task, run=2, action_space=space)
    moves = {
        "one-in-the-tray": [("teal cylinder", "tray", 0.0)],
        "one-on-the-slab": [("violet cylinder", "orange slab", 0.0)],
        "one-in-the-ring": [("teal cylinder", "white ring", 0.0)],
        "two-in-the-tray": [("orange bar", "tray", 0.045), ("violet cylinder", "tray", -0.045)],
    }[task]
    for name, goal, aside in moves:
        assert not world.success
        thing, onto = world.things[name], world.things[goal]
        to = onto.at + onto.turn[:, 1] * aside
        to[2] = onto.high + thing.at[2] + 0.004
        long = name == "orange bar"
        carry(
            world,
            name,
            to,
            yaw=yaw_of(thing) if long else 0.0,
            turned=yaw_of(onto) if long else 0.0,
        )
    assert world.success and world.over and world.held == ()
    assert kinematics.forward(world.q) == pytest.approx(world.tool, abs=1e-4)


def test_what_is_held_reads_as_its_width_and_moves_with_the_hand() -> None:
    world = on_the_table(placed(a_bar("bar", BLUE, (0.05, 0.04, 0.05)), 0.45, 0.0))
    fly(world, [0.45, 0.0, 0.03])
    squeeze(world, CLOSED)
    assert world.held == ("bar",)
    assert geometry.pad_gap(world.closure) == pytest.approx(0.04, abs=5e-4)
    fly(world, [0.50, 0.10, 0.20], grip=CLOSED)
    assert world.things["bar"].at == pytest.approx([0.50, 0.10, 0.20], abs=0.012)


def test_a_grasp_far_out_of_line_closes_on_nothing_and_leaves_the_thing_on_the_table() -> None:
    world = on_the_table(placed(a_bar("bar", BLUE, (0.04, 0.04, 0.05)), 0.45, 0.0, math.pi / 5))
    fly(world, [0.45, 0.0, 0.03])
    squeeze(world, CLOSED)
    assert world.held == ()
    assert world.closure == pytest.approx(1.0)
    fly(world, [0.45, 0.0, 0.20], grip=CLOSED)
    assert world.things["bar"].low == pytest.approx(0.0, abs=1e-6)


def test_a_thing_off_the_middle_is_pushed_into_it_along_the_pads_way_and_out_across_it() -> None:
    along = on_the_table(placed(a_cylinder("peg", BLUE, 0.02, 0.05), 0.45, 0.015))
    fly(along, [0.45, 0.0, 0.03])
    squeeze(along, CLOSED)
    assert along.held == ("peg",)
    assert along.things["peg"].at[1] == pytest.approx(along.tool[1], abs=1e-3)
    across = on_the_table(placed(a_cylinder("peg", BLUE, 0.02, 0.05), 0.45 + 0.026, 0.0))
    fly(across, [0.45, 0.0, 0.03])
    squeeze(across, CLOSED)
    assert across.held == () and across.closure == pytest.approx(1.0)
    assert across.things["peg"].at[0] > 0.45 + 0.028


def test_fingers_that_come_down_on_a_thing_they_are_too_narrow_for_stop_on_it() -> None:
    world = on_the_table(placed(a_bar("bar", BLUE, (0.034, 0.118, 0.036)), 0.45, 0.0))
    fly(world, [0.45, 0.0, 0.012])
    tips = world.tool[2] - geometry.pad_forward(0.0) - play.PAD_TIP_M
    assert tips == pytest.approx(0.036, abs=5e-4)
    squeeze(world, CLOSED)
    assert world.held == ()


# ── what stops the hand, and what it moves ───────────────────────────────────────────────────


@pytest.mark.parametrize("space", wire.ACTION_SPACES)
def test_the_table_stops_the_fingers_and_the_reading_is_short(space: str) -> None:
    world = on_the_table(action_space=space)
    fly(world, [0.5, 0.1, 0.10])
    fly(world, [0.5, 0.1, -0.05])
    tips = world.tool[2] - geometry.pad_forward(0.0) - play.PAD_TIP_M
    assert tips == pytest.approx(0.0, abs=5e-4)
    assert kinematics.forward(world.q) == pytest.approx(world.tool, abs=1e-4)
    fly(world, [0.5, 0.1, 0.10])
    assert world.tool[2] == pytest.approx(0.10 + geometry.pad_forward(0.0), abs=2e-3)


def test_a_pose_the_arm_cannot_have_leaves_it_short_and_the_next_one_is_reached() -> None:
    world = on_the_table(action_space="abs_ik")
    play_rows(world, [[1.5, 0.0, 0.3, *facing_down()]], OPEN, 5.0)
    assert 0.6 < world.tool[0] < 0.95
    assert kinematics.forward(world.q) == pytest.approx(world.tool, abs=1e-4)
    fly(world, [0.5, 0.0, 0.2])
    assert world.tool[:3] == pytest.approx([0.5, 0.0, 0.2 + geometry.pad_forward(0.0)], abs=2e-3)


def test_a_turn_the_wrist_has_not_got_does_not_keep_the_hand_from_the_place() -> None:
    world = on_the_table(action_space="abs_ik")
    fly(world, [0.5, 0.0, 0.2], yaw=math.radians(-150), seconds=3.0)
    fly(world, [0.5, 0.0, 0.3], yaw=math.radians(-270), seconds=3.0)
    assert world.q[6] == pytest.approx(kinematics.LIMITS_RAD[6, 1], abs=1e-6)
    assert geometry.angle_between(world.tool[3:], facing_down(math.radians(-270))) > 0.5
    assert world.tool[:3] == pytest.approx([0.5, 0.0, 0.3 + geometry.pad_forward(0.0)], abs=2e-3)


def test_the_arm_goes_on_from_how_it_is_folded_and_no_joint_is_faster_than_it_can_be() -> None:
    """With the wrist turned nearly as far as it goes, where the best posture for a pose is far from
    the one the arm is in."""
    world = on_the_table(action_space="abs_ik")
    turned = geometry.multiply(geometry.turned((0.0, 0.0, 1.0), math.radians(150)), geometry.DOWN)
    before = world.q
    for z in (0.35, 0.45, 0.30):
        goal = geometry.base_for_point(np.array([0.4, -0.08, z - 0.13]), turned, 0.13)
        for pose in geometry.segment(world.tool, goal, 45):
            world.step([*pose, OPEN])
            assert (np.abs(world.q - before) < kinematics.SPEED_RAD_S * STEP_S + 1e-9).all()
            before = world.q
        play_rows(world, [goal], OPEN, 0.8)
        assert world.tool[:3] == pytest.approx([0.4, -0.08, z], abs=2e-3)
        assert geometry.angle_between(world.tool[3:], turned) < 0.02


def test_what_a_closed_hand_meets_slides_ahead_of_it_and_pushes_the_next_thing() -> None:
    first = placed(a_bar("first", BLUE, (0.05, 0.05, 0.05)), 0.45, 0.00)
    second = placed(a_bar("second", BLUE, (0.05, 0.05, 0.05)), 0.45, 0.10)
    world = on_the_table(first, second)
    fly(world, [0.45, -0.12, 0.03], grip=CLOSED)
    fly(world, [0.45, 0.02, 0.03], grip=CLOSED)
    finger = 0.02 + geometry.pad_gap(1.0) / 2 + play.FINGER_M
    assert first.at[:2] == pytest.approx([0.45, finger + 0.025], abs=2e-3)
    assert second.at[:2] == pytest.approx([0.45, finger + 0.075], abs=2e-3)
    assert first.on == second.on == {"table"}


def test_a_leaning_hand_can_let_go_of_what_then_stands_straight_and_get_away() -> None:
    """What it held is put flat as it is let go, and turns into the pads by that."""
    peg = placed(a_cylinder("peg", BLUE, 0.02, 0.05), 0.45, 0.0)
    world = on_the_table(peg)
    leaning = geometry.multiply(geometry.turned((1.0, 0.0, 0.0), 0.2), facing_down())

    def go(z: float, grip: float) -> None:
        ahead = geometry.pad_forward(world.closure)
        goal = geometry.base_for_point(np.array([0.45, 0.0, z]), leaning, ahead)
        play_rows(world, straight(world, goal, 12), grip, 0.8)

    for z, grip in ((0.15, OPEN), (0.03, OPEN), (0.03, CLOSED)):
        go(z, grip)
    assert world.held == ("peg",)
    go(0.03, OPEN)
    assert world.closure == 0.0 and peg.on == {"table"}
    go(0.20, OPEN)
    assert geometry.point_ahead(world.tool, 0.13)[2] == pytest.approx(0.20, abs=5e-3)


def test_what_is_let_go_over_an_edge_tips_off_and_comes_to_rest_below() -> None:
    slab = placed(a_bar("slab", BLUE, (0.10, 0.10, 0.03)), 0.5, 0.0)
    peg = placed(a_cylinder("peg", BLUE, 0.02, 0.05), 0.4, 0.25)
    world = on_the_table(slab, peg)
    carry(world, "peg", [0.5, 0.062, 0.06])
    assert peg.on == {"table"}
    assert peg.at[1] > 0.05 and peg.low == pytest.approx(0.0, abs=1e-6)


def test_a_thing_is_in_its_place_only_once_it_is_let_go() -> None:
    """A ring held around the thing that is to stand in it is not yet on the table for good."""
    world = World("one-in-the-ring")
    peg, ring = world.things["teal cylinder"], world.things["white ring"]
    peg.put(np.array([0.45, 0.0, peg.at[2]]))
    ring.put(np.array([0.45, 0.25, ring.at[2]]))
    world.things["orange slab"].put(np.array([0.60, -0.25, 0.013]))
    # the ring leaves the open pads half a millimetre a side, so the last of the way is slow
    for z in (0.20, 0.06, 0.02):
        fly(world, [0.45, 0.25, z])
    squeeze(world, CLOSED)
    assert world.held == ("white ring",)
    fly(world, [0.45, 0.25, 0.20], grip=CLOSED)
    fly(world, [0.45, 0.0, 0.20], grip=CLOSED)
    fly(world, [0.45, 0.0, 0.022], grip=CLOSED)
    assert tabletop.stands_in(peg, ring) and not world.success
    squeeze(world, OPEN)
    assert world.success


def test_nothing_falls_through_what_it_is_let_go_over() -> None:
    tray = placed(a_tray("tray", BLUE, (0.24, 0.18, 0.036), wall=0.008, base=0.006), 0.5, 0.0)
    peg = placed(a_cylinder("peg", BLUE, 0.02, 0.05), 0.4, 0.25)
    world = on_the_table(tray, peg)
    carry(world, "peg", [0.5, 0.0, 0.12])
    assert peg.on == {"tray"}
    assert peg.low == pytest.approx(0.006, abs=1e-6)


def deepest(world: World) -> float:
    """How deep the deepest of a world's solids is in another one, or in the table."""
    solid = {name: body.placed for name, body in world.things.items()}
    solid["hand"] = world.hand()
    deep = max(-min(p.low for p in parts) for parts in solid.values())
    names = list(solid)
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            for a in solid[name]:
                for b in solid[other]:
                    met = solids.overlap(a, b)
                    deep = max(deep, met.depth if met else 0.0)
    return deep


@pytest.mark.parametrize("space", wire.ACTION_SPACES)
def test_a_hand_that_goes_anywhere_low_leaves_nothing_inside_anything(space: str) -> None:
    world = World("two-in-the-tray", seed=5, action_space=space)
    draw = np.random.default_rng(5)
    for _ in range(9):
        thing = list(world.things.values())[draw.integers(len(world.things))]
        point = thing.at + draw.normal(0.0, 0.03, 3)
        point[2] = draw.choice([0.0, 0.02, 0.05])
        rotation = facing_down(draw.uniform(-math.pi / 2, math.pi / 2))
        goal = geometry.base_for_point(point, rotation, geometry.pad_forward(world.closure))
        grip = float(draw.integers(2))
        for row in straight(world, goal, 20):
            world.step([*row, grip])
            assert deepest(world) < 1e-3


# ── the layouts and the clock ────────────────────────────────────────────────────────────────


def places(world: World) -> np.ndarray:
    return np.array([[*thing.at, *thing.turn[:, 0]] for thing in world.things.values()])


def test_run_k_is_the_same_layout_every_time_and_another_one_than_the_next() -> None:
    for name in TASKS:
        first, again, other = (places(World(name, seed=3, run=r)) for r in (4, 4, 5))
        assert np.array_equal(first, again)
        assert np.abs(first - other)[:, :2].min() > 0
        assert not np.array_equal(first, places(World(name, seed=4, run=4)))


def test_pose_noise_moves_a_layout_by_no_more_than_it_says_and_the_same_way_every_time() -> None:
    plain, near = places(World("one-in-the-tray")), places(World("one-in-the-tray", noise=[0.0]))
    assert np.array_equal(plain, near)
    noisy = [places(World("one-in-the-tray", noise=[0.02, 10.0])) for _ in range(2)]
    assert np.array_equal(*noisy)
    assert 0 < np.abs(noisy[0] - plain)[0, :2].max() <= 0.02


def test_an_episode_that_is_not_done_ends_at_its_time_limit() -> None:
    world = World("one-in-the-tray", time_limit_s=0.5)
    hold = [*world.q, OPEN]
    for step in range(1, 9):
        assert not world.over
        assert world.step(hold).steps == step
    assert world.over and not world.success
    assert world.step(hold).steps == 8


# ── the pictures ─────────────────────────────────────────────────────────────────────────────


def gap(shape: Shape, points: np.ndarray) -> np.ndarray:
    """How far each point is from the outside of a shape, negative inside it."""
    p = (points - shape.at) @ shape.turn
    if shape.kind == "ball":
        return np.linalg.norm(p, axis=1) - shape.size[0]
    if shape.kind == "box":
        out = np.abs(p) - shape.size
    else:
        radius = np.hypot(p[:, 0], p[:, 1])
        if shape.kind == "ring":
            inner, outer = shape.size[:2]
            sideways = np.abs(radius - (inner + outer) / 2) - (outer - inner) / 2
        else:
            sideways = radius - shape.size[0]
        out = np.column_stack((sideways, np.abs(p[:, 2]) - shape.size[-1]))
    return np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(axis=1), 0)


def walked(shapes: Sequence[Shape], start: np.ndarray, ways: np.ndarray) -> np.ndarray:
    """How far each ray goes from `start` before it meets something, found by walking it: every
    step is as long as the nearest surface is away, so none is stepped over."""
    far = np.zeros(len(ways))
    going = np.arange(len(ways))
    for _ in range(3000):
        points = start + far[going, None] * ways[going]
        step = np.min([gap(shape, points) for shape in shapes], axis=0)
        far[going] += step
        going = going[step > 1e-6]
        if not len(going):
            break
    return far


def test_depth_through_the_geometry_is_the_surface_from_both_cameras_wherever_the_hand_is() -> None:
    world = World("one-in-the-ring")
    draw = np.random.default_rng(1)
    peg = world.things["teal cylinder"].at
    leaning = geometry.multiply(geometry.turned((0.3, 1.0, 0.2), 0.35), facing_down(0.6))
    cameras = list(world.look())
    for rotation, point in ((leaning, [0.45, 0.0, 0.25]), (facing_down(), [*peg[:2], 0.07])):
        goal = geometry.base_for_point(np.array(point), rotation, 0.13)
        play_rows(world, straight(world, goal, 15), OPEN, 0.8)
        cameras += world.look(["wrist_cam"])
        seen = cameras[-1]
        assert seen.pose == pytest.approx(geometry.pose_matrix(world.tool) @ play.WRIST_POSE)
        u, v = draw.integers(0, seen.rgb.shape[1], 250), draw.integers(0, seen.rgb.shape[0], 250)
        look_again(world, seen, u, v)
    assert {c.name for c in cameras} == {"over_shoulder_left_camera", "wrist_cam"}
    left = world.look(["over_shoulder_left_camera"])[0]
    look_again(world, left, draw.integers(300, 1280, 250), draw.integers(100, 720, 250))


def look_again(world: World, camera: Any, u: np.ndarray, v: np.ndarray) -> None:
    """Hold what a camera's picture says at some pixels to a walk along their rays."""
    depth = camera.depth[v, u].astype(float)
    points = np.array([geometry.point_at(camera, *p) for p in zip(u, v, depth, strict=True)])
    ways = points - camera.pose[:3, 3]
    lengths = np.linalg.norm(ways, axis=1)
    near = lengths < 3.0
    assert near.sum() > 150
    far = walked(world.shapes(), camera.pose[:3, 3], ways[near] / lengths[near, None])
    assert np.abs(far - lengths[near]).max() < 1e-4


def test_a_ray_that_meets_nothing_is_infinitely_deep_and_one_that_does_is_exact() -> None:
    ball = Shape("ball", (0.1,), np.eye(3), np.array([0.0, 0.0, 1.0]), BLUE)
    k = np.array([[100.0, 0.0, 32.5], [0.0, 100.0, 24.5], [0.0, 0.0, 1.0]])
    rgb, depth = picture([ball], np.eye(4), k, 65, 49)
    assert rgb.shape == (49, 65, 3) and rgb.dtype == np.uint8 and depth.dtype == np.float32
    assert depth[24, 32] == pytest.approx(0.9, abs=1e-6)
    assert np.isinf(depth[0, 0]) and np.isinf(depth[24, 43]) and np.isfinite(depth[24, 42])


@pytest.mark.parametrize("closure", [0.0, 0.5, 1.0])
def test_the_wrist_camera_sees_both_pads_and_what_is_between_them(closure: float) -> None:
    world = on_the_table()
    world.closure = closure
    (seen,) = world.look(["wrist_cam"])
    ahead, half = geometry.pad_forward(closure), geometry.pad_gap(closure) / 2

    def at(x: float, y: float, z: float) -> tuple[float, float]:
        """How bright the hand's own point is in the picture, and how far behind it the picture
        looks there."""
        point = geometry.pose_matrix(world.tool) @ (x, y, z, 1.0)
        u, v, depth = geometry.pixel_of(seen, point[:3])
        pixel = round(v), round(u)
        return float(seen.rgb[pixel].mean()), float(seen.depth[pixel]) - depth

    palm, behind_it = at(0.080, 0.0, -0.017)
    assert abs(behind_it) < 2e-3
    for side in (-1, 1):
        pad, behind_it = at(ahead, side * (half + play.PAD_THICK_M / 2), -0.011)
        assert abs(behind_it) < 2e-3
        assert pad > 2 * palm
    if closure < 1:
        assert at(ahead, 0.0, 0.0)[1] > 0.02


# ── the engine, with a script in the far end's place ─────────────────────────────────────────


class Seat:
    """The far end as the engine sees it. It hands over these acts, and then says that the pilot
    has ended the episode."""

    def __init__(self, *acts: np.ndarray) -> None:
        self.acts = list(acts)
        self.traces: list[Any] = []
        self.counted: list[int] = []
        self.last: Any = None

    def begin(self, instruction: str, time_limit_s: float, *, run: int) -> int:
        return 1

    def next_targets(self, state: Any, look: Any, trace: Any = None) -> np.ndarray | None:
        self.traces.append(trace)
        return self.acts.pop(0) if self.acts else None

    def stepped(self, state: Any) -> None:
        self.counted.append(state.steps)

    def over(self, state: Any = None, trace: Any = None) -> None:
        self.last = (state, trace)

    def status(self) -> Any:
        return SimpleNamespace(ended_by_pilot=True)

    def close(self) -> None:
        self.acts.clear()


def still(world: World, steps: int) -> np.ndarray:
    return np.tile([*world.q, OPEN], (steps, 1))


def test_an_episode_its_pilot_ended_is_held_to_the_time_limit_and_no_picture_is_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World("one-in-the-tray", time_limit_s=30.0)
    monkeypatch.setattr(world, "look", lambda names=None: pytest.fail("a picture was taken"))
    seat = Seat(still(world, 4))
    row = Engine(seat, faults=Faults()).fly(world, 6)
    assert row is not None and seat.last[0].steps == 450
    assert seat.counted == list(range(1, 451)), "a watcher sees it at work, in the hold too"
    assert row["episode"] == 6 and row["episode_step"] == 450 and row["duration"] == 30.0
    assert row["success"] is False and row["score"] == 0.0
    assert world.tool == pytest.approx(kinematics.forward(kinematics.START_RAD), abs=1e-6)


def test_the_nan_fault_reads_no_numbers_from_its_step_on() -> None:
    world = World("one-in-the-tray", time_limit_s=1.0)
    seat = Seat(still(world, 5))
    Engine(seat, faults=Faults.of(["nan-at=3"])).fly(world, 0)
    trace = seat.traces[1]
    assert trace[:, 1].tolist() == [1, 2, 3, 4, 5]
    assert np.isfinite(trace[:2]).all() and np.isnan(trace[2:, 2:]).all()


def test_an_act_lasts_as_long_as_the_flags_say() -> None:
    for realtime, faults, at_least in (
        (False, ["slow-act=0.3"], 0.3),
        (True, [], 6 * STEP_S),
        (True, ["slow-act=0.2"], 0.2 + 6 * STEP_S),
    ):
        world = World("one-in-the-tray", time_limit_s=0.5)
        engine = Engine(Seat(still(world, 6)), faults=Faults.of(faults), realtime=realtime)
        began = time.monotonic()
        engine.fly(world, 0)
        assert time.monotonic() - began >= at_least - 0.02


def test_an_unknown_fault_is_refused_in_words() -> None:
    for said in ("tired", "nan-at=soon", "die-at=-1", "slow-act=inf"):
        with pytest.raises(ValueError, match=r"is no fault: nan-at=STEP"):
            Faults.of([said])


# ── the program ──────────────────────────────────────────────────────────────────────────────


class Child:
    """The world as a process of its own, and the wire to it."""

    def __init__(self, *flags: str) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-m", "farend.world", *flags],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(PACKAGE)},
        )
        self.asked = 0
        self.first: dict[str, Any] = {}
        self.sock: socket.socket | None = None

    def connect(self) -> dict[str, Any]:
        """Take the pilot's seat, and the status of the first episode that runs."""
        assert self.process.stdout is not None
        self.first = json.loads(self.process.stdout.readline())
        self.sock = socket.create_connection(("127.0.0.1", self.first["port"]), timeout=HANG_S)
        hello = {"wire": wire.WIRE, "role": "pilot", "who": "a test"}
        status = self.ask("hello", hello).header["status"]
        while status["phase"] != "running":
            status = self.ask("status").header
        return status

    def ask(self, kind: str, header: Any = None, arrays: Any = None) -> Any:
        assert self.sock is not None
        self.asked += 1
        self.sock.sendall(wire.encode(kind, self.asked, header, arrays))
        answer = wire.receive(self.sock)
        assert answer is None or answer.id == self.asked
        return answer

    def close(self) -> int:
        """Go away as a parent that dies does, and wait for it to go too."""
        if self.sock is not None:
            self.sock.close()
        assert self.process.stdin is not None and self.process.stdout is not None
        with contextlib.suppress(OSError):
            self.process.stdin.close()
        try:
            return self.process.wait(HANG_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(HANG_S)
            raise
        finally:
            self.process.stdout.close()


@pytest.fixture
def children() -> Iterator[list[Child]]:
    made: list[Child] = []
    yield made
    for child in made:
        child.close()


def rows_in(folder: Path) -> list[dict[str, Any]]:
    lines = (folder / RESULTS).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.endswith("}")]


def test_an_episode_over_the_wire_ends_in_a_row_and_a_restart_goes_on_with_the_next_run(
    tmp_path: Path, children: list[Child]
) -> None:
    ready = tmp_path / "ready.json"
    flags = ("--task", "one-in-the-tray", "--output-dir", str(tmp_path))
    child = Child(*flags, "--ready-file", str(ready))
    children.append(child)
    status = child.connect()
    assert json.loads(ready.read_text(encoding="utf-8")) == child.first
    assert child.first["pid"] > 0 and status["run"] == 0
    truth = World("one-in-the-tray")
    at, to = truth.things["teal cylinder"].at, truth.things["tray"].at
    tool, q, closure = truth.tool, truth.q, 0.0
    answers = []
    for x, y, z, grip, steps in (
        (at[0], at[1], 0.16, OPEN, 40),
        (at[0], at[1], 0.03, OPEN, 40),
        (at[0], at[1], 0.03, CLOSED, 12),
        (at[0], at[1], 0.20, CLOSED, 30),
        (to[0], to[1], 0.20, CLOSED, 40),
        (to[0], to[1], 0.05, CLOSED, 40),
        (to[0], to[1], 0.05, OPEN, 12),
    ):
        ahead = geometry.pad_forward(closure)
        goal = geometry.base_for_point(np.array([x, y, z]), geometry.DOWN, ahead)
        rows = kinematics.follow(geometry.segment(tool, goal, steps), q)
        assert isinstance(rows, np.ndarray), rows.why
        targets = np.column_stack((rows, np.full(steps, grip)))
        answers.append(child.ask("act", {"episode": status["episode"]}, {"targets": targets}))
        tool, q, closure = goal, rows[-1], float(answers[-1].arrays["state"][-1])
    assert [a.kind for a in answers] == ["played"] * 7
    assert [a.header["over"] for a in answers] == [False] * 6 + [True]
    assert all("success" not in json.dumps(a.header) for a in answers)
    assert child.process.wait(HANG_S) == 0
    (row,) = rows_in(tmp_path)
    assert row["success"] is True
    assert row["env_name"] == "one-in-the-tray" and row["episode"] == 0
    # the step that ended the episode is counted in the row, and its reading reached nobody
    assert answers[-1].arrays["trace"].shape == (answers[-1].header["played"], wire.STATE_WIDTH)
    assert row["episode_step"] == 202 + answers[-1].header["played"] + 1

    with open(tmp_path / RESULTS, "a", encoding="utf-8") as f:
        f.write('{"env_name": "one-in-the-tray", "episode": 1, "succ')  # a crash in mid write
    again = Child(*flags, "--num-runs", "2", "--time-limit", "1")
    children.append(again)
    status = again.connect()
    assert status["run"] == 1
    assert again.ask("end", {"episode": status["episode"], "why": "enough"}).kind == "ended"
    assert again.process.wait(HANG_S) == 0
    assert [(r["episode"], r["success"], r["episode_step"] == 15) for r in rows_in(tmp_path)] == [
        (0, True, False),
        (1, False, True),
    ]


def test_the_die_fault_ends_the_process_in_mid_act_and_leaves_no_row(
    tmp_path: Path, children: list[Child]
) -> None:
    child = Child("--output-dir", str(tmp_path), "--fault", "die-at=3")
    children.append(child)
    episode = child.connect()["episode"]
    targets = still(World("one-in-the-tray"), 5)
    with contextlib.suppress(OSError, wire.WireError):
        assert child.ask("act", {"episode": episode}, {"targets": targets}) is None
    assert child.process.wait(HANG_S) == DIED
    assert not (tmp_path / RESULTS).exists()


def test_a_parent_that_goes_leaves_nothing_behind(tmp_path: Path) -> None:
    child = Child("--output-dir", str(tmp_path))
    try:
        child.connect()
    finally:
        code = child.close()
    assert code == 0
    assert not (tmp_path / RESULTS).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal to send but one")
def test_a_signal_ends_it_cleanly_with_an_episode_running(children: list[Child]) -> None:
    for way in (signal.SIGTERM, signal.SIGINT):
        child = Child()
        children.append(child)
        child.connect()
        child.process.send_signal(way)
        assert child.process.wait(HANG_S) == 0
