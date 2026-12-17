"""The dry run. Its parts that run no program are tested on every system: CaaP's placements and
draws, CaaP's own detections, the follower's servo and its count of cut sends, the clock, the
attach rule, the carry, the fall and the judge, and whole episodes through Roboglot's real backend
with runners of this file's own. CaaP's seed program, played by the program runner on the four
placements ADR-0082 names, runs where the sandbox's host starts a program, and skips elsewhere
with the host's refusal as the reason.

`tests/golden/caap_dry_run_detections.json` is what CaaP's own simulator detected on the seed
program's four placements and on placement 113 of nemotron-default-reasoning's program, written
by `scripts/caap_dry_run_detections.py` on CaaP's own interpreter from episodes whose records
are CaaP's committed ones. The world is held to it twice: with the cube where MuJoCo had it at
each call, to float rounding, and with the cube where the world rests it, to what MuJoCo's
contact moved it by.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from roboglot_caap.runner.policy_host import PolicyHost
from roboglot_caap.so101.dryrun import (
    Item,
    ProgramOutcome,
    Scene,
    Settings,
    World,
    WorldClock,
    cube_scene,
    dry_run,
    judge_cube,
    program_hash,
    run_episode,
)
from roboglot_caap.so101.dryrun import episode as episode_module
from roboglot_caap.so101.dryrun.episode import ANSWER_LIMIT_S, episode_outcome
from roboglot_caap.so101.dryrun.follower import (
    Servo,
    SimulatedFollower,
    chain_stops,
    follower_config,
    travel_for,
)
from roboglot_caap.so101.dryrun.world import Body, comes_down, wrap90
from roboglot_caap.so101.senses import Reading, Senses
from roboglot_caap.so101.skills import DEFAULT_POSES, load_config
from roboglot_caap.so101.types import JOINTS, Detection
from roboglot_lerobot.arms import ARMS, ROBOT_TYPE
from roboglot_lerobot.policy.runner import Chunk, Features, Observation
from roboglot_lerobot.real import LeRobotReal, joint_ranges

REPO = Path(__file__).resolve().parents[1]
HELD_OUT = REPO / "caap" / "results" / "simulation" / "held-out"
CAPTURE: dict[str, Any] = json.loads(
    (REPO / "tests" / "golden" / "caap_dry_run_detections.json").read_text(encoding="utf-8")
)
RUNS: list[dict[str, Any]] = CAPTURE["runs"]
RUN_IDS = [f"{Path(run['program']).stem}-{run['placement']}" for run in RUNS]

HOME = dict(zip(JOINTS, DEFAULT_POSES["home"], strict=True))
BOWL_POSE = DEFAULT_POSES["bowl"]

SUNK_M = 1.078e-4
"""How far MuJoCo's contact had sunk CaaP's cube into the table at every call the capture saw. The
world rests its cube on the table, that much higher, and its camera, 22 to 24 cm from the cube,
sees it at most 0.053 px from where CaaP's saw its own and finds it at most 0.028 mm from where
CaaP's found it. MuJoCo had turned the cube by at most 0.00003 degrees as well."""


def _world(scene: Scene | None = None, *, max_step_deg: float = 60.0) -> World:
    scene = scene if scene is not None else cube_scene(100)
    follower = SimulatedFollower(
        follower_config(max_step_deg), start=dict(zip(JOINTS, scene.start, strict=True))
    )
    return World(scene, follower)


def _rotation(quat: Sequence[float]) -> np.ndarray:
    """A quaternion as a rotation, as MuJoCo's `mju_quat2Mat` makes one."""
    w, x, y, z = quat
    q00, q01, q02, q03 = w * w, w * x, w * y, w * z
    q11, q12, q13 = x * x, x * y, x * z
    q22, q23, q33 = y * y, y * z, z * z
    return np.array(
        [
            [q00 + q11 - q22 - q33, 2 * (q12 - q03), 2 * (q13 + q02)],
            [2 * (q12 + q03), q00 - q11 + q22 - q33, 2 * (q23 - q01)],
            [2 * (q13 - q02), 2 * (q23 + q01), q00 - q11 - q22 + q33],
        ]
    )


def _replay(run: dict[str, Any], *, where_mujoco_had_it: bool) -> Iterator[tuple[dict, Detection]]:
    """Each of a run's calls in the world built from its placement: the arm away from the look
    pose and back at the reading CaaP's arm read at the call, one step each, so each call follows
    one fresh arrival as each did in CaaP's episode, then the detection."""
    world = _world(cube_scene(run["seed"]))
    body = world.bodies[0]
    for arrived, call in enumerate(run["detections"], start=1):
        assert call["arrivals"] == arrived, "CaaP's arm came to the look pose twice between calls"
        world.follower.place(HOME)
        world.step()
        world.follower.place(dict(zip(JOINTS, call["reading"], strict=True)))
        world.step()
        assert world.jitter.tolist() == call["jitter"], "the look jitter is not CaaP's draw"
        if where_mujoco_had_it:
            body.pos = np.array(call["cube"]["xyz"])
            body.rot = _rotation(call["cube"]["quat"])
        found = world.detect_cube()
        assert found is not None
        yield call, found


# ── CaaP's placements and draws ─────────────────────────────────────────────────────────────


def test_every_held_out_placement_is_drawn_where_caap_drew_it() -> None:
    """Seeds draw the cube where CaaP's simulator put it, for every record CaaP kept: its
    placement's name and the cube's start, bit for bit."""
    rows = []
    for path in sorted(HELD_OUT.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) >= 400, "the held-out records are not where they were"
    config = load_config()
    scenes = {seed: cube_scene(seed, config) for seed in {row["seed"] for row in rows}}
    for row in rows:
        scene = scenes[row["seed"]]
        assert scene.placement == row["placement"], row["seed"]
        assert list(scene.items[0].xy) == row["notes"]["cube_xy"], row["seed"]


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
def test_a_placement_draws_its_heading_and_bias_as_caap_did(run: dict[str, Any]) -> None:
    """The draws after the place, in CaaP's order: the heading over a whole turn, read back off
    the cube's rotation as CaaP read it, and the episode's two values of bias."""
    scene = cube_scene(run["seed"])
    reset = run["reset"]
    assert scene.sight is not None
    assert list(scene.sight.bias_m) == reset["bias_m"]
    assert [*scene.items[0].xy, scene.items[0].size_m / 2] == reset["cube"]["xyz"]
    body = _world(scene).bodies[0]
    assert body.yaw_deg == pytest.approx(reset["cube"]["yaw_deg"], abs=1e-12)
    np.testing.assert_allclose(body.rot, _rotation(reset["cube"]["quat"]), rtol=0, atol=1e-15)


def test_the_jaws_stop_on_the_cube_where_caaps_did() -> None:
    """CaaP's search for where the jaws stand a cube apart, on the chain's jaw gap: the same
    angle, to the bit, as CaaP's on MuJoCo's description."""
    body = _world().bodies[0]
    assert {run["hold_rad"] for run in RUNS} == {body.hold_rad}
    assert body.hold_pct == pytest.approx(19.016885235940272, abs=1e-12)


# ── CaaP's own detections ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
def test_with_the_cube_where_mujoco_had_it_the_world_detects_what_caap_did(
    run: dict[str, Any],
) -> None:
    """The detection's arithmetic is CaaP's, its draws are CaaP's in CaaP's order, and the chain
    is MuJoCo's description to float rounding: given the cube where MuJoCo had it, every
    detection is CaaP's to float rounding too."""
    for call, found in _replay(run, where_mujoco_had_it=True):
        want = call["detection"]
        assert found.x == pytest.approx(want["x"], abs=1e-12)
        assert found.y == pytest.approx(want["y"], abs=1e-12)
        assert found.yaw_deg == pytest.approx(want["yaw_deg"], abs=1e-9)
        assert found.u == pytest.approx(want["u"], abs=1e-9)
        assert found.v == pytest.approx(want["v"], abs=1e-9)
        assert found.conf == want["conf"]


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
def test_the_world_finds_its_cube_where_caaps_simulator_found_its_own(run: dict[str, Any]) -> None:
    """With the cube where the world rests it, every detection is CaaP's to what MuJoCo's contact
    moved CaaP's cube by (`SUNK_M`): 0.05 mm, a ten-thousandth of a degree, a tenth of a pixel."""
    for call, found in _replay(run, where_mujoco_had_it=False):
        assert 0.015 - call["cube"]["xyz"][2] == pytest.approx(SUNK_M, abs=1e-7)
        want = call["detection"]
        assert found.x == pytest.approx(want["x"], abs=5e-5)
        assert found.y == pytest.approx(want["y"], abs=5e-5)
        assert found.yaw_deg == pytest.approx(want["yaw_deg"], abs=1e-4)
        assert found.u == pytest.approx(want["u"], abs=0.1)
        assert found.v == pytest.approx(want["v"], abs=0.1)


def test_placement_113s_first_detection_is_off_by_what_adr_0082_says() -> None:
    """ADR-0082 says nemotron-default-reasoning's program, re-run on placement 113, detected the
    cube 2.6 mm off. CaaP's own simulator says so, and so does the world."""
    run = next(run for run in RUNS if run["seed"] == 113)
    assert round(run["first_error_mm"], 1) == 2.6
    _, found = next(_replay(run, where_mujoco_had_it=False))
    x, y = run["record"]["cube_xy"]
    assert round(1000 * math.hypot(found.x - x, found.y - y), 1) == 2.6


def test_the_camera_finds_nothing_away_from_the_look_pose_or_in_the_jaws() -> None:
    world = _world()
    assert world.detect_cube() is None, "found from home"
    look = dict(zip(JOINTS, DEFAULT_POSES["look"], strict=True))
    world.follower.place(look | {"shoulder_pan": look["shoulder_pan"] + 3.5})
    world.step()
    assert world.detect_cube() is None, "found 3.5 degrees off the look pose"
    world.follower.place(look)
    world.step()
    assert world.detect_cube() is not None
    world.held = world.bodies[0]
    assert world.detect_cube() is None, "found in the jaws"
    assert world.refine_cube() is None


def test_the_world_answers_the_runners_senses_as_the_runner_asks_them() -> None:
    """The program runner hands each call the reading it answers from, positionally
    (roboglot_caap.so101.senses), and the world answers from its follower, which reads the same
    on the world's clock."""
    world = _world()
    assert isinstance(world, Senses)
    look = dict(zip(JOINTS, DEFAULT_POSES["look"], strict=True))
    world.follower.place(look)
    world.step()
    reading = Reading(tick=1, t=0.1, joints=look, still_s=0.6)
    found = world.detect_cube(reading)
    assert found is not None
    assert world.refine_cube(0.05, reading) == found
    assert world.cube_in_bowl(reading) is False
    assert world.is_holding(reading) is False


def test_a_scene_with_no_camera_answers_with_the_items_true_place() -> None:
    """Where the cell will name a spot, a detection is the item's own place, from anywhere."""
    scene = Scene(items=(Item("bolt", 0.01, (0.2, 0.05), 100.0),), start=tuple(HOME.values()))
    world = _world(scene)
    found = world.detect_cube()
    assert found is not None
    assert (found.x, found.y) == pytest.approx((0.2, 0.05), abs=1e-15)
    assert found.yaw_deg == pytest.approx(10.0, abs=1e-9)
    assert world.refine_cube() == found
    assert not world.cube_in_bowl(), "a scene with no bowl has the cube in one"


# ── the follower ────────────────────────────────────────────────────────────────────────────


def _connected(max_step_deg: float = 60.0, servo: Servo | None = None) -> SimulatedFollower:
    follower = SimulatedFollower(follower_config(max_step_deg), start=HOME, servo=servo)
    follower.connect()
    return follower


def test_a_goal_lands_through_the_lag_and_then_the_rate_limit() -> None:
    """A small step closes the share of a first-order lag each 20 ms; a large one moves no faster
    than 240 degrees a second, and the jaws no faster than 720 a second: CaaP's servo. The cap
    is out of the way here, so the jaws can be sent further than a step of 60."""
    follower = _connected(max_step_deg=200.0)
    servo = follower.servo
    assert servo.share == pytest.approx(1 - math.exp(-0.02 / 0.08), abs=1e-15)
    follower.send_action({"shoulder_pan.pos": 2.0})
    for k in range(1, 6):
        follower.step()
        want = 2.0 * (1 - (1 - servo.share) ** k)
        assert follower.positions["shoulder_pan"] == pytest.approx(want, abs=1e-12)
    follower.send_action({"shoulder_lift.pos": HOME["shoulder_lift"] + 50.0, "gripper.pos": 0.0})
    follower.step()
    assert follower.positions["shoulder_lift"] == pytest.approx(HOME["shoulder_lift"] + 4.8)
    assert follower.positions["gripper"] == pytest.approx(100.0 - 14.4)
    follower.jaw_stop = 60.0
    for _ in range(50):
        follower.step()
    assert follower.positions["gripper"] == 60.0, "the jaws went past what is between them"


def test_the_cap_is_counted_from_the_reading_and_a_send_once() -> None:
    """A send counts when the cap cut a goal more than the cap from the reading, as LeRobot cuts
    it, so a goal near the last goal but far from a joint that has not got there yet counts;
    and a send the cap cut on two joints counts once."""
    follower = _connected(max_step_deg=5.0)
    pan = HOME["shoulder_pan"]
    follower.send_action({"shoulder_pan.pos": pan + 4.0})
    assert follower.cut_sends == 0
    follower.send_action({"shoulder_pan.pos": pan + 6.0})
    assert follower.cut_sends == 1
    assert follower.goals["shoulder_pan"] == pytest.approx(pan + 5.0)
    follower.send_action({"shoulder_pan.pos": pan + 9.0})
    assert follower.cut_sends == 2, "4 from the last goal and 9 from the reading went uncounted"
    follower.send_action({"shoulder_pan.pos": pan + 9.0, "elbow_flex.pos": HOME["elbow_flex"] - 9})
    assert follower.cut_sends == 3
    assert len(follower.actions) == 4


def test_the_servo_stops_a_joint_at_the_chains_end_and_the_calibration_holds_both_ends() -> None:
    """The servo stops each joint at the chain's range, as CaaP's simulator clamped its targets,
    and the travel the backend reads off the calibration is the narrowest one either side of zero
    that holds it, which only the wrist's roll is wider than, at its low end."""
    stops = chain_stops()
    follower = _connected(max_step_deg=200.0)
    follower.send_action({"wrist_roll.pos": -170.0})
    assert follower.goals["wrist_roll"] == stops["wrist_roll"][0]
    assert stops["wrist_roll"][0] == pytest.approx(-157.2109, abs=1e-4)
    assert stops["gripper"] == (0.0, 100.0)
    read = joint_ranges(dict(follower.calibration), ARMS[ROBOT_TYPE].encoder_ticks)
    for joint, (lo, hi) in travel_for(stops).items():
        if joint != "gripper":
            assert read[joint] == pytest.approx((lo, hi), abs=1e-9), joint
            assert lo <= stops[joint][0] and stops[joint][1] <= hi
    assert travel_for(stops)["wrist_roll"][1] == stops["wrist_roll"][1]


# ── the clock ───────────────────────────────────────────────────────────────────────────────


async def test_each_sleep_steps_the_world_in_its_own_steps() -> None:
    """Ten sends a second make five steps a send, a sleep between two steps waits for the next,
    and a minute of sums of floats loses no step."""
    world = _world()
    clock = WorldClock(world)
    assert clock.lockstep
    await clock.sleep(0.1)
    assert world.steps == 5
    await clock.sleep(0.03)
    assert world.steps == 6
    await clock.sleep(0.07)
    assert world.steps == 10
    await clock.sleep(0.0)
    await clock.sleep(-1.0)
    assert (world.steps, clock.now()) == (10, pytest.approx(0.2))
    for _ in range(598):
        await clock.sleep(0.1)
    assert world.steps == 3000
    assert world.t_s == pytest.approx(60.0)


# ── the attach rule, the carry, the fall and the judge ──────────────────────────────────────


def _over(world: World, z: float, *, yaw_off_deg: float = 0.0, dx: float = 0.0) -> np.ndarray:
    """The joints that put the jaws' pocket over the first item at height `z`, turned to it."""
    body = world.bodies[0]
    x, y = body.item.xy
    joints, err = world.kin.ik(
        x + dx, y, z, wrap90(body.yaw_deg) + yaw_off_deg, list(HOME.values())
    )
    assert err < 1e-3
    return joints


def _hold_still(world: World, joints: Sequence[float], *, gripper: float, steps: int) -> None:
    world.follower.place(dict(zip(JOINTS[:5], joints[:5], strict=True)))
    world.follower.goals["gripper"] = gripper
    for _ in range(steps):
        world.step()


def test_closing_on_the_cube_in_the_pocket_takes_hold_and_the_jaws_stop_on_it() -> None:
    world = _world()
    _hold_still(world, _over(world, 0.016), gripper=100.0, steps=1)
    assert not world.is_holding()
    _hold_still(world, _over(world, 0.016), gripper=0.0, steps=50)
    body = world.bodies[0]
    assert world.held is body and world.attaches == 1
    assert world.is_holding()
    assert world.follower.positions["gripper"] == pytest.approx(body.hold_pct, abs=1e-9)
    assert body.rests_on == "jaws"


@pytest.mark.parametrize(("yaw_off_deg", "dx"), [(30.0, 0.0), (0.0, 0.012)])
def test_a_cube_turned_off_the_jaws_or_out_of_the_pocket_is_not_taken(
    yaw_off_deg: float, dx: float
) -> None:
    """Closing on nothing shuts the jaws, and CaaP's rule never calls that held."""
    world = _world()
    _hold_still(world, _over(world, 0.016, yaw_off_deg=yaw_off_deg, dx=dx), gripper=100.0, steps=1)
    _hold_still(world, _over(world, 0.016, yaw_off_deg=yaw_off_deg, dx=dx), gripper=0.0, steps=60)
    assert world.held is None and not world.is_holding()
    assert world.follower.positions["gripper"] == pytest.approx(0.0, abs=1e-3)


def _holding() -> tuple[World, Body]:
    """A world whose jaws have shut on its cube where it lay."""
    world = _world()
    _hold_still(world, _over(world, 0.016), gripper=100.0, steps=1)
    _hold_still(world, _over(world, 0.016), gripper=0.0, steps=50)
    body = world.bodies[0]
    assert world.held is body
    return world, body


def test_a_held_cube_goes_with_the_jaws_and_falls_into_the_bowl() -> None:
    """At the speed the jaws took it, and let go of with the arm at rest, straight down."""
    world, body = _holding()
    before = body.pos.copy()
    _hold_still(world, _over(world, 0.08), gripper=0.0, steps=1)
    assert body.pos[2] == pytest.approx(0.08, abs=0.003), "the cube stayed down"
    np.testing.assert_allclose(body.vel, (body.pos - before) / 0.02, rtol=0, atol=1e-12)
    _hold_still(world, BOWL_POSE, gripper=0.0, steps=1)
    assert world.held is body, "the jaws let go before they opened"
    assert not world.cube_in_bowl()
    over = body.pos.copy()
    _hold_still(world, BOWL_POSE, gripper=100.0, steps=10)
    assert world.held is None and world.follower.jaw_stop is None
    assert body.rests_on == "bowl"
    assert body.pos.tolist() == pytest.approx([over[0], over[1], 0.006 + 0.015], abs=1e-15)
    assert not body.vel.any()
    assert world.cube_in_bowl()
    assert not world.notes


def test_the_jaws_let_go_only_once_the_ask_and_the_reading_are_both_past_the_hold() -> None:
    """CaaP's release (backend_sim.py 394): asked to open past 0.03 rad above where they stop on
    the cube, the jaws keep hold until their reading is past it too; and a reading past it while
    the ask is not keeps hold as well."""
    world, body = _holding()
    past = world._grip_pct(body.hold_rad + world.scene.grasp.near_rad)
    world.follower.positions["gripper"] = past + 1.0
    world._grasp({"gripper": past - 1.0})
    assert world.held is body, "the reading alone let go"
    world, body = _holding()
    world.follower.goals["gripper"] = past + 5.0
    kept = 0
    while world.held is body:
        assert kept < 10, "the jaws never let go"
        world.step()
        if world.held is body:
            assert world.follower.positions["gripper"] <= past
            kept += 1
    assert kept >= 1, "the ask alone let go"
    assert world.follower.positions["gripper"] > past


def _falling(world: World, xy: tuple[float, float], yaw_deg: float = 30.0) -> Body:
    """The first item where the jaws are about to let go of it: 7 cm up, tilted as the jaws tilt
    it, turned `yaw_deg`."""
    body = world.bodies[0]
    tilt = math.radians(20.0)
    turn = math.radians(yaw_deg)
    roll = np.array(
        [[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]]
    )
    yaw = np.array(
        [[math.cos(turn), -math.sin(turn), 0], [math.sin(turn), math.cos(turn), 0], [0, 0, 1]]
    )
    body.pos = np.array([xy[0], xy[1], 0.07])
    body.rot = yaw @ roll
    return body


@pytest.mark.parametrize(
    ("dx", "rests_on", "z", "in_bowl"),
    [(0.01, "bowl", 0.021, True), (0.2, "table", 0.015, False), (0.062, "wall", 0.055, False)],
)
def test_a_cube_let_go_of_falls_straight_down_onto_what_is_under_it(
    dx: float, rests_on: str, z: float, in_bowl: bool
) -> None:
    """Flat, keeping its heading, onto the bowl's floor inside its walls, the table clear of it,
    or the wall it overlaps, where it stays outside the bowl and a note says MuJoCo would have
    tipped it."""
    world = _world()
    assert world.scene.bowl is not None
    bx, by = world.scene.bowl.xy
    body = _falling(world, (bx + dx, by))
    heading = body.yaw_deg
    world._fall(body)
    assert body.rests_on == rests_on
    assert body.pos.tolist() == pytest.approx([bx + dx, by, z], abs=1e-15)
    assert body.yaw_deg == pytest.approx(heading, abs=1e-9)
    assert body.rot[2, 2] == pytest.approx(1.0)
    assert world.in_bowl(body) is in_bowl
    assert bool(world.notes) is (rests_on == "wall")
    if world.notes:
        assert "tipped it in or out" in world.notes[0]


@pytest.mark.parametrize(
    ("dx", "speed", "rising", "falls", "thrown"),
    [
        (0.04, 0.2, 0.0, "bowl", "wall"),
        (0.04, 0.2, -0.5, "bowl", "bowl"),
        (0.04, -0.2, 0.0, "bowl", "bowl"),
        (0.0, 2.0, 0.0, "bowl", "wall"),
        (0.09, -1.0, 0.0, "table", "bowl"),
    ],
    ids=[
        "toward-the-wall",
        "toward-it-and-down",
        "away-from-it",
        "at-the-clip",
        "in-from-the-table",
    ],
)
def test_a_cube_let_go_of_on_the_move_falls_straight_down_and_a_note_says_where_caap_threw_it(
    dx: float, speed: float, rising: float, falls: str, thrown: str
) -> None:
    """It falls straight down all the same. Where CaaP's simulator, throwing it at the carry's
    speed clipped to 1 m/s, would have had its footprint somewhere else when its bottom came down
    past the walls' top, a note says so: from 5 mm inside the walls at 0.2 m/s toward one, onto
    the wall, but not when it also falls at 0.5 m/s and passes the top sooner, and not away from
    the wall; at 2 m/s, flying at the clip, onto the wall and not over it; and from the table at
    the clip toward the bowl, into it."""
    world = _world()
    bowl = world.scene.bowl
    assert bowl is not None
    bx, by = bowl.xy
    body = _falling(world, (bx + dx, by), yaw_deg=0.0)
    body.vel = np.array([speed, 0.0, rising])
    world._fall(body)
    assert body.rests_on == falls
    z = {"bowl": 0.021, "table": 0.015}[falls]
    assert body.pos.tolist() == pytest.approx([bx + dx, by, z], abs=1e-15)
    assert not body.vel.any()
    lands = {"bowl": "into the bowl", "wall": "onto the bowl's wall", "table": "onto the table"}
    assert world.notes == (
        []
        if thrown == falls
        else [
            f"at 0.00 s the jaws let go of cube moving at {abs(speed):.2f} m/s: CaaP's simulator "
            f"would have thrown it {lands[thrown]}, and the dry run drops it straight down "
            f"{lands[falls]}"
        ]
    )


@pytest.mark.parametrize(
    ("bottom", "rising", "crosses"),
    [
        (0.055, 0.0, True),
        (0.055, -0.5, True),
        (0.055, 0.5, True),
        (0.03, 1.0, True),
        (0.03, 0.2, False),
        (0.03, -1.0, False),
    ],
)
def test_a_thrown_bottom_comes_down_past_a_height_when_its_flight_says(
    bottom: float, rising: float, crosses: bool
) -> None:
    """From above a height 4 cm up, thrown level, down or up, a body's bottom comes down past it;
    from below, thrown up hard enough, it rises past it and comes back down; thrown up short of it
    or down, it never passes it, and the time is 0."""
    t = comes_down(bottom, rising, 0.04)
    if not crosses:
        assert t == 0.0
        return
    assert bottom + rising * t - 9.81 * t * t / 2.0 == pytest.approx(0.04, abs=1e-12)
    assert rising - 9.81 * t < 0.0, "it is going up there"


def test_a_cube_let_go_of_in_a_scene_with_no_bowl_lands_on_the_table() -> None:
    scene = Scene(items=(Item("cube", 0.03, (0.2, 0.0)),), start=tuple(HOME.values()))
    world = _world(scene)
    body = _falling(world, (0.22, -0.08))
    world._fall(body)
    assert (body.rests_on, body.pos[2]) == ("table", 0.015)


def test_the_judge_is_caaps_environment_success() -> None:
    """In the bowl, open and home passes; each check that fails says why in CaaP's words, with
    the numbers rounded as CaaP's records round them."""
    world = _world()
    assert world.scene.bowl is not None
    body = world.bodies[0]
    body.pos = np.array([*world.scene.bowl.xy, 0.021])
    ok, env = judge_cube(world)
    assert ok and env == {
        "in_bowl": True,
        "gripper": 100.0,
        "home_dev_deg": 0.0,
        "cube_xyz": [0.22, -0.08, 0.021],
        "failed_checks": [],
        "reasons": [],
    }
    body.pos = np.array([0.2, 0.05, 0.015])
    world.follower.place(dict(zip(JOINTS, BOWL_POSE, strict=True)) | {"gripper": 10.0})
    ok, env = judge_cube(world)
    assert not ok
    assert env["failed_checks"] == ["cube_in_bowl", "gripper_open", "arm_home"]
    assert env["reasons"] == [
        "the cube is not in the bowl (it ended at [0.2, 0.05, 0.015])",
        "the gripper is not open (10 of 100)",
        "the arm is not home (195 deg away; end with go_home())",
    ]
    assert cube_scene(100).judge is not None


def test_a_scene_refuses_what_the_jaws_cannot_hold() -> None:
    start = tuple(HOME.values())
    with pytest.raises(ValueError, match=r"at most 84\.5 mm"):
        Scene(items=(Item("box", 0.09, (0.2, 0.0)),), start=start)
    with pytest.raises(ValueError, match="needs an item"):
        Scene(items=(), start=start)
    with pytest.raises(ValueError, match="start is 6 values"):
        Scene(items=(Item("cube", 0.03, (0.2, 0.0)),), start=start[:5])


# ── episodes, with runners of this file's own ───────────────────────────────────────────────


class Scripted:
    """A runner that plays its phases, a chunk each, then says done: no program, a list."""

    def __init__(
        self, phases: Sequence[Sequence[Mapping[str, float]]], *, rate_hz: float = 10.0
    ) -> None:
        self.phases = [list(phase) for phase in phases]
        self.rate_hz = rate_hz
        self.left: list[list[Mapping[str, float]]] = []
        self.asked = 0

    def reset(self, instruction: str) -> None:
        self.left = [list(phase) for phase in self.phases]
        self.asked = 0

    def features(self) -> Features:
        return Features(rate_hz=self.rate_hz, rate_source="the test's script")

    def latency_s(self) -> float:
        return 0.0

    def close(self) -> None:
        pass

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        self.asked += 1
        if self.left:
            return Chunk(observation.tick, tuple(self.left.pop(0)))
        return Chunk(observation.tick, (), done=True)

    def outcome(self) -> ProgramOutcome:
        return ProgramOutcome(returned="done" if not self.left else None)


def _glide(
    start: Sequence[float], end: Sequence[float], *, top_deg: float = 5.0, settle: int = 4
) -> list[dict[str, float]]:
    """Goals from `start` to `end` in joint space, no arm joint more than `top_deg` a send and
    the gripper no more than 40 a send, then `settle` sends of `end` for the arm to get there."""
    a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    sends = max(1, math.ceil(max(np.max(np.abs(b[:5] - a[:5])) / top_deg, abs(b[5] - a[5]) / 40)))
    path = [a + (b - a) * k / sends for k in range(1, sends + 1)] + [b] * settle
    return [dict(zip(JOINTS, (float(v) for v in goal), strict=True)) for goal in path]


def _pick_and_place(world: World, top_deg: float = 5.0) -> list[list[dict[str, float]]]:
    """Over the cube, down, shut, up, over the bowl, open, home: joint goals from the chain's own
    inverse kinematics on the cube's true place, as a program would plan them from a detection."""
    home = np.array(DEFAULT_POSES["home"])
    above = _over(world, 0.07)
    down = _over(world, 0.016)
    up = _over(world, 0.08)
    shut = down.copy()
    shut[5] = 0.0
    lifted = up.copy()
    lifted[5] = 0.0
    bowl_shut = np.array(BOWL_POSE)
    bowl_shut[5] = 0.0
    return [
        _glide(home, above, top_deg=top_deg),
        _glide(above, down, top_deg=top_deg),
        _glide(down, shut, top_deg=top_deg),
        _glide(shut, lifted, top_deg=top_deg),
        _glide(lifted, bowl_shut, top_deg=top_deg),
        _glide(bowl_shut, np.array(BOWL_POSE), top_deg=top_deg),
        _glide(np.array(BOWL_POSE), home, top_deg=top_deg),
    ]


async def test_a_pick_and_place_through_the_real_backend_passes_on_caaps_judge() -> None:
    """The world, the follower and the clock under Roboglot's real backend, `manipulate` and its
    loop at ten sends a second: the cube taken where it lies, carried, let go of over the bowl,
    in it when the arm is home, and no send cut by the cap."""
    record = await run_episode(
        lambda world, settings: Scripted(_pick_and_place(world)), program="print('a program')\n"
    )
    assert record.error is None, record.notes
    assert record.passed and record.success is True
    assert record.cut_sends == 0
    assert record.notes["env"]["in_bowl"] and record.notes["env"]["cube_xyz"][2] == 0.021
    assert record.notes["segment"]["ended"] == "chunks"
    assert record.notes["world"]["attaches"] == 1
    assert record.notes["returned"] == "done"
    assert record.placement == "seed100" and record.seed == 100
    assert record.program_hash == hashlib.sha256(b"print('a program')\n").hexdigest()
    assert record.answers["count"] == 8 and record.answers["longest_s"] < 1.0
    assert record.ran_s == pytest.approx(record.notes["world"]["time_s"], abs=0.11)
    assert record.settings["cap_per_send_deg"] == 60.0
    json.dumps(record.to_dict())


async def test_a_cap_the_moves_outrun_counts_the_sends_it_cut() -> None:
    record = await run_episode(
        lambda world, settings: Scripted(_pick_and_place(world)), Settings(max_step_deg=2.0)
    )
    assert record.settings["cap_per_send_deg"] == 2.0
    assert record.cut_sends > 0 and record.cut_sends <= record.sends


async def test_done_without_the_cube_in_the_bowl_fails_in_caaps_words() -> None:
    record = await run_episode(
        lambda world, settings: Scripted([_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])])
    )
    assert not record.passed and record.success is False
    assert record.error == (
        "the policy returned done but the cube is not in the bowl (it ended at "
        "[0.233, 0.068, 0.015]); the arm is not home (19 deg away; end with go_home())"
    )


async def test_in_a_scene_no_judge_can_judge_done_passes_and_success_is_nobodys() -> None:
    scene = Scene(items=(Item("bolt", 0.01, (0.2, 0.05)),), start=tuple(HOME.values()))
    record = await run_episode(
        lambda world, settings: Scripted([_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])]),
        Settings(scene=scene),
    )
    assert record.passed and record.success is None and record.error is None
    assert record.notes["env"]["items"][0]["name"] == "bolt"


class Raising(Scripted):
    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        if self.asked:
            raise RuntimeError("the program fell over")
        return super().next_chunk(observation, sent)


async def test_a_runner_that_raises_fails_with_what_it_raised() -> None:
    phases = [_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])]
    record = await run_episode(lambda world, settings: Raising(phases))
    assert not record.passed
    assert record.notes["segment"]["ended"] == "error"
    assert record.error is not None and "RuntimeError: the program fell over" in record.error


class GivingUp(Scripted):
    """A program that returns a failure: the runner ends the segment with a raise, as every
    ending but done, and its record keeps what the program returned."""

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        if self.asked and not self.left:
            raise RuntimeError("the program returned 'failed: could not grasp the cube'")
        return super().next_chunk(observation, sent)

    def outcome(self) -> ProgramOutcome:
        return ProgramOutcome(returned="failed: could not grasp the cube", refusals=("too_fast@0",))


async def test_a_program_that_returns_a_failure_fails_in_its_own_words() -> None:
    """As CaaP's records word it, and not by how the segment ended."""
    phases = [_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])]
    record = await run_episode(lambda world, settings: GivingUp(phases))
    assert record.notes["segment"]["ended"] == "error"
    assert (record.passed, record.success) == (False, False)
    assert record.error == "failed: could not grasp the cube"
    assert record.notes["returned"] == "failed: could not grasp the cube"
    assert record.refusals == ["too_fast@0"]


def _episode(ending: str, **kw: Any) -> SimpleNamespace:
    """The program runner's record of an episode, as `ProgramRunner.episode` gives it."""
    said: dict[str, Any] = {
        "ending": ending,
        "reason": f"the reason for {ending}",
        "returned": None,
        "error": None,
        "traceback": "",
        "log": [],
        "marks": {},
        "refusals": [],
        "recoveries": 0,
        "plans": 0,
        "grasp_opening": None,
        "motion_s": 0.0,
        "floor_s": 0.0,
        "catch_ups": 0,
        "arm_s": 0.0,
        "wall_s": 0.0,
        "chunks": 0,
        "rows": 0,
        "holds": 0,
        "finished": True,
    }
    return SimpleNamespace(**(said | kw))


@pytest.mark.parametrize(
    ("episode", "error", "timed_out"),
    [
        (_episode("done", returned="done"), None, False),
        (_episode("failed", returned="failed: cube lost"), None, False),
        (_episode("raised", error="ZeroDivisionError: division by zero"), "ZeroDivisionError: "
         "division by zero", False),
        (_episode("time"), "the reason for time", True),
        (_episode("wall", error="timed out"), "timed out", True),
        (_episode("slow"), "the reason for slow", False),
        (_episode("async"), "the reason for async", False),
        (_episode("refused"), "the reason for refused", False),
        (_episode("stopped"), None, False),
    ],
    ids=["done", "failed", "raised", "time", "wall", "slow", "async", "refused", "stopped"],
)  # fmt: skip
def test_the_program_runners_record_is_read_as_caap_read_its_hosts_result(
    episode: SimpleNamespace, error: str | None, timed_out: bool
) -> None:
    """The host's error where there is one, the runner's own reason where it ended the program
    itself, and nothing where the program returned or was stopped from outside, which the
    returned value and the segment's ending say."""
    outcome = episode_outcome(episode)
    assert (outcome.error, outcome.timed_out) == (error, timed_out)
    assert outcome.returned == episode.returned
    assert outcome.runner["ending"] == episode.ending


class Recording(Scripted):
    """A runner that keeps its record as the program runner does, final only once its threads
    have ended, and is closed and joined after its segment."""

    def __init__(self, phases: Sequence[Sequence[Mapping[str, float]]]) -> None:
        super().__init__(phases)
        self.calls: list[str] = []

    def close(self) -> None:
        self.calls.append("close")

    def join(self, timeout: float | None = None) -> bool:
        self.calls.append("join")
        return True

    @property
    def episode(self) -> SimpleNamespace:
        final = "join" in self.calls
        return _episode(
            "done" if final else "running",
            returned="done" if final else None,
            marks={"detect": 0.0, "home": 1.2},
            refusals=["too_fast@0"],
            plans=3,
        )

    outcome = None  # the program runner keeps no outcome(), only its episode


async def test_the_program_runners_record_is_read_once_its_threads_have_ended() -> None:
    runner = Recording([_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])])
    scene = Scene(items=(Item("bolt", 0.01, (0.2, 0.05)),), start=tuple(HOME.values()))
    record = await run_episode(lambda world, settings: runner, Settings(scene=scene))
    assert runner.calls[-1] == "join" and "close" in runner.calls
    assert record.passed and record.error is None, record.error
    assert record.refusals == ["too_fast@0"]
    assert record.notes["runner"]["plans"] == 3
    assert record.notes["runner"]["threads_ended"] is True
    assert record.notes["failing_segment"] is None


class Sweeping(Scripted):
    """Never done: the wrist's roll back and forth, a second at a time."""

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        roll = HOME["wrist_roll"]
        sweep = [roll + 5.0 * math.sin(k / 10 * 2 * math.pi) for k in range(10)]
        return Chunk(observation.tick, tuple(HOME | {"wrist_roll": r} for r in sweep))


async def test_a_runner_that_never_ends_runs_out_of_the_episodes_time() -> None:
    record = await run_episode(lambda world, settings: Sweeping([]), Settings(budget_s=2.0))
    assert not record.passed and record.notes["timed_out"]
    assert record.notes["segment"]["ended"] == "time"
    assert record.error == "the program had not ended when the episode's 2 s ran out"


class Slow(Scripted):
    """Thinks over its second answer until `go` is set, or for `THINK_S` on the wall."""

    THINK_S = 30.0

    def __init__(self, phases: Sequence[Sequence[Mapping[str, float]]]) -> None:
        super().__init__(phases)
        self.thinking = threading.Event()
        self.go = threading.Event()

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        if self.asked == 1:
            self.thinking.set()
            self.go.wait(self.THINK_S)
        return super().next_chunk(observation, sent)


async def test_an_answer_longer_than_the_limit_on_the_wall_fails_and_is_not_waited_for() -> None:
    """The clock stands still while a runner thinks, so only the wall shows a slow one; one still
    thinking past the limit is stopped, and the episode ends while it thinks on."""
    slow = Slow([_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])] * 2)
    began = time.perf_counter()
    try:
        record = await run_episode(lambda world, settings: slow, Settings(answer_limit_s=0.25))
        took = time.perf_counter() - began
        assert slow.thinking.is_set() and not slow.go.is_set()
    finally:
        slow.go.set()
    assert took < Slow.THINK_S / 3, "the episode waited for the answer"
    assert not record.passed
    assert record.error is not None
    assert re.fullmatch(
        r"the runner had not answered after \d+\.\d s on the wall, over the 0\.25 s a dry run "
        r"allows, and the segment was stopped",
        record.error,
    ), record.error


class Pausing(Scripted):
    """Thinks over its second answer for `PAUSE_S` on the wall, then answers."""

    PAUSE_S = 0.3

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        if self.asked == 1:
            time.sleep(self.PAUSE_S)
        return super().next_chunk(observation, sent)


async def test_an_answer_over_the_limit_that_came_between_two_looks_fails_all_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watch looks only so often, and an answer that took longer than the limit but came
    before it looked fails the episode by the answers' own timing."""
    monkeypatch.setattr(episode_module, "WATCH_S", 10.0)
    runner = Pausing([_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])] * 2)
    record = await run_episode(lambda world, settings: runner, Settings(answer_limit_s=0.1))
    assert record.notes["segment"]["ended"] == "chunks", "the watch stopped it"
    assert not record.passed and record.answers["longest_s"] >= Pausing.PAUSE_S
    assert re.fullmatch(
        r"an answer of the runner took \d+\.\d\d s on the wall, over the 0\.1 s a dry run allows",
        record.error or "",
    ), record.error


@pytest.mark.parametrize("fails", ["connect", "close"])
async def test_the_runner_is_closed_however_the_arm_fails(
    monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    """A connect that raises, with no arm to close, and a close that raises before it lets go of
    anything, each still close the runner, and the episode raises what they raised."""
    original = LeRobotReal.close
    failed: list[LeRobotReal] = []

    async def failing(self: LeRobotReal) -> None:
        failed.append(self)
        raise RuntimeError(f"the arm's {fails} failed")

    monkeypatch.setattr(LeRobotReal, fails, failing)
    runner = Recording([_glide(DEFAULT_POSES["home"], DEFAULT_POSES["look"])])
    try:
        with pytest.raises(RuntimeError, match=f"the arm's {fails} failed"):
            await run_episode(lambda world, settings: runner)
        assert runner.calls == ["close"]
    finally:
        if fails == "close":
            for arm in failed:
                await original(arm)


def test_settings_refuse_what_the_loop_or_the_task_file_would() -> None:
    with pytest.raises(ValueError, match="task file's limit"):
        Settings(budget_s=61.0)
    with pytest.raises(ValueError, match="sends a second"):
        Settings(rate_hz=0.5)
    with pytest.raises(ValueError, match="answer_limit_s"):
        Settings(answer_limit_s=0.0)
    assert Settings().world_scene().placement == "seed100"


def test_a_programs_hash_is_caaps_policy_hash() -> None:
    """LF line endings and no byte-order mark, so a file git or an editor rewrote keeps its hash;
    on the seed program, which is LF already, the sha256 of its bytes."""
    seed = REPO / "caap" / "policies" / "seed_policy.py"
    text = seed.read_bytes().decode("utf-8")
    assert program_hash(text) == hashlib.sha256(seed.read_bytes()).hexdigest()
    assert program_hash("\ufeff" + text.replace("\n", "\r\n")) == program_hash(text)
    assert program_hash(text.replace("\n", "\r")) == program_hash(text)


# ── CaaP's seed program, where the sandbox's host starts one ────────────────────────────────

SEED_PROGRAM = REPO / "caap" / "policies" / "seed_policy.py"
SEED_RECORDS: dict[int, dict[str, Any]] = {
    row["seed"]: row
    for row in (
        json.loads(line)
        for line in (HELD_OUT / "seed_policy.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    )
}
PROBE = "PARAMS = {}\n\ndef run(s):\n    return 'done'\n"
"""The least program the sandbox's check lets through, which the host runs to say whether it runs
programs here at all."""
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
HOLD_PCT = 19.016885235940272
"""Where the jaws stop on CaaP's 30 mm cube, as the gripper's 0 to 100 (CaaP's search on the
chain's jaw gap): the dry run reads that where CaaP's records read 18.85 to 18.87, MuJoCo's jaws
driven by the same servo, and 0.0 or near it on nothing where they read 1.05 to 1.06."""


def _host_refusal() -> str | None:
    """Why the sandbox's host runs no program here, in its own words, or None where it runs one."""
    try:
        result = PolicyHost(timeout_s=60).run_policy(PROBE, object())
    except Exception as e:
        return f"the sandbox runs no program here: {type(e).__name__}: {e}"
    if result.ok and result.returned == "done":
        return None
    return f"the sandbox runs no program here: {result.error}"


@pytest.fixture(scope="module")
def sandbox() -> None:
    """Skip a test that runs a program's text where the sandbox's host starts no program, with
    the host's refusal as the reason."""
    if (why := _host_refusal()) is not None:
        pytest.skip(why)


def _story(log: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Each line of a program's log as what it says, with its time left out and its numbers
    masked, and the numbers as it printed them."""
    said = [line.split("] ", 1)[-1] for line in log]
    return [(NUMBER.sub("#", line), NUMBER.findall(line)) for line in said]


def _unit(printed: str) -> float:
    """One unit in the last place a number was printed to."""
    return 10.0 ** -len(printed.partition(".")[2])


@pytest.mark.parametrize("seed", [100, 104, 126, 139])
async def test_the_seed_program_ends_on_its_four_placements_as_caap_recorded(
    sandbox: None, seed: int
) -> None:
    """CaaP's seed program, byte for byte, played by the program runner at ADR-0082's settings,
    ends as CaaP's simulator recorded it: success, refusals, recoveries and error, what it
    returned, the segments it marked, where the arm, the jaws and the cube ended, and what its log
    says happened, line by line, with every number as CaaP printed it to its last place but the
    jaws' readings. The step cap cuts no send, and no answer takes over 3 s on the wall.

    The log's times are the arm's, and later here than CaaP's: the program runner reads a frame
    only once the arm has stood still for half a second (roboglot_caap.so101.senses)."""
    record = await dry_run(SEED_PROGRAM, Settings(seed=seed))
    want = SEED_RECORDS[seed]
    assert record.program_hash == hashlib.sha256(SEED_PROGRAM.read_bytes()).hexdigest()
    assert record.placement == want["placement"] == f"seed{seed}"
    got = (record.success, record.refusals, record.recoveries, record.error)
    assert got == (want["success"], want["refusals"], want["recoveries"], want["error"])
    assert record.passed is want["success"]
    assert record.cut_sends == 0 and record.sends > 0
    assert 0 < record.answers["longest_s"] <= ANSWER_LIMIT_S
    notes, had = record.notes, want["notes"]
    assert notes["returned"] == had["returned"]
    assert list(notes["marks"]) == list(had["marks"])
    assert notes["failing_segment"] == had["failing_segment"]
    assert notes["timed_out"] is had["timed_out"] is False
    env, was = notes["env"], had["env"]
    for key in ("in_bowl", "gripper", "home_dev_deg", "failed_checks"):
        assert env[key] == was[key], key
    assert math.dist(env["cube_xyz"], was["cube_xyz"]) < 0.01
    assert notes["gripper_at_grasp"] == pytest.approx(
        HOLD_PCT if had["gripper_at_grasp"] > 10 else 0.0, abs=0.05
    )
    ours, theirs = _story(notes["log"]), _story(had["log"])
    assert [line for line, _ in ours] == [line for line, _ in theirs]
    for (line, numbers), (_, printed) in zip(ours, theirs, strict=True):
        if "opening" in line:
            assert float(numbers[-1]) in (round(HOLD_PCT, 1), 0.0), line
            continue
        for a, b in zip(numbers, printed, strict=True):
            assert abs(float(a) - float(b)) <= _unit(b) + 1e-9, (line, numbers, printed)
    assert notes["runner"]["threads_ended"] is True
