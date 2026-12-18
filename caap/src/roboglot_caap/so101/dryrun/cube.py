"""CaaP's cube task as a dry run's scene: its cube placed by CaaP's draws, its bowl, its wrist
camera and its judge. A number CaaP read from its config is read from the package's copy of it,
and one CaaP's code fixed is copied, citing the lines it came from.

`cube_scene(seed)` draws what CaaP's simulator drew in `reset(seed)` (caap/backend_sim.py 259-266
at 733c0ba), in CaaP's order, from numpy's `default_rng(seed)`: the cube's x, then its y, each
uniform over the spawn region, then its heading, uniform over a whole turn, then the episode's
detection bias, two values within 5 mm. The episode's noise is a second generator,
`default_rng(seed + 104729)`, which the world draws the look jitter and the detection noise from.
So seeds 100 to 149 put the cube where CaaP's held-out placements put it, and give its detections
the same noise, on every platform: each uniform value is rounded as CaaP's x86-64 rounded it
(`world.uniform`).

`judge_cube` is CaaP's `environment_success` (caap/sim_runner.py 156-185): the cube in the bowl,
the gripper open to 60 or more, and the arm within 6 degrees of home, numbers fixed in CaaP's
code, each check made unless the task's config turns it off.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from roboglot_caap.so101.dryrun.world import Bowl, Grasp, Item, Scene, Sight, World, uniform
from roboglot_caap.so101.skills import DEFAULT_POSES, load_config

NOISE_SEED_STEP = 104729
"""What CaaP adds to a seed for the episode's noise (backend_sim.py 266)."""
SEEN_MARGIN_M = 0.03
"""How far past the spawn region the camera still finds the cube (backend_sim.py 456)."""
GRIPPER_OPEN_MIN_PCT = 60.0
"""The judge's open gripper (sim_runner.py 39)."""
HOME_TOLERANCE_DEG = 6.0
"""The judge's arm at home (sim_runner.py 40)."""


def cube_scene(seed: int, config: Mapping[str, Any] | None = None) -> Scene:
    """CaaP's cube task, placed as CaaP's simulator placed it for `seed`, with the arm at home.
    `config` is CaaP's config as `skills.load_config` reads it, the package's own by default."""
    cfg = config if config is not None else load_config()
    sim = cfg.get("sim") or {}
    det = sim.get("detect") or {}
    objects = cfg.get("objects") or {}
    cube = objects.get("cube") or {}
    bowl = objects.get("bowl") or {}
    scene = cfg.get("scene") or {}
    size = float(cube.get("size_m", 0.03))
    spawn = tuple(float(v) for v in scene.get("spawn_region", (0.15, 0.25, 0.02, 0.10)))
    x_from, x_to, y_from, y_to = spawn
    bias_m = float(det.get("bias_mm", 5.0)) / 1000.0
    rng = np.random.default_rng(seed)
    (x,) = uniform(rng, x_from, x_to, 1)
    (y,) = uniform(rng, y_from, y_to, 1)
    (yaw,) = uniform(rng, 0.0, 2.0 * math.pi, 1)
    bias = uniform(rng, -bias_m, bias_m, 2)
    inner = tuple(float(v) for v in bowl.get("inner_xy_m", (0.12, 0.12)))
    bowl_xy = tuple(float(v) for v in scene.get("bowl_xy", (0.22, -0.08)))
    return Scene(
        items=(Item("cube", size, (x, y), math.degrees(yaw)),),
        start=tuple(float(v) for v in DEFAULT_POSES["home"]),
        bowl=Bowl(
            xy=(bowl_xy[0], bowl_xy[1]),
            inner_m=(inner[0], inner[1]),
            wall_h_m=float(bowl.get("wall_h_m", 0.04)),
        ),
        sight=Sight(
            look=tuple(float(v) for v in DEFAULT_POSES["look"]),
            noise_seed=int(seed) + NOISE_SEED_STEP,
            bias_m=(float(bias[0]), float(bias[1])),
            seen=(x_from, x_to, y_from, y_to),
            margin_m=SEEN_MARGIN_M,
            tol_deg=float(det.get("look_tol_deg", 3.0)),
            pixel_px=float(det.get("pixel_noise_px", 2.0)),
            jitter_deg=float(det.get("look_jitter_deg", 1.0)),
        ),
        grasp=Grasp(
            across_m=float(sim.get("attach_xy_mm", 8.0)) / 1000.0,
            along_m=float(sim.get("attach_z_mm", 10.0)) / 1000.0,
            yaw_deg=float(sim.get("attach_yaw_deg", 25.0)),
        ),
        judge=lambda world: judge_cube(world, cfg),
        placement=f"seed{seed}",
        seed=seed,
    )


def judge_cube(
    world: World, config: Mapping[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    """CaaP's `environment_success` on the world as it is: whether the task is done, and what it
    read, rounded as CaaP's records round it, with the checks that failed and why in CaaP's
    words."""
    cfg = config if config is not None else load_config()
    want = cfg.get("success") or {}
    truth = world.truth()
    home = DEFAULT_POSES["home"]
    joints = list(truth["joints"].values())
    in_bowl = bool(truth["in_bowl"])
    gripper = float(truth["gripper"])
    home_dev = max(abs(joints[i] - float(home[i])) for i in range(5))
    checks = {
        "cube_in_bowl": in_bowl or not want.get("cube_in_bowl", True),
        "gripper_open": gripper >= GRIPPER_OPEN_MIN_PCT or not want.get("gripper_open", True),
        "arm_home": home_dev <= HOME_TOLERANCE_DEG or not want.get("arm_home", True),
    }
    cube = [round(float(v), 3) for v in truth["cube_xyz"]]
    reasons = {
        "cube_in_bowl": f"the cube is not in the bowl (it ended at {cube})",
        "gripper_open": f"the gripper is not open ({gripper:.0f} of 100)",
        "arm_home": f"the arm is not home ({home_dev:.0f} deg away; end with go_home())",
    }
    failed = [name for name, ok in checks.items() if not ok]
    return all(checks.values()), {
        "in_bowl": in_bowl,
        "gripper": round(gripper, 1),
        "home_dev_deg": round(home_dev, 1),
        "cube_xyz": cube,
        "failed_checks": failed,
        "reasons": [reasons[name] for name in failed],
    }


__all__ = [
    "GRIPPER_OPEN_MIN_PCT",
    "HOME_TOLERANCE_DEG",
    "NOISE_SEED_STEP",
    "SEEN_MARGIN_M",
    "cube_scene",
    "judge_cube",
]
