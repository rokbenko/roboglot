"""Hold CaaP's planner in `roboglot_caap.so101.kinematics` to CaaP's own class, question by
question.

`roboglot_caap.so101.kinematics` is CaaP's `caap/kinematics.py` with its MuJoCo calls swapped for
`roboglot_caap.so101.chain`. This asks CaaP's own `Kinematics`, from a CaaP checkout and on
MuJoCo, about poses, inverse kinematics, plans with their refusals and the shortest time a path
takes, and asks the port the same questions in the same process. It runs only on CaaP's own
interpreter, which has CaaP's dependencies and MuJoCo, so it is a script, and
`tests/test_caap_kinematics_reference.py` holds the port to the reference this writes.

    export PYTHONDONTWRITEBYTECODE=1 CAAP_CAMERA=0
    <CaaP's python> -B scripts/caap_kinematics_check.py CAAP               # compare the two
    <CaaP's python> -B scripts/caap_kinematics_check.py CAAP --reference   # rewrite the reference

CAAP is the checkout, at the commit the reference names. The comparison prints the largest
difference in each kind of answer and every verdict that differs, and exits 1 on a verdict, a
refusal's text or a number further than `LIMIT` from CaaP's. `-B` and PYTHONDONTWRITEBYTECODE
keep bytecode out of both trees.

The questions are CaaP's own tests', the seed program's moves with its retries, two more of
Skills' plans, and others of their kinds: poses and solves at random, plans a millionth of
speed scale either side of too_fast, and two tilts, which the planner takes though no program
asks for one. Most plans are asked as Skills asks them, with a yaw period of 90 degrees. Two
kinds are left out on purpose, since there CaaP's own answer turns on the last bits of a double
and no port can be held to it: a start on or near a singular pose of the arm, or with the
gripper's yaw or tilt on 180 degrees, and two yaw candidates a whole turn apart, whose costs
tie to the last bits. The planner weighs both whenever the previous yaw lies within 20 degrees
of halfway between them, at Skills' period of 90 degrees as at 360, and on such ties CaaP kept
the first in its order on some and the later one on others.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "tests" / "golden" / "caap_kinematics_reference.json"

LIMIT = 1e-9
"""The largest difference the comparison lets pass, in degrees, metres, seconds, degrees per second
or a rotation's entries: the test's tolerance."""

DIGITS = 13
"""The significant digits the reference keeps, which is 5e-11 at worst for its largest number."""

SEED = 20261217
ROWS = 5
"""A trajectory's rows the reference keeps: the first, the last and three between."""

RETRIES = (1.0, 1.5, 2.2)
"""The seed program's move(): a waypoint at its time, then at 1.5 and 2.2 times it on too_fast."""

TOO_FAST = 1.0005
"""The ratio of a joint's speed to its limit above which CaaP's planner refuses too_fast."""

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
"""CaaP's joint order, which every pose follows."""

ARMS: dict[str, dict[str, list[float]]] = {
    "shifted": {
        "sign": [1.0, 1.0, 1.0, 1.0, 1.0],
        "offset_deg": [2.0, -1.5, 1.0, 0.5, -3.0],
        "tcp_offset_m": [0.003, -0.002, 0.004],
    },
    "mirrored": {
        "sign": [-1.0, 1.0, 1.0, 1.0, -1.0],
        "offset_deg": [1.0, 0.0, -0.5, 0.0, 2.0],
        "tcp_offset_m": [0.0, 0.0, 0.0],
    },
}
"""The arms besides the configured one: offsets on every joint with a TCP offset, and two joints
turned the other way."""


def rounded(value: Any) -> Any:
    """`value` with every float in it to `DIGITS` significant digits, as the reference holds it."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.{DIGITS}g}")
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return rounded(value.tolist())
    return [rounded(item) for item in value]


@dataclass
class Setting:
    """What every plan is asked with: the limits by name, the workspace and the arm's speed."""

    limits: dict[str, dict[str, list[float]]]
    workspace: dict[str, list[float]]
    vmax_deg_s: float
    dt_s: float


def kinematics(module: ModuleType, arm: dict[str, list[float]]) -> Any:
    """`module`'s Kinematics for one arm, CaaP's or the port's, built the same way."""
    joint_map = module.JointMap(sign=tuple(arm["sign"]), offset_deg=tuple(arm["offset_deg"]))
    return module.Kinematics(joint_map, arm["tcp_offset_m"])


def pose_answer(kin: Any, case: dict[str, Any], setting: Setting) -> dict[str, Any]:
    joints = case["joints"]
    tcp_pos, tcp_rot = kin.tcp_pose(joints)
    camera_pos, camera_rot = kin.camera_pose(joints)
    return {
        "fk": list(kin.fk(joints)),
        "tilt_deg": kin.tilt_deg(joints),
        "tcp_pos": tcp_pos,
        "tcp_rot": tcp_rot,
        "camera_pos": camera_pos,
        "camera_rot": camera_rot,
    }


def ik_answer(kin: Any, case: dict[str, Any], setting: Setting) -> dict[str, Any]:
    joints, err = kin.ik(*case["target"], case["seed"], tilt_deg=case["tilt_deg"])
    return {"joints": joints, "err_m": err}


def plan_answer(kin: Any, case: dict[str, Any], setting: Setting) -> dict[str, Any]:
    """The verdict, and for a plan that passes its length, its segments, its times, each joint's
    peak speed and `ROWS` of its rows. The trajectory itself rides along under "_traj" for the
    questions that follow from it, and the reference leaves it out."""
    res, traj = kin.plan_waypoints(
        case["waypoints"],
        case["start"],
        setting.limits[case["limits"]],
        setting.vmax_deg_s,
        case["speed_scale"],
        setting.dt_s,
        workspace=setting.workspace,
        open_pct=case["open_pct"],
        closed_pct=case["closed_pct"],
        tilt_deg=case["tilt_deg"],
        yaw_period_deg=case["yaw_period_deg"],
    )
    answer: dict[str, Any] = {
        "result": {
            "ok": bool(res.ok),
            "reason": res.reason,
            "step": res.step,
            "joint": res.joint,
            "detail": res.detail,
            "duration_s": res.duration_s,
        },
        "_traj": traj,
    }
    if traj is not None:
        n = len(traj.q_deg)
        rows = sorted({int(i) for i in np.linspace(0, n - 1, ROWS).round()})
        path = np.vstack([np.asarray(case["start"], dtype=float)[None, :], traj.q_deg])
        answer["trajectory"] = {
            "n": n,
            "seg_counts": np.bincount(traj.seg).tolist(),
            "duration_s": traj.duration_s,
            "floor_s": traj.floor_s,
            "peak_deg_s": (np.abs(np.diff(path, axis=0)) / setting.dt_s).max(axis=0),
            "rows": rows,
            "q_deg": traj.q_deg[rows],
        }
    return answer


def floor_answer(kin: Any, case: dict[str, Any], setting: Setting) -> dict[str, Any]:
    try:
        total, per = kin.min_feasible_duration(
            case["waypoints"],
            case["start"],
            setting.limits[case["limits"]],
            setting.vmax_deg_s,
            case["speed_scale"],
            setting.dt_s,
            workspace=setting.workspace,
        )
    except ValueError as exc:  # a path refused for more than its speed
        return {"error": str(exc)}
    return {"total_s": total, "per_s": per}


ANSWERS: dict[str, Callable[[Any, dict[str, Any], Setting], dict[str, Any]]] = {
    "poses": pose_answer,
    "ik": ik_answer,
    "plans": plan_answer,
    "floors": floor_answer,
}


class Reference:
    """CaaP's class asked every question. Each case is its question, rounded as the reference
    keeps it before it is asked, so that the port can be asked the very same, and CaaP's answer
    in full."""

    def __init__(self, caap: ModuleType, setting: Setting, arms: dict[str, Any]) -> None:
        self.setting, self.arms = setting, arms
        self.kin = {name: kinematics(caap, arm) for name, arm in arms.items()}
        self.cases: dict[str, list[dict[str, Any]]] = {kind: [] for kind in ANSWERS}

    def _ask(self, kind: str, case: dict[str, Any], keep: bool = True) -> dict[str, Any]:
        answer = ANSWERS[kind](self.kin[case["arm"]], case, self.setting)
        if keep:
            self.cases[kind].append({**case, **answer})
        return answer

    def pose(self, name: str, arm: str, joints: Sequence[float]) -> None:
        self._ask("poses", {"name": name, "arm": arm, "joints": rounded(list(joints))})

    def ik(
        self,
        name: str,
        arm: str,
        target: Sequence[float],
        seed: Sequence[float],
        tilt: float | None = None,
    ) -> None:
        case = {"name": name, "arm": arm, "target": rounded(list(target))}
        self._ask("ik", {**case, "seed": rounded(list(seed)), "tilt_deg": rounded(tilt)})

    def plan(
        self,
        name: str,
        arm: str,
        waypoints: Sequence[Sequence[float]],
        start: Sequence[float],
        *,
        limits: str = "skills",
        speed_scale: float = 0.5,
        yaw_period: float | None = 90.0,
        open_pct: float = 100.0,
        closed_pct: float = 0.0,
        tilt: float | None = None,
        keep: bool = True,
    ) -> tuple[dict[str, Any], Any]:
        """The verdict and the trajectory, asked by default as Skills asks."""
        case = {
            "name": name,
            "arm": arm,
            "waypoints": [rounded(list(w)) for w in waypoints],
            "start": rounded(list(start)),
            "limits": limits,
            "speed_scale": rounded(speed_scale),
            "yaw_period_deg": rounded(yaw_period),
            "open_pct": rounded(open_pct),
            "closed_pct": rounded(closed_pct),
            "tilt_deg": rounded(tilt),
        }
        answer = self._ask("plans", case, keep)
        return answer["result"], answer["_traj"]

    def floor(
        self,
        name: str,
        arm: str,
        waypoints: Sequence[Sequence[float]],
        start: Sequence[float],
        *,
        limits: str = "config",
        speed_scale: float = 1.0,
    ) -> list[float] | None:
        """Each segment's shortest time, or None for a path refused for more than its speed."""
        case = {
            "name": name,
            "arm": arm,
            "waypoints": [rounded(list(w)) for w in waypoints],
            "start": rounded(list(start)),
            "limits": limits,
            "speed_scale": rounded(speed_scale),
        }
        per: list[float] | None = self._ask("floors", case).get("per_s")
        return per


def timed(path: Sequence[Sequence[float]], per: Sequence[float], scale: float) -> list[list[float]]:
    """`path` with each waypoint reached at `scale` times the shortest time to it."""
    times = np.cumsum([p * scale for p in per])
    return [[*w[:4], float(t), w[5]] for w, t in zip(path, times, strict=True)]


def poses_and_solves(ref: Reference, poses: dict[str, list[float]]) -> None:
    """Each arm at CaaP's four poses, at LOOK jittered as detect_cube's camera is, and at random
    inside the limits; then inverse kinematics on CaaP's test's targets and others, near and out
    of reach, straight and tilted."""
    lo = np.array([ref.setting.limits["skills"][j][0] for j in JOINTS])
    hi = np.array([ref.setting.limits["skills"][j][1] for j in JOINTS])
    home, look = poses["home"], poses["look"]
    rng = np.random.default_rng(SEED)
    for arm in ("config", "shifted"):
        for label in ("home", "look", "bowl", "check"):
            ref.pose(label, arm, poses[label])
        for k in range(3):  # each arm joint off by up to a degree
            jitter = np.append(rng.uniform(-1.0, 1.0, 5), 0.0)
            ref.pose(f"look jittered {k}", arm, (np.asarray(look) + jitter).tolist())
        for k in range(6 if arm == "config" else 3):
            ref.pose(f"random {k}", arm, rng.uniform(lo, hi).tolist())
    caaps = [(0.20, 0.0, 0.05, 0.0), (0.20, 0.06, 0.015, 20.0), (0.25, 0.10, 0.015, -30.0)]
    for k, target in enumerate([*caaps, (0.22, -0.08, 0.10, 0.0)]):
        ref.ik(f"caap test target {k}", "config", target, home)
    for k in range(10):
        aim = [rng.uniform(0.12, 0.30), rng.uniform(-0.15, 0.15), rng.uniform(0.015, 0.15)]
        aim.append(rng.uniform(-90.0, 90.0))
        ref.ik(f"random target {k}", "config", aim, home if k % 2 == 0 else look)
    ref.ik("straight down", "config", (0.20, 0.05, 0.05, 30.0), look, tilt=0.0)
    ref.ik("tilted 35", "config", (0.22, -0.04, 0.06, -20.0), home, tilt=35.0)
    ref.ik("out of reach", "config", (0.34, 0.24, 0.02, 0.0), look)
    ref.ik("far and high", "config", (0.35, -0.25, 0.25, 45.0), home)
    for k, target in enumerate([(0.20, 0.05, 0.07, 10.0), (0.18, -0.06, 0.03, -45.0)]):
        ref.ik(f"shifted target {k}", "shifted", target, look)
    turned = np.random.default_rng(SEED + 1)
    for label in ("home", "look", "bowl", "check"):
        ref.pose(label, "mirrored", poses[label])
    for k in range(2):
        ref.pose(f"random {k}", "mirrored", turned.uniform(lo, hi).tolist())
    for k, target in enumerate([(0.21, 0.06, 0.05, 30.0), (0.19, -0.05, 0.03, -15.0)]):
        ref.ik(f"mirrored target {k}", "mirrored", target, look)


def caaps_tests(ref: Reference, home: list[float], look: list[float]) -> None:
    """The plans of CaaP's tests/test_kinematics.py, on its settings: the configured limits and
    no yaw period, and its path timed around its shortest time, then closer in."""
    caap: dict[str, Any] = {"limits": "config", "speed_scale": 0.5, "yaw_period": None}
    hover, down = (0.20, 0.05, 0.07, -160.0), (0.20, 0.05, 0.02, -160.0)
    ref.plan("reach", "config", [(*hover, 2.0, 0), (*down, 3.0, 1)], look, **caap)
    ref.plan("too fast", "config", [(*hover, 2.0, 0), (*down, 2.1, 0)], look, **caap)
    ref.plan("below the table", "config", [(0.20, 0.05, 0.005, 0.0, 2.0, 0)], look, **caap)
    outside = [(0.20, 0.05, 0.07, 0.0, 2.0, 0), (0.60, 0.0, 0.07, 0.0, 4.0, 0)]
    ref.plan("outside the box", "config", outside, look, **caap)
    ref.plan("unreachable", "config", [(0.34, 0.24, 0.02, 0.0, 6.0, 0)], look, **caap)
    tight = {**caap, "limits": "tight_wrist_flex"}
    ref.plan("joint limit", "config", [(*down, 3.0, 0)], look, **tight)
    stuck = [(*hover, 2.0, 0), (0.20, 0.05, 0.05, -160.0, 2.0, 0)]
    ref.plan("time does not grow", "config", stuck, look, **caap)
    joints, _ = ref.kin["config"].ik(0.20, 0.05, 0.07, 0.0, home)
    here, start = ref.kin["config"].fk(joints), joints.tolist()
    ref.plan("gripper too fast", "config", [(*here, 0.1, 1)], start, **caap)
    ref.plan("gripper in time", "config", [(*here, 0.6, 1)], start, **caap)
    turn = [(0.20, 0.05, 0.07, 10.0, 2.0, 0)]
    ref.plan("yaw taken literally", "config", turn, look, **caap)
    by_period = {**caap, "yaw_period": 90.0}
    ref.plan("yaw by its period", "config", turn, look, **by_period)
    far_left = [(0.167, 0.101, 0.07, -26.9, 2.0, 0)]
    ref.plan("far left by its period", "config", far_left, look, **by_period)
    path = [(*hover, 1.0, 0), (*down, 1.0, 0)]
    per = ref.floor("caap test path", "config", path, look)
    assert per is not None
    full_speed = {**caap, "speed_scale": 1.0}
    for scale in (1.04, 1.0, 0.99, 0.98, 0.8):
        name = f"caap test path at {scale} of its floor"
        ref.plan(name, "config", timed(path, per, scale), look, **full_speed)


def shortest_times(ref: Reference, look: list[float]) -> None:
    """Shortest times, two of them refused, and a path planned around its own."""
    beyond = [(0.18, 0.04, 0.08, 20.0, 1.0, 0)]  # yaw 20 taken literally turns the roll too far
    ref.floor("beyond the roll's range", "config", beyond, look, limits="skills", speed_scale=0.5)
    three = [
        (0.18, 0.04, 0.08, -160.0, 1.0, 0),
        (0.18, 0.04, 0.02, -160.0, 1.0, 0),
        (0.22, -0.08, 0.09, -150.0, 1.0, 1),
    ]
    per = ref.floor("three waypoints", "config", three, look, limits="skills", speed_scale=0.5)
    assert per is not None
    for scale in (1.02, 1.0, 0.99, 0.97):
        name = f"three waypoints at {scale} of their floor"
        ref.plan(name, "config", timed(three, per, scale), look, yaw_period=None)
    path = [(0.20, 0.05, 0.07, -160.0, 1.0, 0), (0.20, 0.05, 0.02, -160.0, 1.0, 0)]
    ref.floor("shifted path", "shifted", path, look)
    hover = [(0.24, 0.09, 0.07, 70.0, 2.0, 0)]
    ref.floor("cube C hover", "config", hover, look, limits="skills", speed_scale=0.5)


def program(
    ref: Reference,
    name: str,
    arm: str,
    cube: tuple[float, float, float],
    speed_scale: float,
    params: dict[str, float],
    look: list[float],
    bowl: tuple[float, float],
) -> None:
    """The seed program's moves for one cube, a waypoint a plan, with move()'s retries, each from
    where the last one ended. The gripper a move starts from is what Skills plans from: 0 once
    it has closed on the cube, since it keeps squeezing at its last command, and the opening
    once it has opened."""
    x, y, yaw = cube
    bx, by = bowl
    p = params
    steps = [
        ("hover", (x, y, p["hover_z"], yaw, p["hover_s"], 0), None),
        ("descend", (x, y, p["grasp_z"], yaw, p["descend_s"], 0), None),
        ("lift", (x, y, p["lift_z"], yaw, p["lift_s"], 1), 0.0),
        ("transport", (bx, by, p["lift_z"], yaw, p["transport_s"], 1), None),
        ("lower", (bx, by, p["release_z"], yaw, p["lower_s"], 1), None),
        ("retreat", (bx, by, p["retreat_z"], yaw, p["retreat_s"], 0), p["open_width"]),
    ]
    start = list(look)
    for label, waypoint, grip in steps:
        if grip is not None:
            start = [*start[:5], grip]
        traj = None
        for factor in RETRIES:
            moved = [*waypoint[:4], waypoint[4] * factor, waypoint[5]]
            asked = f"{name} {label} x{factor}"
            res, traj = ref.plan(asked, arm, [moved], start, speed_scale=speed_scale)
            if res["ok"] or res["reason"] != "too_fast":
                break
        if traj is None:
            return  # the program gives up here
        start = traj.q_deg[-1].tolist()
    ref.floor(f"{name} hover", arm, [steps[0][1]], look, limits="skills", speed_scale=speed_scale)


def edge(
    ref: Reference,
    name: str,
    arm: str,
    waypoint: Sequence[float],
    start: list[float],
    *,
    yaw_period: float | None = 90.0,
    limits: str = "skills",
) -> None:
    """One move at a millionth of speed scale either side of too_fast, and at the fewest whole
    ticks that pass at speed scale 0.5 and at one tick fewer."""
    asked: dict[str, Any] = {"yaw_period": yaw_period, "limits": limits}
    _, traj = ref.plan(name, arm, [waypoint], start, speed_scale=1000.0, keep=False, **asked)
    assert traj is not None, name
    vmax, dt = ref.setting.vmax_deg_s, ref.setting.dt_s
    path = np.vstack([np.asarray(start, dtype=float)[None, :], traj.q_deg])
    peak = float((np.abs(np.diff(path, axis=0)) / dt)[:, :5].max())
    for hair in (1.0 - 1e-6, 1.0 + 1e-6):
        scale = peak / (vmax * TOO_FAST) * hair
        side = f"{name}, speed scale {hair} of the edge"
        res, _ = ref.plan(side, arm, [waypoint], start, speed_scale=scale, **asked)
        assert res["ok"] == (hair > 1.0), (side, res)

    def passes(ticks: int) -> bool:
        moved = [*waypoint[:4], ticks * dt, waypoint[5]]
        res, _ = ref.plan("probe", arm, [moved], start, keep=False, **asked)
        assert res["ok"] or res["reason"] == "too_fast", (name, ticks, res)
        return bool(res["ok"])

    ticks = max(2, int(np.ceil(round(waypoint[4] / dt) * peak / (vmax * 0.5 * TOO_FAST))))
    for _ in range(200):
        if not passes(ticks):
            ticks += 1
        elif passes(ticks - 1):
            ticks -= 1
        else:
            break
    else:
        raise RuntimeError(f"no edge found for {name}")
    for n in (ticks - 1, ticks):
        moved = [*waypoint[:4], n * dt, waypoint[5]]
        ref.plan(f"{name}, {n} ticks at speed scale 0.5", arm, [moved], start, **asked)


def ask_everything(
    ref: Reference,
    poses: dict[str, list[float]],
    params: dict[str, float],
    bowl: tuple[float, float],
) -> None:
    home, look = poses["home"], poses["look"]
    poses_and_solves(ref, poses)
    caaps_tests(ref, home, look)
    shortest_times(ref, look)
    for name, arm, cube, scale in (
        ("cube A", "config", (0.20, 0.06, 15.0), 0.5),
        ("cube B", "config", (0.17, 0.03, -40.0), 1.0),
        ("cube D, slow arm", "config", (0.21, -0.02, 35.0), 0.2),  # too_fast, then the retries
        ("cube E, shifted arm", "shifted", (0.19, 0.05, -10.0), 0.5),
        ("cube F, mirrored arm", "mirrored", (0.20, 0.04, 20.0), 0.5),
    ):
        program(ref, name, arm, cube, scale, params, look, bowl)
    edge(ref, "hover from look", "config", (0.20, 0.06, 0.07, 15.0, 1.0, 0), look)
    away = [-5.0, -20.0, 40.0, 60.0, -75.0, 100.0]
    edge(ref, "transport", "config", (0.22, -0.08, 0.08, 15.0, 1.0, 0), away)
    above = [-10.0, -45.0, 30.0, 85.0, -130.0, 100.0]
    edge(ref, "descend", "config", (0.17, 0.03, 0.016, -40.0, 0.5, 0), above)
    turn = (0.20, 0.05, 0.07, 10.0, 1.0, 0)
    edge(ref, "turn the wrist", "config", turn, look, yaw_period=None, limits="config")
    edge(ref, "shifted arm", "shifted", (0.19, 0.05, 0.07, -10.0, 1.0, 0), look)
    # Skills' other calls: move_to and its kin keep the gripper where it is, and once a program
    # has called open_gripper(80) a move that opens the gripper opens it to 80. The planner also
    # takes a tilt, which no program asks for
    holding = [*look[:5], 37.0]
    kept = [(0.20, 0.05, 0.07, 15.0, 2.0, 0)]
    ref.plan("the gripper kept at 37", "config", kept, holding, open_pct=37.0, closed_pct=37.0)
    shut = [*look[:5], 0.0]
    opening = [(0.20, 0.05, 0.07, 15.0, 2.0, 0)]
    ref.plan("opening to 80 after open_gripper(80)", "config", opening, shut, open_pct=80.0)
    ref.plan("tilted 10", "config", [(0.20, 0.05, 0.05, -20.0, 2.0, 0)], look, tilt=10.0)
    ref.plan("tilted 30", "config", [(0.22, -0.03, 0.06, 25.0, 2.0, 0)], look, tilt=30.0)


def compare(ref: Reference, port: ModuleType) -> int:
    """Ask the port every question the reference holds, and say how far its answers are."""
    kin = {name: kinematics(port, arm) for name, arm in ref.arms.items()}
    worst: dict[str, tuple[float, str]] = {}
    differ: list[str] = []

    def note(what: str, name: str, got: Any, want: Any, wrap: bool = False) -> None:
        gap = np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float))
        if wrap:  # a yaw: -180 and 180 degrees are one heading
            gap = np.abs((gap + 180.0) % 360.0 - 180.0)
        size = float(gap.max()) if gap.size else 0.0
        if what not in worst or size > worst[what][0]:
            worst[what] = (size, name)

    for kind, cases in ref.cases.items():
        for case in cases:
            name = f"{case['arm']}: {case['name']}"
            got = ANSWERS[kind](kin[case["arm"]], case, ref.setting)
            if kind == "poses":
                note("pose: fk position", name, got["fk"][:3], case["fk"][:3])
                note("pose: fk yaw", name, got["fk"][3], case["fk"][3], wrap=True)
                for key in ("tilt_deg", "tcp_pos", "tcp_rot", "camera_pos", "camera_rot"):
                    note(f"pose: {key}", name, got[key], case[key])
            elif kind == "ik":
                note("ik: joints", name, got["joints"], case["joints"])
                note("ik: err_m", name, got["err_m"], case["err_m"])
            elif kind == "plans":
                mine, caaps = got["result"], case["result"]
                fields = ("ok", "reason", "step", "joint", "detail")
                if [mine[key] for key in fields] != [caaps[key] for key in fields]:
                    differ.append(f"{name}: the port says {mine}, CaaP {caaps}")
                note("plan: duration_s", name, mine["duration_s"], caaps["duration_s"])
                if ("trajectory" in got) != ("trajectory" in case):
                    differ.append(f"{name}: one of the two has a trajectory")
                elif "trajectory" in got:
                    a, b = got["trajectory"], case["trajectory"]
                    if (a["n"], a["seg_counts"]) != (b["n"], b["seg_counts"]):
                        differ.append(f"{name}: {a['n']} ticks {a['seg_counts']} for {b['n']}")
                        continue
                    for key in ("duration_s", "floor_s", "peak_deg_s", "q_deg"):
                        note(f"plan: {key}", name, a[key], b[key])
            elif "error" in got or "error" in case:
                if got.get("error") != case.get("error"):
                    differ.append(f"{name}: the port says {got}, CaaP {case.get('error')}")
            else:
                note("floor: total_s", name, got["total_s"], case["total_s"])
                note("floor: per_s", name, got["per_s"], case["per_s"])
    counts = {kind: len(cases) for kind, cases in ref.cases.items()}
    verdicts: dict[str, int] = {}
    for case in ref.cases["plans"]:
        verdict = case["result"]["reason"] or "ok"
        verdicts[verdict] = verdicts.get(verdict, 0) + 1
    print(f"asked {counts}; the plans' verdicts {verdicts}")
    for what, (size, name) in sorted(worst.items()):
        print(f"{what:22} {size:9.3g}   {name}{'' if size <= LIMIT else '   OVER THE LIMIT'}")
    print(f"{len(differ)} verdicts or refusals differ")
    for line in differ:
        print(f"  {line}")
    return 1 if differ or any(size > LIMIT for size, _ in worst.values()) else 0


def write_reference(ref: Reference, head: dict[str, Any]) -> None:
    """A line a case, the answers to `DIGITS` digits, so that a change reads as a diff."""
    lines = ["{", *(f"  {json.dumps(key)}: {json.dumps(value)}," for key, value in head.items())]
    for n, (kind, cases) in enumerate(ref.cases.items()):
        kept = [{key: value for key, value in case.items() if key != "_traj"} for case in cases]
        lines.append(f"  {json.dumps(kind)}: [")
        lines.append(",\n".join(f"    {json.dumps(rounded(case))}" for case in kept))
        lines.append("  ]," if n < len(ref.cases) - 1 else "  ]")
    lines.append("}")
    with REFERENCE.open("w", encoding="utf-8", newline="") as out:
        out.write("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("caap", type=Path, help="a CaaP checkout")
    parser.add_argument("--reference", action="store_true", help="rewrite the reference")
    args = parser.parse_args(argv)
    sys.path[:0] = [str(args.caap.resolve()), str(REPO / "caap" / "src")]
    caap = importlib.import_module("caap.kinematics")
    skills = importlib.import_module("caap.skills")
    seed_program = importlib.import_module("policies.seed_policy")
    port = importlib.import_module("roboglot_caap.so101.kinematics")
    cfg = skills.load_config()
    control = cfg["control"]
    config = {name: [float(v) for v in pair] for name, pair in cfg["limits"].items()}
    margin = float(control.get("plan_margin_deg", 5.0))  # Skills narrows the arm's limits by it
    narrowed = {
        name: pair if name == "gripper" else [pair[0] + margin, pair[1] - margin]
        for name, pair in config.items()
    }
    setting = Setting(
        limits={
            "config": config,
            "skills": narrowed,
            "tight_wrist_flex": {**config, "wrist_flex": [-20.0, 20.0]},  # CaaP's test's
        },
        workspace={axis: [float(v) for v in pair] for axis, pair in cfg["workspace"].items()},
        vmax_deg_s=float(control["vmax_deg_s"]),
        dt_s=1.0 / float(control["hz"]),
    )
    joint_map = caap.JointMap.from_config(cfg)
    tcp = (cfg.get("tcp") or {}).get("offset_m") or (0.0, 0.0, 0.0)
    configured = {
        "sign": [float(v) for v in joint_map.sign],
        "offset_deg": [float(v) for v in joint_map.offset_deg],
        "tcp_offset_m": [float(v) for v in tcp],
    }
    ref = Reference(caap, setting, {"config": configured, **ARMS})
    poses = {name: [float(v) for v in pose] for name, pose in skills.DEFAULT_POSES.items()}
    params = {key: float(value) for key, value in seed_program.PARAMS.items()}
    bx, by = (float(v) for v in cfg["scene"]["bowl_xy"])
    ask_everything(ref, poses, params, (bx, by))
    if not args.reference:
        return compare(ref, port)
    git = ["git", "-C", str(args.caap), "rev-parse", "HEAD"]
    commit = subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()
    head = {
        "about": (
            "What CaaP's own Kinematics class answered (caap/kinematics.py at caap_commit, on "
            "MuJoCo and MuJoCo Menagerie's description of the SO-101): poses, inverse kinematics, "
            "plans with their refusals, and shortest times, each with the question it was asked. "
            "Written by scripts/caap_kinematics_check.py --reference on CaaP's own interpreter; "
            "tests/test_caap_kinematics_reference.py asks roboglot_caap.so101.kinematics the "
            f"same. Numbers to {DIGITS} significant digits, a trajectory as {ROWS} of its rows."
        ),
        "caap_commit": commit,
        "mujoco": version("mujoco"),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "written": datetime.date.today().isoformat(),
        "vmax_deg_s": setting.vmax_deg_s,
        "dt_s": setting.dt_s,
        "workspace": setting.workspace,
        "limits": setting.limits,
        "arms": ref.arms,
    }
    write_reference(ref, head)
    print(f"wrote {REFERENCE.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
