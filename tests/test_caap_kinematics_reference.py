"""CaaP's planner, ported, against the answers CaaP's own class gave, read from a file.

`roboglot_caap.so101.kinematics` is CaaP's `caap/kinematics.py` with its MuJoCo calls swapped for
`roboglot_caap.so101.chain`. `tests/test_caap_kinematics.py` is CaaP's own tests of it; this holds
the port to what CaaP's class answered. `scripts/caap_kinematics_check.py`, run on CaaP's own
interpreter at the commit the file names, asked CaaP's `Kinematics` about poses, inverse
kinematics, plans and the shortest time a path takes, and wrote the questions and the answers to
`tests/golden/caap_kinematics_reference.json`. Here the port answers the same questions from the
same numbers. CaaP's frozen programs read a refusal's reason, step and joint, retry on too_fast
and log the rest, so a refusal has to be the same to the letter, and some plans sit a hair either
side of a too_fast refusal on purpose. The questions are CaaP's tests', its seed program's and
others like them. Where CaaP's own answer turns on the last bits of a double, as at a singular
pose of the arm, no port can be held to it, and the script says which questions those are.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from roboglot_caap.so101 import kinematics as K
from roboglot_caap.so101.skills import load_config
from roboglot_caap.so101.types import PlanResult

REPO = Path(__file__).resolve().parents[1]
REFERENCE: dict[str, Any] = json.loads(
    (REPO / "tests" / "golden" / "caap_kinematics_reference.json").read_text(encoding="utf-8")
)
POSES: list[dict[str, Any]] = REFERENCE["poses"]
IK: list[dict[str, Any]] = REFERENCE["ik"]
PLANS: list[dict[str, Any]] = REFERENCE["plans"]
FLOORS: list[dict[str, Any]] = REFERENCE["floors"]

ATOL = 1e-9
"""How near CaaP's answers the port has to be, in degrees, metres, seconds, degrees per second or
a rotation's entries alike. The file keeps thirteen significant digits, 5e-11 at worst for any
number in it. Asked the same questions in one process when the file was written, the port and
CaaP's class differed by 6.4e-12 deg/s at most in a peak joint speed, 5.3e-13 degrees in a joint
angle and 1.1e-16 m in a position, so this leaves room for the file's rounding and for another
platform's last bits."""


def _kinematics(arm: str) -> K.Kinematics:
    """The arm the case names: CaaP's configuration, or one with a joint map and a TCP offset."""
    spec = REFERENCE["arms"][arm]
    joint_map = K.JointMap(sign=tuple(spec["sign"]), offset_deg=tuple(spec["offset_deg"]))
    return K.Kinematics(joint_map, spec["tcp_offset_m"])


def _close(actual: Any, expected: Any) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=0.0, atol=ATOL
    )


def _yaw_close(actual: float, expected: float) -> None:
    """A yaw to the same tolerance the short way round: -180 and 180 degrees are one heading."""
    assert abs((actual - expected + 180.0) % 360.0 - 180.0) <= ATOL, (actual, expected)


def _id(case: dict[str, Any]) -> str:
    return f"{case['arm']}: {case['name']}"


def _plan(case: dict[str, Any]) -> tuple[PlanResult, K.Trajectory | None]:
    return _kinematics(case["arm"]).plan_waypoints(
        case["waypoints"],
        case["start"],
        REFERENCE["limits"][case["limits"]],
        REFERENCE["vmax_deg_s"],
        case["speed_scale"],
        REFERENCE["dt_s"],
        workspace=REFERENCE["workspace"],
        open_pct=case["open_pct"],
        closed_pct=case["closed_pct"],
        tilt_deg=case["tilt_deg"],
        yaw_period_deg=case["yaw_period_deg"],
    )


def _floor(case: dict[str, Any]) -> tuple[float, list[float]]:
    return _kinematics(case["arm"]).min_feasible_duration(
        case["waypoints"],
        case["start"],
        REFERENCE["limits"][case["limits"]],
        REFERENCE["vmax_deg_s"],
        case["speed_scale"],
        REFERENCE["dt_s"],
        workspace=REFERENCE["workspace"],
    )


def test_the_reference_asked_with_this_configuration() -> None:
    """The file's limits, workspace, speeds and arm are config/so101.yaml's, the limits narrowed
    as Skills narrows them, so the port is asked what CaaP's programs ask it."""
    cfg = load_config()
    limits = {name: [float(v) for v in pair] for name, pair in cfg["limits"].items()}
    assert REFERENCE["limits"]["config"] == limits
    margin = float(cfg["control"].get("plan_margin_deg", 5.0))
    narrowed = {
        name: [lo, hi] if name == "gripper" else [lo + margin, hi - margin]
        for name, (lo, hi) in limits.items()
    }
    assert REFERENCE["limits"]["skills"] == narrowed
    workspace = {axis: [float(v) for v in pair] for axis, pair in cfg["workspace"].items()}
    assert REFERENCE["workspace"] == workspace
    assert REFERENCE["vmax_deg_s"] == float(cfg["control"]["vmax_deg_s"])
    assert REFERENCE["dt_s"] == 1.0 / float(cfg["control"]["hz"])
    arm, joint_map = REFERENCE["arms"]["config"], K.JointMap.from_config(cfg)
    assert (tuple(arm["sign"]), tuple(arm["offset_deg"])) == (joint_map.sign, joint_map.offset_deg)
    assert arm["tcp_offset_m"] == [float(v) for v in cfg["tcp"]["offset_m"]]


def test_the_reference_has_every_refusal_and_both_sides_of_too_fast() -> None:
    """A file written again has to keep what it is for: each of the four refusals, and plans that
    differ by a hair of speed scale, or by a tick, and fall either side of too_fast."""
    verdicts = {case["result"]["reason"] or "ok" for case in PLANS}
    assert verdicts == {"ok", "too_fast", "workspace", "unreachable", "joint_limit"}
    edges: defaultdict[str, list[str]] = defaultdict(list)
    for case in PLANS:
        name = case["name"]
        if name.endswith(" of the edge") or " ticks at speed scale " in name:
            edges[name.split(", ")[0]].append(case["result"]["reason"] or "ok")
    assert len(edges) >= 4
    for verdicts_at_edge in edges.values():
        assert sorted(verdicts_at_edge) == ["ok", "ok", "too_fast", "too_fast"]


@pytest.mark.parametrize("case", POSES, ids=_id)
def test_poses_are_caaps(case: dict[str, Any]) -> None:
    kin, joints = _kinematics(case["arm"]), case["joints"]
    x, y, z, yaw = kin.fk(joints)
    _close((x, y, z), case["fk"][:3])
    _yaw_close(yaw, case["fk"][3])
    _close(kin.tilt_deg(joints), case["tilt_deg"])
    tcp_pos, tcp_rot = kin.tcp_pose(joints)
    _close(tcp_pos, case["tcp_pos"])
    _close(tcp_rot, case["tcp_rot"])
    camera_pos, camera_rot = kin.camera_pose(joints)
    _close(camera_pos, case["camera_pos"])
    _close(camera_rot, case["camera_rot"])


@pytest.mark.parametrize("case", IK, ids=_id)
def test_inverse_kinematics_is_caaps(case: dict[str, Any]) -> None:
    kin = _kinematics(case["arm"])
    joints, err = kin.ik(*case["target"], case["seed"], tilt_deg=case["tilt_deg"])
    _close(joints, case["joints"])
    _close(err, case["err_m"])


@pytest.mark.parametrize("case", PLANS, ids=_id)
def test_plans_and_refusals_are_caaps(case: dict[str, Any]) -> None:
    res, traj = _plan(case)
    want = case["result"]
    assert (res.ok, res.reason, res.step, res.joint, res.detail) == (
        want["ok"],
        want["reason"],
        want["step"],
        want["joint"],
        want["detail"],
    )
    _close(res.duration_s, want["duration_s"])
    if "trajectory" not in case:
        assert traj is None
        return
    assert traj is not None
    expected = case["trajectory"]
    assert len(traj.q_deg) == expected["n"]
    assert np.bincount(traj.seg).tolist() == expected["seg_counts"]
    _close(traj.duration_s, expected["duration_s"])
    _close(traj.floor_s, expected["floor_s"])
    path = np.vstack([K.as_array(case["start"])[None, :], traj.q_deg])
    speeds = np.abs(np.diff(path, axis=0)) / REFERENCE["dt_s"]
    _close(speeds.max(axis=0), expected["peak_deg_s"])
    _close(traj.q_deg[expected["rows"]], expected["q_deg"])


@pytest.mark.parametrize("case", FLOORS, ids=_id)
def test_shortest_times_are_caaps(case: dict[str, Any]) -> None:
    if "error" in case:
        with pytest.raises(ValueError) as refused:
            _floor(case)
        assert str(refused.value) == case["error"]
        return
    total, per = _floor(case)
    _close(total, case["total_s"])
    _close(per, case["per_s"])
