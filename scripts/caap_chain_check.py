"""Hold the SO-101 chain in `roboglot_caap.so101.chain` to MuJoCo on the arm's own description.

The chain is a table of numbers read off MuJoCo Menagerie's SO-101 description and the
kinematics that walk it, so that CaaP's planner runs without MuJoCo and Roboglot commits no
upstream asset (CONTRIBUTING.md). This is where the chain meets MuJoCo, so it runs only where
MuJoCo can read the description: an environment with `mujoco` installed and the description's
`so101.xml`, with its `assets/` folder, on disk. No CI job has the description, so this is a
script rather than a test, which would skip on every run CI makes, and `tests/test_caap_chain.py`
holds the chain to the reference this writes.

    uv pip install mujoco                                 # into the environment, no pyproject
    python scripts/caap_chain_check.py PATH               # the largest error of each output
    python scripts/caap_chain_check.py PATH --table       # the numbers, as chain.py holds them
    python scripts/caap_chain_check.py PATH --reference   # rewrite the committed reference

PATH is the description's `so101.xml`: Menagerie's `robotstudio_so101/so101.xml` at the commit
chain.py names, or CaaP's copy of it. The comparison exits 1 when a number in the table is not
the compiled one bit for bit, or when an output strays further than `LIMIT` from MuJoCo's. Both
compute in doubles, so they agree to float rounding, and anything larger is a bug to find.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "caap" / "src"))  # the chain in this checkout, not an installed one

from roboglot_caap.so101 import chain  # noqa: E402

REFERENCE = REPO / "tests" / "golden" / "caap_chain_reference.json"
LIMIT = 1e-12
"""The largest error the comparison lets pass, in metres or in a rotation's or a Jacobian's
entries: about 500 times the largest difference the two have shown, a few last bits of a
double."""

SEED = 20261217
CASES = 50
"""How many configurations the reference keeps: the zero pose, every joint at its lower limit,
every joint at its upper one, and random ones inside the ranges."""

CAAP_HALF_THICKNESSES = 0.002
"""The two pads' half thicknesses added up, as CaaP's `backend_sim.py` subtracts them from its gap
(line 246)."""


class Arm:
    """The compiled description in MuJoCo, asked what chain.py answers with the calls CaaP made."""

    def __init__(self, path: Path) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(self.m)
        self.gripper = self._id(mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.site = self._id(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.camera = self._id(mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.joints = [self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in chain.HINGES]
        self.qpos = [int(self.m.jnt_qposadr[j]) for j in self.joints]
        self.dofs = [int(self.m.jnt_dofadr[j]) for j in self.joints[: len(chain.ARM)]]
        self.fixed_pad = self._id(mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_box4")
        self.moving_pad = self._id(mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_box2")

    def _id(self, kind: Any, name: str) -> int:
        found = int(mujoco.mj_name2id(self.m, kind, name))
        if found < 0:
            raise SystemExit(f"the description has no {name}")
        return found

    def name(self, kind: Any, index: int) -> str:
        return str(mujoco.mj_id2name(self.m, kind, index))

    def ranges(self) -> chain.Floats:
        return np.array([self.m.jnt_range[j] for j in self.joints])

    def outputs(self, q: chain.Floats, offset: chain.Floats) -> dict[str, Any]:
        """Every output chain.py has, from MuJoCo, for six joint angles and a point given in
        `gripperframe`'s frame: forward kinematics, the point, its Jacobian over the arm's
        columns, the site, the camera, and CaaP's jaw gap (backend_sim.py, lines 238 to 246)."""
        m, d = self.m, self.d
        for adr, angle in zip(self.qpos, q, strict=True):
            d.qpos[adr] = angle
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        site_rot = np.zeros(9)
        mujoco.mju_quat2Mat(site_rot, m.site_quat[self.site])
        local = m.site_pos[self.site] + site_rot.reshape(3, 3) @ offset
        pos = d.xpos[self.gripper].copy()
        rot = d.xmat[self.gripper].reshape(3, 3).copy()
        at = pos + rot @ local
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, jacr, at, self.gripper)
        fixed = rot.T @ (d.geom_xpos[self.fixed_pad] - pos)
        moving = rot.T @ (d.geom_xpos[self.moving_pad] - pos)
        return {
            "local": local,
            "gripper_pos": pos,
            "gripper_rot": rot,
            "point": at,
            "jacp": jacp[:, self.dofs],
            "jacr": jacr[:, self.dofs],
            "site_pos": d.site_xpos[self.site].copy(),
            "site_rot": d.site_xmat[self.site].reshape(3, 3).copy(),
            "camera_pos": d.cam_xpos[self.camera].copy(),
            "camera_rot": d.cam_xmat[self.camera].reshape(3, 3).copy(),
            "jaw_gap": float(moving[0] - fixed[0]) - CAAP_HALF_THICKNESSES,
        }

    def jaw_gap(self, gripper: float) -> float:
        offset = np.zeros(3)
        q = np.zeros(len(chain.HINGES))
        q[-1] = gripper
        return float(self.outputs(q, offset)["jaw_gap"])


def chain_outputs(q: chain.Floats, offset: chain.Floats, local: chain.Floats) -> dict[str, Any]:
    """The same outputs from chain.py, the point and its Jacobian at MuJoCo's `local` so that an
    error in `site_point` is counted once, against `local`, and not again in each of them."""
    arm = q[: len(chain.ARM)]
    pos, rot = chain.forward(arm)
    jacp, jacr = chain.jacobian(arm, local)
    site_pos, site_rot = chain.site_pose(arm)
    camera_pos, camera_rot = chain.camera_pose(arm)
    return {
        "local": chain.site_point(offset),
        "gripper_pos": pos,
        "gripper_rot": rot,
        "point": chain.point(arm, local),
        "jacp": jacp,
        "jacr": jacr,
        "site_pos": site_pos,
        "site_rot": site_rot,
        "camera_pos": camera_pos,
        "camera_rot": camera_rot,
        "jaw_gap": chain.jaw_gap(float(q[-1])),
    }


OUTPUTS = {
    "gripper_pos": "the gripper body's position, m",
    "gripper_rot": "the gripper body's rotation",
    "local": "site_point: the offset on the body, m",
    "point": "a point on the gripper body, m",
    "jacp": "its Jacobian, positional, m/rad",
    "jacr": "its Jacobian, rotational, 1/rad",
    "site_pos": "gripperframe's position, m",
    "site_rot": "gripperframe's rotation",
    "camera_pos": "wrist_cam's position, m",
    "camera_rot": "wrist_cam's rotation",
    "jaw_gap": "the jaw pads' gap, m",
}


def configurations(arm: Arm, count: int, seed: int) -> list[tuple[chain.Floats, chain.Floats]]:
    """Joint angles inside the ranges, each with a point in `gripperframe`'s frame: the zero
    pose and both ends of every range first, then random ones. Both are rounded to twelve
    significant digits before MuJoCo sees them, so the reference stores what MuJoCo was given."""
    lo, hi = arm.ranges().T
    rng = np.random.default_rng(seed)
    angles = [np.zeros(len(lo)), lo.copy(), hi.copy()]
    angles += [rng.uniform(lo, hi) for _ in range(count - len(angles))]
    offsets = [rng.uniform(-0.06, 0.06, 3) for _ in angles]
    return [(_round(q), _round(offset)) for q, offset in zip(angles, offsets, strict=True)]


def _round(values: Any) -> Any:
    """Twelve significant digits: a thousand times finer than the tolerance the reference serves."""
    if isinstance(values, float | np.floating):
        return float(f"{float(values):.12g}")
    return np.vectorize(lambda value: float(f"{value:.12g}"))(np.asarray(values, dtype=float))


def table_differences(arm: Arm) -> list[str]:
    """Every number of chain.py's table the compiled description holds otherwise, and every way
    its shape differs from what the functions assume, as one line each."""
    m, said = arm.m, []
    body, joint = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT

    def same(what: str, ours: Sequence[float], theirs: Any) -> None:
        theirs = [float(v) for v in theirs]
        if list(ours) != theirs:
            said.append(f"{what}: chain.py has {list(ours)}, the description {theirs}")

    names = [arm.name(body, b) for b in range(1, m.nbody)]
    if names != list(chain.BODIES):
        said.append(f"bodies: chain.py has {list(chain.BODIES)}, the description {names}")
    for b, name in enumerate(names, start=1):
        if name not in chain.BODIES:
            continue
        row = chain.BODIES[name]
        parent = arm.name(body, int(m.body_parentid[b]))
        if row.parent != parent:
            said.append(f"{name}'s parent: chain.py has {row.parent}, the description {parent}")
        same(f"{name}'s body_pos", row.pos, m.body_pos[b])
        same(f"{name}'s body_quat", row.quat, m.body_quat[b])
    names = [arm.name(joint, j) for j in range(m.njnt)]
    if names != list(chain.HINGES):
        said.append(f"joints: chain.py has {list(chain.HINGES)}, the description {names}")
    for name, j in zip(chain.HINGES, arm.joints, strict=True):
        hinge = chain.HINGES[name]
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            said.append(f"{name} is no hinge")
        if arm.name(body, int(m.jnt_bodyid[j])) != hinge.body:
            said.append(f"{name} turns {arm.name(body, int(m.jnt_bodyid[j]))}, not {hinge.body}")
        same(f"{name}'s jnt_axis", hinge.axis, m.jnt_axis[j])
        same(f"{name}'s jnt_pos", hinge.pos, m.jnt_pos[j])
        same(f"{name}'s jnt_range", hinge.range, m.jnt_range[j])
        if float(m.qpos0[m.jnt_qposadr[j]]) != 0.0:
            said.append(f"{name}'s angle counts from {float(m.qpos0[m.jnt_qposadr[j]])}, not 0")
    site, camera = arm.site, arm.camera
    if arm.name(body, int(m.site_bodyid[site])) != chain.SITE.body:
        said.append("gripperframe sits on another body")
    same("gripperframe's site_pos", chain.SITE.pos, m.site_pos[site])
    same("gripperframe's site_quat", chain.SITE.quat, m.site_quat[site])
    if arm.name(body, int(m.cam_bodyid[camera])) != chain.CAMERA.body:
        said.append("wrist_cam sits on another body")
    same("wrist_cam's cam_pos", chain.CAMERA.pos, m.cam_pos[camera])
    same("wrist_cam's cam_quat", chain.CAMERA.quat, m.cam_quat[camera])
    same("wrist_cam's cam_fovy", [chain.CAMERA_FOVY_DEG], [m.cam_fovy[camera]])
    if int(m.cam_mode[camera]) != int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED):
        said.append("wrist_cam does not ride fixed on its body")
    if int(getattr(m, "cam_projection", [0])[camera]) != 0:
        said.append("wrist_cam is no perspective camera")
    if any(float(v) for v in getattr(m, "cam_sensorsize", np.zeros((m.ncam, 2)))[camera]):
        said.append("wrist_cam has a sensor size, so its field of view is not cam_fovy alone")
    for name, pad in chain.PADS.items():
        g = arm._id(mujoco.mjtObj.mjOBJ_GEOM, name)
        if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            said.append(f"{name} is no box")
        if arm.name(body, int(m.geom_bodyid[g])) != pad.body:
            said.append(f"{name} sits on another body")
        same(f"{name}'s geom_pos", pad.pos, m.geom_pos[g])
        same(f"{name}'s geom_quat", pad.quat, m.geom_quat[g])
        same(f"{name}'s geom_size", pad.size, m.geom_size[g])
    return said


def hold_angle(gap: Callable[[float], float], lo: float, cube_m: float = 0.03) -> float:
    """CaaP's search for the angle at which its jaws stop on a cube (backend_sim.py, lines 248
    to 256), on either gap."""
    hi, target = 1.0, cube_m + 0.0005
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if gap(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def table_numbers() -> list[float]:
    """Every number of chain.py's table, row by row."""
    rows = [*chain.BODIES.values(), *chain.HINGES.values(), chain.SITE, chain.CAMERA]
    rows += chain.PADS.values()
    numbers = [v for row in rows for field in row if isinstance(field, tuple) for v in field]
    return [*numbers, chain.CAMERA_FOVY_DEG]


def compare(arm: Arm, count: int, seed: int) -> int:
    said = table_differences(arm)
    print(
        f"the table, {len(table_numbers())} numbers:",
        "; ".join(said) or "each the compiled one, bit for bit",
    )
    largest = dict.fromkeys(OUTPUTS, 0.0)
    for q, offset in configurations(arm, count, seed):
        theirs = arm.outputs(q, offset)
        ours = chain_outputs(q, offset, theirs["local"])
        for key in OUTPUTS:
            error = float(np.max(np.abs(np.asarray(ours[key]) - np.asarray(theirs[key]))))
            largest[key] = max(largest[key], error)
    print(f"{count} configurations inside the joints' ranges, seed {seed}, largest |error|:")
    for key, what in OUTPUTS.items():
        print(f"  {what:<40} {largest[key]:.1e}")
    lo = float(arm.ranges()[-1, 0])
    theirs_hold, ours_hold = hold_angle(arm.jaw_gap, lo), hold_angle(chain.jaw_gap, lo)
    error = abs(ours_hold - theirs_hold)
    print(
        f"  {'the hold angle for a 30 mm cube, rad':<40} {error:.1e}"
        f" (MuJoCo's gap {theirs_hold!r}, chain.py's {ours_hold!r})"
    )
    worst = max([*largest.values(), error])
    if said or worst > LIMIT:
        print(f"FAILED: the table differs, or an error is above {LIMIT:g}")
        return 1
    print(f"every output within {LIMIT:g} of MuJoCo's")
    return 0


def _vec(values: Any) -> str:
    return "(" + ", ".join(repr(float(v)) for v in values) + ")"


def table(arm: Arm) -> str:
    """The table as the compiled description holds it, in chain.py's own words."""
    m, body = arm.m, mujoco.mjtObj.mjOBJ_BODY
    lines = ["BODIES = {"]
    for b in range(1, m.nbody):
        parent = arm.name(body, int(m.body_parentid[b]))
        lines.append(
            f'    "{arm.name(body, b)}": Body("{parent}", {_vec(m.body_pos[b])},'
            f" {_vec(m.body_quat[b])}),"
        )
    lines += ["}", "HINGES = {"]
    for j in range(m.njnt):
        lines.append(
            f'    "{arm.name(mujoco.mjtObj.mjOBJ_JOINT, j)}": Hinge('
            f'"{arm.name(body, int(m.jnt_bodyid[j]))}", {_vec(m.jnt_axis[j])},'
            f" {_vec(m.jnt_pos[j])}, {_vec(m.jnt_range[j])}),"
        )
    s, c = arm.site, arm.camera
    lines += [
        "}",
        f'SITE = Frame("{arm.name(body, int(m.site_bodyid[s]))}", {_vec(m.site_pos[s])},'
        f" {_vec(m.site_quat[s])})",
        f'CAMERA = Frame("{arm.name(body, int(m.cam_bodyid[c]))}", {_vec(m.cam_pos[c])},'
        f" {_vec(m.cam_quat[c])})",
        f"CAMERA_FOVY_DEG = {float(m.cam_fovy[c])!r}",
        "PADS = {",
    ]
    for name in chain.PADS:
        g = arm._id(mujoco.mjtObj.mjOBJ_GEOM, name)
        lines.append(
            f'    "{name}": Pad("{arm.name(body, int(m.geom_bodyid[g]))}", {_vec(m.geom_pos[g])},'
            f" {_vec(m.geom_quat[g])}, {_vec(m.geom_size[g])}),"
        )
    return "\n".join([*lines, "}"])


def _listed(value: Any) -> Any:
    return np.asarray(_round(np.asarray(value, dtype=float))).tolist()


def reference(arm: Arm, path: Path, seed: int) -> dict[str, Any]:
    cases = []
    for q, offset in configurations(arm, CASES, seed):
        outputs = arm.outputs(q, offset)
        case = {"q": q.tolist(), "offset": offset.tolist()}
        case.update({key: _listed(value) for key, value in outputs.items()})
        cases.append(case)
    return {
        "about": (
            "MuJoCo's own outputs for roboglot_caap.so101.chain, which tests/test_caap_chain.py "
            "holds it to. Written by scripts/caap_chain_check.py --reference: regenerate only on "
            "purpose, and say why in the commit."
        ),
        "mujoco": mujoco.__version__,
        "read": datetime.date.today().isoformat(),
        "description": {
            "file": "robotstudio_so101/so101.xml in google-deepmind/mujoco_menagerie",
            "commit": "79a68d43c43bf2a2b281495be4c0fe7759506db2",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "joint_ranges": arm.ranges().tolist(),
        "camera_fovy_deg": float(arm.m.cam_fovy[arm.camera]),
        "cases": cases,
    }


def write_reference(data: dict[str, Any]) -> None:
    """A key or a case to a line, so that the file stays short and a change shows as a line."""
    head = [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in data.items() if k != "cases"]
    cases = ",\n".join(f"    {json.dumps(case)}" for case in data["cases"])
    text = "\n".join(["{", *head, '  "cases": [', cases, "  ]", "}", ""])
    with open(REFERENCE, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print(f"wrote {REFERENCE.relative_to(REPO).as_posix()}: {len(data['cases'])} cases")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("path", type=Path, help="the description's so101.xml")
    parser.add_argument("--table", action="store_true", help="print the table as compiled")
    parser.add_argument("--reference", action="store_true", help="rewrite the reference")
    parser.add_argument("--count", type=int, default=10_000, help="configurations to compare")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    arm = Arm(args.path)
    digest = hashlib.sha256(args.path.read_bytes()).hexdigest()
    print(f"mujoco {mujoco.__version__}, numpy {np.__version__}, {args.path} (SHA-256 {digest})")
    if args.table:
        print(table(arm))
        return 0
    if args.reference:
        write_reference(reference(arm, args.path, args.seed))
        return 0
    return compare(arm, args.count, args.seed)


if __name__ == "__main__":
    sys.exit(main())
