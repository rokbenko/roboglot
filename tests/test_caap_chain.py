"""The SO-101 chain in roboglot_caap against MuJoCo's answers, read from a file, not from MuJoCo.

`roboglot_caap.so101.chain` holds the arm's kinematic chain as numbers read off MuJoCo
Menagerie's description of the arm, so that CaaP's planner runs without MuJoCo, and neither it
nor the bench needs the description, which Roboglot may not commit.
`scripts/caap_chain_check.py` compares it with MuJoCo over thousands of configurations where
MuJoCo and the description are both at hand, and wrote `tests/golden/caap_chain_reference.json`:
fifty configurations with MuJoCo's answers. No CI job has the description, so this holds the
chain to that file, and checks what needs no reference from the kinematics alone: rotations that
are rotations, a Jacobian that is the derivative of the forward kinematics, the ranges, and jaws
that open as their joint does.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from roboglot_caap.so101 import chain

REPO = Path(__file__).resolve().parents[1]
REFERENCE: dict[str, Any] = json.loads(
    (REPO / "tests" / "golden" / "caap_chain_reference.json").read_text(encoding="utf-8")
)
CASES: list[dict[str, Any]] = REFERENCE["cases"]

ATOL = 1e-9
"""How near MuJoCo's answers the chain has to be, in metres or in a rotation's or a Jacobian's
entries. The two agree to about 1e-15 where the script can ask both, and the reference keeps
twelve significant digits, so this leaves room for another platform's last bits. A number in the
table off by much less than this shows only to the script, which compares the table bit for bit."""

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
"""CaaP's joint order (`JOINTS` in `caap/types.py`), which every array of angles follows."""


def _arm(case: dict[str, Any]) -> list[float]:
    return list(case["q"][: len(chain.ARM)])


OUTPUTS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "gripper_pos": lambda case: chain.forward(_arm(case))[0],
    "gripper_rot": lambda case: chain.forward(_arm(case))[1],
    "local": lambda case: chain.site_point(case["offset"]),
    "point": lambda case: chain.point(_arm(case), case["local"]),
    "jacp": lambda case: chain.jacobian(_arm(case), case["local"])[0],
    "jacr": lambda case: chain.jacobian(_arm(case), case["local"])[1],
    "site_pos": lambda case: chain.site_pose(_arm(case))[0],
    "site_rot": lambda case: chain.site_pose(_arm(case))[1],
    "camera_pos": lambda case: chain.camera_pose(_arm(case))[0],
    "camera_rot": lambda case: chain.camera_pose(_arm(case))[1],
    "jaw_gap": lambda case: chain.jaw_gap(case["q"][-1]),
}
"""Each output the reference holds, as the chain gives it for a case: the point and its Jacobian
at MuJoCo's own point on the body, so that `site_point` is judged once, on `local`."""


def _random_arms(count: int, seed: int) -> list[chain.Floats]:
    lo, hi = chain.joint_ranges()[: len(chain.ARM)].T
    rng = np.random.default_rng(seed)
    return [rng.uniform(lo, hi) for _ in range(count)]


def test_the_reference_is_the_one_the_chain_says_it_was_read_by() -> None:
    """The chain's docstring names the description, its commit and the MuJoCo that read it, so
    a reference written again from another file or by another MuJoCo has to say so there too.
    The reference's date is not held to the docstring's: it is the day the file was written,
    which need not be the day the table was read."""
    source, said = REFERENCE["description"], " ".join((chain.__doc__ or "").split())
    assert source["commit"] in said
    assert source["file"].split()[0] in said
    assert f"with mujoco {REFERENCE['mujoco']} " in said
    assert len(CASES) == 50


def test_the_joints_are_caaps_in_caaps_order() -> None:
    assert tuple(chain.HINGES) == JOINTS
    assert JOINTS[:5] == chain.ARM


@pytest.mark.parametrize("output", OUTPUTS)
def test_every_output_is_mujocos_at_every_reference_case(output: str) -> None:
    worst = max(
        float(np.max(np.abs(np.asarray(OUTPUTS[output](case)) - np.asarray(case[output]))))
        for case in CASES
    )
    assert worst <= ATOL, f"{output} is {worst:.1e} from MuJoCo's"


def test_the_ranges_and_the_field_of_view_are_mujocos() -> None:
    """These are the compiled numbers themselves, so they are equal, not near."""
    ranges = chain.joint_ranges()
    assert ranges.shape == (len(JOINTS), 2)
    assert ranges.tolist() == REFERENCE["joint_ranges"]
    assert all(lo < 0.0 < hi for lo, hi in ranges.tolist())
    assert REFERENCE["camera_fovy_deg"] == chain.CAMERA_FOVY_DEG


def test_the_table_is_a_chain_from_the_base_to_the_gripper() -> None:
    """The functions walk from the base out through the five arm joints to the gripper body, with
    the camera's body on the gripper and the moving jaw turned by the last joint. A table edited
    by hand into another shape would walk somewhere else without a word."""
    body, carried = "gripper", []
    while body != "world":
        carried += [name for name, hinge in chain.HINGES.items() if hinge.body == body]
        body = chain.BODIES[body].parent
    assert tuple(reversed(carried)) == chain.ARM
    assert chain.BODIES[chain.CAMERA.body].parent == "gripper"
    assert chain.SITE.body == "gripper"
    assert chain.HINGES["gripper"].body == chain.PADS["moving_jaw_box2"].body
    assert chain.BODIES[chain.PADS["moving_jaw_box2"].body].parent == "gripper"
    assert chain.PADS["fixed_jaw_box4"].body == "gripper"
    quats = [b.quat for b in chain.BODIES.values()] + [chain.SITE.quat, chain.CAMERA.quat]
    quats += [pad.quat for pad in chain.PADS.values()]
    assert all(abs(np.linalg.norm(quat) - 1.0) < 1e-15 for quat in quats)
    assert all(abs(np.linalg.norm(hinge.axis) - 1.0) < 1e-15 for hinge in chain.HINGES.values())


def test_every_rotation_is_a_rotation() -> None:
    for q in _random_arms(200, seed=1):
        for _, rot in (chain.forward(q), chain.site_pose(q), chain.camera_pose(q)):
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), rtol=0, atol=1e-12)
            assert abs(np.linalg.det(rot) - 1.0) < 1e-12


def test_the_jacobian_is_the_derivative_of_the_forward_kinematics() -> None:
    """Central differences of the point and of the rotation, joint by joint. A rotation's
    derivative times its transpose is the turn per radian as a cross-product matrix, which is
    the rotational column."""
    h, rng = 1e-6, np.random.default_rng(2)
    for q in _random_arms(50, seed=3):
        local = rng.uniform(-0.1, 0.1, 3)
        moves, turns = chain.jacobian(q, local)
        for i in range(len(chain.ARM)):
            step = np.zeros(len(chain.ARM))
            step[i] = h
            ahead, behind = chain.forward(q + step), chain.forward(q - step)
            moved = (chain.point(q + step, local) - chain.point(q - step, local)) / (2 * h)
            spin = (ahead[1] - behind[1]) / (2 * h) @ chain.forward(q)[1].T
            np.testing.assert_allclose(moved, moves[:, i], rtol=0, atol=1e-8)
            np.testing.assert_allclose(spin, -spin.T, rtol=0, atol=1e-8)
            turned = np.array([spin[2, 1], spin[0, 2], spin[1, 0]])
            np.testing.assert_allclose(turned, turns[:, i], rtol=0, atol=1e-8)


def test_the_jaws_open_as_the_gripper_joint_does() -> None:
    """CaaP's bench halves the gripper's range from its closed end to 1 rad for the angle at
    which the pads are a cube apart, which finds the one angle only where the gap grows. It grows
    on to within 0.03 rad of the top of the range, and the moving pad's swing brings it back a
    little over that last stretch, as `jaw_gap` says."""
    lo, hi = chain.HINGES["gripper"].range
    angles = np.linspace(lo, hi - 0.03, 5001)
    gaps = np.array([chain.jaw_gap(float(angle)) for angle in angles])
    assert np.all(np.diff(gaps) > 0)
    assert angles[0] < 1.0 < angles[-1]
    assert chain.jaw_gap(hi) < chain.jaw_gap(hi - 0.03)


def test_a_wrong_number_of_angles_is_refused() -> None:
    """Six angles, the gripper's among them, is what CaaP's arrays hold, and the arm takes five:
    a silent slice of the wrong end would be a pose of some other arm."""
    with pytest.raises(ValueError, match="5 arm joints"):
        chain.forward(np.zeros(len(JOINTS)))
    with pytest.raises(ValueError):
        chain.site_point([0.0, 0.0])
