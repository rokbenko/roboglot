"""An arm's cell (`roboglot_caap.cell`): its template, its strict reading, the chain's view of its
spots, the marks' fit, and what it gives the skills and the planner.

Every cell here is built from the chain: a spot's joints are the ones the planner's own inverse
kinematics finds for a point on the table, and a mark's are read the same way from offsets the
test chose, so no number measured on an arm is in this file. Every registry is the test's own
scratch folder (conftest points ROBOGLOT_REGISTRY_DIR there, and each test names its own too).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from roboglot.glotfile.schema import DEFAULT_SEGMENT_S, SEGMENT_MAX_S
from roboglot.registry import Registry, RobotEntry
from roboglot_caap.cell import (
    CellError,
    cap_speed,
    cell_path,
    fit_marks,
    inspect_cell,
    load_cell,
    new_cell,
    skills_inputs,
    template,
)
from roboglot_caap.cell import read as cell_read
from roboglot_caap.cell.fit import FITTED, LEAST_MARKS, roll_lever_m
from roboglot_caap.cell.template import TURNS
from roboglot_caap.so101 import chain
from roboglot_caap.so101 import kinematics as K
from roboglot_caap.so101.skills import DEFAULT_POSES, Skills
from roboglot_caap.so101.types import JOINTS

ARM = JOINTS[:5]
ROBOT = "arm-01"
TOOL = (-0.033, 0.0, 0.0)
SIGN = (1.0, -1.0, 1.0, 1.0, -1.0)
"""Signs with both kinds in them, so a test that a sign is applied cannot pass on all ones."""
OFFSETS = (1.5, -2.0, 0.5, 2.5, -1.0)


def _registry(base: Path, name: str = ROBOT, **entry: Any) -> Path:
    Registry(base).add_robot(
        RobotEntry(name=name, spec=entry.pop("spec", "lerobot:real"), address="COM9", **entry)
    )
    return base


def _travel() -> dict[str, list[float]]:
    """Each joint's travel as the chain's own range gives it, rounded inward to a tenth as the arm's
    published travel is, and the gripper's 0 to 100."""
    ranges = np.degrees(chain.joint_ranges())
    travel = {
        joint: [math.ceil(lo * 10) / 10, math.floor(hi * 10) / 10]
        for joint, (lo, hi) in zip(ARM, ranges[:5], strict=True)
    }
    travel["gripper"] = [0.0, 100.0]
    return travel


def _tip(sign=SIGN, offsets=OFFSETS, tool=TOOL) -> K.Kinematics:
    return cell_read.tip_kinematics(sign, offsets, tool)


def _on_table(
    kin: K.Kinematics, x: float, y: float, *, tilt: float = 20.0, table: float = 0.0
) -> dict[str, float]:
    """The five arm joints that put `kin`'s point on the table at (x, y), by the planner's own
    inverse kinematics, then the shoulder's lift moved until the point is on the table, at z =
    `table`, to the last bit, so that a fit on these marks has nothing to explain but the
    offsets."""
    joints, err = kin.ik(x, y, table, 0.0, DEFAULT_POSES["home"], tilt_deg=tilt)
    assert err < K.IK_TOL_M, (x, y, err)
    reading = {joint: float(v) for joint, v in zip(ARM, joints, strict=False)}
    step = 1e-6
    for _ in range(20):
        z = kin.fk(reading)[2] - table
        if abs(z) < 1e-15:
            break
        nudged = dict(reading, shoulder_lift=reading["shoulder_lift"] + step)
        reading["shoulder_lift"] -= z * step / (kin.fk(nudged)[2] - table - z)
    return reading


def _cell(**changes: Any) -> dict[str, Any]:
    """A whole cell for ROBOT: CaaP's poses, the chain's travel, spots and marks placed by the
    planner's inverse kinematics with the cell's own signs, offsets and tool offset."""
    kin = _tip()
    cell: dict[str, Any] = {
        "version": 1,
        "robot": ROBOT,
        "poses": {
            name: dict(zip(JOINTS, DEFAULT_POSES[name], strict=True)) for name in ("home", "look")
        },
        "spots": {
            "cube": {"joints": _on_table(kin, 0.25, 0.05), "object_m": 0.03},
            "bowl": {"joints": _on_table(kin, 0.22, -0.08)},
        },
        "detect": "cube",
        "bowl": {"spot": "bowl", "inner_m": [0.12, 0.12], "wall_h_m": 0.04},
        "speeds": {"arm_deg_s": 30.0, "gripper_per_s": 40.0},
        "chain": {
            joint: {"sign": sign, "offset_deg": offset}
            for joint, sign, offset in zip(ARM, SIGN, OFFSETS, strict=True)
        },
        "tool_offset_m": list(TOOL),
        "travel": _travel(),
        "workspace": {"x": [0.08, 0.35], "y": [-0.25, 0.25], "z": [0.01, 0.30]},
    }
    cell.update(changes)
    return cell


def _write(base: Path, cell: Any, robot: str = ROBOT) -> Path:
    path = cell_path(robot, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = cell if isinstance(cell, str) else yaml.safe_dump(cell, sort_keys=False)
    with open(path, "w", encoding="utf-8", newline="") as out:
        out.write(text)
    return path


def _problems(base: Path, robot: str = ROBOT) -> dict[str, str]:
    report = inspect_cell(robot, registry_dir=base)
    assert report.cell is None and not report.ok
    return {p.field: p.message for p in report.problems}


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return _registry(tmp_path / "registry")


# ── a whole cell ──────────────────────────────────────────────────────────────────────


def test_a_whole_cell_loads_with_its_values_and_the_sha256_of_its_bytes(base: Path) -> None:
    path = _write(base, _cell())
    cell = load_cell(ROBOT, registry_dir=base)
    assert cell.path == path and cell.registry == base and cell.robot == ROBOT
    assert cell.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert cell.sign == SIGN and cell.offset_deg == OFFSETS and cell.tool_offset_m == TOOL
    assert cell.detect == "cube" and cell.detection.object_m == 0.03
    assert cell.bowl is not None and cell.bowl_spot is not None
    assert cell.bowl_spot.object_m is None and cell.bowl.inner_m == (0.12, 0.12)
    assert dict(cell.poses["home"]) == dict(zip(JOINTS, DEFAULT_POSES["home"], strict=True))
    assert (cell.arm_deg_s, cell.gripper_per_s) == (30.0, 40.0)
    with pytest.raises(TypeError):
        cell.poses["home"]["shoulder_pan"] = 0.0  # type: ignore[index]


def test_the_cell_is_the_registrys_own_and_the_environments_registry_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _registry(tmp_path / "from-env")
    _write(base, _cell())
    monkeypatch.setenv("ROBOGLOT_REGISTRY_DIR", str(base))
    assert load_cell(ROBOT).path == base / "caap" / "cells" / f"{ROBOT}.yaml"


def test_line_ends_and_a_byte_order_mark_read_the_same_but_hash_as_the_bytes(base: Path) -> None:
    text = yaml.safe_dump(_cell(), sort_keys=False)
    _write(base, text)
    plain = load_cell(ROBOT, registry_dir=base)
    for variant in (text.replace("\n", "\r\n"), "\ufeff" + text):
        _write(base, variant)
        other = load_cell(ROBOT, registry_dir=base)
        assert other.sha256 != plain.sha256
        assert dataclasses.replace(other, sha256=plain.sha256) == plain


# ── the template ──────────────────────────────────────────────────────────────────────


def _empty_leaves(value: Any, at: str = "") -> list[str]:
    """Every value the template leaves empty, by its dotted path, but `marks`, which an arm with
    no marks yet leaves empty too."""
    if isinstance(value, dict):
        return [
            leaf for key, inner in value.items() for leaf in _empty_leaves(inner, f"{at}.{key}")
        ]
    return [at.lstrip(".")] if value is None and at != ".marks" else []


def _fill(text: str, values: dict[str, Any]) -> str:
    """The template with each empty value at a dotted path given, written into its own line, the
    comments around it kept."""
    values = dict(values)
    out: list[str] = []
    stack: list[tuple[int, str]] = []
    for line in text.splitlines():
        found = re.match(r"( *)([A-Za-z_][\w-]*):(.*)\Z", line)
        if found is None:
            out.append(line)
            continue
        indent, key, rest = len(found[1]), found[2], found[3]
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = ".".join([k for _, k in stack] + [key])
        if not rest.strip() and path in values:
            said = yaml.safe_dump(values.pop(path), default_flow_style=True)
            line = f"{found[1]}{key}: {said.removesuffix('...' + chr(10)).strip()}"
        stack.append((indent, key))
        out.append(line)
    assert not values, f"no empty line in the template for {sorted(values)}"
    return "\n".join(out) + "\n"


def _leaf_values(cell: dict[str, Any], leaves: list[str]) -> dict[str, Any]:
    out = {}
    for leaf in leaves:
        value: Any = cell
        for key in leaf.split("."):
            value = value[key]
        out[leaf] = value
    return out


def test_the_template_lists_every_value_to_measure_and_each_gap_is_a_problem(base: Path) -> None:
    path = new_cell(ROBOT, registry_dir=base)
    assert path == base / "caap" / "cells" / f"{ROBOT}.yaml"
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    text = raw.decode("utf-8")
    assert max(len(line) for line in text.splitlines()) <= 100
    leaves = _empty_leaves(yaml.safe_load(text))
    problems = _problems(base)
    assert sorted(problems) == sorted(leaves)
    assert set(problems.values()) == {"is empty"}
    assert not any(leaf.startswith(("version", "robot", "detect", "bowl.spot")) for leaf in leaves)
    with pytest.raises(CellError) as refused:
        load_cell(ROBOT, registry_dir=base)
    said = str(refused.value)
    assert said.startswith(f"{path}: poses.home.shoulder_pan: is empty")
    assert f"and {len(leaves) - 1} more, which roboglot caap cell show --robot {ROBOT}" in said


def test_the_template_filled_in_line_by_line_is_a_whole_cell(base: Path) -> None:
    path = new_cell(ROBOT, registry_dir=base)
    text = path.read_text(encoding="utf-8")
    leaves = _empty_leaves(yaml.safe_load(text))
    filled = _fill(text, _leaf_values(_cell(), leaves))
    assert filled.count("\n#") == text.count("\n#")
    _write(base, filled)
    cell = load_cell(ROBOT, registry_dir=base)
    _write(base, _cell())
    assert dataclasses.replace(cell, sha256="") == dataclasses.replace(
        load_cell(ROBOT, registry_dir=base), sha256=""
    )


def test_every_block_of_the_template_says_above_it_how_it_is_read() -> None:
    lines = template(ROBOT).splitlines()
    for i, line in enumerate(lines):
        if re.match(r"[a-z_]+:", line) and line.split(":")[0] not in ("version", "robot"):
            assert lines[i - 1].startswith("#"), line


def test_the_templates_numbers_are_the_chains_and_roboglots() -> None:
    text = template(ROBOT)
    behind = chain.BODIES["shoulder"].pos[0]
    assert f"{behind * 1000:.1f} mm behind the shoulder's" in text
    assert f"add {behind:.4f} to x" in text
    assert f"may pass the {cap_speed():g} a second" in text
    assert f"turning axis, past {behind:.4f}," in text
    assert f"at least {cell_read.POCKET_M * 1000:.1f} mm above the" in text
    assert f"roboglot doctor --robot {ROBOT}" in text
    assert "budget" not in text


def test_the_template_says_where_x_safely_starts_and_leaves_lower_to_the_arm() -> None:
    """CaaP's simulated arm touched itself near the base: the template says where, in the words
    asked for, and that a box starting lower is a judgement at the arm, which no check makes."""
    prose = " ".join(
        line.lstrip("# ").strip() for line in template(ROBOT).splitlines() if line.startswith("#")
    )
    assert cell_read.SAFE_X_M == 0.19
    assert (
        "In CaaP's arm model the arm touched itself at some wrist angles for tool points up to "
        "x = 0.18 m, and nowhere from 0.19 to 0.30. So 0.19 is x's safe low end, as in "
        "x: [0.19, 0.30], and a lower one is your own judgement at the arm."
    ) in prose


def test_the_template_gives_a_half_turn_and_says_which_period_fits_which_object() -> None:
    """The yaw period is a person's choice, not a reading, so the template gives it, the half turn
    a cell gets where it leaves the line out, and says above it which value fits which object."""
    lines = template(ROBOT).splitlines()
    assert "yaw_period_deg: 180" in lines
    prose = " ".join(line.lstrip("# ") for line in lines if line.startswith("#"))
    for said in (
        "180 for any object, as jaws turned half a turn close on the same two faces",
        "90 for one square or round seen from above",
        "360 where the side the jaws or the camera come from matters",
        "Left out, it is 180.",
    ):
        assert said in prose


def test_the_templates_turn_for_a_sign_of_one_is_the_chains() -> None:
    """Which way the template says each joint turns for a positive step is which way the chain
    turns it: about the vertical seen from above, about the arm's left-pointing axis seen from its
    left side, and about the jaws' axis seen from behind them."""
    q = np.zeros(5)
    _, axes = chain.jacobian(q, chain.site_point(TOOL))
    approach = chain.site_pose(q)[1][:, 0]
    assert TURNS["shoulder_pan"].startswith("turns the arm clockwise seen from above")
    assert float(axes[:, 0] @ np.array([0.0, 0.0, 1.0])) == pytest.approx(-1.0)
    for i, joint in enumerate(ARM[1:4], start=1):
        assert "counter-clockwise seen from the arm's left side" in TURNS[joint]
        assert float(axes[:, i] @ np.array([0.0, 1.0, 0.0])) == pytest.approx(1.0)
    assert TURNS["wrist_roll"].endswith("counter-clockwise seen from behind them")
    assert float(axes[:, 4] @ approach) == pytest.approx(-1.0)
    for joint in ARM:
        assert f"# 1 if a positive step {TURNS[joint]}" in template(ROBOT)


def test_a_cell_that_is_there_is_never_written_over(base: Path) -> None:
    path = _write(base, _cell())
    before = path.read_bytes()
    with pytest.raises(CellError, match="has a cell already"):
        new_cell(ROBOT, registry_dir=base)
    assert path.read_bytes() == before


# ── whose cell ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("robot", "entry", "said"),
    [
        ("arm-02", None, "no robot called 'arm-02' is registered"),
        ("Arm", None, "'Arm' is not a valid robot name"),
        ("mock-arm", {"spec": "lerobot:mock"}, "registered as lerobot:mock"),
        ("small", {"robot_type": "so100_follower"}, "registered as so100_follower"),
        ("com3", {}, "a name Windows keeps for a device"),
    ],
)
def test_a_cell_is_only_for_a_registered_so101_on_lerobot_real(
    tmp_path: Path, robot: str, entry: dict[str, Any] | None, said: str
) -> None:
    base = tmp_path / "registry"
    _registry(base)
    if entry is not None:
        _registry(base, robot, **entry)
    for act in (new_cell, load_cell, inspect_cell):
        with pytest.raises(CellError, match=re.escape(said)):
            act(robot, registry_dir=base)
    assert not (base / "caap").exists()


def test_no_cell_says_how_to_write_one(base: Path) -> None:
    with pytest.raises(CellError) as refused:
        load_cell(ROBOT, registry_dir=base)
    assert f"roboglot caap cell new --robot {ROBOT} writes one" in str(refused.value)
    assert str(cell_path(ROBOT, base)) in str(refused.value)


# ── every wrong value, by its field ───────────────────────────────────────────────────


def _set(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(cell: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        for key in parents:
            cell = cell[key]
        cell[last] = value

    return change


def _drop(path: str) -> Callable[[dict[str, Any]], None]:
    def change(cell: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        for key in parents:
            cell = cell[key]
        del cell[last]

    return change


WRONG: list[tuple[str, Callable[[dict[str, Any]], None], str, str]] = [
    ("version", _set("version", 2), "version", "reads version 1"),
    ("robot", _set("robot", "arm-02"), "robot", "this is the cell of arm-01"),
    ("unknown", _set("speed", 30), "speed", "did you mean speeds?"),
    ("deeper unknown", _set("speeds.arm_deg", 30), "speeds.arm_deg", "did you mean arm_deg_s?"),
    ("missing", _drop("travel"), "travel", "is missing"),
    ("missing joint", _drop("poses.look.gripper"), "poses.look.gripper", "is missing"),
    ("sign", _set("chain.elbow_flex.sign", 2), "chain.elbow_flex.sign", "a sign is 1 or -1"),
    ("bool", _set("chain.elbow_flex.sign", True), "chain.elbow_flex.sign", "is true, not a"),
    ("text", _set("speeds.arm_deg_s", "3e1"), "speeds.arm_deg_s", "reads as text: write 30.0"),
    ("word", _set("speeds.arm_deg_s", "fast"), "speeds.arm_deg_s", "'fast', not a number"),
    ("inf", _set("speeds.arm_deg_s", math.inf), "speeds.arm_deg_s", "not a finite number"),
    ("offset", _set("chain.wrist_flex.offset_deg", 200), "chain.wrist_flex.offset_deg", "half"),
    ("tool", _set("tool_offset_m", [-33, 0, 0]), "tool_offset_m", "give it in metres"),
    ("tool shape", _set("tool_offset_m", [0, 0]), "tool_offset_m", "where [x, y, z] belongs"),
    ("speed 0", _set("speeds.gripper_per_s", 0), "speeds.gripper_per_s", "a speed is above 0"),
    ("travel order", _set("travel.elbow_flex", [10, -10]), "travel.elbow_flex", "low end"),
    ("travel gripper", _set("travel.gripper", [0, 120]), "travel.gripper", "0 to 100"),
    ("travel turn", _set("travel.wrist_roll", [-200, 200]), "travel.wrist_roll", "half a turn"),
    ("travel shape", _set("travel.wrist_roll", 90), "travel.wrist_roll", "[low, high]"),
    ("box", _set("workspace.z", [0.3, 0.01]), "workspace.z", "low end"),
    ("box in mm", _set("workspace.x", [80, 350]), "workspace.x", "give it in metres"),
    ("box huge", _set("workspace.y", [-1e300, 1e300]), "workspace.y", "beyond anything"),
    ("box behind", _set("workspace.x", [0.0, 0.35]), "workspace.x", "turning axis at 0.0388"),
    ("box floor", _set("workspace.z", [-0.2, 0.3]), "workspace.z", "the tip can go into the"),
    ("budget", _set("budget_s", 40), "budget_s", "is not one of this block's fields"),
    ("arm slow", _set("speeds.arm_deg_s", 2.0), "speeds.arm_deg_s", "too slow for wrist_roll"),
    ("grip slow", _set("speeds.gripper_per_s", 1e-300), "speeds.gripper_per_s", "too slow"),
    ("cap tie", _set("speeds.arm_deg_s", 50.000001), "speeds.arm_deg_s", "is 50.000001 degrees"),
    (
        "sign near 1",
        _set("chain.elbow_flex.sign", 1 + 1e-10),
        "chain.elbow_flex.sign",
        "1.0000000001,",
    ),
    ("yaw", _set("spots.cube.yaw_deg", 1e300), "spots.cube.yaw_deg", "more than half a turn"),
    ("no bowl block", _drop("bowl"), "spots.bowl.object_m", "no bowl block names one"),
    ("bowl empty", _set("bowl", None), "bowl", "leave the block out for no bowl"),
    ("bowl size", _set("bowl.wall_h_m", 40), "bowl.wall_h_m", "give it in metres"),
    ("bowl width", _set("bowl.inner_m", [0.12]), "bowl.inner_m", "[x, y] belongs"),
    ("bowl spot", _set("bowl.spot", "plate"), "bowl.spot", "no spot of this cell (cube, bowl)"),
    ("detect", _set("detect", "ball"), "detect", "no spot of this cell"),
    ("detect bowl", _set("detect", "bowl"), "detect", "the bowl's spot"),
    ("cube size", _set("spots.cube.object_m", 0.09), "spots.cube.object_m", "mm across"),
    ("no size", _drop("spots.cube.object_m"), "spots.cube.object_m", "is missing"),
    ("bowl cube", _set("spots.bowl.object_m", 0.03), "spots.bowl.object_m", "puts no cube"),
    ("bowl yaw", _set("spots.bowl.yaw_deg", 10), "spots.bowl.yaw_deg", "no cube stands"),
    ("spot name", _set("spots.my spot", {"joints": {}}), "spots", "no name for one of its"),
    ("spot joints", _set("spots.cube.joints", [1, 2]), "spots.cube.joints", "block of fields"),
    ("spots", _set("spots", None), "spots", "is empty"),
    ("mark", _set("marks", {"m1": {"x_m": 0.2, "joints": {}}}), "marks.m1.y_m", "is missing"),
    ("mark far", _set("marks", {"m1": {"x_m": 250, "y_m": 0.0}}), "marks.m1.x_m", "in metres"),
    ("yaw period", _set("yaw_period_deg", 45), "yaw_period_deg", "is 90, 180 or 360: a quarter"),
    ("yaw period turns", _set("yaw_period_deg", 720), "yaw_period_deg", "is 90, 180 or 360"),
    ("yaw period text", _set("yaw_period_deg", "90"), "yaw_period_deg", "reads as text"),
    ("yaw period empty", _set("yaw_period_deg", None), "yaw_period_deg", "line out for 180"),
]


@pytest.mark.parametrize(
    ("change", "field", "said"), [w[1:] for w in WRONG], ids=[w[0] for w in WRONG]
)
def test_every_wrong_value_is_a_problem_that_names_its_field(
    base: Path, change: Callable[[dict[str, Any]], None], field: str, said: str
) -> None:
    cell = copy.deepcopy(_cell())
    change(cell)
    path = _write(base, cell)
    problems = _problems(base)
    assert field in problems, problems
    assert said in problems[field], problems[field]
    with pytest.raises(CellError) as refused:
        load_cell(ROBOT, registry_dir=base)
    assert str(refused.value).startswith(f"{path}: ")


def _fields(value: Any, at: str = "") -> list[str]:
    """Every field of a cell, each block and each value in it, by its dotted path."""
    if not isinstance(value, dict):
        return []
    return [
        path
        for key, inner in value.items()
        for path in (f"{at}{key}", *_fields(inner, f"{at}{key}."))
    ]


def test_a_cell_with_any_one_field_left_out_is_refused(base: Path) -> None:
    """No pose, spot, speed, limit or box of an arm comes from CaaP's simulator: a cell that leaves
    out any one field, a block or a value in it, is refused, where a reader with a default for it
    would have filled it in. Of the fields a cell may leave out, this one leaves out the yaw
    period, which is then a half turn, and the marks, and its bowl block is the one its bowl spot
    needs."""
    cell = _cell()
    assert set(cell_read.OPTIONAL) - set(cell) == {"yaw_period_deg", "marks"}
    fields = _fields(cell)
    assert len(fields) == 69 and "bowl" in fields
    loaded = []
    for field in fields:
        changed = copy.deepcopy(cell)
        _drop(field)(changed)
        _write(base, changed)
        try:
            load_cell(ROBOT, registry_dir=base)
        except CellError:
            continue
        loaded.append(field)
    assert loaded == []


@pytest.mark.parametrize(
    ("given", "period"), [(None, 180.0), (90, 90.0), (180, 180.0), (360.0, 360.0)]
)
def test_a_cell_without_a_yaw_period_gets_a_half_turn_and_the_skills_take_what_it_gets(
    base: Path, given: float | None, period: float
) -> None:
    """A cell gives a quarter turn for an object square or round seen from above, a half turn for
    any other and a full turn for none, and one that leaves the line out gets a half turn, as jaws
    turned half a turn close on the same two faces. The skills take the period the cell gets, and
    `cell show` says whether it is the default."""
    _write(base, _cell() if given is None else _cell(yaw_period_deg=given))
    loaded = load_cell(ROBOT, registry_dir=base)
    assert loaded.yaw_period_deg == period
    assert skills_inputs(loaded).config["control"]["yaw_period_deg"] == period
    said = inspect_cell(ROBOT, registry_dir=base).to_json()
    assert (said["yaw_period_deg"], said["yaw_period_default"]) == (period, given is None)


def test_a_joint_outside_its_travel_is_a_problem_wherever_it_is_given(base: Path) -> None:
    cell = _cell()
    cell["poses"]["look"]["shoulder_pan"] = cell["travel"]["shoulder_pan"][1] + 1
    cell["spots"]["cube"]["joints"]["wrist_flex"] = cell["travel"]["wrist_flex"][0] - 1
    cell["poses"]["home"]["gripper"] = 101
    _write(base, cell)
    problems = _problems(base)
    assert "outside its travel" in problems["poses.look.shoulder_pan"]
    assert "outside its travel" in problems["spots.cube.joints.wrist_flex"]
    assert "outside its travel [0, 100]" in problems["poses.home.gripper"]


def test_a_speed_above_the_step_caps_is_a_problem(base: Path) -> None:
    """The cap is Roboglot's step cap at the runner's rate, sent that many times a second, from
    the arm's own constants, and a speed just above it is refused while the cap itself is not."""
    from roboglot_lerobot.policy.loop import speed_cap
    from roboglot_lerobot.real import MAX_STEP_DEG

    cap = speed_cap(MAX_STEP_DEG, cell_read.RUNNER_RATE_HZ) * cell_read.RUNNER_RATE_HZ
    assert cap_speed() == cap
    _write(base, _cell(speeds={"arm_deg_s": cap, "gripper_per_s": cap}))
    load_cell(ROBOT, registry_dir=base)
    _write(base, _cell(speeds={"arm_deg_s": cap + 1, "gripper_per_s": cap + 1}))
    problems = _problems(base)
    for key in ("arm_deg_s", "gripper_per_s"):
        assert f"faster than the {cap:g}" in problems[f"speeds.{key}"]


def test_a_programs_time_is_the_tasks_segment_and_no_part_of_the_cell(base: Path) -> None:
    """The budget is the segment a program runs as, the task file's, else Roboglot's default; a
    budget that is no segment's length is refused where it is given."""
    _write(base, _cell())
    loaded = load_cell(ROBOT, registry_dir=base)
    assert skills_inputs(loaded).config["budgets"] == {"episode_timeout_s": DEFAULT_SEGMENT_S}
    longest = skills_inputs(loaded, budget_s=SEGMENT_MAX_S).config["budgets"]
    assert longest == {"episode_timeout_s": SEGMENT_MAX_S}
    for wrong in (0.0, -1.0, SEGMENT_MAX_S + 1, math.nan, math.inf):
        with pytest.raises(ValueError, match="manipulate segment"):
            skills_inputs(loaded, budget_s=wrong)


def test_a_speed_too_slow_to_cross_a_travel_in_a_segment_is_a_problem(base: Path) -> None:
    """The slowest speed is the one at which the joint with the widest travel crosses it in the
    longest segment: what the message says is enough, is."""
    spans = {joint: hi - lo for joint, (lo, hi) in _travel().items()}
    widest = max(ARM, key=spans.__getitem__)
    least = math.ceil(spans[widest] / SEGMENT_MAX_S * 10) / 10
    gripper = math.ceil(spans["gripper"] / SEGMENT_MAX_S * 10) / 10
    _write(base, _cell(speeds={"arm_deg_s": least - 0.2, "gripper_per_s": gripper - 0.2}))
    problems = _problems(base)
    assert f"too slow for {widest} to cross" in problems["speeds.arm_deg_s"]
    assert f"{least:g} at the least" in problems["speeds.arm_deg_s"]
    assert f"{gripper:g} at the least" in problems["speeds.gripper_per_s"]
    _write(base, _cell(speeds={"arm_deg_s": least, "gripper_per_s": gripper}))
    load_cell(ROBOT, registry_dir=base)


def test_a_spot_the_chain_puts_outside_the_workspace_is_a_problem(base: Path) -> None:
    cell = _cell(workspace={"x": [0.08, 0.24], "y": [-0.25, 0.25], "z": [0.01, 0.3]})
    _write(base, cell)
    problems = _problems(base)
    assert "x 0.250 m, outside the workspace's x [0.08, 0.24]" in problems["spots.cube"]
    assert "spots.bowl" not in problems


def test_the_floor_stands_a_pocket_above_the_highest_table_the_spots_put(base: Path) -> None:
    """Spots taught where the chain's table is 3 cm up: CaaP's floor of 1 cm would let the
    planner's point, and the tip below it, into that table. The floor the problem names is
    enough, and a hair below it is not."""
    kin = _tip()
    spots = {
        "cube": {"joints": _on_table(kin, 0.25, 0.05, table=0.03), "object_m": 0.03},
        "bowl": {"joints": _on_table(kin, 0.22, -0.08, table=0.02)},
    }
    _write(base, _cell(spots=spots))
    said = _problems(base)["workspace.z"]
    assert "the table as high as 0.030 m (cube)" in said
    least = math.ceil((0.03 + cell_read.POCKET_M) * 1000) / 1000
    assert f"the floor is {least:.3f} m at the least" in said
    assert math.hypot(*K.POCKET_OFFSET_SITE_M) == pytest.approx(cell_read.POCKET_M)
    box = {"x": [0.08, 0.35], "y": [-0.25, 0.25]}
    _write(base, _cell(spots=spots, workspace=dict(box, z=[least, 0.3])))
    assert load_cell(ROBOT, registry_dir=base).spots["cube"].z == pytest.approx(0.03)
    _write(base, _cell(spots=spots, workspace=dict(box, z=[0.03 + cell_read.POCKET_M - 1e-6, 0.3])))
    assert "workspace.z" in _problems(base)


def test_a_box_starts_in_front_of_the_shoulders_turning_axis(base: Path) -> None:
    axis = chain.BODIES["shoulder"].pos[0]
    assert axis == cell_read.PAN_AXIS_X_M
    box = {"y": [-0.25, 0.25], "z": [0.01, 0.3]}
    _write(base, _cell(workspace=dict(box, x=[axis, 0.35])))
    assert "not in front of the shoulder's turning axis" in _problems(base)["workspace.x"]
    _write(base, _cell(workspace=dict(box, x=[axis + 1e-6, 0.35])))
    assert "workspace.x" not in {p.field for p in inspect_cell(ROBOT, registry_dir=base).problems}


def test_a_cube_as_wide_as_the_dry_run_takes_is_whole_and_a_hair_wider_is_not(base: Path) -> None:
    widest = cell_read.jaws_widest_m()
    assert widest == chain.jaw_gap(cell_read.JAW_SEARCH_TOP_RAD) - cell_read.JAW_CLEARANCE_M
    cell = _cell()
    cell["spots"]["cube"]["object_m"] = widest
    _write(base, cell)
    load_cell(ROBOT, registry_dir=base)
    cell["spots"]["cube"]["object_m"] = widest + 1e-6
    _write(base, cell)
    assert "mm across" in _problems(base)["spots.cube.object_m"]


def test_a_table_with_no_bowl_has_no_bowl_block_and_no_bowl_spot(base: Path) -> None:
    cell = _cell()
    del cell["bowl"]
    del cell["spots"]["bowl"]
    _write(base, cell)
    loaded = load_cell(ROBOT, registry_dir=base)
    assert loaded.bowl is None and loaded.bowl_spot is None
    assert skills_inputs(loaded).config["scene"]["bowl_xy"] is None


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("", "is empty"),
        ("- 1\n- 2\n", "where a block of fields belongs"),
        ("version: 1\nversion: 1\n", "line 2, column 1: 'version' is given twice"),
        ("poses: [1, 2\n", "line 2, column 1"),
    ],
)
def test_a_file_that_is_no_cell_is_refused_with_its_line(base: Path, text: str, said: str) -> None:
    _write(base, text)
    with pytest.raises(CellError, match=re.escape(said)):
        load_cell(ROBOT, registry_dir=base)


def test_a_key_given_twice_deep_in_the_file_is_refused(base: Path) -> None:
    text = yaml.safe_dump(_cell(), sort_keys=False)
    doubled = text.replace("  home:\n", "  home:\n    gripper: 0\n", 1)
    _write(base, doubled)
    with pytest.raises(CellError, match="'gripper' is given twice"):
        load_cell(ROBOT, registry_dir=base)


def test_a_key_beside_a_merge_overrides_the_merged_one_and_is_not_given_twice(base: Path) -> None:
    """YAML's `<<:` copies a block, and a key written beside it wins: no key is given twice."""
    cell = _cell()
    home = cell.pop("poses")["home"]
    joints = "".join(f"    {joint}: {value:.6f}\n" for joint, value in home.items())
    look = "  look:\n    <<: *home\n    shoulder_pan: 5.0\n"
    _write(base, yaml.safe_dump(cell, sort_keys=False) + "poses:\n  home: &home\n" + joints + look)
    loaded = load_cell(ROBOT, registry_dir=base)
    assert dict(loaded.poses["look"]) == pytest.approx(dict(home, shoulder_pan=5.0))


def test_bytes_that_are_not_utf8_are_refused(base: Path) -> None:
    path = cell_path(ROBOT, base)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"version: 1\n# caf\xe9\n")
    with pytest.raises(CellError, match="not YAML"):
        load_cell(ROBOT, registry_dir=base)


def test_problems_come_in_the_order_of_the_file(base: Path) -> None:
    cell = _cell()
    cell["workspace"]["y"] = [0.25, -0.25]
    cell["poses"]["home"]["shoulder_pan"] = None
    cell["speed"] = 1
    _write(base, cell)
    fields = [p.field for p in inspect_cell(ROBOT, registry_dir=base).problems]
    assert fields == ["speed", "poses.home.shoulder_pan", "workspace.y"]


@pytest.mark.parametrize(
    ("written", "read_as"),
    [("030", "24"), ("1:05", "65"), ("0x1E", "30"), ("3_0", "30"), ("1:05.5", "65.5")],
)
def test_a_number_yaml_reads_otherwise_than_written_is_a_problem(
    base: Path, written: str, read_as: str
) -> None:
    """YAML 1.1 reads a leading 0 as octal, a colon as base 60, and drops underscores: a reading
    copied as `030` would be 24 degrees. Each is refused by its field, with what YAML made of it."""
    text = yaml.safe_dump(_cell(), sort_keys=False)
    assert text.count("arm_deg_s: 30.0\n") == 1
    _write(base, text.replace("arm_deg_s: 30.0\n", f"arm_deg_s: {written}\n"))
    said = _problems(base)["speeds.arm_deg_s"]
    assert said.startswith(f"is '{written}', which YAML reads as {read_as}: write it in plain")


def test_a_file_nested_past_pythons_recursion_is_refused_as_no_cell(base: Path) -> None:
    _write(base, "poses: " + "[" * 20_000 + "]" * 20_000 + "\n")
    with pytest.raises(CellError, match="nests blocks and lists deeper than a cell ever does"):
        load_cell(ROBOT, registry_dir=base)


# ── the chain's view ──────────────────────────────────────────────────────────────────


def test_each_spots_x_y_and_z_are_the_chains_tip_for_its_joints(base: Path) -> None:
    """Each spot's place is where the chain puts the jaws' tip, the gripper's site moved by the
    tool offset with no pocket in it, through the cell's own signs and offsets: as the chain gives
    it, and as the planner's `fk` gives it for a point that far from its own."""
    cell = _cell()
    cell["spots"]["cube"]["yaw_deg"] = 15
    _write(base, cell)
    loaded = load_cell(ROBOT, registry_dir=base)
    planner = K.Kinematics(
        K.JointMap(SIGN, OFFSETS), np.asarray(TOOL) - np.asarray(K.POCKET_OFFSET_SITE_M)
    )
    for name, spot in loaded.spots.items():
        reading = np.array([spot.joints[j] for j in ARM])
        q = np.radians(np.asarray(SIGN) * reading + np.asarray(OFFSETS))
        tip = chain.point(q, chain.site_point(TOOL))
        assert (spot.x, spot.y, spot.z) == pytest.approx(tuple(tip), abs=1e-12), name
        assert (spot.x, spot.y, spot.z) == pytest.approx(planner.fk(dict(spot.joints))[:3])
        assert abs(spot.z) < 1e-9  # placed on the table by the test's own construction
    assert loaded.detection.yaw_deg == 15
    # where the test put it, to within the planner's solve and the lift's last nudge onto z = 0
    assert (loaded.detection.x, loaded.detection.y) == pytest.approx((0.25, 0.05), abs=1e-3)


def test_tips_are_shown_with_offsets_at_0_while_the_cell_gives_none(base: Path) -> None:
    cell = _cell()
    for joint in ARM:
        cell["chain"][joint]["offset_deg"] = None
    _write(base, cell)
    report = inspect_cell(ROBOT, registry_dir=base)
    assert not report.offsets_given and report.cell is None
    tip = report.spots["cube"]
    assert tip is not None
    zero = cell_read.tip_kinematics(SIGN, (0.0,) * 5, TOOL)
    assert (tip.x, tip.y, tip.z) == pytest.approx(zero.fk(cell["spots"]["cube"]["joints"])[:3])
    assert "spots.cube" not in {p.field for p in report.problems}


# ── what the skills and the planner take ──────────────────────────────────────────────


def test_skills_inputs_leave_no_key_for_a_default_to_fill(base: Path) -> None:
    _write(base, _cell())
    loaded = load_cell(ROBOT, registry_dir=base)
    inputs = skills_inputs(loaded)
    config = inputs.config
    assert config["control"] == {
        "vmax_deg_s": 30.0,
        "speed_scale": 1.0,
        "plan_margin_deg": cell_read.PLAN_MARGIN_DEG,
        "gripper_vmax_pct_s": 40.0,
        "yaw_period_deg": 180.0,
    }
    assert config["limits"] == _travel()
    assert config["workspace"] == _cell()["workspace"]
    bowl, cube = loaded.bowl_spot, loaded.detection
    assert bowl is not None and config["scene"] == {
        "bowl_xy": [bowl.x, bowl.y],
        "spots": {name: [spot.x, spot.y, spot.z] for name, spot in loaded.spots.items()},
        "bowl_check": "grip",
    }
    assert config["objects"] == {
        "cube": {"size_m": cube.object_m},
        "bowl": {"inner_xy_m": [0.12, 0.12], "wall_h_m": 0.04},
    }
    assert config["budgets"] == {"episode_timeout_s": DEFAULT_SEGMENT_S}
    assert K.JointMap.from_config(config) == loaded.joint_map()
    assert config["tcp"]["offset_m"] == list(TOOL)
    assert inputs.poses == {name: dict(loaded.poses[name]) for name in ("home", "look")}
    kin = inputs.kinematics
    assert kin.map.sign == SIGN and kin.map.offset_deg == OFFSETS
    assert kin.gripper_vmax_pct_s == 40.0
    assert np.allclose(kin.tcp_local_m, K.Kinematics(None, TOOL).tcp_local_m)
    assert inputs.kwargs() == {"kinematics": kin, "config": config, "poses": inputs.poses}
    again = skills_inputs(loaded)
    config["limits"]["gripper"][1] = 50.0
    assert again.config["limits"]["gripper"] == [0.0, 100.0] and again.kinematics is not kin


def test_the_skills_read_every_value_from_the_cell(base: Path) -> None:
    """The skills built on a cell's inputs take its speed, its travel less the margin, its box and
    its bowl, none of CaaP's values beside each key."""
    _write(base, _cell())
    loaded = load_cell(ROBOT, registry_dir=base)
    skills = Skills(SimpleNamespace(rate_hz=10.0), **skills_inputs(loaded).kwargs())
    assert skills.vmax == loaded.arm_deg_s and skills.speed_scale == 1.0
    margin = cell_read.PLAN_MARGIN_DEG
    for joint, (lo, hi) in loaded.travel.items():
        inside = 0.0 if joint == "gripper" else margin
        assert skills.limits[joint] == [lo + inside, hi - inside]
    assert skills.workspace == {axis: list(span) for axis, span in loaded.workspace.items()}
    bowl = loaded.bowl_spot
    assert bowl is not None and skills.bowl_pose() == (bowl.x, bowl.y)


# ── the planner's gripper speed ───────────────────────────────────────────────────────


def test_the_planner_keeps_caaps_gripper_speed_unless_given_another() -> None:
    assert K.Kinematics().gripper_vmax_pct_s == K.GRIPPER_VMAX_PCT_S
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="gripper_vmax_pct_s"):
            K.Kinematics(gripper_vmax_pct_s=bad)


def test_a_slower_gripper_refuses_a_close_the_default_allows() -> None:
    """The jaws closing in place, the arm still: CaaP's gripper speed takes it in 2 s, and a cell's
    slower one refuses it, names the gripper, and makes the path's floor its own."""
    planner = K.Kinematics()
    start, err = planner.ik(0.22, 0.0, 0.10, 0.0, DEFAULT_POSES["home"])
    assert err < K.IK_TOL_M and start[5] == 100.0
    limits = _travel()
    close = [(0.22, 0.0, 0.10, 0.0, 2.0, 1.0)]
    fast_enough = planner.plan_waypoints(close, start, limits, 120.0, 1.0, 0.02)[0]
    assert fast_enough.ok, fast_enough
    slow = K.Kinematics(gripper_vmax_pct_s=40.0)
    refused = slow.plan_waypoints(close, start, limits, 120.0, 1.0, 0.02)[0]
    assert not refused.ok and refused.reason == "too_fast" and refused.joint == "gripper"
    assert "limit 40 %/s" in (refused.detail or "")
    floor, _ = slow.min_feasible_duration(close, start, limits, 120.0)
    assert floor >= 100.0 * K.sigma_dot(0.5) / 40.0


# ── the marks' fit ────────────────────────────────────────────────────────────────────

MARK_PLACES = [(0.15, -0.12), (0.15, 0.10), (0.22, 0.0), (0.25, -0.15), (0.28, 0.12), (0.30, 0.0)]


def _marks(true_offsets: tuple[float, ...], **noise: float) -> list[cell_read.Mark]:
    """Marks on the table at `MARK_PLACES`, each with the joints that put the tip there through
    `true_offsets`, read at three tilts of the jaws, with ruler and reading noise where asked."""
    kin = _tip(SIGN, true_offsets, TOOL)
    rng = np.random.default_rng(7)
    marks = []
    for i, (x, y) in enumerate(MARK_PLACES):
        joints = _on_table(kin, x, y, tilt=(10.0, 20.0, 35.0)[i % 3])
        x_m, y_m, _, _ = kin.fk(joints)
        joints = {j: v + rng.normal(0.0, noise.get("reading_deg", 0.0)) for j, v in joints.items()}
        x_m += rng.normal(0.0, noise.get("ruler_m", 0.0))
        y_m += rng.normal(0.0, noise.get("ruler_m", 0.0))
        marks.append(cell_read.Mark(f"m{i + 1}", x_m, y_m, joints))
    return marks


def test_the_fit_recovers_the_offsets_that_placed_the_marks() -> None:
    truth = (3.0, -2.0, 1.5, -2.5, 0.0)
    fit = fit_marks(_marks(truth), sign=SIGN, offset_deg=None, tool_offset_m=TOOL)
    assert fit.settled and not fit.started_from_cell
    for i, joint in enumerate(FITTED):
        assert fit.offsets_deg[joint] == pytest.approx(truth[i], abs=1e-6), joint
    assert fit.offsets_deg["wrist_roll"] == 0.0  # kept, never fitted: the start's
    assert fit.rms_after_m < 1e-9 < 1e-3 < fit.rms_before_m
    assert all(mark.after_m < mark.before_m for mark in fit.marks)


def test_the_fit_keeps_the_rolls_offset_and_starts_from_the_cells() -> None:
    truth = (3.0, -2.0, 1.5, -2.5, 4.0)
    start = (2.0, -1.0, 1.0, -2.0, 4.0)
    fit = fit_marks(_marks(truth), sign=SIGN, offset_deg=start, tool_offset_m=TOOL)
    assert fit.started_from_cell and fit.offsets_deg["wrist_roll"] == 4.0
    for i, joint in enumerate(FITTED):
        assert fit.offsets_deg[joint] == pytest.approx(truth[i], abs=1e-6)


def test_with_noise_the_fit_lands_within_its_own_standard_errors() -> None:
    truth = (3.0, -2.0, 1.5, -2.5, 0.0)
    noisy = _marks(truth, reading_deg=0.3, ruler_m=0.001)
    fit = fit_marks(noisy, sign=SIGN, offset_deg=None, tool_offset_m=TOOL)
    assert fit.settled and fit.rms_after_m < fit.rms_before_m
    for i, joint in enumerate(FITTED):
        err = fit.stderr_deg[joint]
        assert 0 < err < math.inf
        assert abs(fit.offsets_deg[joint] - truth[i]) <= 4 * err, (joint, err)


def test_the_fit_needs_three_marks() -> None:
    marks = _marks((0.0,) * 5)
    assert LEAST_MARKS == 3
    with pytest.raises(ValueError, match="needs 3 marks"):
        fit_marks(marks[:2], sign=SIGN, offset_deg=None, tool_offset_m=TOOL)
    assert fit_marks(marks[:3], sign=SIGN, offset_deg=None, tool_offset_m=TOOL).settled


def test_marks_that_cannot_tell_an_offset_say_so_however_small_their_misses() -> None:
    """One reading copied three times is one mark: it gives three numbers for four offsets, so
    the fit matches it exactly and its misses are 0. The offsets it cannot tell have an infinite
    standard error and the note names them, where a standard error of 0 would claim them pinned."""
    one = _marks((3.0, -2.0, 1.5, -2.5, 0.0))[2]
    copies = [cell_read.Mark(f"m{i}", one.x_m + 0.004, one.y_m, one.joints) for i in range(3)]
    fit = fit_marks(copies, sign=SIGN, offset_deg=None, tool_offset_m=TOOL)
    assert fit.rms_after_m < 1e-9
    untold = [joint for joint, err in fit.stderr_deg.items() if math.isinf(err)]
    assert untold == list(FITTED), fit.stderr_deg  # one reading: no number left to judge by
    assert f"the marks do not tell {', '.join(untold)}" in fit.note()
    assert all(fit.to_json()["stderr_deg"][joint] is None for joint in untold)
    # one pose with three ruler readings: the pan is told, and the three joints that can trade
    # angles with the tip held still are not
    rulers = [cell_read.Mark(f"m{i}", one.x_m + 0.001 * i, one.y_m, one.joints) for i in range(3)]
    fit = fit_marks(rulers, sign=SIGN, offset_deg=None, tool_offset_m=TOOL)
    untold = [joint for joint, err in fit.stderr_deg.items() if math.isinf(err)]
    assert untold == ["shoulder_lift", "elbow_flex", "wrist_flex"], fit.stderr_deg
    assert 0 < fit.stderr_deg["shoulder_pan"] < math.inf
    spread = fit_marks(
        _marks((3.0, -2.0, 1.5, -2.5, 0.0), reading_deg=0.3),
        sign=SIGN,
        offset_deg=None,
        tool_offset_m=TOOL,
    )
    assert "do not tell" not in spread.note()


def test_the_rolls_offset_is_left_at_0_while_the_cell_gives_none() -> None:
    fit = fit_marks(
        _marks((3.0, -2.0, 1.5, -2.5, 0.0)), sign=SIGN, offset_deg=None, tool_offset_m=TOOL
    )
    assert "the wrist roll's offset is left at 0, as the cell gives no offsets yet" in fit.note()
    assert f"{roll_lever_m(TOOL) * 1000:.0f} mm off the roll's axis" in fit.note()
    assert roll_lever_m(TOOL) == pytest.approx(0.012, abs=5e-5)


def test_the_rolls_lever_is_how_far_a_degree_of_roll_moves_the_tip() -> None:
    q = np.radians([0.0, 10.0, 30.0, 60.0, 0.0])
    turned = q + np.radians([0.0, 0.0, 0.0, 0.0, 1.0])
    local = chain.site_point(TOOL)
    moved = float(np.linalg.norm(chain.point(turned, local) - chain.point(q, local)))
    assert moved == pytest.approx(roll_lever_m(TOOL) * math.radians(1.0), rel=1e-4)


def test_inspect_fits_the_cells_marks_and_says_when_it_cannot(base: Path) -> None:
    cell = _cell()
    marks = _marks(OFFSETS)
    cell["marks"] = {m.name: {"x_m": m.x_m, "y_m": m.y_m, "joints": dict(m.joints)} for m in marks}
    _write(base, cell)
    report = inspect_cell(ROBOT, registry_dir=base)
    assert report.ok and report.fit is not None and report.fit.started_from_cell
    for i, joint in enumerate(FITTED):
        assert report.fit.offsets_deg[joint] == pytest.approx(OFFSETS[i], abs=1e-6)
    assert "the wrist roll's offset is kept" in report.fit_note
    assert report.cell is not None and set(report.cell.marks) == {m.name for m in marks}
    cell["marks"] = {name: cell["marks"][name] for name in ("m1", "m2")}
    _write(base, cell)
    assert "the fit needs 3" in inspect_cell(ROBOT, registry_dir=base).fit_note
    del cell["marks"]
    _write(base, cell)
    assert inspect_cell(ROBOT, registry_dir=base).fit_note.startswith("no marks")


def test_the_report_is_the_jsons_shape(base: Path) -> None:
    _write(base, _cell())
    said = inspect_cell(ROBOT, registry_dir=base).to_json()
    assert said["ok"] is True and said["problems"] == [] and said["robot"] == ROBOT
    assert said["spots"]["cube"]["detect"] is True and said["spots"]["bowl"]["bowl"] is True
    assert set(said["spots"]["cube"]["tip"]) == {"x", "y", "z", "yaw_deg"}
    assert said["fit"] is None and said["fit_note"].startswith("no marks")
