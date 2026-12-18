"""`roboglot caap cell new|show`: the core's commands over an arm's cell, which load
roboglot-caap only when they run, and show's warning of an arm whose rest pose puts a joint
outside its travel or near an end.

Every registry is the test's own folder, named with --registry-dir, beside the scratch one conftest
points ROBOGLOT_REGISTRY_DIR at; no test reads a person's ~/.roboglot or touches an arm.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from roboglot.cli import app
from roboglot.registry import Registry, RobotEntry
from roboglot_lerobot.real import OUT_OF_RANGE_DEG
from roboglot_lerobot.verbs import TOL_DEG
from tests.test_caap_cell import ARM, ROBOT, _cell, _marks, _write

runner = CliRunner()


def _reg(base: Path) -> list[str]:
    return ["--registry-dir", str(base)]


@pytest.fixture
def base(tmp_path: Path) -> Path:
    base = tmp_path / "registry"
    registry = Registry(base)
    registry.add_robot(RobotEntry(name=ROBOT, spec="lerobot:real", address="COM9"))
    registry.add_robot(RobotEntry(name="duck", spec="microduck:mock"))
    return base


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_group_and_its_commands_are_in_the_help() -> None:
    said = runner.invoke(app, ["--help"])
    assert said.exit_code == 0 and "caap" in said.output
    group = runner.invoke(app, ["caap", "--help"])
    assert group.exit_code == 0 and "cell" in group.output and "check" in group.output
    assert "roboglot[caap]" in _flat(group.output)
    cell = runner.invoke(app, ["caap", "cell", "--help"])
    assert cell.exit_code == 0 and "new" in cell.output and "show" in cell.output


def test_new_writes_the_template_once_and_never_over_a_cell(base: Path) -> None:
    wrote = runner.invoke(app, ["caap", "cell", "new", "--robot", ROBOT, *_reg(base)])
    assert wrote.exit_code == 0, wrote.output
    path = base / "caap" / "cells" / f"{ROBOT}.yaml"
    assert path.is_file()
    assert f"wrote the template of {ROBOT}'s cell" in wrote.output
    assert f"roboglot caap cell show --robot {ROBOT}" in _flat(wrote.output)
    before = path.read_bytes()
    again = runner.invoke(app, ["caap", "cell", "new", "--robot", ROBOT, *_reg(base)])
    assert again.exit_code == 1 and "has a cell already" in _flat(again.output)
    assert "Traceback" not in again.output and path.read_bytes() == before


def test_show_lists_every_gap_of_the_template_by_its_field_and_fails(base: Path) -> None:
    runner.invoke(app, ["caap", "cell", "new", "--robot", ROBOT, *_reg(base)])
    shown = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, *_reg(base)])
    assert shown.exit_code == 1, shown.output
    said = _flat(shown.output)
    for field in ("poses.home.shoulder_pan", "chain.wrist_roll.sign", "travel.gripper"):
        assert f"{field}: is empty" in said
    assert f"{ROBOT}'s cell has 47 problems" in said
    assert "Traceback" not in shown.output


def test_show_on_a_whole_cell_prints_its_tips_and_its_sha256(base: Path) -> None:
    path = _write(base, _cell())
    shown = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, *_reg(base)])
    assert shown.exit_code == 0, shown.output
    said = _flat(shown.output)
    assert f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}" in said
    assert f"{ROBOT}'s cell is whole" in said
    assert "spot, detect" in said and "marks' fit: no marks" in said
    # the rest of each spot's line as --json gives it, whatever the terminal's width folds
    said_json = json.loads(
        runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, "--json", *_reg(base)]).stdout
    )
    assert said_json["spots"]["cube"]["object_m"] == 0.03
    assert said_json["bowl"] == {"spot": "bowl", "inner_m": [0.12, 0.12], "wall_h_m": 0.04}


@pytest.mark.parametrize(
    ("given", "code", "shown"),
    [
        (None, 0, "yaw period 180 degrees, the default, as the cell leaves it out"),
        (90.0, 0, "yaw period 90 degrees"),
        (360.0, 0, "yaw period 360 degrees"),
        (45.0, 1, "yaw period -"),
    ],
)
def test_show_prints_the_yaw_period_and_says_when_it_is_the_default(
    base: Path, given: float | None, code: int, shown: str
) -> None:
    """Every plan takes the cell's yaw period, so `show` prints it, and says when it is the half
    turn a cell that leaves the line out gets; a wrong one is a dash and a problem below."""
    _write(base, _cell() if given is None else _cell(yaw_period_deg=given))
    out = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, *_reg(base)])
    assert out.exit_code == code, out.output
    said = _flat(out.output)
    assert shown in said
    assert ("the default, as the cell leaves it out" in said) is (given is None)


def test_show_prints_the_marks_fit_as_a_suggestion(base: Path) -> None:
    cell = _cell()
    marks = _marks((3.0, -2.0, 1.5, -2.5, -1.0))
    cell["marks"] = {m.name: {"x_m": m.x_m, "y_m": m.y_m, "joints": dict(m.joints)} for m in marks}
    _write(base, cell)
    shown = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, *_reg(base)])
    assert shown.exit_code == 0, shown.output
    said = _flat(shown.output)
    assert "offsets the marks fit" in said and "mm off the tip" in said
    assert "it suggests, and writes nothing" in said


def test_show_json_is_one_object_and_fails_as_the_text_does(base: Path) -> None:
    _write(base, _cell())
    whole = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, "--json", *_reg(base)])
    assert whole.exit_code == 0, whole.output
    lines = whole.stdout.splitlines()
    assert len(lines) == 1
    said = json.loads(lines[0])
    assert said["ok"] is True and said["robot"] == ROBOT and len(said["sha256"]) == 64
    cell = _cell()
    cell["speeds"]["arm_deg_s"] = 0
    _write(base, cell)
    broken = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, "--json", *_reg(base)])
    assert broken.exit_code == 1
    said = json.loads(broken.stdout)
    assert said["ok"] is False and said["problems"][0]["field"] == "speeds.arm_deg_s"


# ── the arm's rest pose against the travel ──────────────────────────────────────────────


def _rest(base: Path, **moved: float) -> dict[str, float]:
    """ROBOT's rest pose in the registry at `base`, as `roboglot robot rest-pose` records one:
    the test cell's home on every body joint, each joint in `moved` at its angle there instead."""
    home = _cell()["poses"]["home"]
    pose = {joint: float(home[joint]) for joint in ARM} | dict(moved)
    Registry(base).update_robot(ROBOT, {"rest_pose": pose})
    return pose


def _shown(base: Path, *flags: str) -> tuple[int, str]:
    shown = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, *flags, *_reg(base)])
    return shown.exit_code, shown.output


FOLLOWS = (
    "A program cannot move a joint that reads outside its travel, since Roboglot leaves it out of "
    "every goal a program sends, so a run that starts from the rest pose with one there stalls on "
    "the first move that needs it, or refuses to start the program at all where the joint reads "
    f"more than {OUT_OF_RANGE_DEG:g} degrees outside. Calibrate the arm again with the fold inside "
    "the travel (lerobot-calibrate) and give the cell the travel roboglot doctor then prints, or "
    f"record a rest pose more than {TOL_DEG:g} degrees inside the travel (roboglot robot "
    f"rest-pose {ROBOT})"
)
"""What the warning says follows for a run, and what to do."""
NEAR = (
    f"With the arm at rest, a joint can read up to {TOL_DEG:g} degrees from its pose, so one that "
    "close to an end can read outside its travel. "
)
"""What the warning adds where a joint is inside its travel, near an end."""


def test_show_warns_of_a_rest_pose_a_hair_outside_the_travel_and_the_cell_is_whole_still(
    base: Path,
) -> None:
    """A warning, not a problem: the cell is whole and show exits 0, as without it. The angle is
    said to every digit, so one just past an end never reads as the end."""
    _write(base, _cell())
    lo, hi = _cell()["travel"]["shoulder_lift"]
    lift = math.nextafter(lo, -math.inf)
    _rest(base, shoulder_lift=lift)
    code, output = _shown(base)
    assert code == 0, output
    said = _flat(output)
    assert (
        f"{ROBOT}'s rest pose puts shoulder_lift at {lift!r}, outside its travel of "
        f"{lo:g}..{hi:g}. {FOLLOWS}"
    ) in said, said
    assert f"{ROBOT}'s cell is whole" in said and NEAR not in said


@pytest.mark.parametrize("inside", [0.0, TOL_DEG / 2, TOL_DEG], ids=["at", "half", "all"])
@pytest.mark.parametrize("end", ["lower", "upper"])
def test_show_warns_of_a_rest_pose_at_most_tol_deg_inside_either_end(
    base: Path, end: str, inside: float
) -> None:
    """With the arm at rest a joint may read up to `TOL_DEG` from its pose, so a pose that close
    to an end, at it or at the distance itself, is warned of, with how far inside it is."""
    _write(base, _cell())
    lo, hi = _cell()["travel"]["shoulder_lift"]
    lift = lo + inside if end == "lower" else hi - inside
    _rest(base, shoulder_lift=lift)
    code, output = _shown(base)
    assert code == 0, output
    said = _flat(output)
    where = "the end of its travel" if inside == 0 else f"{inside:.1f} degrees inside its travel"
    assert (
        f"{ROBOT}'s rest pose puts shoulder_lift at {lift:g}, {where} of {lo:g}..{hi:g}. "
        f"{NEAR}{FOLLOWS}"
    ) in said, said
    assert f"{ROBOT}'s cell is whole" in said


@pytest.mark.parametrize("rest", ["none", "past tol_deg inside", "the gripper outside"])
def test_show_says_nothing_new_of_a_rest_pose_well_inside_the_travel_or_of_none(
    base: Path, rest: str
) -> None:
    """Show says what it said before the warning, word for word: of an arm with no rest pose, of
    one whose every body joint is more than `TOL_DEG` inside its travel, if only by a hair, and of
    the gripper, which a rest move never drives, wherever the pose puts it."""
    _write(base, _cell())
    before = _shown(base)
    lo, _ = _cell()["travel"]["shoulder_lift"]
    gripper_lo, _ = _cell()["travel"]["gripper"]
    if rest == "past tol_deg inside":
        _rest(base, shoulder_lift=math.nextafter(lo + TOL_DEG, math.inf))
    elif rest == "the gripper outside":
        _rest(base, gripper=gripper_lo - TOL_DEG)
    assert _shown(base) == before
    assert before[0] == 0 and "rest pose" not in _flat(before[1])
    code, output = _shown(base, "--json")
    assert code == 0 and json.loads(output)["rest_at_edges"] == [], output


def test_show_warns_of_each_joint_at_an_edge_with_json_and_none_the_cell_gives_no_travel_for(
    base: Path,
) -> None:
    """Every joint at an edge in one warning, in the pose's order; none whose travel the cell
    does not give, though the cell then has a problem of its own, which show exits 1 for as
    ever; and --json gives each with its travel, outside or how far inside."""
    cell = _cell()
    lift_lo, lift_hi = cell["travel"]["shoulder_lift"]
    _, wrist_hi = cell["travel"]["wrist_flex"]
    pose = _rest(base, shoulder_lift=lift_lo - TOL_DEG, wrist_flex=wrist_hi - TOL_DEG / 2)
    _write(base, cell)
    code, output = _shown(base)
    assert code == 0, output
    lift, wrist = pose["shoulder_lift"], pose["wrist_flex"]
    assert (
        f"{ROBOT}'s rest pose puts shoulder_lift at {lift:g}, outside its travel of "
        f"{lift_lo:g}..{lift_hi:g}; and wrist_flex at {wrist:g}, {TOL_DEG / 2:.1f} degrees inside "
        f"its travel of {-wrist_hi:g}..{wrist_hi:g}. {NEAR}{FOLLOWS}"
    ) in _flat(output), output
    code, output = _shown(base, "--json")
    said = json.loads(output)
    assert code == 0 and said["ok"] is True, output
    assert said["rest_at_edges"] == [
        {
            "joint": "shoulder_lift",
            "rest_deg": lift,
            "travel": [lift_lo, lift_hi],
            "outside": True,
            "inside_deg": None,
        },
        {
            "joint": "wrist_flex",
            "rest_deg": wrist,
            "travel": cell["travel"]["wrist_flex"],
            "outside": False,
            "inside_deg": TOL_DEG / 2,
        },
    ]
    del cell["travel"]["shoulder_lift"]
    _write(base, cell)
    code, output = _shown(base)
    said_text = _flat(output)
    assert code == 1 and "travel.shoulder_lift" in said_text, output
    assert f"{ROBOT}'s rest pose puts wrist_flex at {wrist:g}," in said_text, said_text
    assert "puts shoulder_lift" not in said_text and "; and " not in said_text


@pytest.mark.parametrize(
    ("robot", "needle"),
    [
        ("nobody", "no robot called 'nobody' is registered"),
        ("duck", "registered as microduck:mock, and a cell is for an SO-101"),
    ],
)
def test_a_robot_that_is_no_registered_so101_is_refused_in_one_line(
    base: Path, robot: str, needle: str
) -> None:
    for command in ("new", "show"):
        refused = runner.invoke(app, ["caap", "cell", command, "--robot", robot, *_reg(base)])
        assert refused.exit_code == 1 and needle in _flat(refused.output)
        assert "Traceback" not in refused.output
    said = runner.invoke(app, ["caap", "cell", "show", "--robot", robot, "--json", *_reg(base)])
    assert said.exit_code == 1
    refused_json = json.loads(said.stdout)
    assert refused_json["ok"] is False and needle in refused_json["problems"][0]["problem"]
    assert not (base / "caap").exists()


def test_a_yaml_mistake_is_refused_with_its_line(base: Path) -> None:
    text = yaml.safe_dump(_cell(), sort_keys=False) + "detect: bowl\n"
    _write(base, text)
    shown = runner.invoke(app, ["caap", "cell", "show", "--robot", ROBOT, *_reg(base)])
    assert shown.exit_code == 1 and "'detect' is given twice" in _flat(shown.output)


def test_without_roboglot_caap_the_commands_name_the_extra(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "roboglot_caap", None)
    for command in ("new", "show"):
        refused = runner.invoke(app, ["caap", "cell", command, "--robot", ROBOT, *_reg(base)])
        assert refused.exit_code == 1, refused.output
        assert "uv pip install 'roboglot[caap]'" in _flat(refused.output)
