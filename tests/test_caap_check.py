"""A program checked on an arm's cell before the arm (`roboglot_caap.check`), and the skills on a
cell, which take every value from it and none from CaaP's simulator: the poses, the limits, the
box, the bowl, `spot()`, the detection spot, the yaw a program gives, and `cube_in_bowl()` from the
grip history.

A check plays over the dry run's world through Roboglot's real backend, from the cell's home and
from the arm's rest pose where the registry records one. A `ListedHost` calls the skills in this
process, where a test needs no program text run; the sandbox's own host runs one where it does,
and only where it starts a child. Every registry is the test's own folder, and nothing touches an
arm."""

from __future__ import annotations

import copy
import errno
import importlib.metadata
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import roboglot_lerobot.source
from roboglot.cli import app
from roboglot.glotfile.schema import DEFAULT_SEGMENT_S, SEGMENT_MAX_S
from roboglot.registry import Registry
from roboglot_caap import check as C
from roboglot_caap.cell import CellSenses, cap_speed, load_cell, skills_inputs
from roboglot_caap.cell.read import Cell, RestAtEdge
from roboglot_caap.hashing import program_sha256
from roboglot_caap.passes import (
    SOURCE_HEX,
    ArmCode,
    latest_pass,
    lerobot_version,
    passes_path,
)
from roboglot_caap.runner.policy_host import SandboxRefused, sandbox_refusal
from roboglot_caap.runner.program import RATE_HZ
from roboglot_caap.runner.sandbox import check_ast
from roboglot_caap.so101 import kinematics as K
from roboglot_caap.so101 import skills as S
from roboglot_caap.so101.dryrun import episode
from roboglot_caap.so101.dryrun.world import Bowl
from roboglot_caap.so101.holding import holding
from roboglot_caap.so101.senses import Reading
from roboglot_caap.so101.skills import SKILL_NAMES, Skills, skills_docs
from roboglot_caap.so101.types import JOINTS, Detection
from roboglot_lerobot.real import MAX_STEP_DEG, OUT_OF_RANGE_DEG, SETTLE_GAP_S
from roboglot_lerobot.verbs import GRIPPER_CLOSED, GRIPPER_OPEN
from tests.caap_helpers import skip_where_the_host_refuses
from tests.test_caap_cell import ARM, ROBOT, _cell, _drop, _on_table, _registry, _tip, _write
from tests.test_caap_runner import MID, UNREAD, ListedHost, Standing, _gripper
from tests.test_glot_policy import _v3

runner = CliRunner()

SEED_PROGRAM = Path(__file__).resolve().parents[1] / "caap" / "policies" / "seed_policy.py"
"""CaaP's seed program, byte for byte as CaaP 0.1 ran it."""

PLAYS = (
    "PARAMS = {}\n\n"
    "def run(s):\n"
    "    s.look()\n"
    "    x, y, yaw = s.detect_cube()\n"
    "    s.log('cube at ' + str(x) + ' ' + str(y))\n"
    "    s.log('bowl at ' + str(s.bowl_pose()) + ', spot ' + str(s.spot('cube')))\n"
    "    s.go_home()\n"
    "    return 'done'\n"
)
"""A program that looks, finds the cell's cube, names the bowl and a spot, and goes home: what a
check of a program with no grasp in it plays."""
TURNED = "PARAMS = {}\nimport os\n\ndef run(s):\n    return 'done'\n"
"""A program the sandbox's check turns away before anything runs."""


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return _registry(tmp_path / "registry")


def _loaded(base: Path, cell: dict[str, Any] | None = None, **changes: Any) -> Cell:
    _write(base, _cell(**changes) if cell is None else cell)
    return load_cell(ROBOT, registry_dir=base)


def _program(folder: Path, text: str = UNREAD, name: str = "program.py") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    with open(path, "w", encoding="utf-8", newline="") as out:
        out.write(text)
    return path


def _check(
    path: Path,
    cell: Cell,
    host: Any = None,
    *,
    segment_s: float = DEFAULT_SEGMENT_S,
    record: bool = True,
) -> C.CheckResult:
    (result,) = C.check_programs([path], cell, segment_s=segment_s, host=host, record=record)
    return result


def _skills(cell: Cell, backend: Any = None, **inputs: Any) -> Skills:
    given = skills_inputs(cell).kwargs() | inputs
    return Skills(backend or SimpleNamespace(rate_hz=RATE_HZ), **given)


def _made(host: ListedHost, name: str) -> list[Any]:
    return [value for called, value in host.made if called == name]


def _home(result: C.CheckResult) -> C.Play:
    """The play from the cell's home, which every program the sandbox's check lets through has."""
    assert result.home is not None, result
    return result.home


# ── the skills on a cell fill in nothing ──────────────────────────────────────────────


SKILLS_READ = [
    "control",
    "control.vmax_deg_s",
    "control.speed_scale",
    "control.plan_margin_deg",
    "limits",
    *(f"limits.{joint}" for joint in JOINTS),
    "workspace",
    "workspace.x",
    "workspace.y",
    "workspace.z",
    "scene",
    "scene.bowl_xy",
    "objects",
    "objects.cube",
    "objects.cube.size_m",
    "objects.bowl",
    "objects.bowl.inner_xy_m",
]
"""Every key of an arm's configuration the skills read and a cell gives, which the skills once
filled in with CaaP's value where it was left out: its speed scale of 0.5, its limits, its box,
its bowl at (0.22, -0.08)."""


@pytest.mark.parametrize("key", SKILLS_READ)
def test_a_key_the_skills_read_left_out_is_refused_by_its_name(base: Path, key: str) -> None:
    inputs = skills_inputs(_loaded(base))
    _drop(key)(inputs.config)
    with pytest.raises(ValueError, match=rf"configuration has no {re.escape(key)}(,|\Z)"):
        Skills(SimpleNamespace(rate_hz=RATE_HZ), **inputs.kwargs())


def test_a_key_the_skills_may_go_without_takes_no_value_of_caaps_in_its_place(base: Path) -> None:
    """The three keys a configuration may leave out mean what an arm with nothing to say means: a
    yaw period of a half turn, as jaws turned half a turn close on the same two faces, where
    CaaP's cube task says 90; no spots, so `spot()` names none; and a bowl check by the senses,
    which asks for the CHECK pose, which no cell gives."""
    loaded = _loaded(base)
    inputs = skills_inputs(loaded)
    assert S.load_config()["control"]["yaw_period_deg"] == 90.0
    for key in ("control.yaw_period_deg", "scene.spots", "scene.bowl_check"):
        _drop(key)(inputs.config)
    skills = Skills(SimpleNamespace(rate_hz=RATE_HZ), **inputs.kwargs())
    assert skills.yaw_period_deg == 180.0
    with pytest.raises(ValueError, match="has no spot 'cube'; its spots: none"):
        skills.spot("cube")
    with pytest.raises(ValueError, match="the arm has no check pose; its poses are: home, look"):
        skills.cube_in_bowl()


@pytest.mark.parametrize(("given", "used"), [(90, 90.0), (180.0, 180.0), (360, 360.0)])
def test_a_yaw_period_is_a_quarter_turn_a_half_or_a_full_one(
    base: Path, given: float, used: float
) -> None:
    inputs = skills_inputs(_loaded(base))
    inputs.config["control"]["yaw_period_deg"] = given
    assert Skills(SimpleNamespace(rate_hz=RATE_HZ), **inputs.kwargs()).yaw_period_deg == used


@pytest.mark.parametrize("given", [45.0, 270.0, 720.0, -90.0, 0, None, True, "90", math.nan])
def test_any_other_yaw_period_is_refused(base: Path, given: Any) -> None:
    """Null among them: it meant none once, which is a full turn now, so it is refused rather than
    read as the default the key left out gets."""
    inputs = skills_inputs(_loaded(base))
    inputs.config["control"]["yaw_period_deg"] = given
    with pytest.raises(ValueError, match=r"control\.yaw_period_deg"):
        Skills(SimpleNamespace(rate_hz=RATE_HZ), **inputs.kwargs())


def test_the_jaws_keep_to_the_arms_planner_and_a_planner_without_a_speed_is_refused(
    base: Path,
) -> None:
    """A close of the whole gripper takes as long as the cell's gripper speed says, where every
    move of the jaws once kept to CaaP's 450 a second, and a planner that gives no top speed for
    the jaws is no planner for an arm."""
    loaded = _loaded(base)
    skills = _skills(loaded, Standing(RATE_HZ))
    assert skills.jaws_pct_s == loaded.gripper_per_s == 40.0
    skills.close_gripper()
    assert skills.telemetry()["floor_s"] == pytest.approx(1.875 * 100.0 / 40.0, abs=1e-3)
    for planner in (
        SimpleNamespace(),
        SimpleNamespace(gripper_vmax_pct_s=True),
        SimpleNamespace(gripper_vmax_pct_s=0.0),
        SimpleNamespace(gripper_vmax_pct_s=math.inf),
    ):
        with pytest.raises(ValueError, match="gripper_vmax_pct_s"):
            _skills(loaded, kinematics=planner)


def test_a_pose_the_cell_does_not_give_is_refused_where_a_skill_needs_it(base: Path) -> None:
    """The skills move to the poses a cell gives and to no other, where they once moved to CaaP's
    own for a pose left out: one left out, or a joint a pose leaves out, is refused at the skill
    that needs it, before anything moves."""
    loaded = _loaded(base)
    poses = skills_inputs(loaded).poses
    for pose, skill in (("look", "look"), ("home", "go_home"), ("home", "recover")):
        some = {name: joints for name, joints in poses.items() if name != pose}
        arm = Standing(RATE_HZ)
        with pytest.raises(ValueError, match=f"the arm has no {pose} pose"):
            getattr(_skills(loaded, arm, poses=some), skill)()
        assert arm.sent == []
    short = copy.deepcopy(poses)
    del short["look"]["wrist_roll"]
    arm = Standing(RATE_HZ)
    with pytest.raises(ValueError, match="the arm's look pose gives no wrist_roll"):
        _skills(loaded, arm, poses=short).look()
    assert arm.sent == []


def test_nothing_of_caaps_cube_task_is_read_on_the_way_to_a_check(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check reads its cell and nothing of CaaP's: with every way to CaaP's poses, its
    configuration, its planner and its cube scene a failure, a program that looks, finds the
    cube, closes and opens the jaws, asks about the bowl and goes home still passes."""

    def read(what: str) -> Any:
        def failed(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"the check read {what}")

        return failed

    monkeypatch.setattr(S, "DEFAULT_POSES", {})
    for module, names in (
        (S, ("cube_task", "load_config", "load_poses")),
        (K, ("default",)),
        (episode, ("cube_task", "load_config", "cube_scene")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, read(f"{module.__name__}.{name}"))
    host = ListedHost(
        [
            ("look",),
            ("detect_cube",),
            ("spot", "cube"),
            ("bowl_pose",),
            ("close_gripper",),
            ("open_gripper",),
            ("cube_in_bowl",),
            ("go_home",),
        ]
    )
    result = _check(_program(tmp_path), _loaded(base), host, segment_s=30.0)
    assert result.passed, result
    assert [called for called, _ in host.made] == [name for name, *_ in host.calls]


# ── what a program learns on a cell ───────────────────────────────────────────────────


def test_spot_gives_each_spot_of_the_cell_and_refuses_another(base: Path) -> None:
    loaded = _loaded(base)
    skills = _skills(loaded)
    for name, spot in loaded.spots.items():
        assert skills.spot(name) == (spot.x, spot.y, spot.z)
    with pytest.raises(ValueError, match="has no spot 'plate'; its spots: bowl, cube"):
        skills.spot("plate")
    assert "spot" in SKILL_NAMES and "s.spot(name: " in skills_docs()
    assert check_ast("PARAMS = {}\ndef run(s):\n    s.spot('cube')\n    return 'done'\n") == []


def test_a_table_with_no_bowl_has_no_bowl_pose_and_nothing_in_a_bowl(base: Path) -> None:
    cell = _cell()
    del cell["bowl"], cell["spots"]["bowl"]
    skills = _skills(_loaded(base, cell))
    with pytest.raises(ValueError, match="bowl_pose: this arm's table has no bowl"):
        skills.bowl_pose()
    assert skills.cube_in_bowl() is False
    assert "cube_in_bowl: False, this arm's table has no bowl" in skills.telemetry()["log"][-1]


def test_a_detection_is_the_cells_detection_spot_and_only_at_the_look_pose(base: Path) -> None:
    """As CaaP's real backend answered with its taught spot: at the LOOK pose within 6 degrees on
    every arm joint, the spot's x and y at its yaw, 0 where the cell gives none, and nothing
    elsewhere; and a refinement is the last detection at the LOOK pose."""
    loaded = _loaded(base)
    senses = CellSenses(loaded)
    look = dict(loaded.poses["look"])
    spot = loaded.detection
    assert senses.refine_cube(0.05, Reading(0, 0.0, look)) is None
    found = senses.detect_cube(Reading(0, 0.0, look))
    assert found == Detection(spot.x, spot.y, 0.0, conf=0.5)
    for joint in ARM:
        assert senses.detect_cube(Reading(0, 0.0, look | {joint: look[joint] - 5.9})) == found
        assert senses.detect_cube(Reading(0, 0.0, look | {joint: look[joint] + 6.1})) is None
    home = Reading(0, 0.0, dict(loaded.poses["home"]))
    assert senses.detect_cube(home) is None and senses.refine_cube(0.05, home) == found
    turned = _cell()
    turned["spots"]["cube"]["yaw_deg"] = 30.0
    seen = CellSenses(_loaded(base, turned)).detect_cube(Reading(0, 0.0, look))
    assert seen is not None and seen.yaw_deg == 30.0


def test_the_senses_hold_by_the_arms_rule_and_are_never_asked_about_the_bowl(base: Path) -> None:
    senses = CellSenses(_loaded(base))
    for reading in (_gripper(MID, MID, sent=0.0), _gripper(MID, MID, sent=MID), Reading(0, 0, {})):
        assert senses.is_holding(reading) is holding(reading)
    assert senses.is_holding(_gripper(MID, MID, sent=0.0))
    with pytest.raises(RuntimeError, match="no camera checks the bowl on this arm"):
        senses.cube_in_bowl(Reading(0, 0.0, {}))


def test_a_cell_spot_answers_detect_cube_in_a_check(base: Path, tmp_path: Path) -> None:
    """Nothing is found before a look, and the detection spot after it, at the hover above it too:
    on an arm as fast as the step cap lets it go, since `refine_cube()` gives its hover from the
    LOOK pose 4 s at the most, too little at the test cell's 30 degrees a second."""
    loaded = _loaded(base, speeds={"arm_deg_s": 50.0, "gripper_per_s": 50.0})
    host = ListedHost([("detect_cube",), ("look",), ("detect_cube",), ("refine_cube", 0.05)])
    assert _check(_program(tmp_path), loaded, host, record=False).passed
    spot = loaded.detection
    assert _made(host, "look") == [True]
    assert _made(host, "detect_cube") == [None, (spot.x, spot.y, 0.0)]
    assert _made(host, "refine_cube") == [(spot.x, spot.y, 0.0)]


# ── the bowl from the grip history ────────────────────────────────────────────────────


class Jaws:
    """A backend for the skills alone: an arm that goes at once wherever it is sent, whose jaws
    close on a cube while `cube` says one is between them, stopping at `ON_CUBE` short of any
    tighter goal, and read so, as a real gripper on a cube reads. It answers no bowl's check."""

    name = "jaws"
    ON_CUBE = 20.0

    def __init__(self, pose: Mapping[str, float]) -> None:
        self.rate_hz = RATE_HZ
        self.joints = {joint: float(pose[joint]) for joint in JOINTS}
        self.sent: dict[str, float] = {}
        self.cube = False

    def reading(self) -> Reading:
        opening = self.joints["gripper"]
        trace = ((0.0, opening), (SETTLE_GAP_S, opening))
        return Reading(0, SETTLE_GAP_S, dict(self.joints), dict(self.sent), gripper=trace)

    def get_joints(self) -> dict[str, float]:
        return dict(self.joints)

    def set_joints(self, target: Mapping[str, float]) -> None:
        self.sent = {joint: float(value) for joint, value in target.items()}
        self.joints.update(self.sent)
        if self.cube:
            self.joints["gripper"] = max(self.joints["gripper"], self.ON_CUBE)

    def hold(self, seconds: float) -> None:
        pass

    def now(self) -> float:
        return 0.0

    def is_holding(self) -> bool:
        return holding(self.reading())

    def cube_in_bowl(self) -> bool:
        raise AssertionError("the skills asked the backend whether the cube is in the bowl")


def _carry(skills: Skills, jaws: Jaws, to: Sequence[float], *, grasp: bool = True) -> None:
    """Close the jaws on the cube's spot, with a cube there where `grasp` says, and carry what
    they hold to `to`, 12 cm up."""
    x, y, _ = skills.spot("cube")
    assert skills.move_to(x, y, 0.10, 0.0, 8.0)
    jaws.cube = grasp
    skills.close_gripper()
    assert skills.is_holding() is grasp
    assert skills.move_to(to[0], to[1], 0.12, 0.0, 8.0)


@pytest.mark.parametrize(
    ("grasp", "where", "opened", "inside"),
    [
        (True, "bowl", True, True),
        (True, "cube", True, False),
        (False, "bowl", True, False),
        (True, "bowl", False, False),
    ],
    ids=["let go over the bowl", "let go elsewhere", "held nothing", "never let go"],
)
def test_cube_in_bowl_on_a_cell_is_held_then_let_go_over_the_bowl(
    base: Path, grasp: bool, where: str, opened: bool, inside: bool
) -> None:
    """With no camera on the bowl, `cube_in_bowl()` answers as CaaP's real backend did from the
    grip history: True only once the jaws held something and let go of it over the bowl. Nothing
    moves, the backend is not asked, and the log says once that the answer is inferred."""
    loaded = _loaded(base)
    jaws = Jaws(loaded.poses["home"])
    skills = _skills(loaded, jaws)
    over = skills.bowl_pose() if where == "bowl" else skills.spot("cube")[:2]
    _carry(skills, jaws, over, grasp=grasp)
    if opened:
        skills.open_gripper()
    before = dict(jaws.joints)
    assert skills.cube_in_bowl() is inside
    assert skills.cube_in_bowl() is inside and jaws.joints == before
    said = [line for line in skills.telemetry()["log"] if "inferred from the grip history" in line]
    assert len(said) == 1, skills.telemetry()["log"]


def test_only_the_last_release_counts(base: Path) -> None:
    """Held again after a release over the bowl, and let go elsewhere: not in the bowl, as in
    CaaP's history, where holding clears the release before it."""
    loaded = _loaded(base)
    jaws = Jaws(loaded.poses["home"])
    skills = _skills(loaded, jaws)
    _carry(skills, jaws, skills.bowl_pose())
    skills.open_gripper()
    assert skills.cube_in_bowl()
    _carry(skills, jaws, skills.spot("cube")[:2])
    assert not skills.cube_in_bowl()
    skills.open_gripper()
    assert not skills.cube_in_bowl()


def test_jaws_opened_a_little_past_the_cube_let_go_of_it(base: Path) -> None:
    """The release is the first goal that squeezes the cube no more, where the arm's rule for a
    grasp stops: jaws opened to a little past the cube let go of it over the bowl, where CaaP's
    release, a goal past 25, would have waited for more."""
    loaded = _loaded(base)
    jaws = Jaws(loaded.poses["home"])
    skills = _skills(loaded, jaws)
    _carry(skills, jaws, skills.bowl_pose())
    skills.open_gripper(Jaws.ON_CUBE + 2.0)
    assert skills.cube_in_bowl()


def test_a_reading_as_the_jaws_start_to_open_keeps_the_hold(base: Path) -> None:
    """A reading of jaws not holding ends the hold with no release only where the jaws read
    tighter than the cube held them. One taken as they start to open, its goal come within the
    arm's gap of jaws that read a little tighter than at the grasp, keeps the hold, so the open
    that follows still lets go over the bowl."""
    loaded = _loaded(base)
    jaws = Jaws(loaded.poses["home"])
    skills = _skills(loaded, jaws)
    _carry(skills, jaws, skills.bowl_pose())
    goal = [jaws.joints[joint] for joint in JOINTS]
    goal[5] = Jaws.ON_CUBE - 0.6  # still squeezing by more than the arm's gap
    skills._send(goal)
    jaws.joints["gripper"] = Jaws.ON_CUBE - 0.2  # the cube eases a little in the jaws
    reading = skills._reading()
    assert not holding(reading)
    skills.open_gripper()
    assert skills.cube_in_bowl()


def test_a_cube_that_slipped_out_on_the_way_is_not_let_go_over_the_bowl(base: Path) -> None:
    """Jaws that read tighter than the cube held them, with no goal that opened them, have lost
    it: the hold ends with no release, and an open over the bowl after that lets go of nothing."""
    loaded = _loaded(base)
    jaws = Jaws(loaded.poses["home"])
    skills = _skills(loaded, jaws)
    _carry(skills, jaws, skills.spot("cube")[:2])
    jaws.cube = False
    jaws.joints["gripper"] = jaws.sent["gripper"]  # shut on what is no longer there
    x, y = skills.bowl_pose()
    assert skills.move_to(x, y, 0.12, 0.0, 8.0)
    skills.open_gripper()
    assert not skills.cube_in_bowl()


# ── the yaw a program gives ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("period", "first", "ends"),
    [
        (90.0, None, -20.0),
        (180.0, None, 70.0),
        (180.0, -60.0, -110.0),
        (360.0, None, 70.0),
        (360.0, -60.0, 70.0),
        (None, None, 70.0),
        (None, -60.0, -110.0),
    ],
)
def test_move_to_ends_the_jaws_a_yaw_period_from_the_yaw_given_where_the_wrist_turns_less(
    base: Path, tmp_path: Path, period: float | None, first: float | None, ends: float
) -> None:
    """On the cell's table, a move to a yaw of 70. A half turn, which a cell that leaves the line
    out gets, ends the jaws at 70 or -110, whichever the wrist is nearer: 70 from home, and -110
    after a first move that turned them to -60. A full turn, for none, ends them at 70 from either,
    and a quarter turn for a cube at -20 from home, a quarter turn back, where the wrist turns
    least."""
    cell = _cell() if period is None else _cell(yaw_period_deg=period)
    turn = [] if first is None else [("move_to", 0.26, 0.08, 0.10, first, 8.0)]
    host = ListedHost([*turn, ("move_to", 0.26, 0.08, 0.10, 70.0, 10.0), ("tcp",)])
    loaded = _loaded(base, cell)
    result = _check(_program(tmp_path), loaded, host, segment_s=SEGMENT_MAX_S, record=False)
    home = _home(result)
    assert result.passed and _made(host, "move_to") == [True] * (len(turn) + 1), home.log
    ((x, y, _, yaw),) = _made(host, "tcp")
    assert yaw == pytest.approx(ends, abs=0.5) and math.dist((x, y), (0.26, 0.08)) < 0.005
    assert [move["skill"] for move in home.moves] == ["execute"] * (len(turn) + 1)
    assert home.moves[-1]["to"][3] == pytest.approx(ends, abs=0.5)


# ── a check's verdict, and its record ─────────────────────────────────────────────────


def test_a_program_that_returns_done_passes_and_its_pass_names_the_segment(
    base: Path, tmp_path: Path
) -> None:
    loaded = _loaded(base)
    path = _program(tmp_path)
    host = ListedHost([("look",), ("detect_cube",), ("go_home",)])
    result = _check(path, loaded, host, segment_s=12.5)
    home = _home(result)
    assert result.passed and home.ending == "done" and result.error is None, result
    assert home.passed and home.start == C.HOME and home.error is None
    assert home.returned == "done" and home.refusals == []
    assert result.program_sha256 == program_sha256(path.read_bytes())
    assert (result.robot, result.cell_sha256, result.segment_s) == (ROBOT, loaded.sha256, 12.5)
    assert [move["skill"] for move in home.moves] == ["look", "go_home"]
    assert 0 < home.arm_s < 12.5
    assert result.rest is None and result.rest_pose is None, "the arm has no rest pose recorded"
    found = latest_pass(result.program_sha256, loaded, rest_pose=None)
    assert found is not None and found == result.recorded
    assert (found.program, found.segment_s, found.rest_pose) == (path.name, 12.5, None)
    assert found.summary == {
        "home": {"arm_s": home.arm_s, "moves": 2, "refusals": 0, "ending": "done"},
        "rest": None,
    }
    said = result.to_json()
    assert said["recorded"] == found.at and said["passed"] is True
    assert said["home"]["ending"] == "done" and said["rest"] is None and said["rest_pose"] is None
    assert json.loads(json.dumps(said)) == said


def _played_under(monkeypatch: pytest.MonkeyPatch, before: str, after: str) -> list[bool]:
    """The roboglot-caap on disk `before` the program plays and `after` it, as a checkout switched
    while it played would have them, both taken for the source the process loaded: the play is
    noted in the list returned."""
    playing: list[bool] = []
    play = C.run_episode

    async def run_episode(*args: Any, **kwargs: Any) -> Any:
        playing.append(True)
        return await play(*args, **kwargs)

    monkeypatch.setattr(C, "run_episode", run_episode)
    monkeypatch.setattr(C, "caap_version", lambda: after if playing else before)
    monkeypatch.setattr(C, "loaded", lambda version: True)
    return playing


def test_a_pass_names_the_code_read_before_the_program_played_and_after_it(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The roboglot-caap a pass is recorded for is read from disk before the program plays and
    again after, the same one both times here."""
    playing = _played_under(monkeypatch, "0.37.0+src.played", "0.37.0+src.played")
    result = _check(_program(tmp_path), _loaded(base), ListedHost([("go_home",)]))
    assert playing and result.passed and result.recorded is not None, result
    assert result.recorded.version == "0.37.0+src.played"


def test_code_changed_on_disk_while_the_program_played_leaves_no_pass_and_says_so(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What played was loaded from disk, some of it while it played, the sandbox's child at its
    start among it, so no pass may name either roboglot-caap: the program's own ending stands,
    and the verdict says why it is no pass."""
    playing = _played_under(monkeypatch, "0.37.0+src.played", "0.37.0+src.changed")
    loaded = _loaded(base)
    result = _check(_program(tmp_path), loaded, ListedHost([("go_home",)]))
    assert playing and not result.passed and result.recorded is None, result
    assert _home(result).ending == "done" and result.error == (
        "roboglot-caap changed on disk while the program played, from 0.37.0+src.played to "
        "0.37.0+src.changed, so no pass names the code that played: run the check again"
    ), result.error
    for version in ("0.37.0+src.played", "0.37.0+src.changed"):
        assert latest_pass(result.program_sha256, loaded, rest_pose=None, version=version) is None


@pytest.mark.parametrize("how", ["changed", "unreadable"])
def test_a_check_on_source_its_process_did_not_load_plays_nothing(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Source changed on disk since the process first imported the package may be part loaded
    and part not, and source that cannot be read whole names nothing: either stops the check
    before the program plays."""

    def version() -> str:
        if how == "unreadable":
            raise FileNotFoundError(2, "No such file or directory", "skills.py")
        return "0.37.0+src.000000000000"

    monkeypatch.setattr(C, "caap_version", version)
    host = ListedHost([("go_home",)])
    with pytest.raises(C.CheckError) as refused:
        _check(_program(tmp_path), _loaded(base), host)
    said = str(refused.value)
    if how == "changed":
        assert said == (
            "roboglot-caap changed on disk since this check started, and is "
            "0.37.0+src.000000000000 now: run the check again"
        ), said
    else:
        assert said.startswith("roboglot-caap's own source could not be read, so no pass"), said
    assert host.skills is None, "the program played"


@pytest.mark.parametrize("lerobot", ["0.7.1", None], ids=["lerobot", "no lerobot"])
def test_a_pass_names_the_code_under_the_arm_read_once_before_the_program_played(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lerobot: str | None
) -> None:
    """roboglot-lerobot and LeRobot's version are read once, as the check starts, and the pass
    names them as read, LeRobot's absence as None: a check where LeRobot is not installed, as on
    most of CI, passes a program for no arm that has it. The code here is made up, so the check
    that roboglot-lerobot's is the source the process loaded is taken out (the test after this
    one)."""
    under = ArmCode(roboglot_lerobot="0.37.0+src.0123456789ab", lerobot=lerobot)
    playing = _played_under(monkeypatch, "0.37.0+src.played", "0.37.0+src.played")
    reads: list[bool] = []

    def arm_code() -> ArmCode:
        reads.append(bool(playing))
        return under

    monkeypatch.setattr(C, "arm_code", arm_code)
    monkeypatch.setattr(C, "arm_loaded", lambda arm: True)
    loaded = _loaded(base)
    result = _check(_program(tmp_path), loaded, ListedHost([("go_home",)]))
    assert playing and result.passed and result.recorded is not None, result
    assert reads == [False], "read once, before the program played"
    assert (result.recorded.roboglot_lerobot, result.recorded.lerobot) == (
        "0.37.0+src.0123456789ab",
        lerobot,
    )
    sha, played = result.program_sha256, "0.37.0+src.played"
    assert latest_pass(sha, loaded, rest_pose=None, version=played, arm=under) == result.recorded
    for other in ("0.7.0", None if lerobot else "0.7.1"):
        moved = replace(under, lerobot=other)
        assert latest_pass(sha, loaded, rest_pose=None, version=played, arm=moved) is None


@pytest.mark.parametrize("how", ["changed", "unreadable", "no version"])
def test_a_check_on_roboglot_lerobot_its_process_did_not_load_plays_nothing(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The process loads roboglot-lerobot before the check reads it, so source changed on disk
    in between names code that never played, and code under the arm that cannot be read whole,
    its metadata included, names nothing: either stops the check before the program plays."""
    version = importlib.metadata.version

    def digest() -> str:
        if how == "unreadable":
            raise FileNotFoundError(2, "No such file or directory", "real.py")
        return "0" * 64

    if how == "no version":
        monkeypatch.setattr(
            importlib.metadata, "version", lambda name: None if name == "lerobot" else version(name)
        )
    else:
        monkeypatch.setattr(roboglot_lerobot.source, "package_digest", digest)
    host = ListedHost([("go_home",)])
    with pytest.raises(C.CheckError) as refused:
        _check(_program(tmp_path), _loaded(base), host)
    said = str(refused.value)
    unread = "the code under the arm could not be read, so no pass could name it: "
    if how == "changed":
        assert said == (
            "roboglot-lerobot changed on disk since this check started, and is "
            f"{version('roboglot-lerobot')}+src.000000000000 now: run the check again"
        ), said
    elif how == "unreadable":
        assert said.startswith(unread) and "real.py" in said, said
    else:
        assert said == f"{unread}lerobot's installed metadata names no version", said
    assert host.skills is None, "the program played"


def test_a_folder_whose_roboglot_lerobot_changes_between_programs_passes_none_after_it(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder's programs play one after another in one process, under the roboglot-lerobot it
    loaded, so a source changed on disk after the first played is not the code the next would
    play with: the next is refused before it plays, and the first's pass names the code that
    played it."""
    loaded = roboglot_lerobot.source.LOADED
    assert loaded is not None, "the test process could not read its own roboglot-lerobot"
    hosts: list[ListedHost] = []

    def host() -> ListedHost:
        hosts.append(ListedHost([("go_home",)]))
        return hosts[-1]

    def digest() -> str:
        return "f" * 64 if hosts and hosts[0].skills is not None else loaded

    monkeypatch.setattr(roboglot_lerobot.source, "package_digest", digest)
    first = _program(tmp_path, UNREAD, "first.py")
    second = _program(tmp_path, UNREAD + "# the second\n", "second.py")
    cell = _loaded(base)
    with pytest.raises(C.CheckError) as refused:
        C.check_programs([first, second], cell, segment_s=DEFAULT_SEGMENT_S, host=host)
    installed = importlib.metadata.version("roboglot-lerobot")
    assert str(refused.value) == (
        f"roboglot-lerobot changed on disk since this check started, and is {installed}+src."
        f"{'f' * SOURCE_HEX} now: run the check again"
    )
    assert len(hosts) == 1 and hosts[0].skills is not None, "the second program played"
    played = ArmCode(f"{installed}+src.{loaded[:SOURCE_HEX]}", lerobot_version())
    passed = latest_pass(program_sha256(UNREAD), cell, rest_pose=None, arm=played)
    assert passed is not None and passed.roboglot_lerobot == played.roboglot_lerobot
    second_sha = program_sha256(UNREAD + "# the second\n")
    for arm in (played, replace(played, roboglot_lerobot=f"{installed}+src.{'f' * SOURCE_HEX}")):
        assert latest_pass(second_sha, cell, rest_pose=None, arm=arm) is None


@pytest.mark.parametrize(
    ("host", "segment_s", "ending", "said"),
    [
        (ListedHost([("go_home",)], returned="failed: no cube"), 10.0, "failed", "'failed: no"),
        (ListedHost([("go_home",)], raises="ValueError: no cube"), 10.0, "raised", "ValueError"),
        (ListedHost([("spot", "plate")]), 10.0, "raised", "has no spot 'plate'"),
        (ListedHost([("look",), ("go_home",), ("look",)]), 2.0, "time", "ran out of its 2 s"),
    ],
    ids=["failed", "raised", "a skill's error", "out of time"],
)
def test_a_program_that_fails_raises_or_runs_out_of_its_segment_is_not_recorded(
    base: Path, tmp_path: Path, host: ListedHost, segment_s: float, ending: str, said: str
) -> None:
    loaded = _loaded(base)
    result = _check(_program(tmp_path), loaded, host, segment_s=segment_s)
    home = _home(result)
    assert not result.passed and result.recorded is None, result
    assert home.ending == ending and said in home.reason, home.reason
    assert home.error and result.error == f"from the cell's home: {home.error}", result
    assert 0 <= home.arm_s <= segment_s
    if ending == "time":
        assert home.arm_s == pytest.approx(segment_s), "the program had all of its segment"
    assert latest_pass(result.program_sha256, loaded, rest_pose=None) is None
    assert not passes_path(base).exists()


@pytest.mark.parametrize("rested", [False, True], ids=["no rest pose", "a rest pose"])
def test_a_program_the_sandbox_turns_away_never_plays(
    base: Path, tmp_path: Path, rested: bool
) -> None:
    """From neither pose: the sandbox's check reads the program's text once, before any play."""
    loaded = _loaded(base)
    pose = _rested(base, _rest_pose()) if rested else None
    host = ListedHost([("go_home",)])
    result = _check(_program(tmp_path, TURNED), loaded, host)
    assert not result.passed and result.plays == () and host.skills is None
    assert result.error is not None and result.rest_pose == pose
    assert result.error.startswith("the program fails the sandbox's check: line 2: ")
    said = result.to_json()
    assert said["home"] is None and said["rest"] is None and result.recorded is None
    assert not passes_path(base).exists()


class Refusing:
    """A host that will not run the program, as the sandbox's own refuses on a system where its
    child holds no caps."""

    def __call__(self) -> Refusing:
        return self

    def run_policy(self, src: str, skills: Any, *, timeout_s: float | None = None) -> Any:
        raise SandboxRefused("the child could hold no caps here")

    def stop(self) -> None:
        pass


def test_a_host_that_will_not_run_the_program_refuses_it_in_its_own_words(
    base: Path, tmp_path: Path
) -> None:
    result = _check(_program(tmp_path), _loaded(base), Refusing())
    home = _home(result)
    assert not result.passed and result.recorded is None
    assert home.ending == "refused"
    assert home.reason == "the program's host would not run it: the child could hold no caps here"
    assert not passes_path(base).exists()


def test_the_sandbox_runs_the_program_where_it_starts_a_child_and_refuses_elsewhere(
    base: Path, tmp_path: Path
) -> None:
    loaded = _loaded(base)
    result = _check(_program(tmp_path, PLAYS), loaded)
    home = _home(result)
    refusal = sandbox_refusal()
    if refusal is not None:
        assert home.ending == "refused" and not result.passed and result.recorded is None
        assert home.reason == f"the program's host would not run it: {refusal}"
        return
    assert result.passed and result.recorded is not None, result
    spot = loaded.detection
    assert any(line.endswith(f"] cube at {spot.x} {spot.y}") for line in home.log), home.log
    assert [move["skill"] for move in home.moves] == ["look", "go_home"]


def test_caaps_seed_program_passes_on_a_cell_whose_jaws_go_as_fast_as_the_cap_allows(
    base: Path, tmp_path: Path
) -> None:
    """CaaP's seed program on a cell whose arm and jaws go as fast as Roboglot's step cap allows
    at the runner's rate, far slower than CaaP's jaws: it closes on the cube, carries it, and
    opens over the bowl with no stall of the segment. The open starts from a goal that squeezes the
    cube shut, so its first second of goals would move nothing at this speed, and the loop ends
    a segment on such a second: the jaws' rounds stop the ramp there and send its target
    (`Skills._in_rounds`). The cube ends in the bowl, and the grip history says so."""
    skip_where_the_host_refuses()
    fastest = cap_speed()
    loaded = _loaded(base, speeds={"arm_deg_s": fastest, "gripper_per_s": fastest})
    with open(SEED_PROGRAM, encoding="utf-8", newline="") as seed:
        path = _program(tmp_path, seed.read(), SEED_PROGRAM.name)
    result = _check(path, loaded, segment_s=SEGMENT_MAX_S, record=False)
    home = _home(result)
    assert result.passed and home.ending == "done", (result.error, home.log)
    jaws = [move["skill"] for move in home.moves if move["skill"].endswith("_gripper")]
    assert jaws == ["close_gripper", "open_gripper"]
    (cube,) = home.world["items"]
    assert cube["rests_on"] == "bowl" and cube["in_bowl"], cube
    assert any(line.endswith("] cube_in_bowl: True") for line in home.log), home.log


def test_the_checks_world_is_the_cells(base: Path) -> None:
    """The world a check plays over: the arm at the cell's home pose, a cube of each spot's side on
    every spot but the bowl's, the detection spot's first and turned as the spot says, the bowl
    with the cell's sizes, no camera and no judge; and the program runner's rate, Roboglot's step
    cap, the segment as the budget, and a servo no faster than the cell's speeds."""
    cell = _cell()
    cell["spots"] = {
        "second": {"joints": _on_table(_tip(), 0.18, 0.10), "object_m": 0.025, "yaw_deg": 30.0},
        **cell["spots"],
    }
    loaded = _loaded(base, cell)
    scene = C.cell_scene(loaded)
    cube, second = loaded.spots["cube"], loaded.spots["second"]
    assert [(i.name, i.size_m, i.xy, i.yaw_deg) for i in scene.items] == [
        ("cube", 0.03, (cube.x, cube.y), 0.0),
        ("second", 0.025, (second.x, second.y), 30.0),
    ]
    assert scene.start == tuple(loaded.poses["home"][joint] for joint in JOINTS)
    bowl = loaded.bowl_spot
    assert bowl is not None and scene.bowl == Bowl((bowl.x, bowl.y), (0.12, 0.12), 0.04)
    assert scene.sight is None and scene.judge is None
    settings = C.settings_for(loaded, 12.5, "run it")
    assert (settings.rate_hz, settings.max_step_deg, settings.budget_s) == (
        RATE_HZ,
        MAX_STEP_DEG,
        12.5,
    )
    assert (settings.servo.arm_deg_s, settings.servo.jaws_pct_s) == (30.0, 40.0)
    assert settings.scene == scene and settings.instruction == "run it"


def test_a_spot_whose_table_stands_off_zero_is_named_in_the_notes(base: Path) -> None:
    cell = _cell()
    cell["spots"]["cube"]["joints"] = _on_table(_tip(), 0.25, 0.05, table=0.02)
    cell["workspace"]["z"] = [0.03, 0.30]
    loaded = _loaded(base, cell)
    assert loaded.spots["cube"].z == pytest.approx(0.02)
    (note,) = C._notes(loaded)
    assert note.startswith("the chain puts the table at spot cube at z = 0.020 m")
    assert "stands its cube on z = 0" in note


def test_a_bowl_whose_table_stands_off_zero_is_named_in_the_notes_too(base: Path) -> None:
    cell = _cell()
    cell["spots"]["bowl"]["joints"] = _on_table(_tip(), 0.22, -0.08, table=-0.02)
    loaded = _loaded(base, cell)
    (note,) = C._notes(loaded)
    assert note.startswith("the chain puts the table at spot bowl at z = -0.020 m")
    assert "stands the bowl on z = 0" in note


def test_what_the_world_saw_is_the_plays_and_the_time_is_the_segments() -> None:
    """The world's own notes, of what no record says, such as a cube let go over the bowl's
    wall, are the play's, and the cell's are the result's, which the play from home prints
    first; and the arm's time is the segment's own clock, which counts the program runner's
    start and its last tick, where the runner counts from the first request to the last."""
    base = {
        "program": Path("program.py"),
        "program_sha256": "0" * 64,
        "robot": ROBOT,
        "cell_sha256": "1" * 64,
        "segment_s": 10.0,
        "rest_pose": None,
        "notes": ["a note of the cell's"],
    }
    wall = "at 3.10 s the jaws let go of cube over the bowl's wall, at (0.278, -0.080)"
    played = SimpleNamespace(
        passed=False,
        error="the segment ended stall",
        refusals=[],
        ran_s=4.25,
        notes={"segment": {"ended": "stall"}, "world": {"notes": [wall]}},
    )
    episode = SimpleNamespace(ending="stopped", reason="the runner was closed", log=[], arm_s=3.9)
    cell = SimpleNamespace(robot=ROBOT, travel={})
    home = C._played(C.HOME, played, episode, None, cell, 10.0, ())
    assert home.notes == [wall] and home.arm_s == 4.25
    arm = ArmCode(roboglot_lerobot="0.37.0+src.y", lerobot=None)
    result = C._result(base, home, None, cell, False, "0.37.0+src.x", arm)
    assert result.notes == ["a note of the cell's"] and result.recorded is None
    assert result.error == "from the cell's home: the segment ended stall"


def test_the_programs_are_the_file_or_the_folders_py_files_by_name(tmp_path: Path) -> None:
    folder = tmp_path / "programs"
    for name in ("b.py", "a.py", "notes.txt"):
        _program(folder, name=name)
    (folder / "inner.py").mkdir()
    assert C.programs_in(folder) == [folder / "a.py", folder / "b.py"]
    assert C.programs_in(str(folder / "b.py")) == [folder / "b.py"]
    with pytest.raises(C.CheckError, match="no program is here"):
        C.programs_in(tmp_path / "none.py")
    (tmp_path / "empty").mkdir()
    with pytest.raises(C.CheckError, match=r"no \.py file is in this folder"):
        C.programs_in(tmp_path / "empty")


def test_a_programs_time_is_its_task_files_segment_or_roboglots_default(tmp_path: Path) -> None:
    assert C.task_segment(None) == (DEFAULT_SEGMENT_S, "Roboglot's default segment")
    task = tmp_path / "pick.task"
    with open(task, "w", encoding="utf-8", newline="") as out:
        out.write(_v3(segment_s=12.5, total_s=25.0))
    assert C.task_segment(str(task)) == (12.5, f"policy.segment_s of {task}")
    with open(task, "w", encoding="utf-8", newline="") as out:
        out.write(_v3(segment_s=12.5).replace("glot: 3", "glot: 99"))
    with pytest.raises(C.CheckError):
        C.task_segment(str(task))


def test_a_file_that_is_not_utf8_text_cannot_be_checked(base: Path, tmp_path: Path) -> None:
    path = tmp_path / "program.py"
    path.write_bytes(b"PARAMS = {}\n\xff\n")
    with pytest.raises(C.CheckError, match=r"not UTF-8 \(byte 12 is not\)"):
        _check(path, _loaded(base), ListedHost())
    for segment_s in (0.0, SEGMENT_MAX_S + 1, math.inf, math.nan):
        with pytest.raises(C.CheckError, match=f"lasts more than 0 s and {SEGMENT_MAX_S:g} s"):
            C.check_programs([path], _loaded(base), segment_s=segment_s)


def test_a_folder_with_a_file_that_is_not_utf8_plays_none_of_its_programs(
    base: Path, tmp_path: Path
) -> None:
    """A file that is not UTF-8 text anywhere in a folder stops the check before any program in
    it plays, so no pass is recorded for the files before it and none is left unchecked after."""
    folder = tmp_path / "programs"
    _program(folder, name="a.py")
    (folder / "b.py").write_bytes(b"PARAMS = {}\n\xff\n")
    _program(folder, name="c.py")
    loaded = _loaded(base)
    host = ListedHost([("go_home",)])
    with pytest.raises(C.CheckError, match=r"b\.py: not UTF-8 \(byte 12 is not\)"):
        C.check_programs(C.programs_in(folder), loaded, segment_s=DEFAULT_SEGMENT_S, host=host)
    assert host.skills is None
    said = runner.invoke(
        app, ["caap", "check", str(folder), "--robot", ROBOT, "--json", *_reg(base)]
    )
    assert said.exit_code == 1 and "b.py: not UTF-8 (byte 12 is not)" in _flat(said.output)
    assert not any(line.startswith("{") for line in said.output.splitlines()), said.output
    assert not passes_path(base).exists()


# ── the play from the arm's rest pose ─────────────────────────────────────────────────


def _rest_pose(**moved: float) -> dict[str, float]:
    """A rest pose on the test cell: its home on every body joint, each joint in `moved` at its
    angle there instead, and no gripper, which the play from it then starts closed."""
    home = _cell()["poses"]["home"]
    return {joint: float(home[joint]) for joint in ARM} | dict(moved)


def _rested(base: Path, pose: Mapping[str, float]) -> dict[str, float]:
    """`pose` recorded as ROBOT's rest pose in the registry at `base`, as `roboglot robot
    rest-pose` records one, and as the registry gives it back from its file."""
    Registry(base).update_robot(ROBOT, {"rest_pose": dict(pose)})
    recorded = Registry(base).robot(ROBOT).rest_pose
    assert recorded is not None
    return dict(recorded)


def _episodes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each episode the check plays, noted in the list returned as it plays: where the arm
    starts, the segment, and the world and the runner made for it."""
    episodes: list[dict[str, Any]] = []
    play = C.run_episode

    async def run_episode(runner_for: Any, settings: Any, **kwargs: Any) -> Any:
        noted: dict[str, Any] = {"start": settings.scene.start, "budget_s": settings.budget_s}
        episodes.append(noted)

        def made(world: Any, given: Any) -> Any:
            noted["world"], noted["runner"] = world, runner_for(world, given)
            return noted["runner"]

        return await play(made, settings, **kwargs)

    monkeypatch.setattr(C, "run_episode", run_episode)
    return episodes


def _hosts() -> tuple[list[ListedHost], Any]:
    """A host for each play, each a `ListedHost` that looks and goes home, and the list of them."""
    hosts: list[ListedHost] = []

    def host() -> ListedHost:
        hosts.append(ListedHost([("look",), ("go_home",)]))
        return hosts[-1]

    return hosts, host


def test_a_program_plays_from_home_then_from_the_rest_pose_each_an_episode_of_its_own(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two plays of one segment each, the first from the cell's home and the second from the rest
    pose as the registry records it, here a hair inside the travel, each on a world, a runner, a
    host and skills of its own, the gripper closed where the pose records none. A pass needs
    both, and names the rest pose it played from, with each play's summary."""
    loaded = _loaded(base)
    lo, _ = loaded.travel["shoulder_lift"]
    pose = _rested(base, _rest_pose(shoulder_lift=math.nextafter(lo, math.inf)))
    episodes = _episodes(monkeypatch)
    hosts, host = _hosts()
    result = _check(_program(tmp_path), loaded, host, segment_s=12.5)
    home, rest = _home(result), result.rest
    assert result.passed and rest is not None and rest.passed, result
    assert (home.start, rest.start) == (C.HOME, C.REST) and result.plays == (home, rest)
    assert [episode["start"] for episode in episodes] == [
        tuple(float(loaded.poses["home"][joint]) for joint in JOINTS),
        (*(pose[joint] for joint in ARM), GRIPPER_CLOSED),
    ]
    assert [episode["budget_s"] for episode in episodes] == [12.5, 12.5]
    first, second = episodes
    assert first["world"] is not second["world"] and first["runner"] is not second["runner"]
    assert len(hosts) == 2 and None not in (hosts[0].skills, hosts[1].skills)
    assert hosts[0].skills is not hosts[1].skills
    for play in result.plays:
        assert [move["skill"] for move in play.moves] == ["look", "go_home"], play
        assert play.notes == [] and 0 < play.arm_s < 12.5
    assert result.rest_pose == pose
    found = latest_pass(result.program_sha256, loaded, rest_pose=pose)
    assert found is not None and found == result.recorded and found.rest_pose == pose
    assert found.summary == {"home": home.summary(), "rest": rest.summary()}
    assert latest_pass(result.program_sha256, loaded, rest_pose=None) is None
    said = result.to_json()
    assert said["rest_pose"] == pose and said["rest"]["start"] == C.REST
    assert said["rest"]["passed"] is True and json.loads(json.dumps(said)) == said


OUTSIDE = {
    "a hair outside": lambda lo: math.nextafter(lo, -math.inf),
    "inside the start's margin": lambda lo: lo - OUT_OF_RANGE_DEG / 2,
    "past the start's margin": lambda lo: lo - 2 * OUT_OF_RANGE_DEG,
}
"""Where a rest pose puts the shoulder's lift below its travel, as its lower end `lo` gives:
just past it, where the backend starts a segment, and past the margin it starts none within
(`OUT_OF_RANGE_DEG`)."""


@pytest.mark.parametrize("where", list(OUTSIDE))
def test_a_rest_pose_with_a_joint_outside_its_travel_fails_its_play_and_names_the_joint(
    base: Path, tmp_path: Path, where: str
) -> None:
    """Roboglot leaves a joint that reads outside its travel out of every goal a program sends, as
    on the arm, so the play from a rest pose that puts one there, as recorded and never clipped,
    cannot move it: just outside, the segment stalls, and past the backend's margin it never
    starts, in words that name the joint. Either way the play's notes name the joint that never
    moved, the play from home still passes, and the program does not."""
    loaded = _loaded(base)
    lo, hi = loaded.travel["shoulder_lift"]
    pose = _rested(base, _rest_pose(shoulder_lift=OUTSIDE[where](lo)))
    hosts, host = _hosts()
    result = _check(_program(tmp_path), loaded, host)
    home, rest = _home(result), result.rest
    assert home.passed and rest is not None and not rest.passed and not result.passed, result
    assert result.error == f"from {ROBOT}'s rest pose: {rest.error}"
    assert result.recorded is None and not passes_path(base).exists()
    assert rest.world["joints"]["shoulder_lift"] == pose["shoulder_lift"]
    edge = RestAtEdge("shoulder_lift", pose["shoulder_lift"], (lo, hi), None)
    (note,) = rest.notes
    assert note.startswith(f"shoulder_lift started {edge.said()}, and never moved: "), note
    assert rest.error is not None
    if where == "past the start's margin":
        assert rest.ending == "unstarted" and rest.arm_s == 0.0, rest
        assert (
            rest.error.startswith("the segment ended unstarted: ") and "shoulder_lift" in rest.error
        )
        assert len(hosts) == 1, "the play from the rest pose made a host"
    else:
        assert rest.error.startswith("the segment ended stall: "), rest.error
        assert len(hosts) == 2 and hosts[1].skills is not None


def test_the_rest_play_starts_the_arm_as_the_pose_records_it_and_never_clips_it(
    base: Path,
) -> None:
    """Each body joint at its angle in the pose, past the travel too, the gripper where the pose
    records it, bounded into its 0 to 100 as LeRobot bounds every gripper reading, or closed where
    it records none, and a joint the arm has not left out."""
    loaded = _loaded(base)
    _, hi = loaded.travel["elbow_flex"]
    pose = _rest_pose(shoulder_pan=1.5, elbow_flex=hi + 7.0) | {"gripper": 12.0}
    start = dict(zip(JOINTS, C.rest_start(pose | {"wrist_spin": 3.0}), strict=True))
    assert start == pose
    gripper = JOINTS.index("gripper")
    for recorded, read in (
        (GRIPPER_OPEN + 0.5, GRIPPER_OPEN),
        (GRIPPER_CLOSED - 0.5, GRIPPER_CLOSED),
    ):
        assert C.rest_start(pose | {"gripper": recorded})[gripper] == read, recorded
    del pose["gripper"]
    assert C.rest_start(pose)[gripper] == GRIPPER_CLOSED


@pytest.mark.parametrize("left_out", [("elbow_flex",), ("shoulder_lift", "wrist_flex"), ARM])
def test_a_rest_pose_without_every_body_joint_plays_nothing(
    base: Path, tmp_path: Path, left_out: tuple[str, ...]
) -> None:
    """A run leaves a joint its rest pose has no angle for wherever it lies, so no play could
    start where a run does: a pose that leaves out a body joint, which only a hand edit can, stops
    the check before anything plays, and names each joint it leaves out."""
    loaded = _loaded(base)
    kept = {joint: angle for joint, angle in _rest_pose().items() if joint not in left_out}
    _rested(base, kept | {"gripper": GRIPPER_OPEN})
    host = ListedHost([("go_home",)])
    with pytest.raises(C.CheckError) as refused:
        _check(_program(tmp_path), loaded, host)
    named = left_out[0] if len(left_out) == 1 else ", ".join(left_out[:-1]) + " and " + left_out[-1]
    assert str(refused.value) == (
        f"{ROBOT}'s rest pose records no angle for {named}, and a run leaves a joint its rest "
        "pose has none for wherever it lies, so no play could start where a run does: record the "
        f"rest pose again with roboglot robot rest-pose {ROBOT}"
    )
    assert host.skills is None and not passes_path(base).exists()


@pytest.mark.parametrize("how", ["unregistered", "unreadable"])
def test_a_registry_that_cannot_say_the_rest_pose_plays_nothing(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The rest pose is read once, as the check starts, from the registry the cell is under: one
    that no longer says the arm is a registered SO-101, or whose file the system will not read,
    stops the check before anything plays, in the registry's words or the system's."""
    loaded = _loaded(base)
    why = f"no robot called '{ROBOT}' is registered"
    if how == "unregistered":
        Registry(base).remove_robot(ROBOT, force=True)
    else:
        why = "Access is denied"

        def unread(robot: str, registry_dir: Any = None) -> dict[str, float] | None:
            raise PermissionError(errno.EACCES, why)

        monkeypatch.setattr(C, "registered_rest_pose", unread)
    host = ListedHost([("go_home",)])
    with pytest.raises(C.CheckError) as refused:
        _check(_program(tmp_path), loaded, host)
    said = str(refused.value)
    assert said.startswith(
        f"{ROBOT}'s rest pose could not be read from the registry, so no play could start from "
        f"it: {why}"
    ), said
    assert host.skills is None and not passes_path(base).exists()


# ── roboglot caap check ───────────────────────────────────────────────────────────────


def _reg(base: Path) -> list[str]:
    return ["--registry-dir", str(base)]


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_check_prints_the_hashes_the_moves_and_the_verdict(base: Path, tmp_path: Path) -> None:
    loaded = _loaded(base)
    path = _program(tmp_path, PLAYS)
    said = runner.invoke(app, ["caap", "check", str(path), "--robot", ROBOT, *_reg(base)])
    out = _flat(said.output)
    assert program_sha256(path.read_bytes()) in out and loaded.sha256 in out
    assert f"{DEFAULT_SEGMENT_S:g} s, Roboglot's default segment" in out
    assert "rest pose none recorded" in out and "Traceback" not in said.output
    assert f"{ROBOT} has no rest pose recorded, so nothing played from one" in out
    refusal = sandbox_refusal()
    if refusal is not None:
        assert said.exit_code == 1, said.output
        assert f"the program's host would not run it: {refusal}" in out
        assert "1 of 1 program did not pass" in out
        return
    assert said.exit_code == 0, said.output
    assert "look" in out and "go_home" in out
    assert f"{path.name} passed from the cell's home:" in out
    assert "the pass is recorded for this program and this cell, with no rest pose" in out
    assert "1 program passed on arm-01's cell" in out


def test_check_json_is_one_line_a_program_and_fails_unless_every_one_passes(
    base: Path, tmp_path: Path
) -> None:
    loaded = _loaded(base)
    folder = tmp_path / "programs"
    _program(folder, PLAYS, "a.py")
    _program(folder, TURNED, "b.py")
    task = tmp_path / "pick.task"
    with open(task, "w", encoding="utf-8", newline="") as out:
        out.write(_v3(segment_s=12.5, total_s=25.0))
    said = runner.invoke(
        app,
        [
            "caap",
            "check",
            str(folder),
            "--robot",
            ROBOT,
            "--task",
            str(task),
            "--json",
            *_reg(base),
        ],
    )
    assert said.exit_code == 1, said.output
    first, second = (json.loads(line) for line in said.output.splitlines())
    assert [first["program"], second["program"]] == [str(folder / "a.py"), str(folder / "b.py")]
    assert {first["segment_s"], second["segment_s"]} == {12.5}
    assert second["home"] is None and second["rest"] is None and second["passed"] is False
    assert second["error"].startswith("the program fails the sandbox's check: ")
    assert second["recorded"] is None and second["cell_sha256"] == loaded.sha256
    assert first["passed"] is (sandbox_refusal() is None)
    assert first["home"]["passed"] is first["passed"] and first["rest"] is None
    assert (first["recorded"] is not None) is first["passed"]


def test_check_without_a_cell_or_a_program_is_refused_in_one_line(
    base: Path, tmp_path: Path
) -> None:
    path = _program(tmp_path)
    no_cell = runner.invoke(app, ["caap", "check", str(path), "--robot", ROBOT, *_reg(base)])
    assert no_cell.exit_code == 1 and "roboglot caap cell new" in _flat(no_cell.output)
    _loaded(base)
    missing = tmp_path / "none.py"
    nothing = runner.invoke(app, ["caap", "check", str(missing), "--robot", ROBOT, *_reg(base)])
    assert nothing.exit_code == 1 and "no program is here" in _flat(nothing.output)
    for refused in (no_cell, nothing):
        assert "Traceback" not in refused.output
    assert not passes_path(base).exists()


def test_without_roboglot_caap_check_names_the_extra(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "roboglot_caap", None)
    path = _program(tmp_path)
    refused = runner.invoke(app, ["caap", "check", str(path), "--robot", ROBOT, *_reg(base)])
    assert refused.exit_code == 1, refused.output
    assert "uv pip install 'roboglot[caap]'" in _flat(refused.output)


def test_check_prints_the_rest_plays_moves_and_notes_where_it_fails_naming_the_joint(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The play from home as ever, then the play from the rest pose: where it fails, its moves,
    its refusals, its log and its notes, the joint that never moved among them, and its verdict.
    The program does not pass, and the check exits 1; --json carries both plays."""
    loaded = _loaded(base)
    lo, _ = loaded.travel["shoulder_lift"]
    pose = _rested(base, _rest_pose(shoulder_lift=lo - OUT_OF_RANGE_DEG / 2))
    monkeypatch.setattr(C, "PolicyHost", lambda: ListedHost([("look",), ("go_home",)]))
    path = _program(tmp_path)
    said = runner.invoke(app, ["caap", "check", str(path), "--robot", ROBOT, *_reg(base)])
    assert said.exit_code == 1, said.output
    out = _flat(said.output)
    assert "rest pose shoulder_pan 0, shoulder_lift" in out
    assert f"{path.name} passed from the cell's home:" in out
    assert f"moves from {ROBOT}'s rest pose" in out
    assert "shoulder_lift started at " in out and ", and never moved: " in out
    assert f"{path.name} did not pass from {ROBOT}'s rest pose: the segment ended stall" in out
    assert "the pass is recorded" not in out and "1 of 1 program did not pass" in out
    assert out.index("passed from the cell's home") < out.index(f"moves from {ROBOT}'s rest pose")
    shown = runner.invoke(
        app, ["caap", "check", str(path), "--robot", ROBOT, "--json", *_reg(base)]
    )
    assert shown.exit_code == 1, shown.output
    (line,) = shown.output.splitlines()
    plays = json.loads(line)
    assert plays["rest_pose"] == pose and plays["passed"] is False
    assert plays["home"]["start"] == C.HOME and plays["home"]["passed"] is True
    assert plays["rest"]["start"] == C.REST and plays["rest"]["passed"] is False
    assert [move["skill"] for move in plays["rest"]["moves"]] == ["look"]
    assert any(note.startswith("shoulder_lift started ") for note in plays["rest"]["notes"])
    assert not passes_path(base).exists()


def test_check_prints_the_rest_plays_notes_and_verdict_alone_where_home_failed_too(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both plays failed: the play from home prints its moves, refusals and log as ever, and the
    play from the rest pose its notes, the joint that never moved among them, and its verdict,
    without its moves a second time. --json still carries the rest play's moves."""
    loaded = _loaded(base)
    lo, _ = loaded.travel["shoulder_lift"]
    _rested(base, _rest_pose(shoulder_lift=lo - OUT_OF_RANGE_DEG / 2))
    returned = "failed: no way over the cube"
    monkeypatch.setattr(
        C, "PolicyHost", lambda: ListedHost([("look",), ("go_home",)], returned=returned)
    )
    path = _program(tmp_path)
    said = runner.invoke(app, ["caap", "check", str(path), "--robot", ROBOT, *_reg(base)])
    assert said.exit_code == 1, said.output
    out = _flat(said.output)
    assert f"{path.name} did not pass from the cell's home: {returned}" in out
    assert f"moves from {ROBOT}'s rest pose" not in out, "the rest play's moves came twice"
    assert "shoulder_lift started at " in out and ", and never moved: " in out
    assert f"{path.name} did not pass from {ROBOT}'s rest pose: the segment ended stall" in out
    assert out.index("did not pass from the cell's home") < out.index("shoulder_lift started at ")
    assert "the pass is recorded" not in out and "1 of 1 program did not pass" in out
    shown = runner.invoke(
        app, ["caap", "check", str(path), "--robot", ROBOT, "--json", *_reg(base)]
    )
    assert shown.exit_code == 1, shown.output
    (line,) = shown.output.splitlines()
    plays = json.loads(line)
    assert plays["home"]["passed"] is False and plays["rest"]["passed"] is False
    assert [move["skill"] for move in plays["rest"]["moves"]] == ["look"]
    assert not passes_path(base).exists()


def test_check_says_each_plays_verdict_and_the_pass_holds_the_rest_pose(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both plays passed: a line for each, and the pass is recorded for the rest pose too."""
    loaded = _loaded(base)
    _, hi = loaded.travel["elbow_flex"]
    _rested(base, _rest_pose(elbow_flex=math.nextafter(hi, -math.inf)))
    monkeypatch.setattr(C, "PolicyHost", lambda: ListedHost([("look",), ("go_home",)]))
    path = _program(tmp_path)
    said = runner.invoke(app, ["caap", "check", str(path), "--robot", ROBOT, *_reg(base)])
    assert said.exit_code == 0, said.output
    out = _flat(said.output)
    assert f"{path.name} passed from the cell's home:" in out
    assert f"{path.name} passed from {ROBOT}'s rest pose:" in out
    assert f"moves from {ROBOT}'s rest pose" not in out, "a play that passed prints no moves"
    assert "the pass is recorded for this program, this cell and this rest pose" in out
    assert "has no rest pose recorded" not in out
