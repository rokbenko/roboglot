"""An arm's cell: the one file that says where everything on the arm and its table is, so that no
pose, spot or limit on a program's way to the arm comes from CaaP's simulator.

A cell is `<registry dir>/caap/cells/<NAME>.yaml`, one per registered SO-101, where the registry
dir is the core's own (`roboglot.registry.registry_dir`: `--registry-dir`, else
`$ROBOGLOT_REGISTRY_DIR`, else `~/.roboglot`). A person fills it in at the arm, driving it with
`roboglot drive` and reading its joints with `report_state()`, from the template that
`roboglot caap cell new` writes (`roboglot_caap.cell.template`). Nothing writes into it after
that: Roboglot reads it.

What it holds, at version 1 (the template says how each value is read on the arm):

- `poses`: `home` and `look`, all six joints in degrees as `report_state()` prints them, the
  gripper 0 (closed) to 100 (open).
- `spots`: places on the table, each the five arm joints read with the jaws' tip on the table
  there. The chain turns each into x, y and the table's height there (`Spot`), with the cell's
  own signs, offsets and tool offset. The height is kept rather than taken for 0: where the
  chain's table is not at z = 0 under the tip, every height a program asks for is off by that
  much, and a person has to be able to see it. Every spot but the bowl's has `object_m`, the side
  of the cube a dry run stands on it, and may have `yaw_deg`, how that cube is turned.
- `detect`: the spot `look()` and `detect_cube()` answer with, since no camera finds anything yet.
- `bowl`, a block left out for a table with none: the spot `bowl_pose()` answers with, and the
  bowl's width inside its walls and their height, for a dry run and for `cube_in_bowl()`, which
  answers from the grip history on the arm.
- `yaw_period_deg`, which may be left out: how far round from the yaw a program asks for the
  planner may end the jaws, where that turns the wrist less (`YAW_PERIODS`). Left out, it is 180
  (`DEFAULT_YAW_PERIOD_DEG`), as jaws turned half a turn close on the same two faces of any
  object; 90 is for an object square or round seen from above, and 360, a full turn, for none,
  where the side the jaws close from matters. None is given as a full turn, the number the
  planner takes for it, and not as a null, which would mean something other than a line left
  out.
- `speeds`: the planner's top speeds, the arm's in degrees a second and the gripper's in its 0 to
  100 a second, neither faster than Roboglot's step cap allows at the rate the program runner
  sends at (`cap_speed`).
- `chain`: each arm joint's `sign` and `offset_deg` between its reading and the chain, chain angle
  = sign * reading + offset_deg (`JointMap`).
- `tool_offset_m`: the jaws' tip from the gripper's site, in the site's frame.
- `travel`: each joint's travel, as the arm's calibration allows it and `roboglot doctor` prints
  it.
- `workspace`: the box every plan has to stay inside, which keeps plans away from the base: in
  front of the shoulder's turning axis, within the arm's reach, and with its floor far enough
  above the table the spots put that the jaws' tip stays out of it (`POCKET_M`). x safely
  starts at `SAFE_X_M`, which the template says. The planner checks each waypoint against the
  box and goes straight from one waypoint to the next, so, a box being convex, a plan stays
  inside it from its first waypoint to its last, to within the 5 mm its solution may miss the
  line by (`IK_TOL_M`); a keep-out by distance from the base would not, as a straight path
  between two points clear of it can cut through it, and it would need a check on every tick.
  What the box does not hold is the way to a plan's first waypoint from where the arm stands,
  and the moves to the cell's own poses, which go joint by joint.
- `marks`, which may be left out: points on the table measured with a ruler, each with the joints
  read with the tip on it, from which three or more fit the offsets (`roboglot_caap.cell.fit`).

A program's time on the arm is no part of the cell: it is the task's, the `manipulate` segment it
runs as (`skills_inputs`'s `budget_s`).

Reading is strict, as the registry's is, because a value read wrong moves an arm. A key the format
does not name, a key given twice, a value that is not a number and every gap are each a problem
that names the file and the field, and a cell with any problem is no cell: `load_cell` raises
`CellError`, and nothing is ever filled in for a gap. `inspect_cell` gives every problem at once,
with whatever the chain can place already, for `roboglot caap cell show`, and each joint the arm's
rest pose in the registry puts outside its travel or near an end (`rest_at_edges`), which is a
warning and no problem: the pose is the registry's, and a cell is whole without it.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import yaml

from roboglot_caap.cell.fit import LEAST_MARKS, Fit, fit_marks
from roboglot_caap.so101 import chain
from roboglot_caap.so101.kinematics import POCKET_OFFSET_SITE_M, JointMap, Kinematics
from roboglot_caap.so101.skills import DEFAULT_YAW_PERIOD_DEG, YAW_PERIODS
from roboglot_caap.so101.types import JOINTS

if TYPE_CHECKING:
    from roboglot.registry import RobotEntry

VERSION = 1
"""The format this roboglot-caap reads, which every cell says as its `version`."""

CELLS = ("caap", "cells")
"""Where the cells are kept under the registry dir, a `<NAME>.yaml` for each arm."""

ARM = JOINTS[:5]
"""The five arm joints: the ones a spot, a mark and the chain's signs and offsets are given for."""

POSES = ("home", "look")
"""The poses a cell gives, all six joints each: where a program starts and ends, and where
`look()` looks from."""

RUNNER_RATE_HZ = 10.0
"""The rate a program's goals go out at unless its runner is given another, the one rate with a
speed measured on this arm (ADR-0081). A cell's speeds are checked against the cap at this rate."""

PLAN_MARGIN_DEG = 5.0
"""How far inside each arm joint's travel every plan keeps: CaaP's margin, the default of its
skills' `control.plan_margin_deg`."""

TOP_LEVEL = (
    "version",
    "robot",
    "poses",
    "spots",
    "detect",
    "bowl",
    "yaw_period_deg",
    "speeds",
    "chain",
    "tool_offset_m",
    "travel",
    "workspace",
    "marks",
)
"""Every field a cell has, in the template's order."""

OPTIONAL = ("bowl", "yaw_period_deg", "marks")
"""The fields a cell may leave out: a table with no bowl, the yaw period, which is then a half
turn (`DEFAULT_YAW_PERIOD_DEG`), and an arm with no marks. The yaw periods a cell may give are the
skills' own (`YAW_PERIODS`)."""

SAFE_X_M = 0.19
"""Where the workspace's x safely starts: CaaP's simulated arm touched itself at some wrist angles
for tool points up to x = 0.18 m, and nowhere from 0.19 to 0.30. A judgement at the arm may start
it lower, so the template says it and no check holds a cell to it."""

AXES = ("x", "y", "z")

HALF_TURN_DEG = 180.0
"""The most an arm joint's travel or offset can be either way: the arm's calibration centres each
joint on the middle of a span of at most one turn."""

SIZE_MOST_M = 1.0
"""The most a size on the table can be, in metres: the arm reaches about 0.4 m, so a size above a
metre is one given in millimetres or centimetres."""

JAW_SEARCH_TOP_RAD = 1.0
"""The widest the dry run opens the jaws on a cube, as CaaP's simulator did (backend_sim.py 248):
85 mm by the chain. A cube wider than that less `JAW_CLEARANCE_M` is one the dry run refuses."""

JAW_CLEARANCE_M = 0.0005
"""How much wider than a cube the jaws stand where they stop on it (backend_sim.py 249)."""

PAN_AXIS_X_M = float(chain.BODIES["shoulder"].pos[0])
"""Where the shoulder's turning axis stands on x, 38.8 mm in front of the base's origin. A plan
at or behind it folds the arm back over its base, so a workspace starts in front of it."""

POCKET_M = float(math.hypot(*POCKET_OFFSET_SITE_M))
"""How far the planner's point, the centre of the jaws' pocket, is from the jaws' tip, 6.7 mm:
the most the tip can be below the point a plan puts at the workspace's floor, whichever way the
jaws face. So the floor stands at least this far above the table."""

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
"""A spot's or a mark's name: what a program and a field's path say it by, so no dot or space."""

_DEVICE = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])\Z")
"""Robot names that Windows keeps for a device whatever extension follows them, so that
`com3.yaml` would open the serial port COM3 rather than a file. Robot names are lowercase."""

_SHOWN_CHARS = 40
"""How much of a value a problem quotes."""


# ── problems ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a cell: its field as a dotted path (`poses.home.wrist_roll`), or ""
    for the file as a whole, and what is wrong with it."""

    field: str
    message: str

    def said(self, path: Path | None) -> str:
        """The problem in one line, after the file it is in."""
        where = f"{path}: " if path is not None else ""
        return f"{where}{self.field}: {self.message}" if self.field else f"{where}{self.message}"


class CellError(Exception):
    """A cell that cannot be used, or none to read: every problem, each naming the file and the
    field. Its text is the first problem, and how many more there are, which
    `roboglot caap cell show` lists."""

    def __init__(self, path: Path | None, problems: Sequence[Problem], *, robot: str = "") -> None:
        self.path = path
        self.problems = tuple(problems) or (Problem("", "the cell cannot be used"),)
        self.robot = robot
        said = self.problems[0].said(path)
        if len(self.problems) > 1:
            show = "roboglot caap cell show" + (f" --robot {robot}" if robot else "")
            said += f"; and {len(self.problems) - 1} more, which {show} lists"
        super().__init__(said)


# ── what a cell is ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Placed:
    """Where the chain puts the jaws' tip for a set of joints: x, y and z in metres in the base's
    frame, and the jaws' yaw in degrees, 0 when they close along y (`Kinematics.fk`'s)."""

    x: float
    y: float
    z: float
    yaw_deg: float


@dataclass(frozen=True)
class Spot:
    """A place on the table: the five arm joints read with the jaws' tip on it, and where the chain
    puts that tip, `x` and `y`, and `z`, the table's height there by the chain. `object_m` is the
    side of the cube a dry run stands on it, None on the bowl's spot, and `yaw_deg` how that cube
    is turned, where the cell says, else None."""

    name: str
    joints: Mapping[str, float]
    x: float
    y: float
    z: float
    object_m: float | None
    yaw_deg: float | None


@dataclass(frozen=True)
class Bowl:
    """The bowl: the spot it stands on, its width inside its walls along x and along y, and how
    high its walls stand, in metres."""

    spot: str
    inner_m: tuple[float, float]
    wall_h_m: float


@dataclass(frozen=True)
class Mark:
    """A point on the table at `x_m`, `y_m`, measured with a ruler from the base's origin, and the
    arm joints read with the jaws' tip on it."""

    name: str
    x_m: float
    y_m: float
    joints: Mapping[str, float]


@dataclass(frozen=True)
class Cell:
    """A cell that passed every check, as `load_cell` gives it (the module's docstring says what
    each field is). `path` is the file, `registry` the registry dir it is under, and `sha256` the
    sha256 of the file's bytes, which a pass is recorded by (`roboglot_caap.passes`). `sign` and
    `offset_deg` are the chain's, for the five arm joints in `ARM`'s order. Nothing here changes
    after it is read, so the cell a pass names is the cell that is used."""

    robot: str
    path: Path
    registry: Path
    sha256: str
    poses: Mapping[str, Mapping[str, float]]
    spots: Mapping[str, Spot]
    detect: str
    bowl: Bowl | None
    arm_deg_s: float
    gripper_per_s: float
    sign: tuple[float, ...]
    offset_deg: tuple[float, ...]
    tool_offset_m: tuple[float, float, float]
    travel: Mapping[str, tuple[float, float]]
    workspace: Mapping[str, tuple[float, float]]
    marks: Mapping[str, Mark]
    yaw_period_deg: float = DEFAULT_YAW_PERIOD_DEG

    @property
    def detection(self) -> Spot:
        """The spot `look()` and `detect_cube()` answer with."""
        return self.spots[self.detect]

    @property
    def bowl_spot(self) -> Spot | None:
        """The spot the bowl stands on, or None for a table with no bowl."""
        return None if self.bowl is None else self.spots[self.bowl.spot]

    def joint_map(self) -> JointMap:
        """The arm joints' signs and offsets between their readings and the chain."""
        return JointMap(sign=self.sign, offset_deg=self.offset_deg)

    def kinematics(self) -> Kinematics:
        """The planner on this arm: its joint map, its tool offset and its gripper's speed. A new
        one each call, since one is not to be shared between threads."""
        return Kinematics(
            self.joint_map(), self.tool_offset_m, gripper_vmax_pct_s=self.gripper_per_s
        )


@dataclass(frozen=True)
class SkillsInputs:
    """What a cell gives the skills and the planner, under the names the program runner takes
    them by (`roboglot_caap.runner.program.ProgramRunner`): `kinematics`, the planner on the arm,
    `config`, every key the skills, the planner and the runner read, and `poses`, the taught poses
    by name. Built fresh by `skills_inputs`, so no two runs share one."""

    kinematics: Kinematics
    config: dict[str, Any]
    poses: dict[str, dict[str, float]]

    def kwargs(self) -> dict[str, Any]:
        """The three as keyword arguments, for
        `ProgramRunner(source, senses=..., **inputs.kwargs())`."""
        return {"kinematics": self.kinematics, "config": self.config, "poses": self.poses}


def skills_inputs(cell: Cell, *, budget_s: float | None = None) -> SkillsInputs:
    """Everything the skills and the planner take from an arm, built from its cell. The skills
    fill in no key they read (`Skills.__init__`), so every one is here, from the cell:

    - `control`: `vmax_deg_s`, the cell's arm speed, at a `speed_scale` of 1, so that the
      planner's limit is the cell's speed; `plan_margin_deg` (`PLAN_MARGIN_DEG`);
      `gripper_vmax_pct_s`, the cell's gripper speed, which the planner is built with too, and
      which the skills read from the planner; and `yaw_period_deg`, the cell's, a half turn where
      the cell leaves it out.
    - `limits`: every joint's travel, which the skills narrow by the margin.
    - `workspace`: the cell's box.
    - `scene`: `bowl_xy`, the bowl's spot, or None for a table with no bowl; `spots`, every spot's
      x, y and z by name, for `spot()`; and `bowl_check`, "grip", since no camera checks the bowl:
      `cube_in_bowl()` answers from the grip history.
    - `objects`: `cube.size_m`, the side of the cube on the detection spot, which `look()` finds;
      and `bowl`, its `inner_xy_m` and `wall_h_m`, left out for a table with no bowl.
    - `budgets`: `episode_timeout_s`, `budget_s`: a program's time on the arm, which is the
      task's and not the arm's, the `manipulate` segment it runs as: the task file's
      `policy.segment_s`, and Roboglot's default segment (`DEFAULT_SEGMENT_S`) for None, as where
      no task file says.
    - `tcp` and `sim_real_map`: the tool offset and the joint map as CaaP's config held them, for
      whatever builds a planner from a config (`JointMap.from_config`).

    The poses are `home` and `look`, all six joints each. A `budget_s` that is no segment's
    length, above 0 and `SEGMENT_MAX_S` at the most, is a ValueError."""
    from roboglot.glotfile.schema import DEFAULT_SEGMENT_S, SEGMENT_MAX_S

    budget = DEFAULT_SEGMENT_S if budget_s is None else float(budget_s)
    if not (math.isfinite(budget) and 0 < budget <= SEGMENT_MAX_S):
        raise ValueError(
            f"budget_s is {budget_s!r}, and a program runs as one manipulate segment, which lasts "
            f"more than 0 s and {SEGMENT_MAX_S:g} s at the most"
        )
    bowl = cell.bowl_spot
    objects: dict[str, Any] = {"cube": {"size_m": cell.detection.object_m}}
    if cell.bowl is not None:
        objects["bowl"] = {"inner_xy_m": list(cell.bowl.inner_m), "wall_h_m": cell.bowl.wall_h_m}
    config: dict[str, Any] = {
        "control": {
            "vmax_deg_s": cell.arm_deg_s,
            "speed_scale": 1.0,
            "plan_margin_deg": PLAN_MARGIN_DEG,
            "gripper_vmax_pct_s": cell.gripper_per_s,
            "yaw_period_deg": cell.yaw_period_deg,
        },
        "limits": {joint: list(cell.travel[joint]) for joint in JOINTS},
        "workspace": {axis: list(cell.workspace[axis]) for axis in AXES},
        "scene": {
            "bowl_xy": None if bowl is None else [bowl.x, bowl.y],
            "spots": {name: [spot.x, spot.y, spot.z] for name, spot in cell.spots.items()},
            "bowl_check": "grip",
        },
        "objects": objects,
        "budgets": {"episode_timeout_s": budget},
        "tcp": {"offset_m": list(cell.tool_offset_m)},
        "sim_real_map": {
            joint: {"sign": sign, "offset": offset}
            for joint, sign, offset in zip(ARM, cell.sign, cell.offset_deg, strict=True)
        },
    }
    poses = {name: dict(cell.poses[name]) for name in POSES}
    return SkillsInputs(cell.kinematics(), config, poses)


# ── where it is, and whose ──────────────────────────────────────────────────────────────


def cap_speed(rate_hz: float = RUNNER_RATE_HZ) -> float:
    """The fastest a joint may go at `rate_hz` sends a second under Roboglot's step cap, in its own
    units a second: the cap a send at that rate is given (`speed_cap`, from the arm's default
    `MAX_STEP_DEG`), that many times a second. LeRobot caps the gripper's 0 to 100 a send as it
    caps the joints' degrees, so the gripper's speed is held to the same number."""
    from roboglot_lerobot.policy.loop import speed_cap
    from roboglot_lerobot.real import MAX_STEP_DEG

    return speed_cap(MAX_STEP_DEG, rate_hz) * rate_hz


def _refused(robot: str, why: str) -> CellError:
    return CellError(None, [Problem("", why)], robot=robot)


def arm_registry(robot: str, registry_dir: str | Path | None = None) -> Path:
    """The registry dir `robot`'s cell is under, once the registry has said that `robot` is a
    registered SO-101 driven as `lerobot:real`. Anything else is a `CellError`, in the registry's
    own words where it has them: a name that is no robot's, a robot that is not there, a registry a
    project's `.env` chose, which nothing reads, or a robot of another kind."""
    return _arm_entry(robot, registry_dir)[0]


def registered_rest_pose(
    robot: str, registry_dir: str | Path | None = None
) -> dict[str, float] | None:
    """`robot`'s rest pose as the registry records it now, each joint's angle in degrees as
    `roboglot robot rest-pose` read it off the arm, or None where it records none. A run on the
    arm starts a program there, so the check plays it from there too, as recorded, and a pass
    names it (`roboglot_caap.passes`). Read afresh at every call, from the registry `robot`'s
    cell is under, which is a `CellError` as for `arm_registry` where it no longer says `robot`
    is a registered SO-101."""
    _, entry = _arm_entry(robot, registry_dir)
    return None if entry.rest_pose is None else dict(entry.rest_pose)


def _arm_entry(robot: str, registry_dir: str | Path | None = None) -> tuple[Path, RobotEntry]:
    """The registry dir and `robot`'s entry in it, checked as `arm_registry` says."""
    from roboglot.registry import Registry, RegistryError, check_name
    from roboglot_lerobot.arms import ROBOT_TYPE

    try:
        check_name(robot)
        registry = Registry(registry_dir)
        entry = registry.robot(robot)
    except RegistryError as e:
        raise _refused(robot, str(e)) from e
    if entry.spec != "lerobot:real":
        raise _refused(
            robot,
            f"{robot} is registered as {entry.spec}, and a cell is for an SO-101 arm registered "
            "as lerobot:real",
        )
    if (entry.robot_type or ROBOT_TYPE) != ROBOT_TYPE:
        raise _refused(
            robot,
            f"{robot} is registered as {entry.robot_type}, and a cell is for the SO-101 "
            f"({ROBOT_TYPE}), whose chain the planner works on",
        )
    if _DEVICE.match(robot):
        raise _refused(
            robot,
            f"{robot} is a name Windows keeps for a device, so {robot}.yaml would open the device "
            "rather than a file: register the arm under another name for its cell",
        )
    return registry.base, entry


def cell_path(robot: str, registry: Path) -> Path:
    """Where `robot`'s cell is under the registry dir `registry`."""
    return registry.joinpath(*CELLS, f"{robot}.yaml")


# ── reading ─────────────────────────────────────────────────────────────────────────────


class _Loader(yaml.SafeLoader):
    """`yaml.safe_load`'s loader, but a key given twice in one block is refused where PyYAML would
    keep the last: a second `home:` pasted below the first would otherwise replace it unseen."""


_MERGE = "tag:yaml.org,2002:merge"

_PLAIN_INT = re.compile(r"[-+]?(0|[1-9][0-9]*)\Z")
_PLAIN_FLOAT = re.compile(
    r"[-+]?([0-9]+\.[0-9]*|\.[0-9]+)([eE][-+][0-9]+)?\Z|[-+]?(0|[1-9][0-9]*)\Z"
    r"|[-+]?\.(inf|Inf|INF)\Z|\.(nan|NaN|NAN)\Z"
)


class _Unplain(str):
    """A number written as YAML 1.1 reads otherwise than a person may mean: octal for a leading
    0 (`-012` is -10), base 60 for a colon (`1:05` is 65), hexadecimal, binary, or with
    underscores. It is kept as the text it was, with what YAML would have made of it, and
    `_Reading.number` refuses it by its field."""

    read_as: Any

    def __new__(cls, text: str, read_as: Any) -> _Unplain:
        made = super().__new__(cls, text)
        made.read_as = read_as
        return made


def _plain(pattern: re.Pattern[str], construct: Any) -> Any:
    def build(loader: _Loader, node: yaml.ScalarNode) -> Any:
        text = loader.construct_scalar(node)
        if pattern.match(text):
            return construct(loader, node)
        return _Unplain(text, construct(loader, node))

    return build


def _mapping_once(loader: _Loader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        if key_node.tag == _MERGE:
            continue  # a key beside `<<:` overrides the merged one, by YAML's own rule
        key = loader.construct_object(key_node)
        try:
            twice = key in seen
        except TypeError:
            continue  # unhashable: SafeLoader refuses it below, in its own words
        if twice:
            raise yaml.constructor.ConstructorError(
                "while reading a block",
                node.start_mark,
                f"{key!r} is given twice",
                key_node.start_mark,
            )
        seen.add(key)
    return loader.construct_mapping(node)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping_once)
_Loader.add_constructor(
    "tag:yaml.org,2002:int", _plain(_PLAIN_INT, yaml.SafeLoader.construct_yaml_int)
)
_Loader.add_constructor(
    "tag:yaml.org,2002:float", _plain(_PLAIN_FLOAT, yaml.SafeLoader.construct_yaml_float)
)


def _parse(raw: bytes, path: Path, robot: str) -> Any:
    """The file's bytes as YAML: UTF-8 with or without a byte-order mark, or UTF-16 with one,
    which PyYAML tells from the mark. A file nested deeper than Python's recursion goes is no
    cell either, and is refused as one."""
    try:
        return yaml.load(raw, Loader=_Loader)
    except yaml.MarkedYAMLError as e:
        mark = e.problem_mark or e.context_mark
        where = f"line {mark.line + 1}, column {mark.column + 1}: " if mark is not None else ""
        said = e.problem or e.context or "not YAML"
        raise CellError(path, [Problem("", f"{where}{said}")], robot=robot) from e
    except yaml.YAMLError as e:
        raise CellError(path, [Problem("", f"not YAML: {e}")], robot=robot) from e
    except RecursionError as e:
        raise CellError(
            path, [Problem("", "nests blocks and lists deeper than a cell ever does")], robot=robot
        ) from e


def _shown(value: Any) -> str:
    said = repr(value)
    return said if len(said) <= _SHOWN_CHARS else said[: _SHOWN_CHARS - 3] + "..."


def _num(value: float) -> str:
    """A number as short as it reads exactly, and every digit where the short form would round
    it, so that a value just past a limit never reads as the limit itself."""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def _at(parent: str, key: str) -> str:
    return f"{parent}.{key}" if parent else key


@dataclass
class _SpotRead:
    joints: dict[str, float] | None
    object_m: float | None
    yaw_deg: float | None
    whole: bool


@dataclass
class _Reading:
    """One reading of a cell: the problems found, and every value that read well, for what
    `inspect_cell` can place before the whole cell is right."""

    robot: str
    problems: list[Problem] = field(default_factory=list)
    poses: dict[str, dict[str, float]] = field(default_factory=dict)
    spots: dict[str, _SpotRead] = field(default_factory=dict)
    detect: str | None = None
    has_bowl: bool = False
    bowl_named: str | None = None
    bowl: Bowl | None = None
    arm_deg_s: float | None = None
    gripper_per_s: float | None = None
    sign: tuple[float, ...] | None = None
    offset_deg: tuple[float, ...] | None = None
    tool_offset_m: tuple[float, float, float] | None = None
    travel: dict[str, tuple[float, float]] | None = None
    joint_travel: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Each joint's travel that read right, whether every joint's did or not, for the rest pose's
    warning (`rest_at_edges`); `travel` is the whole block, or None."""
    workspace: dict[str, tuple[float, float]] | None = None
    marks: dict[str, Mark] = field(default_factory=dict)
    mark_count: int = 0
    yaw_period_deg: float | None = None
    yaw_period_default: bool = False

    def problem(self, at: str, message: str) -> None:
        self.problems.append(Problem(at, message))

    def number(self, value: Any, at: str) -> float | None:
        """A finite number, or None and a problem. YAML reads `3e-2`, with no point, as text, and
        `-012` as octal, and a problem says how to write each."""
        if value is None:
            self.problem(at, "is empty")
            return None
        if isinstance(value, bool):
            self.problem(at, f"is {str(value).lower()}, not a number")
            return None
        if isinstance(value, _Unplain):
            self.problem(
                at,
                f"is {_shown(str(value))}, which YAML reads as {_shown(value.read_as)}: write it "
                "in plain decimals, with no leading 0, colon or underscore",
            )
            return None
        if isinstance(value, int | float):
            try:
                number = float(value)
            except OverflowError:
                number = math.inf
            if not math.isfinite(number):
                self.problem(at, f"is {_shown(value)}, not a finite number")
                return None
            return number
        if isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                pass
            else:
                if math.isfinite(number):
                    self.problem(
                        at, f"is {_shown(value)}, which YAML reads as text: write {number!r}"
                    )
                    return None
        self.problem(at, f"is {_shown(value)}, not a number")
        return None

    def block(
        self, value: Any, at: str, keys: Sequence[str], *, required: Sequence[str] = ()
    ) -> dict[str, Any] | None:
        """A block of fields named by `keys`, or None and a problem. A key it does not name is a
        problem of its own, with the nearest name it does; a required key left out is one too."""
        if value is None:
            self.problem(at, "is empty")
            return None
        if not isinstance(value, dict):
            self.problem(at, f"is {_shown(value)}, where a block of fields belongs")
            return None
        known: dict[str, Any] = {}
        for key, inner in value.items():
            if isinstance(key, str) and key in keys:
                known[key] = inner
                continue
            near = difflib.get_close_matches(str(key), keys, n=1)
            hint = f": did you mean {near[0]}?" if near else f", which are {', '.join(keys)}"
            self.problem(_at(at, str(key)), f"is not one of this block's fields{hint}")
        for key in required:
            if key not in value:
                self.problem(_at(at, key), "is missing")
        return known

    def named(self, value: Any, at: str, kind: str) -> dict[str, Any]:
        """A block of entries under names a person chose, each a plain name."""
        if not isinstance(value, dict):
            self.problem(at, f"is {_shown(value)}, where {kind} by name belong")
            return {}
        out: dict[str, Any] = {}
        for key, inner in value.items():
            if not (isinstance(key, str) and _NAME.match(key)):
                self.problem(
                    at,
                    f"{_shown(key)} is no name for one of its {kind}: letters, digits, - and _, "
                    "starting with a letter or a digit",
                )
                continue
            out[key] = inner
        return out

    def pair(self, value: Any, at: str) -> tuple[float, float] | None:
        """`[low, high]`, the low end below the high one."""
        if value is None:
            self.problem(at, "is empty")
            return None
        if not (isinstance(value, list) and len(value) == 2):
            self.problem(at, f"is {_shown(value)}, where [low, high] belongs")
            return None
        lo = self.number(value[0], f"{at}[0]")
        hi = self.number(value[1], f"{at}[1]")
        if lo is None or hi is None:
            return None
        if not lo < hi:
            self.problem(
                at, f"is [{_num(lo)}, {_num(hi)}], and its low end has to be below its high end"
            )
            return None
        return lo, hi

    def joints(
        self, value: Any, at: str, required: Sequence[str], allowed: Sequence[str]
    ) -> dict[str, float] | None:
        """Joints by name, the `required` ones all there, each a number; None if any is not."""
        block = self.block(value, at, allowed, required=required)
        if block is None:
            return None
        out: dict[str, float] = {}
        whole = all(joint in block for joint in required)
        for joint in allowed:
            if joint in block:
                number = self.number(block[joint], _at(at, joint))
                if number is None:
                    whole = False
                else:
                    out[joint] = number
        return out if whole else None

    def size(self, value: Any, at: str, *, most: float, why: str) -> float | None:
        """A number above 0 and at most `most`, which `why` gives the reason for."""
        number = self.number(value, at)
        if number is None:
            return None
        if not 0 < number <= most:
            self.problem(at, f"is {_num(number)}, and {why}")
            return None
        return number


def _read(raw: Any, robot: str) -> _Reading:
    """Every field of a cell, each checked on its own, then each against the others."""
    reading = _Reading(robot)
    required = [key for key in TOP_LEVEL if key not in OPTIONAL]
    top = reading.block(raw, "", TOP_LEVEL, required=required)
    if top is None:
        return reading
    _read_head(reading, top)
    _read_travel(reading, top)
    _read_chain(reading, top)
    _read_tool(reading, top)
    _read_speeds(reading, top)
    _read_workspace(reading, top)
    _read_bowl(reading, top)
    _read_spots(reading, top)
    _read_detect(reading, top)
    _read_yaw_period(reading, top)
    _read_poses(reading, top)
    _read_marks(reading, top)
    _check_against_travel(reading)
    return reading


def _read_yaw_period(reading: _Reading, top: dict[str, Any]) -> None:
    """The cell's yaw period, a half turn where it leaves the line out. An empty line is a problem,
    as every gap is, and never the default: it would mean something other than a line left out."""
    if "yaw_period_deg" not in top:
        reading.yaw_period_deg = DEFAULT_YAW_PERIOD_DEG
        reading.yaw_period_default = True
        return
    *most, last = (f"{p:g}" for p in YAW_PERIODS)
    periods = f"{', '.join(most)} or {last}"
    if top["yaw_period_deg"] is None:
        reading.problem(
            "yaw_period_deg",
            f"is empty: {periods}, or leave the line out for {DEFAULT_YAW_PERIOD_DEG:g}",
        )
        return
    period = reading.number(top["yaw_period_deg"], "yaw_period_deg")
    if period is not None and period not in YAW_PERIODS:
        reading.problem(
            "yaw_period_deg",
            f"is {_num(period)}, and a yaw period is {periods}: a quarter turn for an object "
            "square or round seen from above, a half turn for any other, as jaws turned half a "
            "turn close on the same two faces, and a full turn for none",
        )
    elif period is not None:
        reading.yaw_period_deg = period


def _read_head(reading: _Reading, top: dict[str, Any]) -> None:
    if "version" in top:
        version = top["version"]
        if version is None:
            reading.problem("version", "is empty")
        elif isinstance(version, bool) or version != VERSION:
            reading.problem(
                "version", f"is {_shown(version)}, and this roboglot-caap reads version {VERSION}"
            )
    if "robot" in top:
        named = top["robot"]
        if named is None:
            reading.problem("robot", "is empty")
        elif named != reading.robot:
            reading.problem(
                "robot",
                f"is {_shown(named)}, and this is the cell of {reading.robot}: a cell is one "
                "arm's, and one copied from another arm still says whose it was",
            )


def _read_travel(reading: _Reading, top: dict[str, Any]) -> None:
    if "travel" not in top:
        return
    block = reading.block(top["travel"], "travel", JOINTS, required=JOINTS)
    if block is None:
        return
    travel: dict[str, tuple[float, float]] = {}
    for joint in JOINTS:
        if joint not in block:
            continue
        at = f"travel.{joint}"
        span = reading.pair(block[joint], at)
        if span is None:
            continue
        lo, hi = span
        if joint == "gripper" and not (lo >= 0.0 and hi <= 100.0):
            reading.problem(at, f"is [{_num(lo)}, {_num(hi)}], beyond the gripper's 0 to 100")
            continue
        if joint != "gripper" and not (lo >= -HALF_TURN_DEG and hi <= HALF_TURN_DEG):
            reading.problem(
                at,
                f"is [{_num(lo)}, {_num(hi)}], beyond half a turn either way, which no "
                "calibration of the arm gives",
            )
            continue
        travel[joint] = span
    reading.joint_travel = travel
    if len(travel) == len(JOINTS):
        reading.travel = dict(travel)


def _read_chain(reading: _Reading, top: dict[str, Any]) -> None:
    if "chain" not in top:
        return
    block = reading.block(top["chain"], "chain", ARM, required=ARM)
    if block is None:
        return
    signs: list[float] = []
    offsets: list[float] = []
    fields = ("sign", "offset_deg")
    for joint in ARM:
        if joint not in block:
            continue
        at = f"chain.{joint}"
        row = reading.block(block[joint], at, fields, required=fields)
        if row is None:
            continue
        if "sign" in row:
            sign = reading.number(row["sign"], f"{at}.sign")
            if sign is not None and sign not in (1.0, -1.0):
                reading.problem(f"{at}.sign", f"is {_num(sign)}, and a sign is 1 or -1")
            elif sign is not None:
                signs.append(sign)
        if "offset_deg" in row:
            offset = reading.number(row["offset_deg"], f"{at}.offset_deg")
            if offset is not None and abs(offset) > HALF_TURN_DEG:
                reading.problem(f"{at}.offset_deg", f"is {_num(offset)}, more than half a turn")
            elif offset is not None:
                offsets.append(offset)
    if len(signs) == len(ARM):
        reading.sign = tuple(signs)
    if len(offsets) == len(ARM):
        reading.offset_deg = tuple(offsets)


TOOL_REACH_M = float(math.hypot(*chain.SITE.pos))
"""How far the gripper's site sits from the wrist roll's joint, about 10 cm: the jaws' tip lies
within that of the site, so a tool offset beyond it is a slip of units, millimetres for metres."""

REACH_M = (
    sum(
        math.hypot(*chain.BODIES[body].pos)
        for body in ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
    )
    + 2 * TOOL_REACH_M
)
"""Farther from the base's origin than the jaws' tip ever is, about 0.65 m: every link from the
base to the gripper, the site's reach and the longest tool offset a cell may give, laid end to
end. A place or a box beyond it is one given in millimetres or centimetres."""


def _read_tool(reading: _Reading, top: dict[str, Any]) -> None:
    if "tool_offset_m" not in top:
        return
    value = top["tool_offset_m"]
    if value is None:
        reading.problem("tool_offset_m", "is empty")
        return
    if not (isinstance(value, list) and len(value) == 3):
        reading.problem("tool_offset_m", f"is {_shown(value)}, where [x, y, z] belongs")
        return
    numbers = [reading.number(v, f"tool_offset_m[{i}]") for i, v in enumerate(value)]
    if numbers[0] is None or numbers[1] is None or numbers[2] is None:
        return
    x, y, z = numbers[0], numbers[1], numbers[2]
    if math.hypot(x, y, z) > TOOL_REACH_M:
        reading.problem(
            "tool_offset_m",
            f"is [{_num(x)}, {_num(y)}, {_num(z)}], {math.hypot(x, y, z):.3g} m from the "
            f"gripper's site, and the site is {TOOL_REACH_M:.3f} m from the wrist: give it in "
            "metres",
        )
        return
    reading.tool_offset_m = (x, y, z)


def _slowest_speed(reading: _Reading, key: str) -> tuple[float, str, float] | None:
    """The slowest a speed may be: one at which the joint with the widest travel crosses it in
    the longest segment a program runs as, with that joint and its travel; None while the travel
    does not read right. Any slower and a move across the travel outlasts every segment, and a
    speed near 0 is a slip that would make the skills plan for ever."""
    from roboglot.glotfile.schema import SEGMENT_MAX_S

    if reading.travel is None:
        return None
    joints = ("gripper",) if key == "gripper_per_s" else ARM
    span, joint = max((hi - lo, joint) for joint in joints for lo, hi in (reading.travel[joint],))
    return span / SEGMENT_MAX_S, joint, span


def _read_speeds(reading: _Reading, top: dict[str, Any]) -> None:
    from roboglot.glotfile.schema import SEGMENT_MAX_S

    if "speeds" not in top:
        return
    keys = ("arm_deg_s", "gripper_per_s")
    block = reading.block(top["speeds"], "speeds", keys, required=keys)
    if block is None:
        return
    cap = cap_speed()
    units = {"arm_deg_s": "degrees", "gripper_per_s": "of the gripper's 0 to 100"}
    for key in keys:
        if key not in block:
            continue
        at = f"speeds.{key}"
        speed = reading.number(block[key], at)
        if speed is None:
            continue
        slowest = _slowest_speed(reading, key)
        if speed <= 0:
            reading.problem(at, f"is {_num(speed)}, and a speed is above 0")
        elif speed > cap:
            reading.problem(
                at,
                f"is {_num(speed)} {units[key]} a second, faster than the {_num(cap)} that "
                f"Roboglot's step cap allows at the program runner's {RUNNER_RATE_HZ:g} sends a "
                "second",
            )
        elif slowest is not None and speed < slowest[0]:
            least, joint, span = slowest
            across = f"{span:.0f} degrees" if key == "arm_deg_s" else f"{span:.0f}"
            reading.problem(
                at,
                f"is {_num(speed)} {units[key]} a second, too slow for {joint} to cross its "
                f"travel of {across} in the {SEGMENT_MAX_S:g} s a segment lasts at the most: "
                f"{math.ceil(least * 10) / 10:g} at the least",
            )
        elif key == "arm_deg_s":
            reading.arm_deg_s = speed
        else:
            reading.gripper_per_s = speed


def _read_workspace(reading: _Reading, top: dict[str, Any]) -> None:
    """The box, each axis within the arm's reach, and x starting in front of the shoulder's
    turning axis; its floor is held to the table once the spots are placed
    (`_check_against_workspace`)."""
    if "workspace" not in top:
        return
    block = reading.block(top["workspace"], "workspace", AXES, required=AXES)
    if block is None:
        return
    box: dict[str, tuple[float, float]] = {}
    for axis in AXES:
        if axis not in block:
            continue
        at = f"workspace.{axis}"
        span = reading.pair(block[axis], at)
        if span is None:
            continue
        lo, hi = span
        if lo < -REACH_M or hi > REACH_M:
            reading.problem(
                at,
                f"is [{_num(lo)}, {_num(hi)}], beyond anything the jaws' tip reaches, "
                f"{REACH_M:.2f} m from the base's origin: give it in metres",
            )
            continue
        if axis == "x" and lo <= PAN_AXIS_X_M:
            reading.problem(
                at,
                f"starts at {_num(lo)}, not in front of the shoulder's turning axis at "
                f"{PAN_AXIS_X_M:.4f} m: a plan there folds the arm back over its base",
            )
            continue
        box[axis] = span
    if len(box) == len(AXES):
        reading.workspace = box


def _read_bowl(reading: _Reading, top: dict[str, Any]) -> None:
    if "bowl" not in top:
        return
    reading.has_bowl = True
    if top["bowl"] is None:
        reading.problem(
            "bowl", "is empty: give its spot and its size, or leave the block out for no bowl"
        )
        return
    keys = ("spot", "inner_m", "wall_h_m")
    block = reading.block(top["bowl"], "bowl", keys, required=keys)
    if block is None:
        return
    if "spot" in block:
        spot = block["spot"]
        if spot is None:
            reading.problem("bowl.spot", "is empty")
        elif not isinstance(spot, str):
            reading.problem("bowl.spot", f"is {_shown(spot)}, where a spot's name belongs")
        else:
            reading.bowl_named = spot
    in_metres = f"a size is above 0 and {SIZE_MOST_M:g} m at the most: give it in metres"
    inner: tuple[float, float] | None = None
    if "inner_m" in block:
        width = block["inner_m"]
        if width is None:
            reading.problem("bowl.inner_m", "is empty")
        elif not (isinstance(width, list) and len(width) == 2):
            reading.problem("bowl.inner_m", f"is {_shown(width)}, where [x, y] belongs")
        else:
            along_x = reading.size(width[0], "bowl.inner_m[0]", most=SIZE_MOST_M, why=in_metres)
            along_y = reading.size(width[1], "bowl.inner_m[1]", most=SIZE_MOST_M, why=in_metres)
            if along_x is not None and along_y is not None:
                inner = (along_x, along_y)
    wall = None
    if "wall_h_m" in block:
        wall = reading.size(block["wall_h_m"], "bowl.wall_h_m", most=SIZE_MOST_M, why=in_metres)
    if reading.bowl_named is not None and inner is not None and wall is not None:
        reading.bowl = Bowl(reading.bowl_named, inner, wall)


def jaws_widest_m() -> float:
    """The widest cube the jaws take in a dry run: as wide as they open there, less the clearance
    they stop at, by the chain."""
    return chain.jaw_gap(JAW_SEARCH_TOP_RAD) - JAW_CLEARANCE_M


def _read_spots(reading: _Reading, top: dict[str, Any]) -> None:
    if "spots" not in top:
        return
    if top["spots"] is None:
        reading.problem("spots", "is empty")
        return
    spots = reading.named(top["spots"], "spots", "spots")
    widest = jaws_widest_m()
    if not reading.has_bowl:
        no_bowl = "no bowl block names one"
    elif reading.bowl_named is None:
        no_bowl = "bowl.spot names none yet"
    else:
        no_bowl = f"bowl.spot names {reading.bowl_named}"
    for name, value in spots.items():
        at = f"spots.{name}"
        on_bowl = name == reading.bowl_named
        block = reading.block(value, at, ("joints", "object_m", "yaw_deg"), required=("joints",))
        if block is None:
            reading.spots[name] = _SpotRead(None, None, None, whole=False)
            continue
        joints = None
        if "joints" in block:
            joints = reading.joints(block["joints"], f"{at}.joints", ARM, JOINTS)
        whole = joints is not None
        size = None
        if on_bowl and "object_m" in block:
            reading.problem(
                f"{at}.object_m", "is given, and the bowl stands here, where a dry run puts no cube"
            )
            whole = False
        elif "object_m" in block:
            size = reading.size(
                block["object_m"],
                f"{at}.object_m",
                most=widest,
                why=f"the jaws take a cube up to {widest * 1000:.1f} mm across: give it in metres",
            )
            whole = whole and size is not None
        elif not on_bowl:
            reading.problem(
                f"{at}.object_m",
                f"is missing: a dry run stands a cube of this side on every spot but the bowl's, "
                f"and {no_bowl}",
            )
            whole = False
        yaw = None
        if on_bowl and "yaw_deg" in block:
            reading.problem(f"{at}.yaw_deg", "is given, and no cube stands on the bowl's spot")
            whole = False
        elif "yaw_deg" in block:
            yaw = reading.number(block["yaw_deg"], f"{at}.yaw_deg")
            if yaw is not None and abs(yaw) > HALF_TURN_DEG:
                reading.problem(
                    f"{at}.yaw_deg", f"is {_num(yaw)}, more than half a turn either way"
                )
                yaw = None
            whole = whole and yaw is not None
        reading.spots[name] = _SpotRead(joints, size, yaw, whole)
    named = reading.bowl_named
    if named is not None and isinstance(top["spots"], dict) and named not in top["spots"]:
        known = f" ({', '.join(spots)})" if spots else ""
        reading.problem("bowl.spot", f"is {named!r}, which is no spot of this cell{known}")
        reading.bowl = None


def _read_detect(reading: _Reading, top: dict[str, Any]) -> None:
    if "detect" not in top:
        return
    named = top["detect"]
    if named is None:
        reading.problem("detect", "is empty")
        return
    if not isinstance(named, str):
        reading.problem("detect", f"is {_shown(named)}, where a spot's name belongs")
        return
    spots = top.get("spots")
    if isinstance(spots, dict) and named not in spots:
        known = f" ({', '.join(str(k) for k in spots)})" if spots else ""
        reading.problem("detect", f"is {named!r}, which is no spot of this cell{known}")
        return
    if named == reading.bowl_named:
        reading.problem("detect", f"is {named!r}, the bowl's spot, where no cube stands")
        return
    reading.detect = named


def _read_poses(reading: _Reading, top: dict[str, Any]) -> None:
    if "poses" not in top:
        return
    block = reading.block(top["poses"], "poses", POSES, required=POSES)
    if block is None:
        return
    for name in POSES:
        if name in block:
            joints = reading.joints(block[name], f"poses.{name}", JOINTS, JOINTS)
            if joints is not None:
                reading.poses[name] = joints


def _within_reach(reading: _Reading, block: dict[str, Any], at: str, key: str) -> float | None:
    """A mark's measure along x or y, a number no farther out than the jaws' tip reaches."""
    if key not in block:
        return None
    value = reading.number(block[key], f"{at}.{key}")
    if value is not None and abs(value) > REACH_M:
        reading.problem(
            f"{at}.{key}",
            f"is {_num(value)}, beyond anything the jaws' tip reaches, {REACH_M:.2f} m from the "
            "base's origin: give it in metres",
        )
        return None
    return value


def _read_marks(reading: _Reading, top: dict[str, Any]) -> None:
    if top.get("marks") is None:
        return  # left out, or left empty: an arm with no marks yet
    marks = reading.named(top["marks"], "marks", "marks")
    reading.mark_count = len(marks)
    keys = ("x_m", "y_m", "joints")
    for name, value in marks.items():
        at = f"marks.{name}"
        block = reading.block(value, at, keys, required=keys)
        if block is None:
            continue
        x = _within_reach(reading, block, at, "x_m")
        y = _within_reach(reading, block, at, "y_m")
        joints = None
        if "joints" in block:
            joints = reading.joints(block["joints"], f"{at}.joints", ARM, JOINTS)
        if x is not None and y is not None and joints is not None:
            reading.marks[name] = Mark(name, x, y, MappingProxyType(dict(joints)))


def _check_against_travel(reading: _Reading) -> None:
    """Every joint a pose, a spot or a mark gives, inside that joint's travel: a reading outside
    it is a reading mistyped, or one the arm cannot be driven to."""
    travel = reading.travel
    if travel is None:
        return
    given: list[tuple[str, Mapping[str, float]]] = [
        (f"poses.{name}", joints) for name, joints in reading.poses.items()
    ]
    given += [
        (f"spots.{name}.joints", spot.joints)
        for name, spot in reading.spots.items()
        if spot.joints is not None
    ]
    given += [(f"marks.{name}.joints", mark.joints) for name, mark in reading.marks.items()]
    for at, joints in given:
        for joint, value in joints.items():
            lo, hi = travel[joint]
            if not lo <= value <= hi:
                reading.problem(
                    f"{at}.{joint}",
                    f"is {_num(value)}, outside its travel [{_num(lo)}, {_num(hi)}]",
                )


# ── the chain's view of a cell ──────────────────────────────────────────────────────────


def tip_kinematics(
    sign: Sequence[float], offset_deg: Sequence[float], tool_offset_m: Sequence[float]
) -> Kinematics:
    """The planner's kinematics with its point at the jaws' tip rather than in the jaws' pocket.

    The planner's point is the centre of the jaws' pocket for a 3 cm cube, 4.5 mm back along the
    jaws from their tip and 5 mm across (`POCKET_OFFSET_SITE_M`), so that a plan that puts it on a
    cube's centre grasps the cube. A spot and a mark are where the tip touched the table, so the
    tip is what the chain is asked about there, through the planner's own `fk`."""
    tip = [t - p for t, p in zip(tool_offset_m, POCKET_OFFSET_SITE_M, strict=True)]
    return Kinematics(JointMap(sign=tuple(sign), offset_deg=tuple(offset_deg)), tip)


def place(kinematics: Kinematics, joints: Mapping[str, float]) -> Placed:
    """Where `kinematics` puts its point for the arm joints in `joints`."""
    x, y, z, yaw = kinematics.fk({joint: joints[joint] for joint in ARM})
    return Placed(x, y, z, yaw)


def _placer(reading: _Reading) -> Kinematics | None:
    if reading.sign is None or reading.tool_offset_m is None:
        return None
    offsets = reading.offset_deg if reading.offset_deg is not None else (0.0,) * len(ARM)
    return tip_kinematics(reading.sign, offsets, reading.tool_offset_m)


def _check_against_workspace(reading: _Reading, placed: Mapping[str, Placed | None]) -> None:
    """Once the chain places the spots with the cell's own offsets: every spot's tip inside the
    workspace's x and y, since a spot outside it is a place every plan is refused at; and the
    workspace's floor at least `POCKET_M` above the highest table any spot puts, since the floor
    is where the planner's point may go, and the jaws' tip can be that far below it."""
    box = reading.workspace
    if box is None or reading.offset_deg is None:
        return
    for name, tip in placed.items():
        if tip is None:
            continue
        outside = [
            f"{axis} {value:.3f} m, outside the workspace's {axis} [{_num(lo)}, {_num(hi)}]"
            for axis, value in (("x", tip.x), ("y", tip.y))
            for lo, hi in (box[axis],)
            if not lo <= value <= hi
        ]
        if outside:
            reading.problem(
                f"spots.{name}",
                f"the chain puts its tip at {' and '.join(outside)}, where every plan is refused: "
                "check its joints, the chain and the workspace",
            )
    tables = [(tip.z, name) for name, tip in placed.items() if tip is not None]
    if not tables:
        return
    table, highest = max(tables)
    floor = box["z"][0]
    if floor < table + POCKET_M:
        least = math.ceil((table + POCKET_M) * 1000) / 1000
        reading.problem(
            "workspace.z",
            f"starts at {_num(floor)}, and the spots put the table as high as {table:.3f} m "
            f"({highest}): the planner's point, the jaws' pocket, can stand {POCKET_M * 1000:.1f} "
            f"mm above their tip, so the floor is {least:.3f} m at the least, or the tip can go "
            "into the table",
        )


def _in_file_order(problems: Sequence[Problem]) -> tuple[Problem, ...]:
    """The problems in the order of the fields they are about, as the template has them, so that a
    person reading down the list reads down the file. A field the format does not name, and the
    file as a whole, come first."""

    def top(problem: Problem) -> int:
        head = re.split(r"[.\[]", problem.field, maxsplit=1)[0]
        return TOP_LEVEL.index(head) if head in TOP_LEVEL else -1

    return tuple(sorted(problems, key=top))


def _fit(reading: _Reading) -> tuple[Fit | None, str]:
    """The marks' fit, or None and why there is none yet."""
    count = reading.mark_count
    if count == 0:
        return None, (
            f"no marks: {LEAST_MARKS} or more, each measured with a ruler and read with the tip "
            "on it, fit the chain's offsets"
        )
    if len(reading.marks) < count:
        return None, "the fit waits until every mark reads right"
    if count < LEAST_MARKS:
        return None, f"{count} {'mark' if count == 1 else 'marks'}: the fit needs {LEAST_MARKS}"
    if reading.sign is None or reading.tool_offset_m is None:
        return None, "the fit waits for the chain's signs and the tool offset"
    fit = fit_marks(
        reading.marks.values(),
        sign=reading.sign,
        offset_deg=reading.offset_deg,
        tool_offset_m=reading.tool_offset_m,
    )
    return fit, fit.note()


@dataclass(frozen=True)
class RestAtEdge:
    """A body joint the arm's rest pose, as the registry records it, puts outside its travel in
    the cell, or inside it but within `roboglot_lerobot.verbs.TOL_DEG` of an end: the `joint`,
    its angle in the rest pose (`rest_deg`), its travel in the cell (`travel`), and how far inside
    the nearer end it is (`inside_deg`), None where it is outside."""

    joint: str
    rest_deg: float
    travel: tuple[float, float]
    inside_deg: float | None

    @property
    def outside(self) -> bool:
        return self.inside_deg is None

    def said(self) -> str:
        """The joint's angle against its travel, as a sentence says it after the joint and a verb:
        `at -100.9, outside its travel of -100..100`, or `at 96.4, 0.4 degrees inside its travel
        of -96.8..96.8`. Every number as the cell's problems print one (`_num`), so an angle just
        past an end never reads as the end, and the distance inside to a tenth, unless a tenth
        would make it none."""
        lo, hi = self.travel
        span = f"{_num(lo)}..{_num(hi)}"
        at = f"at {_num(self.rest_deg)}"
        if self.inside_deg is None:
            return f"{at}, outside its travel of {span}"
        if self.inside_deg == 0:
            return f"{at}, the end of its travel of {span}"
        by = f"{self.inside_deg:.1f}"
        if float(by) == 0:
            by = _num(self.inside_deg)
        return f"{at}, {by} degrees inside its travel of {span}"


def rest_at_edges(
    rest_pose: Mapping[str, float] | None, travel: Mapping[str, tuple[float, float]]
) -> tuple[RestAtEdge, ...]:
    """Each body joint of `rest_pose` outside its travel in `travel`, or inside it but within
    `TOL_DEG` of an end, in the pose's order (`RestAtEdge`); none for no rest pose, and none for
    a joint `travel` has no travel for.

    A run on the arm starts a program from the rest pose, and Roboglot leaves a joint that reads
    outside its travel out of every goal a program sends (`LeRobotReal._policy_goals`), so a
    program started there cannot move it: the first move that needs it stalls, or the segment
    does not start at all where the joint reads more than `roboglot_lerobot.real.OUT_OF_RANGE_DEG`
    outside (`LeRobotReal._start_refusal`). A joint inside its travel
    by `TOL_DEG` or less can read outside it there too: the arm counts as at rest with each body
    joint that far from its pose (`roboglot_lerobot.verbs.joint_at_rest`). The gripper is never
    judged, as a rest move never drives it (`roboglot_lerobot.verbs.rest_goal`)."""
    from roboglot_lerobot.verbs import TOL_DEG, rest_goal

    if rest_pose is None:
        return ()
    found: list[RestAtEdge] = []
    for joint, angle in rest_goal(dict(rest_pose)).items():
        span = travel.get(joint)
        if span is None:
            continue
        lo, hi = span
        if not lo <= angle <= hi:
            found.append(RestAtEdge(joint, angle, (lo, hi), None))
            continue
        inside = min(angle - lo, hi - angle)
        if inside <= TOL_DEG:
            found.append(RestAtEdge(joint, angle, (lo, hi), inside))
    return tuple(found)


def pose_said(rest_pose: Mapping[str, float]) -> str:
    """A rest pose, each joint and its angle in the registry's order, every angle as short as it
    reads exactly (`_num`): `shoulder_pan 0, shoulder_lift -90`."""
    return ", ".join(f"{joint} {_num(float(angle))}" for joint, angle in rest_pose.items())


def rest_warning(robot: str, edges: Sequence[RestAtEdge]) -> str | None:
    """What `roboglot caap cell show` warns of `robot`'s rest pose where it puts a joint at an
    edge of its travel (`rest_at_edges`), or None where it puts none there: each joint, its angle
    and its travel, outside it or how far inside, what follows for a run, and what to do."""
    from roboglot_lerobot.real import OUT_OF_RANGE_DEG
    from roboglot_lerobot.verbs import TOL_DEG

    if not edges:
        return None
    parts = [f"{edge.joint} {edge.said()}" for edge in edges]
    joints = parts[0] if len(parts) == 1 else "; ".join(parts[:-1]) + "; and " + parts[-1]
    near = ""
    if not all(edge.outside for edge in edges):
        near = (
            f"With the arm at rest, a joint can read up to {TOL_DEG:g} degrees from its pose, so "
            "one that close to an end can read outside its travel. "
        )
    return (
        f"{robot}'s rest pose puts {joints}. {near}A program cannot move a joint that reads "
        "outside its travel, since Roboglot leaves it out of every goal a program sends, so a "
        "run that starts from the rest pose with one there stalls on the first move that needs "
        "it, or refuses to start the program at all where the joint reads more than "
        f"{OUT_OF_RANGE_DEG:g} degrees outside. Calibrate the arm again with the fold inside the "
        "travel (lerobot-calibrate) and give the cell the travel roboglot doctor then prints, or "
        f"record a rest pose more than {TOL_DEG:g} degrees inside the travel (roboglot robot "
        f"rest-pose {robot})"
    )


@dataclass(frozen=True)
class CellReport:
    """What `inspect_cell` found: the file and its sha256, every problem, and where the chain puts
    the jaws' tip for each pose, spot and mark it can place (None for one it cannot yet, while its
    joints, the chain's signs or the tool offset are not right). The tips are placed with the
    cell's offsets, or with every offset at 0 while the cell gives none (`offsets_given`).
    `objects` is each spot's cube, its side and its turn, and `rulers` where each mark was
    measured. `fit` is the marks' fit, or None and `fit_note` saying why there is none. `cell` is
    the cell when there is no problem, else None. `yaw_period_deg` is the cell's yaw period, or
    None where it gives one wrong, and `yaw_period_default` says it is the default, a half turn,
    because the cell leaves it out. `rest_at_edges` is each body joint the arm's rest pose puts
    outside its travel or near an end (`rest_at_edges`), which is no problem of the cell's: a
    warning, which leaves the cell whole."""

    robot: str
    path: Path
    sha256: str
    problems: tuple[Problem, ...]
    poses: Mapping[str, Placed | None]
    spots: Mapping[str, Placed | None]
    marks: Mapping[str, Placed | None]
    offsets_given: bool
    detect: str | None
    bowl: Bowl | None
    objects: Mapping[str, tuple[float | None, float | None]]
    rulers: Mapping[str, tuple[float, float]]
    fit: Fit | None
    fit_note: str
    cell: Cell | None
    yaw_period_deg: float | None = None
    yaw_period_default: bool = False
    rest_at_edges: tuple[RestAtEdge, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_json(self) -> dict[str, Any]:
        """The report as `roboglot caap cell show --json` prints it."""

        def tip(placed: Placed | None) -> dict[str, float] | None:
            if placed is None:
                return None
            return {"x": placed.x, "y": placed.y, "z": placed.z, "yaw_deg": placed.yaw_deg}

        bowl = self.bowl
        return {
            "robot": self.robot,
            "file": str(self.path),
            "sha256": self.sha256,
            "ok": self.ok,
            "problems": [{"field": p.field, "problem": p.message} for p in self.problems],
            "offsets_given": self.offsets_given,
            "poses": {name: tip(placed) for name, placed in self.poses.items()},
            "spots": {
                name: {
                    "tip": tip(placed),
                    "object_m": self.objects.get(name, (None, None))[0],
                    "yaw_deg": self.objects.get(name, (None, None))[1],
                    "detect": name == self.detect,
                    "bowl": bowl is not None and name == bowl.spot,
                }
                for name, placed in self.spots.items()
            },
            "bowl": None
            if bowl is None
            else {"spot": bowl.spot, "inner_m": list(bowl.inner_m), "wall_h_m": bowl.wall_h_m},
            "yaw_period_deg": self.yaw_period_deg,
            "yaw_period_default": self.yaw_period_default,
            "marks": {
                name: {
                    "tip": tip(placed),
                    "x_m": self.rulers[name][0],
                    "y_m": self.rulers[name][1],
                }
                for name, placed in self.marks.items()
            },
            "fit": None if self.fit is None else self.fit.to_json(),
            "fit_note": self.fit_note,
            "rest_at_edges": [
                {
                    "joint": edge.joint,
                    "rest_deg": edge.rest_deg,
                    "travel": list(edge.travel),
                    "outside": edge.outside,
                    "inside_deg": edge.inside_deg,
                }
                for edge in self.rest_at_edges
            ],
        }


def inspect_cell(robot: str, *, registry_dir: str | Path | None = None) -> CellReport:
    """Read `robot`'s cell and say everything about it: every problem at once, the chain's tip for
    whatever it can place, the marks' fit, and each joint the arm's rest pose puts outside its
    travel or near an end (`rest_at_edges`). A robot that is not a registered SO-101, a cell that
    is not there and a file that is not YAML are a `CellError`; a problem in a field is in the
    report, and the report's cell is then None."""
    registry, entry = _arm_entry(robot, registry_dir)
    path = cell_path(robot, registry)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as e:
        raise CellError(
            path,
            [Problem("", f"no cell is here: roboglot caap cell new --robot {robot} writes one")],
            robot=robot,
        ) from e
    except OSError as e:
        raise CellError(path, [Problem("", f"cannot be read: {e}")], robot=robot) from e
    sha256 = hashlib.sha256(raw).hexdigest()
    reading = _read(_parse(raw, path, robot), robot)

    placer = _placer(reading)
    poses: dict[str, Placed | None] = {name: None for name in POSES}
    spots: dict[str, Placed | None] = {name: None for name in reading.spots}
    marks: dict[str, Placed | None] = {name: None for name in reading.marks}
    if placer is not None:
        for name, joints in reading.poses.items():
            poses[name] = place(placer, joints)
        for name, spot in reading.spots.items():
            if spot.joints is not None:
                spots[name] = place(placer, spot.joints)
        for name, mark in reading.marks.items():
            marks[name] = place(placer, mark.joints)
    _check_against_workspace(reading, spots)
    fit, fit_note = _fit(reading)
    return CellReport(
        robot=robot,
        path=path,
        sha256=sha256,
        problems=_in_file_order(reading.problems),
        poses=poses,
        spots=spots,
        marks=marks,
        offsets_given=reading.offset_deg is not None,
        detect=reading.detect,
        bowl=reading.bowl,
        objects={name: (spot.object_m, spot.yaw_deg) for name, spot in reading.spots.items()},
        rulers={name: (mark.x_m, mark.y_m) for name, mark in reading.marks.items()},
        fit=fit,
        fit_note=fit_note,
        cell=None if reading.problems else _cell(reading, path, registry, sha256, spots),
        yaw_period_deg=reading.yaw_period_deg,
        yaw_period_default=reading.yaw_period_default,
        rest_at_edges=rest_at_edges(entry.rest_pose, reading.joint_travel),
    )


def _cell(
    reading: _Reading,
    path: Path,
    registry: Path,
    sha256: str,
    placed: Mapping[str, Placed | None],
) -> Cell | None:
    """The cell, from a reading with no problem. None should a value be missing all the same,
    which a reading with no problem never has: every gap is a problem."""
    if (
        reading.detect is None
        or reading.arm_deg_s is None
        or reading.gripper_per_s is None
        or reading.sign is None
        or reading.offset_deg is None
        or reading.tool_offset_m is None
        or reading.travel is None
        or reading.workspace is None
        or reading.yaw_period_deg is None
        or set(reading.poses) != set(POSES)
        or (reading.has_bowl and reading.bowl is None)
    ):
        return None
    spots: dict[str, Spot] = {}
    for name, spot in reading.spots.items():
        tip = placed.get(name)
        if spot.joints is None or tip is None or not spot.whole:
            return None
        spots[name] = Spot(
            name=name,
            joints=MappingProxyType({joint: spot.joints[joint] for joint in ARM}),
            x=tip.x,
            y=tip.y,
            z=tip.z,
            object_m=spot.object_m,
            yaw_deg=spot.yaw_deg,
        )
    return Cell(
        robot=reading.robot,
        path=path,
        registry=registry,
        sha256=sha256,
        poses=MappingProxyType(
            {name: MappingProxyType(dict(reading.poses[name])) for name in POSES}
        ),
        spots=MappingProxyType(spots),
        detect=reading.detect,
        bowl=reading.bowl,
        arm_deg_s=reading.arm_deg_s,
        gripper_per_s=reading.gripper_per_s,
        sign=reading.sign,
        offset_deg=reading.offset_deg,
        tool_offset_m=reading.tool_offset_m,
        travel=MappingProxyType(dict(reading.travel)),
        workspace=MappingProxyType(dict(reading.workspace)),
        marks=MappingProxyType(dict(reading.marks)),
        yaw_period_deg=reading.yaw_period_deg,
    )


def load_cell(robot: str, *, registry_dir: str | Path | None = None) -> Cell:
    """`robot`'s cell, every field checked, or a `CellError` that names the file and the field of
    the first problem and says how many more there are. No cell, no program: whatever runs a
    program on an arm, or plays it in a dry run, loads that arm's cell here first."""
    report = inspect_cell(robot, registry_dir=registry_dir)
    if report.cell is None:
        raise CellError(report.path, report.problems, robot=robot)
    return report.cell
