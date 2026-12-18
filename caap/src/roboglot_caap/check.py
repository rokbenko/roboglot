"""The check of a program on an arm's cell, before the arm: what `roboglot caap check` runs.

A program is checked the way it is to run on the arm, but over a simulated arm and table:

- the program runner (`roboglot_caap.runner.program.ProgramRunner`) at its own rate, in the
  sandbox's host, with the skills on the cell's planner, configuration and poses
  (`roboglot_caap.cell.skills_inputs`) and the senses of an arm with no camera
  (`roboglot_caap.cell.CellSenses`), so that nothing on the program's way to the arm comes from
  CaaP's simulator;
- Roboglot's real backend for the arm, under Roboglot's default step cap (`MAX_STEP_DEG`), as
  the arm will be driven, for one `manipulate` segment of the task's length;
- the dry run's world (`roboglot_caap.so101.dryrun`) built from the cell: the arm's joint map and
  tool offset, a servo stopped at the cell's travel and no faster than the cell's speeds, a cube
  of each spot's side on every spot but the bowl's, the detection spot's first, held by the dry
  run's attach rule, and the bowl on its spot with the cell's sizes. No camera, and no judge: the
  world says where everything ended, and only the program's own ending decides.

Each program plays twice, each play an episode of its own, on a world, a runner and a host of its
own, for the same segment (`Play`): from the cell's home pose, and from the arm's rest pose as the
registry records it (`roboglot_caap.cell.registered_rest_pose`), where a run on the arm starts it.
The rest pose is played as it is recorded, and never clipped into the travel: a joint it puts
outside its travel starts there, and Roboglot leaves a joint that reads outside its travel out of
every goal a program sends, as it does on the arm, so the program cannot move it: that play stalls
on the first move that needs it, or does not start at all where the joint reads more than
`roboglot_lerobot.real.OUT_OF_RANGE_DEG` outside. The gripper starts where the pose records it,
bounded into 0 to 100 as LeRobot bounds every gripper reading, or closed (`GRIPPER_CLOSED`) where
it records none, as `roboglot robot release` leaves it. A pose that leaves out a body joint, which
only a hand edit can, stops the check before anything plays, since a run leaves that joint wherever
it lies. An arm with no rest pose recorded plays from home alone: a run on it is refused until it
has one.

A program passes when every play returns "done", with no error, inside the segment. A pass is
recorded (`roboglot_caap.passes.record_pass`) under the program's sha256, the cell's, the rest
pose it played from, the segment, the roboglot-caap that played it and the code under the arm,
and nothing else is: a program that fails either play, raises, runs out of its segment, or that
the sandbox turns away or will not run on this system, leaves no line. The roboglot-caap is read
from disk before the program plays and again after its last play (`caap_version`), and the program
passes only where the two agree and name the source this process loaded
(`roboglot_caap.passes.loaded`), which the sandbox's child says it runs too. Code that changed on
disk while the program played, in this process or in the child, which starts from disk, leaves no
pass, and the result says so. The code under the arm, roboglot-lerobot and LeRobot's version
(`roboglot_caap.passes.arm_code`), and the rest pose are read once, before the program plays, and
roboglot-lerobot is held to the source this process loaded, as roboglot-caap is
(`roboglot_caap.passes.arm_loaded`): this process has loaded every module of roboglot-lerobot the
plays use by then, nothing loads one again, the child imports none, and the check never imports
LeRobot.

The world stands the table at z = 0 under every cube and the bowl, where the cell's spots give
the table's own height by the chain. A spot whose table stands far from 0 is named in the
result's notes, since there the check's cube, or its bowl, is not where the arm's is.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from roboglot.glotfile.schema import SEGMENT_MAX_S
from roboglot_caap.cell.read import (
    Cell,
    CellError,
    registered_rest_pose,
    rest_at_edges,
    skills_inputs,
)
from roboglot_caap.cell.senses import CellSenses
from roboglot_caap.hashing import BOM, program_sha256
from roboglot_caap.passes import (
    ArmCode,
    Pass,
    arm_code,
    arm_loaded,
    caap_version,
    loaded,
    record_pass,
)
from roboglot_caap.runner.policy_host import PolicyHost
from roboglot_caap.runner.program import RATE_HZ, EpisodeRecord, Host, ProgramRunner
from roboglot_caap.runner.sandbox import check_ast
from roboglot_caap.so101.dryrun.episode import DryRunRecord, Settings, run_episode
from roboglot_caap.so101.dryrun.follower import Servo
from roboglot_caap.so101.dryrun.world import Bowl, Grasp, Item, Scene, World
from roboglot_caap.so101.types import JOINTS
from roboglot_lerobot.real import MAX_STEP_DEG
from roboglot_lerobot.verbs import GRIPPER_CLOSED, GRIPPER_OPEN

TABLE_OFF_M = Grasp().along_m
"""How far a spot's table may stand from z = 0 before the result's notes name it: the dry run's
attach rule's reach along the jaws' axis, past which a grasp at the spot's height can miss the
check's cube, or one at 0 miss the arm's. The bowl's spot is held to it too: a let-go at its
height is that far off the check's bowl."""

HOME = "home"
"""A play from the cell's home pose (`Play.start`)."""
REST = "rest"
"""A play from the arm's rest pose, as the registry records it (`Play.start`)."""


class CheckError(ValueError):
    """A check that cannot start: no program at the path, a folder with none in it, a file that
    is not UTF-8 text, a task file that cannot be read, a roboglot-caap whose source cannot be
    read or has changed on disk since the process loaded it, code under the arm that cannot be
    read or whose roboglot-lerobot has changed on disk since then, or a registry that cannot say
    the arm's rest pose. Its text says which, for a person."""


@dataclass(frozen=True)
class Play:
    """One play of a program in its check, an episode of its own: from the cell's home pose
    (`start` is `HOME`), or from the arm's rest pose as the registry records it (`REST`).

    `passed` says the play returned "done", with no error, inside its segment. `ending` and
    `reason` are the program runner's (`roboglot_caap.runner.barrier.Ending`), and `error` why
    the play did not pass, None where it did. `moves` is each move its skills made, `refusals`
    each plan the planner refused, `log` the program's log, `arm_s` the arm's time it took, as
    the segment's own clock counts it, `world` where everything ended, and `notes` what the world
    saw happen that no record says, such as a cube let go over the bowl's wall, then each joint
    that started outside its travel and never moved."""

    start: str
    passed: bool
    ending: str
    reason: str
    error: str | None
    returned: str | None
    moves: list[dict[str, Any]] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    arm_s: float = 0.0
    world: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """The play as a pass keeps it, in its summary: the arm's time, how many moves and how
        many refusals, and how it ended."""
        return {
            "arm_s": self.arm_s,
            "moves": len(self.moves),
            "refusals": len(self.refusals),
            "ending": self.ending,
        }

    def to_json(self) -> dict[str, Any]:
        """The play as `roboglot caap check --json` prints it."""
        return {
            "start": self.start,
            "passed": self.passed,
            "ending": self.ending,
            "reason": self.reason,
            "error": self.error,
            "returned": self.returned,
            "arm_s": self.arm_s,
            "moves": [dict(move) for move in self.moves],
            "refusals": list(self.refusals),
            "log": list(self.log),
            "world": self.world,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class CheckResult:
    """How one program's check went.

    `program` is its file, `program_sha256` its hash by the one rule, `robot` and `cell_sha256`
    the cell it was checked on, `segment_s` its time, and `rest_pose` the robot's rest pose as
    the registry recorded it when the check started, None where it recorded none. `home` is the
    play from the cell's home, and `rest` the play from the rest pose (`Play`), each None where
    it did not play: `rest` where there is no rest pose, and both where the sandbox's check
    turned the program away before anything played, which `error` then says. `passed` is the
    verdict: every play passed, and the code did not change while they played. `error` is why
    the program did not pass, None where it did, `recorded` the pass written for it, None where
    none was, and `notes` what a person should know of the cell in this check: its spots that
    stand off the check's table."""

    program: Path
    program_sha256: str
    robot: str
    cell_sha256: str
    segment_s: float
    passed: bool
    error: str | None
    home: Play | None = None
    rest: Play | None = None
    rest_pose: dict[str, float] | None = None
    notes: list[str] = field(default_factory=list)
    recorded: Pass | None = None

    @property
    def plays(self) -> tuple[Play, ...]:
        """The plays, from the cell's home first: none where the sandbox's check turned the
        program away."""
        return tuple(play for play in (self.home, self.rest) if play is not None)

    def to_json(self) -> dict[str, Any]:
        """The result as `roboglot caap check --json` prints it."""
        return {
            "program": str(self.program),
            "program_sha256": self.program_sha256,
            "robot": self.robot,
            "cell_sha256": self.cell_sha256,
            "segment_s": self.segment_s,
            "rest_pose": None if self.rest_pose is None else dict(self.rest_pose),
            "passed": self.passed,
            "error": self.error,
            "home": None if self.home is None else self.home.to_json(),
            "rest": None if self.rest is None else self.rest.to_json(),
            "notes": list(self.notes),
            "recorded": None if self.recorded is None else self.recorded.at,
        }


def programs_in(path: str | Path) -> list[Path]:
    """The programs at `path`: the file itself, or every `.py` file in the folder, by name, each
    checked on its own. A path with nothing there, or a folder with no `.py` file, is a
    `CheckError`."""
    where = Path(path)
    if where.is_file():
        return [where]
    if where.is_dir():
        found = sorted(p for p in where.iterdir() if p.suffix == ".py" and p.is_file())
        if not found:
            raise CheckError(f"{where}: no .py file is in this folder, and each is one program")
        return found
    raise CheckError(f"{where}: no program is here")


def task_segment(task: str | None) -> tuple[float, str]:
    """A program's time on the arm, in seconds, and where it comes from: the `policy.segment_s`
    of the task file `task` (a path, or a bundled task's name), or Roboglot's default segment
    (`DEFAULT_SEGMENT_S`) for None, as for a task file that says none. A task file that cannot
    be read is a `CheckError`."""
    from roboglot.glotfile.parser import GlotParseError, load_glot
    from roboglot.glotfile.schema import DEFAULT_SEGMENT_S

    if task is None:
        return DEFAULT_SEGMENT_S, "Roboglot's default segment"
    try:
        glot = load_glot(task)
    except GlotParseError as e:
        raise CheckError(str(e)) from None
    return float(glot.frontmatter.effective_policy.segment_s), f"policy.segment_s of {task}"


def cell_scene(cell: Cell, start: Sequence[float] | None = None) -> Scene:
    """The check's world on `cell`: the arm at `start`, six values in `JOINTS` order, or at the
    cell's home pose where none is given, a cube of each spot's side on every spot but the
    bowl's, the detection spot's first (the one a detection finds), turned as the spot says, and
    the bowl on its spot with the cell's sizes. No camera and no judge."""
    detect = cell.detection
    others = [spot for name, spot in cell.spots.items() if name != detect.name]
    items = tuple(
        Item(spot.name, float(spot.object_m), (spot.x, spot.y), spot.yaw_deg or 0.0)
        for spot in (detect, *others)
        if spot.object_m is not None
    )
    bowl_spot, bowl = cell.bowl_spot, cell.bowl
    home = tuple(float(cell.poses["home"][joint]) for joint in JOINTS)
    return Scene(
        items=items,
        start=home if start is None else tuple(float(angle) for angle in start),
        bowl=None
        if bowl is None or bowl_spot is None
        else Bowl((bowl_spot.x, bowl_spot.y), bowl.inner_m, bowl.wall_h_m),
        placement=f"the cell of {cell.robot}",
    )


def rest_start(rest_pose: Mapping[str, float]) -> tuple[float, ...]:
    """Where the play from `rest_pose` starts the arm, in `JOINTS` order: each body joint at its
    angle in the pose, as recorded and never clipped into the travel, and the gripper where the
    pose records it, bounded into `GRIPPER_CLOSED`..`GRIPPER_OPEN` as LeRobot bounds every
    gripper reading before Roboglot sees it, or closed, as `roboglot robot release` leaves it,
    where it records none. A joint the pose names that the arm has not is no part of it. The
    pose holds every body joint: `_rest_before` refuses one that does not."""
    start: list[float] = []
    for joint in JOINTS:
        if joint != "gripper":
            start.append(float(rest_pose[joint]))
        elif joint in rest_pose:
            start.append(min(max(float(rest_pose[joint]), GRIPPER_CLOSED), GRIPPER_OPEN))
        else:
            start.append(GRIPPER_CLOSED)
    return tuple(start)


def settings_for(
    cell: Cell, segment_s: float, instruction: str, start: Sequence[float] | None = None
) -> Settings:
    """The dry run's settings for a check on `cell`: the program runner's rate, Roboglot's
    default step cap, the segment as the budget, a servo no faster than the cell's speeds, and
    the arm at `start`, the cell's home unless given (`cell_scene`)."""
    return Settings(
        rate_hz=RATE_HZ,
        speed_scale=1.0,
        max_step_deg=MAX_STEP_DEG,
        budget_s=segment_s,
        servo=Servo(arm_deg_s=cell.arm_deg_s, jaws_pct_s=cell.gripper_per_s),
        scene=cell_scene(cell, start),
        instruction=instruction,
    )


class _Watched:
    """The program's host, keeping the skills it was handed, so the check can say every move they
    made once the episode is over."""

    def __init__(self, host: Host) -> None:
        self.host = host
        self.skills: Any = None

    def run_policy(self, src: str, skills: Any, *, timeout_s: float | None = None) -> Any:
        self.skills = skills
        return self.host.run_policy(src, skills, timeout_s=timeout_s)

    def stop(self) -> None:
        self.host.stop()


def _notes(cell: Cell) -> list[str]:
    """Each of the cell's spots whose table stands more than `TABLE_OFF_M` from z = 0, where the
    check's world stands its cube, or the bowl on the bowl's spot."""
    bowl = cell.bowl_spot
    notes = []
    for spot in cell.spots.values():
        if abs(spot.z) <= TABLE_OFF_M:
            continue
        what = "the bowl" if bowl is not None and spot.name == bowl.name else "its cube"
        notes.append(
            f"the chain puts the table at spot {spot.name} at z = {spot.z:.3f} m, and the "
            f"check's world stands {what} on z = 0: a height from spot() there is off by that "
            "much in the check"
        )
    return notes


def read_program(path: str | Path) -> str:
    """The program at `path` as the text the program runner runs: UTF-8, a byte-order mark
    dropped and every line ending made LF, as its sha256 is taken (`program_sha256`). A file that
    cannot be read, or that is not UTF-8 text, is a `CheckError`."""
    program = Path(path)
    try:
        raw = program.read_bytes()
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise CheckError(f"{program}: not UTF-8 (byte {e.start} is not)") from None
    except OSError as e:
        raise CheckError(f"{program}: cannot be read: {e}") from None
    return text.removeprefix(BOM).replace("\r\n", "\n").replace("\r", "\n")


async def check_program(
    path: str | Path,
    cell: Cell,
    *,
    segment_s: float,
    host: Callable[[], Host] | None = None,
    record: bool = True,
) -> CheckResult:
    """Check the program at `path` on `cell` for one segment of `segment_s` seconds, from the
    cell's home and then from the arm's rest pose (the module's docstring), record a pass where it
    passed every play and `record` is true, and say how it went. `host` makes the program's host for
    each play, the sandbox's own (`PolicyHost`) unless given. A file that is not UTF-8 text is a
    `CheckError` (`read_program`). The roboglot-caap a pass is recorded for is read before the
    program plays (`_version_before`) and again after its last play (`_result`), and the code under
    the arm and the rest pose once, before it plays (`_arm_before`, `_rest_before`)."""
    version = _version_before()
    arm = _arm_before()
    rest_pose = _rest_before(cell)
    program = Path(path)
    source = await asyncio.to_thread(read_program, program)
    sha = program_sha256(source)
    base: dict[str, Any] = {
        "program": program,
        "program_sha256": sha,
        "robot": cell.robot,
        "cell_sha256": cell.sha256,
        "segment_s": float(segment_s),
        "rest_pose": rest_pose,
        "notes": _notes(cell),
    }
    turned = check_ast(source, mode="policy")
    if turned:
        reason = "the program fails the sandbox's check: " + "; ".join(turned)
        return CheckResult(**base, passed=False, error=reason)
    home = await _play(source, program, cell, float(segment_s), host, HOME, None)
    rest = None
    if rest_pose is not None:
        start = rest_start(rest_pose)
        rest = await _play(source, program, cell, float(segment_s), host, REST, start)
    return _result(base, home, rest, cell, record, version, arm)


async def _play(
    source: str,
    program: Path,
    cell: Cell,
    segment_s: float,
    host: Callable[[], Host] | None,
    start: str,
    at: Sequence[float] | None,
) -> Play:
    """One play of `source` on `cell`, from `start` with the arm at `at` (the cell's home for
    None), an episode of its own: a world, a runner, a host and skills of its own, and senses
    that keep nothing from another play."""
    inputs = skills_inputs(cell, budget_s=segment_s)
    senses = CellSenses(cell)
    made: list[_Watched] = []
    runners: list[ProgramRunner] = []

    def watched() -> Host:
        made.append(_Watched((host or PolicyHost)()))
        return made[-1]

    def runner_for(world: World, settings: Settings) -> ProgramRunner:
        runners.append(
            ProgramRunner(
                source,
                senses=senses,
                name=program.name,
                rate_hz=settings.rate_hz,
                budget_s=settings.budget_s,
                host=watched,
                **inputs.kwargs(),
            )
        )
        return runners[-1]

    settings = settings_for(cell, segment_s, f"run {program.name}", at)
    played = await run_episode(
        runner_for,
        settings,
        program=source,
        joint_map=cell.joint_map(),
        tcp_offset_m=cell.tool_offset_m,
        stops=dict(cell.travel),
    )
    episode = runners[-1].episode if runners else None
    skills = made[-1].skills if made else None
    scene = settings.scene
    begun = scene.start if scene is not None else ()
    return _played(start, played, episode, skills, cell, segment_s, begun)


def _version_before() -> str:
    """The roboglot-caap on disk before a program plays (`caap_version`), or a `CheckError` where
    its source cannot be read, or is not the source this process loaded (`loaded`): a pass names
    the code that played, and code changed on disk since the process started may be part loaded
    and part not."""
    try:
        version = caap_version()
    except (OSError, ValueError) as e:
        raise CheckError(
            f"roboglot-caap's own source could not be read, so no pass could name it: {e}"
        ) from None
    if not loaded(version):
        raise CheckError(
            f"roboglot-caap changed on disk since this check started, and is {version} now: run "
            "the check again"
        )
    return version


def _arm_before() -> ArmCode:
    """The code under the arm a pass names, read once, before the program plays (`arm_code`), or
    a `CheckError` where it cannot be read, or where roboglot-lerobot's source is not the source
    this process loaded (`arm_loaded`): the package is loaded before this reads it, so a source
    changed on disk since, even between two programs of a folder, would name code that never
    played. Once is enough: what of it plays is loaded by then, and nothing loads it again (the
    module's docstring)."""
    try:
        arm = arm_code()
    except (OSError, ValueError) as e:
        raise CheckError(
            f"the code under the arm could not be read, so no pass could name it: {e}"
        ) from None
    if not arm_loaded(arm):
        raise CheckError(
            f"roboglot-lerobot changed on disk since this check started, and is "
            f"{arm.roboglot_lerobot} now: run the check again"
        )
    return arm


def _rest_before(cell: Cell) -> dict[str, float] | None:
    """The robot's rest pose as the registry records it, read once, before the program plays
    (`registered_rest_pose`): the play from it starts there, and a pass names it. None where the
    registry records none, and a `CheckError` where it cannot say, as where the robot is no
    longer registered as the SO-101 its cell is for, or its file cannot be read. A pose that
    leaves out a body joint, which only a hand edit can, is a `CheckError` too: a run leaves that
    joint wherever it lies, so no play could start where a run does."""
    try:
        pose = registered_rest_pose(cell.robot, cell.registry)
    except (CellError, OSError) as e:
        why = (e.strerror or e) if isinstance(e, OSError) else e
        raise CheckError(
            f"{cell.robot}'s rest pose could not be read from the registry, so no play could "
            f"start from it: {why}"
        ) from None
    missing = [j for j in JOINTS if j != "gripper" and pose is not None and j not in pose]
    if missing:
        named = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
        raise CheckError(
            f"{cell.robot}'s rest pose records no angle for {named}, and a run leaves a joint its "
            "rest pose has none for wherever it lies, so no play could start where a run does: "
            f"record the rest pose again with roboglot robot rest-pose {cell.robot}"
        )
    return pose


def _changed_while_played(version: str) -> str | None:
    """Why no pass may name `version`, read before the program played, when the roboglot-caap
    on disk after its plays is another, or cannot be read: or None where it is the same."""
    try:
        after = caap_version()
    except (OSError, ValueError) as e:
        return (
            f"roboglot-caap's own source could not be read after the program played ({e}), so "
            "no pass names the code that played: run the check again"
        )
    if after == version:
        return None
    return (
        f"roboglot-caap changed on disk while the program played, from {version} to {after}, "
        "so no pass names the code that played: run the check again"
    )


def _played(
    start: str,
    played: DryRunRecord,
    episode: EpisodeRecord | None,
    skills: Any,
    cell: Cell,
    segment_s: float,
    begun: Sequence[float],
) -> Play:
    """One play as its records say it went: from `start`, the arm at `begun` (`JOINTS` order),
    for a segment of `segment_s` seconds on `cell`."""
    telemetry: dict[str, Any] = {}
    if skills is not None:
        # a record is still a record without the moves
        with contextlib.suppress(Exception):
            telemetry = dict(skills.telemetry())
    # the segment's own clock, from its start to its end, as the arm's segment will count it:
    # the program runner's counts from the program's first request to its last
    arm_s = float(played.ran_s) if episode is not None else 0.0
    env = played.notes.get("env") or {}
    world = {key: env[key] for key in ("items", "gripper", "joints") if key in env}
    seen = (played.notes.get("world") or {}).get("notes") or []
    ending, reason = ("unstarted", "") if episode is None else (episode.ending, episode.reason)
    segment = played.notes.get("segment") or {}
    if segment.get("ended") == "time" and ending in ("running", "stopped"):
        # the segment's clock and the runner's budget count the same seconds, and the segment's
        # ran out first: the runner was closed on a program out of its time
        ending = "time"
        reason = f"the program ran out of its {segment_s:g} s of the arm's time"
    return Play(
        start,
        passed=played.passed,
        ending=ending,
        reason=reason,
        error=None if played.passed else played.error,
        returned=played.notes.get("returned"),
        moves=[dict(move) for move in telemetry.get("moves", [])],
        refusals=list(played.refusals),
        log=[] if episode is None else list(episode.log),
        arm_s=round(arm_s, 3),
        world=world,
        notes=[*(str(note) for note in seen), *_never_moved(cell, begun, world)],
    )


def _never_moved(cell: Cell, begun: Sequence[float], world: Mapping[str, Any]) -> list[str]:
    """Each body joint that started outside its travel in the cell, at `begun` (`JOINTS` order),
    and read where it started at the end: a joint the program could never move, since Roboglot
    leaves a joint that reads outside its travel out of every goal a program sends, as it does on
    the arm."""
    joints = world.get("joints") or {}
    notes = []
    for edge in rest_at_edges(dict(zip(JOINTS, begun, strict=False)), cell.travel):
        if not edge.outside or joints.get(edge.joint) != edge.rest_deg:
            continue
        notes.append(
            f"{edge.joint} started {edge.said()}, and never moved: Roboglot leaves a joint that "
            "reads outside its travel out of every goal a program sends. roboglot caap cell "
            f"show --robot {cell.robot} says what to do"
        )
    return notes


def _result(
    base: Mapping[str, Any],
    home: Play,
    rest: Play | None,
    cell: Cell,
    record: bool,
    version: str,
    arm: ArmCode,
) -> CheckResult:
    """The program's verdict on its plays, and its pass where it passed and `record` is true."""
    plays = (home,) if rest is None else (home, rest)
    failed = next((play for play in plays if not play.passed), None)
    error = None if failed is None else f"{played_from(failed, cell.robot)}: {failed.error}"
    result = CheckResult(**base, passed=failed is None, error=error, home=home, rest=rest)
    if result.passed and (changed := _changed_while_played(version)) is not None:
        result = replace(result, passed=False, error=changed)
    if not (record and result.passed):
        return result
    recorded = record_pass(
        cell,
        program=result.program.name,
        program_sha256=result.program_sha256,
        rest_pose=result.rest_pose,
        segment_s=result.segment_s,
        summary={
            "home": home.summary(),
            "rest": None if rest is None else rest.summary(),
        },
        version=version,
        arm=arm,
    )
    return replace(result, recorded=recorded)


def played_from(play: Play, robot: str) -> str:
    """Where `play` started, as the check's lines say it: from the cell's home, or from `robot`'s
    rest pose."""
    return "from the cell's home" if play.start == HOME else f"from {robot}'s rest pose"


def check_programs(
    paths: Sequence[Path],
    cell: Cell,
    *,
    segment_s: float,
    host: Callable[[], Host] | None = None,
    record: bool = True,
) -> list[CheckResult]:
    """Check each program in `paths` on `cell` in turn, each played from the cell's home and from
    the arm's rest pose, every play an episode of one segment of `segment_s` seconds
    (`check_program`). A segment no task file can give, and a program that is not UTF-8 text
    (`read_program`), are a `CheckError` before anything plays, as the record of passes would
    refuse the segment after."""
    if isinstance(segment_s, bool) or not (
        isinstance(segment_s, int | float)
        and math.isfinite(segment_s)
        and 0 < segment_s <= SEGMENT_MAX_S
    ):
        raise CheckError(
            f"segment_s is {segment_s!r}, and a segment lasts more than 0 s and "
            f"{SEGMENT_MAX_S:g} s at the most"
        )
    for path in paths:
        read_program(path)
    return [
        asyncio.run(check_program(path, cell, segment_s=segment_s, host=host, record=record))
        for path in paths
    ]


__all__ = [
    "HOME",
    "REST",
    "TABLE_OFF_M",
    "CheckError",
    "CheckResult",
    "Play",
    "cell_scene",
    "check_program",
    "check_programs",
    "played_from",
    "programs_in",
    "read_program",
    "rest_start",
    "settings_for",
    "task_segment",
]
