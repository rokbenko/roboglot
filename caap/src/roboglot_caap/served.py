"""Programs on the policy server: what `roboglot policy serve --policy program:PATH --robot NAME`
serves. `roboglot_lerobot.policy.server` imports this module only when PATH names programs, so a
server of anything else never loads roboglot-caap.

PATH is one program, a `.py` file, or a folder of them, at most `MAX_PROGRAMS`, each named by its
file's stem (`NAME_RULE`). All of what follows happens at the start, before the server listens,
and anything that stops it is a `NotServed` that says what to do:

- **The sandbox runs programs here**, or nothing is read: where its child cannot cap itself
  (`sandbox_refusal`, Linux and macOS for now), the refusal is the host's own words.
- **Read once, named by hash.** Each file is read once and its text kept, and never read again,
  so a file changed after the start is not what runs. Its sha256 by CaaP's rule
  (`roboglot_caap.passes.program_sha256`) is said at the start and in what the server says it
  loaded (`loaded_line`), with the cell it passed on, which the arm's record keeps and its
  client holds every reset to: a server started again with other code, or on another cell, is
  refused until the arm connects again.
- **No cell, no program.** The arm's cell is read once too (`load_cell`), and gives the skills and
  the planner everything they take (`skills_inputs`), fresh for each program.
- **No pass, no program.** Each program needs a pass of `roboglot caap check` of its own text on
  this cell as it is, from the arm's rest pose as the registry records it (`held_rest`), where a
  run starts it, by the roboglot-caap on disk, read first and held to the source the server's
  process loaded (`held_version`), over the code under the arm installed, roboglot-lerobot and
  LeRobot's version, read next and held to the roboglot-lerobot that process loaded too
  (`held_arm`), all of which the start says. The refusal names every file without one, and the
  command that gives one (`passed_segments`). A program runs with the arm's time of the segment
  its pass was checked against, which the start says too, since the server never learns the
  arm's task file.
- **What the joints cannot say**, where the cube is and whether the jaws hold it, comes from the
  cell, as it did in the check (`CellSenses`), one for each program's runner, through one seam
  (`arm_senses`). The module that answers it is loaded with the cell's, at the start, as is all
  else a program plays with in this process, roboglot-lerobot's modules among it, so none of it
  is loaded from disk later.

Then, at every segment's reset, the server reads roboglot-caap's source, the cell's file and the
arm's rest pose in the registry again, and refuses the segment where any has changed since its
start (`ServedPrograms.reset`): a pass names the code, the cell and the rest pose a program was
checked with, and only a server started again on what is on disk now may serve under its passes.
The sandbox's child, which starts from disk at every episode, says the source it runs too, and
runs no program on any other (`roboglot_caap.runner.policy_host`). The code under the arm is read
at the start alone: this process loads no module of roboglot-lerobot after it, nor LeRobot at
all, and the child imports neither. The arm's own process loads both from its own install, which
no server sees (`roboglot_caap.passes`).

`ServedPrograms` is the policy the server asks. The instruction a segment is reset with names the
program it runs (`manipulate(instruction=pick_up)` runs `pick_up.py`), one `ProgramRunner` each,
and an instruction that names none ends the segment with the names there are. Once an episode is
over its ending is said in a line (`episode_line`): `manipulate` is ok on its time whether the
program finished or the segment ended under it, and only the runner's record says which.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from roboglot_caap.cell import (
    Cell,
    CellError,
    CellSenses,
    load_cell,
    pose_said,
    registered_rest_pose,
    skills_inputs,
)
from roboglot_caap.passes import (
    ArmCode,
    arm_code,
    arm_loaded,
    caap_version,
    latest_pass,
    passes_path,
    program_sha256,
)
from roboglot_caap.passes import loaded as source_loaded
from roboglot_caap.runner.policy_host import sandbox_refusal
from roboglot_caap.runner.program import EpisodeRecord, ProgramRunner
from roboglot_caap.runner.sandbox import MAX_SOURCE_CHARS, check_ast
from roboglot_caap.so101.senses import Senses
from roboglot_lerobot.policy.protocol import MAX_LOADED, MAX_TEXT_CHARS
from roboglot_lerobot.policy.runner import Chunk, Features, Observation

MAX_PROGRAMS = MAX_LOADED
"""The most programs one server serves: each is a line of what it says it loaded, and the wire
carries at most `MAX_LOADED` of those."""
SUFFIX = ".py"
MAX_NAME_CHARS = 64
"""The longest name a program may have: a line of what the server loaded says it, with the arm's
name and two sha256s cut to `HASH_CHARS`, inside the wire's `MAX_TEXT_CHARS`."""
HASH_CHARS = 16
"""How many hex digits of a sha256, 64 bits, a line of what the server loaded keeps of the
program's and of its cell's. Both whole, with a program's longest name and an arm's, would not
fit the wire's `MAX_TEXT_CHARS`, and the start says both whole."""
NAME = re.compile(rf"[A-Za-z_][A-Za-z0-9_]{{0,{MAX_NAME_CHARS - 1}}}\Z")
NAME_RULE = (
    f"a letter or _ first, then letters, digits and _, all ASCII and {MAX_NAME_CHARS} at most, "
    "since an instruction names the program by it"
)
DEVICE = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])\Z", re.IGNORECASE)
"""Names Windows keeps for a device whatever follows them, so that `con.py` would read the
console, and wait on it, rather than a file. Refused on every system, so a folder of programs
serves the same everywhere."""
MAX_FILE_BYTES = 4 * MAX_SOURCE_CHARS + 3
"""The most bytes a program can take: `MAX_SOURCE_CHARS` characters, four bytes each at most in
UTF-8, and a byte-order mark. A longer file is no program the sandbox would run, and is not read
past this."""
SHOWN_ERRORS = 3
"""How many of the sandbox's problems with a program a refusal quotes."""
CUT_SHORT = re.compile(r"\.\.\. and (\d+) more problems")
"""How the sandbox's check ends a list it cut short (`sandbox.MAX_ERRORS`), with how many more
problems it found, so a refusal counts them, and not that line as one."""
LABEL_CHARS = MAX_TEXT_CHARS // 2
"""The longest a PATH's last part may be: it names what the server serves, after `program:`, on
the wire and in the arm's record."""


class NotServed(ValueError):
    """Why a server of programs does not start, in one sentence that says what to do."""


# ── the files ───────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Program:
    """One program as it was read at the start. `name` is its file's stem, which an instruction
    names it by, and `path` the file as PATH gave it. `source` is its text with a byte-order mark
    dropped and every line ending made LF, which is what runs, and `sha256` CaaP's hash of it
    (`program_sha256`), which its pass is kept under, and which the runner's record says too."""

    name: str
    path: Path
    source: str
    sha256: str

    @property
    def file(self) -> str:
        return self.path.name


def loaded_line(program: Program, cell: Cell) -> str:
    """How the server says it loaded `program`, a line of `loaded` on the wire: the file and its
    sha256, and the cell it passed the check on, the arm's name and the cell's sha256. The
    arm's record keeps it, and the arm's client holds every reset to it, so a server started
    again with other code, on a cell measured again or for another arm, is refused until the arm
    connects again. Each sha256 is cut to `HASH_CHARS`, so the line fits the wire's
    `MAX_TEXT_CHARS` with the longest names, and the start says both whole."""
    return (
        f"{program.file} sha256:{program.sha256[:HASH_CHARS]}, passed on {cell.robot}'s cell "
        f"sha256:{cell.sha256[:HASH_CHARS]}"
    )


def _shown(path: Path) -> str:
    """`path` as a command line takes it, quoted where it has a space."""
    text = str(path)
    return f'"{text}"' if any(c.isspace() for c in text) else text


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _named(path: Path) -> str:
    """The program's name, its file's stem, or a `NotServed` that says the rule it breaks."""
    name = path.stem
    if not NAME.match(name):
        raise NotServed(
            f"{path} has no name a program can have: a program's name is its file's, {NAME_RULE}"
        )
    if DEVICE.match(name):
        raise NotServed(f"{path} is named for a device Windows keeps: give the program another")
    return name


def _read(path: Path) -> Program:
    """`path` read once, as a program, or a `NotServed` naming the file and what is wrong."""
    name = _named(path)
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise NotServed(f"{path} is not a file: a program is a {SUFFIX} file")
        with open(path, "rb") as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
    except OSError as e:
        raise NotServed(f"{path} could not be read: {e.strerror or e}") from None
    if len(raw) > MAX_FILE_BYTES:
        raise NotServed(
            f"{path} is longer than any program the sandbox runs, {MAX_SOURCE_CHARS} characters"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise NotServed(f"{path} is not UTF-8 text (byte {e.start} is not)") from None
    source = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return Program(name=name, path=path, source=source, sha256=program_sha256(raw))


def _given(where: str | Path) -> Path:
    """PATH as a path, a `~` at its start taken for the home folder, as the registry's and the
    token file's are, since no shell expands one after `program:`. `os.path.expanduser` leaves a
    `~` it cannot expand as it is, where `Path.expanduser` would raise."""
    return Path(os.path.expanduser(str(where)))


def _probed(test: Callable[[], bool], path: Path) -> bool:
    """`test` of `path`, its `is_dir` or its `exists`, which say no for a path that is not there
    and raise for one they cannot look at, such as one whose reading is denied: that is a
    `NotServed` naming the path, rather than a traceback."""
    try:
        return test()
    except OSError as e:
        raise NotServed(f"{path} could not be read: {e.strerror or e}") from None


def read_programs(where: str | Path) -> tuple[Program, ...]:
    """The programs PATH names, each read once, in the order of their names: one `.py` file, or
    every `.py` file in a folder, its hidden ones and its folders left out, at most
    `MAX_PROGRAMS`. A file in it with no name a program can have is refused, not left out, since
    a program its person meant to serve would otherwise be missing without a word."""
    if not str(where).strip():
        raise NotServed(f"--policy program:PATH names no PATH: give a {SUFFIX} file or a folder")
    given = _given(where)
    if _probed(given.is_dir, given):
        try:
            files = sorted(
                (p for p in given.iterdir() if p.suffix == SUFFIX and not p.name.startswith(".")),
                key=lambda p: p.name,
            )
        except OSError as e:
            raise NotServed(f"{given} could not be listed: {e.strerror or e}") from None
        files = [p for p in files if not _probed(p.is_dir, p)]
        if not files:
            raise NotServed(f"{given} holds no program: a program is a {SUFFIX} file")
        if len(files) > MAX_PROGRAMS:
            raise NotServed(
                f"{given} holds {len(files)} programs, and a server serves at most "
                f"{MAX_PROGRAMS}, the most it can say it loaded: put the ones a task runs in a "
                "folder of their own"
            )
    elif given.suffix != SUFFIX:
        if not _probed(given.exists, given):
            raise NotServed(f"there is no {given}: give a {SUFFIX} file, or a folder of them")
        raise NotServed(f"{given} is no program: a program is a {SUFFIX} file")
    else:
        # its name before the file itself, so a name Windows keeps for a device is never opened
        _named(given)
        if not _probed(given.exists, given):
            raise NotServed(f"there is no {given}: give a {SUFFIX} file, or a folder of them")
        files = [given]
    return tuple(_read(path) for path in files)


def served_label(where: str | Path) -> str:
    """What the server says it serves after `program:`: PATH's last part, the folder's or the
    file's name, which the arm's record keeps. The wire carries printable ASCII alone
    (`TEXT_PATTERN`), held here to the whole name, where that pattern's `$` would let a newline
    at its end by."""
    path = _given(where)
    label = path.name or path.resolve().name
    if not (label and len(label) <= LABEL_CHARS and label.isascii() and label.isprintable()):
        raise NotServed(
            f"{str(where)[:60]!r} ends in a name the wire cannot say, which names what is served "
            f"in the arm's record: give it a name in printable ASCII, {LABEL_CHARS} characters "
            "at most"
        )
    return label


def _sandbox_check(programs: Sequence[Program]) -> None:
    """The sandbox's check of each program's text, before any cell or pass is read: a program
    that fails it has no pass either, and its problems say more than the missing pass would."""
    for program in programs:
        errors = check_ast(program.source, mode="policy")
        if not errors:
            continue
        left_out = 0
        if (cut := CUT_SHORT.fullmatch(errors[-1])) is not None:
            errors, left_out = errors[:-1], int(cut.group(1))
        shown = "; ".join(errors[:SHOWN_ERRORS])
        more = max(0, len(errors) - SHOWN_ERRORS) + left_out
        raise NotServed(
            f"{program.path} fails the sandbox's check: {shown}"
            + (f"; and {more} more" if more > 0 else "")
        )


# ── the passes ──────────────────────────────────────────────────────────────────────────


def passed_segments(
    programs: Sequence[Program],
    cell: Cell,
    registry_dir: str | Path | None = None,
    *,
    rest_pose: Mapping[str, float] | None,
    version: str | None = None,
    arm: ArmCode | None = None,
) -> dict[str, float]:
    """Each program's segment, by name: the seconds of the segment its latest pass on `cell` was
    checked against, which is the arm's time the program runs with. The server never learns the
    task file the arm runs, since a segment's reset carries only its instruction, so a segment
    shorter than that ends the program under it, and the start says each one for a person to
    see. A program with no pass of its own text on this cell as it is now, from `rest_pose`, the
    arm's rest pose as the registry records it (`held_rest`), by the roboglot-caap `version`
    (`held_version` unless given) over the code under the arm `arm` (`held_arm` unless given),
    stops the server, and the refusal names every file without one, the rest pose and the code
    it is held to, and the command that gives it one, `--registry-dir` with it where the arm is
    in another registry. A record of passes that cannot be read stops it too."""
    held = version or held_version()
    under = arm or held_arm()
    try:
        segments = {
            program.name: _segment_of(program, cell, rest_pose, held, under) for program in programs
        }
    except OSError as e:
        raise NotServed(
            f"the record of passes, {passes_path(cell.registry)}, could not be read: "
            f"{e.strerror or e}"
        ) from None
    missing = [program for program in programs if segments[program.name] is None]
    if missing:
        where = "" if registry_dir is None else f" --registry-dir {_shown(Path(registry_dir))}"
        commands = "; ".join(
            f"roboglot caap check {_shown(p.path)} --robot {cell.robot}{where} --task TASK"
            for p in missing
        )
        files = _listed([p.file for p in missing])
        raise NotServed(
            f"{files} {'has' if len(missing) == 1 else 'have'} not passed roboglot caap check on "
            f"{cell.robot}'s cell as it is now, {from_rest(cell.robot, rest_pose)}, by "
            f"{held_to(held, under)}, and a program reaches the arm only once it has: run "
            f"{commands}, TASK being the task file it will run under"
        )
    return {name: seconds for name, seconds in segments.items() if seconds is not None}


def from_rest(robot: str, rest_pose: Mapping[str, float] | None) -> str:
    """The rest pose every pass is held to, as a refusal names it: `robot`'s as the registry
    records it now, each joint's angle, or none, where it records none."""
    if rest_pose is None:
        return f"with no rest pose recorded for {robot}"
    return f"from {robot}'s rest pose as the registry records it now ({pose_said(rest_pose)})"


def held_to(version: str, arm: ArmCode) -> str:
    """The code every pass is held to, as a refusal names it: the roboglot-caap `version` and the
    code under the arm `arm`, LeRobot's absence included, since a pass checked without it is no
    pass where it is installed."""
    lerobot = "no lerobot installed" if arm.lerobot is None else f"lerobot {arm.lerobot}"
    return f"roboglot-caap {version} with roboglot-lerobot {arm.roboglot_lerobot} and {lerobot}"


def held_version() -> str:
    """The roboglot-caap every pass is held to, read from disk at the start (`caap_version`), or
    a `NotServed` where its source cannot be read, or is not the source this process loaded
    (`roboglot_caap.passes.loaded`): code changed on disk while the server started may be part
    loaded and part not, and no pass names that."""
    try:
        version = caap_version()
    except (OSError, ValueError) as e:
        raise NotServed(
            f"roboglot-caap's own source could not be read, so no pass can name it: {e}"
        ) from None
    if not source_loaded(version):
        raise NotServed(
            f"roboglot-caap changed on disk while the server started, and is {version} now: "
            "start the server again"
        )
    return version


def held_arm() -> ArmCode:
    """The code under the arm every pass is held to, roboglot-lerobot and LeRobot's version, read
    once at the start (`roboglot_caap.passes.arm_code`), or a `NotServed` where it cannot be
    read, or where roboglot-lerobot's source is not the source this process loaded
    (`roboglot_caap.passes.arm_loaded`): the package is loaded before the start reads it, and no
    pass names code changed on disk in between. Once is enough for this process: every module of
    roboglot-lerobot a program plays with in it is loaded by then and none is loaded again, and
    it never imports LeRobot, so a segment's reset reads neither again."""
    try:
        arm = arm_code()
    except (OSError, ValueError) as e:
        raise NotServed(
            f"the code under the arm could not be read, so no pass can name it: {e}"
        ) from None
    if not arm_loaded(arm):
        raise NotServed(
            f"roboglot-lerobot changed on disk while the server started, and is "
            f"{arm.roboglot_lerobot} now: start the server again"
        )
    return arm


def held_rest(cell: Cell) -> dict[str, float] | None:
    """The arm's rest pose every pass is held to, as the registry records it for the robot of
    `cell` at the start (`registered_rest_pose`), or None where it records none, or a
    `NotServed` where the registry cannot say it. A run starts a program there, and the check
    played it from there too (`roboglot_caap.check`), so a pass from another pose, or from none,
    is no pass for this arm. Every segment's reset reads it again (`ServedPrograms.changed`)."""
    try:
        return registered_rest_pose(cell.robot, cell.registry)
    except (CellError, OSError) as e:
        raise NotServed(
            f"{cell.robot}'s rest pose could not be read from the registry, so no pass can be "
            f"held to it: {_why(e)}"
        ) from None


def _why(e: Exception) -> str:
    """Why the registry could not be read, in the registry's words, or the system's, or by the
    error's name where neither has words: a file that is not UTF-8 text, or an entry that is no
    object, which the registry reads without a word of its own."""
    if isinstance(e, CellError):
        return str(e)
    if isinstance(e, OSError):
        return str(e.strerror or e)
    return type(e).__name__


def _segment_of(
    program: Program,
    cell: Cell,
    rest_pose: Mapping[str, float] | None,
    version: str,
    arm: ArmCode,
) -> float | None:
    """The segment the latest pass of `program` on `cell` as it is, from `rest_pose`, by the
    roboglot-caap `version` over the code under the arm `arm`, was checked against
    (`latest_pass`), or None where it has none: the one question this module asks of the record
    of passes."""
    found = latest_pass(program.sha256, cell, rest_pose=rest_pose, version=version, arm=arm)
    return None if found is None else found.segment_s


def checked_against(cell: Cell, seconds: float) -> str:
    """The cell a program passed `roboglot caap check` on and the segment it was checked against,
    as the start says them."""
    return f"passed roboglot caap check on {cell.robot}'s cell against a segment of {seconds:g} s"


# ── the arm's senses ────────────────────────────────────────────────────────────────────


def arm_senses(cell: Cell) -> Senses:
    """The arm's `Senses` for `cell`, the ones the check played the program with (`CellSenses`):
    with no camera, the cube is the cell's detection spot when the arm is at its LOOK pose,
    whether the jaws hold it is the arm's own rule on the gripper's readings, and the skills
    answer whether it is in the bowl from the grip history. The server asks this once for each
    program's runner, which keeps what it is given for every episode, and this is the one seam
    it takes them through."""
    return CellSenses(cell)


# ── what the server asks ────────────────────────────────────────────────────────────────


def episode_line(program: Program, record: EpisodeRecord) -> str:
    """What the server says once an episode of `program` is over: whether the program finished,
    which only its own `done` is, or how it was ended, and its time on the arm."""
    said = "finished" if record.ending == "done" else "did not finish"
    return (
        f"{program.file} {said} ({record.ending}) after {record.arm_s:.1f} s of the arm's time: "
        f"{record.reason}"
    )


class ServedPrograms:
    """The policy a server of programs serves, a `PolicyRunner`
    (`roboglot_lerobot.policy.runner`): one `ProgramRunner` a program, and a segment runs the
    program its instruction names, the instruction stripped and matched whole. A segment of
    another program, or one that names none, stops the program that ran before without waiting
    for it. `label` is what the server says it serves after `program:`, `loaded` a line a
    program (`loaded_line`), and `start_rows` what the server says at its start: the cell, the
    rest pose, the roboglot-caap, roboglot-lerobot and LeRobot every pass is held to, and each
    program's sha256, the cell it passed on and the segment its pass was checked against.
    `version` and `cell` are that roboglot-caap and that cell as the server read them at its
    start, and `rest_pose` the arm's rest pose the registry recorded then, None for none: every
    segment's reset reads the three again, and is refused where any has changed (`changed`). The
    code is read again only where `version` is given, and the cell and the rest pose only where
    `cell` is, the rest pose from the registry the cell is under. The code under the arm never is
    (`held_arm`)."""

    def __init__(
        self,
        label: str,
        programs: Sequence[Program],
        runners: Mapping[str, ProgramRunner],
        start_rows: Sequence[tuple[str, str]] = (),
        loaded: Sequence[str] = (),
        *,
        version: str | None = None,
        cell: Cell | None = None,
        rest_pose: Mapping[str, float] | None = None,
    ) -> None:
        if not programs or {p.name for p in programs} != set(runners):
            raise ValueError("every program needs a runner, and every runner a program")
        if loaded and len(loaded) != len(programs):
            raise ValueError("what the server loaded is a line a program")
        self.label = label
        self.programs = tuple(programs)
        self.runners = dict(runners)
        self.start_rows = tuple(start_rows)
        self.version = version
        self.cell = cell
        self.rest_pose = None if rest_pose is None else dict(rest_pose)
        self._loaded = tuple(loaded)
        self._current: ProgramRunner | None = None

    @property
    def loaded(self) -> list[str]:
        return list(self._loaded)

    def changed(self) -> str | None:
        """Why no segment may start, read from disk now: roboglot-caap's source is not the one
        every pass was held to at the start (`caap_version`), the arm's cell is gone or is not
        the file the start read, or the arm's rest pose in the registry is not the one the start
        read (`registered_rest_pose`). None where all three are as they were. A program checked
        on one cell, from one rest pose, by one roboglot-caap, is not served on another, nor on
        code part loaded before a change and part after, so the refusal says to check the
        programs again and start the server again."""
        if self.version is not None:
            try:
                now: str | None = caap_version()
            except (OSError, ValueError):
                now = None
            if now != self.version:
                return (
                    "roboglot-caap changed on disk since the server started: check the programs "
                    "again and start the server again"
                )
        if self.cell is not None:
            try:
                raw = self.cell.path.read_bytes()
            except FileNotFoundError:
                return (
                    "the arm's cell is gone since the server started: write it again, check the "
                    "programs on it and start the server again"
                )
            except OSError as e:
                return (
                    f"the arm's cell could not be read ({e.strerror or e}): check the programs on "
                    "it again and start the server again"
                )
            if hashlib.sha256(raw).hexdigest() != self.cell.sha256:
                return (
                    "the arm's cell changed since the server started: check the programs on it "
                    "again and start the server again"
                )
            try:
                rest = registered_rest_pose(self.cell.robot, self.cell.registry)
            except Exception as e:  # whatever stops the read refuses the segment, in words
                return (
                    f"the arm's rest pose could not be read from the registry ({_why(e)}): check "
                    "the programs again and start the server again"
                )
            if rest != self.rest_pose:
                return (
                    "the arm's rest pose changed in the registry since the server started: check "
                    "the programs from it again and start the server again"
                )
        return None

    def reset(self, instruction: str) -> None:
        name = str(instruction).strip()
        runner = self.runners.get(name)
        changed = self.changed()
        current, self._current = self._current, None
        if current is not None and (changed is not None or current is not runner):
            if changed is not None:
                why = changed
            elif runner is not None:
                why = f"a segment of {name}{SUFFIX} started"
            else:
                why = "a segment started for an instruction that names no program"
            current.close(why)
        if changed is not None:
            raise ValueError(changed)
        if runner is None:
            names = _listed([program.name for program in self.programs])
            here = (
                f"the program here is {names}"
                if len(self.programs) == 1
                else f"the programs here are {names}"
            )
            raise ValueError(
                f"{here}, and a segment runs the one its instruction names, which "
                f"{name[:40]!r} does not"
            )
        runner.reset(name)
        self._current = runner

    def features(self) -> Features:
        return next(iter(self.runners.values())).features()

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        runner = self._current
        if runner is None:
            raise RuntimeError("no program runs: the segment's reset named none")
        return runner.next_chunk(observation, sent)

    def latency_s(self) -> float:
        return 0.0

    def close(self) -> None:
        self._current = None
        for runner in self.runners.values():
            runner.close()


def serve_programs(
    where: str | Path,
    robot: str,
    *,
    registry_dir: str | Path | None = None,
    say: Callable[[str], None] | None = None,
    senses: Callable[[Cell], Senses] | None = None,
) -> ServedPrograms:
    """The programs `where` names, built to be served on `robot`, or a `NotServed` (the module's
    docstring, in its order). `registry_dir` is the registry the arm is in, `say` is handed each
    episode's line once it is over, and `senses` builds the arm's `Senses` from its cell, once for
    each program's runner, `arm_senses` unless a caller gives its own.

    The roboglot-caap every pass is held to is read first (`held_version`), and held for every
    program: a source edited after that, while the server starts, moves no pass in or out, and
    one edited while it serves refuses the next segment (`ServedPrograms.changed`). The code under
    the arm is read next, once (`held_arm`), and held for every program too, and the arm's rest
    pose once its cell is read (`held_rest`), which every segment's reset reads again."""
    if (refusal := sandbox_refusal()) is not None:
        raise NotServed(refusal)
    version = held_version()
    arm = held_arm()
    label = served_label(where)
    programs = read_programs(where)
    _sandbox_check(programs)
    try:
        cell = load_cell(robot, registry_dir=registry_dir)
    except CellError as e:
        raise NotServed(f"a program runs on its arm's cell, and {e}") from None
    rest = held_rest(cell)
    segments = passed_segments(
        programs, cell, registry_dir, rest_pose=rest, version=version, arm=arm
    )
    sensed = senses or arm_senses
    rows = [
        ("cell", f"{cell.robot}'s, {cell.path}, sha256:{cell.sha256}"),
        ("rest pose", "none recorded" if rest is None else pose_said(rest)),
        ("roboglot-caap", version),
        ("roboglot-lerobot", arm.roboglot_lerobot),
        ("lerobot", "not installed" if arm.lerobot is None else arm.lerobot),
    ]
    runners: dict[str, ProgramRunner] = {}
    for program in programs:
        segment_s = segments[program.name]
        try:
            runners[program.name] = ProgramRunner(
                program.source,
                senses=sensed(cell),
                name=program.name,
                on_end=_teller(program, say),
                **skills_inputs(cell, budget_s=segment_s).kwargs(),
            )
        except NotServed:
            _close(runners)
            raise
        except (TypeError, ValueError) as e:
            _close(runners)
            raise NotServed(f"{program.path} cannot be run: {e}") from None
        said = checked_against(cell, segment_s)
        rows.append(("program", f"{program.file} sha256:{program.sha256}, {said}"))
    lines = [loaded_line(program, cell) for program in programs]
    return ServedPrograms(
        label, programs, runners, rows, lines, version=version, cell=cell, rest_pose=rest
    )


def _close(runners: Mapping[str, ProgramRunner]) -> None:
    for built in runners.values():
        built.close()


def _teller(
    program: Program, say: Callable[[str], None] | None
) -> Callable[[EpisodeRecord], None] | None:
    """What a runner of `program` hands each episode's record to, to be said, or None."""
    if say is None:
        return None
    tell = say

    def told(record: EpisodeRecord) -> None:
        tell(episode_line(program, record))

    return told


__all__ = [
    "HASH_CHARS",
    "MAX_PROGRAMS",
    "NAME_RULE",
    "NotServed",
    "Program",
    "ServedPrograms",
    "arm_senses",
    "checked_against",
    "episode_line",
    "from_rest",
    "held_arm",
    "held_rest",
    "held_to",
    "held_version",
    "loaded_line",
    "passed_segments",
    "read_programs",
    "serve_programs",
    "served_label",
]
