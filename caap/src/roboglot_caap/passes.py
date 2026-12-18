"""The record of programs that passed a dry run on an arm's cell, which decides whether a program
may reach that arm.

One JSON line per pass in `<registry dir>/caap/passes.jsonl`, appended and never rewritten: the
program's sha256 and its name, the cell's sha256 and its robot, the robot's rest pose the program
played from, the segment the program was checked against, the roboglot-caap that played it, the
code under the arm, when, and the summary of each play. A pass holds for the program, the cell,
the rest pose, the roboglot-caap and the code under the arm together and for no other: a program
whose text changed, a cell measured again, a rest pose recorded again, another roboglot-caap,
whose skills and planner may move the arm differently, or other code under the arm, is a program
that has to pass again (`latest_pass`). Only `roboglot caap check` writes here, and only after a
pass.

The rest pose is the one the registry records for the robot, as the check read it and played
from it, or None where it records none. A run on the arm starts there, so a program that passed
from the cell's home alone may still stall from it, and a pass names the pose it played from: the
server holds it to the registry's own (`roboglot_caap.served`). A line written before a pass named
its rest pose vouches for nothing (`passes`).

The roboglot-caap that played a pass is its version and a digest of its own Python source
(`caap_version`), since every build of a checkout says the same version: a pass made by
yesterday's code is no pass once the code has changed, and a wheel built from the same files
keeps it. The digest is read from disk at every call, since a program plays with code loaded from
disk, the sandbox's child at every episode. So the check reads it before a program plays and
again after, and records a pass only where the two agree and name the source its process loaded
(`loaded`), and the server reads it at its start and again at every segment's reset, and refuses
the segment where it has changed. A program's sha256 is taken by the one rule
(`roboglot_caap.hashing`), as the program runner and the dry run take it: its text, so a
byte-order mark or another line ending leaves it as it was.

The code under the arm (`ArmCode`) is the arm's package, roboglot-lerobot, its version and a
digest of its own source taken by the same rule (`roboglot_lerobot.source`), and LeRobot's
version, or None where it is not installed. roboglot-lerobot holds the step cap, the loop's rules
for a stall, a starved arm and a clipped send, the gripper's settle and the band a grasp is held
in, and LeRobot's `ensure_safe_goal_position` clamps each send on the arm and its bus reads the
joints, so a change in either can turn a pass into a stall or a missed grasp. Both are read at
the check's start and at the server's (`arm_code`), and roboglot-lerobot's source is held to the
source the process loaded, as roboglot-caap's is (`arm_loaded`), since the package is loaded
before either reads it. Every module of roboglot-lerobot a program plays with in either process
is loaded by then and none is loaded again, the sandbox's child imports neither, and neither
process imports LeRobot, which only the arm's own process does, as it connects. That process
loads both from its own install as it starts, which no server sees, so a pass holds it to them
only where it runs from the install the server read.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import roboglot_lerobot.source
from roboglot_caap.cell.read import Cell
from roboglot_caap.hashing import LOADED, package_digest, program_sha256

PASSES = ("caap", "passes.jsonl")
"""Where the record is kept under the registry dir."""

SOURCE_HEX = 12
"""How many hex digits of the source's digest a version keeps, 48 bits: a source that changed
keeps the digest it had by chance about once in 2 ** 48."""

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def caap_version() -> str:
    """The roboglot-caap on disk now, as a pass records it: its version and the first
    `SOURCE_HEX` hex digits of its own source's digest (`roboglot_caap.hashing.package_digest`,
    on every `.py` file of the package), as `0.37.0+src.0123456789ab`. Read afresh at every call,
    and the one read of it there is, for the check and for the server alike (the module's
    docstring), so the two can never disagree about which code ran. A source that cannot be read
    whole, or a version that cannot be read, raises OSError or ValueError."""
    return f"{_own_version('roboglot-caap')}+src.{package_digest()[:SOURCE_HEX]}"


def _own_version(name: str) -> str:
    """The version of `name`, one of the packages a pass names by its version and source, or a
    ValueError where it cannot be read (`_installed`), since it runs this code and so is
    installed."""
    try:
        return _installed(name)
    except importlib.metadata.PackageNotFoundError as e:
        raise ValueError(f"{name}'s own version could not be read: {e}") from None


def _installed(name: str) -> str:
    """The version the installed metadata of the distribution `name` says, or
    PackageNotFoundError where nothing of that name is installed. Metadata that cannot be read,
    or that names no version, which Python 3.12 gives as None, is a ValueError that names `name`:
    a pass names no code by a guess."""
    try:
        found: object = importlib.metadata.version(name)
    except (KeyError, ValueError) as e:
        raise ValueError(
            f"{name}'s installed metadata could not be read: {type(e).__name__}: {e}"
        ) from None
    if not isinstance(found, str) or not found:
        raise ValueError(f"{name}'s installed metadata names no version")
    return found


def loaded(version: str) -> bool:
    """Whether `version` (`caap_version`) names the source this process loaded: the source as it
    stood when the package was first imported, before any part of it loaded
    (`roboglot_caap.hashing.LOADED`). Source that changed on disk after that, some of which the
    process may have loaded since, is not code a pass may name, nor code a server may serve
    under its passes."""
    return LOADED is not None and version.endswith(f"+src.{LOADED[:SOURCE_HEX]}")


@dataclass(frozen=True)
class ArmCode:
    """The code under the arm, as a pass names it beside the roboglot-caap that played the
    program: `roboglot_lerobot`, the arm's package (`roboglot_lerobot_version`), and `lerobot`,
    LeRobot's version, or None where it is not installed (`lerobot_version`)."""

    roboglot_lerobot: str
    lerobot: str | None


def roboglot_lerobot_version() -> str:
    """The roboglot-lerobot on disk now, as a pass records it: its version and the first
    `SOURCE_HEX` hex digits of its own source's digest (`roboglot_lerobot.source.package_digest`,
    on every `.py` file of the package, by roboglot-caap's rule), as `0.37.0+src.0123456789ab`,
    the form `caap_version` gives. A source that cannot be read whole, or a version that cannot
    be read, raises OSError or ValueError."""
    digest = roboglot_lerobot.source.package_digest()
    return f"{_own_version('roboglot-lerobot')}+src.{digest[:SOURCE_HEX]}"


def lerobot_version() -> str | None:
    """LeRobot's version as installed, from its metadata, or None where it is not installed, as
    on most of CI. None is a value of its own, so a pass checked without LeRobot is no pass where
    it is installed, nor the reverse. A LeRobot that would import with no metadata to say its
    version, as a source folder on the path would, is a ValueError and not None, since the arm's
    process would import it. Neither a check nor a server imports LeRobot: the check's arm is the
    dry run's, in memory, whose clamp is roboglot-lerobot's own copy of LeRobot's
    (`roboglot_lerobot.follower`), and only the arm's process imports it, from its install."""
    try:
        return _installed("lerobot")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        spec = importlib.util.find_spec("lerobot")
    except (ImportError, ValueError) as e:
        raise ValueError(f"lerobot could not be looked for: {type(e).__name__}: {e}") from None
    if spec is not None:
        raise ValueError(
            f"lerobot would import from {spec.origin or 'a folder on the path'}, but no installed "
            "metadata says its version: install it, so a pass can name it"
        )
    return None


def arm_code() -> ArmCode:
    """The code under the arm installed now (`ArmCode`), read at the check's start and at the
    server's (the module's docstring), and not at a segment's reset."""
    return ArmCode(roboglot_lerobot=roboglot_lerobot_version(), lerobot=lerobot_version())


def arm_loaded(arm: ArmCode) -> bool:
    """Whether `arm` (`arm_code`) names the roboglot-lerobot this process loaded: its source as
    it stood when the package was first imported, before any part of it loaded
    (`roboglot_lerobot.source.LOADED`). Each process loads the package before it reads it, so
    source changed on disk in between, or since, is not code a pass may name, nor code a server
    may hold a pass to: a check would name code that never played (`loaded`, for
    roboglot-caap's)."""
    taken = roboglot_lerobot.source.LOADED
    return taken is not None and arm.roboglot_lerobot.endswith(f"+src.{taken[:SOURCE_HEX]}")


def passes_path(registry: Path) -> Path:
    """Where the record is under the registry dir `registry`."""
    return registry.joinpath(*PASSES)


@dataclass(frozen=True)
class Pass:
    """One line of the record: a program (`program_sha256`, and `program`, its name), the arm's
    cell it passed on (`cell_sha256`, of `robot`), the robot's rest pose it played from as the
    registry recorded it (`rest_pose`, each joint's angle, or None where it recorded none), the
    `manipulate` segment it was checked against in seconds (`segment_s`), the roboglot-caap that
    played it (`version`, as `caap_version` gives it), the code under the arm (`roboglot_lerobot`
    and `lerobot`, as `arm_code` gives them), when (`at`, UTC), and the `summary` of its plays."""

    program_sha256: str
    program: str
    cell_sha256: str
    robot: str
    rest_pose: Mapping[str, float] | None
    segment_s: float
    version: str
    roboglot_lerobot: str
    lerobot: str | None
    at: str
    summary: Mapping[str, Any]


def _sha256(value: str, what: str) -> str:
    if not (isinstance(value, str) and _SHA256.match(value)):
        raise ValueError(f"{what} is {value!r}, and a sha256 is 64 lowercase hex digits")
    return value


def _is_segment(value: Any) -> bool:
    """Whether `value` is a segment's length in seconds: a number above 0 and at most the task
    file's `SEGMENT_MAX_S`."""
    from roboglot.glotfile.schema import SEGMENT_MAX_S

    return _finite(value) and 0 < value <= SEGMENT_MAX_S


def _finite(value: Any) -> bool:
    """Whether `value` is a number, and no bool, that is finite as a float. A JSON integer too
    large for a float is none: `math.isfinite` raises on it, where a line of the record is to be
    passed over."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_rest_pose(value: Any) -> bool:
    """Whether `value` is a rest pose as a pass names it: None, for a robot the registry records
    none for, or what the registry keeps for one, each joint's name and its angle in degrees, a
    finite number, for one joint at least."""
    if value is None:
        return True
    if not isinstance(value, dict) or not value:
        return False
    return all(isinstance(joint, str) and _finite(angle) for joint, angle in value.items())


def record_pass(
    cell: Cell,
    *,
    program: str,
    program_sha256: str,
    rest_pose: Mapping[str, float] | None,
    segment_s: float,
    summary: Mapping[str, Any],
    version: str | None = None,
    arm: ArmCode | None = None,
    at: datetime | None = None,
) -> Pass:
    """Append a pass of the program `program` (its name) with `program_sha256` on `cell`, played
    from `rest_pose`, the robot's rest pose as the registry recorded it, or None where it
    recorded none, checked against a segment of `segment_s` seconds, by `version` (the
    roboglot-caap installed unless given, `caap_version`) over `arm` (the code under the arm
    installed unless given, `arm_code`), at `at` (now unless given), and give it back. The line
    is built whole before anything is written, so a summary that is not JSON, a rest pose that is
    none, or a segment no task file can give, writes nothing; and a last line a crash cut short
    gets its line end first, so this pass starts a line of its own and is not glued to a line
    that vouches for nothing."""
    if not _is_segment(segment_s):
        from roboglot.glotfile.schema import SEGMENT_MAX_S

        raise ValueError(
            f"segment_s is {segment_s!r}, and a segment lasts more than 0 s and "
            f"{SEGMENT_MAX_S:g} s at the most"
        )
    pose = None if rest_pose is None else dict(rest_pose)
    if not _is_rest_pose(pose):
        raise ValueError(
            f"rest_pose is {rest_pose!r}, and a rest pose is None or each joint's angle in "
            "degrees, a finite number, for one joint at least"
        )
    when = (at or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha = _sha256(program_sha256, "program_sha256")
    under = arm or arm_code()
    line = Pass(
        program_sha256=sha,
        program=program,
        cell_sha256=cell.sha256,
        robot=cell.robot,
        rest_pose=pose,
        segment_s=float(segment_s),
        version=version or caap_version(),
        roboglot_lerobot=under.roboglot_lerobot,
        lerobot=under.lerobot,
        at=when,
        summary=dict(summary),
    )
    data = (json.dumps(asdict(line), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path = passes_path(cell.registry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as out:
        end = out.seek(0, os.SEEK_END)
        if end:
            out.seek(end - 1)
            if out.read(1) not in (b"\n", b"\r"):
                data = b"\n" + data
            out.seek(0, os.SEEK_END)
        out.write(data)
    return line


def passes(registry: Path) -> Iterator[Pass]:
    """Every pass the record under `registry` holds, oldest first. A line that is not a whole
    pass, cut short by a crash, edited by hand, written before the record named a segment, the
    code under the arm or the rest pose, or nested past what JSON's reader recurses to, is passed
    over: it vouches for nothing, and its program has to pass again. Lines are split at LF and CR
    alone, as bytes, since JSON leaves a U+2028 or a NEL in a name or a summary unescaped, and
    text's own splitting would cut a pass in two there."""
    path = passes_path(registry)
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict) or set(raw) != set(Pass.__dataclass_fields__):
                continue
            found = Pass(**raw)
        except (ValueError, TypeError, RecursionError):
            continue
        texts = (
            found.program_sha256,
            found.program,
            found.cell_sha256,
            found.robot,
            found.version,
            found.roboglot_lerobot,
            found.at,
        )
        if (
            all(isinstance(text, str) for text in texts)
            and (found.lerobot is None or isinstance(found.lerobot, str))
            and _is_rest_pose(found.rest_pose)
            and isinstance(found.summary, dict)
            and _is_segment(found.segment_s)
        ):
            yield found


def latest_pass(
    program_sha256: str,
    cell: Cell,
    *,
    rest_pose: Mapping[str, float] | None,
    version: str | None = None,
    arm: ArmCode | None = None,
) -> Pass | None:
    """The latest pass of the program with `program_sha256` on this very `cell`, the same robot
    and the same bytes, played from `rest_pose`, the robot's rest pose as the registry records it
    (None for none), by `version` of roboglot-caap (the one installed unless given,
    `caap_version`) over `arm` (the code under the arm installed unless given, `arm_code`), or
    None. Nothing else counts: a pass on another cell, by another program, from another rest
    pose, or from none where there is one now, by another roboglot-caap or over other code under
    the arm is no pass for this one, and a pass checked where LeRobot is not installed is none
    where it is, nor the reverse. Its `segment_s` is the segment the program was checked
    against, which is the time it is to have on the arm."""
    sha = _sha256(program_sha256, "program_sha256")
    under = arm or arm_code()
    pose = None if rest_pose is None else dict(rest_pose)
    wanted = (
        sha,
        cell.sha256,
        cell.robot,
        pose,
        version or caap_version(),
        under.roboglot_lerobot,
        under.lerobot,
    )
    latest: Pass | None = None
    for found in passes(cell.registry):
        key = (
            found.program_sha256,
            found.cell_sha256,
            found.robot,
            found.rest_pose,
            found.version,
            found.roboglot_lerobot,
            found.lerobot,
        )
        if key == wanted:
            latest = found
    return latest


def has_passed(
    program_sha256: str,
    cell: Cell,
    *,
    rest_pose: Mapping[str, float] | None,
    version: str | None = None,
    arm: ArmCode | None = None,
) -> bool:
    """Whether the program with `program_sha256` has passed a dry run on this very `cell`, from
    `rest_pose`, by `version` of roboglot-caap over `arm` (`latest_pass`, which also says the
    segment it passed in)."""
    found = latest_pass(program_sha256, cell, rest_pose=rest_pose, version=version, arm=arm)
    return found is not None


__all__ = [
    "PASSES",
    "SOURCE_HEX",
    "ArmCode",
    "Pass",
    "arm_code",
    "arm_loaded",
    "caap_version",
    "has_passed",
    "latest_pass",
    "lerobot_version",
    "loaded",
    "passes",
    "passes_path",
    "program_sha256",
    "record_pass",
    "roboglot_lerobot_version",
]
