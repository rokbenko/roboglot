"""The record of programs that passed a dry run on an arm's cell, which decides whether a program
may reach that arm.

One JSON line per pass in `<registry dir>/caap/passes.jsonl`, appended and never rewritten: the
program's sha256 and its name, the cell's sha256 and its robot, the segment the program was
checked against, the roboglot-caap that played it, when, and the episode's summary. A pass holds
for the program, the cell and the roboglot-caap together and for no other: a program whose text
changed, a cell measured again, or another roboglot-caap, whose skills and planner may move the
arm differently, is a program that has to pass again (`latest_pass`). Only `roboglot caap check`
writes here, and only after a pass.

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
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    try:
        installed = importlib.metadata.version("roboglot-caap")
    except importlib.metadata.PackageNotFoundError as e:
        raise ValueError(f"roboglot-caap's own version could not be read: {e}") from None
    return f"{installed}+src.{package_digest()[:SOURCE_HEX]}"


def loaded(version: str) -> bool:
    """Whether `version` (`caap_version`) names the source this process loaded: the source as it
    stood when the package was first imported, before any part of it loaded
    (`roboglot_caap.hashing.LOADED`). Source that changed on disk after that, some of which the
    process may have loaded since, is not code a pass may name, nor code a server may serve
    under its passes."""
    return LOADED is not None and version.endswith(f"+src.{LOADED[:SOURCE_HEX]}")


def passes_path(registry: Path) -> Path:
    """Where the record is under the registry dir `registry`."""
    return registry.joinpath(*PASSES)


@dataclass(frozen=True)
class Pass:
    """One line of the record: a program (`program_sha256`, and `program`, its name), the arm's
    cell it passed on (`cell_sha256`, of `robot`), the `manipulate` segment it was checked
    against in seconds (`segment_s`), the roboglot-caap that played it (`version`, as
    `caap_version` gives it), when (`at`, UTC), and the episode's `summary`."""

    program_sha256: str
    program: str
    cell_sha256: str
    robot: str
    segment_s: float
    version: str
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

    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return math.isfinite(value) and 0 < value <= SEGMENT_MAX_S


def record_pass(
    cell: Cell,
    *,
    program: str,
    program_sha256: str,
    segment_s: float,
    summary: Mapping[str, Any],
    version: str | None = None,
    at: datetime | None = None,
) -> Pass:
    """Append a pass of the program `program` (its name) with `program_sha256` on `cell`, checked
    against a segment of `segment_s` seconds, by `version` (the roboglot-caap installed unless
    given, `caap_version`), at `at` (now unless given), and give it back. The line is built whole
    before anything is written, so a summary that is not JSON, or a segment no task file can
    give, writes nothing; and a last line a crash cut short gets its line end first, so this pass
    starts a line of its own and is not glued to a line that vouches for nothing."""
    if not _is_segment(segment_s):
        from roboglot.glotfile.schema import SEGMENT_MAX_S

        raise ValueError(
            f"segment_s is {segment_s!r}, and a segment lasts more than 0 s and "
            f"{SEGMENT_MAX_S:g} s at the most"
        )
    when = (at or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = Pass(
        program_sha256=_sha256(program_sha256, "program_sha256"),
        program=program,
        cell_sha256=cell.sha256,
        robot=cell.robot,
        segment_s=float(segment_s),
        version=version or caap_version(),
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
    pass, cut short by a crash, edited by hand, written before the record named a segment or
    nested past what JSON's reader recurses to, is passed over: it vouches for nothing. Lines are
    split at LF and CR alone, as bytes, since JSON leaves a U+2028 or a NEL in a name or a summary
    unescaped, and text's own splitting would cut a pass in two there."""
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
            found.at,
        )
        if (
            all(isinstance(text, str) for text in texts)
            and isinstance(found.summary, dict)
            and _is_segment(found.segment_s)
        ):
            yield found


def latest_pass(program_sha256: str, cell: Cell, *, version: str | None = None) -> Pass | None:
    """The latest pass of the program with `program_sha256` on this very `cell`, the same robot
    and the same bytes, by `version` of roboglot-caap (the one installed unless given,
    `caap_version`), or None. Nothing else counts: a pass on another cell, by another program or
    by another roboglot-caap is no pass for this one. Its `segment_s` is the segment the program
    was checked against, which is the time it is to have on the arm."""
    wanted = (
        _sha256(program_sha256, "program_sha256"),
        cell.sha256,
        cell.robot,
        version or caap_version(),
    )
    latest: Pass | None = None
    for found in passes(cell.registry):
        if (found.program_sha256, found.cell_sha256, found.robot, found.version) == wanted:
            latest = found
    return latest


def has_passed(program_sha256: str, cell: Cell, *, version: str | None = None) -> bool:
    """Whether the program with `program_sha256` has passed a dry run on this very `cell`, by
    `version` of roboglot-caap (`latest_pass`, which also says the segment it passed in)."""
    return latest_pass(program_sha256, cell, version=version) is not None


__all__ = [
    "PASSES",
    "SOURCE_HEX",
    "Pass",
    "caap_version",
    "has_passed",
    "latest_pass",
    "loaded",
    "passes",
    "passes_path",
    "program_sha256",
    "record_pass",
]
