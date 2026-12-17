"""The record of programs that passed a dry run on an arm's cell, which decides whether a program
may reach that arm.

One JSON line per pass in `<registry dir>/caap/passes.jsonl`, appended and never rewritten: the
program's sha256 and its name, the cell's sha256 and its robot, the roboglot-caap version that
played it, when, and the episode's summary. A pass holds for those three together and for no
other: a program changed by a byte, a cell measured again, or another roboglot-caap, whose skills
and planner may move the arm differently, is a program that has to pass again (`has_passed`).
Only `roboglot caap check` writes here, and only after a pass.

A program's sha256 is CaaP's (`caap/gate.py`'s `policy_hash`): of its text as UTF-8, with a
byte-order mark dropped and every line ending made LF, so that the same program saved by another
editor on another system is the same program. The dry run hashes a program by the same rule.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from roboglot_caap.cell.read import Cell

PASSES = ("caap", "passes.jsonl")
"""Where the record is kept under the registry dir."""

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def program_sha256(source: str | bytes) -> str:
    """A program's sha256, by CaaP's rule: its text as UTF-8, a byte-order mark dropped and every
    line ending made LF. Bytes are read as UTF-8, as the program runner reads a program."""
    text = source.decode("utf-8") if isinstance(source, bytes) else source
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def caap_version() -> str:
    """The roboglot-caap that is installed, as a pass records it."""
    return importlib.metadata.version("roboglot-caap")


def passes_path(registry: Path) -> Path:
    """Where the record is under the registry dir `registry`."""
    return registry.joinpath(*PASSES)


@dataclass(frozen=True)
class Pass:
    """One line of the record: a program (`program_sha256`, and `program`, its name), the arm's
    cell it passed on (`cell_sha256`, of `robot`), the roboglot-caap `version` that played it,
    when (`at`, UTC), and the episode's `summary`."""

    program_sha256: str
    program: str
    cell_sha256: str
    robot: str
    version: str
    at: str
    summary: Mapping[str, Any]


def _sha256(value: str, what: str) -> str:
    if not (isinstance(value, str) and _SHA256.match(value)):
        raise ValueError(f"{what} is {value!r}, and a sha256 is 64 lowercase hex digits")
    return value


def record_pass(
    cell: Cell,
    *,
    program: str,
    program_sha256: str,
    summary: Mapping[str, Any],
    version: str | None = None,
    at: datetime | None = None,
) -> Pass:
    """Append a pass of the program `program` (its name) with `program_sha256` on `cell`, by
    `version` (the roboglot-caap installed unless given), at `at` (now unless given), and give it
    back. The line is built whole before anything is written, so a summary that is not JSON
    writes nothing; and a last line a crash cut short gets its line end first, so this pass
    starts a line of its own and is not glued to a line that vouches for nothing."""
    when = (at or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = Pass(
        program_sha256=_sha256(program_sha256, "program_sha256"),
        program=program,
        cell_sha256=cell.sha256,
        robot=cell.robot,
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
    pass, cut short by a crash, edited by hand or nested past what JSON's reader recurses to, is
    passed over: it vouches for nothing. Lines are split at LF and CR alone, as bytes, since JSON
    leaves a U+2028 or a NEL in a name or a summary unescaped, and text's own splitting would cut
    a pass in two there."""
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
        if all(isinstance(text, str) for text in texts) and isinstance(found.summary, dict):
            yield found


def has_passed(program_sha256: str, cell: Cell, *, version: str | None = None) -> bool:
    """Whether the program with `program_sha256` has passed a dry run on this very `cell`, the
    same robot and the same bytes, by `version` of roboglot-caap (the one installed unless
    given). Nothing else counts: a pass on another cell, by another program or by another
    roboglot-caap is no pass for this one."""
    wanted = (
        _sha256(program_sha256, "program_sha256"),
        cell.sha256,
        cell.robot,
        version or caap_version(),
    )
    return any(
        (found.program_sha256, found.cell_sha256, found.robot, found.version) == wanted
        for found in passes(cell.registry)
    )
