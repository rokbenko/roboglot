"""RoboLab's own rows, `episode_results.jsonl`: the one place a verdict is read.

RoboLab appends a line once an episode is over and its files are written, before the next begins.
A line that does not end yet is still being written, or was when its engine was killed, and says
nothing."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ledger import sha256

NAME = "episode_results.jsonl"


class RowError(Exception):
    """The results file says something it cannot: a line that is no row, or one run twice."""


@dataclass(frozen=True)
class Row:
    """One finished episode, as RoboLab says it went."""

    env_name: str
    episode: int
    success: bool
    steps: int
    text: str
    """The line as it stands in the file."""
    decided: bool = True
    """Whether RoboLab gave a verdict at all. Without one the episode is a failure (`_verdict`)."""
    said: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def run(self) -> int:
        """RoboLab counts episodes over runs and environments, and one environment is flown at a
        time here, so the two are one number. A row says its run beside it."""
        return int(self.said.get("run", self.episode))

    @property
    def sha256(self) -> str:
        return sha256(self.text.encode("utf-8"))


def rows(output: Path) -> list[Row]:
    """Every whole row in an engine's output folder, in the order they were written."""
    path = output / NAME
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    found: list[Row] = []
    for number, line in enumerate(data.split(b"\n")[:-1], 1):
        text = line.decode("utf-8", "replace").strip()
        if not text:
            continue
        try:
            said = json.loads(text)
            found.append(
                Row(
                    env_name=str(said["env_name"]),
                    episode=int(said["episode"]),
                    success=_verdict(said["success"]),
                    steps=int(said.get("episode_step") or 0),
                    text=text,
                    decided=said["success"] is not None,
                    said=said,
                )
            )
        except (ValueError, KeyError, TypeError) as e:
            raise RowError(f"{path} line {number} is not a row of RoboLab's: {e!r}") from e
    return found


def _verdict(said: Any) -> bool:
    """RoboLab's verdict, and a failure where it says `null`.

    It writes that itself. An episode that ends in its first two steps is taken for a fault of the
    physics (`_reset_idx` in `robolab/core/environments/env.py` at 364f1b88): the scene is reset,
    the episode plays on to its last step, and its row has neither a verdict nor a step. RoboLab
    takes that run for done, and its reports count it as failed. Anything else that is no bool is
    no row of RoboLab's."""
    if said is None:
        return False
    if not isinstance(said, bool):
        raise ValueError(f"success is {said!r}, which is no verdict")
    return said


def row_of(output: Path, run: int) -> Row | None:
    """The row of one run of the task whose output this is, or None where there is none yet."""
    found = [row for row in rows(output) if row.run == run]
    if len(found) > 1:
        raise RowError(f"{output / NAME} has {len(found)} rows for run {run}")
    return found[0] if found else None


def sync(output: Path) -> None:
    """Returns once the results are on the disk. RoboLab leaves that to the system, and a verdict in
    the ledger must not outlive its row where the power fails: RoboLab would begin a run again that
    this runner holds for closed."""
    windows = sys.platform == "win32"
    # Windows syncs only what is open for writing, and elsewhere the file may be somebody else's
    with open(output / NAME, "r+b" if windows else "rb") as f:
        os.fsync(f.fileno())
    if not windows:
        with contextlib.suppress(OSError):  # not every file system can, and it is for a new file
            fd = os.open(output, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def mend(output: Path) -> str:
    """Takes a line an engine was killed in the middle of out of the results, and answers it.

    RoboLab would add its next row to the end of that line, and then read neither. The cut line is
    kept beside the output, and its run is one without a row, as after any engine that died.

    The file is replaced and not written to. In RoboLab's container it belongs to root, and the
    folder it is in to whoever runs this."""
    path = output / NAME
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    at = data.rfind(b"\n") + 1
    cut = data[at:]
    if not cut:
        return ""
    with open(output.parent / f"{NAME}.cut", "ab") as kept:
        kept.write(cut + b"\n")
    whole = output.parent / f"{NAME}.whole"
    with open(whole, "wb") as f:
        f.write(data[:at])
        f.flush()
        os.fsync(f.fileno())
    os.replace(whole, path)
    return cut.decode("utf-8", "replace")


__all__ = ["NAME", "Row", "RowError", "mend", "row_of", "rows", "sync"]
