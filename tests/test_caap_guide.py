"""The CaaP guide's walk-through as it is written, on a test cell over the dry run's simulated arm.

`docs/guides/caap/README.md` takes one program from an empty cell to the arm, step by step. Each
command here is the guide's own, read from the `$` line of the block that quotes its output, and
runs in a folder of the test's own under a home of the test's own, with the registry where a
person's is, `~/.roboglot`. Each output the guide quotes is held to what the command printed, with
the home cut to `C:\\Users\\<you>` as the guide prints it and a pass's time of day left out, and
the programs and task files the guide shows are the ones that run.

The cell is `tests/golden/caap_guide_cell.yaml`, whose spots were placed on the table by the arm's
chain: no arm measured it. Programs run on Windows only for now, so there the walk-through runs,
on a developer's machine and on CI's Windows jobs, and elsewhere it skips with the sandbox's own
refusal (`skip_where_the_host_refuses`).
"""

from __future__ import annotations

import difflib
import re
import shlex
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from roboglot.cli import app
from roboglot.registry import Registry, RobotEntry
from tests.caap_helpers import skip_where_the_host_refuses

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "docs" / "guides" / "caap" / "README.md"
CELL = REPO / "tests" / "golden" / "caap_guide_cell.yaml"
EXAMPLES = REPO / "caap" / "examples"
SEED_ON_THE_ARM = REPO / "caap" / "results" / "arm" / "calibration" / "seed_policy_arm.py"

WALK = "## A program on the arm, step by step"
ROBOT = "arm-01"
HOME = "C:\\Users\\<you>"
"""The home folder as the guide's outputs print it."""
WIDE = {"COLUMNS": "400"}
"""Wide enough that no line folds, however long the test's home: the guide's lines fold nowhere."""
STAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
"""A pass's time of day, which the guide quotes from the run it was captured in."""

runner = CliRunner()


def _walk() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    start = text.index(WALK)
    return text[start : text.index("\n## ", start + len(WALK))]


def _steps() -> dict[str, str]:
    """The walk-through's steps by their headings, each with its text."""
    parts = re.split(r"^### (.+)$", _walk(), flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _step(start: str) -> str:
    found = [text for heading, text in _steps().items() if heading.startswith(start)]
    assert len(found) == 1, f"the walk-through has {len(found)} steps headed {start!r}"
    return found[0]


def _blocks(text: str) -> list[tuple[str, str]]:
    """Each fenced block in `text`: its language and its text, a list item's indent taken off."""
    blocks = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        opened = re.match(r"^( *)```(\w*)\s*$", lines[i])
        i += 1
        if opened is None:
            continue
        indent, body = len(opened.group(1)), []
        while lines[i].strip() != "```":
            body.append(lines[i][indent:])
            i += 1
        i += 1
        blocks.append((opened.group(2), "\n".join(body) + "\n"))
    return blocks


def _block(step: str, language: str, index: int = 0) -> str:
    return [text for lang, text in _blocks(_step(step)) if lang == language][index]


def _quoted(start: str) -> tuple[str, list[str]]:
    """The command the walk-through runs that starts `roboglot START`, from the `$` line of the
    block that quotes it, and the lines it quotes after that line."""
    found = []
    for language, text in _blocks(_walk()):
        first, *rest = text.rstrip("\n").split("\n")
        if language == "" and first.startswith(f"$ roboglot {start}"):
            found.append((first.removeprefix("$ "), rest))
    assert len(found) == 1, f"the walk-through quotes {len(found)} commands `roboglot {start}`"
    return found[0]


def _plain(text: str, home: Path) -> list[str]:
    """Output as the guide quotes it: the home cut to HOME, a pass's time left out, and no
    trailing spaces."""
    for spelling in {str(home.resolve()), str(home)}:
        text = text.replace(spelling, HOME)
    return [STAMP.sub("<when>", line).rstrip() for line in text.splitlines()]


def _run_as_quoted(start: str, home: Path) -> str:
    """Run the command the guide quotes, and hold what it printed to what the guide says it
    prints. On a mismatch the message is the output as the guide would quote it."""
    command, quoted = _quoted(start)
    argv = shlex.split(command, posix=False)
    assert argv[0] == "roboglot", command
    result = runner.invoke(app, argv[1:], env=WIDE)
    printed = _plain(result.output, home)
    assert result.exit_code == 0, "\n".join(printed)
    expected = [STAMP.sub("<when>", line) for line in quoted]
    if printed != expected:
        diff = difflib.unified_diff(expected, printed, "the guide", "printed", lineterm="")
        pytest.fail(f"`{command}` prints otherwise than the guide quotes it:\n" + "\n".join(diff))
    return result.output


def test_the_programs_the_guide_shows_are_the_examples_and_ball_in_cup_is_caaps_seed() -> None:
    """The program the guide prints is `caap/examples/pick_and_place.py`, byte for byte, and
    `ball_in_cup.py` is CaaP's seed program as it ran on the arm, byte for byte, which is what the
    guide says it is. The `move()` and the ending the guide quotes from it are its own lines."""
    shown = _block("03.", "python")
    assert shown.encode("utf-8") == (EXAMPLES / "pick_and_place.py").read_bytes()
    seed = (EXAMPLES / "ball_in_cup.py").read_bytes()
    assert seed == SEED_ON_THE_ARM.read_bytes()
    move = _block("03.", "python", 1)
    ending = _block("A program that answers a refusal", "python")
    for quoted in (move, ending):
        assert quoted.encode("utf-8") in seed, quoted


def test_the_walk_through_runs_as_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From an empty cell to two programs that pass their dry run on it, every output as the guide
    quotes it, and the pass of each recorded for its bytes and the cell's."""
    skip_where_the_host_refuses()
    monkeypatch.delenv("ROBOGLOT_REGISTRY_DIR")
    home = Path.home()
    registry = Registry(None)
    assert registry.base == home / ".roboglot", "the registry is not where a person's is"
    # 01: the arm registered by name as lerobot:real; nothing here connects to it
    registry.add_robot(RobotEntry(name=ROBOT, spec="lerobot:real", address="COM9"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    # 02: the template, the cell as filled in at the arm, and its check
    _run_as_quoted("caap cell new", home)
    cell = registry.base / "caap" / "cells" / f"{ROBOT}.yaml"
    shutil.copyfile(CELL, cell)
    _run_as_quoted("caap cell show", home)

    # 03 and 04: the program and its task file as the guide prints them
    (work / "programs").mkdir()
    (work / "programs" / "pick_and_place.py").write_bytes(_block("03.", "python").encode())
    (work / "pick_and_place.glot").write_bytes(_block("04.", "markdown").encode())

    # 05: the dry run, and its pass
    _run_as_quoted("caap check programs/pick_and_place.py", home)

    # ball_in_cup.py: CaaP's seed, its task file as the guide prints it, and its dry run
    shutil.copyfile(EXAMPLES / "ball_in_cup.py", work / "programs" / "ball_in_cup.py")
    ball_task = _block("A program that answers a refusal", "markdown")
    (work / "ball_in_cup.glot").write_bytes(ball_task.encode())
    _run_as_quoted("caap check programs/ball_in_cup.py", home)

    passes = (registry.base / "caap" / "passes.jsonl").read_text(encoding="utf-8")
    assert passes.count('"ending": "done"') == 2, passes
