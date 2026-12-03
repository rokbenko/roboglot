"""The public surface as it is, against the one written down (`scripts/public_surface.py`)."""

from __future__ import annotations

import difflib
import importlib.util
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "public_surface", REPO / "scripts" / "public_surface.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_change_to_what_scripts_rely_on_is_a_line_of_the_diff() -> None:
    """A default, a flag or a key of `--json` could change in a pull request about something else,
    and the first to learn of it was whoever's script broke. Whoever changes one now writes the
    golden again, and the line that moved is in the pull request beside the changelog entry it
    needs."""
    script = _script()
    written = script.GOLDEN.read_text(encoding="utf-8")
    now = script.surface()
    moved = [
        line
        for line in difflib.ndiff(written.splitlines(), now.splitlines())
        if line.startswith(("- ", "+ "))
    ]
    said = "\n".join(moved)
    assert not moved, (
        "the public surface is not the one in tests/golden/public_surface.txt. Where this is "
        "meant, run `uv run --no-sync python scripts/public_surface.py --write` and put each line "
        "under the heading RELEASING.md gives it (Added, Changed, Deprecated, Removed):\n"
        f"{said}"
    )


def test_the_surface_names_what_a_person_would_look_for() -> None:
    """A walk that found nothing would hold an empty file to an empty file."""
    lines = _script().GOLDEN.read_text(encoding="utf-8").splitlines()
    for said in (
        "command   roboglot run",
        "flag      roboglot run --goal, -g <str>",
        "mcp tool  robot_run_verb(verb: string) (required)",
        "adapter   RobotAdapter.async stop(self) -> None",
        "extra     roboglot[lerobot]",
        "protocol  roboglot-policy 1",
        "variable  ROBOGLOT_LLM",
    ):
        assert said in lines, f"{said!r} is not in the golden"
    assert len(lines) == len(set(lines)), "a line is there twice"
