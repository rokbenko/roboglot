"""The record of programs that passed a dry run on an arm's cell (`roboglot_caap.passes`).

A pass lets a program reach an arm, so the key is the point: the program's bytes, the cell's bytes
and roboglot-caap's version, all three, and a pass for anything else counts for nothing. Every
record here is under the test's own scratch registry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from roboglot_caap.cell import Cell, load_cell
from roboglot_caap.passes import (
    Pass,
    has_passed,
    passes,
    passes_path,
    program_sha256,
    record_pass,
)
from tests.test_caap_cell import ROBOT, _cell, _registry, _write

SOURCE = "def main():\n    home()\n    return 'done'\n"
VERSION = "1.2.3"
SUMMARY = {"ended": "done", "steps": 12, "time_s": 4.5}


@pytest.fixture
def cell(tmp_path: Path) -> Cell:
    base = _registry(tmp_path / "registry")
    _write(base, _cell())
    return load_cell(ROBOT, registry_dir=base)


def _record(
    cell: Cell,
    source: str = SOURCE,
    *,
    program: str = "home.py",
    summary: Mapping[str, Any] = SUMMARY,
    at: datetime | None = None,
) -> Pass:
    return record_pass(
        cell,
        program=program,
        program_sha256=program_sha256(source),
        summary=summary,
        version=VERSION,
        at=at,
    )


def test_a_pass_is_one_json_line_under_the_registry_and_holds_for_its_three(cell: Cell) -> None:
    done = _record(cell, at=datetime(2026, 12, 17, 9, 30, 5, tzinfo=UTC))
    path = passes_path(cell.registry)
    assert path == cell.registry / "caap" / "passes.jsonl"
    data = path.read_bytes()
    assert data.endswith(b"\n") and data.count(b"\n") == 1 and b"\r" not in data
    assert json.loads(data) == {
        "program_sha256": program_sha256(SOURCE),
        "program": "home.py",
        "cell_sha256": cell.sha256,
        "robot": ROBOT,
        "version": VERSION,
        "at": "2026-12-17T09:30:05Z",
        "summary": SUMMARY,
    }
    assert list(passes(cell.registry)) == [done]
    assert has_passed(program_sha256(SOURCE), cell, version=VERSION)


def test_a_pass_on_another_program_cell_or_version_counts_for_nothing(cell: Cell) -> None:
    """The cell measured again is another cell: its bytes changed, so every program that passed
    on the old one has to pass again."""
    _record(cell)
    sha = program_sha256(SOURCE)
    assert not has_passed(program_sha256(SOURCE + "# changed\n"), cell, version=VERSION)
    assert not has_passed(sha, cell, version="1.2.4")
    _write(cell.registry, _cell(speeds={"arm_deg_s": 29.0, "gripper_per_s": 40.0}))
    measured_again = load_cell(ROBOT, registry_dir=cell.registry)
    assert measured_again.sha256 != cell.sha256
    assert not has_passed(sha, measured_again, version=VERSION)
    assert not has_passed(sha, dataclasses.replace(cell, robot="arm-02"), version=VERSION)
    assert has_passed(sha, cell, version=VERSION)


def test_the_version_is_the_installed_roboglot_caap_unless_given(cell: Cell) -> None:
    installed = importlib.metadata.version("roboglot-caap")
    done = record_pass(
        cell, program="home.py", program_sha256=program_sha256(SOURCE), summary=SUMMARY
    )
    assert done.version == installed
    assert has_passed(program_sha256(SOURCE), cell)
    assert not has_passed(program_sha256(SOURCE), cell, version=installed + ".post1")


def test_the_time_is_written_in_utc_to_the_second(cell: Cell) -> None:
    east = timezone(timedelta(hours=2))
    assert _record(cell, at=datetime(2026, 12, 17, 11, 0, 0, 999_999, tzinfo=east)).at == (
        "2026-12-17T09:00:00Z"
    )
    now = datetime.now(UTC).replace(microsecond=0)
    at = datetime.strptime(_record(cell).at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert abs(at - now) <= timedelta(seconds=5)


def test_a_program_hashes_as_caap_does_whatever_its_line_ends_or_byte_order_mark() -> None:
    """CaaP's `policy_hash`: the same program saved by another editor is the same program."""
    lf = hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()
    for same in (
        "a = 1\nb = 2\n",
        "a = 1\r\nb = 2\r\n",
        "\ufeffa = 1\rb = 2\r",
        b"a = 1\r\nb = 2\n",
    ):
        assert program_sha256(same) == lf, same
    assert program_sha256("a = 1\nb = 2") != lf
    assert program_sha256("a = 1\n\nb = 2\n") != lf


@pytest.mark.parametrize("wrong", ["", "abc", "A" * 64, "g" * 64, "0" * 63, "0" * 65, None])
def test_a_program_hash_that_is_no_sha256_is_refused_and_writes_nothing(
    cell: Cell, wrong: object
) -> None:
    with pytest.raises(ValueError, match=r"program_sha256 is .*64 lowercase hex digits"):
        record_pass(cell, program="p.py", program_sha256=wrong, summary={})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="64 lowercase hex digits"):
        has_passed(wrong, cell, version=VERSION)  # type: ignore[arg-type]
    assert not passes_path(cell.registry).exists()


@pytest.mark.parametrize(
    ("summary", "error"), [({"time_s": float("nan")}, ValueError), ({"x": object()}, TypeError)]
)
def test_a_summary_that_is_no_json_writes_nothing(
    cell: Cell, summary: dict[str, object], error: type[Exception]
) -> None:
    _record(cell)
    before = passes_path(cell.registry).read_bytes()
    with pytest.raises(error):
        _record(cell, "other = 1\n", summary=summary)
    assert passes_path(cell.registry).read_bytes() == before


def test_lines_that_are_no_whole_pass_vouch_for_nothing(cell: Cell) -> None:
    """A line cut short by a crash, edited by hand, or not a pass at all is passed over, and the
    passes around it still count."""
    first = _record(cell)
    good = json.loads(passes_path(cell.registry).read_bytes())
    junk = [
        b"not json",
        b"[1, 2, 3]",
        json.dumps({k: v for k, v in good.items() if k != "version"}).encode(),
        json.dumps({**good, "extra": 1}).encode(),
        json.dumps({**good, "robot": 5}).encode(),
        json.dumps({**good, "program_sha256": None}).encode(),
        json.dumps({**good, "program": None}).encode(),
        json.dumps({**good, "at": 1765963805}).encode(),
        json.dumps({**good, "summary": ["done"]}).encode(),
        b'{"program_sha256": "\xff\xfe"}',
        b"",
    ]
    with open(passes_path(cell.registry), "ab") as out:
        out.write(b"\n".join(junk) + b"\n")
    second = _record(cell, "other = 1\n")
    assert list(passes(cell.registry)) == [first, second]
    assert has_passed(program_sha256("other = 1\n"), cell, version=VERSION)


def test_a_pass_after_a_line_cut_short_starts_a_line_of_its_own(cell: Cell) -> None:
    first = _record(cell)
    whole = passes_path(cell.registry).read_bytes()
    with open(passes_path(cell.registry), "ab") as out:
        out.write(whole[: len(whole) // 2])
    second = _record(cell, "other = 1\n")
    assert list(passes(cell.registry)) == [first, second]
    assert passes_path(cell.registry).read_bytes().startswith(whole)


def test_a_name_or_summary_with_a_unicode_line_separator_stays_one_pass(cell: Cell) -> None:
    """JSON leaves U+2028, U+2029 and NEL unescaped, and text splitting would cut a line there."""
    done = _record(cell, program="a\u2028b\x85c.py", summary={"said": "x\u2029y", "ok": True})
    assert list(passes(cell.registry)) == [done]
    assert done.program == "a\u2028b\x85c.py"


def test_a_line_nested_past_jsons_recursion_vouches_for_nothing(cell: Cell) -> None:
    with open(passes_path(cell.registry), "ab") as out:
        out.write(b"[" * 200_000 + b"]" * 200_000 + b"\n")
    done = _record(cell)
    assert list(passes(cell.registry)) == [done]
    assert has_passed(program_sha256(SOURCE), cell, version=VERSION)


def test_no_record_is_no_pass_and_reading_writes_nothing(cell: Cell) -> None:
    assert list(passes(cell.registry)) == []
    assert not has_passed(program_sha256(SOURCE), cell, version=VERSION)
    assert not (cell.registry / "caap" / "passes.jsonl").exists()
