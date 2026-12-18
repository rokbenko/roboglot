"""The record of programs that passed a dry run on an arm's cell (`roboglot_caap.passes`), and the
one rule a program's sha256 and the package's own source are hashed by (`roboglot_caap.hashing`).

A pass lets a program reach an arm, so the key is the point: the program's bytes, the cell's bytes,
the arm's rest pose the program played from, the roboglot-caap that played it, its version and its
own source, and the code under the arm, roboglot-lerobot's version and source and LeRobot's
version, and a pass for anything else counts for nothing. A pass also says the segment it was
checked against, which is the program's time on the arm. Every record here is under the test's own
scratch registry.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import math
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import roboglot_caap
import roboglot_lerobot.source
from roboglot.glotfile.schema import SEGMENT_MAX_S
from roboglot_caap import hashing
from roboglot_caap.cell import Cell, load_cell
from roboglot_caap.passes import (
    SOURCE_HEX,
    ArmCode,
    Pass,
    arm_code,
    arm_loaded,
    caap_version,
    has_passed,
    latest_pass,
    lerobot_version,
    passes,
    passes_path,
    program_sha256,
    record_pass,
    roboglot_lerobot_version,
)
from roboglot_caap.runner import program as runner_program
from roboglot_caap.so101.dryrun import episode
from roboglot_lerobot.mock import REST
from tests.test_caap_cell import ROBOT, _cell, _registry, _write

SOURCE = "def main():\n    home()\n    return 'done'\n"
VERSION = "1.2.3"
SEGMENT = 12.5
SUMMARY = {"ended": "done", "steps": 12, "time_s": 4.5}
ARM = ArmCode(roboglot_lerobot="1.2.3+src.0123456789ab", lerobot="0.7.1")
"""Code under the arm no install has, for the passes that name it."""
POSE = {joint: float(angle) for joint, angle in REST.items()}
"""The rest pose the passes here played from: the mock arm's, every joint as the registry keeps
one that `roboglot robot rest-pose` recorded, the gripper among them."""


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
    segment_s: float = SEGMENT,
    arm: ArmCode | None = None,
    at: datetime | None = None,
    rest_pose: Mapping[str, float] | None = POSE,
) -> Pass:
    return record_pass(
        cell,
        program=program,
        program_sha256=program_sha256(source),
        rest_pose=rest_pose,
        segment_s=segment_s,
        summary=summary,
        version=VERSION,
        arm=arm,
        at=at,
    )


def test_a_pass_is_one_json_line_under_the_registry_and_holds_for_what_it_names(
    cell: Cell,
) -> None:
    done = _record(cell, at=datetime(2026, 12, 17, 9, 30, 5, tzinfo=UTC))
    path = passes_path(cell.registry)
    assert path == cell.registry / "caap" / "passes.jsonl"
    data = path.read_bytes()
    assert data.endswith(b"\n") and data.count(b"\n") == 1 and b"\r" not in data
    under = arm_code()
    assert json.loads(data) == {
        "program_sha256": program_sha256(SOURCE),
        "program": "home.py",
        "cell_sha256": cell.sha256,
        "robot": ROBOT,
        "rest_pose": POSE,
        "segment_s": SEGMENT,
        "version": VERSION,
        "roboglot_lerobot": under.roboglot_lerobot,
        "lerobot": under.lerobot,
        "at": "2026-12-17T09:30:05Z",
        "summary": SUMMARY,
    }
    assert list(passes(cell.registry)) == [done]
    assert has_passed(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION)
    assert latest_pass(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION) == done
    assert (
        latest_pass(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION, arm=under)
        == done
    )


def test_a_pass_on_another_program_cell_or_version_counts_for_nothing(cell: Cell) -> None:
    """The cell measured again is another cell: its bytes changed, so every program that passed
    on the old one has to pass again."""
    _record(cell)
    sha = program_sha256(SOURCE)
    assert not has_passed(
        program_sha256(SOURCE + "# changed\n"), cell, rest_pose=POSE, version=VERSION
    )
    assert not has_passed(sha, cell, rest_pose=POSE, version="1.2.4")
    _write(cell.registry, _cell(speeds={"arm_deg_s": 29.0, "gripper_per_s": 40.0}))
    measured_again = load_cell(ROBOT, registry_dir=cell.registry)
    assert measured_again.sha256 != cell.sha256
    assert not has_passed(sha, measured_again, rest_pose=POSE, version=VERSION)
    assert not has_passed(
        sha, dataclasses.replace(cell, robot="arm-02"), rest_pose=POSE, version=VERSION
    )
    assert has_passed(sha, cell, rest_pose=POSE, version=VERSION)


def test_the_version_is_the_installed_roboglot_caap_and_its_source_unless_given(
    cell: Cell,
) -> None:
    """Every build of a checkout says the same version, so a pass keys on the package's own source
    too: a pass made by yesterday's code is no pass for today's."""
    installed = importlib.metadata.version("roboglot-caap")
    done = record_pass(
        cell,
        program="home.py",
        program_sha256=program_sha256(SOURCE),
        rest_pose=POSE,
        segment_s=SEGMENT,
        summary=SUMMARY,
    )
    package = Path(roboglot_caap.__file__).resolve().parent
    digest = hashing.source_digest(package)[:SOURCE_HEX]
    assert done.version == caap_version() == f"{installed}+src.{digest}"
    assert re.fullmatch(rf"{re.escape(installed)}\+src\.[0-9a-f]{{{SOURCE_HEX}}}", done.version)
    assert has_passed(program_sha256(SOURCE), cell, rest_pose=POSE)
    assert not has_passed(program_sha256(SOURCE), cell, rest_pose=POSE, version=installed)
    changed = digest[:-1] + ("1" if digest[-1] == "0" else "0")
    assert not has_passed(
        program_sha256(SOURCE), cell, rest_pose=POSE, version=f"{installed}+src.{changed}"
    )


def test_the_code_under_the_arm_is_the_installed_roboglot_lerobot_and_lerobot_unless_given(
    cell: Cell,
) -> None:
    """roboglot-lerobot is named as roboglot-caap is, by its version and its own source, every
    `.py` file of the package by roboglot-caap's rule, which the package takes itself since it
    cannot import roboglot-caap, and LeRobot by the version installed, None where it is not, as on
    most of CI."""
    installed = importlib.metadata.version("roboglot-lerobot")
    package = Path(roboglot_lerobot.__file__).resolve().parent
    assert roboglot_lerobot.source.package_digest() == hashing.source_digest(package)
    digest = hashing.source_digest(package)[:SOURCE_HEX]
    try:
        lerobot: str | None = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        lerobot = None
    assert roboglot_lerobot_version() == f"{installed}+src.{digest}"
    assert lerobot_version() == lerobot
    assert arm_code() == ArmCode(roboglot_lerobot=f"{installed}+src.{digest}", lerobot=lerobot)
    done = _record(cell)
    assert (done.roboglot_lerobot, done.lerobot) == (f"{installed}+src.{digest}", lerobot)
    assert has_passed(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION, arm=arm_code())
    assert not has_passed(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION, arm=ARM)


def test_roboglot_lerobot_is_held_to_the_source_its_process_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check and a server read roboglot-lerobot's source after their process loaded it, so the
    code they read may be named only where it is still the source loaded
    (`roboglot_lerobot.source.LOADED`), as roboglot-caap's must be, and none where that source
    could not be read whole."""
    taken = roboglot_lerobot.source.LOADED
    read = arm_code()
    assert taken is not None and arm_loaded(read)
    other = ("1" if taken[0] == "0" else "0") * SOURCE_HEX
    moved = f"{read.roboglot_lerobot[:-SOURCE_HEX]}{other}"
    assert not arm_loaded(dataclasses.replace(read, roboglot_lerobot=moved))
    monkeypatch.setattr(roboglot_lerobot.source, "LOADED", None)
    assert not arm_loaded(read)


FIRST = """
import importlib.abc, json, sys
order = []
class Seen(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "roboglot_lerobot":
            order.append(name)
sys.meta_path.insert(0, Seen())
import roboglot_lerobot
from roboglot_lerobot import source
print(json.dumps({"first": order[:2], "whole": source.LOADED == source.package_digest()}))
"""
"""What a fresh process imports of roboglot-lerobot first, and whether the digest the package
took as it was imported is of its source whole, as it is on disk."""


def test_roboglot_lerobot_takes_its_digest_before_any_other_part_of_it_loads() -> None:
    """`LOADED` names the code a process goes on to load only where it is taken before any of it
    loads: the package imports `source` before any other part of itself, in a fresh process so
    the suite's own imports hide nothing, and `source` imports nothing of the package's."""
    proc = subprocess.run(
        [sys.executable, "-c", FIRST], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr
    said = json.loads(proc.stdout)
    assert said == {"first": ["roboglot_lerobot", "roboglot_lerobot.source"], "whole": True}
    tree = ast.parse(Path(roboglot_lerobot.source.__file__).read_text(encoding="utf-8"))
    imported = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
    }
    assert imported == {"__future__", "hashlib", "pathlib"}


READERS = {
    "roboglot-caap": caap_version,
    "roboglot-lerobot": roboglot_lerobot_version,
    "lerobot": lerobot_version,
}
"""Each package a pass names by its version, and what reads that version for it."""


@pytest.mark.parametrize("name", sorted(READERS))
@pytest.mark.parametrize(
    ("fails", "said"),
    [
        (None, "names no version"),
        (KeyError("Version"), "could not be read: KeyError: 'Version'"),
        (
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
            "could not be read: UnicodeDecodeError: ",
        ),
    ],
    ids=["no version", "no Version field", "not UTF-8"],
)
def test_metadata_that_cannot_say_a_version_names_no_code(
    monkeypatch: pytest.MonkeyPatch, name: str, fails: Exception | None, said: str
) -> None:
    """A pass names each package by the version its metadata says, so metadata that says none,
    which Python 3.12 gives as None and later Pythons as a KeyError, or that cannot be read,
    names nothing: a ValueError that names the package, which the check and the server refuse
    with in words."""
    metadata = importlib.metadata.version

    def version(asked: str) -> str | None:
        if asked != name:
            return metadata(asked)
        if fails is None:
            return None
        raise fails

    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(ValueError) as refused:
        READERS[name]()
    assert str(refused.value).startswith(f"{name}'s installed metadata {said}"), refused.value


def test_a_lerobot_that_would_import_with_no_metadata_is_refused_and_not_taken_for_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A LeRobot on the path with no metadata, as a source folder put there, is what the arm's
    process would import, so it is no absent LeRobot, and no version of it can be named: a pass
    names neither."""
    metadata, find = importlib.metadata.version, importlib.util.find_spec
    origin = "C:/src/lerobot/src/lerobot/__init__.py"
    found = importlib.machinery.ModuleSpec("lerobot", None, origin=origin)

    def version(name: str) -> str:
        if name == "lerobot":
            raise importlib.metadata.PackageNotFoundError(name)
        return metadata(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: found if name == "lerobot" else find(name, *a)
    )
    with pytest.raises(ValueError) as refused:
        lerobot_version()
    assert str(refused.value) == (
        f"lerobot would import from {origin}, but no installed metadata says its version: "
        "install it, so a pass can name it"
    )


def test_lerobot_is_none_where_it_is_not_installed_and_its_version_where_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata, find = importlib.metadata.version, importlib.util.find_spec

    def version(name: str) -> str:
        if name == "lerobot":
            raise importlib.metadata.PackageNotFoundError(name)
        return metadata(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "lerobot" else find(name, *a)
    )
    assert lerobot_version() is None and arm_code().lerobot is None
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: "0.7.1" if name == "lerobot" else metadata(name)
    )
    assert lerobot_version() == "0.7.1" and arm_code().lerobot == "0.7.1"


@pytest.mark.parametrize(
    "other",
    [
        dataclasses.replace(ARM, roboglot_lerobot="1.2.3+src.ba9876543210"),
        dataclasses.replace(ARM, lerobot="0.7.0"),
        dataclasses.replace(ARM, lerobot=None),
    ],
    ids=["another roboglot-lerobot", "another lerobot", "no lerobot"],
)
def test_a_pass_over_other_code_under_the_arm_counts_for_nothing(
    cell: Cell, other: ArmCode
) -> None:
    """A pass checked over one roboglot-lerobot, or one LeRobot, is no pass over another, and a
    pass checked where LeRobot is not installed is none where it is, nor the reverse: each pass
    counts over its own code alone."""
    sha = program_sha256(SOURCE)
    ours = _record(cell, arm=ARM)
    assert (ours.roboglot_lerobot, ours.lerobot) == (ARM.roboglot_lerobot, ARM.lerobot)
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION, arm=ARM) == ours
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION, arm=other) is None
    theirs = _record(cell, arm=other)
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION, arm=other) == theirs
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION, arm=ARM) == ours
    assert list(passes(cell.registry)) == [ours, theirs]


def test_a_line_written_before_the_record_named_the_code_under_the_arm_is_no_pass(
    cell: Cell,
) -> None:
    """A line without `roboglot_lerobot` and `lerobot` vouches for nothing, whatever it names
    else: no release wrote one, and the program it names has to pass again."""
    done = _record(cell)
    line = json.loads(passes_path(cell.registry).read_bytes())
    before = {k: v for k, v in line.items() if k not in ("roboglot_lerobot", "lerobot")}
    passes_path(cell.registry).write_bytes(json.dumps(before).encode() + b"\n")
    assert list(passes(cell.registry)) == []
    assert not has_passed(done.program_sha256, cell, rest_pose=POSE, version=VERSION)


def test_a_pass_names_the_rest_pose_it_played_from_and_holds_for_that_pose_alone(
    cell: Cell,
) -> None:
    """A run starts a program from the arm's rest pose, so a pass names the pose the check played
    it from, as the registry recorded it, or none, and holds for that pose alone: a joint moved by
    any amount, a joint more or one fewer, or a pose where there was none, is another pose, and
    the order the joints are written in is none of it."""
    sha = program_sha256(SOURCE)
    done = _record(cell)
    assert done.rest_pose == POSE
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION) == done
    assert latest_pass(sha, cell, rest_pose=dict(reversed(POSE.items())), version=VERSION) == done
    joint = next(iter(POSE))
    moved = {**POSE, joint: math.nextafter(POSE[joint], math.inf)}
    fewer = {k: v for k, v in POSE.items() if k != joint}
    for other in (moved, fewer, {**POSE, "elbow": 0.0}, None):
        assert latest_pass(sha, cell, rest_pose=other, version=VERSION) is None, other
    none = _record(cell, rest_pose=None)
    assert none.rest_pose is None
    assert latest_pass(sha, cell, rest_pose=None, version=VERSION) == none
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION) == done
    line = json.loads(passes_path(cell.registry).read_bytes().splitlines()[-1])
    assert "rest_pose" in line and line["rest_pose"] is None


def test_a_line_written_before_the_record_named_the_rest_pose_is_no_pass(cell: Cell) -> None:
    """A line without `rest_pose` vouches for nothing, whatever it names else, from a rest pose
    or from none: the field set `passes` takes is the whole of a pass, and the program it names
    has to pass again, from the arm's rest pose."""
    done = _record(cell)
    line = json.loads(passes_path(cell.registry).read_bytes())
    before = {k: v for k, v in line.items() if k != "rest_pose"}
    passes_path(cell.registry).write_bytes(json.dumps(before).encode() + b"\n")
    assert list(passes(cell.registry)) == []
    for pose in (POSE, None):
        assert not has_passed(done.program_sha256, cell, rest_pose=pose, version=VERSION)


@pytest.mark.parametrize(
    "wrong",
    [{}, {"shoulder_lift": math.nan}, {"shoulder_lift": True}, {"shoulder_lift": "-90"}, {1: 0.0}],
    ids=["no joint", "not finite", "a bool", "text", "a name that is no text"],
)
def test_a_rest_pose_the_registry_would_not_keep_is_refused_and_writes_nothing(
    cell: Cell, wrong: dict[Any, Any]
) -> None:
    with pytest.raises(ValueError, match=r"rest_pose is .*one joint at least"):
        _record(cell, rest_pose=wrong)
    assert not passes_path(cell.registry).exists()


def test_the_source_digest_is_of_every_py_file_and_not_of_its_line_ends(tmp_path: Path) -> None:
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "a.py").write_bytes(b"x = 1\n")
    (root / "sub" / "b.py").write_bytes(b"y = 2\n")
    (root / "notes.txt").write_bytes(b"not source\n")
    first = hashing.source_digest(root)
    (root / "a.py").write_bytes(b"\xef\xbb\xbfx = 1\r\n")
    (root / "notes.txt").write_bytes(b"still not source\n")
    assert hashing.source_digest(root) == first
    (root / "a.py").write_bytes(b"x = 2\n")
    assert hashing.source_digest(root) != first
    (root / "a.py").write_bytes(b"x = 1\n")
    (root / "sub" / "b.py").rename(root / "b.py")
    assert hashing.source_digest(root) != first
    (root / "b.py").rename(root / "sub" / "b.py")
    assert hashing.source_digest(root) == first
    (root / "c.py").write_bytes(b"")
    assert hashing.source_digest(root) != first


def test_one_rule_hashes_a_program_for_the_runner_the_dry_run_and_the_passes() -> None:
    """The program runner's record, the dry run's record and the record of passes take a
    program's sha256 by one function, in a module that imports nothing of the package's."""
    assert program_sha256 is hashing.program_sha256
    assert episode.program_hash is hashing.program_sha256
    assert runner_program.program_sha256 is hashing.program_sha256
    tree = ast.parse(Path(hashing.__file__).read_text(encoding="utf-8"))
    imported = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
    }
    assert imported == {"__future__", "hashlib", "pathlib"}


def test_the_latest_pass_says_the_segment_the_program_was_checked_against(cell: Cell) -> None:
    sha = program_sha256(SOURCE)
    assert latest_pass(sha, cell, rest_pose=POSE, version=VERSION) is None
    _record(cell, segment_s=10.0)
    _record(cell, "other = 1\n", segment_s=45.0)
    last = _record(cell, segment_s=30.0)
    found = latest_pass(sha, cell, rest_pose=POSE, version=VERSION)
    assert found == last and found.segment_s == 30.0
    assert latest_pass(sha, cell, rest_pose=POSE, version="1.2.4") is None
    assert (
        latest_pass(
            sha, dataclasses.replace(cell, sha256="0" * 64), rest_pose=POSE, version=VERSION
        )
        is None
    )


@pytest.mark.parametrize(
    "wrong", [0, 0.0, -1.0, math.nan, math.inf, SEGMENT_MAX_S + 0.5, True, "10", None]
)
def test_a_segment_no_task_file_gives_is_refused_and_writes_nothing(
    cell: Cell, wrong: object
) -> None:
    with pytest.raises(ValueError, match=r"segment_s is .*60 s at the most"):
        _record(cell, segment_s=wrong)  # type: ignore[arg-type]
    assert not passes_path(cell.registry).exists()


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
        record_pass(
            cell,
            program="p.py",
            program_sha256=wrong,  # type: ignore[arg-type]
            rest_pose=POSE,
            segment_s=SEGMENT,
            summary={},
        )
    with pytest.raises(ValueError, match="64 lowercase hex digits"):
        has_passed(wrong, cell, rest_pose=POSE, version=VERSION)  # type: ignore[arg-type]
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
        json.dumps({k: v for k, v in good.items() if k != "roboglot_lerobot"}).encode(),
        json.dumps({k: v for k, v in good.items() if k != "lerobot"}).encode(),
        json.dumps({**good, "roboglot_lerobot": None}).encode(),
        json.dumps({**good, "lerobot": 7}).encode(),
        json.dumps({**good, "extra": 1}).encode(),
        json.dumps({**good, "robot": 5}).encode(),
        json.dumps({**good, "program_sha256": None}).encode(),
        json.dumps({**good, "program": None}).encode(),
        json.dumps({**good, "at": 1765963805}).encode(),
        json.dumps({**good, "summary": ["done"]}).encode(),
        # a rest pose that is none the registry keeps
        json.dumps({**good, "rest_pose": []}).encode(),
        json.dumps({**good, "rest_pose": {}}).encode(),
        json.dumps({**good, "rest_pose": {"shoulder_lift": "-90"}}).encode(),
        json.dumps({**good, "rest_pose": {"shoulder_lift": True}}).encode(),
        json.dumps({**good, "rest_pose": {"shoulder_lift": None}}).encode(),
        json.dumps({**good, "rest_pose": {"shoulder_lift": math.nan}}).encode(),
        json.dumps({**good, "rest_pose": {"shoulder_lift": math.inf}}).encode(),
        # a JSON integer past the largest float, which no float can say
        json.dumps({**good, "rest_pose": {"shoulder_lift": int(sys.float_info.max) * 2}}).encode(),
        # written before the record named a segment, or naming none a task file gives
        json.dumps({k: v for k, v in good.items() if k != "segment_s"}).encode(),
        json.dumps({**good, "segment_s": 0}).encode(),
        json.dumps({**good, "segment_s": True}).encode(),
        json.dumps({**good, "segment_s": "12.5"}).encode(),
        json.dumps({**good, "segment_s": SEGMENT_MAX_S + 1}).encode(),
        json.dumps({**good, "segment_s": int(sys.float_info.max) * 2}).encode(),
        b'{"program_sha256": "\xff\xfe"}',
        b"",
    ]
    with open(passes_path(cell.registry), "ab") as out:
        out.write(b"\n".join(junk) + b"\n")
    second = _record(cell, "other = 1\n")
    assert list(passes(cell.registry)) == [first, second]
    assert has_passed(program_sha256("other = 1\n"), cell, rest_pose=POSE, version=VERSION)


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
    assert has_passed(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION)


def test_no_record_is_no_pass_and_reading_writes_nothing(cell: Cell) -> None:
    assert list(passes(cell.registry)) == []
    assert not has_passed(program_sha256(SOURCE), cell, rest_pose=POSE, version=VERSION)
    assert not (cell.registry / "caap" / "passes.jsonl").exists()
