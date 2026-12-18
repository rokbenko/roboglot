"""Programs on the policy server: `roboglot policy serve --policy program:PATH --robot NAME`
(`roboglot_caap.served`, served by `roboglot_lerobot.policy.server`).

Two halves. What the server does at its start holds on every system: the refusals, on the shape
of the flags, the files, the arm's cell and the passes of the check, and each runner's senses,
with the sandbox's own refusal in front of them all where it starts no program (Linux and macOS
for now). And the seam itself, on Windows, where the sandbox starts a program: a program plays
through the real server and its real client to the suite's fake arm on the wall's clock, each
segment ends as the runner's record says, the server says how each episode ended, and no answer
of the runner takes longer than `ANSWER_S`. Those tests skip elsewhere with the host's own
refusal (`tests/caap_helpers.py`), and run alone on CI, since they hold a margin on the wall's
clock.

Every cell is the cell tests' whole cell (`tests/test_caap_cell.py`) on CaaP's own chain, in the
test's own registry, at the fastest speeds a cell may give, so a move takes no longer on the
wall's clock than it has to. Every pass is written by the check's own writer (`record_pass`), and
one by the check itself (`roboglot_caap.check`), so nothing here vouches for a program in a way
the check would not. The arm's senses are a test's `Table`, handed in through the one seam the
server takes them by (`served.arm_senses`), but in the two tests of the cell's own (`CellSenses`),
which the check plays a program with: that each runner has its own, and that a program the check
passed plays through the server with them, as on the arm.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import importlib.metadata
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import roboglot_lerobot.source
from roboglot import cli
from roboglot.cli import app
from roboglot.glotfile.schema import DEFAULT_SEGMENT_S
from roboglot.registry import Registry, RegistryError, check_name
from roboglot_caap import served
from roboglot_caap.cell import (
    Cell,
    CellSenses,
    cap_speed,
    load_cell,
    pose_said,
    registered_rest_pose,
)
from roboglot_caap.cell import read as cell_read
from roboglot_caap.passes import (
    ArmCode,
    arm_code,
    caap_version,
    latest_pass,
    passes_path,
    program_sha256,
    record_pass,
)
from roboglot_caap.runner import barrier
from roboglot_caap.runner.policy_host import sandbox_refusal
from roboglot_caap.runner.program import EpisodeRecord, ProgramRunner
from roboglot_caap.so101.skills import DEFAULT_POSES, cube_task
from roboglot_caap.so101.types import JOINTS
from roboglot_lerobot import LeRobotAdapter
from roboglot_lerobot.mock import REST
from roboglot_lerobot.policy import protocol as wire
from roboglot_lerobot.policy import server as S
from roboglot_lerobot.policy.client import RemoteRunner
from roboglot_lerobot.policy.fit import PolicyMisfit
from roboglot_lerobot.policy.runner import Observation
from roboglot_lerobot.real import LeRobotReal
from roboglot_lerobot.verbs import SegmentEnd
from tests.caap_helpers import skip_where_the_host_refuses
from tests.conftest import plain_text
from tests.test_caap_cell import ARM, ROBOT, _cell, _on_table, _registry, _write
from tests.test_caap_runner import ListedHost, Table
from tests.test_lerobot_adapter import REWIRED, FakeArm, FakeBus, FakeCalibration, built_arm
from tests.test_policy_contract import TOKEN
from tests.test_policy_loop import _do, _segment_end

runner = CliRunner()

ANSWER_S = 3.0
"""The longest any answer of the runner may take on the wall's clock, through the server."""
HOME = DEFAULT_POSES["home"]
OUT = (0.22, -0.08, 0.10)
"""A tip position inside the cell's box, which the planner reaches from home in two seconds."""
SEGMENT_S = 30.0
"""The segment a pass here says its dry run was checked against, unless a test gives another."""
FAST = {"arm_deg_s": cap_speed(), "gripper_per_s": cap_speed()}
WIDE = 300
"""The terminal's width for a command whose rows carry a sha256, so none is folded."""
GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "policies.md"

MOVE_AND_BACK = """
PARAMS = {"t": 2.0}

def run(s):
    s.mark("out")
    if not s.move_to(0.22, -0.08, 0.10, 0.0, PARAMS["t"]):
        return "failed: the move out was refused"
    s.mark("back")
    s.go_home(PARAMS["t"])
    return "done"
"""

LOOKS = """
PARAMS = {"t": 2.0}

def run(s):
    s.mark("look")
    if not s.look(PARAMS["t"]):
        return "failed: no cube was seen"
    s.mark("back")
    s.go_home(PARAMS["t"])
    return "done"
"""

SEES = """
PARAMS = {"t": 2.0}

def run(s):
    s.mark("look")
    if not s.look(PARAMS["t"]):
        return "failed: no cube was seen"
    x, y, yaw = s.detect_cube()
    s.log("cube at " + str(x) + " " + str(y))
    s.mark("back")
    s.go_home(PARAMS["t"])
    return "done"
"""

WAITS = """
PARAMS = {"n": 100}

def run(s):
    for _ in range(PARAMS["n"]):
        s.open_gripper()
    return "done"
"""

FAILS = """
PARAMS = {"t": 2.0}

def run(s):
    if not s.move_to(0.22, -0.08, 0.10, 0.0, PARAMS["t"]):
        return "failed: the move out was refused"
    return "failed: the cube was not where it was"
"""

RAISES = """
PARAMS = {"t": 2.0}

def run(s):
    if not s.move_to(0.22, -0.08, 0.10, 0.0, PARAMS["t"]):
        return "failed: the move out was refused"
    raise ValueError("the cube is not where it was")
"""

BACK_AND_FORTH = """
PARAMS = {"t": 2.0, "n": 10}

def run(s):
    for _ in range(PARAMS["n"]):
        if not s.move_to(0.22, -0.08, 0.10, 0.0, PARAMS["t"]):
            return "failed: the move out was refused"
        s.go_home(PARAMS["t"])
    return "done"
"""

DONE = "PARAMS = {}\n\ndef run(s):\n    s.mark('here')\n    return 'done'\n"
EDITED = "PARAMS = {}\n\ndef run(s):\n    return 'failed: the edited text ran'\n"


# ── the arm, the cell and the passes ────────────────────────────────────────────────────


def _text(path: Path, text: str | bytes) -> Path:
    if isinstance(text, bytes):
        path.write_bytes(text)
        return path
    with open(path, "w", encoding="utf-8", newline="") as out:
        out.write(text)
    return path


def _arm_cell(**changes: Any) -> dict[str, Any]:
    """The cell tests' whole cell on CaaP's own chain, every sign 1 and every offset and the tool's
    0, its spots placed by that chain, at the fastest speeds a cell may give, and a cube's yaw
    period, so the jaws end a move where the wrist turns least: from CaaP's home pose the planner
    reaches the moves the runner's own tests make, in about the time they take."""
    kin = cell_read.tip_kinematics((1.0,) * len(ARM), (0.0,) * len(ARM), (0.0, 0.0, 0.0))
    whole: dict[str, Any] = {
        "speeds": FAST,
        "yaw_period_deg": 90.0,
        "chain": {joint: {"sign": 1.0, "offset_deg": 0.0} for joint in ARM},
        "tool_offset_m": [0.0, 0.0, 0.0],
        "spots": {
            "cube": {"joints": _on_table(kin, 0.25, 0.05), "object_m": 0.03},
            "bowl": {"joints": _on_table(kin, 0.22, -0.08)},
        },
    }
    return _cell(**{**whole, **changes})


def _ready(
    tmp_path: Path,
    programs: Mapping[str, str],
    *,
    passed: Sequence[str] | None = None,
    segment_s: float = SEGMENT_S,
    folder: str = "programs",
    **entry: Any,
) -> tuple[Path, Path]:
    """A registry with the arm, as `entry` adds to it, and its whole cell, a folder of `programs`
    by name, and a pass of each of `passed` (all of them unless given) against a segment of
    `segment_s`."""
    base = _registry(tmp_path / "registry", **entry)
    _write(base, _arm_cell())
    where = tmp_path / folder
    where.mkdir()
    for name, text in programs.items():
        _text(where / f"{name}.py", text)
    cell = load_cell(ROBOT, registry_dir=base)
    for name in programs if passed is None else passed:
        _pass(cell, name, programs[name], segment_s=segment_s)
    return base, where


def _pass(
    cell: Cell, name: str, text: str | bytes, *, segment_s: float = SEGMENT_S, **kw: Any
) -> None:
    """A pass of `text` on `cell` against a segment of `segment_s`, by the check's own writer,
    from the arm's rest pose as the registry records it now, as the check plays it, unless `kw`
    gives another: the one place this file writes passes but one, the test that plays a program
    the check itself passed, so a change to the record is one edit here."""
    kw.setdefault("rest_pose", registered_rest_pose(cell.robot, cell.registry))
    record_pass(
        cell,
        program=f"{name}.py",
        program_sha256=program_sha256(text),
        segment_s=segment_s,
        summary={},
        **kw,
    )


def _loaded(name: str, text: str | bytes, cell: Cell) -> str:
    """The line of what the server loaded for the program `name` of `text`, passed on `cell`:
    each sha256 cut to `served.HASH_CHARS`."""
    cut = served.HASH_CHARS
    return (
        f"{name}.py sha256:{program_sha256(text)[:cut]}, passed on {cell.robot}'s cell "
        f"sha256:{cell.sha256[:cut]}"
    )


def _options(base: Path, where: Path | str, **kw: Any) -> S.ServeOptions:
    return S.ServeOptions(policy=f"program:{where}", robot=ROBOT, registry_dir=str(base), **kw)


def _refused(options: S.ServeOptions) -> str:
    """Why `roboglot policy serve` with `options` does not start, as one line."""
    with pytest.raises(S.ServeRefused) as refused:
        S.served_policy(options)
    return " ".join(str(refused.value).split())


@pytest.fixture
def anywhere(monkeypatch: pytest.MonkeyPatch) -> Table:
    """The gates after the sandbox's, on every system: its refusal taken away, which on Windows
    takes nothing away, and the arm's senses a test's `Table`, through the seam."""
    monkeypatch.setattr(served, "sandbox_refusal", lambda platform=None: None)
    table = Table()
    monkeypatch.setattr(served, "arm_senses", lambda cell: table)
    return table


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch) -> Table:
    """Where the sandbox starts a program (Windows), with the arm's senses a test's `Table`, and
    elsewhere a skip with the host's own refusal (`skip_where_the_host_refuses`)."""
    skip_where_the_host_refuses()
    table = Table()
    monkeypatch.setattr(served, "arm_senses", lambda cell: table)
    return table


def _arm(narrow: Mapping[str, float] | None = None) -> FakeArm:
    """The suite's fake arm with the cell's travel, each joint's calibration centred on zero as
    LeRobot centres every calibrated travel, so each gets the wider of the cell's two ends,
    unless `narrow` gives it a half-span of its own in degrees; on the `REWIRED` motor table, at
    home."""
    arm = FakeArm(camera=False)
    travel = _arm_cell()["travel"]
    for joint in ARM:
        low, high = travel[joint]
        half = (narrow or {}).get(joint, max(abs(low), abs(high)))
        arm.calibration[joint] = FakeCalibration(2 * half)
    arm.bus = FakeBus(arm, {joint: SimpleNamespace(id=n) for joint, n in REWIRED.items()})
    arm.positions.update(dict(zip(JOINTS, HOME, strict=True)))
    return arm


def _tips(arm: FakeArm, cell: Cell) -> list[tuple[float, float, float]]:
    """Where the cell's chain put the tip at each send, in metres."""
    kin = cell.kinematics()
    return [tuple(kin.fk({j: p[j] for j in JOINTS[:5]})[:3]) for p in arm.trail]


def _at_home(arm: FakeArm) -> bool:
    return all(
        math.isclose(arm.positions[j], v, abs_tol=1e-6)
        for j, v in zip(JOINTS[:5], HOME, strict=False)
    )


# ── the seam: the real server, its real client and the fake arm, on the wall's clock ─────


@dataclass
class Seam:
    """A server of programs on loopback, what it said as each episode ended, and how long each
    of the runner's answers took on the wall's clock."""

    programs: served.ServedPrograms
    info: wire.PolicyInfo
    app: S.PolicyServer
    http: Any
    lines: list[str]
    answers: list[float]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.http.server_address[1]}"

    def record(self, name: str, *, within: float = 30.0) -> EpisodeRecord:
        """The latest record of the program `name` once its episode's threads have ended."""
        program = self.programs.runners[name]
        assert program.join(within), f"{name}'s episode outlived {within:g} s"
        record = program.episode
        assert record is not None and record.finished, record
        return record

    def said(self, name: str, record: EpisodeRecord) -> str:
        """The line the server says once `record`'s episode of `name` is over."""
        (program,) = [p for p in self.programs.programs if p.name == name]
        return served.episode_line(program, record)


@contextlib.contextmanager
def serving(options: S.ServeOptions) -> Iterator[Seam]:
    """`roboglot policy serve` with `options`, on loopback with a token, each answer of its
    runner timed, and every program's episode ended after."""
    lines: list[str] = []
    built, info = S.served_policy(options, say=lines.append)
    assert isinstance(built, served.ServedPrograms)
    answers: list[float] = []
    ask = built.next_chunk

    def timed(observation: Observation, sent: Mapping[str, float]) -> Any:
        began = time.perf_counter()
        try:
            return ask(observation, sent)
        finally:
            answers.append(time.perf_counter() - began)

    built.next_chunk = timed  # type: ignore[method-assign]
    app_ = S.PolicyServer(built, info, TOKEN)
    http = S.serve(app_, "127.0.0.1", 0)
    try:
        yield Seam(built, info, app_, http, lines, answers)
    finally:
        http.shutdown()
        http.server_close()
        app_.close()
        for program in built.runners.values():
            assert program.join(30.0), "an episode's threads outlived the server"


@contextlib.asynccontextmanager
async def _connected(seam: Seam, arm: FakeArm | None = None) -> AsyncIterator[LeRobotReal]:
    """The real backend over `arm`, its policy the server behind the real client, on the wall's
    clock, one chunk at a time, connected."""
    client = RemoteRunner(seam.url, token=TOKEN, motors=JOINTS)
    transport = LeRobotReal(
        "COM5", robot=arm if arm is not None else _arm(), policy=client, async_chunks=False
    )
    adapter = LeRobotAdapter(transport)
    await adapter.connect()
    try:
        yield transport
    finally:
        await adapter.close()


async def _play(
    seam: Seam, instruction: str, *, max_s: float, arm: FakeArm | None = None
) -> tuple[SegmentEnd, FakeArm]:
    """One `manipulate` segment told `instruction`, and how it ended."""
    arm = arm if arm is not None else _arm()
    async with _connected(seam, arm) as transport:
        ended = await _segment_end(transport, max_s=max_s, told=instruction)
    return ended, arm


def _answered_in_time(seam: Seam) -> None:
    assert seam.answers and max(seam.answers) <= ANSWER_S, seam.answers


@pytest.mark.serial
async def test_a_program_moves_out_and_back_through_the_server_and_its_done_ends_it(
    tmp_path: Path, sandbox: Table
) -> None:
    base, folder = _ready(tmp_path, {"move_and_back": MOVE_AND_BACK})
    cell = load_cell(ROBOT, registry_dir=base)
    with serving(_options(base, folder)) as seam:
        ended, arm = await _play(seam, "move_and_back", max_s=SEGMENT_S)
        record = seam.record("move_and_back")
    assert ended.how == "chunks", ended.reason
    assert record.ending == "done" and record.returned == "done", record
    assert set(record.marks) == {"out", "back"} and record.chunks == 2, record
    assert record.sha256 == program_sha256(MOVE_AND_BACK)
    assert min(math.dist(tip, OUT) for tip in _tips(arm, cell)) < 1e-3
    assert _at_home(arm), arm.positions
    assert seam.lines == [
        f"move_and_back.py finished (done) after {record.arm_s:.1f} s of the arm's time: the "
        "program returned done"
    ]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_program_that_asks_the_world_holds_the_arm_while_it_is_answered(
    tmp_path: Path, sandbox: Table
) -> None:
    """A pause: the program looks for the cube, and while the arm settles at the look pose and the
    senses answer, the runner answers with holds, empty chunks, each at once. The senses are
    asked once, with the arm where the look pose put it."""
    base, folder = _ready(tmp_path, {"looks": LOOKS})
    with serving(_options(base, folder)) as seam:
        ended, arm = await _play(seam, "looks", max_s=SEGMENT_S)
        record = seam.record("looks")
    assert ended.how == "chunks", ended.reason
    assert record.ending == "done" and record.holds > 0, record
    assert set(record.marks) == {"look", "back"}, record
    ((asked, reading),) = sandbox.calls
    look = dict(zip(JOINTS, DEFAULT_POSES["look"], strict=True))
    assert asked == "detect_cube", sandbox.calls
    assert all(math.isclose(reading.joints[j], look[j], abs_tol=1e-3) for j in ARM), reading
    assert _at_home(arm), arm.positions
    assert seam.lines == [seam.said("looks", record)], seam.lines
    assert "looks.py finished (done) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_program_the_check_passed_plays_through_the_server_with_the_cell_s_senses(
    tmp_path: Path,
) -> None:
    """End to end but for the arm itself: `roboglot caap check` plays a program on the cell and
    records its pass, the server finds that pass, by the roboglot-caap it read once at its start,
    and serves the program with the cell's senses (`CellSenses`), the ones the check played it
    with. Through the real client and loop, the fake arm goes to the look pose, the cube the
    program sees is the cell's detection spot, and the program finishes."""
    skip_where_the_host_refuses()
    base = _registry(tmp_path / "registry")
    _write(base, _arm_cell())
    folder = tmp_path / "programs"
    folder.mkdir()
    path = _text(folder / "sees.py", SEES)
    argv = ["caap", "check", str(path), "--robot", ROBOT, "--registry-dir", str(base)]
    # the check runs its own event loop, so it gets a thread of its own
    checked = await asyncio.to_thread(runner.invoke, app, argv, env={"COLUMNS": str(WIDE)})
    assert checked.exit_code == 0, checked.output
    cell = load_cell(ROBOT, registry_dir=base)
    found = latest_pass(program_sha256(SEES), cell, rest_pose=None)
    assert found is not None and found.segment_s == DEFAULT_SEGMENT_S, found
    with serving(_options(base, folder)) as seam:
        assert isinstance(seam.programs.runners["sees"].senses, CellSenses)
        ended, arm = await _play(seam, "sees", max_s=found.segment_s)
        record = seam.record("sees")
    assert ended.how == "chunks", ended.reason
    assert record.ending == "done" and set(record.marks) == {"look", "back"}, record
    spot = cell.detection
    assert any(line.endswith(f"] cube at {spot.x} {spot.y}") for line in record.log), record.log
    assert _at_home(arm), arm.positions
    assert seam.lines == [seam.said("sees", record)], seam.lines
    assert "sees.py finished (done) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_program_that_holds_the_arm_too_long_is_ended_before_the_loop_starves(
    tmp_path: Path, sandbox: Table
) -> None:
    base, folder = _ready(tmp_path, {"waits": WAITS})
    with serving(_options(base, folder)) as seam:
        ended, arm = await _play(seam, "waits", max_s=SEGMENT_S)
        record = seam.record("waits")
    assert ended.how == "error", ended.reason
    assert record.ending == "still" and record.reason in ended.reason, (record, ended.reason)
    assert "nothing to send for 4 s" in record.reason, record
    assert record.chunks == 0 and record.holds > 0 and _at_home(arm), record
    assert seam.lines == [seam.said("waits", record)]
    assert "waits.py did not finish (still) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
@pytest.mark.parametrize(
    ("text", "ending", "reason"),
    [
        (
            FAILS,
            "failed",
            "the program returned 'failed: the cube was not where it was', not 'done'",
        ),
        (RAISES, "raised", "the program raised ValueError: the cube is not where it was"),
    ],
    ids=["failed", "raised"],
)
async def test_a_program_that_fails_ends_its_segment_with_the_runner_s_reason(
    tmp_path: Path, sandbox: Table, text: str, ending: str, reason: str
) -> None:
    base, folder = _ready(tmp_path, {"fails": text})
    cell = load_cell(ROBOT, registry_dir=base)
    with serving(_options(base, folder)) as seam:
        ended, arm = await _play(seam, "fails", max_s=SEGMENT_S)
        record = seam.record("fails")
    assert ended.how == "error", ended.reason
    assert record.ending == ending and record.reason == reason, record
    assert f"the policy raised ProgramError: {reason}" in ended.reason, ended.reason
    assert min(math.dist(tip, OUT) for tip in _tips(arm, cell)) < 1e-3, "the move did not play"
    assert seam.lines == [seam.said("fails", record)]
    assert f"fails.py did not finish ({ending}) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_program_runs_with_the_arm_s_time_of_the_segment_its_pass_was_checked_against(
    tmp_path: Path, sandbox: Table
) -> None:
    """A time-out in the program's own clock: a pass checked against a segment of 3 s gives the
    program 3 s of the arm's time, and it is ended at the first request past them."""
    budget = 3.0
    base, folder = _ready(tmp_path, {"back_and_forth": BACK_AND_FORTH}, segment_s=budget)
    with serving(_options(base, folder)) as seam:
        assert seam.programs.runners["back_and_forth"].budget_s == budget
        ended, _ = await _play(seam, "back_and_forth", max_s=SEGMENT_S)
        record = seam.record("back_and_forth")
    assert ended.how == "error", ended.reason
    assert record.ending == "time", record
    assert f"the program ran out of its {budget:g} s of the arm's time" in ended.reason
    assert budget < record.arm_s <= budget + 0.5, record
    assert seam.lines == [seam.said("back_and_forth", record)]
    assert "back_and_forth.py did not finish (time) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_segment_shorter_than_the_program_is_ok_and_the_server_says_it_did_not_finish(
    tmp_path: Path, sandbox: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A time-out in the arm's clock: `manipulate` ends on its time and is ok whether the program
    finished or not, so the server's line is what says the program was cut, once the runner
    sees the loop has stopped asking (`UNASKED_S`, cut short here). The two moves take 4 s and
    the segment 3, so it ends in one of them, with seconds to spare for the sandbox's child to
    start on a slow machine."""
    monkeypatch.setattr(barrier, "UNASKED_S", 0.5)
    base, folder = _ready(tmp_path, {"move_and_back": MOVE_AND_BACK})
    with serving(_options(base, folder)) as seam:
        ended, arm = await _play(seam, "move_and_back", max_s=3.0)
        record = seam.record("move_and_back")
    assert ended.how == "time", ended.reason
    assert record.ending == "unasked", record
    assert "its segment had ended, with the program still running" in record.reason, record
    assert not _at_home(arm), "the arm moved out, and its segment ended before it was home"
    assert seam.lines == [seam.said("move_and_back", record)]
    assert "move_and_back.py did not finish (unasked) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_goal_past_a_joint_s_travel_is_the_loop_s_to_end_and_the_server_says_so(
    tmp_path: Path, sandbox: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cell's travel is wider than this arm's on its shoulder's pan, so the move out drives
    the pan past its end. The runner leaves a clipped goal to the loop's own guard, which ends
    the segment once the goal has stayed past for a second, and the program left waiting is
    ended when the loop asks no more."""
    monkeypatch.setattr(barrier, "UNASKED_S", 0.5)
    base, folder = _ready(tmp_path, {"move_and_back": MOVE_AND_BACK})
    with serving(_options(base, folder)) as seam:
        ended, arm = await _play(
            seam, "move_and_back", max_s=SEGMENT_S, arm=_arm(narrow={"shoulder_pan": 5.0})
        )
        record = seam.record("move_and_back")
    assert ended.how == "guard", ended.reason
    assert "the policy's goal for shoulder_pan stayed past the travel" in ended.reason
    assert record.ending == "unasked", record
    # the arm went no further than its own travel, which its encoder's ticks round
    assert max(abs(at["shoulder_pan"]) for at in arm.trail) <= 5.0 + 360 / 4096, arm.trail
    assert seam.lines == [seam.said("move_and_back", record)]
    assert "move_and_back.py did not finish (unasked) after" in seam.lines[0]
    _answered_in_time(seam)


@pytest.mark.serial
async def test_a_file_changed_after_the_start_is_not_what_runs(
    tmp_path: Path, sandbox: Table
) -> None:
    base, folder = _ready(tmp_path, {"here": DONE})
    cell = load_cell(ROBOT, registry_dir=base)
    _pass(cell, "here", EDITED)
    with serving(_options(base, folder)) as seam:
        _text(folder / "here.py", EDITED)
        ended, _ = await _play(seam, "here", max_s=SEGMENT_S)
        record = seam.record("here")
    assert ended.how == "chunks", ended.reason
    assert record.returned == "done" and record.marks.keys() == {"here"}, record
    assert record.sha256 == program_sha256(DONE) != program_sha256(EDITED)
    assert seam.info.loaded == [_loaded("here", DONE, cell)]


@pytest.mark.serial
async def test_the_instruction_names_the_program_a_segment_runs(
    tmp_path: Path, sandbox: Table
) -> None:
    """Two programs: a segment runs the one its instruction names, and one that names neither is
    refused before the arm moves, with the names there are. Refused as the arm's first segment
    or between two, it leaves the arm's next segment to run at once, with no session of its own
    to wait out."""
    base, folder = _ready(tmp_path, {"move_and_back": MOVE_AND_BACK, "here": DONE})
    arm = _arm()
    with serving(_options(base, folder)) as seam:
        async with _connected(seam, arm) as transport:
            before = await transport.send_intent(_do("manipulate", SEGMENT_S, told="pick_up"))
            first = await _segment_end(transport, max_s=SEGMENT_S, told="here")
            between = await transport.send_intent(_do("manipulate", SEGMENT_S, told="pick_up"))
            second = await _segment_end(transport, max_s=SEGMENT_S, told="move_and_back")
        here, moved = seam.record("here"), seam.record("move_and_back")
    assert first.how == second.how == "chunks", (first.reason, second.reason)
    assert here.instruction == "here" and here.returned == "done", here
    assert moved.instruction == "move_and_back" and moved.ending == "done", moved
    for ack in (before, between):
        assert not ack.accepted, "a segment started for an instruction that names no program"
        said = " ".join(ack.reason.split())
        assert "the programs here are here and move_and_back" in said, said
        assert "which 'pick_up' does not" in said, said
    assert _at_home(arm) and len(seam.lines) == 2, seam.lines


TASK = """---
glot: 4
name: move-and-back
description: Move the arm out and back.
verbs:
  allow: [manipulate, report_state, stop]
  confirm: [manipulate]
success: [the arm is back home]
policy:
  instructions: [move_and_back]
  segment_s: 30
---
Move the arm out and back.
"""

FROM_ANYWHERE = """
PARAMS = {"t": 2.0}

def run(s):
    s.go_home(PARAMS["t"])
    s.mark("out")
    if not s.move_to(0.22, -0.08, 0.10, 0.0, PARAMS["t"]):
        return "failed: the move out was refused"
    s.mark("back")
    s.go_home(PARAMS["t"])
    return "done"
"""
"""`MOVE_AND_BACK` from wherever the arm is: a run folds the arm to its rest pose before its first
segment, and a program starts where its segment finds the arm."""


@pytest.mark.serial
def test_a_task_file_the_policy_flies_plays_the_program_and_the_run_s_record_names_its_code(
    tmp_path: Path, sandbox: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The brief's two windows: `roboglot policy serve --policy program:programs --robot arm-01`,
    and `roboglot run TASK --robot arm-01 --controller vla --policy-url ... --no-async-chunks` on
    the same registered arm, here the suite's fake one. The task file's instruction names the
    program, the person says yes to the segment and that the arm did it, and the run's record
    keeps the program's file and sha256 as what the server loaded."""
    rest = {joint: angle for joint, angle in REST.items() if joint != "gripper"}
    base, folder = _ready(tmp_path, {"move_and_back": FROM_ANYWHERE}, rest_pose=rest)
    monkeypatch.setenv("ROBOGLOT_REGISTRY_DIR", str(base))
    built_arm(monkeypatch, _arm())
    asked: list[str] = []

    def terminal(question: str) -> bool:
        asked.append(question)
        return True

    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    monkeypatch.setattr(cli, "_ask", terminal)
    task = _text(tmp_path / "move_and_back.glot", TASK)
    runs = tmp_path / "runs"
    flown = ["--controller", "vla", "--no-async-chunks", "--no-memory", "--runs-dir", str(runs)]
    with serving(_options(base, folder)) as seam:
        served_at = ["--policy-url", seam.url, "--policy-token", TOKEN]
        result = runner.invoke(app, ["run", str(task), "--robot", ROBOT, *served_at, *flown])
        record = seam.record("move_and_back")
    assert result.exit_code == 0, result.output
    assert asked[-2:] == ["run manipulate(instruction='move_and_back')?", "Did the arm do it?"]
    assert record.ending == "done" and set(record.marks) == {"out", "back"}, record
    (run_dir,) = runs.iterdir()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    block = summary["policy"]
    assert block["policy"] == "program:programs" and block["segments"] == 1, block
    cell = load_cell(ROBOT, registry_dir=base)
    assert block["loaded"] == [_loaded("move_and_back", FROM_ANYWHERE, cell)], block
    assert seam.lines == [seam.said("move_and_back", record)]
    assert "move_and_back.py finished (done)" in seam.lines[0]
    _answered_in_time(seam)


# ── a server started again on other code ───────────────────────────────────────────────


@pytest.mark.parametrize("again_on", ["an-edited-file", "a-cell-measured-again"])
def test_a_server_started_again_on_other_code_or_another_cell_starts_no_segment(
    tmp_path: Path, anywhere: Table, again_on: str
) -> None:
    """The file, its sha256 and the cell it passed on are in what the server says it loaded,
    which the client holds every reset to. A server started again on the same port after the
    file was edited and passed again, or after the cell was measured again and the file passed
    on it, serves a policy of the same name, which the arm was not connected to."""
    base, folder = _ready(tmp_path, {"here": DONE})
    options = _options(base, folder)
    with serving(options) as seam:
        client = RemoteRunner(seam.url, token=TOKEN, motors=JOINTS)
        try:
            client.fit_arm(JOINTS, (), {joint: (-180.0, 180.0) for joint in JOINTS}, 0.0)
            if again_on == "an-edited-file":
                text = EDITED
                _text(folder / "here.py", text)
            else:
                text = DONE
                _write(base, _arm_cell(speeds={"arm_deg_s": 30.0, "gripper_per_s": 30.0}))
            cell = load_cell(ROBOT, registry_dir=base)
            _pass(cell, "here", text)
            again, info = S.served_policy(options)
            try:
                assert info.policy == seam.info.policy == "program:programs"
                assert info.loaded == [_loaded("here", text, cell)] != seam.info.loaded
                seam.app.info = info
                with pytest.raises(PolicyMisfit, match="Connect the arm again") as refused:
                    client.reset("here")
            finally:
                again.close()
        finally:
            client.close()
    said = str(refused.value)
    assert "is program:programs as before, but has loaded something else" in said, said
    assert seam.programs.runners["here"].episode is None, "a segment started"


# ── what the server reads at its start ──────────────────────────────────────────────────


def test_each_file_is_read_once_and_its_text_kept_from_the_start(
    tmp_path: Path, anywhere: Table
) -> None:
    """Read once, named by hash: the text and the sha256 of each program are what they were at
    the start, after its file is edited and after it is gone, and the hash is CaaP's, of the
    text with its byte-order mark dropped and its line endings made LF, which is what runs."""
    crlf = ("\ufeff" + DONE.replace("\n", "\r\n")).encode("utf-8")
    base, folder = _ready(tmp_path, {"here": DONE, "there": DONE})
    cell = load_cell(ROBOT, registry_dir=base)
    _text(folder / "there.py", crlf)
    with serving(_options(base, folder)) as seam:
        _text(folder / "here.py", EDITED)
        (folder / "there.py").unlink()
        for name in ("here", "there"):
            program = seam.programs.runners[name]
            assert program.source == DONE and program.sha256 == program_sha256(DONE)
        assert seam.info.loaded == [_loaded("here", DONE, cell), _loaded("there", crlf, cell)]
    assert program_sha256(crlf) == program_sha256(DONE)


def test_the_start_says_the_cell_and_each_program_with_its_hash_and_its_pass_s_segment(
    tmp_path: Path, anywhere: Table
) -> None:
    """And the rest pose, the roboglot-caap, roboglot-lerobot and LeRobot every pass is held to,
    which what the server loaded has no room for: the record's line a program keeps the start of
    the two sha256s alone. The rest pose's row says where the registry records none, and
    LeRobot's where it is not installed."""
    base, folder = _ready(tmp_path, {"here": DONE}, segment_s=12.5)
    cell = load_cell(ROBOT, registry_dir=base)
    _text(folder / "there.py", MOVE_AND_BACK)
    _pass(cell, "there", MOVE_AND_BACK)
    under = arm_code()
    built, info = S.served_policy(_options(base, folder))
    try:
        assert isinstance(built, served.ServedPrograms)
        assert built.start_rows == (
            ("cell", f"{ROBOT}'s, {cell.path}, sha256:{cell.sha256}"),
            ("rest pose", "none recorded"),
            ("roboglot-caap", caap_version()),
            ("roboglot-lerobot", under.roboglot_lerobot),
            ("lerobot", "not installed" if under.lerobot is None else under.lerobot),
            (
                "program",
                f"here.py sha256:{program_sha256(DONE)}, passed roboglot caap check on {ROBOT}'s "
                "cell against a segment of 12.5 s",
            ),
            (
                "program",
                f"there.py sha256:{program_sha256(MOVE_AND_BACK)}, passed roboglot caap check on "
                f"{ROBOT}'s cell against a segment of 30 s",
            ),
        )
        assert built.loaded == [_loaded("here", DONE, cell), _loaded("there", MOVE_AND_BACK, cell)]
        assert built.loaded[0] == (
            f"here.py sha256:{program_sha256(DONE)[:16]}, passed on arm-01's cell "
            f"sha256:{cell.sha256[:16]}"
        )
        assert built.runners["here"].budget_s == 12.5 and built.runners["there"].budget_s == 30
    finally:
        built.close()
    assert info.policy == "program:programs" and info.n_action_steps == wire.MAX_CHUNK
    assert info.latency_s == 0 and info.cameras == {} and info.rate_hz == 10


def test_the_guide_s_longest_wait_for_a_run_turned_away_is_a_program_server_s_lease(
    tmp_path: Path, anywhere: Table
) -> None:
    """The guide tells a run turned away by a live session first to start the server again,
    then the longest it waits, which is the lease a program server holds a session for, from
    what the server says of itself (`session_lease_s`): a change to either moves the guide."""
    base, folder = _ready(tmp_path, {"here": DONE})
    built, info = S.served_policy(_options(base, folder))
    built.close()
    guide = GUIDE.read_text(encoding="utf-8").split("\n## A program of your own\n", 1)[1]
    section = " ".join(guide.split("\n## ", 1)[0].split())
    first = r"stop the server with Ctrl-C and start it again, or wait up to (\d+) s\."
    said = re.search(first, section)
    assert said is not None, section
    assert int(said.group(1)) == math.ceil(S.session_lease_s(info))


def test_eight_programs_are_served_and_nine_are_refused(tmp_path: Path, anywhere: Table) -> None:
    names = [f"p{n}" for n in range(served.MAX_PROGRAMS + 1)]
    base, folder = _ready(tmp_path, dict.fromkeys(names[:-1], DONE))
    built, info = S.served_policy(_options(base, folder))
    built.close()
    assert len(info.loaded) == wire.MAX_LOADED == served.MAX_PROGRAMS
    _text(folder / f"{names[-1]}.py", DONE)
    said = _refused(_options(base, folder))
    assert f"{folder} holds 9 programs, and a server serves at most 8" in said, said


@pytest.mark.parametrize(
    ("stem", "rule"),
    [
        ("pick-up", served.NAME_RULE),
        ("2nd", served.NAME_RULE),
        ("pické", served.NAME_RULE),
        ("p" * (served.MAX_NAME_CHARS + 1), served.NAME_RULE),
        ("con", "is named for a device Windows keeps"),
        ("LPT1", "is named for a device Windows keeps"),
    ],
)
def test_a_program_is_named_by_its_file_and_a_name_that_breaks_the_rule_is_refused(
    tmp_path: Path, anywhere: Table, stem: str, rule: str
) -> None:
    """In a folder, a file with such a name is refused rather than left out, so no program meant
    to be served is missing without a word. A name Windows keeps for a device is refused before
    the file is looked at, so it is never made here: on Windows such a file is the device."""
    base, folder = _ready(tmp_path, {"here": DONE})
    if "device" in rule:
        path = folder / f"{stem}.py"
    else:
        _text(folder / f"{stem}.py", DONE)
        path = folder
    said = _refused(_options(base, path))
    assert rule in said and f"{stem}.py" in said, said


def test_hidden_files_folders_and_other_files_in_the_folder_are_not_programs(
    tmp_path: Path, anywhere: Table
) -> None:
    base, folder = _ready(tmp_path, {"here": DONE})
    _text(folder / ".hidden.py", EDITED)
    _text(folder / "notes.txt", "not a program")
    (folder / "sub.py").mkdir()
    built, info = S.served_policy(_options(base, folder))
    built.close()
    assert info.loaded == [_loaded("here", DONE, load_cell(ROBOT, registry_dir=base))]
    one, _ = S.served_policy(_options(base, folder / "here.py"))
    one.close()
    assert isinstance(one, served.ServedPrograms) and one.label == "here.py"


@pytest.mark.parametrize(
    ("where", "needle"),
    [
        ("nowhere", "there is no {path}: give a .py file, or a folder of them"),
        ("nowhere.py", "there is no {path}: give a .py file, or a folder of them"),
        ("notes.txt", "{path} is no program: a program is a .py file"),
        ("empty", "{path} holds no program: a program is a .py file"),
        ("programmé", "ends in a name the wire cannot say"),
        ("pro\ngrams", "ends in a name the wire cannot say"),
    ],
    ids=["nowhere", "nowhere.py", "notes.txt", "empty", "not-ascii", "a-newline"],
)
def test_a_path_that_names_no_program_is_refused(
    tmp_path: Path, anywhere: Table, where: str, needle: str
) -> None:
    base, _ = _ready(tmp_path, {"here": DONE})
    path = tmp_path / where
    if where == "notes.txt":
        _text(path, "PARAMS = {}\n")
    elif where == "empty":
        path.mkdir()
        (path / ".hidden.py").touch()
    said = _refused(_options(base, path))
    assert needle.format(path=path) in said, said


@pytest.mark.parametrize(
    ("look", "given", "denied"),
    [
        ("is_dir", "programs", "programs"),
        ("is_dir", "programs", "programs/here.py"),
        ("exists", "programs/here.py", "programs/here.py"),
    ],
    ids=["the-folder", "a-file-in-it", "the-file"],
)
def test_a_path_that_cannot_be_looked_at_is_refused_in_words(
    tmp_path: Path,
    anywhere: Table,
    monkeypatch: pytest.MonkeyPatch,
    look: str,
    given: str,
    denied: str,
) -> None:
    """A path whose reading is denied makes `is_dir` and `exists` raise, rather than say no, and
    the refusal names it, rather than a traceback."""
    base, _ = _ready(tmp_path, {"here": DONE})
    path = tmp_path / denied
    real = getattr(Path, look)

    def at(self: Path) -> bool:
        if self == path:
            raise PermissionError(13, "Permission denied", str(self))
        return bool(real(self))

    monkeypatch.setattr(Path, look, at)
    said = _refused(_options(base, tmp_path / given))
    assert said == f"{path} could not be read: Permission denied", said


def test_a_path_from_the_home_folder_is_served(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No shell expands a `~` after `program:`, so the server does, as it does the registry's."""
    base, _ = _ready(tmp_path, {"here": DONE})
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    built, info = S.served_policy(_options(base, "~/programs"))
    built.close()
    assert info.policy == "program:programs", info.policy
    assert info.loaded == [_loaded("here", DONE, load_cell(ROBOT, registry_dir=base))]


def test_what_the_server_loaded_fits_the_wire_with_the_longest_names(
    tmp_path: Path, anywhere: Table
) -> None:
    """A line of what the server loaded says a program's name and an arm's, and two sha256s cut
    short. With the longest name each may have it is still one the wire carries, and the start
    says both sha256s whole."""
    robot = "a"
    with contextlib.suppress(RegistryError):
        while check_name(robot + "a"):
            robot += "a"
    name = "p" * served.MAX_NAME_CHARS
    base = _registry(tmp_path / "registry", name=robot)
    _write(base, _arm_cell(robot=robot), robot=robot)
    folder = tmp_path / "programs"
    folder.mkdir()
    _text(folder / f"{name}.py", DONE)
    cell = load_cell(robot, registry_dir=base)
    _pass(cell, name, DONE)
    options = S.ServeOptions(policy=f"program:{folder}", robot=robot, registry_dir=str(base))
    built, info = S.served_policy(options)  # the wire's PolicyInfo holds each line to its limit
    built.close()
    assert isinstance(built, served.ServedPrograms)
    (line,) = info.loaded
    assert line == _loaded(name, DONE, cell) and len(line) <= wire.MAX_TEXT_CHARS, len(line)
    assert len(robot) > len(ROBOT) and len(robot) + len(name) > wire.MAX_TEXT_CHARS // 2
    (_, cell_row), _, _, _, _, (_, program_row) = built.start_rows
    assert cell.sha256 in cell_row and program_sha256(DONE) in program_row, built.start_rows


@pytest.mark.parametrize(
    ("content", "needle"),
    [
        (b"PARAMS = {}\n# caf\xe9\n", "is not UTF-8 text (byte 17 is not)"),
        ("#" * (served.MAX_FILE_BYTES + 1), "is longer than any program the sandbox runs"),
        ("import os\n\nPARAMS = {}\n\ndef run(s):\n    return 'done'\n", "fails the sandbox's"),
        (
            "PARAMS = {}\n\n" + "import os\n" * 60 + "\ndef run(s):\n    return 'done'\n",
            "line 5: `import os` is not allowed (only `import math`); and 57 more",
        ),
    ],
    ids=["not-utf-8", "too-long", "the-sandbox-s-check", "sixty-problems-counted"],
)
def test_a_file_the_sandbox_would_not_run_is_refused_before_the_cell_is_read(
    tmp_path: Path, anywhere: Table, content: str | bytes, needle: str
) -> None:
    """No registry here at all: the file is refused for what it is before the arm's cell or the
    passes are read, and their refusal would say less."""
    path = _text(tmp_path / "bad.py", content)
    said = _refused(_options(tmp_path / "no-registry", path))
    assert needle in said and str(path) in said, said


# ── the cell and the passes ─────────────────────────────────────────────────────────────


def test_no_cell_no_program(tmp_path: Path, anywhere: Table) -> None:
    path = _text(tmp_path / "here.py", DONE)
    nowhere = tmp_path / "nowhere"
    nowhere.mkdir()
    said = _refused(_options(nowhere, path))
    assert "a program runs on its arm's cell, and no robot called 'arm-01' is registered" in said
    base = _registry(tmp_path / "registry")
    said = _refused(_options(base, path))
    assert "a program runs on its arm's cell, and" in said and "no cell is here" in said, said
    assert "roboglot caap cell new --robot arm-01" in said, said


def test_a_program_with_no_pass_is_refused_with_the_command_that_gives_one(
    tmp_path: Path, anywhere: Table
) -> None:
    base, folder = _ready(
        tmp_path,
        {"here": DONE, "there": DONE + "\n", "yonder": EDITED},
        passed=["there"],
        folder="my programs",
    )
    said = _refused(_options(base, folder))
    version, under = caap_version(), arm_code()
    lerobot = "no lerobot installed" if under.lerobot is None else f"lerobot {under.lerobot}"
    assert said.startswith(
        f"here.py and yonder.py have not passed roboglot caap check on {ROBOT}'s cell as it is "
        f"now, with no rest pose recorded for {ROBOT}, by roboglot-caap {version} with "
        f"roboglot-lerobot {under.roboglot_lerobot} and {lerobot}, and a program reaches the arm "
        "only once it has: run "
    ), said
    registry = f'"{base}"' if " " in str(base) else str(base)
    for name in ("here", "yonder"):
        command = (
            f'roboglot caap check "{folder / f"{name}.py"}" --robot {ROBOT} --registry-dir '
            f"{registry} --task TASK"
        )
        assert command in said, said
    assert "there.py" not in said and said.endswith("TASK being the task file it will run under")


@pytest.mark.parametrize("other", ["cell", "hash", "version"])
def test_a_pass_for_another_cell_another_hash_or_another_version_opens_no_server(
    tmp_path: Path, anywhere: Table, other: str
) -> None:
    """Each pass is kept under the program's sha256, the cell's and the roboglot-caap that played
    it, and a pass that differs in any one of them is no pass for the server."""
    base, folder = _ready(tmp_path, {"here": DONE}, passed=[])
    cell = load_cell(ROBOT, registry_dir=base)
    if other == "cell":
        _pass(cell, "here", DONE)
        _write(base, _arm_cell(speeds={"arm_deg_s": 30.0, "gripper_per_s": 30.0}))
        assert load_cell(ROBOT, registry_dir=base).sha256 != cell.sha256
    elif other == "hash":
        _pass(cell, "here", DONE)
        _text(folder / "here.py", DONE.replace("here", "there"))
    else:
        _pass(cell, "here", DONE, version="0.0.1")
    said = _refused(_options(base, folder))
    assert said.startswith(
        "here.py has not passed roboglot caap check on arm-01's cell as it is now"
    ), said


SERVING = ArmCode(roboglot_lerobot="0.37.0+src.0123456789ab", lerobot="0.7.1")
"""The code under the arm a server reads at its start in the tests that make it up."""


@pytest.mark.parametrize(
    ("checked", "serving", "said"),
    [
        (
            replace(SERVING, roboglot_lerobot="0.37.0+src.ba9876543210"),
            SERVING,
            "with roboglot-lerobot 0.37.0+src.0123456789ab and lerobot 0.7.1, and",
        ),
        (
            replace(SERVING, lerobot="0.7.0"),
            SERVING,
            "with roboglot-lerobot 0.37.0+src.0123456789ab and lerobot 0.7.1, and",
        ),
        (
            replace(SERVING, lerobot=None),
            SERVING,
            "with roboglot-lerobot 0.37.0+src.0123456789ab and lerobot 0.7.1, and",
        ),
        (
            SERVING,
            replace(SERVING, lerobot=None),
            "with roboglot-lerobot 0.37.0+src.0123456789ab and no lerobot installed, and",
        ),
    ],
    ids=[
        "another roboglot-lerobot",
        "another lerobot",
        "checked without lerobot",
        "served without lerobot",
    ],
)
def test_a_pass_over_other_code_under_the_arm_opens_no_server(
    tmp_path: Path,
    anywhere: Table,
    monkeypatch: pytest.MonkeyPatch,
    checked: ArmCode,
    serving: ArmCode,
    said: str,
) -> None:
    """A pass names roboglot-lerobot's version and source and LeRobot's version as the check read
    them, and a server holds every pass to the ones it reads once at its start: a pass over other
    code under the arm opens no server, and the refusal names the code it is held to. A pass
    checked where LeRobot is not installed is none where it is, nor the reverse. A pass over the
    server's own code then opens it, with no other change. The code here is made up, so the check
    that roboglot-lerobot's is the source the process loaded is taken out (the test after the
    next)."""
    reads: list[ArmCode] = []

    def read() -> ArmCode:
        reads.append(serving)
        return serving

    monkeypatch.setattr(served, "arm_code", read)
    monkeypatch.setattr(served, "arm_loaded", lambda arm: True)
    base, folder = _ready(tmp_path, {"here": DONE}, passed=[])
    cell = load_cell(ROBOT, registry_dir=base)
    _pass(cell, "here", DONE, arm=checked)
    refused = _refused(_options(base, folder))
    assert refused.startswith(
        f"here.py has not passed roboglot caap check on {ROBOT}'s cell as it is now, with no rest "
        f"pose recorded for {ROBOT}, by roboglot-caap {caap_version()} {said}"
    ), refused
    assert reads == [serving], "read once, at the start"
    _pass(cell, "here", DONE, arm=serving)
    built, _ = S.served_policy(_options(base, folder))
    built.close()
    assert isinstance(built, served.ServedPrograms) and set(built.runners) == {"here"}


@pytest.mark.parametrize(
    "named",
    [("roboglot_lerobot", "lerobot"), ("rest_pose",)],
    ids=["the code under the arm", "the rest pose"],
)
def test_a_pass_written_before_the_record_named_the_code_under_the_arm_or_the_rest_pose_is_none(
    tmp_path: Path, anywhere: Table, named: tuple[str, ...]
) -> None:
    """A line of the record without roboglot-lerobot and LeRobot, or without the rest pose its
    check played from, vouches for nothing, as any line that is not a whole pass, though the arm
    here has no rest pose, which the line's missing one would read as: its program is refused
    with the command that gives a pass."""
    base, folder = _ready(tmp_path, {"here": DONE})
    record = passes_path(load_cell(ROBOT, registry_dir=base).registry)
    line = json.loads(record.read_bytes())
    assert set(named) <= set(line) and line["rest_pose"] is None, line
    before = {k: v for k, v in line.items() if k not in named}
    record.write_bytes(json.dumps(before).encode() + b"\n")
    said = _refused(_options(base, folder))
    unpassed = f"here.py has not passed roboglot caap check on {ROBOT}'s cell as it is now"
    assert said.startswith(unpassed) and "run roboglot caap check" in said, said


REST_POSE = {joint: float(angle) for joint, angle in REST.items() if joint != "gripper"}
"""A rest pose of the five body joints, as the mock arm rests."""


@pytest.mark.parametrize(
    ("checked", "recorded"),
    [
        (REST_POSE | {"elbow_flex": math.nextafter(REST_POSE["elbow_flex"], math.inf)}, REST_POSE),
        ({**REST_POSE, "gripper": 0.0}, REST_POSE),
        (None, REST_POSE),
        (REST_POSE, None),
    ],
    ids=["another pose", "a joint more", "checked with none", "served with none"],
)
def test_a_pass_from_another_rest_pose_opens_no_server(
    tmp_path: Path,
    anywhere: Table,
    checked: dict[str, float] | None,
    recorded: dict[str, float] | None,
) -> None:
    """A pass names the rest pose its check played from, and a server holds every pass to the
    arm's rest pose as the registry records it at its start, where a run starts the program: a
    pass from another, from none where the registry records one, or from one where it records
    none, opens no server, and the refusal names the pose it is held to. A pass from the
    registry's own then opens it, and the start says the pose."""
    rested = {} if recorded is None else {"rest_pose": recorded}
    base, folder = _ready(tmp_path, {"here": DONE}, passed=[], **rested)
    cell = load_cell(ROBOT, registry_dir=base)
    _pass(cell, "here", DONE, rest_pose=checked)
    said = _refused(_options(base, folder))
    held = (
        f"with no rest pose recorded for {ROBOT}"
        if recorded is None
        else f"from {ROBOT}'s rest pose as the registry records it now ({pose_said(recorded)})"
    )
    assert said.startswith(
        f"here.py has not passed roboglot caap check on {ROBOT}'s cell as it is now, {held}, by "
        "roboglot-caap "
    ), said
    _pass(cell, "here", DONE)
    built, _ = S.served_policy(_options(base, folder))
    built.close()
    assert isinstance(built, served.ServedPrograms) and set(built.runners) == {"here"}
    assert built.rest_pose == recorded
    shown = "none recorded" if recorded is None else pose_said(recorded)
    assert ("rest pose", shown) in built.start_rows, built.start_rows


UNREAD = {
    "in the registry's words": (
        cell_read.CellError(None, [cell_read.Problem("", "the registry could not be read")]),
        "the registry could not be read",
    ),
    "in the system's": (PermissionError(errno.EACCES, "Access is denied"), "Access is denied"),
}
"""A registry that cannot say the arm's rest pose, as the cell's reader says so or as the system
does, a file held open while another program replaces it on Windows, and the words each gives."""


def _unread(error: Exception) -> Any:
    def unread(robot: str, registry_dir: Any = None) -> dict[str, float] | None:
        raise error

    return unread


@pytest.mark.parametrize("how", list(UNREAD))
def test_a_registry_that_cannot_say_the_rest_pose_opens_no_server(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Read once its cell is, from the registry the cell is under: where the registry cannot say
    it, no pass can be held to it, and the refusal says why in the registry's words, or the
    system's."""
    base, folder = _ready(tmp_path, {"here": DONE})
    error, why = UNREAD[how]
    monkeypatch.setattr(served, "registered_rest_pose", _unread(error))
    said = _refused(_options(base, folder))
    assert said == (
        f"{ROBOT}'s rest pose could not be read from the registry, so no pass can be held to it: "
        f"{why}"
    ), said


@pytest.mark.parametrize("how", ["changed", "unreadable", "no version"])
def test_a_roboglot_lerobot_that_is_not_the_source_its_process_loaded_starts_no_server(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The server's process loads roboglot-lerobot before its start reads it, so source changed
    on disk in between, part of which the process may have loaded, is no code a pass may be held
    to, and code under the arm that cannot be read whole, its metadata included, names none.
    Each passes nothing, whatever the record says, and the passes `_ready` wrote are by the code
    on disk as it was."""
    base, folder = _ready(tmp_path, {"here": DONE})
    version = importlib.metadata.version

    def digest() -> str:
        if how == "unreadable":
            raise FileNotFoundError(2, "No such file or directory", "real.py")
        return "0" * 64

    if how == "no version":
        monkeypatch.setattr(
            importlib.metadata, "version", lambda name: None if name == "lerobot" else version(name)
        )
    else:
        monkeypatch.setattr(roboglot_lerobot.source, "package_digest", digest)
    said = _refused(_options(base, folder))
    unread = "the code under the arm could not be read, so no pass can name it: "
    if how == "changed":
        assert said == (
            "roboglot-lerobot changed on disk while the server started, and is "
            f"{version('roboglot-lerobot')}+src.000000000000 now: start the server again"
        ), said
    elif how == "unreadable":
        assert said.startswith(unread) and "real.py" in said, said
    else:
        assert said == f"{unread}lerobot's installed metadata names no version", said


def test_the_passes_are_held_to_the_roboglot_caap_read_once_at_the_start(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The roboglot-caap a pass is held to is read once, first, and held for every program, so a
    source that changes after it, here between one read and the next, changes no pass that
    counts: each program's pass by the version read first lets it in, and a pass by the changed
    one alone lets in nothing, with the refusal naming the version the server started with. The
    versions here are made up, so the check that each is the source the process loaded is
    taken out (the test after this one)."""
    started, changed = "0.37.0+src.000000000000", "0.37.0+src.111111111111"
    reads: list[str] = []

    def version() -> str:
        reads.append(changed if reads else started)
        return reads[-1]

    monkeypatch.setattr(served, "caap_version", version)
    monkeypatch.setattr(served, "source_loaded", lambda version: True)
    base, folder = _ready(tmp_path, {"here": DONE, "there": MOVE_AND_BACK}, passed=[])
    cell = load_cell(ROBOT, registry_dir=base)
    for name, text in (("here", DONE), ("there", MOVE_AND_BACK)):
        _pass(cell, name, text, version=started)
    built, _ = S.served_policy(_options(base, folder))
    built.close()
    assert isinstance(built, served.ServedPrograms) and set(built.runners) == {"here", "there"}
    assert reads == [started], "read once"
    reads.clear()
    _text(folder / "there.py", EDITED)
    _pass(cell, "there", EDITED, version=changed)
    said = _refused(_options(base, folder))
    assert said.startswith(
        f"there.py has not passed roboglot caap check on {ROBOT}'s cell as it is now, with no "
        f"rest pose recorded for {ROBOT}, by roboglot-caap {started}"
    ), said


@pytest.mark.parametrize("how", ["changed", "unreadable"])
def test_a_roboglot_caap_that_is_not_the_source_its_process_loaded_starts_no_server(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The source a pass names is read from disk, and the server's process loaded its code when
    the package was first imported: source changed between the two, part of which the process
    may have loaded, is no code a pass may name, and source that cannot be read whole names
    none. Each passes nothing, whatever the record says."""
    base, folder = _ready(tmp_path, {"here": DONE})
    other = "0.37.0+src.000000000000"

    def version() -> str:
        if how == "unreadable":
            raise FileNotFoundError(2, "No such file or directory", "skills.py")
        return other

    monkeypatch.setattr(served, "caap_version", version)
    said = _refused(_options(base, folder))
    if how == "changed":
        assert said == (
            f"roboglot-caap changed on disk while the server started, and is {other} now: start "
            "the server again"
        ), said
    else:
        unread = "roboglot-caap's own source could not be read, so no pass can name it: "
        assert said.startswith(unread) and "skills.py" in said, said


def test_a_record_of_passes_that_cannot_be_read_is_refused_in_words(
    tmp_path: Path, anywhere: Table
) -> None:
    """Rather than a traceback: a folder where the record's file is, as a file that cannot be
    opened is on any system."""
    base, folder = _ready(tmp_path, {"here": DONE}, passed=[])
    record = passes_path(load_cell(ROBOT, registry_dir=base).registry)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.mkdir()
    said = _refused(_options(base, folder))
    assert said.startswith(f"the record of passes, {record}, could not be read: "), said


LOADS = """
import json, pkgutil, sys
import roboglot_caap, roboglot_caap.served, roboglot_lerobot.policy.server
loaded = set(sys.modules)
names = [m.name for m in pkgutil.walk_packages(roboglot_caap.__path__, "roboglot_caap.")]
print(json.dumps(sorted(name for name in names if name not in loaded)))
"""


def test_the_server_loads_at_its_start_every_module_a_program_plays_with() -> None:
    """Every episode's child imports its code from disk afresh, and is held to the source the
    server's process loaded (`roboglot_caap.hashing.LOADED`). The server's own half of the play,
    the skills and the senses they ask, has to be loaded by then too: a module imported at its
    first use would be code from disk that no version named. In a fresh process, so the suite's
    own imports hide none, all of roboglot-caap is loaded but the check and its dry run's world,
    which no server plays with, and the interface to a robot that no code imports."""
    proc = subprocess.run(
        [sys.executable, "-c", LOADS], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr
    unloaded = json.loads(proc.stdout)
    dry_run = "roboglot_caap.so101.dryrun"
    the_check_s = ["roboglot_caap.check", dry_run]
    left = [n for n in unloaded if n not in the_check_s and not n.startswith(f"{dry_run}.")]
    assert left == ["roboglot_caap.so101.backend_base"], unloaded
    assert "roboglot_caap.check" in unloaded and dry_run in unloaded, "the test sees nothing"


LOADS_ARM = """
import ast, importlib, importlib.abc, json, pkgutil, sys
sought = set()
class Sought(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "lerobot":
            sought.add(name)
sys.meta_path.insert(0, Sought())
for name in sys.argv[1:]:
    importlib.import_module(name)
loaded = set(sys.modules)
lerobot = sorted(sought | ({"lerobot"} & loaded))
import roboglot_lerobot
arm = ["roboglot_lerobot"]
arm += [m.name for m in pkgutil.walk_packages(roboglot_lerobot.__path__, "roboglot_lerobot.")]
asked = set()
for name in sorted(loaded):
    path = getattr(sys.modules[name], "__file__", None)
    # the adapter's own entry points, which build a backend or reach a policy server, are
    # skipped: no check and no server of programs calls them
    if not path or name == "roboglot_lerobot":
        continue
    if not name.startswith(("roboglot_caap", "roboglot_lerobot")):
        continue
    with open(path, encoding="utf-8") as source:
        tree = ast.parse(source.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            asked.update([node.module, *(node.module + "." + a.name for a in node.names)])
        elif isinstance(node, ast.Import):
            asked.update(a.name for a in node.names)
print(json.dumps({
    "unloaded": sorted(n for n in arm if n not in loaded),
    "asked": sorted(n for n in arm if n in asked and n not in loaded),
    "lerobot": lerobot,
}))
"""
"""What a fresh process has loaded of roboglot-lerobot once it has imported the modules its
arguments name: the modules of it not loaded, the ones of those that a module loaded imports,
at its top or inside a function, and every module of LeRobot it loaded or looked for, which an
import says even where LeRobot is not installed, as on most of CI."""

ARM_STARTS = {
    "the server": (
        ["roboglot_caap", "roboglot_caap.served", "roboglot_lerobot.policy.server"],
        [
            "roboglot_lerobot.fake_follower",
            "roboglot_lerobot.follower",
            "roboglot_lerobot.mock",
            "roboglot_lerobot.policy.endpoint",
        ],
    ),
    "the check": (
        ["roboglot_caap.check"],
        [
            "roboglot_lerobot.policy.client",
            "roboglot_lerobot.policy.endpoint",
            "roboglot_lerobot.policy.fit",
            "roboglot_lerobot.policy.pipeline",
            "roboglot_lerobot.policy.server",
        ],
    ),
}
"""What each start imports, and the modules of roboglot-lerobot it leaves unloaded. A server
drives no arm, so it leaves the arm in memory and the follower's surface it carries, which the
check's world is built on, and the Hugging Face endpoint, which only a command that reaches an
endpoint or starts one uses. A check plays over that arm in memory and reaches no policy server,
so it leaves the server, the checkpoints it loads, the fit it answers an arm with, the client an
arm's run reaches it by, and the endpoint."""


@pytest.mark.parametrize("start", sorted(ARM_STARTS))
def test_each_start_loads_every_module_of_roboglot_lerobot_a_program_plays_with(start: str) -> None:
    """A pass names roboglot-lerobot's source as the check's process loaded it, and a server
    holds it to the source its own process loaded, each read at the start and neither read
    again: that is the code that plays only where every module of it a program plays with is
    loaded by then, and none later. In a fresh process, so the suite's own imports hide none: the
    modules left unloaded are the ones no program plays with in that process (`ARM_STARTS`), no
    module loaded imports one, at its top or inside a function, but the adapter's entry points,
    and importing neither start's modules imports LeRobot or even looks for it."""
    names, unloaded = ARM_STARTS[start]
    proc = subprocess.run(
        [sys.executable, "-c", LOADS_ARM, *names],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    said = json.loads(proc.stdout)
    assert said == {"unloaded": unloaded, "asked": [], "lerobot": []}, said


def test_the_sandbox_s_child_imports_no_code_under_the_arm() -> None:
    """The child starts from disk at every episode, and the code under the arm is read only at a
    start, so the child must import none of it: none of roboglot-lerobot, which it would load
    from disk afresh, and not LeRobot. A grasp's tracking, which imports roboglot-lerobot inside
    a skill, runs in the parent, as every skill does."""
    proc = subprocess.run(
        [sys.executable, "-c", LOADS_ARM, "roboglot_caap.runner.policy_host"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    said = json.loads(proc.stdout)
    assert "roboglot_lerobot" in said["unloaded"] and len(said["unloaded"]) > 1, said
    assert said["lerobot"] == [], said


# ── the sandbox, and the seam the arm's senses come through ──────────────────────────────


def test_where_the_sandbox_starts_no_program_the_server_refuses_first_and_binds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host's own words, before PATH is looked at or a port bound: on Linux and macOS its
    refusal as it is, and on Windows, where it starts programs, the refusal it gives Linux."""
    refusal = sandbox_refusal()
    if refusal is None:
        refusal = sandbox_refusal("linux")
        monkeypatch.setattr(served, "sandbox_refusal", lambda platform=None: refusal)
    assert refusal is not None
    bound: list[Any] = []
    monkeypatch.setattr(S, "serve", lambda *args: bound.append(args))
    options = _options(tmp_path / "no-registry", tmp_path / "nowhere", port=0)
    with pytest.raises(S.ServeRefused) as refused:
        S.open_server(options, token=TOKEN)
    assert str(refused.value) == refusal and not bound


def test_the_arm_s_senses_are_the_cell_s_own_and_each_runner_has_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no camera on the arm, what a program asks of the world is answered from the cell, as
    the check answered it (`CellSenses`): the cell's detection spot at its LOOK pose. Each
    program's runner has senses of its own, which keep the last detection between its calls."""
    monkeypatch.setattr(served, "sandbox_refusal", lambda platform=None: None)
    base, folder = _ready(tmp_path, {"here": DONE, "there": DONE})
    built, _ = S.served_policy(_options(base, folder))
    built.close()
    assert isinstance(built, served.ServedPrograms)
    cell = load_cell(ROBOT, registry_dir=base)
    here, there = (built.runners[name].senses for name in ("here", "there"))
    assert isinstance(here, CellSenses) and isinstance(there, CellSenses) and here is not there
    assert here.spot == there.spot == cell.detection


def test_each_program_s_runner_is_given_senses_of_its_own_for_every_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seam is asked once a runner, with the arm's cell, and no program shares what another
    was given: a program stopped while it asked the world asks nothing of the next one's."""
    monkeypatch.setattr(served, "sandbox_refusal", lambda platform=None: None)
    made: list[tuple[Cell, Table]] = []

    def senses(cell: Cell) -> Table:
        made.append((cell, Table()))
        return made[-1][1]

    monkeypatch.setattr(served, "arm_senses", senses)
    base, folder = _ready(tmp_path, {"here": DONE, "there": DONE})
    built, _ = S.served_policy(_options(base, folder))
    built.close()
    assert isinstance(built, served.ServedPrograms)
    assert [built.runners[name].senses for name in ("here", "there")] == [t for _, t in made]
    assert made[0][1] is not made[1][1]
    assert {cell.sha256 for cell, _ in made} == {load_cell(ROBOT, registry_dir=base).sha256}


# ── the policy the server asks ──────────────────────────────────────────────────────────


def _waiting(
    names: Sequence[str], **kw: Any
) -> tuple[served.ServedPrograms, list[ListedHost], list[str]]:
    """Programs whose episodes think until they are stopped, by a host that runs no text, so
    this runs on every system; the hosts each episode had, and the lines said as each ended.
    `kw` goes to `ServedPrograms`."""
    hosts: list[ListedHost] = []
    lines: list[str] = []

    def host() -> ListedHost:
        hosts.append(ListedHost([("stopped",)]))
        return hosts[-1]

    programs = [
        served.Program(name, Path(f"{name}.py"), DONE, program_sha256(DONE)) for name in names
    ]
    runners = {
        p.name: ProgramRunner(
            p.source,
            senses=Table(),
            name=p.name,
            host=host,
            on_end=lambda record, p=p: lines.append(served.episode_line(p, record)),
            **cube_task(),
        )
        for p in programs
    }
    return served.ServedPrograms("programs", programs, runners, **kw), hosts, lines


def test_a_segment_of_another_program_or_of_none_stops_the_one_before_and_says_why() -> None:
    programs, hosts, lines = _waiting(["here", "there"])
    try:
        programs.reset(" here ")
        programs.reset("there")
        assert programs.runners["here"].join(30.0)
        with pytest.raises(ValueError) as refused:
            programs.reset("yonder")
        assert programs.runners["there"].join(30.0)
        with pytest.raises(RuntimeError, match="no program runs: the segment's reset named none"):
            programs.next_chunk(Observation(tick=0, reading={}), {})
    finally:
        programs.close()
    assert str(refused.value) == (
        "the programs here are here and there, and a segment runs the one its instruction "
        "names, which 'yonder' does not"
    )
    (here,), (there,) = programs.runners["here"].episodes, programs.runners["there"].episodes
    assert (here.instruction, here.ending, here.reason) == (
        "here",
        "stopped",
        "a segment of there.py started",
    )
    assert (there.ending, there.reason) == (
        "stopped",
        "a segment started for an instruction that names no program",
    )
    said = [
        served.episode_line(p, r) for p, r in zip(programs.programs, (here, there), strict=True)
    ]
    assert lines == said
    assert len(hosts) == 2 and all(host.stops for host in hosts)


def test_one_program_says_its_name_when_an_instruction_names_another() -> None:
    programs, _, _ = _waiting(["here"])
    try:
        with pytest.raises(ValueError) as refused:
            programs.reset("pick up the cube")
    finally:
        programs.close()
    assert str(refused.value) == (
        "the program here is here, and a segment runs the one its instruction names, which "
        "'pick up the cube' does not"
    )


CHANGED = {
    "code": (
        "roboglot-caap changed on disk since the server started: check the programs again and "
        "start the server again"
    ),
    "cell": (
        "the arm's cell changed since the server started: check the programs on it again and "
        "start the server again"
    ),
    "no cell": (
        "the arm's cell is gone since the server started: write it again, check the programs on "
        "it and start the server again"
    ),
    "rest pose": (
        "the arm's rest pose changed in the registry since the server started: check the "
        "programs from it again and start the server again"
    ),
    "no arm": (
        f"the arm's rest pose could not be read from the registry (no robot called '{ROBOT}' is "
        "registered): check the programs again and start the server again"
    ),
    "unreadable registry": (
        "the arm's rest pose could not be read from the registry (Access is denied): check the "
        "programs again and start the server again"
    ),
    "registry not text": (
        "the arm's rest pose could not be read from the registry (UnicodeDecodeError): check the "
        "programs again and start the server again"
    ),
}
"""Why a segment is refused once its server's code, cell or rest pose is not on disk as it was
at the start, by what changed."""


def _change(what: str, base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Change on disk what a server of programs on `base`'s arm read at its start: its
    roboglot-caap, as a checkout switched under it would, its arm's cell, measured again, the
    cell's file, taken away, the arm's rest pose, recorded where there was none, the arm
    itself, taken out of the registry, or the registry's file, which the system will not read, or
    which a byte that is no UTF-8 text now starts, and the registry reads with no word of its
    own."""
    if what == "code":
        monkeypatch.setattr(served, "caap_version", lambda: "0.37.0+src.000000000000")
    elif what == "cell":
        _write(base, _arm_cell(speeds={"arm_deg_s": 30.0, "gripper_per_s": 30.0}))
    elif what == "no cell":
        load_cell(ROBOT, registry_dir=base).path.unlink()
    elif what == "rest pose":
        Registry(base).update_robot(ROBOT, {"rest_pose": REST_POSE})
    elif what == "unreadable registry":
        error, _ = UNREAD["in the system's"]
        monkeypatch.setattr(served, "registered_rest_pose", _unread(error))
    elif what == "registry not text":
        robots = Registry(base).robots_path
        robots.write_bytes(b"\xff" + robots.read_bytes())
    else:
        Registry(base).remove_robot(ROBOT, force=True)


@pytest.mark.parametrize("what", list(CHANGED))
def test_a_segment_is_refused_once_the_code_the_cell_or_the_rest_pose_changed_since_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """A pass names the code, the cell and the rest pose a program was checked with, and what a
    program plays with is loaded from disk, the sandbox's child at every episode, and played from
    the rest pose the registry records. So every segment's reset reads the three again, and once
    any has changed it stops the program that runs, with the reason, and refuses the segment,
    whichever program it names."""
    base = _registry(tmp_path / "registry")
    _write(base, _arm_cell())
    cell = load_cell(ROBOT, registry_dir=base)
    programs, hosts, lines = _waiting(["here", "there"], version=caap_version(), cell=cell)
    try:
        programs.reset("here")
        _change(what, base, monkeypatch)
        for name in ("here", "there", "yonder"):
            with pytest.raises(ValueError) as refused:
                programs.reset(name)
            assert str(refused.value) == CHANGED[what], name
        assert programs.runners["here"].join(30.0)
    finally:
        programs.close()
    (here,) = programs.runners["here"].episodes
    assert (here.ending, here.reason) == ("stopped", CHANGED[what])
    assert programs.runners["there"].episodes == [] and len(hosts) == 1, hosts
    assert lines == [served.episode_line(programs.programs[0], here)]


@pytest.mark.parametrize("what", list(CHANGED))
def test_the_arm_s_reset_is_refused_in_words_once_its_server_s_code_cell_or_rest_changed(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """As the arm's client shows it, inside the 200 characters it shows of a refusal, and with no
    session left to turn the arm's next reset away."""
    base, folder = _ready(tmp_path, {"here": DONE})
    built, info = S.served_policy(_options(base, folder))
    app = S.PolicyServer(built, info, TOKEN)
    try:
        _change(what, base, monkeypatch)
        request = wire.ResetRequest(instruction="here", motors=list(JOINTS), cameras=[])
        with pytest.raises(S.Refused) as refused:
            app.reset(request)
        assert app._session is None
    finally:
        app.close()
    said = refused.value.reason
    assert said == f"the policy's reset raised ValueError: {CHANGED[what]}", said
    assert len(said) <= 200 and built.runners["here"].episodes == []


# ── the flags ───────────────────────────────────────────────────────────────────────────


def test_a_program_is_served_for_one_arm_and_needs_it_named() -> None:
    with pytest.raises(S.ServeRefused) as refused:
        S.check_options(S.ServeOptions(policy="program:programs"))
    assert "--policy program:programs needs --robot NAME, the arm it is served for" in str(
        refused.value
    )
    for blank in ("program:", "program:  "):
        with pytest.raises(S.ServeRefused, match=r"names a \.py file, or a folder of them, and"):
            S.check_options(S.ServeOptions(policy=blank, robot=ROBOT))


@pytest.mark.parametrize("spec", ["scripted:hold", "owner/act@0123abc"])
@pytest.mark.parametrize("flag", ["robot", "registry_dir"])
def test_robot_and_registry_dir_go_with_programs_alone(spec: str, flag: str) -> None:
    with pytest.raises(S.ServeRefused) as refused:
        S.check_options(S.ServeOptions(policy=spec, **{flag: "arm-01"}))
    said = str(refused.value)
    assert said.startswith(f"--{flag.replace('_', '-')} goes with --policy program:PATH"), said


@pytest.mark.parametrize(
    ("given", "flag"),
    [
        ({"fps": 10.0}, "--fps"),
        ({"latency_s": 0.1}, "--latency-s"),
        ({"cameras": "front=front"}, "--cameras"),
        ({"jpeg_quality": 80}, "--jpeg-quality"),
        ({"threads": 2}, "--threads"),
        ({"pins": ("owner/base@v1",)}, "--pin"),
    ],
)
def test_the_flags_of_a_checkpoint_mean_nothing_for_a_program(
    given: dict[str, Any], flag: str
) -> None:
    with pytest.raises(S.ServeRefused) as refused:
        S.check_options(S.ServeOptions(policy="program:programs", robot=ROBOT, **given))
    said = str(refused.value)
    assert said == (
        f"--policy program:PATH serves programs, for which {flag} means nothing: {flag}, since "
        f"{S.NOT_FOR_A_PROGRAM[flag]}"
    ), said


OFF_LOOPBACK = "would serve programs to other machines, and program:PATH is served on loopback only"


@pytest.mark.parametrize(
    ("bind", "behind_tls", "flag", "instead"),
    [
        ("0.0.0.0", True, "--behind-tls", "without it, on 127.0.0.1"),
        ("127.0.0.1", True, "--behind-tls", "without it, on 127.0.0.1"),
        ("0.0.0.0", False, "--bind 0.0.0.0", "on --bind 127.0.0.1, the default"),
        ("192.168.1.20", False, "--bind 192.168.1.20", "on --bind 127.0.0.1, the default"),
        ("::", False, "--bind ::", "on --bind 127.0.0.1, the default"),
    ],
)
def test_programs_are_served_on_loopback_alone_and_never_behind_tls(
    bind: str, behind_tls: bool, flag: str, instead: str
) -> None:
    """The programs, the arm's cell and the passes of their checks are on the laptop beside the
    arm, as `roboglot policy endpoint up` refuses programs for: an arm on another machine is a
    decision of its own, not made. Said before the bind's own refusal, whose way off loopback
    is `--behind-tls`."""
    options = S.ServeOptions(
        policy="program:programs", robot=ROBOT, bind=bind, behind_tls=behind_tls
    )
    with pytest.raises(S.ServeRefused) as refused:
        S.check_options(options)
    assert str(refused.value) == (
        f"{flag} {OFF_LOOPBACK}, beside the arm: the programs, the arm's cell and their passes "
        f"are on this laptop. Serve them {instead}"
    )


@pytest.mark.parametrize("bind", ["127.0.0.1", "::1"])
def test_programs_are_served_on_either_loopback_address(bind: str) -> None:
    checked = S.check_options(S.ServeOptions(policy="program:programs", robot=ROBOT, bind=bind))
    assert checked.program and checked.jpeg_quality is None


@pytest.mark.parametrize(
    ("bind", "said"),
    [("localhost", "--bind localhost: write 127.0.0.1"), ("127.0.0.2", "--bind 127.0.0.2 is a")],
)
def test_a_name_or_a_loopback_address_no_client_reaches_is_the_bind_s_own_to_refuse(
    bind: str, said: str
) -> None:
    with pytest.raises(S.ServeRefused) as refused:
        S.check_options(S.ServeOptions(policy="program:programs", robot=ROBOT, bind=bind))
    assert str(refused.value).startswith(said), refused.value


def test_two_such_flags_are_named_together() -> None:
    with pytest.raises(S.ServeRefused) as refused:
        S.check_options(
            S.ServeOptions(policy="program:programs", robot=ROBOT, fps=10.0, cameras="a=b")
        )
    said = str(refused.value)
    assert said.startswith(
        "--policy program:PATH serves programs, for which --fps and --cameras mean nothing: "
        "--fps, since a program runs at its runner's own rate"
    ), said
    assert said.endswith("; --cameras, since no program reads a camera"), said


def test_the_shape_of_program_path_is_checked_with_nothing_of_roboglot_caap_imported() -> None:
    code = (
        "import sys\n"
        "from roboglot_lerobot.policy import server as S\n"
        "checked = S.check_options(S.ServeOptions(policy='program:programs', robot='arm-01'))\n"
        "assert checked.program and not checked.checkpoint, checked\n"
        "print(sorted(m for m in sys.modules if m.startswith('roboglot_caap')))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0 and done.stdout.strip() == "[]", done


def test_without_roboglot_caap_the_server_says_which_extra_serves_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "roboglot_caap", None)
    said = _refused(S.ServeOptions(policy="program:programs", robot=ROBOT))
    assert said == (
        "--policy program:programs serves programs, which need roboglot-caap: uv pip install "
        "'roboglot[caap]'"
    )


# ── the commands ────────────────────────────────────────────────────────────────────────


def test_serve_says_the_cell_each_program_and_the_flag_the_arm_needs(
    tmp_path: Path, anywhere: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, folder = _ready(tmp_path, {"here": DONE, "move_and_back": MOVE_AND_BACK})
    cell = load_cell(ROBOT, registry_dir=base)
    monkeypatch.setattr(S.Served, "wait", lambda self: None)
    argv = ["policy", "serve", "--policy", f"program:{folder}", "--robot", ROBOT]
    result = runner.invoke(
        app, [*argv, "--registry-dir", str(base), "--port", "0"], env={"COLUMNS": str(WIDE)}
    )
    assert result.exit_code == 0, result.output
    out = plain_text(result.output)
    assert "program:programs at http://127.0.0.1:" in out, out
    assert f"cell {ROBOT}'s, {cell.path}, sha256:{cell.sha256}" in out, out
    assert f"roboglot-caap {caap_version()}" in out, out
    under = arm_code()
    assert f"roboglot-lerobot {under.roboglot_lerobot}" in out, out
    assert f"lerobot {under.lerobot or 'not installed'}" in out, out
    for name, text in (("here", DONE), ("move_and_back", MOVE_AND_BACK)):
        row = (
            f"program {name}.py sha256:{program_sha256(text)}, passed roboglot caap check on "
            f"{ROBOT}'s cell against a segment of 30 s"
        )
        assert row in out, out
    assert "give the arm --no-async-chunks" in out, out


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (
            ["serve", "--policy", "program:programs"],
            "--policy program:programs needs --robot NAME",
        ),
        (
            ["serve", "--policy", "scripted:hold", "--robot", ROBOT],
            "--robot goes with --policy program:PATH",
        ),
        (
            ["check", "--policy", "program:programs"],
            "roboglot policy check serves what it checks to zeros and noise, which measure "
            "nothing of a program",
        ),
    ],
    ids=["no-robot", "a-robot-for-a-scripted-policy", "check"],
)
def test_policy_commands_refuse_a_program_where_it_cannot_be_served(
    argv: list[str], needle: str
) -> None:
    result = runner.invoke(app, ["policy", *argv])
    out = plain_text(result.output)
    assert result.exit_code == 1 and needle in out, result.output


def test_check_describes_a_program_server_and_refuses_to_bench_it(
    tmp_path: Path, anywhere: Table
) -> None:
    base, folder = _ready(tmp_path, {"here": DONE})
    with serving(_options(base, folder)) as seam:
        argv = ["policy", "check", "--policy-url", seam.url, "--policy-token", TOKEN]
        described = runner.invoke(app, argv, env={"COLUMNS": str(WIDE)})
        benched = runner.invoke(app, [*argv, "--bench"], env={"COLUMNS": str(WIDE)})
    out = plain_text(described.output)
    assert described.exit_code == 0, described.output
    assert "features whatever the arm has (a program)" in out, out
    cell = load_cell(ROBOT, registry_dir=base)
    assert f"loaded {_loaded('here', DONE, cell)}" in out, out
    said = plain_text(benched.output)
    assert benched.exit_code == 1, benched.output
    assert "--bench streams zeros and noise to program:programs, which measure nothing" in said
    assert seam.programs.runners["here"].episode is None and not seam.answers
