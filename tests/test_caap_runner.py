"""The program runner: a CaaP program as a policy on Roboglot's loop, over the real backend.

Every segment here is `manipulate` on `LeRobotReal` over the suite's `FakeArm`, whose travel is
CaaP's own limits (`config/so101.yaml`) and which stands at CaaP's home pose, on a lockstep clock,
as the mock's is, with `--no-async-chunks` unless a test says otherwise. Its step cap is `UNCUT`,
which no goal of these programs reaches in a tick, unless a test is about the cap. The runner and
the skills are built on CaaP's own cube task (`cube_task()`), named, as every caller names its arm.
A gripper's slow moves play their segments in the dry run instead (`roboglot_caap.so101.dryrun`):
its jaws stop on CaaP's cube, and its servo trails its goals.

Two hosts run the programs. Where the sandbox starts a program, `PolicyHost` runs each program's
text in its child, as the arm would; elsewhere those tests skip with the host's own refusal
(ADR-0084), and on Windows, where it starts one, its refusal fails them. `ListedHost` stands in
for it everywhere: it runs no program text, and calls the skills in the order it is given, as a
program's calls would come. Nothing outside this file can reach it.
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from roboglot_caap.runner import barrier
from roboglot_caap.runner.barrier import PATIENCE_S, Ending
from roboglot_caap.runner.policy_host import PolicyHost, SandboxRefused, sandbox_refusal
from roboglot_caap.runner.program import (
    LOWEST_RATE_HZ,
    MIN_ANSWER_S,
    PROBE_ROWS,
    EpisodeRecord,
    ProgramError,
    ProgramRunner,
)
from roboglot_caap.so101 import kinematics
from roboglot_caap.so101.dryrun import DryRunRecord, Settings, World, cube_scene, run_episode
from roboglot_caap.so101.dryrun.world import wrap90
from roboglot_caap.so101.holding import HOLD_GAP, holding
from roboglot_caap.so101.senses import STILL_DEG, STILL_S, Reading
from roboglot_caap.so101.skills import (
    DEFAULT_POSES,
    PACE_HOLD_S,
    PLAN_DT,
    Skills,
    cube_task,
    load_config,
)
from roboglot_caap.so101.skills import STALL_S as PACED_STALL_S
from roboglot_caap.so101.types import JOINTS, Detection, HostResult
from roboglot_lerobot import LeRobotAdapter
from roboglot_lerobot.mock import GRIP_ON_OBJECT
from roboglot_lerobot.policy.loop import (
    FIRST_CHUNK_S,
    MAX_RATE_HZ,
    MIN_RATE_HZ,
    STALL_S,
    STARVE_S,
    speed_cap,
)
from roboglot_lerobot.policy.protocol import MAX_CHUNK
from roboglot_lerobot.policy.runner import Chunk, Observation
from roboglot_lerobot.real import GRIPPER_SETTLE, HOLD_MAX, HOLD_MIN, SETTLE_GAP_S, LeRobotReal
from roboglot_lerobot.verbs import STALL_DEG, TICK_S, SegmentEnd
from tests.caap_helpers import skip_where_the_host_refuses
from tests.test_lerobot_adapter import REWIRED, FakeArm, FakeBus, FakeCalibration
from tests.test_policy_loop import LockstepClock, _segment_end

RATE = 1 / TICK_S
"""The program's rate in these tests: the runner's default, the verbs' own tick."""
UNCUT = 60.0
"""A step cap, in degrees a send at `RATE`, that no goal of these programs reaches: the dry
run's, under which nothing is ever cut."""
HOME = DEFAULT_POSES["home"]
CHECK = DEFAULT_POSES["check"]
OUT = (0.22, -0.08, 0.10)
"""A tip position the planner reaches from home in a second and a half."""
NEAR = (0.2, 0.05, 0.06)
"""A tip position the planner refuses to reach from home in a second, and reaches in 1.5."""
UNREAD = "PARAMS = {}\n\ndef run(s):\n    return 'done'\n"
"""The text a `ListedHost`'s runner is given, which nothing reads."""
LAST = object()
"""In a `ListedHost`'s list, what the call before returned."""


# ── the arm, the world and the hosts ────────────────────────────────────────────────────


def _caap_arm(pose: Sequence[float] = HOME, **kwargs: Any) -> FakeArm:
    """A `FakeArm` whose travel is CaaP's limits, centred on zero as LeRobot centres every
    calibrated travel, so each joint gets the wider of its two ends, on the `REWIRED` motor table,
    standing at `pose`."""
    arm = FakeArm(camera=False, **kwargs)
    for joint, (lo, hi) in load_config()["limits"].items():
        if joint != "gripper":
            arm.calibration[joint] = FakeCalibration(2 * max(abs(lo), abs(hi)))
    arm.bus = FakeBus(arm, {joint: SimpleNamespace(id=n) for joint, n in REWIRED.items()})
    arm.positions.update(dict(zip(JOINTS, pose, strict=True)))
    return arm


class Table:
    """A `Senses` for these tests: the cube where `cube` says, in the bowl when `in_bowl` says,
    and held by the arm's own rule (`holding`). It keeps every reading it is handed, by call."""

    def __init__(self, cube: tuple[float, float, float] = (0.2, 0.05, 10.0)) -> None:
        self.cube = cube
        self.in_bowl = False
        self.calls: list[tuple[str, Reading]] = []

    def detect_cube(self, reading: Reading) -> Detection | None:
        self.calls.append(("detect_cube", reading))
        return Detection(*self.cube)

    def refine_cube(self, hover_z: float, reading: Reading) -> Detection | None:
        self.calls.append(("refine_cube", reading))
        return Detection(*self.cube)

    def cube_in_bowl(self, reading: Reading) -> bool:
        self.calls.append(("cube_in_bowl", reading))
        return self.in_bowl

    def is_holding(self, reading: Reading) -> bool:
        self.calls.append(("is_holding", reading))
        return holding(reading)


class ListedHost:
    """Stands in for `PolicyHost`. It runs no program text: it calls the skills in the order
    `calls` lists them, `(name, *args)`, with `LAST` for what the call before returned,
    `("sleep", seconds)` for a program thinking that long, `("stopped",)` for one thinking
    until the runner stops it and `("gather", n)` for a skill whose move is `n` goals long, the
    shoulder turning a tenth of `STILL_DEG` a goal, gathered on the backend by hand and read
    after, then reports what the program `returned`, or that it raised `raises`. `crashes`
    reports instead a child that ended without a word from the program, and `fails` raises from
    `run_policy` itself, as a host that will not run a program does. A skill's error ends it as
    an uncaught one ends a program, and anything else a skill raises, the runner's stop among
    them, goes through it, as it goes through the host's own handler."""

    def __init__(
        self,
        calls: Sequence[tuple[Any, ...]] = (),
        *,
        returned: str = "done",
        raises: str | None = None,
        crashes: str | None = None,
        fails: str | None = None,
    ) -> None:
        self.calls = list(calls)
        self.returned = returned
        self.raises = raises
        self.crashes = crashes
        self.fails = fails
        self.made: list[tuple[str, Any]] = []
        self.skills: Any = None
        self.stops = 0
        self.stopped = threading.Event()
        self.left = threading.Event()

    def __call__(self) -> ListedHost:
        return self

    def run_policy(self, src: str, skills: Any, *, timeout_s: float | None = None) -> HostResult:
        self.skills = skills
        try:
            return self._run(skills)
        finally:
            self.left.set()

    def _run(self, skills: Any) -> HostResult:
        last: Any = None
        for name, *args in self.calls:
            if name == "sleep":
                time.sleep(args[0])
                continue
            if name == "stopped":
                self.stopped.wait(30.0)
                continue
            if name == "gather":
                start = skills.backend.get_joints()
                for k in range(1, args[0] + 1):
                    turn = start["shoulder_pan"] + k * STILL_DEG / 10
                    skills.backend.set_joints({**start, "shoulder_pan": turn})
                skills.backend.reading()
                continue
            try:
                last = getattr(skills, name)(*[last if a is LAST else a for a in args])
            except Exception as e:
                error = f"RuntimeError: {type(e).__name__}: {e}"
                return self._result(skills, ok=False, error=error, traceback_tail=error)
            self.made.append((name, last))
        if self.fails is not None:
            raise RuntimeError(self.fails)
        if self.crashes is not None:
            return self._result(skills, ok=False, error=self.crashes)
        if self.raises is not None:
            tail = f"line 2, in run: raise\n{self.raises}"
            return self._result(skills, ok=False, error=self.raises, traceback_tail=tail)
        return self._result(skills, ok=True, returned=self.returned)

    @staticmethod
    def _result(skills: Any, **kw: Any) -> HostResult:
        tele = skills.telemetry()
        return HostResult(marks=tele["marks"], log=tele["log"], refusals=tele["refusals"], **kw)

    def stop(self) -> None:
        self.stops += 1
        self.stopped.set()


def _watching(children: list[subprocess.Popen[str]]) -> type[PolicyHost]:
    """`PolicyHost`, keeping in `children` each child it starts."""

    class Watched(PolicyHost):
        def start(self, skills: Any) -> None:
            super().start(skills)
            assert self._proc is not None
            children.append(self._proc)

    return Watched


def _silent(
    children: list[subprocess.Popen[str]], waiting: threading.Event, raised: list[BaseException]
) -> type[PolicyHost]:
    """`PolicyHost` whose child never says that it has capped itself, so that its start waits for
    the child as it would for one slow to start. `waiting` is set once it waits, `children` keeps
    each child it starts and `raised` what its `run_policy` raised."""

    class Silent(PolicyHost):
        def _child_command(self) -> list[str]:
            return [self.python, "-c", "import time; time.sleep(60)"]

        def _await_caps(self, proc: subprocess.Popen[str], errors: threading.Thread) -> None:
            children.append(proc)
            waiting.set()
            super()._await_caps(proc, errors)

        def run_policy(self, src: str, skills: Any, *, timeout_s: float | None = None) -> Any:
            try:
                return super().run_policy(src, skills, timeout_s=timeout_s)
            except BaseException as e:
                raised.append(e)
                raise

    return Silent


def _refusal() -> str | None:
    """Why `PolicyHost` runs no program here, in its own words, or None where it runs one."""
    try:
        result = PolicyHost(timeout_s=60).run_policy(UNREAD, object())
    except Exception as e:
        return f"the sandbox runs no program here: {type(e).__name__}: {e}"
    if result.ok and result.returned == "done":
        return None
    return f"the sandbox runs no program here: {result.error}"


@pytest.fixture(scope="module")
def sandbox() -> None:
    """Skip a test that runs a program's text where the sandbox's host starts no program, with
    the host's own refusal as the reason (`skip_where_the_host_refuses`). On Windows the host
    starts one (ADR-0084), so there its refusal is a fault, and fails the test."""
    skip_where_the_host_refuses()
    if (why := _refusal()) is not None:
        pytest.fail(why)


def _listed(calls: Sequence[tuple[Any, ...]] = (), **kw: Any) -> tuple[ProgramRunner, ListedHost]:
    host = ListedHost(
        calls,
        returned=kw.pop("returned", "done"),
        raises=kw.pop("raises", None),
        crashes=kw.pop("crashes", None),
        fails=kw.pop("fails", None),
    )
    senses = kw.pop("senses", None) or Table()
    return ProgramRunner(UNREAD, senses=senses, host=host, **{**cube_task(), **kw}), host


def _program(source: str, **kw: Any) -> ProgramRunner:
    """A runner of `source` in the sandbox, with time for a busy machine to start its child."""
    kw.setdefault("answer_s", 60.0)
    senses = kw.pop("senses", None) or Table()
    return ProgramRunner(source, senses=senses, **{**cube_task(), **kw})


async def _manipulate(
    runner: ProgramRunner,
    *,
    arm: FakeArm | None = None,
    step: float = UNCUT,
    async_chunks: bool = False,
    max_s: float = 60.0,
) -> tuple[SegmentEnd, FakeArm]:
    """One `manipulate` segment of `runner` over `arm`, and how it ended, with the runner closed
    and its episode's threads ended after it."""
    arm = arm if arm is not None else _caap_arm()
    transport = LeRobotReal(
        "COM5",
        robot=arm,
        policy=runner,
        clock=LockstepClock(),
        max_step_deg=step,
        async_chunks=async_chunks,
    )
    adapter = LeRobotAdapter(transport)
    await adapter.connect()
    try:
        ended = await _segment_end(transport, max_s=max_s)
    finally:
        await adapter.close()
        runner.close()
    assert runner.join(30.0), "the episode's threads outlived its segment"
    return ended, arm


def _ended(children: Sequence[subprocess.Popen[str]], *, within: float) -> bool:
    """Whether every one of `children` has ended, or ends within `within` seconds in all."""
    deadline = time.monotonic() + within
    for child in children:
        try:
            child.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return False
    return True


def _goals(arm: FakeArm) -> list[dict[str, float]]:
    """Every goal the arm was sent, by joint, in order, as asked."""
    return [{k.removesuffix(".pos"): v for k, v in action.items()} for action in arm.actions]


def _at(arm: FakeArm, pose: Sequence[float]) -> bool:
    return all(
        math.isclose(arm.positions[j], v, abs_tol=1e-6) for j, v in zip(JOINTS, pose, strict=True)
    )


def _nearest(arm: FakeArm, tip: Sequence[float]) -> float:
    """How near, in metres, the tip came to `tip` at any send."""
    kin = kinematics.default()
    return min(math.dist(kin.fk([p[j] for j in JOINTS])[:3], tip) for p in arm.trail)


def _tip(arm: FakeArm) -> tuple[float, float, float]:
    """Where the tip is, in metres."""
    x, y, z, _ = kinematics.default().fk([arm.positions[j] for j in JOINTS])
    return x, y, z


def _home_reading() -> dict[str, float]:
    """The arm at CaaP's home pose, as an observation reads it."""
    return {f"{j}.pos": v for j, v in zip(JOINTS, HOME, strict=True)}


def _cut(arm: FakeArm, cap: float) -> list[bool]:
    """Whether the step cap cut each send: a joint asked further than `cap` from where it read."""
    before = [dict(arm.trail[i - 1]) for i in range(1, len(arm.trail))]
    return [
        any(abs(v - was[k.removesuffix(".pos")]) > cap + 1e-9 for k, v in action.items())
        for action, was in zip(arm.actions[1:], before, strict=True)
    ]


# ── programs ────────────────────────────────────────────────────────────────────────────

MOVE_AND_BACK = """
PARAMS = {"t": 1.5}

def run(s):
    s.mark("out")
    if not s.move_to(0.22, -0.08, 0.10, 0.0, PARAMS["t"]):
        return "failed: the move out was refused"
    s.mark("back")
    s.go_home(PARAMS["t"])
    return "done"
"""

CLOSE_AND_OPEN = """
PARAMS = {}

def run(s):
    opening = s.close_gripper()
    held = s.is_holding()
    s.open_gripper()
    if held and not s.is_holding():
        return "done"
    return f"failed: opening {opening:.1f}, held {held}"
"""

RETRY = """
PARAMS = {"times": [1.0, 1.5]}

def run(s):
    for t in PARAMS["times"]:
        plan = s.plan([(0.2, 0.05, 0.06, 0.0, t, 0)])
        if plan.ok:
            s.execute(plan)
            return "done"
        s.log(f"refused {plan.reason} at {t}")
    return "failed: every plan was refused"
"""

RAISES = """
PARAMS = {}

def run(s):
    s.move_to(0.22, -0.08, 0.10, 0.0, 1.5)
    raise ValueError("the cube is not where it was")
"""

BACK_AND_FORTH = """
PARAMS = {"n": 40}

def run(s):
    for _ in range(PARAMS["n"]):
        s.move_to(0.22, -0.08, 0.10, 0.0, 1.5)
        s.go_home(1.5)
    return "done"
"""

CHECKS_ON = """
PARAMS = {"n": 100}

def run(s):
    for _ in range(PARAMS["n"]):
        s.cube_in_bowl()
    return "done"
"""

THINKS = """
PARAMS = {"n": 100000}

def run(s):
    s.gripper()
    for _ in range(PARAMS["n"]):
        for _ in range(PARAMS["n"]):
            pass
    return "done"
"""


# ── programs run on the arm, in the sandbox ─────────────────────────────────────────────


async def test_a_program_moves_out_and_back_and_its_done_ends_the_segment(sandbox: None) -> None:
    runner = _program(MOVE_AND_BACK)
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    record = runner.episode
    assert record is not None and record.ending == "done" and record.returned == "done", record
    assert _nearest(arm, OUT) < 1e-3 and _at(arm, HOME), arm.positions
    assert set(record.marks) == {"out", "back"} and record.chunks == 2, record


async def test_a_program_closes_on_the_cube_holds_it_and_lets_go(sandbox: None) -> None:
    runner = _program(CLOSE_AND_OPEN)
    ended, arm = await _manipulate(runner, arm=_caap_arm(object_in_jaws=True))
    assert ended.how == "chunks", ended.reason
    record = runner.episode
    assert record is not None and record.ending == "done", record
    assert record.grasp_opening == pytest.approx(GRIP_ON_OBJECT), record
    assert arm.positions["gripper"] == pytest.approx(100.0)


async def test_a_program_whose_plan_is_refused_retries_it_with_more_time(sandbox: None) -> None:
    runner = _program(RETRY)
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    record = runner.episode
    assert record is not None and record.ending == "done", record
    assert record.refusals == ["too_fast@0"] and record.plans == 2, record
    assert any("refused too_fast at 1.0" in line for line in record.log), record.log
    assert _nearest(arm, NEAR) < 1e-3


async def test_a_program_that_raises_ends_the_segment_error_with_its_error(sandbox: None) -> None:
    runner = _program(RAISES)
    ended, arm = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert "ProgramError: the program raised ValueError: the cube is not where it was" in (
        ended.reason
    )
    record = runner.episode
    assert record is not None and record.ending == "raised", record
    assert "raise ValueError" in record.traceback, record.traceback
    assert _nearest(arm, OUT) < 1e-3, "the move before the raise did not play"


async def test_a_program_that_runs_out_of_the_arm_s_time_is_ended_there(sandbox: None) -> None:
    budget = 4.0
    runner = _program(BACK_AND_FORTH, budget_s=budget)
    ended, arm = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert f"the program ran out of its {budget:g} s of the arm's time" in ended.reason
    record = runner.episode
    assert record is not None and record.ending == "time", record
    assert budget < record.arm_s <= budget + 1 / RATE, record
    assert len(arm.actions) <= PROBE_ROWS + budget * RATE, "goals went out past the budget"


async def test_a_program_that_holds_the_arm_still_too_long_is_ended_before_it_starves(
    sandbox: None,
) -> None:
    runner = _program(CHECKS_ON)
    ended, arm = await _manipulate(runner, arm=_caap_arm(CHECK))
    assert ended.how == "error", ended.reason
    assert f"nothing to send for {PATIENCE_S:g} s" in ended.reason
    assert len(arm.actions) == PROBE_ROWS, "a hold sent a goal"


async def test_a_client_that_asks_while_a_chunk_plays_is_refused_before_the_program_moves(
    sandbox: None,
) -> None:
    runner = _program(MOVE_AND_BACK)
    ended, arm = await _manipulate(runner, async_chunks=True)
    assert ended.how == "error", ended.reason
    assert "--no-async-chunks" in ended.reason
    assert _at(arm, HOME) and _nearest(arm, OUT) > 0.01, "the program moved the arm"
    record = runner.episode
    assert record is not None and record.ending == "async" and record.chunks == 0, record


async def test_a_reset_mid_program_kills_its_child_without_waiting(sandbox: None) -> None:
    children: list[subprocess.Popen[str]] = []
    runner = _program(BACK_AND_FORTH, host=_watching(children))
    arm = _caap_arm()
    transport = LeRobotReal(
        "COM5",
        robot=arm,
        policy=runner,
        clock=LockstepClock(),
        max_step_deg=UNCUT,
        async_chunks=False,
    )
    adapter = LeRobotAdapter(transport)
    await adapter.connect()
    resets: list[float] = []
    reset = runner.reset

    def timed(instruction: str) -> None:
        began = time.perf_counter()
        reset(instruction)
        resets.append(time.perf_counter() - began)

    runner.reset = timed  # type: ignore[method-assign]
    try:
        first = await _segment_end(transport, max_s=3.0)
        assert first.how == "time", first.reason
        assert children and children[0].poll() is None, "the first child was not running"
        await _segment_end(transport, max_s=0.5)
    finally:
        await adapter.close()
        runner.close()
    assert runner.join(30.0)
    assert _ended(children, within=30.0), "a child outlived its episode"
    assert len(children) == 2 and max(resets) < 1.0, resets
    first_record = runner.episodes[0]
    assert first_record.ending == "stopped" and first_record.finished, first_record


async def test_a_program_that_returns_done_at_once_is_one_done_chunk(sandbox: None) -> None:
    runner = _program(UNREAD)
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    assert len(arm.actions) == PROBE_ROWS
    record = runner.episode
    assert record is not None and record.ending == "done" and record.chunks == 0, record


async def test_a_program_that_thinks_past_its_wall_time_is_killed_there(sandbox: None) -> None:
    children: list[subprocess.Popen[str]] = []
    wall = 2.0
    runner = _program(THINKS, wall_s=wall, host=_watching(children))
    ended, arm = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert f"the program ran past its {wall:g} s of wall time, and was killed" in ended.reason
    record = runner.episode
    assert record is not None and record.ending == "wall", record
    assert len(children) == 1 and _ended(children, within=30.0), "the child outlived its time"
    assert len(arm.actions) == PROBE_ROWS


def _finished(runner: ProgramRunner, index: int, *, within: float) -> EpisodeRecord:
    """The record of `runner`'s episode `index` once its thread has ended, or as it stands after
    `within` seconds."""
    deadline = time.monotonic() + within
    while not (record := runner.episodes[index]).finished and time.monotonic() < deadline:
        time.sleep(0.05)
    return record


@pytest.mark.parametrize("how", ["reset", "close"])
def test_an_episode_stopped_while_its_host_waits_for_its_child_is_stopped_not_refused(
    how: str,
) -> None:
    """The host reads a stop that comes while it waits for its child to say it has capped
    itself as the child's refusal, and the runner, whose stop it was, records the stop."""
    skip_where_the_host_refuses()
    children: list[subprocess.Popen[str]] = []
    waiting = threading.Event()
    raised: list[BaseException] = []
    runner = _program(UNREAD, host=_silent(children, waiting, raised))
    runner.reset("first")
    try:
        assert waiting.wait(30.0), "the host never started its child"
        began = time.perf_counter()
        if how == "reset":
            runner.reset("second")
        else:
            runner.close()
        assert time.perf_counter() - began < 1.0, "the stop waited for the host"
    finally:
        runner.close()
    assert runner.join(30.0) and _ended(children, within=30.0), "a child outlived its episode"
    first = _finished(runner, 0, within=30.0)
    assert first.finished and first.ending == "stopped", first
    said = "a new segment started" if how == "reset" else "the program's runner was closed"
    assert first.reason == said, first
    assert raised and isinstance(raised[0], SandboxRefused), raised


@pytest.mark.parametrize("platform", ["linux", "darwin"])
async def test_where_the_host_refuses_the_segment_ends_with_its_own_words(
    platform: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On every system, with `sys.platform` set to the one it stands for, as the sandbox's own
    tests set it: the host refuses before any process starts."""
    started: list[Any] = []

    def no_process(self: subprocess.Popen[Any], args: Any, *rest: Any, **kw: Any) -> None:
        started.append(args)
        raise AssertionError(f"a process was started on {platform}: {args!r}")

    monkeypatch.setattr(subprocess.Popen, "_execute_child", no_process)
    monkeypatch.setattr(sys, "platform", platform)
    refusal = sandbox_refusal()
    assert refusal is not None
    runner = _program(MOVE_AND_BACK)
    ended, arm = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert f"ProgramError: the program's host would not run it: {refusal}" in ended.reason
    record = runner.episode
    assert record is not None and record.ending == "refused", record
    assert started == [] and len(arm.actions) == PROBE_ROWS, started


# ── the runner's rules, over the listed host ────────────────────────────────────────────


async def test_the_first_answer_holds_the_body_two_ticks_and_leaves_the_gripper_alone() -> None:
    runner, _ = _listed([("move_to", *OUT, 0.0, 1.5)])
    _, arm = await _manipulate(runner)
    probe = _goals(arm)[:PROBE_ROWS]
    body = {j: v for j, v in zip(JOINTS, HOME, strict=True) if j != "gripper"}
    assert probe == [body] * PROBE_ROWS, probe
    assert PROBE_ROWS >= 2, "a first chunk of one is asked every tick from then on"


async def test_a_listed_move_and_back_is_done() -> None:
    runner, host = _listed([("move_to", *OUT, 0.0, 1.5), ("go_home", 1.5)])
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    assert [name for name, _ in host.made] == ["move_to", "go_home"]
    assert host.made[0][1] is True
    assert _nearest(arm, OUT) < 1e-3 and _at(arm, HOME), arm.positions


async def test_a_hold_is_an_empty_answer_and_sends_nothing() -> None:
    runner, _ = _listed([("cube_in_bowl",)])
    ended, arm = await _manipulate(runner, arm=_caap_arm(CHECK))
    assert ended.how == "chunks", ended.reason
    assert len(arm.actions) == PROBE_ROWS, "a hold sent a goal"
    record = runner.episode
    assert record is not None and record.holds >= math.ceil(STILL_S * RATE), record


async def test_a_detection_reads_a_frame_of_an_arm_that_stood_still() -> None:
    table = Table()
    runner, _ = _listed(
        [("look", 1.0), ("refine_cube", 0.05), ("cube_in_bowl",), ("is_holding",)], senses=table
    )
    ended, _ = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    assert [name for name, _ in table.calls] == [
        "detect_cube",
        "refine_cube",
        "cube_in_bowl",
        "is_holding",
    ]
    for name, reading in table.calls[:3]:
        assert reading.still_s > STILL_S, (name, reading.still_s)


async def test_a_move_of_less_than_the_stall_s_bound_sends_nothing() -> None:
    near_home = [v + STILL_DEG / 2 for v in HOME[:5]] + [HOME[5]]
    runner, _ = _listed([("go_home", 1.0), ("open_gripper",)])
    _, arm = await _manipulate(runner, arm=_caap_arm(near_home))
    assert len(arm.actions) == PROBE_ROWS, _goals(arm)[PROBE_ROWS:]


async def test_a_close_on_the_cube_is_held_by_the_arm_s_rule_and_an_empty_one_is_not() -> None:
    calls = [("close_gripper",), ("is_holding",), ("open_gripper",), ("is_holding",)]
    for in_jaws, held in ((True, [True, False]), (False, [False, False])):
        runner, host = _listed(calls)
        ended, arm = await _manipulate(runner, arm=_caap_arm(object_in_jaws=in_jaws))
        assert ended.how == "chunks", ended.reason
        assert [value for name, value in host.made if name == "is_holding"] == held, in_jaws
        assert arm.positions["gripper"] == pytest.approx(100.0)


async def test_a_listed_refused_plan_and_its_retry() -> None:
    calls = [
        ("plan", [(*NEAR, 0.0, 1.0, 0)]),
        ("plan", [(*NEAR, 0.0, 1.5, 0)]),
        ("execute", LAST),
    ]
    runner, host = _listed(calls)
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    refused, planned, ran = (value for _, value in host.made)
    assert not refused.ok and refused.reason == "too_fast" and planned.ok and ran is True
    assert _nearest(arm, NEAR) < 1e-3
    record = runner.episode
    assert record is not None and record.refusals == ["too_fast@0"], record


async def test_a_program_that_returns_anything_but_done_ends_the_segment_error() -> None:
    runner, _ = _listed([("go_home", 1.0)], returned="failed: no cube")
    ended, _ = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert "the program returned 'failed: no cube', not 'done'" in ended.reason


async def test_a_listed_program_that_raises_ends_the_segment_error() -> None:
    runner, _ = _listed([("go_home", 1.0)], raises="ValueError: no cube")
    ended, _ = await _manipulate(runner)
    assert ended.how == "error" and "the program raised ValueError: no cube" in ended.reason


async def test_a_listed_program_runs_out_of_the_arm_s_time() -> None:
    budget = 3.0
    runner, _ = _listed([("move_to", *OUT, 0.0, 1.5), ("go_home", 1.5)] * 10, budget_s=budget)
    ended, arm = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert f"ran out of its {budget:g} s of the arm's time" in ended.reason
    assert len(arm.actions) <= PROBE_ROWS + budget * RATE


async def test_a_listed_program_that_holds_still_too_long_is_ended_before_it_starves() -> None:
    runner, _ = _listed([("cube_in_bowl",)] * 100)
    ended, _ = await _manipulate(runner, arm=_caap_arm(CHECK))
    assert ended.how == "error", ended.reason
    assert "nothing to send" in ended.reason
    assert PATIENCE_S == FIRST_CHUNK_S - STARVE_S < FIRST_CHUNK_S


async def test_an_answer_slower_than_its_deadline_ends_the_program() -> None:
    runner, _ = _listed([("go_home", 1.0), ("sleep", 1.0), ("go_home", 1.0)], answer_s=0.2)
    ended, _ = await _manipulate(runner)
    assert ended.how == "error", ended.reason
    assert "gave the arm no answer in 0.2 s" in ended.reason


async def test_a_listed_client_with_async_chunks_is_refused_with_the_flag() -> None:
    runner, _ = _listed([("move_to", *OUT, 0.0, 1.5)])
    ended, arm = await _manipulate(runner, async_chunks=True)
    assert ended.how == "error" and "run it with --no-async-chunks" in ended.reason
    assert _at(arm, HOME)


async def test_a_reset_stops_a_listed_program_waiting_on_the_loop_and_does_not_wait() -> None:
    runner, host = _listed([("move_to", *OUT, 0.0, 1.5), ("go_home", 1.5)] * 10)
    arm = _caap_arm()
    transport = LeRobotReal(
        "COM5",
        robot=arm,
        policy=runner,
        clock=LockstepClock(),
        max_step_deg=UNCUT,
        async_chunks=False,
    )
    adapter = LeRobotAdapter(transport)
    await adapter.connect()
    try:
        first = await _segment_end(transport, max_s=2.0)
        assert first.how == "time", first.reason
        assert not host.left.is_set(), "the program had ended before the reset"
        began = time.perf_counter()
        runner.reset("again")
        assert time.perf_counter() - began < 1.0
        assert host.left.wait(10.0), "the stopped program never left its host"
    finally:
        await adapter.close()
        runner.close()
    assert runner.join(30.0) and host.stops >= 1
    assert runner.episodes[0].ending == "stopped"


async def test_a_planned_move_the_cap_cuts_on_most_sends_still_reaches_its_target() -> None:
    step = 5.0
    cap = speed_cap(step, RATE)
    config = load_config()
    config["control"] = {**config["control"], "speed_scale": 1.0}
    runner, host = _listed(
        [("plan", [(0.15, 0.05, 0.05, 0.0, 0.7, 0)]), ("execute", LAST)], config=config
    )
    ended, arm = await _manipulate(runner, step=step)
    assert ended.how == "chunks", ended.reason
    plan, ran = (value for _, value in host.made)
    assert plan.ok and ran is True
    target = host.skills._plans[plan.id].q_deg[-1]
    assert _at(arm, [float(v) for v in target]), (arm.positions, target)
    cut = _cut(arm, cap)
    assert sum(cut) > len(cut) / 2, cut
    record = runner.episode
    assert record is not None and record.catch_ups > 0, record


async def test_status_never_says_the_cap_cut_a_goal() -> None:
    config = load_config()
    config["control"] = {**config["control"], "speed_scale": 1.0}
    runner, host = _listed(
        [("plan", [(0.15, 0.05, 0.05, 0.0, 0.7, 0)]), ("execute", LAST), ("status",)],
        config=config,
    )
    ended, arm = await _manipulate(runner, step=5.0)
    assert ended.how == "chunks" and any(_cut(arm, speed_cap(5.0, RATE))), ended.reason
    status = host.made[-1][1]
    assert status == {"ok": True, "errors": []}, status
    said = host.skills.backend.status()
    assert said == {"ok": True, "errors": []}, "the backend says more than the skills pass on"


def _kept(runner: ProgramRunner) -> list[Chunk]:
    """Every chunk `runner` answers from now on, in order."""
    chunks: list[Chunk] = []
    answer = runner.next_chunk

    def kept(observation: Observation, sent: Mapping[str, float]) -> Chunk:
        chunk = answer(observation, sent)
        chunks.append(chunk)
        return chunk

    runner.next_chunk = kept  # type: ignore[method-assign]
    return chunks


async def test_a_chunk_longer_than_the_wire_takes_goes_out_in_parts() -> None:
    rate = 60.0
    n = MAX_CHUNK + MAX_CHUNK // 5
    runner, _ = _listed([("gather", n)], rate_hz=rate)
    chunks = _kept(runner)
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    lengths = [len(chunk.actions) for chunk in chunks if chunk.actions]
    assert lengths == [PROBE_ROWS, MAX_CHUNK, n - MAX_CHUNK], lengths
    assert len(arm.actions) == PROBE_ROWS + n


async def test_a_plan_longer_than_the_wire_takes_plays_out_whole() -> None:
    rate = 60.0
    tips = [OUT if k % 2 == 0 else (0.2, 0.0, 0.10) for k in range(10)]
    waypoints = [(*tip, 0.0, 2.0 * (k + 1), 0) for k, tip in enumerate(tips)]
    runner, host = _listed([("plan", waypoints), ("execute", LAST)], rate_hz=rate)
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    plan, ran = (value for _, value in host.made)
    assert plan.ok and ran is True and plan.duration_s * rate > MAX_CHUNK, plan
    last = host.skills._plans[plan.id].q_deg[-1]
    assert _at(arm, [float(v) for v in last]) and _nearest(arm, (0.2, 0.0, 0.10)) < 1e-3


def test_the_rest_of_a_split_chunk_is_not_played_once_the_episode_has_ended() -> None:
    runner, _ = _listed([("gather", MAX_CHUNK + MAX_CHUNK // 5)], rate_hz=60.0)
    reading = _home_reading()
    runner.reset("split")
    try:
        probe = runner.next_chunk(Observation(0, reading), {})
        tick = len(probe.actions) + 1
        part = runner.next_chunk(Observation(tick, reading), probe.actions[-1])
        assert len(part.actions) == MAX_CHUNK and not part.done, len(part.actions)
        episode = runner._episode
        assert episode is not None
        episode.link.end(Ending("wall", "the wall's clock ran out"))
        with pytest.raises(ProgramError, match="the wall's clock ran out"):
            runner.next_chunk(Observation(tick + MAX_CHUNK + 1, reading), part.actions[-1])
    finally:
        runner.close()
    assert runner.join(30.0)


def test_the_arm_s_values_are_the_caller_s_and_none_is_read_for_one_left_out() -> None:
    task = cube_task()
    left_out = {"config": task["config"], "poses": task["poses"]}
    with pytest.raises(TypeError, match="kinematics"):
        ProgramRunner(UNREAD, senses=Table(), host=ListedHost(), **left_out)
    with pytest.raises(TypeError, match="kinematics"):
        ProgramRunner(UNREAD, senses=Table(), host=ListedHost(), **{**task, "kinematics": None})
    with pytest.raises(TypeError, match="kinematics"):
        Skills(Standing(RATE), **left_out)


def test_a_rate_below_the_lowest_a_program_runs_at_is_refused_before_any_arm() -> None:
    assert MIN_RATE_HZ < LOWEST_RATE_HZ <= RATE
    with pytest.raises(ValueError, match=f"outside the {LOWEST_RATE_HZ:g} to {MAX_RATE_HZ:g} Hz"):
        _listed(rate_hz=LOWEST_RATE_HZ * 0.9)


async def test_a_program_s_time_starts_at_the_first_request_it_is_asked() -> None:
    runner, host = _listed([("mark", "start")])
    ended, _ = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    assert host.skills._t0 == pytest.approx((PROBE_ROWS + 1) / RATE), "the runner's own answer"
    record = runner.episode
    assert record is not None and record.marks == {"start": 0.0}, record


WHY = "the sandbox broke"
"""What a host in the next test says went wrong."""


@pytest.mark.parametrize(
    ("calls", "how", "kind", "said"),
    [
        ((), "fails", "refused", f"the program's host would not run it: RuntimeError: {WHY}"),
        ([("go_home", 1.0)], "fails", "host", f"the program's host raised RuntimeError: {WHY}"),
        ((), "crashes", "host", f"the program's host ended it: {WHY}"),
        ([("go_home", 1.0)], "crashes", "host", f"the program's host ended it: {WHY}"),
    ],
    ids=["refuses", "raises after a call", "crashes at once", "crashes after a call"],
)
async def test_a_host_that_will_not_run_a_program_or_ends_it_says_which(
    calls: Sequence[tuple[Any, ...]], how: str, kind: str, said: str
) -> None:
    runner, _ = _listed(calls, **{how: WHY})
    ended, _ = await _manipulate(runner)
    assert ended.how == "error" and said in ended.reason, ended.reason
    record = runner.episode
    assert record is not None and record.ending == kind, record


async def test_an_answer_after_a_run_of_holds_has_what_is_left_of_the_loop_s_patience() -> None:
    """Eleven checks at the check pose hold the arm for most of the loop's patience, so the
    answer after them has the least time the runner gives one, and a program that thinks a
    second there is ended, where the loop would end the segment starved, with no reason that
    names the program."""
    calls = [("cube_in_bowl",)] * 11 + [("sleep", 1.0), ("go_home", 1.0)]
    runner, _ = _listed(calls)
    ended, _ = await _manipulate(runner, arm=_caap_arm(CHECK))
    assert ended.how == "error", ended.reason
    assert f"the program gave the arm no answer in {MIN_ANSWER_S:.3g} s" in ended.reason


async def test_a_call_a_stopped_program_makes_asks_the_world_nothing() -> None:
    table = Table()
    calls = [("cube_in_bowl",), ("stopped",), ("is_holding",)]
    runner, host = _listed(calls, senses=table, answer_s=0.2)
    ended, _ = await _manipulate(runner, arm=_caap_arm(CHECK))
    assert ended.how == "error" and "no answer in 0.2 s" in ended.reason, ended.reason
    assert host.stops >= 1 and [name for name, _ in host.made] == ["cube_in_bowl"]
    assert [name for name, _ in table.calls] == ["cube_in_bowl"], "a stopped program asked"


async def test_a_program_the_loop_stopped_asking_is_ended_with_its_arm_time_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(barrier, "UNASKED_S", 0.5)
    runner, host = _listed([("cube_in_bowl",)] * 30)
    arm = _caap_arm(CHECK)
    transport = LeRobotReal(
        "COM5",
        robot=arm,
        policy=runner,
        clock=LockstepClock(),
        max_step_deg=UNCUT,
        async_chunks=False,
    )
    adapter = LeRobotAdapter(transport)
    await adapter.connect()
    try:
        first = await _segment_end(transport, max_s=1.0)
        assert first.how == "time", first.reason
        assert host.left.wait(30.0), "the program outlived the segment that asked it"
        assert host.stops == 0, "the runner was stopped, and the loop's silence untested"
    finally:
        await adapter.close()
        runner.close()
    assert runner.join(30.0)
    record = runner.episodes[0]
    assert record.ending == "unasked" and record.finished, record
    assert f"the policy loop asked for nothing after tick {record.last_tick}" in record.reason
    assert record.arm_s > 0, record


# ── the skills' timing ──────────────────────────────────────────────────────────────────


class Standing:
    """A backend for the skills alone: an arm standing at `pose`, at `rate_hz`, which keeps what
    it is sent and each hold's seconds, and moves for none of it."""

    name = "standing"

    def __init__(self, rate_hz: float, pose: Sequence[float] = HOME) -> None:
        self.rate_hz = rate_hz
        self.joints = dict(zip(JOINTS, pose, strict=True))
        self.sent: list[dict[str, float]] = []
        self.held: list[float] = []

    def reading(self) -> Reading:
        return Reading(tick=0, t=0.0, joints=dict(self.joints))

    def get_joints(self) -> dict[str, float]:
        return dict(self.joints)

    def set_joints(self, target: Mapping[str, float]) -> None:
        self.sent.append(dict(target))

    def hold(self, seconds: float) -> None:
        self.held.append(seconds)

    def now(self) -> float:
        return 0.0


def _skills(rate_hz: float, **kw: Any) -> Any:
    return Skills(Standing(rate_hz), **{**cube_task(), **kw})


@pytest.mark.parametrize("rate", [RATE, 3 * RATE, 1.0])
def test_a_plan_is_made_and_refused_on_caap_s_grid_at_any_rate(rate: float) -> None:
    """The planner is asked with CaaP's 20 ms tick whatever the program's rate, so a plan is the
    one CaaP's skills made, its refusal included, to the waypoint and the joint."""
    kin = kinematics.default()
    for t in (0.5, 1.0, 1.5):
        skills = _skills(rate)
        got = skills.plan([(*NEAR, 0.0, t, 0)])
        want, traj = kin.plan_waypoints(
            [(*NEAR, 0.0, t, 0)],
            list(HOME),
            skills.limits,
            skills.vmax,
            skills.speed_scale,
            PLAN_DT,
            workspace=skills.workspace,
            open_pct=100.0,
            closed_pct=0.0,
            yaw_period_deg=90.0,
        )
        assert (got.ok, got.reason, got.step, got.joint) == (
            want.ok,
            want.reason,
            want.step,
            want.joint,
        )
        if got.ok:
            assert traj is not None
            assert (skills._plans[got.id].q_deg == traj.q_deg).all()


@pytest.mark.parametrize("rate", [RATE, 3 * RATE, 7.0])
def test_what_goes_out_is_the_plan_at_the_program_s_rate_ending_on_its_last_row(
    rate: float,
) -> None:
    skills = _skills(rate)
    plan = skills.plan([(*OUT, 0.0, 1.5, 0)])
    assert plan.ok, plan
    traj = skills._plans[plan.id]
    rows = skills._sampled(traj)
    assert len(rows) == math.ceil(len(traj.q_deg) * PLAN_DT * rate - 1e-9)
    assert rows[-1] == [float(v) for v in traj.q_deg[-1]]
    per = round(1 / (rate * PLAN_DT))
    if math.isclose(per * rate * PLAN_DT, 1.0):
        for k, row in enumerate(rows[:-1], start=1):
            assert row == pytest.approx([float(v) for v in traj.q_deg[k * per - 1]])


def test_the_skills_never_send_a_move_smaller_than_the_loop_s_stall() -> None:
    assert STILL_DEG == STALL_DEG and PACED_STALL_S == STALL_S
    near = [v + STILL_DEG / 2 for v in HOME[:5]] + [HOME[5]]
    skills = _skills(RATE)
    skills.backend.joints = dict(zip(JOINTS, near, strict=True))
    skills.go_home(1.0)
    assert skills.backend.sent == []


def test_a_creeping_move_holds_the_ticks_it_would_creep_on_and_keeps_its_time() -> None:
    skills = _skills(RATE)
    creep = STILL_DEG / 50
    rows = [[v + creep * k if i == 0 else v for i, v in enumerate(HOME)] for k in range(1, 121)]
    skills._paced(rows)
    sent, held = skills.backend.sent, skills.backend.held
    assert sent[-1] == dict(zip(JOINTS, rows[-1], strict=True)), "the move's last goal"
    ticks = [round(seconds * RATE) for seconds in held]
    assert ticks and len(sent) + sum(ticks) == len(rows), (len(sent), ticks)
    assert max(held) <= PACE_HOLD_S + 1e-9, held


@pytest.mark.parametrize(
    ("rate", "seconds"), [(RATE, 2.0), (RATE, 8.0), (3 * RATE, 4.0), (LOWEST_RATE_HZ, 4.0)]
)
async def test_a_slow_small_move_reaches_its_target_and_the_loop_sees_no_stall(
    rate: float, seconds: float
) -> None:
    start = list(HOME)
    start[0] += 6 * STILL_DEG
    runner, _ = _listed([("go_home", seconds)], rate_hz=rate)
    ended, arm = await _manipulate(runner, arm=_caap_arm(start))
    assert ended.how == "chunks", ended.reason
    assert _at(arm, HOME), arm.positions
    record = runner.episode
    assert record is not None and record.arm_s >= seconds, record


async def test_a_slow_fine_approach_reaches_its_target_and_the_loop_sees_no_stall() -> None:
    low = (OUT[0], OUT[1], OUT[2] - 0.008)
    runner, host = _listed([("move_to", *OUT, 0.0, 1.5), ("move_to", *low, 0.0, 4.0)])
    ended, arm = await _manipulate(runner)
    assert ended.how == "chunks", ended.reason
    assert [value for _, value in host.made] == [True, True]
    assert math.dist(_tip(arm), low) < 1e-3, _tip(arm)


async def test_a_move_the_cap_cuts_to_a_fraction_of_a_degree_still_reaches_its_target() -> None:
    """A round of the target sent again moves such an arm less than `STILL_DEG`, which is no
    sign that it has stopped: it went as far as the cap let it."""
    step = 2 * STILL_DEG / 5
    start = list(HOME)
    start[0] += 20 * STILL_DEG
    runner, _ = _listed([("go_home", 1.0)])
    ended, arm = await _manipulate(runner, arm=_caap_arm(start), step=step)
    assert ended.how == "chunks", ended.reason
    assert _at(arm, HOME), arm.positions
    record = runner.episode
    assert record is not None and record.catch_ups > 0, record


@pytest.mark.parametrize(("rate", "step"), [(RATE, 1.0), (5 * RATE, 5.0)])
async def test_a_close_the_cap_cuts_to_a_degree_a_send_is_held_on_the_cube_alone(
    rate: float, step: float
) -> None:
    """A degree a send: a step of one at the verbs' rate, and the default of five at 50 Hz."""
    assert speed_cap(step, rate) == pytest.approx(1.0) and HOLD_GAP < 1.0
    for in_jaws in (True, False):
        runner, host = _listed([("close_gripper",), ("is_holding",)], rate_hz=rate)
        ended, _ = await _manipulate(runner, arm=_caap_arm(object_in_jaws=in_jaws), step=step)
        assert ended.how == "chunks", ended.reason
        assert host.made[-1] == ("is_holding", in_jaws), host.made


@pytest.mark.parametrize("step", [UNCUT, 5.0])
async def test_a_plan_that_closes_the_jaws_on_the_cube_holds_it(step: float) -> None:
    low = (OUT[0], OUT[1], OUT[2] - 0.01)
    calls = [
        ("move_to", *OUT, 0.0, 1.5),
        ("plan", [(*low, 0.0, 1.5, 1)]),
        ("execute", LAST),
        ("is_holding",),
    ]
    runner, host = _listed(calls)
    ended, _ = await _manipulate(runner, arm=_caap_arm(object_in_jaws=True), step=step)
    assert ended.how == "chunks", ended.reason
    assert [value for name, value in host.made if name != "plan"] == [True, True, True]


async def _in_the_dry_run(
    calls: Sequence[tuple[Any, ...]], *, seed: int = 100
) -> tuple[DryRunRecord, ListedHost, World]:
    """`calls` made by a `ListedHost`'s program in the dry run, over CaaP's cube task placed by
    `seed` at the dry run's own settings, with the world it played in."""
    host = ListedHost(calls)
    worlds: list[World] = []

    def runner_for(world: World, settings: Settings) -> ProgramRunner:
        worlds.append(world)
        return ProgramRunner(
            UNREAD,
            senses=world,
            host=host,
            rate_hz=settings.rate_hz,
            budget_s=settings.budget_s,
            **cube_task(),
        )

    record = await run_episode(runner_for, Settings(seed=seed))
    return record, host, worlds[0]


async def test_a_slow_close_ends_at_the_cube_holding_it_and_the_segment_goes_on() -> None:
    """A person's gentle close, `close_gripper(60, 4.0)`, meets the cube with more than a second of
    it still to go: sent whole, that second is goals that move no joint, and the loop ends the
    segment on it as a stall. The close ends at the cube instead, with a round of its target sent
    in place of the rest of it, and the jaws hold the cube up through the lift."""
    cube = cube_scene(100).items[0]
    x, y = cube.xy
    yaw = wrap90(cube.yaw_deg)
    calls = [
        ("move_to", x, y, 0.07, yaw, 3.0),
        ("move_to", x, y, 0.016, yaw, 1.5),
        ("close_gripper", 60.0, 4.0),
        ("is_holding",),
        ("move_to", x, y, 0.08, yaw, 1.4),
        ("is_holding",),
    ]
    record, host, world = await _in_the_dry_run(calls)
    assert record.notes["segment"]["ended"] == "chunks", record.notes["segment"]
    assert [name for name, _ in host.made] == [name for name, *_ in calls]
    values = [value for _, value in host.made]
    assert values[2] == pytest.approx(world.bodies[0].hold_pct, abs=0.05), "shut on the cube"
    assert values[:2] + values[3:] == [True] * 5
    assert record.notes["runner"]["catch_ups"] == 1, "the close's target, in place of its rest"
    assert record.notes["env"]["cube_xyz"][2] > 0.05, "the cube stayed on the table"


async def test_a_slow_close_on_nothing_and_a_slow_open_each_reach_their_target() -> None:
    """The same 4 s with nothing between the jaws: no round finds them stopped, so each move runs
    its course to its target, no target is sent again, and the move after them plays out."""
    cube = cube_scene(100).items[0]
    record, host, _ = await _in_the_dry_run(
        [
            ("close_gripper", 60.0, 4.0),
            ("open_gripper", 100.0, 4.0),
            ("gripper",),
            ("move_to", *cube.xy, 0.07, wrap90(cube.yaw_deg), 3.0),
        ]
    )
    assert record.notes["segment"]["ended"] == "chunks", record.notes["segment"]
    shut, _, opened, moved = (value for _, value in host.made)
    assert shut == pytest.approx(0.0, abs=0.05)
    assert opened == pytest.approx(100.0, abs=0.05)
    assert moved is True
    assert record.notes["runner"]["catch_ups"] == 0, "a round took the jaws for stopped"


class Deadband(Standing):
    """`Standing` whose joints go where each goal sent puts them, by the next read, but for a
    goal within `band` of where they stand, which leaves them there, as a servo's deadband does;
    and whose reading says the goal sent last."""

    def __init__(self, rate_hz: float, band: float) -> None:
        super().__init__(rate_hz)
        self.band = band
        self.played = 0

    def reading(self) -> Reading:
        for goal in self.sent[self.played :]:
            for joint, value in goal.items():
                if abs(value - self.joints[joint]) > self.band:
                    self.joints[joint] = value
        self.played = len(self.sent)
        last = self.sent[-1] if self.sent else {}
        return Reading(tick=0, t=0.0, joints=dict(self.joints), sent=dict(last))

    def get_joints(self) -> dict[str, float]:
        return dict(self.reading().joints)


def test_a_slow_close_a_servo_s_deadband_holds_back_at_first_is_not_taken_for_stopped() -> None:
    """The first goals of a slow close tell the jaws to go less than a servo's deadband, so they
    stay where they are, as if something stopped them. A round that told them so little is not
    judged, and the close runs its course."""
    skills = Skills(Deadband(RATE, band=STILL_DEG / 2), **cube_task())
    assert skills.close_gripper(60.0, 4.0) == pytest.approx(0.0, abs=STILL_DEG / 2)
    assert skills.telemetry()["catch_ups"] == 0, "a round took the jaws for stopped"


# ── the arm's holding rule ──────────────────────────────────────────────────────────────

MID = (HOLD_MIN + HOLD_MAX) / 2
"""An opening inside the band a held thing leaves the jaws in."""


def _gripper(*openings: float, sent: float | None, apart: float = SETTLE_GAP_S) -> Reading:
    """A reading whose gripper read `openings`, `apart` seconds apart, the last now, with `sent`
    the gripper's goal the loop sent last (None for none)."""
    trace = tuple((k * apart, opening) for k, opening in enumerate(openings))
    return Reading(
        tick=len(openings),
        t=trace[-1][0],
        joints={"gripper": openings[-1]},
        sent={} if sent is None else {"gripper": sent},
        gripper=trace,
    )


def test_jaws_stopped_on_something_short_of_the_goal_they_were_sent_hold_it() -> None:
    cap = speed_cap(5.0, RATE)
    assert holding(_gripper(MID, MID, sent=MID - cap)), "a close the cap cut, against the cube"
    assert holding(_gripper(MID, MID, sent=0.0)), "a close sent whole, against the cube"


def test_a_free_gripper_the_cap_holds_back_is_no_grasp_where_the_asked_goal_said_it_was() -> None:
    """A gripper closing under a cap small enough that it moves less than `GRIPPER_SETTLE` a
    tick reads settled, inside the band, with the goal asked for shut: the backend's rule takes
    it for a grasp. It reads where its last goal sent put it, and this rule sees that."""
    step = GRIPPER_SETTLE / 2
    assert not holding(_gripper(MID + step, MID, sent=MID))


def test_holding_needs_a_settled_gripper_inside_the_band_and_a_goal_sent() -> None:
    assert not holding(_gripper(MID + 2 * GRIPPER_SETTLE, MID, sent=0.0)), "still closing"
    assert not holding(_gripper(HOLD_MIN, HOLD_MIN, sent=0.0)), "shut on nothing"
    assert not holding(_gripper(HOLD_MAX, HOLD_MAX, sent=0.0)), "open"
    assert not holding(_gripper(MID, MID, sent=None)), "never told to close"
    assert not holding(_gripper(MID, MID, sent=MID - HOLD_GAP)), "at its goal, wobbling"
    assert not holding(_gripper(MID, MID, sent=0.0, apart=SETTLE_GAP_S / 2)), "too soon to say"
