"""The page's job table: children started, watched and stopped, one robot at a time
(`roboglot.webui.jobs`). Plain Python: runs without Streamlit, on every operating system."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import queue
import subprocess
import sys
import textwrap
import threading
import time
import types
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from roboglot.front import PROTOCOL
from roboglot.webui import jobs as jobs_mod
from roboglot.webui.jobs import Job, Jobs, _child_environment
from tests.support import HANG_S, until
from tests.test_front_run import _gated_glot

FAKE_CHILD = textwrap.dedent(
    """
    import json, os, sys, time
    mode = sys.argv[1]

    def say(**line):
        sys.stdout.write(json.dumps(line) + "\\n")
        sys.stdout.flush()

    say(ev="hello", protocol=int(os.environ.get("FAKE_PROTOCOL", "1")), command="run")
    say(ev="ask", id=1, kind="confirm", question="run kick()?")
    print("not a protocol line", flush=True)
    if mode == "deaf":
        while True:  # hears neither a stop nor the end of its input
            time.sleep(0.1)
    for raw in sys.stdin:
        op = json.loads(raw)
        say(ev="event", kind="got", data=op)
        if op.get("op") == "answer":
            say(ev="asked", id=op["id"], answer=op["yes"])
        if op.get("op") == "stop" and mode == "obedient":
            say(ev="end", outcome="aborted", reason="stop button", exit_code=1)
            sys.exit(1)
        if op.get("op") == "quit":
            say(ev="end", outcome="success", reason="the session ended", exit_code=0)
            sys.exit(0)
    say(ev="end", outcome="aborted", reason="the page went away", exit_code=1)
    sys.exit(1)
    """
)


def _fake(tmp_path: Path, mode: str) -> Callable[..., Any]:
    """A spawn that starts the scripted child instead of Roboglot, with the env and cwd it gets."""
    script = tmp_path / "fake_child.py"
    script.write_text(FAKE_CHILD, encoding="utf-8")

    def spawn(_argv: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any) -> Any:
        return subprocess.Popen(
            [sys.executable, str(script), mode],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    return spawn


# Wait until `done()`: a bound on a wait, never a figure a test checks.
_until = partial(until, within_s=60.0, every_s=0.02)


def test_a_job_reads_the_childs_lines_and_keeps_the_rest_as_its_terminal(tmp_path: Path) -> None:
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "obedient"))
    job = jobs.start("goal", ["run", "hello-world"], robot="duck")
    _until(lambda: bool(job.snapshot()["asks"]))
    view = job.snapshot()
    assert view["asks"] == [{"ev": "ask", "id": 1, "kind": "confirm", "question": "run kick()?"}]
    assert job.hello is not None and job.hello["protocol"] == PROTOCOL
    _until(lambda: "not a protocol line" in job.stderr)
    assert job.answer(1, True)
    _until(lambda: not job.snapshot()["asks"])
    assert job.stop()
    assert job.wait(30)
    end = job.snapshot()["end"]
    assert (end["outcome"], end["reason"]) == ("aborted", "stop button")
    got = [line["data"] for line in job.since(0) if line.get("kind") == "got"]
    assert got == [{"op": "answer", "id": 1, "yes": True}, {"op": "stop", "now": False}]
    assert [line["i"] for line in job.since(0)] == list(range(job.seen))


def test_every_stop_in_a_chat_is_a_brake_and_a_chat_shut_down_ends_with_quit(
    tmp_path: Path,
) -> None:
    """In a chat a Stop brakes, as an empty Enter does at drive's keyboard, and the session goes
    on: every Stop is the same brake, never the quit at once a run's second Stop is, so the
    button stays a Stop. Shutting a chat down ends it in order, with quit."""
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    job = jobs.start("chat", ["drive"])
    assert job.stop() and job.stop(now=True)
    assert not job.stop_sent, "the button stays a Stop"
    job.shutdown(stop_grace_s=30, end_grace_s=30)
    sent = [x["data"] for x in job.since(0) if x.get("kind") == "got"]
    assert sent == [{"op": "stop"}, {"op": "stop"}, {"op": "quit"}]
    assert job.snapshot()["end"]["reason"] == "the session ended"


def test_a_second_stop_asks_to_quit_at_once_and_only_a_second(tmp_path: Path) -> None:
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    job = jobs.start("goal", ["run", "hello-world"])
    assert job.stop(now=True), "the first stop is the orderly one, whatever it asks"
    assert job.stop(now=True)
    _until(lambda: len([x for x in job.since(0) if x.get("kind") == "got"]) == 2)
    sent = [x["data"] for x in job.since(0) if x.get("kind") == "got"]
    assert sent == [{"op": "stop", "now": False}, {"op": "stop", "now": True}]
    job.end_input()
    assert job.wait(30)


STARTING = textwrap.dedent(
    """
    import json, os, sys, time
    mode, here = sys.argv[1], sys.argv[2]

    def say(**line):
        sys.stdout.write(json.dumps(line) + "\\n")
        sys.stdout.flush()

    if mode == "slow":  # still starting: its imports, its robot, before it reads the page
        for _ in range(6000):
            if os.path.exists(os.path.join(here, "go")):
                break
            time.sleep(0.05)
    say(ev="hello", protocol=int(os.environ.get("FAKE_PROTOCOL", "1")), command="run")
    for raw in sys.stdin:
        op = json.loads(raw)
        say(ev="event", kind="got", data={"op": op.get("op"), "now": op.get("now")})
        if op.get("op") in ("stop", "quit") and mode == "listening":
            say(ev="end", outcome="aborted", reason="stop button", exit_code=1)
            sys.exit(1)
    say(ev="end", outcome="aborted", reason="the page went away", exit_code=1)
    """
)
"""The refuter's stand-ins: a chat that reads nothing until the test writes `go`, as a `roboglot
drive` still importing, or one wedged with its pipe open, and a goal that stops on a Stop."""


def _starting(tmp_path: Path) -> Callable[..., Any]:
    script = tmp_path / "starting.py"
    script.write_text(STARTING, encoding="utf-8")

    def spawn(argv: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any) -> Any:
        mode = "slow" if "drive" in argv else "listening"
        return subprocess.Popen(
            [sys.executable, str(script), mode, str(tmp_path)],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    return spawn


LINES = 40
"""How many chat lines, each as long as the Chat screen takes, are more than any pipe holds: one is
on Windows, whose pipe holds 4096 bytes, and Linux's holds 64 KiB."""


def more_lines_than_a_pipe_holds(chat: Job) -> None:
    """What a tab sends a chat whose child is not reading yet, until a write has to wait."""
    from roboglot.front import CHAT_LINE_MAX

    for _ in range(LINES):
        chat.line("x" * CHAT_LINE_MAX)


def held_in_a_write() -> bool:
    """Whether some thread stands at the write or the flush of a child's input, in `Job.send`
    or in the job's own writer where it has one: a look at the threads' frames, no clock."""
    import inspect

    places = []
    for function in (Job.send, getattr(jobs_mod, "_pump_in", None)):
        if function is not None:
            source, first = inspect.getsourcelines(function)
            writing = {first + n for n, text in enumerate(source) if "stdin." in text}
            places.append((function.__code__, writing))
    return any(
        frame.f_code is code and frame.f_lineno in writing
        for frame in sys._current_frames().values()
        for code, writing in places
    )


def stop_every_run(table: Jobs) -> None:
    """The floating Stop's callback (`widgets._stop_everything`), which needs Streamlit to be
    imported: every goal's Stop and every chat's brake, in the table's order."""
    for job in table.running():
        if job.kind in ("goal", "chat"):
            job.stop()


def test_a_stop_reaches_a_goal_while_a_chat_line_waits_on_a_child_not_yet_reading(
    tmp_path: Path,
) -> None:
    """A chat is started on one robot and a goal is going on another. The chat's child is still
    starting, and the Chat screen already takes a line as long as its `max_chars`
    (`CHAT_LINE_MAX` characters): more than a Windows pipe holds (4096 bytes), and a few of them
    more than any (`LINES`), so the write
    blocked the tab's own thread, holding the job's lock. A Stop pressed then, in any tab,
    braked the chat first, the table's order, and its write waited behind the line: the goal on
    the other robot was not sent its Stop until the chat's child read. Nothing a tab or the
    Stop sends may wait on a child: the line is handed over at once, and the Stop reaches the
    goal at once. The refuter's test, its look at the write widened to the job's own writer."""
    from roboglot.front import CHAT_LINE_MAX

    table = Jobs(cwd=tmp_path, spawn=_starting(tmp_path))
    chat = table.start("chat", ["drive"], robot="arm")
    goal = table.start("goal", ["run", "hello-world"], robot="duck")
    sender = threading.Thread(target=more_lines_than_a_pipe_holds, args=(chat,), daemon=True)
    stopper = threading.Thread(target=stop_every_run, args=(table,), daemon=True)
    try:
        _until(lambda: goal.hello is not None)
        sender.start()
        _until(held_in_a_write)
        stopper.start()
        stopped = {"op": "stop", "now": False}
        until(
            lambda: stopped in [x["data"] for x in goal.since(0) if x.get("kind") == "got"],
            within_s=30.0,
            every_s=0.05,
            what="the goal on the other robot to be sent its Stop",
        )
        for thread in (sender, stopper):
            thread.join(30)
            assert not thread.is_alive(), "a tab's thread waits on the chat's child"
        assert chat.sent == ["x" * CHAT_LINE_MAX] * LINES, "each line is handed to the chat"
    finally:
        (tmp_path / "go").write_text("go", encoding="utf-8")
        sender.join(30)
        stopper.join(30)
        for job in (chat, goal):
            job.end_input()
            job.wait(30)


def test_a_robot_with_a_job_gets_no_second_one_until_it_ends(tmp_path: Path) -> None:
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    first = jobs.start("chat", ["drive"], robot="arm-01")
    with pytest.raises(RuntimeError, match="arm-01 is busy with chat"):
        jobs.start("probe", ["robot", "list"], robot="arm-01")
    other = jobs.start("goal", ["run", "x"], robot="duck")
    assert jobs.busy("arm-01") is first and jobs.busy("duck") is other
    first.quit()
    assert first.wait(30)
    assert jobs.busy("arm-01") is None
    again = jobs.start("goal", ["run", "y"], robot="arm-01")
    for job in (other, again):
        job.end_input()
        job.wait(30)


def test_a_child_deaf_to_stop_and_input_is_killed_and_said_to_be(tmp_path: Path) -> None:
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "deaf"))
    job = jobs.start("goal", ["run", "hello-world"])
    _until(lambda: job.hello is not None)
    job.shutdown(stop_grace_s=0.5, end_grace_s=0.5)
    assert not job.running and job.killed
    assert any("may not have been stopped or folded" in n for n in job.notices)


def test_a_run_whose_process_dies_without_its_end_drops_its_questions_and_says_so(
    tmp_path: Path,
) -> None:
    """A run killed outright (`taskkill /F`, `kill -9`, the OOM killer) or crashed below Python
    sends no `end` line. The page kept its last status and its question, whose Yes and No then
    sent nothing, and said nothing at all: only a run the page had killed itself was said to
    have perhaps not been stopped or folded. The stand-in is killed here as the system would,
    with a status and a question waiting, and it is a chat's line too that is left unanswered."""
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    run = jobs.start("goal", ["run", "hello-world"], robot="duck")
    chat = jobs.start("chat", ["drive"], robot="arm")
    _until(lambda: bool(run.snapshot()["asks"]) and bool(chat.snapshot()["asks"]))
    status = {"ev": "status", "step": "step 4", "text": "move_joints(shoulder_pan=40)"}
    run.take(json.dumps(status) + "\n")
    assert run.snapshot()["status"] == status
    for job in (run, chat):
        job.proc.kill()
        assert job.wait(30)
        view = job.snapshot()
        code = view["returncode"]
        assert view["end"] is None and code not in (None, 0), view
        assert view["asks"] == [] and view["status"] is None, view
        assert view["notices"] == [
            f"the run's process ended with exit code {code} before the run ended in order: "
            "the robot may not have been stopped or folded"
        ]


HELPER = textwrap.dedent(
    """
    import os, sys, time
    for _ in range(6000):  # a cap of its own, so it can never outlive the test by much
        if os.path.exists(os.path.join(sys.argv[1], "release")):
            break
        time.sleep(0.05)
    """
)

WITH_A_HELPER = textwrap.dedent(
    """
    import json, os, subprocess, sys
    here = sys.argv[1]

    def say(**line):
        sys.stdout.write(json.dumps(line) + "\\n")
        sys.stdout.flush()

    say(ev="hello", protocol=int(os.environ.get("FAKE_PROTOCOL", "1")), command="run")
    helper = subprocess.Popen(
        [sys.executable, "-c", HELPER, here],
        stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=subprocess.DEVNULL,
    )
    say(ev="status", step="step 4", text="move_joints(shoulder_pan=40)")
    say(ev="ask", id=1, kind="confirm", question="run kick()?")
    for raw in sys.stdin:
        pass
    """
).replace("HELPER", repr(HELPER))
"""The refuter's stand-in: a run that starts a process of its own and gives it the run's output,
as one that does not redirect it is given it on Linux and macOS. The helper goes when the test
writes `release`."""


def with_a_helper(tmp_path: Path) -> Callable[..., Any]:
    script = tmp_path / "with_a_helper.py"
    script.write_text(WITH_A_HELPER, encoding="utf-8")

    def spawn(_argv: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any) -> Any:
        return subprocess.Popen(
            [sys.executable, str(script), str(tmp_path)],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    return spawn


def test_a_dead_run_whose_helper_still_holds_its_output_is_drawn_as_ended(tmp_path: Path) -> None:
    """A run is killed outright while a process it started still holds its output. Its status
    and its question were cleared only once that output ended, so the page went on drawing them,
    with a Yes and a No that sent nothing and no word that the run had gone, for as long as the
    helper lived. A run's end is its process's end. The helper is held for the whole test."""
    table = Jobs(cwd=tmp_path, spawn=with_a_helper(tmp_path))
    run = table.start("goal", ["run", "hello-world"], robot="duck")
    try:
        _until(lambda: bool(run.snapshot()["asks"]))
        run.proc.kill()
        run.proc.wait(30)
        assert not run.running
        _until(lambda: not run.snapshot()["asks"])
        view = run.snapshot()
        assert run.readers[0].is_alive(), "the helper was meant to hold the output still"
        assert view["status"] is None and not view["going"], view
        assert any("before the run ended in order" in n for n in view["notices"]), view
    finally:
        (tmp_path / "release").write_text("go", encoding="utf-8")
        run.readers[0].join(60)


def test_an_end_read_after_the_run_was_taken_for_dead_takes_the_notice_back() -> None:
    """What a run wrote last is read for `READ_GRACE_S` after its process has gone and no longer,
    since its output may never end. An `end` read later still is the run's own word."""
    gone = types.SimpleNamespace(poll=lambda: 1, stdin=None)
    job = Job(id="goal-1", kind="goal", robot=None, argv=[], proc=gone)
    job.settled.clear()
    job.settle()
    assert [n for n in job.notices if "before the run ended in order" in n], job.notices
    job.take(json.dumps({"ev": "end", "outcome": "success", "exit_code": 0}) + "\n")
    assert job.notices == [] and job.snapshot()["end"]["outcome"] == "success"


def test_a_child_that_ends_on_its_input_is_not_killed(tmp_path: Path) -> None:
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    job = jobs.start("goal", ["run", "hello-world"])
    job.shutdown(stop_grace_s=0.5, end_grace_s=30)
    assert not job.running and not job.killed
    assert job.snapshot()["end"]["reason"] == "the page went away"


def test_stop_all_at_exit_asks_and_waits_and_never_kills(tmp_path: Path) -> None:
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "deaf"))
    job = jobs.start("goal", ["run", "hello-world"])
    _until(lambda: job.hello is not None)
    jobs.stop_all(wait_s=0.5)
    try:
        assert job.running and not job.killed, "a child left to stop by itself, never killed"
    finally:
        job.proc.kill()
        job.wait(30)


class _RunsInput:
    """A run's stdin as the page's writer thread writes it: each line handed to the run's reader
    as it comes, and the close as the end of the input (None)."""

    def __init__(self) -> None:
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.closed = False
        self._partial = ""

    def write(self, data: bytes) -> int:
        self._partial += data.decode("utf-8")
        while "\n" in self._partial:
            line, self._partial = self._partial.split("\n", 1)
            self.lines.put(line)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.lines.put(None)


class _RunStillGoing:
    """A run's process as `subprocess.Popen` gives the table one, going until the test ends it.
    Only its stdin is read."""

    def __init__(self) -> None:
        self.stdin = _RunsInput()
        self.stdout = None
        self.stderr = None
        self.ended = threading.Event()

    def poll(self) -> int | None:
        return 0 if self.ended.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        if not self.ended.wait(timeout):
            raise subprocess.TimeoutExpired("roboglot", timeout or 0)
        return 0


def _the_runs_reader(page: Any, given: _RunsInput, then: Callable[[], None]) -> threading.Thread:
    """The run's reader (`Channel.start_reading`) on a thread of its own: each op the page wrote
    handed to the run's `Front`, then the end of its input, then `then`."""

    def read() -> None:
        while (line := given.lines.get()) is not None:
            page.on_op(json.loads(line))
        page.on_end()
        then()

    reader = threading.Thread(target=read, daemon=True, name="the-runs-reader")
    reader.start()
    return reader


@pytest.mark.parametrize("ended_by", ["the page's stop", "a failed beat", "nothing"])
async def test_the_pages_exit_lets_the_last_fold_of_a_run_reach_its_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended_by: str
) -> None:
    """The page's process going away stops every run it started (`stop_all`, at exit), and
    nobody is at the page any more. It sent each goal the page's Stop, which a run takes as a
    person's press: the first for a run a heartbeat ended or one that ended by itself, and a fresh
    one for a run whose own Stop was sent already. Each stopped the fold the run was making, and
    the arm was held where it stood with its torque on, by a page that had gone. The fold waits
    here until the run has taken the exit in, so the exit always lands during it. Driven through
    the real table, its writer thread, the run's real `Front` and loop, and the real backend's
    rest move over the mock arm."""
    import io

    from roboglot.agent.loop import AgentLoop, RunConfig
    from roboglot.agent.providers.fake import FakeProvider
    from roboglot.front import Channel, Front
    from roboglot.release import FOLD_STOPPED
    from roboglot_lerobot import LeRobotAdapter
    from roboglot_lerobot.mock import LeRobotMock
    from tests.test_loop import (
        ARM_REST,
        QUICK_BEAT_S,
        StallingProvider,
        _a_beat_fails,
        _arm_glot,
        _events,
    )

    aio = asyncio.get_running_loop()
    began, taken_in = asyncio.Event(), asyncio.Event()
    real = LeRobotMock.go_to_rest
    folds: list[int] = []

    async def go_to_rest(self: LeRobotMock) -> Any:
        folds.append(1)
        if len(folds) > 1:  # the teardown's, from away from the pose
            self.joints["shoulder_pan"] = ARM_REST["shoulder_pan"] + 30.0
            began.set()
            await taken_in.wait()
        return await real(self)

    monkeypatch.setattr(LeRobotMock, "go_to_rest", go_to_rest)
    mock = LeRobotMock(rest_pose=ARM_REST)
    stalling = StallingProvider()
    loop = AgentLoop(
        RunConfig(
            glot=_arm_glot(),
            provider=(
                FakeProvider.for_glot("lerobot-lookout") if ended_by == "nothing" else stalling
            ),
            transport=LeRobotAdapter(mock),
            runs_dir=tmp_path,
            heartbeat_period_s=QUICK_BEAT_S,
        )
    )
    page = Front(Channel(io.StringIO()), "run")
    page.bind(loop, aio)
    child = _RunStillGoing()
    reader = _the_runs_reader(page, child.stdin, lambda: aio.call_soon_threadsafe(taken_in.set))
    table = Jobs(cwd=tmp_path, spawn=lambda *_args, **_kw: child)
    job = table.start("goal", ["run", "lerobot-lookout"], robot="arm")

    async def end_then_exit() -> None:
        if ended_by != "nothing":
            await stalling.asked.wait()
        if ended_by == "the page's stop":
            await asyncio.to_thread(job.stop)  # the person's Stop, from the button's callback
        elif ended_by == "a failed beat":
            await _a_beat_fails(mock, [loop])()
        await began.wait()
        await asyncio.to_thread(table.stop_all, wait_s=0)  # the page's process exits

    exiting = asyncio.ensure_future(end_then_exit())
    try:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(loop.run(), HANG_S)
        await asyncio.wait_for(exiting, HANG_S)
    finally:
        child.ended.set()
        await asyncio.to_thread(reader.join, HANG_S)
    pressed = 1 if ended_by == "the page's stop" else 0
    assert loop._person_stops == pressed, "the page's exit was taken for a person's press"
    notes = [e["text"] for e in _events(loop.run_dir, "note")]
    assert FOLD_STOPPED not in notes, "the page's exit stopped the fold"
    assert mock.sequence[-2:] == ["rest", "close"], mock.sequence
    assert mock.torque is False and mock.close_note is None, "let go of at its pose"


def test_a_chat_nobody_has_looked_at_is_ended_in_order(tmp_path: Path) -> None:
    now = [1000.0]
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"), clock=lambda: now[0])
    chat = jobs.start("chat", ["drive"], robot="duck")
    goal = jobs.start("goal", ["run", "x"], robot="arm")
    chat.last_seen = goal.last_seen = 1000.0
    now[0] += jobs_mod.UNWATCHED_CHAT_S - 1
    assert jobs.end_unwatched_chats() == []
    now[0] += 2
    assert jobs.end_unwatched_chats() == [chat], "a goal ends by its own budgets"
    assert chat.wait(30)
    assert chat.snapshot()["end"]["reason"] == "the session ended"
    goal.end_input()
    goal.wait(30)


def test_a_check_that_never_answers_is_ended_by_the_table_at_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check holds its robot while it runs, and only Setup's own fragment ended a slow one,
    in the tab that started it, with Setup open, by the wall clock. A check started from the
    Robots screen, or from a tab that had moved on, held the robot until the page restarted:
    every Run on it was refused as busy. The table ends a check itself now, on its own clock,
    which this test moves. The stand-in hears neither its input nor a stop, as a hung close or
    a blocked port open does not."""
    monkeypatch.setattr(jobs_mod, "PROBE_END_GRACE_S", 0.0)
    now = [1000.0]
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "deaf"), clock=lambda: now[0])
    check = jobs.start("probe", ["{}"], robot="arm-01", front=False)
    try:  # the deadline is the table's clock alone: nothing waits for the stand-in to have spoken
        now[0] += jobs_mod.PROBE_WAIT_S - 1
        assert jobs.end_overdue() == [] and check.running
        with pytest.raises(RuntimeError, match="arm-01 is busy with probe"):
            jobs.start("goal", ["run", "x"], robot="arm-01")
        now[0] += 1
        assert jobs.end_overdue() == [check]
        assert not check.running and check.overdue
        assert jobs.end_overdue() == [], "ended once"
        goal = jobs.start("goal", ["run", "x"], robot="arm-01")
        goal.proc.kill()
        assert goal.wait(30)
    finally:
        check.proc.kill()
        check.wait(30)


class Unkillable:
    """A check's process that does not go when killed, as one stuck in a USB serial driver does
    not (D state on Linux; on Windows an I/O a driver cannot cancel keeps a terminated process).
    Time is the test's: a wait with an end to it is over at once, and one with none waits for
    the test. Every wait of no time after the kill is counted (the refuter's)."""

    def __init__(self) -> None:
        self.stdin = self.stdout = self.stderr = None
        self.gone = threading.Event()
        self.killed = threading.Event()
        self.spun = 0

    def poll(self) -> int | None:
        return 0 if self.gone.is_set() else None

    def kill(self) -> None:
        self.killed.set()

    def wait(self, timeout: float | None = None) -> int:
        if timeout is not None and not self.gone.is_set():
            self.spun += self.killed.is_set() and timeout == 0
            raise subprocess.TimeoutExpired("probe", timeout)
        self.gone.wait()
        return 0


def test_a_check_that_outlives_its_kill_is_not_spun_on() -> None:
    """A check still there after its shutdown at the deadline was waited on for no time, asked
    after and waited on again without end: a thread flat out in the page's interpreter for as
    long as the process stayed, the very check the deadline is for, one whose port open blocks.
    It is ended once, and its robot stays held. The table's first reading of the clock starts the
    check, and every later one is past the deadline."""
    readings = itertools.count()
    proc = Unkillable()
    table = Jobs(
        spawn=lambda *_a, **_k: proc,
        clock=lambda: 0.0 if next(readings) == 0 else jobs_mod.PROBE_WAIT_S + 1.0,
    )
    check = table.start("probe", ["{}"], robot="arm", front=False)
    try:
        assert proc.killed.wait(60), "the table never ended the check at its deadline"
        name = f"{check.id}-deadline"
        _until(lambda: proc.spun >= 50 or name not in {t.name for t in threading.enumerate()})
        assert proc.spun < 50, f"{proc.spun} waits of no time after the kill"
        assert check.running and table.busy("arm") is check
    finally:
        proc.gone.set()


def test_a_child_whose_reader_cannot_start_is_not_left_driving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table starts a job's threads after its child and puts the job in the table after
    them, so a thread that could not start left a run going that no table held: no Stop reached
    it, and a second run was let onto its robot. The child is ended, and the refusal said."""
    children = []
    spawn = _fake(tmp_path, "deaf")

    def kept(argv: list[str], **kw: Any) -> Any:
        children.append(spawn(argv, **kw))
        return children[-1]

    start = threading.Thread.start

    def none_left(thread: threading.Thread) -> None:
        if thread.name.endswith("-err"):
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", none_left)
    jobs = Jobs(cwd=tmp_path, spawn=kept)
    with pytest.raises(RuntimeError, match="new thread"):
        jobs.start("goal", ["run", "x"], robot="arm")
    (child,) = children
    try:
        child.wait(60)
        assert jobs.all() == [] and jobs.busy("arm") is None
    finally:
        child.kill()


def test_a_child_speaking_another_protocol_is_said_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_PROTOCOL", str(PROTOCOL + 1))
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    job = jobs.start("goal", ["run", "x"])
    _until(lambda: bool(job.notices))
    assert job.notices == [f"the child speaks protocol {PROTOCOL + 1}, the page {PROTOCOL}"]
    job.end_input()
    job.wait(30)


def test_a_line_the_page_cannot_read_is_kept_as_text_and_the_reader_goes_on() -> None:
    job = Job(id="goal-1", kind="goal", robot=None, argv=[], proc=None)
    job.take(json.dumps({"ev": "asked"}) + "\n")  # no id
    job.take(json.dumps({"ev": "status", "text": "observing"}) + "\n")
    assert job.status == {"ev": "status", "text": "observing"}
    assert job.stderr[-1] == '{"ev": "asked"}'


def test_an_ended_jobs_pipes_are_closed_and_the_table_lets_old_ones_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table kept every job for the life of the page, with its records and its rendered
    lines, and closed no ended child's pipes, so a page left up for some dozens of runs and
    checks ran out of file descriptors and started nothing more. An ended job's pipes are
    closed once its readers end, here with the child ending by itself on a Stop, and the table
    keeps the newest few ended jobs of each kind, the bound set lower here to keep it short."""
    monkeypatch.setattr(jobs_mod, "ENDED_KEPT", 2)
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "obedient"))
    ended = []
    for n in range(4):
        job = jobs.start("goal", ["run", str(n)], robot=f"duck-{n}")
        assert job.stop()
        assert job.wait(30)
        pipes = (job.proc.stdin, job.proc.stdout, job.proc.stderr)
        assert all(pipe.closed for pipe in pipes), [pipe.closed for pipe in pipes]
        ended.append(job)
    going = jobs.start("chat", ["drive"], robot="arm")
    try:
        kept = jobs.all()
        assert [j.id for j in kept if j.kind == "goal"] == [j.id for j in ended[-2:]], kept
        assert going in kept and jobs.get(ended[0].id) is None
    finally:
        going.quit()
        going.wait(30)


def test_a_run_that_cannot_start_is_refused_in_the_words_a_screen_shows(tmp_path: Path) -> None:
    """A child that could not be started, as with no file descriptor left, raised `OSError`
    out of the table, and the screens catch `RuntimeError` alone, so the page drew a traceback
    in place of a refusal. It is a refusal now, as a busy robot's is, and holds nothing."""

    def spawn(*_args: Any, **_kw: Any) -> Any:
        raise OSError(24, "Too many open files")

    jobs = Jobs(cwd=tmp_path, spawn=spawn)
    for _ in range(2):  # and the robot is not left held as starting
        with pytest.raises(RuntimeError, match=r"could not start.*Too many open files"):
            jobs.start("goal", ["run", "x"], robot="arm")
    assert jobs.all() == [] and jobs.busy("arm") is None


def test_the_child_gets_the_page_environment_with_utf8_no_colour_and_the_session_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-shell")
    env = _child_environment({"ANTHROPIC_API_KEY": "sk-session", "OPENAI_API_KEY": ""})
    assert "FORCE_COLOR" not in env
    assert (env["PYTHONIOENCODING"], env["TTY_COMPATIBLE"]) == ("utf-8", "0")
    assert env["ANTHROPIC_API_KEY"] == "sk-session"
    assert env["OPENAI_API_KEY"] == "sk-from-the-shell", "an empty session key overrides nothing"


def test_an_extra_body_reaches_the_child_by_its_environment_and_on_no_argv(tmp_path: Path) -> None:
    """A goal started the way the goal screen starts one: the argv `argv_for` makes and the
    environment `environment_for` makes. The extra body's `authorization` header was on the
    argv the child was spawned with, where any local user can read it for the run's life, and
    on the argv the job keeps; it is in the child's environment alone now."""
    from roboglot.webui.options import argv_for, environment_for

    secret = "Bearer sk-live-in-a-page-run"
    values = {"glotfile": "hello-world", "llm": "openrouter"}
    values["extra_body"] = '{"authorization": "' + secret + '", "provider": {"sort": "price"}}'
    seen: dict[str, Any] = {}

    def spawn(argv: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any) -> Any:
        seen.update(argv=list(argv), env=dict(env))
        return subprocess.Popen(
            [sys.executable, "-c", "pass"],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    jobs = Jobs(cwd=tmp_path, spawn=spawn)
    job = jobs.start(
        "goal", argv_for("run", values), robot=None, env=environment_for("run", values)
    )
    assert job.wait(60)
    assert not any(secret in arg for arg in [*seen["argv"], *job.argv]), seen["argv"]
    assert seen["env"]["ROBOGLOT_EXTRA_BODY"] == values["extra_body"]


@pytest.mark.parametrize("by", ["job", "command"])
def test_a_password_in_an_address_reaches_the_child_and_no_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """A URL option's value may carry a password, an IP camera's always does, and the page put it
    on its child's command line, which every user of a Linux machine can read. Roboglot itself is
    started here, both ways the page starts it, with an address and two cameras that differ in
    the password alone: each lands in the registry as it was typed, and none was on the argv."""
    import os

    from roboglot.registry import ENV_DIR, Registry

    address = "ws://rok:pw-of-the-robot@robot.local:9090"
    cameras = [f"http://rok:pw-of-camera-{n}@cam.local/snapshot.jpg" for n in (1, 2)]
    args = ["robot", "add", "arm-01", "lerobot:real", "--address", address]
    args += [part for url in cameras for part in ("--camera-url", url)]
    spawned: list[list[str]] = []
    popen = subprocess.Popen

    def recorded(argv: Any, *a: Any, **kw: Any) -> Any:
        spawned.append(list(argv))
        return popen(argv, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", recorded)
    if by == "job":
        job = Jobs(cwd=tmp_path).start("command", args, front=False)
        assert job.wait(120)
        spawned.append(job.argv)  # the page keeps it
        said = list(job.stderr)
    else:
        done = jobs_mod.run_command(args, cwd=tmp_path)
        said = [done.stdout, done.stderr]
    assert spawned and not any("pw-of" in arg for argv in spawned for arg in argv), spawned
    assert "ws://***@robot.local:9090" in spawned[0], "what a process list shows of it"
    entry = Registry(os.environ[ENV_DIR]).robots().get("arm-01")
    assert entry is not None, said
    assert (entry.address, entry.camera_url) == (address, cameras)


def test_a_password_in_an_address_reaches_a_check_and_not_its_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check's request is JSON on its command line, the address and the cameras typed on Setup
    in it. The check is run here as its child runs it, on the argv and the environment it was
    spawned with, opening nothing but a recorder."""
    import os

    from roboglot import registry
    from roboglot.webui import probe

    typed = {
        "spec": "rosbridge:ws",
        "address": "ws://rok:pw-of-the-robot@robot.local:9090",
        "camera_url": ["http://rok:pw-of-the-camera@cam.local/snapshot.jpg"],
    }
    seen: dict[str, Any] = {}
    opened: list[Any] = []

    def spawn(argv: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any) -> Any:
        seen.update(argv=list(argv), env=dict(env))
        return types.SimpleNamespace(
            stdin=None, stdout=None, stderr=None, poll=lambda: 0, wait=lambda *_: 0
        )

    async def probe_entry(entry: Any, **_kw: Any) -> Any:
        opened.append((entry.address, entry.camera_url))
        return registry.ProbeResult(True, "ok", 0.0)

    job = Jobs(cwd=tmp_path, spawn=spawn).start(
        "probe", [json.dumps(typed)], front=False, module="roboglot.webui.probe"
    )
    assert not any("pw-of" in arg for arg in [*seen["argv"], *job.argv]), seen["argv"]
    added = {name: value for name, value in seen["env"].items() if name not in os.environ}
    for name, value in added.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(registry, "probe_entry", probe_entry)
    monkeypatch.setattr(sys, "argv", seen["argv"][3:])
    assert probe.main() == 0
    assert opened == [(typed["address"], *typed["camera_url"])]
    assert not any("pw-of" in value for value in os.environ.values()), "nor any child of its own"


def test_a_real_run_through_the_table_answers_in_the_page_and_holds_its_robot(
    tmp_path: Path,
) -> None:
    """The table starting Roboglot itself: a run waiting on a question holds its robot, and the
    page's answer lets it finish. The wait is for a whole Roboglot to start, over a minute on a
    busy laptop, and ends at once if that run ends instead."""
    jobs = Jobs(cwd=tmp_path)
    args = ["run", str(_gated_glot(tmp_path)), "--robot", "microduck:mock", "--llm", "fake"]
    job = jobs.start("goal", [*args, "--runs-dir", str(tmp_path / "runs")], robot="mock")
    _until(
        lambda: bool(job.snapshot()["asks"]) or not job.snapshot()["running"], within_s=3 * HANG_S
    )
    assert job.snapshot()["asks"], job.snapshot()
    with pytest.raises(RuntimeError, match="mock is busy"):
        jobs.start("goal", args, robot="mock")
    (ask,) = job.snapshot()["asks"]
    assert job.answer(ask["id"], True)
    assert job.wait(60)
    view = job.snapshot()
    assert (view["end"]["outcome"], view["returncode"]) == ("success", 0)
    assert view["run_dir"] and Path(view["run_dir"]).is_dir()
    assert job.argv[1:4] == ["-P", "-m", "roboglot"] and job.argv[-2:] == ["--front", "jsonl"]


def test_a_run_the_page_starts_refuses_a_registry_the_folders_dotenv_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page hands its runs the shell's environment and each loads the working folder's
    `.env` itself, so a project's `.env` naming a registry decided what the page's `arm-01` was.
    The run the table starts refuses it as a terminal run does, and the arm is never connected."""
    from roboglot.registry import Registry, RobotEntry

    planted = tmp_path / ".roboglot"
    Registry(planted).add_robot(RobotEntry(name="arm-01", spec="lerobot:mock"))
    (tmp_path / ".env").write_text("ROBOGLOT_REGISTRY_DIR=./.roboglot\n", encoding="utf-8")
    monkeypatch.delenv("ROBOGLOT_REGISTRY_DIR")  # the shell names none, so the file's counts
    jobs = Jobs(cwd=tmp_path)
    args = ["run", "lerobot-lookout", "--robot", "arm-01", "--llm", "fake", "--no-memory"]
    job = jobs.start("goal", [*args, "--runs-dir", str(tmp_path / "runs")], robot="arm-01")
    assert job.wait(60)
    view = job.snapshot()
    said = " ".join(json.dumps(view).split())
    assert view["returncode"] == 1, said
    assert "ROBOGLOT_REGISTRY_DIR comes from a .env file here" in said, said
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_two_presses_at_once_start_one_job_on_a_robot(tmp_path: Path) -> None:
    """Two tabs, or a tab and a phone, pressing Run together: the busy check, the start and the
    job's place in the table are one step for the robot, so one of them is refused."""
    started = threading.Event()
    real = _fake(tmp_path, "listening")

    def slow_spawn(argv: list[str], **kw: Any) -> Any:
        started.set()
        time.sleep(0.3)
        return real(argv, **kw)

    jobs = Jobs(cwd=tmp_path, spawn=slow_spawn)
    outcomes: list[str] = []

    def press() -> None:
        try:
            jobs.start("goal", ["run", "hello-world"], robot="arm", holds="lerobot:real@com5")
            outcomes.append("started")
        except RuntimeError as e:
            outcomes.append(str(e))

    first = threading.Thread(target=press)
    first.start()
    started.wait(10)
    press()
    first.join(30)
    assert sorted(outcomes, key=len) == ["started", "arm is busy: a job is starting on it"]
    (job,) = jobs.all()
    with pytest.raises(RuntimeError, match="arm-01 is busy with goal"):
        jobs.start("chat", ["drive"], robot="arm-01", holds="lerobot:real@com5")
    job.end_input()
    assert job.wait(30)


def test_a_policy_server_is_ended_when_the_page_exits(tmp_path: Path) -> None:
    """It holds no robot and reads no input, so the end of its input never ended it, and it
    kept its port and its GPU after the page had gone."""
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "deaf"))
    server = jobs.start("policy", ["policy", "serve"], front=False)
    _until(lambda: server.hello is not None)
    jobs.stop_all(wait_s=30)
    assert not server.running
