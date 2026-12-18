"""The sandbox's host fails closed: it runs a program only in a child that holds every cap of
CHILD_CAPS, which is Windows for now. On Linux and macOS it refuses before any process starts. On
Windows a child that cannot set its caps says why and ends before it reads a line of the program,
and the host raises that as a refusal, never as a failure of the program.

The tests that start no process run on every system, with sys.platform set to Linux's and macOS's
where they stand for those systems. The ones that start the child, or a stand-in for it, run on
Windows and skip elsewhere with the host's refusal, all but two, which run on every system: the
host as it is, which starts the child on Windows and refuses elsewhere with nothing started, and
the child itself, sent nothing, which refuses on Linux and macOS too."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from roboglot_caap.hashing import LOADED
from roboglot_caap.runner import policy_host
from roboglot_caap.runner.policy_host import (
    CHILD_CAPS,
    PolicyHost,
    SandboxRefused,
    caps_in_force,
    sandbox_refusal,
)
from roboglot_caap.runner.sandbox import check_ast
from roboglot_caap.so101.skills import SKILL_NAMES
from tests.caap_helpers import skip_where_the_host_refuses

REPO = Path(__file__).resolve().parents[1]
SYSTEMS = {"linux": "Linux", "darwin": "macOS"}
# what reaches a skill at once, if it runs
CALLS_A_SKILL = "PARAMS = {}\ndef run(s):\n    s.mark('ran')\n    return 'done'\n"
UNCAPPED = "the sandbox's child could not cap its own memory and CPU time, so it ran no program: "


class Skills:
    """Answers every skill a program may call, and records the call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name not in SKILL_NAMES:
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> None:
            self.calls.append(name)

        return call


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every process a Popen starts during the test, however it was imported. One starts only where
    sys.platform says Windows: anywhere else the attempt fails the test, and nothing starts."""
    started: list[Any] = []
    real = subprocess.Popen._execute_child

    def record(self: subprocess.Popen[Any], args: Any, *rest: Any, **kw: Any) -> Any:
        started.append(args)
        if sys.platform != "win32":
            raise AssertionError(f"a process was started on {sys.platform}: {args!r}")
        return real(self, args, *rest, **kw)

    monkeypatch.setattr(subprocess.Popen, "_execute_child", record)
    return started


def test_the_caps_in_force_name_the_one_system_that_runs_programs() -> None:
    assert CHILD_CAPS == {"memory_mb": 512, "cpu_s": 600, "processes": 1}
    assert caps_in_force("win32") == CHILD_CAPS and sandbox_refusal("win32") is None
    for platform, system in SYSTEMS.items():
        assert caps_in_force(platform) == {}
        refusal = sandbox_refusal(platform)
        assert refusal is not None and f" on {system}: " in refusal, refusal
        assert "programs run on Windows only for now" in refusal, refusal
        assert "\n" not in refusal and len(refusal) <= policy_host.MAX_ERROR_CHARS
    assert caps_in_force() == caps_in_force(sys.platform)
    assert sandbox_refusal() == sandbox_refusal(sys.platform)


@pytest.mark.parametrize("platform", list(SYSTEMS))
def test_on_linux_and_macos_the_host_refuses_before_any_process_starts(
    platform: str, monkeypatch: pytest.MonkeyPatch, spawned: list[Any]
) -> None:
    """On every system, with sys.platform set to the one it stands for. The program is CaaP's seed,
    which passes the static check, so the refusal is all that stops it."""
    seed = (REPO / "caap" / "policies" / "seed_policy.py").read_text(encoding="utf-8")
    assert check_ast(seed) == []
    monkeypatch.setattr(sys, "platform", platform)
    skills = Skills()
    host = PolicyHost(timeout_s=5)
    with pytest.raises(SandboxRefused) as refused:
        host.run_policy(seed, skills)
    assert str(refused.value) == sandbox_refusal(platform)
    assert f" on {SYSTEMS[platform]}: programs run on Windows only for now" in str(refused.value)
    with pytest.raises(SandboxRefused):
        host.start(skills)
    assert not host.exec_snippet("1 + 1").ok
    assert spawned == [], "a process was started"
    assert host._proc is None and skills.calls == []


def test_the_host_runs_a_program_only_on_the_system_that_caps_its_child(
    spawned: list[Any],
) -> None:
    """On the system the suite runs on, as it is: Windows starts the child and runs the program,
    and Linux and macOS refuse with no process started. On every system."""
    skills = Skills()
    if sys.platform == "win32":
        result = PolicyHost(timeout_s=20).run_policy(CALLS_A_SKILL, skills)
        assert result.ok and result.returned == "done", result
        assert skills.calls == ["mark"]
        assert spawned == [[sys.executable, "-m", "roboglot_caap.runner.policy_host"]], spawned
    else:
        with pytest.raises(SandboxRefused, match="programs run on Windows only for now"):
            PolicyHost(timeout_s=5).run_policy(CALLS_A_SKILL, skills)
        assert spawned == [] and skills.calls == []


def test_the_child_says_whether_it_holds_its_caps_before_it_reads_anything(tmp_path: Path) -> None:
    """The child itself, sent nothing, on every system: on Windows it says it is ready, with the
    caps it read back from its job object and the digest of the source it runs, which is the one
    this process loaded, and elsewhere it refuses in the host's words and ends, so a host that
    started it there would still run no program."""
    proc = subprocess.run(
        [sys.executable, "-m", "roboglot_caap.runner.policy_host"],
        input="",
        cwd=tmp_path,
        env=PolicyHost()._child_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    said = [json.loads(line) for line in proc.stdout.splitlines()]
    if sys.platform == "win32":
        assert said == [{"op": "ready", "caps": CHILD_CAPS, "source": LOADED}], (said, proc.stderr)
        assert proc.returncode == 0, proc.stderr
    else:
        assert said == [{"op": "refused", "reason": sandbox_refusal()}], (said, proc.stderr)
        assert proc.returncode == 4, proc.stderr


# -------------------------------------------------------------- Windows: a job object that fails
INJECTOR = r'''
"""The sandbox's child, started as `python -m` starts it, with one call it makes to Windows
answered by a stand-in: `fails:<call>` returns failure with error 5, `lies:<call>` returns success
and does nothing, `raises:WinDLL` cannot load kernel32 at all, and `none` changes nothing."""
import ctypes, runpy, sys

how, _, call = sys.argv.pop(1).partition(":")
real = ctypes.WinDLL


class Kernel32:
    def __init__(self, *args, **kwargs):
        self.__dict__["_dll"] = real(*args, **kwargs)

    def __getattr__(self, name):
        if name != call:
            return getattr(self._dll, name)

        def stand_in(*args):
            if how == "lies":
                return 1
            ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
            return 0

        self.__dict__[name] = stand_in  # so the argtypes the child sets on it stay
        return stand_in


def no_kernel32(*args, **kwargs):
    raise OSError("kernel32 could not be loaded")


if how == "raises":
    ctypes.WinDLL = no_kernel32
elif how != "none":
    ctypes.WinDLL = Kernel32
runpy.run_module("roboglot_caap.runner.policy_host", run_name="__main__", alter_sys=True)
'''

# each failure, and what the child says of it
INJECTED = {
    "fails:CreateJobObjectW": "CreateJobObjectW failed (Windows error 5)",
    "fails:SetInformationJobObject": "SetInformationJobObject failed (Windows error 5)",
    "fails:AssignProcessToJobObject": "AssignProcessToJobObject failed (Windows error 5)",
    "fails:GetErrorMode": "SetErrorMode left crash dialogs on",
    "fails:IsProcessInJob": "IsProcessInJob failed (Windows error 5)",
    "fails:QueryInformationJobObject": "QueryInformationJobObject failed (Windows error 5)",
    # a call that says it worked and did not: what the job object gives back gives it away
    "lies:SetInformationJobObject": "its job object holds the limits 0x0",
    "lies:AssignProcessToJobObject": "this process is not in its job object",
    "lies:IsProcessInJob": "this process is not in its job object",
    "lies:QueryInformationJobObject": "its job object holds the limits 0x0",
    "raises:WinDLL": "OSError: kernel32 could not be loaded",
}


class StandInHost(PolicyHost):
    """A host whose child is a command of the test's, started as the host starts its own."""

    def __init__(self, command: list[str], **kw: Any) -> None:
        super().__init__(**kw)
        self.command = command
        self.started: subprocess.Popen[str] | None = None

    def _child_command(self) -> list[str]:
        return self.command

    def _await_caps(self, proc: subprocess.Popen[str], errors: Any) -> None:
        self.started = proc
        super()._await_caps(proc, errors)


def injected(tmp_path: Path, how: str) -> StandInHost:
    script = tmp_path / "injector.py"
    script.write_text(INJECTOR, encoding="utf-8")
    return StandInHost([sys.executable, str(script), how], timeout_s=20, cwd=tmp_path)


def test_the_stand_in_for_windows_changes_nothing_by_itself(tmp_path: Path) -> None:
    """With nothing injected the child it starts runs the program, so each refusal below is the
    failure injected, and the caps are those the real child sets."""
    skip_where_the_host_refuses()
    skills = Skills()
    result = injected(tmp_path, "none").run_policy(CALLS_A_SKILL, skills)
    assert result.ok and result.returned == "done", result
    assert skills.calls == ["mark"]


@pytest.mark.parametrize("how", list(INJECTED))
def test_a_job_object_that_fails_to_set_up_ends_the_child_before_the_program(
    tmp_path: Path, how: str
) -> None:
    skip_where_the_host_refuses()
    skills = Skills()
    host = injected(tmp_path, how)
    with pytest.raises(SandboxRefused) as refused:
        host.run_policy(CALLS_A_SKILL, skills)
    assert str(refused.value) == UNCAPPED + INJECTED[how]
    assert skills.calls == [], "the program ran"
    assert host._proc is None and host.started is not None and host.started.poll() is not None


def test_a_child_that_cannot_cap_itself_reads_no_line_of_the_program(tmp_path: Path) -> None:
    """Started by hand with a program already waiting on its stdin: it refuses and ends, and
    neither calls a skill nor finishes the program."""
    skip_where_the_host_refuses()
    script = tmp_path / "injector.py"
    script.write_text(INJECTOR, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "fails:AssignProcessToJobObject"],
        input=json.dumps({"op": "run_policy", "src": CALLS_A_SKILL}) + "\n",
        cwd=tmp_path,
        env=PolicyHost()._child_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    said = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [message["op"] for message in said] == ["refused"], said
    assert said[0]["reason"] == UNCAPPED + INJECTED["fails:AssignProcessToJobObject"], said
    assert proc.returncode == 4, proc.stderr


# -------------------------------------------------- Windows: a child that does not say it is capped
SAY = r"""
import json, sys, time
def say(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
"""
ESC = chr(27)

# what a child says first, and what of it the refusal says
STAND_INS: dict[str, tuple[str, str]] = {
    "ends_at_once": ("sys.exit(0)", "ended with exit code 0 before it said"),
    "crashes": ("raise ImportError('a broken install')", "ImportError: a broken install"),
    "more_memory": (
        f"say({{'op': 'ready', 'caps': {{**{CHILD_CAPS!r}, 'memory_mb': 4096}}}})",
        "holds the caps",
    ),
    "no_caps": ("say({'op': 'ready', 'caps': {}})", "holds the caps {}"),
    "done_first": (
        "say({'op': 'done', 'ok': True, 'returned': 'done'})",
        "said something else before it said it had capped itself",
    ),
    "malformed": (
        'sys.stdout.write(\'{"op": "ready", "caps": \\n\'); sys.stdout.flush()',
        "sent a malformed message before it said it had capped itself, so it ran no program: "
        "not JSON",
    ),
    # nested deeper than any message of the child's, with "op" second
    "deep": (
        "caps = []\nfor _ in range(199):\n    caps = [caps]\nsay({'caps': caps, 'op': 'ready'})",
        "sent a malformed message before it said it had capped itself, so it ran no program: "
        f"nested deeper than {policy_host.MAX_MESSAGE_DEPTH} levels",
    ),
    "oversize": ("sys.stdout.write('x' * 300_000 + '\\n'); sys.stdout.flush()", "flooded"),
    # more than MAX_TOTAL_CHARS of stray output, in lines that are each short enough
    "chatty": (
        "for _ in range(20):\n    print('x' * 250_000, flush=True)",
        "flooded its output before it said it had capped itself",
    ),
    "loud_refusal": (
        "say({'op': 'refused', 'reason': '\\x1b[31mred\\x1b[0m\\nnext line ' + 'x' * 5000})",
        "?[31mred?[0m next line xxx",
    ),
}


def stand_in(tmp_path: Path, body: str) -> StandInHost:
    script = tmp_path / "stand_in.py"
    script.write_text(SAY + body + "\ntime.sleep(60)\n", encoding="utf-8")
    return StandInHost([sys.executable, str(script)], timeout_s=20, cwd=tmp_path)


@pytest.mark.parametrize("case", list(STAND_INS))
def test_the_host_sends_no_program_to_a_child_that_does_not_say_it_is_capped(
    tmp_path: Path, case: str
) -> None:
    skip_where_the_host_refuses()
    body, said = STAND_INS[case]
    host = stand_in(tmp_path, body)
    with pytest.raises(SandboxRefused) as refused:
        host.run_policy(CALLS_A_SKILL, Skills())
    text = str(refused.value)
    assert said in text, text
    assert ESC not in text and "\n" not in text and len(text) <= policy_host.MAX_ERROR_CHARS, text
    assert host._proc is None and host.started is not None and host.started.poll() is not None


def test_a_child_that_keeps_silent_is_stopped_and_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skip_where_the_host_refuses()
    monkeypatch.setattr(policy_host, "CHILD_START_S", 1.0)
    host = stand_in(tmp_path, "pass")
    t0 = time.monotonic()
    with pytest.raises(SandboxRefused, match="did not say within 1 s that it had capped itself"):
        host.run_policy(CALLS_A_SKILL, Skills())
    assert time.monotonic() - t0 < 30
    assert host._proc is None and host.started is not None and host.started.poll() is not None


def test_a_stop_from_another_thread_as_the_child_starts_leaves_no_child_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The program runner stops its host from the policy loop's thread on a reset or a close, and
    that stop can land after start() started the child and before it took the child as its own.
    There the stop finds no child to end, so start() asks, under the lock the stop counts itself
    under, whether one came: the child it started is killed, start() raises, and the program never
    runs. Before, the child lived on and ran the program after its segment had ended."""
    skip_where_the_host_refuses()
    host = PolicyHost(timeout_s=20)
    skills = Skills()
    started: list[subprocess.Popen[str]] = []
    real = subprocess.Popen

    def started_then_stopped(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        proc = real(*args, **kwargs)
        started.append(proc)
        stopper = threading.Thread(target=host.stop)
        stopper.start()
        stopper.join(timeout=30)
        assert not stopper.is_alive(), "stop() waited on the start() it landed in"
        return proc

    monkeypatch.setattr(subprocess, "Popen", started_then_stopped)
    with pytest.raises(SandboxRefused, match="was stopped as it started"):
        host.run_policy(CALLS_A_SKILL, skills)
    assert len(started) == 1 and host._proc is None
    assert started[0].poll() is not None, "the child the stop missed was left running"
    assert skills.calls == [], "the program ran after the stop"


def test_stray_output_before_the_child_says_it_is_capped_is_passed_over(tmp_path: Path) -> None:
    """As the host passes over output that is not protocol while a program runs."""
    skip_where_the_host_refuses()
    ready = f"say({{'op': 'ready', 'caps': {CHILD_CAPS!r}, 'source': {LOADED!r}}})"
    host = stand_in(tmp_path, f"print('hello', flush=True)\n{ready}")
    host.start(Skills())
    try:
        assert host._proc is not None and host._proc.poll() is None
    finally:
        host.stop()


HELD = (LOADED or "")[:12]
OTHER_SOURCE: dict[str, tuple[str, str]] = {
    "another": (
        f"say({{'op': 'ready', 'caps': {CHILD_CAPS!r}, 'source': '{'0' * 64}'}})",
        f"the sandbox's child runs roboglot-caap source 000000000000, not the {HELD} this "
        "process loaded: roboglot-caap changed on disk, so it ran no program",
    ),
    "unread": (
        f"say({{'op': 'ready', 'caps': {CHILD_CAPS!r}, 'source': ''}})",
        "the sandbox's child could not read the roboglot-caap source it runs, so it ran no program",
    ),
    "unsaid": (
        f"say({{'op': 'ready', 'caps': {CHILD_CAPS!r}}})",
        "the sandbox's child could not read the roboglot-caap source it runs, so it ran no program",
    ),
}
"""What a capped child says of the source it runs, where it is not the one this process loaded,
and the host's refusal of it."""


@pytest.mark.parametrize("case", list(OTHER_SOURCE))
def test_the_host_runs_no_program_in_a_child_that_runs_other_source(
    tmp_path: Path, case: str
) -> None:
    """The child starts from disk at every episode, after a server started or while a check
    plays, so code changed on disk since this process loaded its own is what it would run: it
    runs nothing unless it says the source this process loaded, read once its imports are done."""
    skip_where_the_host_refuses()
    body, said = OTHER_SOURCE[case]
    host = stand_in(tmp_path, body)
    skills = Skills()
    with pytest.raises(SandboxRefused) as refused:
        host.run_policy(CALLS_A_SKILL, skills)
    assert str(refused.value) == said
    assert host._proc is None and host.started is not None and host.started.poll() is not None
    assert skills.calls == [], "the program ran"
