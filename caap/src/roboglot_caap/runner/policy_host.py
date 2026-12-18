"""Sandbox host: runs LLM-written code in a separate process and forwards Skills calls to this one.

Parent and child talk newline-delimited JSON over the child's stdin/stdout. The code sees a proxy
`s` whose methods are exactly roboglot_caap.so101.skills.SKILL_NAMES; anything else is rejected,
and the AST allow-list (roboglot_caap/runner/sandbox.py) runs before the child is even started.
The parent enforces a wall-clock deadline by killing the child (Windows has no signal.alarm or
resource limits).

    host = PolicyHost(timeout_s=40)
    result = host.run_policy(policy_src, skills)           # one-shot, for sim and real trials
    host.start(skills); host.exec_snippet("s.look()"); host.stop()   # persistent, for the agent

Run as `python -m roboglot_caap.runner.policy_host` this module is the child. It starts from the
installed package: nothing puts a checkout on its path, and its working directory is not on its path
either. Keep its imports light: it starts once per episode.

The host fails closed: it runs a program only in a child that has capped its own memory and CPU
time, which is Windows for now (caps_in_force). On Linux and macOS start() raises SandboxRefused
before any process starts. On Windows a child that cannot set every cap says why and ends before it
reads a line of the program, and start() raises that as SandboxRefused too, never as a failure of
the program. The program runner ends a run with the refusal's text.

The child starts from disk at every episode, so with its caps it says the digest of the package's
source it runs, read once its imports are done (`roboglot_caap.hashing.package_digest`), and the
host runs no program in a child whose source is not the one the host's own process loaded
(`roboglot_caap.hashing.LOADED`): code changed on disk after a server started, or while a check
plays, never runs under passes for the code before it.

Defence in depth (the AST check is the first wall, these are the others; see
tests/test_caap_sandbox_redteam.py):
  parent  one protocol line is capped (MAX_MESSAGE_CHARS), so are the bytes and the number of skill
          calls of one run; NaN, Infinity, huge numbers and long strings never reach a Skills
          object; execute() only takes a plan that plan() returned; a safety stop latches until
          start() and a policy that keeps running after it is killed; everything that came from
          the child is bounded and stripped of control characters before it becomes a HostResult;
          the child gets a scrubbed environment
  child   print output is bounded; a Job Object caps memory and CPU time, forbids new processes
          and silences crash dialogs (Windows), and the child reads no program without it; an
          audit hook blocks files, sockets, processes and string exec even if a future hole in the
          AST check hands the policy a real module"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import linecache
import math
import os
import queue
import re
import site
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any

from roboglot_caap.hashing import LOADED, package_digest
from roboglot_caap.runner.sandbox import check_ast, safe_builtins
from roboglot_caap.so101.skills import SKILL_NAMES
from roboglot_caap.so101.types import HostResult, PlanResult, SafetyStop

_PLAN_KEY = "__plan__"
_TRACEBACK_LINES = 15

# ---- limits (all documented in tests/test_caap_sandbox_redteam.py) -----------------------------
MAX_MESSAGE_CHARS = 256 * 1024  # one protocol line, either direction
# How deep the brackets of one line from the child may nest. The deepest the child sends is a call
# whose argument is nested as deep as _check_value lets it, MAX_ARG_DEPTH: 2 levels of envelope and
# 9 of argument, 11. json.loads is no bound of its own: up to Python 3.13 it stops at a fixed count
# of levels whatever the stack, about 3,000 on Windows, and from 3.14 it nests as deep as the
# thread's stack lets it.
MAX_MESSAGE_DEPTH = 32
MAX_TOTAL_CHARS = 4 * 1024 * 1024  # everything the child sends during one run or snippet
MAX_CALLS = 2_000  # skill calls during one run or snippet (a real policy makes tens)
MAX_QUEUED_LINES = 1_000  # unread protocol lines before the child counts as flooding
MAX_ARG_STR = 4_000  # one string argument of a skill call
MAX_ARG_ITEMS = 2_000  # numbers, strings and containers in one call
MAX_ARG_DEPTH = 8
MAX_ABS_NUMBER = 1e4  # metres, degrees, seconds, percent: nothing real comes near this
MAX_DURATION_S = 120.0  # one `duration` or one plan time: the run's own timeout is 40 s
MAX_OUTPUT_CHARS = 20_000  # what a policy may print during one run or snippet
MAX_RETURNED_CHARS = 500  # the verdict of a policy, or the repr of a snippet's last expression
MAX_ERROR_CHARS = 1_000
MAX_TRACE_LINE_CHARS = 300
MAX_LOG_LINES = 400
MAX_LOG_LINE_CHARS = 500
MAX_LOG_CHARS = 40_000
STOP_GRACE_S = 2.0  # how long a policy may keep running after a safety stop
CHILD_MEMORY_MB = 512  # commit limit of the child (Windows job object)
# CPU seconds before the OS ends a child nobody is waiting for any more (orphan of a crashed parent)
CHILD_CPU_S = 600
# Every cap a child holds before it reads a line of a program: its committed memory in MB, its CPU
# time in seconds, and how many processes it may be, itself included
CHILD_CAPS: dict[str, int] = {"memory_mb": CHILD_MEMORY_MB, "cpu_s": CHILD_CPU_S, "processes": 1}
# How long start() waits for a new child to say it has capped itself. It says so within a second;
# a cold start on a busy machine takes a few.
CHILD_START_S = 30.0

# the only environment variables the child inherits: no API keys, no tokens, no user paths
_ENV_KEEP = frozenset(
    {
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "PATH",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "PYTHONHOME",
    }
)


# ----------------------------------------------------------------------------- encoding helpers
def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if hasattr(obj, "tolist"):  # numpy arrays and scalars
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return repr(obj)[:MAX_ARG_STR]


def _dumps(obj: Any) -> str:
    # pure ASCII on the wire: no character, not even a lone surrogate, can break the pipe's encoding
    return json.dumps(obj, default=_json_default, ensure_ascii=True)


def _encode(value: Any) -> Any:
    """Skill results and arguments -> JSON-safe values (PlanResult is tagged)."""
    if isinstance(value, PlanResult):
        data = dataclasses.asdict(value)
        data[_PLAN_KEY] = True
        return data
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def _decode_parent(value: Any) -> Any:
    """JSON -> Python on the parent side: tagged dicts become PlanResult again."""
    if isinstance(value, dict):
        if value.get(_PLAN_KEY):
            fields = {f.name for f in dataclasses.fields(PlanResult)}
            return PlanResult(**{k: v for k, v in value.items() if k in fields})
        return {k: _decode_parent(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_parent(v) for v in value]
    return value


class _PlanView:
    """Child-side view of a PlanResult: attribute access, readable str."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.__dict__.update({k: v for k, v in data.items() if k != _PLAN_KEY})
        self.__dict__[_PLAN_KEY] = True

    def __str__(self) -> str:
        return str(PlanResult(**{k: v for k, v in self.__dict__.items() if k != _PLAN_KEY}))

    __repr__ = __str__


def _decode_child(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get(_PLAN_KEY):
            return _PlanView(value)
        return {k: _decode_child(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_child(v) for v in value]
    return value


def _encode_child(value: Any) -> Any:
    if isinstance(value, _PlanView):
        return dict(value.__dict__)
    if isinstance(value, (list, tuple)):
        return [_encode_child(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode_child(v) for k, v in value.items()}
    return value


# ------------------------------------------------------------------------- argument validation
class _Rejected(ValueError):
    """An argument the host refuses to forward to a Skills object."""


class _NonFinite:
    """What json.loads yields for NaN, Infinity and -Infinity, so that the call can still be
    answered."""


_NONFINITE = _NonFinite()
_OVERSIZE = object()  # pump -> executor: a protocol line was longer than MAX_MESSAGE_CHARS
_FLOOD = object()  # pump -> executor: the child wrote faster than the parent reads


def _check_durations(name: str, args: list[Any], kwargs: dict[str, Any]) -> None:
    """A skill runs synchronously in the parent, where the deadline cannot interrupt it, so a policy
    must not be able to ask for an hour-long `look(duration=...)` or a plan that arrives in a
    day."""
    import inspect

    from roboglot_caap.so101.skills import Skills

    try:
        bound = (
            inspect.signature(getattr(Skills, name)).bind_partial(None, *args, **kwargs).arguments
        )
    except (TypeError, AttributeError):
        return  # wrong arity or an unknown name: the Skills object reports that itself
    seconds = [bound.get(key) for key in ("duration", "duration_s")]
    if name == "plan":  # waypoints are (x, y, z, yaw_deg, t_arrive_s, grip)
        for waypoint in bound.get("waypoints") or []:
            if isinstance(waypoint, (list, tuple)) and len(waypoint) > 4:
                seconds.append(waypoint[4])
    for value in seconds:
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > MAX_DURATION_S
        ):
            raise _Rejected(
                f"a duration of {value:g} s is longer than the {MAX_DURATION_S:g} s limit"
            )


def _check_value(value: Any, depth: int, budget: list[int]) -> None:
    """Raise _Rejected unless `value` is plain, small data. Runs in the child (before sending, so
    the policy gets a precise error) and again in the parent (the real boundary), on whatever
    arrived."""
    budget[0] -= 1
    if budget[0] < 0:
        raise _Rejected(f"more than {MAX_ARG_ITEMS} values in one call")
    if depth > MAX_ARG_DEPTH:
        raise _Rejected(f"nested deeper than {MAX_ARG_DEPTH} levels")
    if value is None or isinstance(value, bool):
        return
    if value is _NONFINITE:
        raise _Rejected("NaN and Infinity are not allowed; pass finite numbers")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _Rejected("NaN and Infinity are not allowed; pass finite numbers")
        if abs(value) > MAX_ABS_NUMBER:
            raise _Rejected(f"numbers must be within +-{MAX_ABS_NUMBER:g}")
        return
    if isinstance(value, int):
        if abs(value) > MAX_ABS_NUMBER:
            raise _Rejected(f"numbers must be within +-{MAX_ABS_NUMBER:g}")
        return
    if isinstance(value, str):
        if len(value) > MAX_ARG_STR:
            raise _Rejected(f"a string is longer than {MAX_ARG_STR} characters")
        return
    if isinstance(value, _PlanView):
        children: Any = value.__dict__.values()
    elif isinstance(value, (list, tuple, set, frozenset)):
        children = value
    elif isinstance(value, dict):
        children = itertools.chain(value.keys(), value.values())
    else:
        return  # any other object is sent as a short repr by _json_default
    for child in children:
        _check_value(child, depth + 1, budget)


# -------------------------------------------------------------------- cleaning what the child said
def _clean(text: Any, limit: int, *, one_line: bool = False) -> str:
    """Bounded text without control, format (bidi, zero width, tag) or surrogate characters.
    Everything the child produces ends up in prompts, logs and terminals, so none of it may carry
    escape sequences."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text[: limit * 4 + 16]  # never scan megabytes
    text = "".join(c if c in "\t\n" or unicodedata.category(c)[0] != "C" else "?" for c in text)
    if one_line:
        text = " ".join(text.split())
    if len(text) > limit:
        text = text[: max(limit - 3, 0)] + "..."
    return text


def _clean_traceback(text: Any) -> str:
    lines = [
        _clean(line, MAX_TRACE_LINE_CHARS, one_line=True)
        for line in _clean(text, _TRACEBACK_LINES * MAX_TRACE_LINE_CHARS).splitlines()
        if line.strip()
    ]
    return "\n".join(lines[-_TRACEBACK_LINES:])


def _bound_log(lines: list[str]) -> list[str]:
    """At most MAX_LOG_LINES lines and MAX_LOG_CHARS characters; keep the head and the tail."""
    if len(lines) > MAX_LOG_LINES:
        half = MAX_LOG_LINES // 2
        lines = [
            *lines[:half],
            f"... {len(lines) - MAX_LOG_LINES} lines omitted ...",
            *lines[-half:],
        ]
    total, kept = 0, []
    for line in lines:
        total += len(line)
        if total > MAX_LOG_CHARS - 40:  # room for the marker
            kept.append("... output truncated ...")
            break
        kept.append(line)
    return kept


def _clean_lines(text: Any) -> list[str]:
    return [
        _clean(line, MAX_LOG_LINE_CHARS, one_line=True)
        for line in _clean(text, MAX_OUTPUT_CHARS + 100).splitlines()
    ]


# A JSON string, from its opening quote to the quote that closes it, or to the end of the line if
# none does, as json.loads reads one: plain characters, and a backslash with the one it escapes.
# Its quantifiers are possessive, so it never backtracks.
_JSON_STRING = re.compile(r'"(?:[^"\\]++|\\.)*+(?:"|\\?\Z)', re.DOTALL)
_NOT_A_BRACKET = re.compile(r"[^\[\]{}]++")
# an opening bracket of either kind is a step in, 1, and a closing one a step out, -1 as a byte
_STEPS = bytes.maketrans(b"[{]}", b"\x01\x01\xff\xff")


def _nested_deeper_than(line: str, limit: int) -> bool:
    """Whether the brackets of a JSON text nest deeper than `limit` outside its strings: the
    highest running sum of its steps in and out. It counts in C, in time that grows with the
    line's length alone. A string that never closes ends the count, as it ends json.loads, which
    has nested no deeper than the brackets before it."""
    if line.count("[") + line.count("{") <= limit:
        return False  # the brackets inside strings counted too
    brackets = _NOT_A_BRACKET.sub("", _JSON_STRING.sub("", line))
    steps = memoryview(brackets.encode("ascii").translate(_STEPS)).cast("b")
    return max(itertools.accumulate(steps), default=0) > limit


class _Malformed(ValueError):
    """A line the host ends the child for at once, rather than wait for what it sends next."""


def _parse_line(line: str) -> dict[str, Any] | None:
    """One protocol line -> dict, or None for stray output that is not protocol. Raises _Malformed
    for a line nested deeper than MAX_MESSAGE_DEPTH, however it starts, and for one in our own
    framing ({"op") that does not parse. The depth is counted here, because json.loads from Python
    3.14 measures the thread's stack instead of counting levels: on CI it parsed a call nested
    100,000 deep, so the host refused only its argument and then waited out its deadline for the
    child that sent it, rather than ending it at once."""
    if _nested_deeper_than(line, MAX_MESSAGE_DEPTH):
        raise _Malformed(f"nested deeper than {MAX_MESSAGE_DEPTH} levels")
    try:
        data = json.loads(line, parse_constant=lambda _name: _NONFINITE)
    except (ValueError, RecursionError):  # JSONDecodeError is a ValueError
        if line.startswith('{"op"'):  # our own framing, but unreadable
            raise _Malformed("not JSON") from None
        return None
    return data if isinstance(data, dict) else None


def _installed_in_user_site() -> bool:
    """Whether this package lies in the user site, which the child then has to search as well."""
    if not site.ENABLE_USER_SITE:
        return False
    here = Path(__file__).resolve().parents[2]  # the directory that holds `roboglot_caap`
    return os.path.normcase(here) == os.path.normcase(Path(site.getusersitepackages()).resolve())


# ------------------------------------------------------------------------------ the caps, by system
def caps_in_force(platform: str | None = None) -> dict[str, int]:
    """The caps a child of the host holds on a system: this one, or the one `platform` names as
    sys.platform spells it. On Windows a job object holds all of CHILD_CAPS, and the child reads
    them back from it before it reads a line of a program. On Linux and macOS a child holds none:
    the caps there are not written yet, so the host refuses to start a program."""
    if (sys.platform if platform is None else platform) == "win32":
        return dict(CHILD_CAPS)
    return {}


def sandbox_refusal(platform: str | None = None) -> str | None:
    """Why the host starts no program on a system, this one or the one `platform` names, or None
    where its child holds every cap of CHILD_CAPS. The text is whole and on one line, for a person:
    the program runner ends a run with it, and a test that needs a child skips with it."""
    platform = sys.platform if platform is None else platform
    if caps_in_force(platform) == CHILD_CAPS:
        return None
    return _refusal_text(platform)


def _refusal_text(platform: str) -> str:
    system = {"linux": "Linux", "darwin": "macOS"}.get(platform, platform)
    return (
        f"the sandbox starts no program on {system}: programs run on Windows only for now, where "
        "its child caps its own memory and CPU time"
    )


class SandboxRefused(RuntimeError):
    """The host ran no program, because its child would not hold every cap of CHILD_CAPS. start()
    and run_policy() raise it before a child starts on a system without caps, and on Windows once a
    child has said it could not set them, or has not said that it did. Its text is the reason,
    whole and on one line, for whoever ends a run with it."""


def _refused(what: str, detail: str = "") -> SandboxRefused:
    """The refusal for a child that did not say it holds its caps."""
    return SandboxRefused(f"the sandbox's child {what}, so it ran no program{detail}")


def _another_source(said: Any) -> str:
    """What the refusal says of a child that did not say it runs the source this process loaded
    (`LOADED`), `said` being the digest it said, if any."""
    if LOADED is None:
        return "could not be held to the source this process loaded, which it could not read"
    if not (isinstance(said, str) and re.fullmatch(r"[0-9a-f]{64}", said)):
        return "could not read the roboglot-caap source it runs"
    return (
        f"runs roboglot-caap source {said[:12]}, not the {LOADED[:12]} this process loaded: "
        "roboglot-caap changed on disk"
    )


# ------------------------------------------------------------------------------------ parent side
class PolicyHost:
    """One thread drives a host: start(), exec_snippet() and run_policy() are never called from two
    threads at once. stop() may come from any thread at any time, as the program runner's reset
    and close send it: it kills the child that runs, and a start() it lands in ends with no child
    left running, as a SandboxRefused, since the host ran no program. To end a run from outside
    and leave the program its grace, stop the arm instead: its skills then raise SafetyStop, which
    the host latches, and a program still running STOP_GRACE_S later is killed."""

    def __init__(
        self,
        *,
        timeout_s: float = 40.0,
        cwd: str | Path | None = None,
        python: str | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        # the child's working directory, the parent's own by default: the child reads nothing from
        # it, and PYTHONSAFEPATH keeps it off the import path, so the child imports this package
        # wherever it runs
        self.cwd = Path(cwd) if cwd else None
        self.python = python or sys.executable
        self._proc: subprocess.Popen[str] | None = None
        # stop() may come from another thread while start() starts a child (the class docstring):
        # every stop() counts itself under this lock, and start() hands its child over under it
        # only if no stop() came since it began, so a stop() can never miss the child it ends
        self._handover = threading.Lock()
        self._stops = 0
        self._lines: queue.Queue[Any] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=200)
        self._outbox: queue.Queue[str | None] = queue.Queue()
        self._skills: Any = None
        self._latched = False  # a SafetyStop happened: no skill is forwarded until start()
        self._issued: set[PlanResult] = set()  # every plan that plan() handed to the child

    # -- public API ------------------------------------------------------------------------
    def run_policy(self, src: str, skills: Any, *, timeout_s: float | None = None) -> HostResult:
        """Check, run one policy to completion in a fresh child, tear it down. Raises
        SandboxRefused, having run nothing, where its child would not hold its caps (start())."""
        errors = check_ast(src, mode="policy")
        if errors:
            return HostResult(
                ok=False, error="static check failed", traceback_tail="\n".join(errors)
            )
        self.start(skills)
        try:
            return self._execute({"op": "run_policy", "src": src}, timeout_s)
        finally:
            self.stop()

    def start(self, skills: Any) -> None:
        """Spawn the child (persistent mode for the agent baseline) and wait until it says it has
        capped itself. A new child clears a safety stop. Raises SandboxRefused, with no child left
        running: before one starts where a child would hold no caps, on Windows when the child
        could not set them all, or did not say within CHILD_START_S that it had, and when a stop()
        from another thread came after this start() began."""
        with self._handover:
            stops = self._stops
            old, self._proc = self._proc, None
        if old is not None:
            self._reap(old)
        refusal = sandbox_refusal()
        if refusal is not None:
            raise SandboxRefused(refusal)  # before any process starts
        self._skills = skills
        self._latched = False
        self._issued = set()
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        lines: queue.Queue[Any] = queue.Queue()
        stderr: deque[str] = deque(maxlen=200)
        outbox: queue.Queue[str | None] = queue.Queue()
        self._lines, self._stderr, self._outbox = lines, stderr, outbox
        proc = subprocess.Popen(
            self._child_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=None if self.cwd is None else str(self.cwd),
            env=self._child_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        with self._handover:
            stopped = self._stops != stops
            if not stopped:
                self._proc = proc
        if stopped:
            # a stop() from another thread came while this child started and found none to end
            self._reap(proc)
            raise _refused("was stopped as it started")
        try:
            threading.Thread(target=self._pump_stdout, args=(proc, lines), daemon=True).start()
            errors = threading.Thread(target=self._pump_stderr, args=(proc, stderr), daemon=True)
            errors.start()
            threading.Thread(target=self._pump_stdin, args=(proc, outbox), daemon=True).start()
            self._await_caps(proc, errors)
        except BaseException:
            self.stop()
            raise

    def exec_snippet(self, code: str, *, timeout_s: float | None = None) -> HostResult:
        """Run a few statements in the persistent namespace; `returned` is repr of a last
        expression."""
        errors = check_ast(code, mode="snippet")
        if errors:
            return HostResult(
                ok=False, error="static check failed", traceback_tail="\n".join(errors)
            )
        proc = self._proc  # read once: a stop() from another thread may clear it meanwhile
        if proc is None or proc.poll() is not None:
            return HostResult(ok=False, error="sandbox is not running; call start(skills)")
        return self._execute({"op": "exec", "src": code}, timeout_s)

    def stop(self) -> None:
        """Kill the child that runs, if one does, and close its pipes. Safe from any thread."""
        with self._handover:
            self._stops += 1
            proc, self._proc = self._proc, None
        if proc is not None:
            self._reap(proc)

    def _reap(self, proc: subprocess.Popen[str]) -> None:
        """Kill `proc` and close its pipes, its stdin pump told to end first."""
        self._outbox.put(None)
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass

    def __enter__(self) -> PolicyHost:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- internals -------------------------------------------------------------------------
    def _child_command(self) -> list[str]:
        """The child: this module, from the package the interpreter has installed."""
        return [self.python, "-m", "roboglot_caap.runner.policy_host"]

    def _child_env(self) -> dict[str, str]:
        """Scrubbed environment: no API keys or tokens, no PYTHONPATH, and no user site unless
        this package is installed there. The child imports this package as the interpreter has it
        installed, so no checkout is put on its path."""
        env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEEP}
        env.update(
            # the working directory is not put on sys.path (no shadowing of json.py ...)
            PYTHONSAFEPATH="1",
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
        )
        if _installed_in_user_site():
            # where `pip install --user` puts it, and Microsoft Store Python's pip by default: the
            # child looks there too, told where, since it gets neither APPDATA nor HOME to find
            # the folder from
            env["PYTHONUSERBASE"] = site.getuserbase()
        else:
            env["PYTHONNOUSERSITE"] = "1"
        return env

    @staticmethod
    def _kill_proc(proc: subprocess.Popen[str]) -> None:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass

    def _pump_stdout(self, proc: subprocess.Popen[str], lines: queue.Queue[Any]) -> None:
        try:
            while True:
                # at most one line plus a little: a line without a newline this long is a protocol
                # violation
                line = proc.stdout.readline(MAX_MESSAGE_CHARS + 2)  # type: ignore[union-attr]
                if not line:
                    break
                if len(line) > MAX_MESSAGE_CHARS + 1:
                    lines.put(_OVERSIZE)
                    self._kill_proc(proc)
                    return
                if lines.qsize() > MAX_QUEUED_LINES:
                    lines.put(_FLOOD)
                    self._kill_proc(proc)
                    return
                lines.put(line)
        except Exception:
            pass
        lines.put(None)

    def _pump_stderr(self, proc: subprocess.Popen[str], sink: deque[str]) -> None:
        try:
            while True:
                line = proc.stderr.readline(2000)  # type: ignore[union-attr]
                if not line:
                    break
                sink.append(line.rstrip())
        except Exception:
            pass

    def _pump_stdin(self, proc: subprocess.Popen[str], outbox: queue.Queue[str | None]) -> None:
        """The only writer to the child. A child that stops reading blocks this thread, never the
        executor, so the deadline and the call caps keep working."""
        try:
            while True:
                text = outbox.get()
                if text is None:
                    return
                proc.stdin.write(text)  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
        except Exception:
            pass

    def _await_caps(self, proc: subprocess.Popen[str], errors: threading.Thread) -> None:
        """Return once the child's first protocol line says it holds the caps in force here and
        runs the source this process loaded (`LOADED`). Raise SandboxRefused if it said it could
        not set them, if it runs other source, if it ended or said anything else first, or if it
        kept silent for CHILD_START_S. No program has been sent to it by then."""
        deadline = time.monotonic() + CHILD_START_S
        total = 0
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                line = self._lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if line is None:  # its output closed: it ended, or is ending
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
                errors.join(timeout=1)  # for what it wrote to stderr as it ended
                code = "" if proc.returncode is None else f" with exit code {proc.returncode}"
                raise _refused(
                    f"ended{code} before it said it had capped its memory and CPU time",
                    self._stderr_tail(),
                )
            if line is _OVERSIZE or line is _FLOOD:
                raise _refused("flooded its output before it said it had capped itself")
            total += len(line)
            if total > MAX_TOTAL_CHARS:
                raise _refused("flooded its output before it said it had capped itself")
            try:
                data = _parse_line(line)
            except _Malformed as exc:
                raise _refused(
                    "sent a malformed message before it said it had capped itself", f": {exc}"
                ) from None
            if data is None:
                continue  # stray output that is not protocol, as _execute skips it
            if data.get("op") == "refused":
                reason = _clean(data.get("reason"), MAX_ERROR_CHARS, one_line=True)
                raise SandboxRefused(reason or "the sandbox's child refused to run a program")
            if data.get("op") != "ready":
                raise _refused(
                    "said something else before it said it had capped itself",
                    ": " + _clean(line, 200, one_line=True),
                )
            if data.get("caps") != caps_in_force():
                held = _clean(data.get("caps"), 200, one_line=True)
                raise _refused(f"holds the caps {held}, not {caps_in_force()}")
            if LOADED is None or data.get("source") != LOADED:
                raise _refused(_another_source(data.get("source")))
            return
        raise _refused(f"did not say within {CHILD_START_S:g} s that it had capped itself")

    def _send(self, msg: dict[str, Any]) -> bool:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        try:
            self._outbox.put(_dumps(msg) + "\n")
            return True
        except (ValueError, TypeError):
            return False

    def _execute(self, msg: dict[str, Any], timeout_s: float | None) -> HostResult:
        t0 = time.monotonic()
        deadline = t0 + (timeout_s if timeout_s is not None else self.timeout_s)
        result = HostResult(ok=False, safety_stop=self._latched)
        if not self._send(msg):
            result.error = "could not talk to the sandbox process" + self._stderr_tail()
            return result
        calls = 0
        total = 0
        stop_deadline: float | None = None
        while True:
            now = time.monotonic()
            if result.safety_stop and stop_deadline is None:
                # the stop is final; do not let the policy dawdle
                stop_deadline = now + STOP_GRACE_S
            remaining = (
                min(deadline, stop_deadline if stop_deadline is not None else deadline) - now
            )
            if remaining <= 0:
                self._kill()
                if stop_deadline is not None and stop_deadline <= deadline:
                    result.error = (
                        "safety stop: the policy kept running after the stop and was killed"
                    )
                else:
                    result.timed_out = True
                    result.error = f"timed out after {now - t0:.1f} s"
                break
            try:
                line = self._lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                proc = self._proc  # read once: a stop() from another thread may clear it
                if proc is not None and proc.poll() is not None:
                    result.error = "sandbox process exited" + self._stderr_tail()
                    break
                continue
            if line is None:
                result.error = "sandbox process closed its output" + self._stderr_tail()
                break
            if line is _OVERSIZE or line is _FLOOD:
                self._kill()
                result.error = (
                    "the policy sent a protocol message larger than "
                    f"{MAX_MESSAGE_CHARS // 1024} KB (too large an argument?)"
                    if line is _OVERSIZE
                    else "the policy flooded the protocol channel"
                )
                break
            total += len(line)
            if total > MAX_TOTAL_CHARS:
                self._kill()
                result.error = (
                    f"the policy sent more than {MAX_TOTAL_CHARS // (1024 * 1024)} MB in one run"
                )
                break
            try:
                data = _parse_line(line)
            except _Malformed as exc:  # do not wait for a reply
                self._kill()
                result.error = f"the sandbox sent a malformed protocol message: {exc}"
                break
            if data is None:
                continue  # stray output that is not protocol
            op = data.get("op")
            if op == "call":
                calls += 1
                if calls > MAX_CALLS:
                    self._kill()
                    result.error = (
                        "safety stop: the policy kept calling skills after the stop and was killed"
                        if result.safety_stop
                        else f"the policy made more than {MAX_CALLS} skill calls in one run"
                    )
                    break
                self._handle_call(data, result)
            elif op == "done":
                self._finish(data, result)
                break
        result.wall_s = time.monotonic() - t0
        self._collect_telemetry(result)
        if result.safety_stop:
            result.ok = False
            result.error = result.error or "safety stop"
        return result

    def _finish(self, data: dict[str, Any], result: HostResult) -> None:
        returned, error = data.get("returned"), data.get("error")
        result.returned = (
            None if returned is None else _clean(returned, MAX_RETURNED_CHARS, one_line=True)
        )
        result.error = None if error is None else _clean(error, MAX_ERROR_CHARS, one_line=True)
        result.traceback_tail = _clean_traceback(data.get("traceback", ""))
        result.log.extend(_clean_lines(data.get("printed", "")))
        result.ok = data.get("ok") is True and not result.safety_stop

    def _handle_call(self, data: dict[str, Any], result: HostResult) -> None:
        name = data.get("name")
        call_id = data.get("id")
        reply: dict[str, Any] = {
            "op": "result",
            "id": call_id if isinstance(call_id, int) else None,
        }
        if result.safety_stop:
            reply.update(ok=False, safety=True, error="SafetyStop: the arm is stopped")
        elif not isinstance(name, str) or name not in SKILL_NAMES:
            reply.update(ok=False, error=f"unknown skill {_clean(name, 60, one_line=True)!r}")
        else:
            try:
                args, kwargs = self._call_arguments(name, data)
                value = getattr(self._skills, name)(*args, **kwargs)
                if isinstance(value, PlanResult):
                    # an unhashable field: that plan cannot be executed, the call itself is fine
                    with contextlib.suppress(TypeError):
                        self._issued.add(value)
                reply.update(ok=True, value=_encode(value))
            except _Rejected as exc:
                reply.update(ok=False, error=f"argument rejected: {exc}")
            except SafetyStop as exc:
                result.safety_stop = True
                self._latched = True
                reply.update(
                    ok=False, safety=True, error=f"SafetyStop: {_clean(exc, 200, one_line=True)}"
                )
            except Exception as exc:  # a skill bug must never hang the child
                reply.update(
                    ok=False, error=_clean(f"{type(exc).__name__}: {exc}", 500, one_line=True)
                )
        self._send(reply)

    def _call_arguments(self, name: str, data: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        """Validate and decode one call. Raises _Rejected for anything a Skills object should never
        see."""
        raw_args, raw_kwargs = data.get("args", []), data.get("kwargs", {})
        if not isinstance(raw_args, list) or not isinstance(raw_kwargs, dict):
            raise _Rejected("malformed call")
        if any(not isinstance(k, str) or len(k) > 64 for k in raw_kwargs):
            raise _Rejected("malformed keyword argument")
        budget = [MAX_ARG_ITEMS]
        for item in itertools.chain(raw_args, raw_kwargs.values()):
            _check_value(item, 0, budget)
        args = [_decode_parent(a) for a in raw_args]
        kwargs = {k: _decode_parent(v) for k, v in raw_kwargs.items()}
        if name == "execute":
            plan = args[0] if args else kwargs.get("plan")
            # a plan the child made up (a tagged dict, or a refused plan with `ok` flipped) is not
            # a plan
            if not isinstance(plan, PlanResult) or plan not in self._issued:
                raise _Rejected(
                    "execute() takes the plan object returned by plan(); this was not one"
                )
        _check_durations(name, args, kwargs)
        return args, kwargs

    def _collect_telemetry(self, result: HostResult) -> None:
        tele = getattr(self._skills, "telemetry", None)
        if not callable(tele):
            result.log = _bound_log(result.log)
            return
        try:
            data = tele() or {}
            marks: dict[str, float] = {}
            for key, value in list(dict(data.get("marks", {})).items())[:200]:
                try:
                    seconds = float(value)  # numpy scalars too
                except (TypeError, ValueError):
                    continue
                if math.isfinite(seconds):
                    marks[_clean(key, 80, one_line=True)] = seconds
            logged = [
                _clean(x, MAX_LOG_LINE_CHARS, one_line=True)
                for x in list(data.get("log", []))[-5_000:]
            ]
            refusals = [_clean(x, 80, one_line=True) for x in list(data.get("refusals", []))[:200]]
        except Exception:
            result.log = _bound_log(result.log)
            return
        result.marks, result.refusals = marks, refusals
        result.log = _bound_log(logged + result.log)

    def _kill(self) -> None:
        proc = self._proc
        if proc is not None:
            self._kill_proc(proc)

    def _stderr_tail(self) -> str:
        if not self._stderr:
            return ""
        return ": " + _clean(" | ".join(list(self._stderr)[-3:]), 600, one_line=True)


# ------------------------------------------------------------------------------------- child side
class _ChildSafetyStop(RuntimeError):
    """Raised inside the sandbox when the parent reports a safety stop."""


class _BoundedStdout:
    """What `print` writes to inside the sandbox: keeps the first MAX_OUTPUT_CHARS characters and
    drops the rest, so a print loop cannot eat memory or flood the parent."""

    def __init__(self, limit: int = MAX_OUTPUT_CHARS) -> None:
        self._parts: list[str] = []
        self._size = 0
        self._limit = limit
        self._cut = False

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("write() argument must be str")
        room = self._limit - self._size
        if len(text) > room:
            self._cut = True
            text = text[: max(room, 0)]
        if text:
            self._parts.append(text)
            self._size += len(text)
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def getvalue(self) -> str:
        return "".join(self._parts) + ("\n[output truncated]" if self._cut else "")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _Uncapped(Exception):
    """The child could not put every cap of CHILD_CAPS on itself, and so runs no program."""


def _whole(number: float) -> int | float:
    return int(number) if float(number).is_integer() else number


def _limit_child_resources(
    memory_mb: int = CHILD_MEMORY_MB, cpu_s: float = CHILD_CPU_S
) -> dict[str, int | float]:
    """Windows: a job object that caps the commit size and the CPU time of this process, allows no
    other process and turns crash dialogs off. Without it a `[0] * n` hidden behind a variable can
    take the machine down, and the child of a crashed parent could spin for ever. Nothing holds on
    to the handles afterwards.

    Returns the caps in force, as the job object gives them back once this process is in it.
    Raises _Uncapped, naming the step that failed, unless every step held: CaaP 0.1 returned False
    here and its child ran the program uncapped. Off Windows it raises at once, with the host's
    own refusal."""
    if sys.platform != "win32":  # mypy, too, reads what follows as Windows code
        raise _Uncapped(_refusal_text(sys.platform))
    uncapped = "the sandbox's child could not cap its own memory and CPU time, so it ran no program"
    try:
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                (n, ctypes.c_uint64)
                for n in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
                )
            ]  # fmt: skip

        class Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", Basic),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetErrorMode.argtypes = [wintypes.UINT]
        k32.SetErrorMode.restype = wintypes.UINT
        k32.GetErrorMode.argtypes = []
        k32.GetErrorMode.restype = wintypes.UINT
        k32.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        k32.IsProcessInJob.restype = wintypes.BOOL
        k32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        k32.QueryInformationJobObject.restype = wintypes.BOOL

        def failed(call: str) -> _Uncapped:
            return _Uncapped(f"{uncapped}: {call} failed (Windows error {ctypes.get_last_error()})")

        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise failed("CreateJobObjectW")
        info = Extended()
        # PROCESS_MEMORY (0x100) | ACTIVE_PROCESS (0x8) | DIE_ON_UNHANDLED_EXCEPTION (0x400) |
        # PROCESS_TIME (0x2)
        flags = 0x100 | 0x8 | 0x400 | 0x2
        info.BasicLimitInformation.LimitFlags = flags
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_s * 10_000_000)  # 100 ns units
        info.ProcessMemoryLimit = int(memory_mb) * 1024 * 1024
        # 9 = extended limits
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise failed("SetInformationJobObject")
        if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            raise failed("AssignProcessToJobObject")
        # no critical-error, GP-fault or open-file dialogs
        quiet = 0x0001 | 0x0002 | 0x8000
        k32.SetErrorMode(quiet)
        if k32.GetErrorMode() & quiet != quiet:
            raise _Uncapped(f"{uncapped}: SetErrorMode left crash dialogs on")
        # what is in force, read back from the job this process is now in
        inside = wintypes.BOOL()
        if not k32.IsProcessInJob(k32.GetCurrentProcess(), job, ctypes.byref(inside)):
            raise failed("IsProcessInJob")
        if not inside:
            raise _Uncapped(f"{uncapped}: this process is not in its job object")
        held = Extended()
        if not k32.QueryInformationJobObject(job, 9, ctypes.byref(held), ctypes.sizeof(held), None):
            raise failed("QueryInformationJobObject")
        basic = held.BasicLimitInformation
        if basic.LimitFlags & flags != flags:
            raise _Uncapped(f"{uncapped}: its job object holds the limits {basic.LimitFlags:#x}")
        return {
            "memory_mb": _whole(held.ProcessMemoryLimit / (1024 * 1024)),
            "cpu_s": _whole(basic.PerProcessUserTimeLimit / 10_000_000),
            "processes": basic.ActiveProcessLimit,
        }
    except _Uncapped:
        raise
    except Exception as exc:  # whatever it was, the child is not capped
        raise _Uncapped(f"{uncapped}: {type(exc).__name__}: {exc}") from None
    finally:
        # leave no ctypes behind for anything that might get hold of sys.modules later
        for name in [
            n for n in sys.modules if n in ("ctypes", "_ctypes") or n.startswith("ctypes.")
        ]:
            sys.modules.pop(name, None)


_BLOCKED_EVENT_PREFIXES = (
    "os.", "subprocess.", "socket.", "ctypes.", "shutil.", "winreg.", "msvcrt.", "_winapi.",
    "urllib.", "http.", "ftplib.", "smtplib.", "telnetlib.", "webbrowser.", "tempfile.", "glob.",
    "mmap.", "pickle.", "marshal.", "multiprocessing.", "pty.", "resource.",
)  # fmt: skip
_BLOCKED_IMPORTS = frozenset(
    {
        "socket",
        "_socket",
        "ctypes",
        "_ctypes",
        "winreg",
        "msvcrt",
        "_winapi",
        "ssl",
        "_ssl",
        "multiprocessing",
        "mmap",
    }
)
_CODE_SUFFIXES = (".py", ".pyc", ".pyd", ".dll", ".so")


def _install_audit_guard() -> None:
    """Second wall inside the child: if a policy ever got hold of a real module, it still cannot
    read or write files, open sockets, start processes or run generated code. Allowed: reading
    Python code from the interpreter and this package (the import system needs it). Must run after
    every import the child needs: a late import of a module that builds code with eval/exec
    (collections.namedtuple, dataclasses) fails.

    It turns the writing of bytecode off first, here rather than in the child's environment, so
    that it goes wherever the hook goes and holds however the process was started. The import
    system caches a module it has compiled through marshal.dumps, which the hook refuses with the
    rest of `marshal.`, so a module imported later and found with no cached .pyc failed to import:
    a codec a program asks for, on an installation that ships no .pyc files."""
    package_root = Path(__file__).resolve().parents[2]  # the directory that holds `roboglot_caap`
    roots = tuple(
        os.path.normcase(os.path.realpath(p)) + os.sep
        for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, str(package_root)}
    )
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    own_code = ("<policy>", "<snippet>")

    def synthetic(filename: Any) -> bool:
        if isinstance(filename, bytes):
            filename = filename.decode("utf-8", "replace")
        name = str(filename)
        return name.startswith("<") and name not in own_code and not name.startswith("<frozen")

    def under_roots(path: Any) -> str | None:
        try:
            full = os.path.normcase(os.path.realpath(os.fsdecode(path)))
        except Exception:
            return None
        return full if (full + os.sep).startswith(roots) else None

    def hook(event: str, args: tuple) -> None:
        if event in ("os.listdir", "os.scandir"):
            # the import system lists directories of the interpreter and of this package; nothing
            # else
            if args and under_roots(args[0]) is not None:
                return
            raise PermissionError("listing directories is blocked in the policy sandbox")
        if event == "marshal.loads":
            return  # the import system reads .pyc files with it
        if event.startswith(_BLOCKED_EVENT_PREFIXES):
            raise PermissionError(f"{event} is blocked in the policy sandbox")
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & write_flags)
            )
            if writing or isinstance(path, int):
                raise PermissionError(
                    "writing files and opening descriptors is blocked in the policy sandbox"
                )
            try:
                full = os.path.normcase(os.path.realpath(os.fsdecode(path)))
            except Exception:
                raise PermissionError("this file cannot be opened in the policy sandbox") from None
            if not (full.startswith(roots) and full.endswith(_CODE_SUFFIXES)):
                raise PermissionError("reading files is blocked in the policy sandbox")
        elif event == "exec":
            if synthetic(getattr(args[0], "co_filename", "")):
                raise PermissionError("running generated code is blocked in the policy sandbox")
        elif event == "compile":
            if synthetic(args[1]):
                raise PermissionError("compiling generated code is blocked in the policy sandbox")
        elif event == "import":  # noqa: SIM102 (the shape of every event above)
            if str(args[0]).split(".")[0] in _BLOCKED_IMPORTS:
                raise ImportError(f"import of {args[0]!r} is blocked in the policy sandbox")

    sys.dont_write_bytecode = True
    sys.addaudithook(hook)


def _child_main() -> None:
    proto_in = sys.stdin
    proto_out = sys.stdout
    # whatever the code prints is captured, bounded, and never corrupts the protocol
    sys.stdout = _BoundedStdout()
    ids = itertools.count(1)
    # imported now so that no import is left for later (the audit guard forbids them)
    import ast

    def write(msg: dict[str, Any]) -> None:
        proto_out.write(_dumps(msg) + "\n")
        proto_out.flush()

    # The caps come first, and the parent sends no program before it reads that they hold. A child
    # that cannot set every one says why and ends, and reads no line of a program.
    try:
        caps = _limit_child_resources()
    except _Uncapped as exc:
        write({"op": "refused", "reason": str(exc)})
        raise SystemExit(4) from None
    # the source this child runs, read now that it has imported all it will (the audit guard
    # forbids an import after it), for the parent to hold to the one its own process loaded
    try:
        source = package_digest()
    except (OSError, ValueError):
        source = ""
    _install_audit_guard()
    write({"op": "ready", "caps": caps, "source": source})

    def rpc(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        budget = [MAX_ARG_ITEMS]
        try:
            for item in itertools.chain(args, kwargs.values()):
                _check_value(item, 0, budget)
        except _Rejected as exc:
            raise ValueError(f"argument rejected: {exc}") from None
        call_id = next(ids)
        message = _dumps(
            {
                "op": "call",
                "id": call_id,
                "name": name,
                "args": [_encode_child(a) for a in args],
                "kwargs": {k: _encode_child(v) for k, v in kwargs.items()},
            }
        )
        if len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"argument rejected: the call is larger than {MAX_MESSAGE_CHARS // 1024} KB"
            )
        proto_out.write(message + "\n")
        proto_out.flush()
        while True:
            line = proto_in.readline()
            if not line:
                os._exit(3)  # the parent is gone
            reply = json.loads(line)
            # a reply left over from an interrupted call (MemoryError in readline) is dropped
            if reply.get("id") == call_id:
                break
        if not reply.get("ok"):
            if reply.get("safety"):
                raise _ChildSafetyStop(reply.get("error", "SafetyStop"))
            raise RuntimeError(reply.get("error", "skill call failed"))
        return _decode_child(reply.get("value"))

    class Proxy:
        __slots__ = ()

        def __getattr__(self, name: str) -> Any:
            if name not in SKILL_NAMES:
                raise AttributeError(f"unknown skill {name!r}")

            def call(*args: Any, **kwargs: Any) -> Any:
                return rpc(name, args, kwargs)

            call.__name__ = name
            return call

    def restricted_import(
        name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0
    ) -> Any:
        if name == "math" and level == 0:
            return math
        raise ImportError(f"import of {name!r} is not allowed")

    builtins_ns = safe_builtins()
    builtins_ns["__import__"] = restricted_import
    proxy = Proxy()
    snippet_ns: dict[str, Any] = {"__builtins__": builtins_ns, "math": math, "s": proxy}

    def tail(exc: BaseException) -> str:
        """Only the policy's own frames, with source lines: that is what the LLM needs to repair
        it."""
        frames = [
            f
            for f in traceback.extract_tb(exc.__traceback__)
            if f.filename in ("<policy>", "<snippet>")
        ]
        lines = [f"line {f.lineno}, in {f.name}: {_clip(f.line or '', 200)}" for f in frames]
        lines.append(_clip(f"{type(exc).__name__}: {exc}", 600))
        return "\n".join(lines[-_TRACEBACK_LINES:])

    def captured() -> str:
        text = sys.stdout.getvalue()  # type: ignore[union-attr]
        sys.stdout = _BoundedStdout()
        return text

    def register_source(filename: str, src: str) -> None:
        linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)

    def failure(exc: BaseException) -> dict[str, Any]:
        return {
            "ok": False,
            "error": _clip(f"{type(exc).__name__}: {exc}", 4 * MAX_ERROR_CHARS),
            "traceback": tail(exc),
        }

    def run_policy(src: str) -> dict[str, Any]:
        register_source("<policy>", src)
        ns: dict[str, Any] = {"__builtins__": builtins_ns, "__name__": "policy", "math": math}
        try:
            exec(compile(src, "<policy>", "exec"), ns)
            run = ns.get("run")
            if not callable(run):
                return {"ok": False, "error": "the policy defines no run(s) function"}
            returned = run(proxy)
            text = "failed: policy returned None" if returned is None else str(returned)
            return {"ok": True, "returned": _clip(text, 4 * MAX_RETURNED_CHARS)}
        except BaseException as exc:  # report everything, including SystemExit
            return failure(exc)

    def run_snippet(src: str) -> dict[str, Any]:
        register_source("<snippet>", src)
        try:
            tree = ast.parse(src, filename="<snippet>")
            last = None
            last_stmt = tree.body[-1] if tree.body else None
            if isinstance(last_stmt, ast.Expr):
                tree.body.pop()
                last = ast.Expression(last_stmt.value)
            exec(compile(tree, "<snippet>", "exec"), snippet_ns)
            returned = None
            if last is not None:
                value = eval(compile(last, "<snippet>", "eval"), snippet_ns)
                returned = None if value is None else _clip(repr(value), 500)
            return {"ok": True, "returned": returned}
        except BaseException as exc:
            return failure(exc)

    while True:
        line = proto_in.readline()
        if not line:
            return
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict) or not isinstance(msg.get("src"), str):
            continue
        op = msg.get("op")
        if op == "run_policy":
            outcome = run_policy(msg["src"])
        elif op == "exec":
            outcome = run_snippet(msg["src"])
        else:
            continue
        outcome["op"] = "done"
        outcome["printed"] = captured()
        write(outcome)
        if op == "run_policy":
            return


if __name__ == "__main__":
    _child_main()
