"""The page's runs, each a child process of its own, started as a terminal would start it.

A job is `python -P -m roboglot <command> ... --front jsonl`: the Roboglot installed beside the
page's own Python, in the working folder the page was started in, talking JSON lines
(`roboglot.front`, ADR-0069). The page never imports the robot stack to run anything, so nothing a
run does can take the page down, and nothing the page does, a rerun, a refresh, a closed tab, can
take a run down with it.

**The table is the process's, not a tab's.** Streamlit runs each tab as a session of its own and
restarts a session after a phone's screen has been locked, so a run held by a session would be
lost to the page while the robot went on. Every job lives here instead, for the life of the page's
process, and any tab finds the robot it started and its Stop button.

**One job per robot.** Two runs driving one body would fight over it, and a probe opening a serial
port a run is using puts packets on its bus, so a robot that has a job running is given no
second one, of any kind, until that one has ended.

**A stop is a message, and a kill is the last resort.** `stop` sends the page's Stop, which the
child acts on as the kill switch's first press: the verb is ended, a stop sent, the arm folded,
the record closed. A job that does not end is then given the end of its input, which the child
takes as the page going away, and only one that still does not end is killed, which is reported
as what it is: a run killed before it could fold its arm. The page's process going away closes
every child's input, which is a stop too, so `stop_all` at exit ends each input and waits and
never kills. It sends a goal no Stop: the Stop is a person's press, which stops a fold a run is
making, and nobody is at a page that is exiting.
"""

from __future__ import annotations

import atexit
import contextlib
import itertools
import json
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roboglot.command import withheld
from roboglot.front import PROTOCOL

EVENTS_KEPT = 5000
"""The newest records a job keeps for the page. The run directory keeps all of them."""

STDERR_KEPT = 400
"""The newest lines of a child's terminal output a job keeps."""

ENDED_KEPT = 10
"""The newest ended jobs of each kind the table keeps, with their records, for the screens: more
than any screen draws (Goal and Chat the newest, Policies the newest three endpoints started),
so a tab that started one of the last few still finds it. Older ones are let go, with their
lines, and their run directories keep their records whole."""

STOP_GRACE_S = 60.0
"""How long `shutdown` waits on a stopped run before it ends its input. A fold on an arm takes
seconds and a teardown a few more; a run still going a minute after its Stop is a run that is not
going to answer one."""

END_GRACE_S = 15.0
"""How long `shutdown` waits on a run whose input has ended before it kills it."""

UNWATCHED_CHAT_S = 15 * 60.0
"""A chat nobody has looked at for this long is ended: the robot stopped, folded, let go of."""

PROBE_WAIT_S = 60.0
"""How long a check may take before the page lets it go. The table ends it itself, on its own
clock, whichever tab started it and whether or not one is watching: a check holds its robot."""

PROBE_END_GRACE_S = 2.0
"""How long a check past its deadline is given before it is killed, as Setup's check gave it. A
check reads no input, so the end of its input never ends it, and this is all it gets."""

READ_GRACE_S = 5.0
"""How long what a child wrote last is read for once its process has gone, as `Job.wait` has
always given its readers. They take each line as it comes, so this is far more than they need,
and an output still open after it is held by a process the child started, which may keep it."""

BREAKAWAY = 0x01000000
"""CREATE_BREAKAWAY_FROM_JOB, which keeps a child alive when a job object the page was started in
is closed, as `uv run` and some terminals close theirs. Tried first, and dropped where the job
does not allow it."""

KINDS = ("goal", "chat", "policy", "probe", "command")


def _child_environment(extra: Mapping[str, str] | None) -> dict[str, str]:
    """The page's own environment, as the shell gave it, plus `extra`: the session's keys.

    UTF-8 on every stream, because a Windows pipe is cp1252 otherwise, and no colour: a
    `FORCE_COLOR` would make Rich take the pipe for a terminal and draw a live status line into
    it. Nothing a `.env` gave the page goes along: the child loads the working folder's `.env`
    itself, as a terminal run does, and so still knows which values a file gave it, which the
    settings a project's `.env` may not decide are read by (`dotenv_names`)."""
    from roboglot import dotenv_names

    env = dotenv_names.shell_environment()
    env.pop("STREAMLIT_SERVER_COOKIE_SECRET", None)  # the page's own, and no run's business
    env.pop("FORCE_COLOR", None)
    env.update({"PYTHONIOENCODING": "utf-8", "TTY_COMPATIBLE": "0", "NO_COLOR": "1"})
    if extra:
        env.update({k: v for k, v in extra.items() if v})
    return env


def _spawn(argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], **kw: Any) -> Any:
    """Start a child that outlives nothing it should: its own process group, no console of its
    own on Windows, so closing the page's terminal window does not reach it, and out of the
    page's job object where that is allowed."""
    common: dict[str, Any] = {
        "cwd": str(cwd),
        "env": dict(env),
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        **kw,
    }
    if sys.platform != "win32":
        return subprocess.Popen(list(argv), start_new_session=True, **common)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    try:
        return subprocess.Popen(list(argv), creationflags=flags | BREAKAWAY, **common)
    except OSError:
        # a job object that does not allow breaking away refuses the flag outright
        return subprocess.Popen(list(argv), creationflags=flags, **common)


def _set_already() -> threading.Event:
    event = threading.Event()
    event.set()
    return event


@dataclass(eq=False)
class Job:
    """One child: what it was asked to do, everything it has said so far, and its pipe."""

    id: str
    kind: str
    robot: str | None
    argv: list[str]
    proc: Any
    started_at: float = field(default_factory=time.time)
    events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=EVENTS_KEPT))
    seen: int = 0
    """How many records the child has sent: the index the next one will have."""
    stderr: deque[str] = field(default_factory=lambda: deque(maxlen=STDERR_KEPT))
    hello: dict[str, Any] | None = None
    end: dict[str, Any] | None = None
    run_dir: str | None = None
    status: dict[str, Any] | None = None
    frame: dict[str, Any] | None = None
    asks: dict[int, dict[str, Any]] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)
    stop_sent: bool = False
    killed: bool = False
    last_seen: float = field(default_factory=time.monotonic)
    holds: str | None = None
    """The robot this job holds, as one key for the body itself (`catalog.robot_identity`), so a
    registered name and the spec at the same address are one robot. Its `robot` when not given."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    readers: list[threading.Thread] = field(default_factory=list)
    sent: list[str] = field(default_factory=list)
    """A chat's lines, in the order sent: line n is drive's command n."""
    deadline: float | None = None
    """When the table ends this job, on its own clock: a check's, `PROBE_WAIT_S` after it began."""
    overdue: bool = False
    """The table has ended it at its deadline."""
    stopping: bool = False
    """A screen has asked for it to be shut down (`shutdown_soon`)."""
    input_ended: bool = False
    """The page has ended the child's input, or found it gone: nothing more is sent to it."""
    outbox: queue.Queue[str | None] = field(default_factory=queue.Queue, repr=False)
    """What is still to be written to the child's input, in the order sent; None ends it."""
    writer: threading.Thread | None = field(default=None, repr=False)
    """The thread that writes the child's input (`_pump_in`), from the first op sent."""
    input_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    settled: threading.Event = field(default_factory=_set_already, repr=False)
    """The child has gone and what it said last has been read (`settle`). The table clears it as
    it starts a job, and a thread of the job's sets it."""
    died: str | None = None
    """The notice of a run that ended with no `end`, while none has come."""

    # ── what the child says ──

    def take(self, raw: str) -> None:
        """One line of the child's stdout. A line that is not the protocol's is kept with its
        terminal output, so nothing it said is lost and nothing breaks the page."""
        try:
            line = json.loads(raw)
        except ValueError:
            line = None
        if not isinstance(line, dict) or not isinstance(line.get("ev"), str):
            if raw.strip():
                self.stderr.append(raw.rstrip("\r\n"))
            return
        try:
            self._dispatch(line)
        except (KeyError, TypeError, ValueError):
            # a line of the protocol's that this page cannot read: kept as text, never a reader
            # thread lost, which would leave the page deaf to the rest of the run
            self.stderr.append(raw.rstrip("\r\n"))

    def _dispatch(self, line: dict[str, Any]) -> None:
        ev = line["ev"]
        with self.lock:
            if ev == "hello":
                self.hello = line
                if line.get("protocol") != PROTOCOL:
                    self.notices.append(
                        f"the child speaks protocol {line.get('protocol')!r}, the page {PROTOCOL}"
                    )
            elif ev == "run_dir":
                self.run_dir = str(line.get("path") or "") or None
            elif ev == "status":
                self.status = line
            elif ev == "frame":
                self.frame = line
            elif ev == "ask":
                self.asks[int(line["id"])] = line
            elif ev == "asked":
                self.asks.pop(int(line["id"]), None)
                self._keep(line)
            elif ev == "end":
                self.end = line
                self.asks.clear()
                if self.died is not None:  # read later than the page waited for it
                    self.notices.remove(self.died)
                    self.died = None
                self._keep(line)
            elif ev == "notice":
                self.notices.append(str(line.get("text") or ""))
                self._keep(line)
            else:
                self._keep(line)

    def _keep(self, line: dict[str, Any]) -> None:
        line = {**line, "i": self.seen}
        self.seen += 1
        self.events.append(line)

    def settle(self) -> None:
        """The child's process has gone, and what it said last has been read. A run or a chat
        that sent no `end` did not end in order: it was killed outright (`taskkill /F`,
        `kill -9`, the OOM killer) or it crashed below Python, and left the robot as it was then.
        Its status and its questions are not live any more, whoever still holds its output, and
        the page says what it says of a run it killed itself."""
        with self.lock:
            if self.settled.is_set():
                return
            if self.kind in ("goal", "chat") and self.end is None:
                self.status = None
                self.asks.clear()
                if not self.killed:  # the page's own kill has said so already
                    self.died = (
                        f"the run's process ended with exit code {self.proc.poll()} before the "
                        "run ended in order: the robot may not have been stopped or folded"
                    )
                    self.notices.append(self.died)
            self.settled.set()
        self.end_input()  # nothing reads it any more: no pipe is kept for it

    def since(self, index: int) -> list[dict[str, Any]]:
        """The records kept from `index` on, oldest first. A page that fell behind further than
        `EVENTS_KEPT` gets the oldest still kept, and the run directory has the rest."""
        with self.lock:
            return [line for line in self.events if line["i"] >= index]

    def snapshot(self) -> dict[str, Any]:
        """Everything a page draws of this job, read at one moment."""
        with self.lock:
            self.last_seen = time.monotonic()
            return {
                "id": self.id,
                "kind": self.kind,
                "robot": self.robot,
                "argv": list(self.argv),
                "running": self.running,
                "going": self.going,
                "status": self.status,
                "frame": self.frame,
                "asks": [self.asks[k] for k in sorted(self.asks)],
                "end": self.end,
                "run_dir": self.run_dir,
                "seen": self.seen,
                "notices": list(self.notices),
                "stop_sent": self.stop_sent,
                "killed": self.killed,
                "returncode": self.proc.poll(),
                "stderr": list(self.stderr)[-60:],
            }

    # ── what the page says ──

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    @property
    def going(self) -> bool:
        """Whether a screen goes on looking at it: it runs, or what it said last is being read."""
        return self.running or not self.settled.is_set()

    def send(self, **op: Any) -> bool:
        """One op down the child's stdin, after every op sent before it, written by a thread of
        the job's own (`_pump_in`). A child that is not reading, still starting or wedged with
        its pipe open, blocks a write once its pipe is full, and nothing a tab sends, a long chat
        line or the Stop among them, may wait on that. False where the child has gone or its
        input has ended."""
        if self.proc.stdin is None or not self.running:
            return False
        text = json.dumps(op) + "\n"
        with self.input_lock:
            if self.input_ended:
                return False
            self.outbox.put(text)
            if self.writer is None:
                self.writer = _thread(_pump_in, self, "in")
                self.writer.start()
        return True

    def stop(self, *, now: bool = False) -> bool:
        """The page's Stop. In a run the first is the kill switch's first press, and `now` after
        it quits at once, as a second Ctrl-C does. In a chat every Stop is a brake, as an empty
        Enter is at drive's keyboard, and the session goes on until `quit`: a brake that turned
        the button into a quit would end the session the next time somebody braked."""
        if self.kind == "chat":
            return self.send(op="stop")
        with self.lock:
            first = not self.stop_sent
            self.stop_sent = True
        return self.send(op="stop", now=bool(now and not first))

    def answer(self, question_id: int, yes: bool) -> bool:
        return self.send(op="answer", id=int(question_id), yes=bool(yes))

    def line(self, text: str) -> bool:
        """A chat line, as if typed at drive's keyboard."""
        with self.lock:
            sent = self.send(op="line", text=str(text))
            if sent:
                self.sent.append(str(text))
        return sent

    def quit(self) -> bool:
        """End a chat session in order: the robot stopped, folded, and let go of."""
        return self.send(op="quit")

    def end_input(self) -> None:
        """Close the child's stdin, which it takes as the page going away: after every op sent
        before it, by the job's writer where it has one, so a Stop sent first still lands."""
        with self.input_lock:
            if self.input_ended:
                return
            self.input_ended = True
            if self.writer is not None:
                self.outbox.put(None)
                return
        stdin = self.proc.stdin
        if stdin is not None and not stdin.closed:
            with contextlib.suppress(OSError):
                stdin.close()

    def wait(self, timeout_s: float) -> bool:
        """Whether the child has ended within `timeout_s`, and once it has, the job settled."""
        try:
            self.proc.wait(timeout_s)
        except subprocess.TimeoutExpired:
            return False
        for reader in self.readers:
            reader.join(READ_GRACE_S)
        self.settle()
        if self.writer is not None:
            self.writer.join(READ_GRACE_S)  # a write to a child that has gone fails at once
        return True

    def shutdown(
        self, *, stop_grace_s: float = STOP_GRACE_S, end_grace_s: float = END_GRACE_S
    ) -> None:
        """Stop the child, then end its input, then, only if it is still there, kill it.

        A run killed here could not fold its arm, and the page says so: it is a fault to see,
        not a way to end a run."""
        if not self.running:
            return
        if self.kind in ("goal", "chat"):
            if self.kind == "chat":
                self.quit()  # a chat's Stop only brakes: the session ends in order with quit
            else:
                self.stop()
            if self.wait(stop_grace_s):
                return
        self.end_input()
        if self.wait(end_grace_s):
            return
        with self.lock:
            self.killed = True
            if self.kind in ("goal", "chat"):
                self.notices.append(
                    "the run did not end when asked and was killed: the robot may not have "
                    "been stopped or folded"
                )
        with contextlib.suppress(OSError):
            self.proc.kill()
        self.wait(10)

    def shutdown_soon(self, **kw: float) -> None:
        """`shutdown` on a thread of its own, once, for a screen: a screen waiting on it would
        hold back the floating Stop over it for as long as the shutdown takes (`Command`)."""
        with self.lock:
            if self.stopping:
                return
            self.stopping = True
        name = f"{self.id}-shutdown"
        threading.Thread(target=self.shutdown, kwargs=kw, daemon=True, name=name).start()


class Jobs:
    """Every job this page process started, for every tab, until the process ends."""

    def __init__(
        self,
        *,
        cwd: Path | str | None = None,
        python: str = sys.executable,
        spawn: Callable[..., Any] = _spawn,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cwd = Path(cwd) if cwd is not None else Path.cwd()
        self.python = python
        self._spawn = spawn
        self._clock = clock
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._starting: set[str] = set()
        """Robots a job is being started on: held from the busy check to the job's place in the
        table, so two tabs pressing Run at once start one job, not two."""

    def busy(self, robot: str | None) -> Job | None:
        """The job holding `robot`, while it runs."""
        if robot is None:
            return None
        with self._lock:
            return self._holder(robot)

    def _holder(self, robot: str) -> Job | None:
        for job in self._jobs.values():
            if (job.holds or job.robot) == robot and job.running:
                return job
        return None

    def start(
        self,
        kind: str,
        roboglot_args: Sequence[str],
        *,
        robot: str | None = None,
        holds: str | None = None,
        env: Mapping[str, str] | None = None,
        front: bool = True,
        module: str = "roboglot",
    ) -> Job:
        """Start `roboglot <roboglot_args>` as a job, behind the page's front end unless `front` is
        False (a probe, or a server that speaks no protocol). Refuses a robot that has a job, or
        one a job is being started on: `holds` names the body itself, `robot` where not given."""
        if kind not in KINDS:
            raise ValueError(f"a job is one of {', '.join(KINDS)}, not {kind!r}")
        key = holds or robot
        if key is not None:
            with self._lock:
                holder = self._holder(key)
                if holder is not None:
                    raise RuntimeError(
                        f"{robot} is busy with {holder.kind} {holder.id}: stop it first"
                    )
                if key in self._starting:
                    raise RuntimeError(f"{robot} is busy: a job is starting on it")
                self._starting.add(key)
        try:
            # no password in an address on the child's command line, nor on the one kept here
            shown, held = withheld(roboglot_args)
            argv = [self.python, "-P", "-m", module, *shown]
            if front:
                argv += ["--front", "jsonl"]
            try:
                given = _child_environment({**(env or {}), **held})
                proc = self._spawn(argv, cwd=self.cwd, env=given)
            except OSError as e:
                # no descriptor left, or no Python where the page expected one: said on the
                # screen as a busy robot is, where it was a traceback
                raise RuntimeError(f"the {kind} could not start: {e}") from e
            job = Job(
                id=f"{kind}-{next(self._ids)}",
                kind=kind,
                robot=robot,
                argv=argv,
                proc=proc,
                holds=key,
                deadline=self._clock() + PROBE_WAIT_S if kind == "probe" else None,
            )
            job.readers = [_thread(_pump_out, job, "out"), _thread(_pump_err, job, "err")]
            job.settled.clear()
            threads = [*job.readers, _thread(_watch_exit, job, "exit")]
            if job.deadline is not None:
                threads.append(_thread(self._end_when_due, job, "deadline"))
            try:
                for thread in threads:
                    thread.start()
            except RuntimeError as e:
                # no thread left: the table would hold no job to stop the child by, and it would
                # go on driving its robot, so it ends here
                with contextlib.suppress(OSError):
                    proc.kill()
                raise RuntimeError(f"the {kind} could not start: {e}") from e
            with self._lock:
                self._jobs[job.id] = job
                self._let_go()
        finally:
            if key is not None:
                with self._lock:
                    self._starting.discard(key)
        return job

    def _let_go(self) -> None:
        """Forget the oldest ended jobs of each kind past `ENDED_KEPT`. Under the table's lock."""
        ended: dict[str, list[str]] = {}
        for job_id, job in self._jobs.items():  # in the order they were started
            if not job.running:
                ended.setdefault(job.kind, []).append(job_id)
        for ids in ended.values():
            for job_id in ids[: max(0, len(ids) - ENDED_KEPT)]:
                del self._jobs[job_id]

    def _end_when_due(self, job: Job) -> None:
        """Wait on `job` until it ends or its deadline passes, then end it (`end_overdue`), once:
        a check that outlives even its kill, stuck in a driver, is not waited on any more."""
        while job.deadline is not None and not job.overdue:
            if job.wait(max(0.0, job.deadline - self._clock())):
                return
            self.end_overdue()

    def end_overdue(self) -> list[Job]:
        """End each job past its deadline on the table's own clock, and return them. Only a
        check has one: a check whose close waits on a peer, or whose port open blocks, would
        otherwise hold its robot, refusing every run on it, until the page restarted."""
        now = self._clock()
        due = []
        for job in self.running():
            with job.lock:
                if job.deadline is None or now < job.deadline or job.overdue:
                    continue
                job.overdue = True
            due.append(job)
        for job in due:
            job.shutdown(stop_grace_s=0, end_grace_s=PROBE_END_GRACE_S)
        return due

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def running(self) -> list[Job]:
        return [job for job in self.all() if job.running]

    def end_unwatched_chats(self, *, after_s: float = UNWATCHED_CHAT_S) -> list[Job]:
        """End each chat nobody has looked at for `after_s`, in order, and return them."""
        now = self._clock()
        ended = []
        for job in self.running():
            if job.kind == "chat" and now - job.last_seen > after_s and job.quit():
                ended.append(job)
        return ended

    def stop_all(self, *, wait_s: float = 30.0) -> None:
        """At the page's exit: end every child's input, a chat's after its quit, then wait for
        them. Never a kill of anything that holds a robot: a run whose input has ended stops,
        folds and closes by itself. A policy server holds none and reads no input, so it is ended
        outright, or it would keep its port and its GPU after the page had gone. A command left
        starting an endpoint is left to finish, since cutting it off could leave a GPU billing
        unwatched.

        A goal is sent no Stop. Its input ending is the page going away, which nobody pressed
        (`front.PAGE_GONE`), so a fold goes on to its pose. The Stop sent here was a person's
        press to the run, and stopped the fold of a run already stopped, or ended by itself,
        with the arm held where it stood by a page nobody was at any more."""
        jobs = self.running()
        for job in jobs:
            if job.kind == "chat":
                job.quit()
            elif job.kind == "policy":
                with contextlib.suppress(OSError):
                    job.proc.terminate()
            job.end_input()
        deadline = time.monotonic() + wait_s
        for job in jobs:
            job.wait(max(0.0, deadline - time.monotonic()))


def _pump_out(job: Job) -> None:
    stdout = job.proc.stdout
    if stdout is None:
        return
    for raw in stdout:
        job.take(raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw)
    stdout.close()  # read to its end: a page left up would otherwise run out of descriptors


def _watch_exit(job: Job) -> None:
    """Settle `job` once its process has gone: a run's end is its process's, not its output's,
    which a process the run started may hold open for as long as it likes."""
    job.proc.wait()
    job.readers[0].join(READ_GRACE_S)
    job.settle()


def _thread(target: Callable[[Job], None], job: Job, what: str) -> threading.Thread:
    return threading.Thread(target=target, args=(job,), daemon=True, name=f"{job.id}-{what}")


def _pump_in(job: Job) -> None:
    """The child's input, written in the order it was sent and closed after the last, on a
    thread of the job's own: a write blocks while the child is not reading, and only this thread
    waits for it."""
    stdin = job.proc.stdin
    try:
        while (text := job.outbox.get()) is not None:
            stdin.write(text.encode("utf-8"))
            stdin.flush()
    except (OSError, ValueError):
        # the child has gone, and its input with it: what is still to be sent reaches nobody,
        # and `send` says so from now on
        with job.input_lock:
            job.input_ended = True
    finally:
        with contextlib.suppress(OSError, ValueError):
            stdin.close()  # a pipe whose child has gone may refuse even its close


def _pump_err(job: Job) -> None:
    stderr = job.proc.stderr
    if stderr is None:
        return
    for raw in stderr:
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        job.stderr.append(text.rstrip("\r\n"))
    stderr.close()


_TABLE: Jobs | None = None
_TABLE_LOCK = threading.Lock()


def table(cwd: Path | str | None = None) -> Jobs:
    """The page process's one job table, made on first use, stopped at exit, and watched for
    chats nobody is looking at."""
    global _TABLE
    with _TABLE_LOCK:
        if _TABLE is None:
            _TABLE = Jobs(cwd=cwd)
            atexit.register(_TABLE.stop_all)
            threading.Thread(target=_janitor, args=(_TABLE,), daemon=True, name="jobs").start()
        return _TABLE


def kept(job_id: str) -> bool:
    """Whether the page's table still keeps `job_id`, which it lets go of once it is one of the
    older ended ones (`ENDED_KEPT`), or there is no table yet to say."""
    return _TABLE is None or _TABLE.get(job_id) is not None


def _janitor(jobs: Jobs, every_s: float = 30.0) -> None:
    while True:
        time.sleep(every_s)
        with contextlib.suppress(Exception):
            jobs.end_unwatched_chats()


def run_command(
    roboglot_args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 120.0,
    python: str = sys.executable,
) -> subprocess.CompletedProcess[str]:
    """A short Roboglot command the page needs an answer from (`robot add`, `memory clear`,
    `discover --json`): run to its end, its input empty, so nothing it asks can wait on a page
    that never answers. A command that asks for a yes is given `--yes` by its caller, and only
    after the page has asked the person itself. A password in an address is on no command line
    (`command.withheld`), as in a job."""
    shown, held = withheld(roboglot_args)
    return subprocess.run(
        [python, "-P", "-m", "roboglot", *shown],
        cwd=str(Path(cwd) if cwd is not None else Path.cwd()),
        env=_child_environment({**(env or {}), **held}),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


class Command:
    """`run_command` on a worker thread of its own, for a screen that needs a command's answer.

    Streamlit runs a tab's script, its fragments and its buttons' callbacks on one thread, and
    acts on a press only between two of the script's own calls, so a screen waiting there on a
    command held back the floating Stop over it until the command had ended, up to its timeout.
    A screen starts one of these and draws its answer once `done` is set. The working folder and
    the environment are the ones of the moment it was asked for, not of when its thread runs.
    `then`, where given, runs once the command has ended, before `done` is set."""

    def __init__(
        self,
        roboglot_args: Sequence[str],
        *,
        then: Callable[[], None] | None = None,
        **kw: Any,
    ) -> None:
        self.argv = list(roboglot_args)
        self.result: subprocess.CompletedProcess[str] | None = None
        self.error: str | None = None
        """What stopped it, where it gave no answer: its timeout ran out, or it could not start."""
        self.ended_at: float | None = None
        """When it ended, by the monotonic clock."""
        self.done = threading.Event()
        kw.setdefault("cwd", Path.cwd())
        kw["env"] = _child_environment(kw.get("env"))
        thread = threading.Thread(target=self._run, args=(kw, then), daemon=True, name="command")
        thread.start()

    def _run(self, kw: dict[str, Any], then: Callable[[], None] | None) -> None:
        try:
            try:
                self.result = run_command(self.argv, **kw)
            except subprocess.TimeoutExpired as e:
                self.error = f"roboglot {self.argv[0]} did not end within {e.timeout:g} s"
            except OSError as e:
                self.error = f"roboglot {self.argv[0]} could not start: {e}"
            if then is not None:
                then()
        finally:
            self.ended_at = time.monotonic()
            self.done.set()

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.returncode == 0

    @property
    def stdout(self) -> str:
        return self.result.stdout if self.result is not None else ""

    @property
    def said(self) -> str:
        """Everything it printed, or what stopped it."""
        if self.result is None:
            return self.error or ""
        return (self.result.stdout + self.result.stderr).strip()
