"""The onboard service's end of a goal's connection: JSON lines in and out.

`roboglot onboard goal` gives the robot a goal over the service's control connection
(`roboglot.onboard.control`), and the run that goal starts is shown at the terminal that gave it:
its questions are asked there, and that terminal's Ctrl-C stops it, never the service. This
module is the run's side of that connection. It changes three things about a run and nothing
about what the run does: where its questions are answered, where its narration is read, and how
it is stopped.

**The protocol**, one JSON object per line, after the control connection's own hello:

    in      {"op": "stop"}                          stop the run
            {"op": "stop", "now": true}             a fresh press, and let the terminal go
            {"op": "answer", "id": 3, "yes": true}  answer question 3, and no other
            end of input                            a stop nobody pressed

    out     {"ev": "run_dir", "path": ...}          where the record is being written
            {"ev": "event", "kind": ..., "t": ..., "data": {...}}   a record, as it is written
            {"ev": "status", "text": ..., "step": ...}              the status line's words
            {"ev": "notice", "text": ...}           a word about a line that was not taken
            {"ev": "ask", "id": 3, "kind": ..., "question": ..., "detail": ...}
            {"ev": "asked", "id": 3, "answer": true}   or `"withdrawn": why`
            {"ev": "end", "outcome": ..., "reason": ..., "exit_code": 0, ...}   last, once

**A question is put to a person and answered only by one.** Each carries an id, and an answer
names the question it answers, so a second answer cannot answer the next question, which may be
about a dangerous verb. A question taken back unanswered, by a stop, by the terminal going away,
or by nobody answering within `QUESTION_TIMEOUT_S`, raises `QuestionWithdrawn` rather than
returning no: the executor and the loop record a question that raised as unanswered, and a record
must never say a person said no when nobody did.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from roboglot.answers import GO_AHEAD, WATCHING, QuestionWithdrawn, confirm_question

if TYPE_CHECKING:
    from roboglot.log import LogEvent

ONBOARD_CHANNEL = "onboard"
"""The channel an answer given at `roboglot onboard goal` is recorded under: a terminal on the
onboard service's socket, beside the keyboard and the pipe of a run started at a terminal."""

QUESTION_TIMEOUT_S = 300.0
"""How long a goal's run waits on a question nobody answers before taking it back. A terminal's
own run waits for ever, and the person is in the room; the terminal that gave a goal may be a
session left open on another computer, and a run that asks is holding its loop, and its
heartbeat, until the answer comes."""

TEXT_CAP = 4000
"""The characters a string in an `event` keeps. The transcript keeps all of it; a terminal that
wants a prompt or an LLM's whole reply reads the run directory, and a connection is no place for
megabytes."""

ITEMS_CAP = 100
DEPTH_CAP = 8

END_FLUSH_S = 60.0
"""How long the last line waits for the terminal to read the ones before it. A terminal that has
gone fails the write at once, so this is only ever waited out on one that is there and slow, and
the run is over by then: the connection closing sooner would lose its `end` line."""

OP_LINE_MAX = 65_536
"""The longest line the run takes in, in bytes: the onboard control protocol's `MAX_LINE`, which
a goal's text already arrives under. An `answer` or a `stop` is under a hundred bytes, so a longer
line is no op anybody sent, and it is dropped with a notice rather than kept growing. Never a
bound on what the run sends."""

TERMINAL_GONE = "the goal's terminal went away"
"""The reason a goal's run ends with when the connection to the terminal that gave it ended,
which nobody pressed: unlike a stop from that terminal, it is no person's stop, so a fold the run
began by itself goes on to its pose."""


def trimmed(value: Any, depth: int = 0) -> Any:
    """`value` cut to a size a connection can carry: long strings shortened and saying by how
    much, long lists cut, bytes named by their length, and anything nested past `DEPTH_CAP`
    elided."""
    if depth > DEPTH_CAP:
        return "..."
    if isinstance(value, str):
        if len(value) <= TEXT_CAP:
            return value
        return f"{value[:TEXT_CAP]}... ({len(value) - TEXT_CAP} more characters)"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    if isinstance(value, Mapping):
        return {str(k): trimmed(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        kept = [trimmed(v, depth + 1) for v in items[:ITEMS_CAP]]
        if len(items) > ITEMS_CAP:
            kept.append(f"... ({len(items) - ITEMS_CAP} more)")
        return kept
    return value


def finite(value: Any) -> Any:
    """`value` with every number JSON has no word for, NaN and the infinities, said as text: the
    terminal reads the lines with a strict parser, and `NaN` is not JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Mapping):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


class Channel:
    """The connection's writer for the protocol's lines and its reader for the terminal's, each
    served by a thread.

    The writer drains a queue, so a terminal slow to read never stalls the run's loop, which
    shares its thread with the heartbeat and every verb steering the robot. The reader takes the
    connection's bytes on a thread of its own, so a blocked read can neither hold up the loop at
    its end nor anything else in the service."""

    def __init__(self, out: IO[str]) -> None:
        self._out = out
        self._cv = threading.Condition()
        self._events: deque[dict[str, Any]] = deque()
        self._closing = False
        self._on_broken: Callable[[], None] | None = None
        self._on_closed: Callable[[], None] | None = None
        self.broken = threading.Event()
        """A write failed, or one waited longer than `END_FLUSH_S`: the terminal is gone, and
        nothing more will be read."""
        self._writing_since: float | None = None
        """When the write under way began, or None between writes. A terminal that stops reading
        with its connection open holds a write here, and every line after it would queue."""
        self._writer = threading.Thread(target=self._pump, name="roboglot-front-out", daemon=True)
        self._writer.start()

    def on_broken(self, callback: Callable[[], None]) -> None:
        self._on_broken = callback

    def on_closed(self, callback: Callable[[], None]) -> None:
        """Called once `close` has sent its last line, or given up on it: the onboard service
        hangs the connection up then."""
        self._on_closed = callback

    def send(self, ev: str, **data: Any) -> None:
        """Queue a line. Every line is kept for a terminal that reads, however slowly, and none is
        dropped without a word: once a write has waited `END_FLUSH_S` for a terminal that stopped
        reading with its connection open, the next line finds the channel broken, as a terminal
        that went away breaks it, and the queue stops growing there."""
        with self._cv:
            if self._closing or self.broken.is_set():
                return
            began = self._writing_since
            stalled = began is not None and time.monotonic() - began > END_FLUSH_S
            if not stalled:
                self._events.append({"ev": ev, **data})
                self._cv.notify()
                return
        # Whoever sends may hold a lock the terminal's end takes: `Questions` sends a question,
        # and takes one back, under its own, and `on_broken` is `Front.on_end`, which takes that
        # lock first. Run on this thread, the end waited on its own sender for ever, the run's
        # loop among them. So it runs on a thread of its own, and the sender goes on.
        self._broke(elsewhere=True)

    def close(self, last: dict[str, Any] | None = None, *, timeout_s: float = END_FLUSH_S) -> None:
        """Send `last` after every line still queued, and wait for the writer, so the last line is
        out before the connection is hung up. Once only. A channel already broken is not waited
        on: nothing more reaches its terminal."""
        with self._cv:
            if self._closing:
                return
            if last is not None:
                self._events.append(last)
            self._closing = True
            self._cv.notify()
        if not self.broken.is_set():
            self._writer.join(timeout_s)
        callback = self._on_closed
        if callback is not None:
            with contextlib.suppress(Exception):
                callback()

    def _broke(self, *, elsewhere: bool = False) -> None:
        """The terminal is gone: said once, to whoever asked to hear it (`on_broken`), on this
        thread, which holds no lock, or with `elsewhere` on a thread of its own, for a sender
        that may hold one."""
        with self._cv:
            if self.broken.is_set():
                return
            self.broken.set()
            # nothing queued will reach it, so nothing is held for it either
            self._events.clear()
            self._cv.notify()
        callback = self._on_broken
        if callback is None:
            return

        def say_gone() -> None:
            with contextlib.suppress(Exception):
                callback()

        if elsewhere:
            threading.Thread(target=say_gone, name="roboglot-front-gone", daemon=True).start()
        else:
            say_gone()

    def _pump(self) -> None:
        while True:
            with self._cv:
                while not self._events and not self._closing and not self.broken.is_set():
                    self._cv.wait()
                if self.broken.is_set() or not self._events:
                    return
                line = self._events.popleft()
            self._write(line)

    def _write(self, line: dict[str, Any]) -> None:
        if self.broken.is_set():
            return
        try:
            try:
                text = json.dumps(line, ensure_ascii=True, default=str, allow_nan=False)
            except ValueError:
                text = json.dumps(finite(line), ensure_ascii=True, default=str, allow_nan=False)
            self._writing_since = time.monotonic()
            try:
                self._out.write(text + "\n")
                self._out.flush()
            finally:
                self._writing_since = None
        except (OSError, ValueError):
            self._broke()

    def start_reading(
        self,
        on_op: Callable[[Mapping[str, Any]], None],
        on_end: Callable[[], None],
        *,
        take: Callable[[], bytes],
    ) -> threading.Thread:
        """Read the terminal's lines with `take`, the connection's `recv`, which returns b"" at
        the end, each handed to `on_op`, then `on_end` once. A line that is not an op is said
        back as a notice and skipped."""

        def read() -> None:
            # a bytearray, and each newline looked for once, so a line is never copied or
            # scanned again for every chunk that brings more of it; and never longer than
            # `OP_LINE_MAX`, past which it is no op anybody sent and is dropped, with a word,
            # until the next newline
            pending = bytearray()
            dropping = False
            while True:
                try:
                    chunk = take()
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                looked = len(pending)
                pending += chunk
                start = 0
                while (end := pending.find(b"\n", looked)) != -1:
                    if dropping or end - start > OP_LINE_MAX:
                        if not dropping:
                            self._too_long()
                        dropping = False
                    else:
                        self._take(bytes(pending[start:end]), on_op)
                    start = looked = end + 1
                del pending[:start]
                if len(pending) > OP_LINE_MAX:
                    if not dropping:
                        self._too_long()
                    dropping = True
                    pending.clear()
            if pending.strip() and not dropping:
                self._take(bytes(pending), on_op)
            with contextlib.suppress(Exception):
                on_end()

        reader = threading.Thread(target=read, name="roboglot-front-in", daemon=True)
        reader.start()
        return reader

    def _too_long(self) -> None:
        self.send("notice", text=f"skipped a line longer than {OP_LINE_MAX} bytes")

    def _take(self, raw: bytes, on_op: Callable[[Mapping[str, Any]], None]) -> None:
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return
        try:
            op = json.loads(text)
        except ValueError:
            op = None
        if not isinstance(op, dict) or not isinstance(op.get("op"), str):
            self.send("notice", text=f"skipped a line that is not an op: {text[:80]!r}")
            return
        try:
            on_op(op)
        except Exception as e:
            self.send("notice", text=f"could not act on {op.get('op')!r}: {type(e).__name__}: {e}")


@dataclass(eq=False)
class _Question:
    id: int
    kind: str
    question: str
    answered: threading.Event = field(default_factory=threading.Event)
    answer: bool | None = None
    withdrawn: str | None = None


class Questions:
    """A goal's yes-or-no questions: put, answered by id, or taken back.

    `ask` waits on the run's own thread, for the run's answerers, which the loop and the executor
    call synchronously."""

    def __init__(self, channel: Channel) -> None:
        self._channel = channel
        self._lock = threading.Lock()
        self._pending: dict[int, _Question] = {}
        self._ids = itertools.count(1)
        self.gone = False
        """The terminal's connection has ended, so nobody is there to answer anything."""
        self._closed: str | None = None

    def someone_there(self) -> bool:
        return not self.gone

    def close(self, why: str) -> None:
        """The run was stopped: no question is put from now on, and every one waiting is taken
        back with `why`. Under the lock `_put` takes, so a question being put as the stop comes
        is either refused there or registered in time to be taken back here, and the loop never
        waits on one with the stop already sent."""
        with self._lock:
            if self._closed is None:
                self._closed = why
        self.withdraw_all(why)

    def end(self) -> bool:
        """Nobody is at the terminal any more: no question is put from now on. False where that
        was already so. Under the lock `_put` takes, so no question slips in after it."""
        with self._lock:
            if self.gone:
                return False
            self.gone = True
            return True

    def _put(self, kind: str, question: str, detail: str | None) -> _Question:
        with self._lock:
            if self.gone:
                raise QuestionWithdrawn("nobody is at the goal's terminal to answer it")
            if self._closed is not None:
                raise QuestionWithdrawn(self._closed)
            asked = _Question(next(self._ids), kind, question)
            self._pending[asked.id] = asked
            # under the lock, as its withdrawal is sent, so the terminal never reads a question's
            # withdrawal before the question
            extra = {"detail": detail} if detail else {}
            self._channel.send("ask", id=asked.id, kind=kind, question=question, **extra)
        return asked

    def ask(
        self,
        kind: str,
        question: str,
        detail: str | None = None,
        *,
        timeout_s: float = QUESTION_TIMEOUT_S,
    ) -> bool:
        asked = self._put(kind, question, detail)
        if not asked.answered.wait(timeout_s):
            self._withdraw(asked, f"nobody answered within {timeout_s / 60:g} minutes")
        return self._settle(asked)

    def answer(self, question_id: object, yes: object) -> bool:
        """Answer the question `question_id` names, if it is still waiting. False, and nothing
        changed, for an id that is unknown, already answered or taken back, and for a yes that
        is not a boolean: a stray or doubled answer answers nothing."""
        if isinstance(question_id, bool) or not isinstance(question_id, int):
            return False
        if not isinstance(yes, bool):
            return False
        with self._lock:
            asked = self._pending.get(question_id)
            if asked is None or asked.answer is not None or asked.withdrawn is not None:
                return False
            asked.answer = yes
        asked.answered.set()
        return True

    def withdraw_all(self, why: str) -> None:
        with self._lock:
            waiting = list(self._pending.values())
        for asked in waiting:
            self._withdraw(asked, why)

    def _withdraw(self, asked: _Question, why: str) -> None:
        with self._lock:
            if asked.answer is not None or asked.withdrawn is not None:
                return
            asked.withdrawn = why
            self._channel.send("asked", id=asked.id, withdrawn=why)
        asked.answered.set()

    def _settle(self, asked: _Question) -> bool:
        with self._lock:
            self._pending.pop(asked.id, None)
        if asked.withdrawn is not None:
            raise QuestionWithdrawn(asked.withdrawn)
        answer = bool(asked.answer)
        self._channel.send("asked", id=asked.id, answer=answer)
        return answer


class Answerer:
    """One kind of question a goal's run puts, answered at the terminal that gave the goal, and
    marked for the record.

    `asks_a_person` is asked at the moment of asking, as a terminal's own are: true while the
    terminal is there, false once its connection has ended, so a dangerous verb is refused rather
    than put to nobody. `channel` names where the answer came from beside that."""

    channel = ONBOARD_CHANNEL
    answers_as: str | None = None
    """Set where the client answers every question itself, unseen (`roboglot onboard goal
    --yes`): then nobody is asked however long the connection stays open, and the record names
    this, never a person (`roboglot.log.who_answered`)."""

    def __init__(
        self,
        front: Front,
        kind: str,
        words: Callable[..., tuple[str, str | None]],
    ) -> None:
        self._front = front
        self._kind = kind
        self._words = words

    def __call__(self, *args: Any) -> bool:
        question, detail = self._words(*args)
        return self._front.ask(self._kind, question, detail)

    def asks_a_person(self) -> bool:
        if self.answers_as is not None:
            return False
        return self._front.questions.someone_there()


def _confirm_words(name: str, params: dict[str, Any]) -> tuple[str, str | None]:
    # the executor quotes the question in its record in exactly these words
    return confirm_question(name, params), None


class Front:
    """The service's end of one goal's connection: its lines out, the terminal's ops in, its
    questions and its stop.

    `roboglot.onboard.brain` binds it to the goal's run, and its stop sets that run's abort as the
    kill switch's first press does."""

    def __init__(
        self,
        channel: Channel,
        command: str,
        *,
        quit_now: Callable[[], None],
    ) -> None:
        from roboglot import ui

        self.command = command
        self._channel = channel
        #: what a stop with `now` does after the first: a goal is one run of many, and the
        #: service never quits for one terminal, so the terminal is let go while the run ends
        #: (`Service._let_go`)
        self._quit_now = quit_now
        self.questions = Questions(channel)
        self._status = ui.RunStatus()
        self._said: tuple[str, str] = ("", "")
        self._lock = threading.Lock()
        self._agent: Any = None
        self._aio: asyncio.AbstractEventLoop | None = None
        self._stops = 0
        self._gone_stop = False
        self._finished = False
        self.outcome: dict[str, Any] | None = None
        """What `end` reports, once known: a run's result or an error."""
        self.confirm = Answerer(self, "confirm", _confirm_words)
        self.decide = Answerer(self, "decide", lambda why: (GO_AHEAD, why))
        self.acknowledge = Answerer(self, "acknowledge", lambda why: (WATCHING, why))

    # ── lines out ──

    def notice(self, text: str) -> None:
        self._channel.send("notice", text=text)

    def run_dir(self, path: Path | str) -> None:
        self._channel.send("run_dir", path=str(path))

    def view(self, event: LogEvent) -> None:
        """A log observer: each record to the terminal as it is written, and the status line's
        words whenever they change. It never raises: the terminal is a second reader of the
        record, and a reader that failed must not cost the run an event."""
        with contextlib.suppress(Exception):
            self._channel.send(
                "event", kind=event.kind, t=round(event.t, 3), data=trimmed(event.data)
            )
            self.status_from(event)

    def status_from(self, event: LogEvent) -> None:
        self._status.sink(event)
        said = self._status.words
        if said != self._said:
            self._said = said
            step, text = said
            self._channel.send("status", text=text, step=step or None)

    def errored(self, reason: str) -> None:
        if self.outcome is None:
            self.outcome = {"outcome": "error", "reason": reason}

    def finished(
        self,
        outcome: str,
        reason: str,
        *,
        run_dir: Path | str | None = None,
        summary: Mapping[str, Any] | None = None,
    ) -> None:
        self.outcome = {
            "outcome": outcome,
            "reason": reason,
            "run_dir": None if run_dir is None else str(run_dir),
            "summary": trimmed(dict(summary or {})),
        }

    def end(self, exit_code: int) -> None:
        """The last line: the outcome, its reason and the exit code, then the channel closes."""
        out = dict(self.outcome or {})
        if not out:
            out = {
                "outcome": "success" if exit_code == 0 else "error",
                "reason": "" if exit_code == 0 else f"exit code {exit_code}",
            }
        self._channel.close({"ev": "end", **out, "exit_code": exit_code})

    # ── questions ──

    def ask(self, kind: str, question: str, detail: str | None = None) -> bool:
        """One of the run's questions, waited for on the loop's thread, as a terminal's own are.

        Said on the service's stderr and kept in its saved terminal, as a terminal's question and
        its answer are. A question taken back because the run was stopped sets the stop before
        the loop runs another line, so nothing moves between the two."""
        from roboglot import ui

        if self._stops or self.questions.gone:
            # a run already stopped puts no new question: it would hold the loop, and the
            # heartbeat with it, for an answer nobody is going to give
            self._stop_on_loop()
            raise QuestionWithdrawn(self._withdrawal())
        if detail:
            # the pilot's words, on the service's stderr: an escape sequence left in could
            # erase the lines above it where that is read (`ui.printable`)
            self._say(ui.printable(detail), warn=True)
        self._say(f"{question} [answered at roboglot onboard goal]")
        try:
            answer = self.questions.ask(kind, question, detail)
        except QuestionWithdrawn as e:
            with contextlib.suppress(Exception):
                ui.note(f"{question} [onboard goal]: withdrawn ({e})")
            if self._stops or self.questions.gone:
                self._stop_on_loop()
            raise
        with contextlib.suppress(Exception):
            ui.note(f"{question} [onboard goal]: {'y' if answer else 'n'}")
        return answer

    def _say(self, text: str, *, warn: bool = False) -> None:
        """A line on the service's stderr that can never fail whatever said it: a stop, a
        question or its answer."""
        from rich.text import Text

        from roboglot import ui

        with contextlib.suppress(Exception):
            ui.err_console.print(Text(text, style=ui.STYLES["warn"] if warn else ""))

    def _gone(self) -> bool:
        """Whether the run's stop is the terminal's going away rather than a stop from it: the
        first stop says which, and before any stop, the terminal's connection having ended does."""
        with self._lock:
            return self._gone_stop if self._stops else self.questions.gone

    def _withdrawal(self) -> str:
        return TERMINAL_GONE if self._gone() else "the run was stopped"

    # ── ops in ──

    def on_op(self, op: Mapping[str, Any]) -> None:
        name = op.get("op")
        if name == "answer":
            if not self.questions.answer(op.get("id"), op.get("yes")):
                self.notice(f"no question {op.get('id')!r} is waiting for that answer")
            return
        if name == "stop":
            self.stop(now=op.get("now") is True)
            return
        self.notice(f"roboglot {self.command} takes stop and answer, not {name!r}")

    def on_end(self) -> None:
        """The terminal's connection ended, or broke: nobody is there any more. Every question is
        taken back, and the run is stopped, as nobody pressing anything."""
        if not self.questions.end():
            return
        # the stop first: it is named the terminal's going away before any question is taken
        # back, so a question withdrawn by it can never be read as a person's stop
        self.stop(gone=True)

    # ── a run's stop ──

    def bind(self, agent: Any, aio: asyncio.AbstractEventLoop) -> None:
        """The run's loop, on the loop's thread, once it exists. A stop the terminal sent before
        there was a loop to stop is applied now."""
        with self._lock:
            self._agent, self._aio = agent, aio
            stopped = self._stops > 0
        if stopped:
            self._stop_on_loop()

    def unbind(self) -> None:
        """The run has ended: a stop from now on stops nothing, and is not said to."""
        with self._lock:
            self._finished = True

    def stop(self, *, now: bool = False, gone: bool = False) -> None:
        """A stop from the goal's terminal, its Ctrl-C. The first is the kill switch's first
        press: the abort is set, which ends the verb that is moving and sends a stop, and the
        run's teardown runs as for any run a person stopped, with the fold that press asked for.
        Every stop after the first is a person's fresh press, which stops that fold as `q` does
        (`_pressed_again`), `now` among them: `roboglot onboard goal` sends each Ctrl-C after its
        first with `now`, and the terminal is then let go at once (`quit_now`) while the run
        ends, the run told of the press first.

        `gone` is the stop the connection's ending makes, which nobody pressed: the run ends as
        `TERMINAL_GONE` says, and a fold the run began by itself goes on to its pose, as it does
        when a heartbeat fails, since only a person's stop leaves an arm where it is."""
        with self._lock:
            if self._finished:
                return
            self._stops += 1
            first = self._stops == 1
            if first:
                self._gone_stop = gone
            aio = self._aio
        # The stop first, and any word of it after: a line on stderr can block, or fail, and
        # neither may keep the abort unset.
        if first and aio is not None:
            with contextlib.suppress(RuntimeError):  # the loop has already closed
                aio.call_soon_threadsafe(self._stop_on_loop)
        elif not gone and aio is not None:
            # a fresh press, `now` among them, told to the run before the terminal is let go:
            # told nothing, the run let the fold the first stop asked for go on to its pose
            # under the hand that pressed again
            with contextlib.suppress(RuntimeError):  # the loop has already closed
                aio.call_soon_threadsafe(self._pressed_again)
        # Every stop, a repeat and `now` among them, closes the questions: none is put from now
        # on, and one waiting is taken back, since a run waiting on one holds its loop, where no
        # second press reaches.
        self.questions.close(self._withdrawal())
        if now and not first:
            # the letting go first: a word can wait on a stderr nobody reads
            self._quit_now()
            self._say("stop: letting the terminal go at once", warn=True)
            return
        if not first:
            return
        # held there, or what the cancelled call and the verb then write goes over it
        self._status.stopping()
        self._channel.send("status", text="stopping the robot", step=None)
        said = TERMINAL_GONE if gone else "a stop from the goal's terminal"
        self._say(f"stop: {said}, cancelling the verb and stopping the robot", warn=True)

    def _stop_on_loop(self) -> None:
        """On the loop's thread: name the stop, unless something else already stopped the run,
        and set the abort. A stop somebody pressed is told to the run as a person's whatever
        stopped it first (`AgentLoop.a_person_stopped`): a heartbeat that had failed kept the
        abort's reason, and the count before an arm's first fold never heard the stop."""
        from roboglot.agent.loop import GOAL_STOP

        agent = self._agent
        if agent is None or self._finished:
            return
        gone = self._gone()
        if not gone and callable(told := getattr(agent, "a_person_stopped", None)):
            told()
        if not agent.executor.abort.is_set() and not agent.stop_reason:
            agent.stop_reason = TERMINAL_GONE if gone else GOAL_STOP
        agent.executor.abort.set()

    def _pressed_again(self) -> None:
        """On the loop's thread: a stop after the first, told to the run as a person's fresh
        press. The abort is set already, and the fold a run ends with heard none of these: one
        that came after a heartbeat failed, or after the first stop, went on to its pose under
        the hand that pressed (`AgentLoop._a_fresh_press`)."""
        agent = self._agent
        if agent is None or self._finished:
            return
        if callable(told := getattr(agent, "a_person_stopped", None)):
            told()
