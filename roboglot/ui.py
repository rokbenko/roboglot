"""One place that decides what Roboglot looks like in a terminal.

The CLI grew its colours inline: a `[green]` here, a `Table` there, an emoji in one command
and a dim line in another, with nothing saying which green meant *this worked* and which
meant *this is installed*. This module is that vocabulary in one file, so a new command
inherits the house style instead of inventing a third one.

Three rules run through it.

**Text is data.** An LLM's reasoning, a robot's manifest and an error naming
``roboglot[anthropic]`` all contain square brackets, and Rich reads those as markup: it drops
`[bold]` silently and raises on an unpaired `[/think]`. Everything here takes plain strings
and wraps them in `rich.text.Text`, which never parses. No renderable in this file is built
from an f-string with a tag in it, and the style names are the concrete Rich ones rather
than theme keys, so these renderables also work on a bare `Console` a test just made.

**The terminal is not the only reader.** The same commands run into a pipe, a file, a CI log
and a Windows console whose codepage has no arrow. Glyphs come from a table with an ASCII
half chosen from the stream's own encoding, and the spinner and the status line stand down
entirely when nobody is watching.

**Chrome goes to stderr.** Spinners and the status line live on `err_console`, answers on
`console`, so `roboglot list-adapters > adapters.txt` gets the table and nothing else, and a
live region never has to share a console with the answer it is decorating.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import io
import os
import re
import sys
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO, Any

from rich import box
from rich.cells import cell_len
from rich.console import Console, Group, NewLine, RenderableType
from rich.control import Control
from rich.measure import Measurement
from rich.panel import Panel
from rich.segment import Segment
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# ── the vocabulary ──────────────────────────────────────────────────────────────────────

STYLES: dict[str, str] = {
    "ok": "green",  # it worked, it is installed, it is there
    "warn": "yellow",  # it wants attention and nothing is broken
    "fail": "bold red",  # it did not do what was asked
    "muted": "dim",  # context: paths, counts, hints
    "key": "bold",  # the name of a thing
    "accent": "cyan",  # a value worth finding again: a robot, a provider
    "rule": "dim",  # the separators between steps
}
"""Concrete Rich styles, not theme keys: `STYLES["ok"]` is the string `green`, so a
renderable built here renders on any console, including the bare ones tests hand around."""

THEME = Theme(STYLES)
"""The same names, installed on Roboglot's own consoles, so `[ok]` markup works for anyone who
wants it. Nothing in this file relies on it."""

MEMBER_STYLES = (
    "cyan",
    "magenta",
    "green",
    "yellow",
    "blue",
    "bright_cyan",
    "bright_magenta",
    "bright_green",
)
"""One per robot in a team. Several narrate at once and the eye finds a colour faster than it
reads a name; the team's own lines are bold and wear none of these. Eight of them, because
that is what a pilot team may hold (`PILOTS_MAX_MEMBERS`)."""

MARKS = ("start", "send", "ok", "fail", "warn", "other", "note", "team", "end")
"""The kinds of moment a log line can be, and the glyph fields that answer for them."""


@dataclass(frozen=True)
class Glyphs:
    """What a line wears in its gutter, and the few decorations outside it.

    Every gutter glyph is at most two cells wide, so the label column lines up whichever
    half is in use."""

    start: str
    send: str
    ok: str
    fail: str
    warn: str
    other: str
    note: str
    team: str
    end: str
    bubble: str
    dot: str
    spinner: str
    carry: str
    """The mark at the start of each row after the first of the confirm question, where the
    question goes on: Roboglot's own cells, so no row of the arguments, however they are padded,
    can begin where a question begins. A character, not a style, so a pipe with no colour shows
    it, and one cell wide in every terminal (East Asian Width narrow), so the fold has it right."""

    def mark(self, name: str | None) -> str:
        """The glyph for a `LogLine.mark`, or nothing for a line that speaks for itself."""
        return getattr(self, name) if name in MARKS else ""


UNICODE = Glyphs(
    start="▶",
    send="→",
    ok="✓",
    fail="✗",
    warn="⚠",
    other="•",
    note="·",
    team="◆",
    end="■",
    bubble="\U0001f4ac",
    dot="·",
    spinner="dots",
    carry="¦",
)
ASCII = Glyphs(
    start=">",
    send="->",
    ok="+",
    fail="x",
    warn="!",
    other="*",
    note="-",
    team="#",
    end="=",
    bubble="",
    dot="-",
    spinner="line",
    carry="|",
)

_PLAIN = {
    "✅": "[ok]",  # the registry's built-in tick, a rehearsed backend
    "🧪": "[exp]",  # experimental, a bound backend
    "🤖": "[hw]",  # a verified backend, run on hardware
    "📄": "[desc]",  # a described body, which nothing drives
    "🚧": "[wip]",
    "⏳": "[wip]",
    "⚠️": "[!]",
    "❌": "[no]",
    "💬": "task",  # the speech bubble before a task panel's title
    "·": "-",  # the middle dot this project separates fields with
    "—": "-",  # an em dash the codepage has not got
    "–": "-",  # noqa: RUF001 - nor an en dash
    "§": "S",  # and no section sign
    "°": " deg",
    "±": "+/-",
    "…": "...",
    "→": "->",
    "←": "<-",
    "≈": "~",
    "×": "x",  # noqa: RUF001 - the multiplication sign
}


def glyphs_for(target: Console) -> Glyphs:
    """ASCII when the stream cannot carry anything else.

    A redirected stderr on Windows is cp1252, and that is exactly the stream people redirect
    the log into: without this the arrows and ticks arrive as `?`."""
    return ASCII if target.options.ascii_only else UNICODE


def degrade(text: str, glyphs: Glyphs) -> str:
    """Roboglot's own decoration, spelled for the stream in hand.

    Only the characters this project puts in its own strings: the adapter registry's status
    emoji, the middle dot it separates fields with, the dashes and the section sign. What an
    LLM or a robot wrote is left exactly as it wrote it."""
    if glyphs is not ASCII:
        return text
    for fancy, plain in _PLAIN.items():
        text = text.replace(fancy, plain)
    return text


# ── the consoles ────────────────────────────────────────────────────────────────────────


def tolerate_narrow_encodings() -> None:
    """Stop a stream's encoding turning Roboglot's output into a crash.

    Windows uses the ANSI codepage when Python writes to a pipe, and Roboglot prints ticks and
    a speech bubble and the status emoji in `doctor`. On cp1252 those raise UnicodeEncodeError and
    take the command with them, which is why `glyphs_for` exists to avoid printing them at
    all. This is the backstop for the text Roboglot did not choose: replacing what the
    codepage cannot carry costs a glyph, and raising costs the command.

    A UTF-8 stream can carry every character but half of one, a lone surrogate, and a strict one
    (stdout on a pipe) raises on it. The consoles write one out (`ACTS`), and so does `printable`,
    but Roboglot prints some JSON raw, a robot's entry among it, with its letters as letters, and
    a JSON string can hold one (`"\\ud800"` decodes to it). There it is written as the same
    escape (`backslashreplace`, which stderr has always had), which is what JSON itself writes."""
    for stream in (sys.stdout, sys.stderr):
        if not hasattr(stream, "reconfigure"):
            continue
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if not encoding.startswith("utf"):
            with contextlib.suppress(Exception):
                stream.reconfigure(errors="replace")
        elif getattr(stream, "errors", None) in ("strict", "surrogateescape"):
            with contextlib.suppress(Exception):
                stream.reconfigure(errors="backslashreplace")


class TeeConsole(Console):
    """A Roboglot console: whatever it prints is also printed into the open capture.

    The forward happens AFTER the terminal has had the object, because `rich.rule.Rule`
    truncates its title `Text` in place to the width it is being drawn at, and whichever
    console renders first decides what the other one sees.

    What the capture does NOT see is Rich's live region. A `Status` adds its spinner frame
    inside `Console.print`, after the render hook has run, so the subclass only ever sees the
    bare objects a caller passed; the refresh thread's own `print(Control())` is dropped by
    `Capture.forward`; and `Live.stop` asks for its trailing blank line through `line()`,
    which is overridden below because on the terminal that newline is erased again by a
    cursor control the capture never gets.

    And the screen never obeys a character in the text it is handed (`_write_buffer`).

    While a command's `writing` is open, a print made anywhere but on its writer's thread is
    handed to that thread, which makes it, the capture's copy included, in the order it was
    printed (`TerminalWriter`). A live region's own frames stay on Rich's thread: they draw
    nothing that is a line, and Rich's lock keeps each one out of any print.
    """

    def print(self, *objects: Any, **kwargs: Any) -> None:
        writer = _routed()
        if writer is not None and not _frame_only(objects):
            writer.put(
                functools.partial(self._printed, objects, kwargs),
                droppable=_droppable(),
                console=self,
            )
            return
        self._printed(objects, kwargs)

    def _printed(self, objects: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().print(*objects, **kwargs)
        capture = _capture
        if capture is not None:
            with _off_the_terminal():  # the file's copy, which no terminal holds
                capture.forward(self, objects, kwargs)

    def _write_buffer(self) -> None:
        """Where everything this console prints leaves it, filtered before Rich chooses how.

        About a thousand calls hand Roboglot's two consoles text, and an LLM's, a robot's, a
        server's or a stored run's words reach many of them: a step line, the live status
        line, a panel's cell, a rule's title, the hand-off's lines. Filtered one at a time, the
        next one written raw would have been the hole. So each segment of text in the buffer
        has every character in `ACTS` written out as its escape, its line breaks kept, while a
        segment Rich made for its own cursor (`control`) goes as it is, and so do the colours,
        which Rich adds from styles after this. Text with none of them leaves byte for byte as
        before.

        Here and not in `_render_buffer`, which an earlier round used: on Windows a console
        Rich found without VT when it was built, which is every pipe, is written by Rich's
        legacy renderer, which takes the segments from the buffer and never calls
        `_render_buffer`. This runs before either road is chosen, and changes nothing about
        which. Read against Rich 15.0.0, the only Rich on this machine and the one the lock
        holds; the project allows 13.7 and later, which could not be read here.
        `tests/test_ui.py` fails if Rich stops calling this: through a buffer, and through a
        real pipe on each platform's own road."""
        with self._lock:
            if self._buffer_index == 0:
                self._buffer[:] = [
                    segment if segment.control else Segment(_shown(segment.text), *segment[1:])
                    for segment in self._buffer
                ]
        super()._write_buffer()

    def line(self, count: int = 1) -> None:
        """Rich's own blank line, kept off the capture.

        Its only caller on the run path is `Live.stop`, which prints one and then erases it
        with a control that does not go through `print`. Following it into the file would put
        a blank line in for every prompt, every paused status and every spinner. A blank line
        Roboglot asks for itself goes through `print` and is captured like anything else."""
        Console.print(self, NewLine(count))


def make_console(*, stderr: bool = False, no_color: bool = False) -> TeeConsole:
    """One console, built the way every Roboglot console is built.

    `highlight=False` because Rich's guesses at what is a number or a path are wrong as
    often as they are right in this output, and `emoji=False` because a robot that names a
    verb `:kick:` must not have it replaced by a picture."""
    return TeeConsole(
        stderr=stderr,
        theme=THEME,
        highlight=False,
        emoji=False,
        no_color=no_color or bool(os.environ.get("NO_COLOR")),
    )


tolerate_narrow_encodings()
# At import, not only in `configure`: Typer renders `--help` from a console of its own while
# it is still parsing, which is before any callback of ours has run, and this project's help
# text has emoji in it.

console = make_console()
"""Answers: tables, verdicts, the things you would redirect into a file."""

err_console = make_console(stderr=True)
"""Everything else: the log, the status line, warnings, errors."""


def _printable(text: str) -> str:
    """The text with everything in `ACTS` but its line breaks taken out, on the way into the file.

    `terminal.txt` is the one thing in a run directory meant to be read with `cat`, and a control
    character in it is executed by the reader's terminal rather than shown to them. Rich strips
    its own set (`rich.control.STRIP_CONTROL_CODES`) and ESC is not in it, so an escape that
    arrived inside *text* rather than from a style goes straight through: `ESC[2J` clears the
    reader's screen, `ESC]0;...BEL` retitles their window, `ESC[?1049h` swaps their buffer. A
    one-character CSI does the same on a terminal that takes 8-bit controls, and a bidi override
    reorders the line the reader reads. The text is not ours. It is the goal somebody typed, the
    body of a `.glot` fetched off the internet, whatever the LLM said it was thinking, and an
    error message from a robot.

    The same table the screen writes out (`ACTS`), so the file keeps nothing the screen would
    not have shown. Dropped rather than escaped, because this file is read by a person and not
    parsed, and `transcript.jsonl` beside it keeps every character as it came (JSON escapes it,
    so it is safe there and recoverable from there)."""
    return _DROPPED.sub("", text)


class _CaptureSink:
    """Where the capture console writes: a buffer until there is a run directory, then a file.

    A plain object rather than a `TextIOWrapper` for two reasons. It has no `fileno` and no
    `isatty`, which keeps Rich off both its terminal path and, on Windows, its Win32 console
    path. And its `encoding` is set per forwarded print to the encoding of the console that
    did the printing, which is the whole of how the file ends up wearing the same glyphs the
    screen did: Rich derives `ascii_only` from nothing but that attribute."""

    def __init__(self) -> None:
        self.encoding = "utf-8"
        self._sink: IO[str] = io.StringIO()
        self._buffered = True

    def write(self, text: str) -> int:
        return self._sink.write(_printable(text))

    def flush(self) -> None:
        with contextlib.suppress(ValueError):
            self._sink.flush()

    def swap(self, opened: IO[str]) -> None:
        """Move to a real file, carrying everything printed before it existed, and on disk at
        once: each print flushes what it wrote, and a terminal holding a write lets no print
        through, so the header waited in the file's buffer for one, and a process that left by
        `os._exit` meanwhile left the file empty."""
        if self._buffered:
            opened.write(self._sink.getvalue())  # type: ignore[attr-defined]
            opened.flush()
        self._sink = opened
        self._buffered = False

    def close(self) -> None:
        if not self._buffered:
            with contextlib.suppress(Exception):
                self._sink.close()


class TerminalCapture:
    """Everything the run put on your terminal, kept so it can be read back.

    The transcript says what Roboglot did. This says what you saw while it did it: the header,
    the narration, the warnings, the questions and the answers you typed, the verdict. It
    starts buffering before there is a run directory, because the first thing a run prints is
    the header and the first thing a bad flag prints is an error, and a run that never gets
    as far as a directory must not leave one behind.
    """

    def __init__(self, *, source: Console, width: int | None = None) -> None:
        self._sink = _CaptureSink()
        # A plain Console, never a TeeConsole: this one is the end of the line.
        # `force_terminal=False` beats FORCE_COLOR and TTY_COMPATIBLE; `color_system=None`
        # makes every style a pass-through, so the file carries no escape codes and no
        # terminal hyperlinks; `theme` because an unknown style name raises; `legacy_windows`
        # mirrored so the box characters and the width arithmetic match the screen's.
        self._console = Console(
            # a duck-typed writer: Rich only ever asks it to `write`, `flush` and say what
            # its `encoding` is, and withholding `fileno`/`isatty` is the point
            file=self._sink,  # type: ignore[arg-type]
            force_terminal=False,
            force_interactive=False,
            force_jupyter=False,
            color_system=None,
            no_color=True,
            theme=THEME,
            highlight=False,
            emoji=False,
            legacy_windows=source.legacy_windows,
            width=width,
        )
        self._lock = threading.RLock()
        self.path: Path | None = None
        self.broken: str | None = None
        """Why the capture stopped, if it did. A file that cannot be written is never allowed
        to cost the terminal a line, so the first failure disables the capture and is
        remembered here instead of raised."""
        self.owed: str | None = None
        """What the command ended on, once it has raised, for the press that ends the process
        before whoever closes this can say so (`last_word`)."""
        self._closed = False

    # ── what goes in ──

    def forward(self, source: Console, objects: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if objects and all(isinstance(o, Control) for o in objects):
            return  # a live-region frame: it draws nothing off a terminal anyway
        with self._lock:
            if self._closed or self.broken is not None:
                return
            self._sink.encoding = source.encoding
            try:
                self._console.print(*objects, **kwargs)
            except Exception as e:
                self.broken = f"{type(e).__name__}: {e}"

    def note(self, *lines: str) -> None:
        """A line for the file that was never on the screen.

        What you typed at a prompt is the reason this exists: the question is written raw to
        stderr and your answer is echoed by the terminal itself, so Roboglot never prints it
        and a tee cannot see it."""
        with self._lock:
            if self._closed or self.broken is not None:
                return
            try:
                for line in lines:
                    self._console.print(
                        line, markup=False, highlight=False, soft_wrap=True, style=None
                    )
            except Exception as e:
                self.broken = f"{type(e).__name__}: {e}"

    # ── where it ends up ──

    def attach(self, run_dir: Path, name: str = "terminal.txt") -> Path | None:
        """Point the capture at a file in the run directory, carrying the buffer with it."""
        with self._lock:
            if self._closed or self.broken is not None or self.path is not None:
                return self.path
            path = Path(run_dir) / name
            try:
                opened = path.open("w", encoding="utf-8", errors="replace", newline="")
                self._sink.swap(opened)
            except OSError as e:
                self.broken = f"{type(e).__name__}: {e}"
                return None
            self.path = path
            return path

    def close(self) -> None:
        """Finish the file, and say so on screen if it is not the whole session.

        A capture that broke stops forwarding and the file simply stops, which reads exactly
        like a run that stopped there. So it says which it was, in the file where somebody
        will read it and on the screen where somebody is still standing: a truncated record
        that declares itself is recoverable, and one that does not is a wrong answer to the
        only question the file exists to answer."""
        broke = self.broken
        path = self.path
        with self._lock:
            if broke is not None and path is not None:
                # straight to the file: whatever broke is between here and the console
                with contextlib.suppress(Exception):
                    self._sink.write(f"\n(the terminal log stops here: {broke})\n")
            self._closed = True
            self._sink.close()
        global _capture
        if _capture is self:
            _capture = None
        if broke is not None and path is not None:
            with contextlib.suppress(Exception):
                err_console.print(
                    Text(
                        f"{path.name} is not the whole session: {broke}",
                        style=STYLES["warn"],
                    ),
                    markup=False,
                    soft_wrap=True,
                )


_capture: TerminalCapture | None = None


def begin_capture(*, header: Iterable[str] = (), width: int | None = None) -> TerminalCapture:
    """Start keeping what the terminal shows. Nothing is written until `attach`."""
    global _capture
    _capture = TerminalCapture(source=err_console, width=width)
    if header:
        _capture.note(*header)
    return _capture


def active_capture() -> TerminalCapture | None:
    return _capture


def note(*lines: str) -> None:
    """Write a capture-only line, or do nothing when nothing is being captured. In turn with what
    the consoles print while a writer is on (`writing`), so the file holds it where it was said,
    and straight into the file once the end has given up on the terminal, since nothing queued
    behind the write it holds is ever written: a crash said after that is said there."""
    capture = _capture
    if capture is None:
        return
    writer = _writer
    if writer is not None and writer.given_up:
        capture.note(*lines)
        return
    _in_turn(functools.partial(_noted, capture, lines))


def _noted(capture: TerminalCapture, lines: tuple[str, ...]) -> None:
    """A note made in turn: a write into the file and none to the terminal (`_off_the_terminal`)."""
    with _off_the_terminal():
        capture.note(*lines)


def _off_the_terminal() -> contextlib.AbstractContextManager[None]:
    """`TerminalWriter.off_the_terminal` on a command's writer's own thread, nothing elsewhere."""
    writer = _writer
    if writer is not None and writer.on_its_thread():
        return writer.off_the_terminal()
    return contextlib.nullcontext()


def attach_capture(run_dir: Path) -> None:
    """Hand the capture its run directory. Safe to call when nothing is capturing. Here and now,
    never in turn: what was printed before is carried into the file whenever it is attached, and
    a terminal that holds a write must not keep the file from being made."""
    capture = _capture
    if capture is not None:
        capture.attach(run_dir)


def configure(*, no_color: bool = False) -> None:
    """Rebuild both consoles for this invocation.

    Rich reads `NO_COLOR`, `FORCE_COLOR` and the stream's encoding when a console is made,
    and Roboglot's are made at import, which is before `--no-color` has been parsed and before
    a test has swapped the streams. One call at the top of the root callback is what makes
    those answers current. Both names are module attributes on purpose: reach them as
    `ui.console`, never by importing the object, or you will be holding yesterday's."""
    global console, err_console
    tolerate_narrow_encodings()
    console = make_console(no_color=no_color)
    err_console = make_console(stderr=True, no_color=no_color)
    # An open capture survives the rebuild: it is looked up at print time, not held by the
    # console, so the new pair forwards into it exactly as the old pair did.


# ── the terminal, written on a thread of its own while a command runs ───────────────────

HELD_LINES = 1000
"""How many of the lines a run's loop prints may wait for a terminal that has stopped taking
writes before the newest are dropped, and counted (`TerminalWriter`). A bound on memory and
nothing else: a line waiting here is one print's worth of Rich objects, a few hundred bytes for
a step line, and `transcript.jsonl` keeps every event whatever becomes of its line here."""

END_WRITES_S = 60.0
"""How long the end of a command waits for a terminal that has stopped taking writes to take
what was printed before, the verdict among it (`writing`): as long as a page's last line waits
for the page to read the ones before it (`roboglot.front.END_FLUSH_S`). Past it the process
leaves without them, rather than wait on a terminal that may never take another write."""

WAIT_LOOK_S = 0.05
"""How often a wait for the writer looks up from it, as often as a question put on the loop's
thread does (`roboglot.safety.ASK_POLL_S`): an untimed wait cannot be interrupted on Windows,
Ctrl-C included, and a press after the close has to reach its handler (`AfterTheClose`)."""

HELD_WRITE_S = 0.25
"""How long one write may take before the terminal is taken to be holding its writes rather than
slow to take them: half the run's heartbeat period (`RunConfig.heartbeat_period_s`). Until then a
line that finds `HELD_LINES` waiting waits for room, as a print on a terminal that takes its
writes always did, and is never dropped; it is the one wait a line the loop prints can make for
the terminal, or for the disk under `terminal.txt`, and it is shorter than the gap between two
beats."""

DROPPED = "log: {count} line(s) were not shown while the terminal took no writes; " + (
    "transcript.jsonl has every event"
)
"""Said in the place of the lines a terminal that fell behind was not given, once it takes a
write again."""

DROPPED_FOR_THE_DISK = (
    "log: {count} line(s) were not shown while the disk terminal.txt is on took no writes; "
    "transcript.jsonl has every event"
)
"""`DROPPED`'s line where it was the file's copy of a line that held up the ones behind it, and the
terminal took every write it was given."""


@dataclass
class _Queued:
    """One thing for the terminal: a print, or a step of the status line's, made in turn."""

    run: Callable[[], object]
    gap: int = 0
    """Lines dropped for want of room right after this one, said once it is written."""
    gap_on: Console | None = None
    """Where those lines were to be printed, which is where the count is said."""
    gap_held: bool = False
    """The terminal held a write while one of them was dropped, rather than the disk a copy."""


class TerminalWriter:
    """What Roboglot's consoles print while a command runs, written on a thread of its own, in
    the order it was printed.

    A run's loop shares its thread with the heartbeat, every verb's timeout and the stop the page
    or the key thread sets, and the live log wrote and flushed every line there, under Rich's
    lock. A terminal that held a write, a Windows console with a selection up or a terminal paused
    with Ctrl-S, froze all of that, and the robot was left to its own deadman. While `writing` is
    open the consoles hand this thread each print (`TeeConsole.print`), and the status line each
    start and stop, so nothing on the loop waits on the terminal. A terminal that takes its
    writes gets the same lines in the same order, and `terminal.txt` with them, since a print's
    copy for the capture is made in the same print: a line that finds `HELD_LINES` waiting
    waits for room while the terminal is taking writes. One that holds a write past
    `HELD_WRITE_S` falls behind by up to `HELD_LINES` of what the loop prints; past that the
    newest are dropped, and a line says how many once the terminal takes a write again. What is
    said to a person being asked and what a run's teardown says about the body (`kept`), and
    everything printed off the loop, the header and the verdict among it, is never dropped: there
    is only so much of it.

    A daemon thread: a terminal that never takes another write must not hold the process at its
    exit, which leaves without it (`terminal_stuck`)."""

    def __init__(
        self, *, held: int = HELD_LINES, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._cv = threading.Condition()
        self._queue: deque[_Queued] = deque()
        self._held = max(1, held)
        self._clock = clock
        self._busy = False
        self._since = 0.0
        """When the job under way began, on `clock`, while `_busy`: what a line the loop prints
        waits for room by, whatever the job writes to."""
        self._terminal_since: float | None = None
        """When the write to the terminal under way began: the job's start, and None while the job
        makes the file's copy (`off_the_terminal`). What says a terminal holds its writes."""
        self._closing = False
        self.dropped = 0
        """Lines dropped for want of room, in all."""
        self.failed = 0
        """Prints that raised on this thread, a write the stream refused among them, each counted
        once and said where the run says what its console could not show
        (`roboglot.cli._print_outcome`)."""
        self._raised: BaseException | None = None
        """The `SystemExit` Rich raises for a pipe that closed, kept for the end of `writing`."""
        self.given_up = False
        """The end of the command stopped waiting for this terminal (`writing`): what is queued
        behind the write it holds is never written."""
        self._thread = threading.Thread(target=self._pump, name="roboglot-terminal", daemon=True)
        self._thread.start()

    def on_its_thread(self) -> bool:
        return threading.current_thread() is self._thread

    def behind(self) -> bool:
        """Whether anything printed is still waiting for the terminal."""
        with self._cv:
            return self._busy or bool(self._queue)

    def put(
        self, run: Callable[[], object], *, droppable: bool = False, console: Console | None = None
    ) -> None:
        """`run` in turn, after everything put before it. A droppable one that finds the queue
        full waits for room while what is ahead of it is being written, and once one job has taken
        `HELD_WRITE_S`, the terminal holding its write or the disk its copy, is dropped, and
        counted in a line said after the newest one queued. Never raises what an earlier print
        raised: that is settled where it was made (`_make`)."""
        with self._cv:
            if droppable:
                while len(self._queue) >= self._held and (left := self._until_overdue()) > 0:
                    self._cv.wait(left)
            if droppable and len(self._queue) >= self._held:
                self.dropped += 1
                newest = self._queue[-1]
                newest.gap += 1
                newest.gap_on = console
                newest.gap_held = newest.gap_held or self._terminal_since is not None
            else:
                self._queue.append(_Queued(run))
                self._cv.notify()

    def holding(self) -> bool:
        """Whether the terminal is holding the write under way past `HELD_WRITE_S`, or there is no
        thread left to write: a terminal that is not taking writes, as against one that is slow,
        or a disk that is (`off_the_terminal`)."""
        with self._cv:
            if not self._thread.is_alive():
                return True
            since = self._terminal_since
            return self._busy and since is not None and self._clock() - since >= HELD_WRITE_S

    def take_raised(self) -> BaseException | None:
        """What a print raised that has to end the command, `SystemExit` for a pipe that closed,
        handed over once, for the end of `writing` to raise."""
        with self._cv:
            raised, self._raised = self._raised, None
            return raised

    @contextlib.contextmanager
    def off_the_terminal(self) -> Iterator[None]:
        """What a job does that is no write to the terminal, its copy into `terminal.txt`: not
        timed as one, so a slow disk under the run folder is never taken for a terminal holding
        its writes (`holding`). The clock starts again for what the job writes after."""
        with self._cv:
            self._terminal_since = None
        try:
            yield
        finally:
            with self._cv:
                self._terminal_since = self._clock()

    def _until_overdue(self) -> float:
        """How long a line the loop prints may still wait for the job under way, under the lock:
        `HELD_WRITE_S` from its start, whatever it writes to, and nothing where there is no thread
        left to write at all."""
        if not self._thread.is_alive():
            return 0.0
        if not self._busy:
            return HELD_WRITE_S
        return max(0.0, self._since + HELD_WRITE_S - self._clock())

    def drain(self, timeout_s: float) -> bool:
        """Wait for everything put so far to be written, for `timeout_s` at most: True if it was.
        Looked at every `WAIT_LOOK_S`, so a Ctrl-C reaches its handler meanwhile."""
        done = threading.Event()
        self.put(done.set)
        deadline = time.monotonic() + timeout_s
        while not done.wait(max(0.0, min(WAIT_LOOK_S, deadline - time.monotonic()))):
            if time.monotonic() >= deadline:
                return False
        return True

    def close(self) -> None:
        """Let the thread end once the queue is empty."""
        with self._cv:
            self._closing = True
            self._cv.notify_all()

    def _pump(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._closing:
                    self._cv.wait()
                if not self._queue:
                    return
                job = self._queue.popleft()
                self._busy = True
                self._since = self._terminal_since = self._clock()
                gap, gap_on = job.gap, job.gap_on
                words = DROPPED if job.gap_held else DROPPED_FOR_THE_DISK
                self._cv.notify_all()  # a line waiting for room has some
            self._make(job.run)
            if gap:
                said = Text(words.format(count=gap), style=STYLES["warn"])
                on = gap_on if gap_on is not None else err_console
                self._make(functools.partial(on.print, said, soft_wrap=True))
            with self._cv:
                self._busy = False
                self._cv.notify_all()

    def _make(self, run: Callable[[], object]) -> None:
        """`run`, and a print that failed counted once, as a line that could not be shown, as the
        run's event log counted one that raised in its observer. A `SystemExit` is what Rich raises
        for a pipe that closed, which ends the command: kept for the end of `writing`, and never
        raised into anybody else's print, the key thread's among them."""
        try:
            run()
        except Exception:
            with self._cv:
                self.failed += 1
        except BaseException as e:
            with self._cv:
                self.failed += 1
                self._raised = self._raised or e


_writer: TerminalWriter | None = None
"""The command's writer while its `writing` is open, and after it for a terminal that never took
what was printed for it (`terminal_stuck`)."""

_KEPT: contextvars.ContextVar[bool] = contextvars.ContextVar("roboglot_ui_kept", default=False)


def _routed() -> TerminalWriter | None:
    """The writer a print made here goes through, or None for one made here and now."""
    writer = _writer
    if writer is None or writer.on_its_thread():
        return None
    return writer


def _frame_only(objects: tuple[Any, ...]) -> bool:
    """A live region's frame, which Rich's own thread prints as bare `Control`s."""
    return bool(objects) and all(isinstance(o, Control) for o in objects)


def _droppable() -> bool:
    """Whether a print may be dropped for a terminal that has fallen behind: one a run's loop
    makes, outside what is kept (`kept`). There is no end to what a loop prints, and
    there is to what comes before it and after it."""
    if _KEPT.get():
        return False
    running = sys.modules.get("asyncio")
    return running is not None and running._get_running_loop() is not None


def _in_turn(act: Callable[[], object]) -> None:
    """`act` here and now, or after everything printed before it while a writer is on."""
    writer = _routed()
    if writer is None:
        act()
    else:
        writer.put(act)


def after_the_rest(act: Callable[[], object]) -> None:
    """`act` once everything printed before it has been written: in turn on the writer's thread
    while a command's is on, and here and now otherwise. For a line that says what became of the
    lines before it, as the count of those that could not be shown does."""
    _in_turn(act)


def on_stderr(text: str) -> None:
    """`text` written to `sys.stderr` and flushed, for a line Roboglot writes there itself rather
    than through a console, and a stream that refuses it raised here, as it always was. While a
    command's writer is on, the write is that thread's, in turn and kept, and waited for as long
    as a line the loop prints may wait for room, `HELD_WRITE_S`: a terminal that holds a write
    holds the caller no longer, and a refusal that comes after is counted with the console's lines
    that could not be shown, since there is nobody left to hand it to (`TerminalWriter.failed`)."""

    def write() -> None:
        sys.stderr.write(text)
        sys.stderr.flush()

    writer = _routed()
    if writer is None:
        write()
        return
    lock = threading.Lock()
    waiting = [True]
    refused: list[Exception] = []
    tried = threading.Event()

    def made_in_turn() -> None:
        try:
            write()
        except Exception as e:
            with lock:
                if waiting[0]:
                    refused.append(e)
                    return
            raise
        finally:
            tried.set()

    writer.put(made_in_turn)
    tried.wait(HELD_WRITE_S)
    with lock:
        waiting[0] = False
    if refused:
        raise refused[0]


GAVE_UP = (
    "(the terminal log stops here: the terminal held a write past the {seconds:g} s the end of "
    "the command waits for it, and what came after was never written)"
)
"""What `terminal.txt` says where it stops, when the end of a command gives up on a terminal that
holds a write: its copy of each line is made after the terminal's, so it stops there too, and a
file that stops without a word reads as a run that stopped there."""

PRESSED_OUT = (
    "(the terminal log stops here: a press ended the process while what came after was still "
    "waiting to be written)"
)
"""`GAVE_UP`'s line for the other way out of a terminal that holds a write: the press that ends a
process outstaying its close (`roboglot.safety.AfterTheClose`), from inside the end's wait."""

LAST_WORD_S = 2.0
"""How long that press's way out waits for `terminal.txt`'s last lines and its flush
(`last_word`): the writer's thread can be inside a copy into the file, on a disk that holds its
writes too, and a press that ends a process must not wait on that either."""


def last_word() -> None:
    """What a press that ends the process by `os._exit` owes `terminal.txt` while a command's
    writer still had something to write, which a normal exit gives it: what the command ended on,
    a crash above all (`TerminalCapture.owed`), and where the file stops (`PRESSED_OUT`), on disk.
    On a thread of its own, waited for `LAST_WORD_S` at most. With nothing left to write the file
    is whole, each print having been flushed as it was made."""
    capture = _capture
    if capture is None or not terminal_behind():
        return
    lines = [line for line in (capture.owed, PRESSED_OUT) if line is not None]

    def finish() -> None:
        with contextlib.suppress(Exception):
            capture.note(*lines)
            capture.close()

    leaving = threading.Thread(target=finish, name="roboglot-terminal-file", daemon=True)
    leaving.start()
    leaving.join(LAST_WORD_S)


def _python_s_own_lines_in_turn() -> Callable[[], None]:
    """While a command's writer is on, what Python itself writes to stderr goes through it too: a
    warning (`warnings.showwarning`) and a record no handler took (`logging.lastResort`), each the
    way it always was written, on the writer's thread rather than raw on the loop's. Returns what
    puts both back."""
    import logging
    import warnings

    shown = warnings.showwarning
    last = logging.lastResort

    def show(*args: Any, **kwargs: Any) -> None:
        writer = _routed()
        if writer is None:
            shown(*args, **kwargs)
        else:
            writer.put(functools.partial(shown, *args, **kwargs), droppable=_droppable())

    class _LastResortInTurn(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if last is None:
                return
            writer = _routed()
            if writer is None:
                last.handle(record)
            else:
                writer.put(functools.partial(last.handle, record), droppable=_droppable())

    warnings.showwarning = show
    standing_in = _LastResortInTurn(last.level if last is not None else logging.WARNING)
    logging.lastResort = standing_in

    def put_back() -> None:
        if warnings.showwarning is show:
            warnings.showwarning = shown
        if logging.lastResort is standing_in:
            logging.lastResort = last

    return put_back


@contextlib.contextmanager
def writing() -> Iterator[None]:
    """What the consoles print from here on is written by a thread of its own (`TerminalWriter`).

    On the way out this waits for all of it to be written, and lets the thread go. It waits
    `END_WRITES_S`, one bound for the whole end, which a Ctrl-C in the middle does not start
    again, and past it for as long as the terminal goes on taking writes, however slowly; it gives
    up once the terminal holds one past `HELD_WRITE_S`, and `terminal.txt` then says where it
    stops (`GAVE_UP`). A terminal given up on keeps the writer, so nothing printed after can hold
    the process either, and `terminal_stuck` says so to the end of `roboglot.cli.main`. What a
    print raised that ends the command is raised here, once the rest is written. An interrupt
    during the wait is raised once it is over, where the command itself raised nothing: what the
    command raised, a crash above all, stays what it ended on. Inside another, it is that one."""
    global _writer
    if _writer is not None:
        yield
        return
    writer = _writer = TerminalWriter()
    put_back = _python_s_own_lines_in_turn()
    command_raised = False
    try:
        yield
    except BaseException:
        command_raised = True
        raise
    finally:
        raised: BaseException | None = None
        drained = False
        deadline = time.monotonic() + END_WRITES_S
        while True:
            try:
                left = deadline - time.monotonic()
                drained = writer.drain(left if left > 0 else HELD_WRITE_S)
                if drained or (time.monotonic() >= deadline and writer.holding()):
                    break
            except BaseException as e:
                raised = raised or e
                if time.monotonic() >= deadline and writer.holding():
                    break
        if drained:
            _writer = None
            writer.close()
            put_back()
        else:
            writer.given_up = True
            capture = _capture
            if capture is not None:
                capture.note(GAVE_UP.format(seconds=END_WRITES_S))
        ended = writer.take_raised()
        if raised is None or command_raised:
            raised = ended
        if raised is not None:
            raise raised


@contextlib.contextmanager
def kept() -> Iterator[None]:
    """What is printed in here is never dropped for a terminal that has fallen behind: what is
    said to a person being asked, and the kill switch's word that it heard them, as what a run's
    teardown says is (`keep_what_follows`). A context variable, so a question one task waits on
    keeps no other task's lines."""
    token = _KEPT.set(True)
    try:
        yield
    finally:
        _KEPT.reset(token)


def caught_up(*, poll_s: float, until: Callable[[], bool] | None = None) -> bool:
    """Wait for everything printed so far to reach the terminal before something that is not
    printed, a question's prompt, is written: True once it has, at once where nothing waits for
    it, and False if `until()` came true first. It looks every `poll_s`, so a wait on the loop's
    thread still hears a Ctrl-C on Windows."""
    writer = _routed()
    if writer is None:
        return True
    done = threading.Event()
    writer.put(done.set)
    while not done.wait(poll_s):
        if until is not None and until():
            return False
    return True


async def in_turn(act: Callable[[], object] | None = None) -> None:
    """`act`, a write to the terminal Rich does not make, after everything printed before it, and
    back once it has been made: on the writer's thread while one is on, so the loop never waits
    on the terminal for it, and here and now otherwise. A write the stream refuses is raised
    here either way: nobody saw the prompt, and an answer waited for would be to another. With no
    `act`, back once everything printed so far has reached the terminal."""
    writer = _routed()
    if writer is None:
        if act is not None:
            act()
        return
    import asyncio

    loop = asyncio.get_running_loop()
    done: asyncio.Future[None] = loop.create_future()
    refused: list[Exception] = []

    def settle() -> None:
        if done.done():
            return
        if refused:
            done.set_exception(refused[0])
        else:
            done.set_result(None)

    def then() -> None:
        with contextlib.suppress(RuntimeError):  # the loop has closed since
            loop.call_soon_threadsafe(settle)

    taken_back = threading.Event()

    def unless_taken_back() -> None:
        # a question taken back while its prompt waited in turn puts no prompt: one written after
        # it was gone would be answered as the next question
        if not taken_back.is_set() and act is not None:
            try:
                act()
            except Exception as e:
                refused.append(e)

    if act is not None:
        writer.put(unless_taken_back)
    writer.put(then)
    try:
        await done
    except BaseException:
        taken_back.set()
        raise


class OnItsWay:
    """A line put on the terminal in turn that can be taken back until its write begins: a
    hand-off's question, whose wait can end while the terminal still holds what came before it.
    Written later it would read as still asked, and the Enter meant for it would answer the next.
    Here and now where no writer is on."""

    def __init__(self, act: Callable[[], object]) -> None:
        self._act = act
        self._lock = threading.Lock()
        self._over = False
        self._began = False
        self.held = False
        """The terminal held its own write past `HELD_WRITE_S`, said once it has been made."""
        self.refused: Exception | None = None
        """What its own write raised on a writer's thread: the stream refused it, and nobody saw
        it. With no writer on it is raised here and now."""
        after_the_rest(self._write)

    def _write(self) -> None:
        with self._lock:
            if self._over:
                return
            self._began = True
        began = time.monotonic()
        try:
            self._act()
        except Exception as e:
            self.refused = e
            raise
        finally:
            self.held = time.monotonic() - began >= HELD_WRITE_S

    def take_back(self) -> bool:
        """Whether it was taken back, and is never written: not where its write had begun."""
        with self._lock:
            self._over = True
            return not self._began


def writer_on() -> bool:
    """Whether what is printed here goes through a command's writer (`writing`)."""
    return _routed() is not None


def terminal_behind() -> bool:
    """Whether a command's writer still has something to write: a write to the terminal from
    elsewhere would wait behind it, or on it."""
    writer = _writer
    return writer is not None and writer.behind()


def terminal_stuck() -> bool:
    """Whether the end of a command gave up on a terminal that still holds what was printed for
    it (`writing`). A process that flushed its streams on the way out would then wait on that
    terminal for ever, so it leaves without them."""
    writer = _writer
    return writer is not None and writer.given_up and writer.behind()


def keep_what_follows() -> contextvars.Token[bool]:
    """From here on in this context, what is printed is kept (`kept`), until `keep_no_more` is
    given the token: for a stretch too long for a `with`, a run's teardown, where what is said
    about the body is said to whoever holds it."""
    return _KEPT.set(True)


def keep_no_more(token: contextvars.Token[bool]) -> None:
    """The end of what `keep_what_follows` began."""
    _KEPT.reset(token)


def prints_failed() -> int:
    """The prints that raised on the writer's thread so far (`TerminalWriter.failed`)."""
    writer = _writer
    return writer.failed if writer is not None else 0


# ── renderables ─────────────────────────────────────────────────────────────────────────

BOX = box.ROUNDED
"""One box everywhere. `│` stays the column separator, which is how the adapter tests read
rows back out, and Rich swaps the whole box for an ASCII one where that cannot be drawn."""


class Deferred:
    """A renderable that waits until it knows which console is drawing it.

    Every panel here has a glyph in it somewhere, and which half of the glyph table is right
    depends on the stream. Deciding that when the object is *built* reads the wrong console
    the moment anything is rendered anywhere but `ui.console`: a buffer a test made, a
    replay on stdout, a cp1252 pipe. Deciding it at render time cannot be got wrong."""

    def __init__(self, build: Callable[[Glyphs], RenderableType]) -> None:
        self._build = build

    def __rich_console__(self, target: Console, options: Any) -> Iterator[RenderableType]:
        yield self._build(glyphs_for(target))

    def __rich_measure__(self, target: Console, options: Any) -> Measurement:
        """How wide this wants to be, which is whatever it turns out to be.

        Without this Rich has to assume the worst and gives the cell the whole terminal, so
        one deferred cell stretched its entire table to the window's width."""
        return Measurement.get(target, options, self._build(glyphs_for(target)))


def _deferred(build: Callable[[Glyphs], RenderableType], glyphs: Glyphs | None) -> RenderableType:
    return build(glyphs) if glyphs is not None else Deferred(build)


ACTS = re.compile(
    "(?!\t)["  # each of these, and never the tab
    "\x00-\x1f"  # C0
    "\x7f-\x9f"  # DEL and C1
    "\\u2028\\u2029"  # the line and paragraph separators
    "\\u202a-\\u202e"  # the bidirectional embeddings and overrides
    "\\u2066-\\u2069"  # the bidirectional isolates
    "\\ud800-\\udfff"  # a lone surrogate, half of a character
    "\\u115f\\u1160\\u3164\\uffa0"  # the Hangul fillers, blank, of a width terminals disagree on
    "]"
)
"""The one table of what is written out as its escape wherever Roboglot shows text it did not
write, read by `printable` and by the consoles' filter (`TeeConsole._write_buffer`) alike:

- a control character: C0 but the tab, DEL, and C1, the escape and the one-character CSI among
  them. The newline is one: `printable` keeps a stranger's text on the line Roboglot gives it,
  and what keeps its line breaks (`printable_lines`, the filter) splits on them first. The tab
  is drawn as the spaces Rich expands it to, as it always was: it can neither go back nor start
  a line.
- the line and paragraph separators, which a terminal may take for a line of their own.
- the explicit bidirectional embeddings, overrides and isolates, which reorder the text around
  them, so that what a line seems to say is not what it holds.
- a lone surrogate, which no stream can encode: a strict UTF-8 one, which stdout is on a pipe,
  refuses it, and the print that held it ends with `UnicodeEncodeError`. A JSON string an LLM or
  a server sends can carry one (`"\\ud800"` decodes to it), and so can a note kept as JSON.
- the four Hangul fillers (U+115F, U+1160, U+3164, U+FFA0), which draw nothing and which a
  terminal and Rich count differently: the Windows console gives U+3164 two cells and U+FFA0
  one, where Rich gives each none, so a reply padded with them is wider on the screen than the
  fold Roboglot made for it (`Hanging`), and the console folds it again, at its first column.
  They are the only letters among Unicode's default-ignorable characters, and Korean is written
  without them: its syllables, and the jamo it is spelled with, are drawn as given.

Everything else is drawn as given. That includes the format characters that cannot move the
cursor, change what the terminal does or reorder what is shown: the zero-width joiner and
non-joiner Persian, Hindi and every emoji sequence need, the tags a flag is made of, the soft
hyphen, and the left-to-right, right-to-left and Arabic letter marks."""


def printable(text: str) -> str:
    """`text` with every character in `ACTS` written out as its escape.

    For text a stranger wrote, a robot passport's or a LAN record's, an LLM's. Rich strips only a
    few control codes, so an escape sequence in a robot's name could move the cursor and redraw a
    line of the panel around it, and a bidi override could reorder one. Everything else, accents,
    scripts and emoji included, is left exactly as it is."""
    if not ACTS.search(text):
        return text
    return ACTS.sub(lambda found: found.group().encode("unicode_escape").decode(), text)


def printable_lines(text: str, *, indent: str = "") -> str:
    """`printable` on each line of `text`, its line breaks kept: for what a terminal prints on
    lines of its own, where a line break is the text's own and every other character in `ACTS`
    is written out.

    `indent` goes in front of every line after the first. A text on one line is returned as it
    is. Where a stranger's text is set where a line of Roboglot's own would begin, an error or a
    verdict's reason, `Hanging` indents the lines its width folds it into as well."""
    if not ACTS.search(text):
        return text
    return f"\n{indent}".join(printable(line) for line in text.split("\n"))


CONTINUED = "  "
"""What goes in front of each line after the first of an outside text set inside a panel, a
verdict's reason: an indent the text cannot take away (`Hanging`)."""

_BLANK_SYMBOLS = (
    "\\u115f\\u1160\\u3164\\uffa0"  # the Hangul fillers, should one reach here unwritten
    "\\u2800"  # the braille pattern blank
    "\\U00013441\\U00013442"  # the Egyptian hieroglyph full and half blanks
    "\\U0001d159"  # the musical null notehead
)
"""The letters and symbols that draw as a blank and are no whitespace: found by reading every
character whose name says it is blank, a filler or a space, and by the default-ignorable letters."""

_UNSEEN = (
    "\\u00ad\\u034f\\u061c\\u180e\\u200b-\\u200f\\u2060-\\u2064\\ufe00-\\ufe0f\\ufeff"
    "\\U000e0000-\\U000e007f"
)
"""What draws nothing and takes no cell, or none of its own: the soft hyphen, the joiners and the
marks, the zero-width spaces, the invisible operators, the variation selectors and the tags. Inside
a run of blanks each does nothing a reader needs, and a pad that set one between every two spaces
was no run of whitespace."""

_BLANK_RUN = re.compile(f"(?:[^\\S\\n]|[{_BLANK_SYMBOLS}{_UNSEEN}])+")
_DRAWS_BLANK = re.compile(f"[^\\S\\n]|[{_BLANK_SYMBOLS}]")
_DIRECTION_MARKS = re.compile("[\\u061c\\u200e\\u200f]")


def one_space(text: str) -> str:
    """`text` with each run of what draws as a blank between two words on a line drawn as one
    space: whitespace, a braille blank, a Hangul filler and the other blank symbols, and what draws
    nothing among them, a tab or a no-break space alone included. For a line of outside text:
    padded with blanks, a reply could put words of its choosing wherever it liked along a row,
    under a column of Roboglot's own. A direction mark in the run is kept after the space, since
    it can change the order a right-to-left line is shown in. A line's breaks, the blanks that
    begin or end it, and what draws nothing between two letters (a joiner in a word) are left as
    they are."""

    def one(found: re.Match[str]) -> str:
        run, start, end = found.group(), found.start(), found.end()
        inside = start > 0 and end < len(text) and "\n" not in (text[start - 1], text[end])
        if not inside or not _DRAWS_BLANK.search(run):
            return run
        return " " + "".join(_DIRECTION_MARKS.findall(run))

    return _BLANK_RUN.sub(one, text)


def _written_out(line: Text) -> Text:
    """`line`, one line of a `Hanging`, with each character in `ACTS` written out, its styles kept:
    the screen writes them out as it draws them (`TeeConsole._write_buffer`), which is after the
    fold, so a row holding an escape, or a Hangul filler, was wider on the screen than the room the
    fold had left it, and the terminal folded it again at its first column. Folded as it is
    shown, it fits. A line with none of them is handed back as it is."""
    plain = line.plain
    if not ACTS.search(plain):
        return line
    pieces: list[str] = []
    moved = [0] * (len(plain) + 1)  # where each character of `line` begins in what is shown
    at_shown = 0
    for at, character in enumerate(plain):
        moved[at] = at_shown
        pieces.append(printable(character))
        at_shown += len(pieces[-1])
    moved[len(plain)] = at_shown
    shown = line.blank_copy("".join(pieces))
    for span in line.spans:  # each span once, where its characters went
        shown.stylize(span.style, moved[span.start], moved[span.end])
    return shown


_WIDE_STAND_IN = chr(0x4E00)  # two cells in Rich and in every terminal
_EMOJI_SELECTOR = chr(0xFE0F)  # VARIATION SELECTOR-16


@lru_cache(maxsize=4096)
def _counted_as(character: str) -> str:
    """`character`, or a stand-in for it as wide as a terminal may draw it, where Rich counts it as
    fewer cells: never fewer than its East Asian Width gives a character that is no mark and no
    format character, and one for the variation selector that asks for emoji.

    Rich counts a spacing mark (`Mc`, the vowel signs of Hindi, Bengali, Tamil and the rest), the
    Hangul vowel and final jamo, the emoji skin tones and that selector as no cells, and the
    Windows console gives each one cell after a letter (measured in a real console, its own cursor
    read back, round seven). A line of them is short to Rich and long to the console, which folds
    it again at its first column. Each is drawn as given; only the count the fold goes by is
    raised, so a line holding one folds early, never late. Found by reading Rich's count of every
    character against the East Asian Width and the general category, and by measuring a sample
    of every kind of character in a real console, which added the selector and nothing else."""
    rich = cell_len(character)
    category = unicodedata.category(character)
    if character == _EMOJI_SELECTOR:
        most = 1
    elif category in ("Mn", "Me", "Cf"):
        most = 0
    else:
        most = 2 if unicodedata.east_asian_width(character) in ("W", "F") else 1
    if most <= rich:
        return character
    return "x" if most == 1 else _WIDE_STAND_IN


def _counted(plain: str) -> str | None:
    """`plain` with every character Rich counts as fewer cells than a terminal may draw stood in
    for (`_counted_as`), one for one, so its offsets are the line's own; None where there is none,
    which is every line of ASCII."""
    if plain.isascii():
        return None
    counted = "".join(map(_counted_as, plain))
    return None if counted == plain else counted


def _is_hangul(character: str) -> bool:
    """A Hangul jamo or syllable, which a vowel or final jamo after it joins."""
    point = ord(character)
    return 0x1100 <= point <= 0x11FF or 0xA960 <= point <= 0xA97F or 0xAC00 <= point <= 0xD7FF


def _continues(plain: str, at: int) -> bool:
    """Whether the character at `at` belongs to the cluster before it, so a row may not begin
    there: a mark (`Mn`, `Mc`, `Me`, the variation selectors among them), a zero-width joiner or
    the character after one, a skin tone, a tag (the rest of a flag), and a Hangul vowel or final
    jamo after another jamo or a syllable."""
    if at == 0:
        return False
    character = plain[at]
    point = ord(character)
    if unicodedata.category(character) in ("Mn", "Mc", "Me"):
        return True
    if point == 0x200D or ord(plain[at - 1]) == 0x200D:
        return True
    if 0x1F3FB <= point <= 0x1F3FF or 0xE0020 <= point <= 0xE007F:
        return True
    hangul_follows = 0x1160 <= point <= 0x11FF or 0xD7B0 <= point <= 0xD7FF
    return hangul_follows and _is_hangul(plain[at - 1])


def _wrapped(line: Text, target: Console, width: int) -> list[Text]:
    """`line`, one line, folded at `width` as `Text.wrap` folds it, by a count of cells no terminal
    exceeds (`_counted`): Rich's own fold for a line it counts as a terminal does, and where it
    counts fewer, the same fold made on the stand-ins (`rich._wrap.divide_line`, which `Text.wrap`
    folds by, the same in every Rich the project allows) and cut from the line itself.

    A row never begins inside a character cluster (`_continues`). Myanmar and Khmer are written
    without spaces, so their lines are folded inside a word, and counted as a terminal counts them
    the fold could fall between a letter and its spacing vowel sign: the row above read another
    syllable, and the sign began the next row alone. The fold goes back to the cluster's first
    character, and a cluster wider than the row is kept whole. Each row is folded from where the
    last one ended, so a fold moved back never leaves a row wider than `width`."""
    counted = _counted(line.plain)
    if counted is None:
        return list(line.wrap(target, width, overflow="fold"))
    from rich._wrap import divide_line

    plain, cuts, start = line.plain, [], 0
    while True:
        breaks = divide_line(counted[start:], width, fold=True)
        if not breaks:
            break
        cut = start + breaks[0]
        while cut > start and _continues(plain, cut):
            cut -= 1
        if cut == start:  # one cluster wider than the row: whole, and the row ends after it
            cut = start + breaks[0]
            while cut < len(plain) and _continues(plain, cut):
                cut += 1
            if cut == len(plain):
                break
        cuts.append(cut)
        start = cut
    rows = list(line.divide(cuts))
    for row in rows:
        row.rstrip_end(width)
    return rows


def _fold(text: Text, target: Console, width: int, indent: Text) -> list[Text]:
    """The rows `Hanging` draws `text` as, `width` wide: its first line folded at the full width,
    and every row after that, of the first line or of the lines its breaks make, behind `indent`.

    A tab is spaces before the fold, as many as the console draws it as. Rich expands a tab while
    it folds, so the first row is longer than the text it came from, and the rest of that line,
    taken off by the row's length, began in the wrong place: words were lost. A line is folded as
    it is shown, its escapes written out (`_written_out`), and by a count of cells no terminal
    exceeds (`_wrapped`)."""
    narrow = max(1, width - indent.cell_len)
    tab_size = (text.tab_size if text.tab_size is not None else target.tab_size) or 8
    rows: list[Text] = []
    for n, part in enumerate(text.split("\n", allow_blank=True)):
        part.expand_tabs(tab_size)  # `split` hands back copies, so the text itself is not changed
        part = _written_out(part)
        rest = part
        if n == 0:
            first = _wrapped(part, target, width)
            if len(first) <= 1:
                rows.extend(first or [Text()])
                continue
            rows.append(first[0])
            rest = part[len(first[0].plain) :]
            rest = rest[len(rest.plain) - len(rest.plain.lstrip(" ")) :]
        rows.extend(indent + row for row in _wrapped(rest, target, narrow) or [Text()])
    return rows


class Hanging:
    """`text` with every line after its first indented by `indent`, the lines its own breaks
    make and the lines the width folds it into alike: an outside text printed where a line of
    Roboglot's own begins, an error or a verdict's reason, cannot begin one of its lines there,
    whether by a line break or by its length. The first line is wrapped as it always was, at the
    full width, so a text on one short line is drawn byte for byte as before.

    `indent` may be a `Text`, for an indent that wears a style: a team member's name in front of
    every row of its step lines."""

    def __init__(self, text: Text, indent: str | Text) -> None:
        self.text = text
        self.indent = Text(indent) if isinstance(indent, str) else indent

    def __rich_measure__(self, target: Console, options: Any) -> Measurement:
        """As wide as the text is shown and folded (`_fold`), its indented lines measured with
        their indent."""
        shown = printable_lines(self.text.plain)
        counted = _counted(shown) or shown
        measured = Measurement.get(target, options, Text(counted))
        first, *rest = counted.split("\n")
        pad = self.indent.cell_len
        widest = max([cell_len(first)] + [cell_len(line) + pad for line in rest])
        least = min(measured.minimum + pad, widest)
        return Measurement(least, widest).clamp(max_width=options.max_width)

    def __rich_console__(self, target: Console, options: Any) -> Iterator[RenderableType]:
        drawn = Text("\n").join(_fold(self.text, target, options.max_width, self.indent))
        drawn.no_wrap = True
        yield drawn


def hang(text: str, target: Console, *, indent: str = CONTINUED) -> str:
    """`text` folded at `target`'s width as `Hanging` folds it, its rows joined by line breaks:
    for a question written to the terminal raw, which Rich never draws. A text on one row comes
    back as it is."""
    return "\n".join(row.plain for row in _fold(Text(text), target, target.width, Text(indent)))


_DROPPED = re.compile(f"(?!\n){ACTS.pattern}")
"""`ACTS` but the line break: what the saved terminal leaves out (`_printable`)."""


def _shown(text: str) -> str:
    """One segment of text as the screen is handed it (`TeeConsole._write_buffer`): every
    character in `ACTS` written out, but for the line breaks Rich itself splits lines on."""
    if not ACTS.search(text) or text == "\n":
        return text
    return "\n".join(printable(part) for part in text.split("\n"))


def _renderable(value: Any) -> RenderableType:
    """A cell: anything Rich already knows how to draw, or a string that must not be read as
    markup because a manifest wrote it, nor acted on by the terminal because a robot, a board or
    a server may have (`printable_lines`)."""
    if isinstance(value, str):
        return Text(printable_lines(value))
    if hasattr(value, "__rich__") or hasattr(value, "__rich_console__"):
        return value  # type: ignore[no-any-return]
    return Text(str(value))


def table(title: str | None = None, **kwargs: Any) -> Table:
    """A table in the house style: a left-aligned bold title over a rounded box."""
    return Table(
        title=Text(title, style=STYLES["key"]) if title else None,
        title_justify="left",
        box=BOX,
        header_style=STYLES["key"],
        **kwargs,
    )


def kv_grid(rows: Iterable[tuple[str, Any]], *, key_style: str | None = None) -> Table:
    """Aligned `key   value` lines with no box: the body of a panel, or a section with two
    columns that does not need ruling off.

    `key_style=""` means the keys carry their own styling and must not be dimmed; None means
    the default. `or` would have collapsed the two, which dimmed a check list's ticks."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=STYLES["muted"] if key_style is None else key_style, no_wrap=True)
    grid.add_column(overflow="fold")
    for key, value in rows:
        grid.add_row(Text(key), _renderable(value))
    return grid


def joined(parts: Sequence[str], glyphs: Glyphs, *, style: str | None = None) -> Text:
    """`steps 7 · LLM calls 8 · tokens 6338+128`, with a separator the stream can carry."""
    out = Text(style=style or STYLES["muted"])
    for i, part in enumerate(parts):
        if i:
            out.append(f" {glyphs.dot} ")
        out.append(part)
    return out


def path_text(path: Path | str) -> Text:
    """A path, clickable where the terminal allows it and plain everywhere else."""
    text = Text(str(path), overflow="fold")
    with contextlib.suppress(Exception):
        text.stylize(f"link {Path(path).resolve().as_uri()}")
    return text


def run_header(
    title: str,
    rows: Sequence[tuple[str, Any]],
    *,
    hint: str = "",
    glyphs: Glyphs | None = None,
) -> RenderableType:
    """What is about to happen, in the one place a person looks before looking away.

    Before the log rather than inside it: with `--no-log` this is the only thing between
    the command and the verdict, and on a run that never connects it is the only record of
    what was tried."""

    def build(g: Glyphs) -> RenderableType:
        head = Text()
        if g.bubble:
            head.append(f"{g.bubble} ")
        head.append(title, style=STYLES["key"])
        return Panel(
            kv_grid(rows),
            title=head,
            title_align="left",
            subtitle=Text(hint, style=STYLES["muted"]) if hint else None,
            subtitle_align="left",
            border_style=STYLES["muted"],
            box=BOX,
            padding=(0, 1),
        )

    return _deferred(build, glyphs)


_OUTCOME = {
    "success": ("ok", "ok"),
    "budget": ("warn", "warn"),
    # infeasible is not a failure: nothing was tried, the pilot said the body could not
    "infeasible": ("warn", "warn"),
}
"""outcome -> (style key, glyph mark). Anything else is a failure and looks like one."""


def verdict(
    outcome: str,
    reason: str,
    *,
    counters: Sequence[str] = (),
    run_dir: Path | str | None = None,
    glyphs: Glyphs | None = None,
) -> RenderableType:
    """How it ended: the word, why, what it cost, and where the evidence is.

    `roboglot log` prints this from the transcript too, so a replay ends exactly the way the
    run did rather than in a second dialect somebody has to keep in step."""
    style_key, mark = _OUTCOME.get(outcome, ("fail", "fail"))
    style = STYLES[style_key]

    def build(g: Glyphs) -> RenderableType:
        head = Text()
        head.append(f"{g.mark(mark)} ", style=style)
        head.append(outcome.upper(), style=style)
        body = Table.grid()
        body.add_column(overflow="fold")
        if reason:
            # the pilot's or a robot's own words as often as Roboglot's, its lines after the
            # first, by a break or by its length, indented so none can pass for the counters'
            # row or one of its own, and a run of spaces in a line drawn as one
            body.add_row(Hanging(Text(one_space(printable_lines(reason))), CONTINUED))
        if counters:
            body.add_row(joined(counters, g))
        where = [("run dir", path_text(run_dir))] if run_dir else []
        if where:
            body.add_row(kv_grid(where))
        return Panel(
            body, title=head, title_align="left", border_style=style, box=BOX, padding=(0, 1)
        )

    return _deferred(build, glyphs)


def fail_line(
    message: str, *, hint: str | None = None, glyphs: Glyphs | None = None
) -> RenderableType:
    """`error:` and what went wrong, with one dim line saying where to look next.

    The message routinely names an extra (`roboglot[anthropic]`), which is why it is appended
    to a `Text` rather than formatted into markup that would eat the brackets. It can carry a
    server's whole error body, so it goes through `printable_lines` as well, and a run of spaces
    in one of its lines is drawn as one (`one_space`)."""

    def build(g: Glyphs) -> RenderableType:
        out = Text()
        said = f"{g.fail} error: "
        out.append(said, style=STYLES["fail"])
        out.append(one_space(printable_lines(message)))
        # a line after the first, by a break or by its length, starts under the first, never at
        # the first column, where a server's text could otherwise print a line that reads as
        # one of Roboglot's own
        shown = Hanging(out, " " * len(said))
        if not hint:
            return shown
        return Group(shown, Text(f"  {hint}", style=STYLES["muted"]))

    return _deferred(build, glyphs)


def plain(text: str, *, style: str | None = None) -> RenderableType:
    """Prose this project wrote, spelled for whichever console draws it.

    Upstream notes carry a section sign and an em dash and Roboglot's own status strings carry
    emoji, and on a Windows codepage every one of them arrives as a question mark."""
    return _deferred(lambda g: Text(degrade(text, g), style=style or ""), None)


def status_text(word: str, glyphs: Glyphs) -> Text:
    """A registry status string (`built-in ...` behind an emoji), spelled for this stream.

    `glyphs` is positional and required on purpose: this is called from inside a render, and
    a default would quietly read whichever console happened to be the module's."""
    return Text(degrade(word, glyphs))


ADAPTERS_TITLE = "adapters (--robot <adapter>:<backend>)"


def adapters_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    title: str | None = ADAPTERS_TITLE,
    glyphs: Glyphs | None = None,
) -> RenderableType:
    """The adapter roster. `list-adapters` and `doctor` each had a copy of this, and the two
    had already drifted apart in their columns. `title=None` for a caller that has already
    said what this is."""
    return _deferred(lambda g: _adapters_table(rows, g, title), glyphs)


def _adapters_table(rows: Sequence[Mapping[str, Any]], g: Glyphs, title: str | None) -> Table:
    out = table(title)
    out.add_column("adapter", style=STYLES["key"], no_wrap=True)
    # folded and never cut: a backend is a word somebody types back, and a body's name is long
    out.add_column("backends", overflow="fold")
    # ADR-0076: the cell is the tier of every backend, rendered from the catalogue's records
    out.add_column("tier", overflow="fold")
    out.add_column("extra")
    for row in rows:
        extra = Text(str(row["extra"] or "built-in"))
        if row["extra"]:
            extra.append(*_install_state(row))
        if row.get("left_out"):
            # another distribution's claim to the name, left out (`factory.left_out_line`), and
            # a third party's words, so through `printable`
            extra.append(f"\n{printable(str(row['left_out']))}", STYLES["warn"])
        out.add_row(
            Text(str(row["name"])),
            Text(f" {g.dot} ".join(row["backends"])),
            status_text(_tier_cell(row), g),
            extra,
        )
    return out


def _tier_cell(row: Mapping[str, Any]) -> str:
    """The tiers of a row's backends, one tier to a line, or its status line where it declares
    no tiers: a third party's adapter that says only `STATUS`."""
    from roboglot.adapters.catalogue import Tier, tier_groups

    tiers = row.get("tiers")
    if not tiers:
        return str(row["status"])
    try:
        read = {backend: Tier.from_dict(tier) for backend, tier in tiers.items()}
        return "\n".join(tier_groups(tuple(row["backends"]), read))
    except (KeyError, ValueError, AttributeError):
        return str(row["status"])


def _install_state(row: Mapping[str, Any]) -> tuple[str, str]:
    """Three states, not two, since every adapter became its own package.

    An adapter can be absent, or present with the library its hardware backend needs still
    missing, and those are different things to do about it. Collapsing the second into
    `not installed` told somebody whose `lerobot:mock` was running fine that their adapter
    was gone, and sent them to reinstall a package they already had."""
    if not row.get("adapter_installed", row["installed"]):
        return " not installed", STYLES["muted"]
    if row.get("sdk") is False:
        return " installed, no SDK", STYLES["warn"]
    return " installed", STYLES["ok"]


# ── waiting ─────────────────────────────────────────────────────────────────────────────

_ACTIVE: list[RunStatus] = []
"""The status lines in flight. Rich 13.7 refuses a second live region on one console, so
everything that would open one asks here first."""

_SLOW_S = 1.0
"""How long a wait has to last before the line starts counting it out loud."""

_STEP = re.compile(r"step \d+/\d+")


def _step_of(data: Mapping[str, Any]) -> str | None:
    """`step 3/40`, read out of the observation the LLM was shown, which is the only place
    the budget's two halves appear together."""
    found = _STEP.search(str(data.get("text") or "").split("\n", 1)[0])
    return found.group(0) if found else None


class RunStatus:
    """The line under the log that says what the run is waiting for.

    A run spends nearly all its wall clock inside two calls: an LLM deciding, and a verb
    steering a robot. The log says what happened once it has happened; until then the
    terminal had nothing, and with `--no-log` it had nothing at all between the header and
    the verdict. This reads the same event stream and keeps one transient line at the
    bottom, so a slow provider looks like a slow provider rather than like a hang.

    It is a Rich status, so anything printed to the same console appears above it and the
    line is redrawn underneath. It exists only when stderr is a terminal somebody is
    watching: under a pipe, a test runner or `TERM=dumb` nothing starts, no thread runs, and
    `sink` is a few dict lookups. It also stands down while something else owns the
    terminal, which is what `paused` is for: a confirmation prompt writes without a newline,
    and a live region would swallow the question until after it was answered.
    """

    def __init__(
        self,
        target: Console | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.console = target if target is not None else err_console
        self._clock = clock
        self._lock = threading.RLock()
        """Reentrant, because the kill switch's handler says `stopping` on the thread it interrupts,
        which may be inside `update` with this held, and a Ctrl-C that waited on its own thread
        would leave the robot with no stop at all."""
        self._step = ""
        self._text = "starting"
        self._since = clock()
        self._status: Any = None
        self._last_call_s: float | None = None
        """How long the LLM's previous answer took, read off its `llm` record, so a wait on
        the next one says roughly how long it is likely to be. None until a call has answered."""
        self._stopping = False

    # ── the line itself ─────────────────────────────────────────────────────────────

    @property
    def active(self) -> bool:
        """Whether anything is actually being drawn."""
        return self._status is not None

    @property
    def words(self) -> tuple[str, str]:
        """What the line says, without its seconds: the step, and the words after it. For a
        reader that is not a terminal, the page `roboglot.front` serves."""
        with self._lock:
            return self._step, self._text

    def __rich__(self) -> Text:
        """Rebuilt on every frame, which is how the seconds tick without a second timer."""
        with self._lock:
            step, text, since = self._step, self._text, self._since
        g = glyphs_for(self.console)
        out = Text(no_wrap=True, overflow="ellipsis")
        # after an answer the words name the call the LLM chose as it wrote it, redrawn four
        # times a second under the step lines, so they are written out on whatever console
        # this line is drawn on: an escape left in could erase the lines above it
        if step:
            out.append(printable(step), style=STYLES["key"])
            out.append(f" {g.dot} ", style=STYLES["muted"])
        out.append(printable(text), style=STYLES["muted"])
        waited = self._clock() - since
        if waited >= _SLOW_S:
            out.append(f" {g.dot} {waited:.0f} s", style=STYLES["muted"])
        return out

    def update(self, text: str, *, step: str | None = None, restart: bool = True) -> None:
        """Say something else. `restart` is what makes the seconds count this wait rather
        than the one before it."""
        with self._lock:
            self._text = text
            if step is not None:
                self._step = step
            if restart:
                self._since = self._clock()

    def stopping(self) -> None:
        """A person has stopped the run, and the line says so until it finishes. The kill switch
        says nothing to the run's event stream, so it went on saying `waiting on` an LLM nobody
        was waiting for, and what the cancelled call and the verb then wrote read the same."""
        self._stopping = True
        self.update("stopping the robot")

    @contextlib.contextmanager
    def asking(self) -> Iterator[None]:
        """Waiting on a person, whatever the run was doing, and back to that once they answer: the
        line said `finishing` or `stopping the robot` under a question that wanted their Enter."""
        with self._lock:
            before = self._text
        self.update("waiting for you")
        try:
            yield
        finally:
            self.update("stopping the robot" if self._stopping else before)

    # ── being on screen ─────────────────────────────────────────────────────────────

    def __enter__(self) -> RunStatus:
        watching = self.console.is_terminal and not self.console.is_dumb_terminal
        if watching and not _ACTIVE:
            self._status = self.console.status(
                self, spinner=glyphs_for(self.console).spinner, refresh_per_second=4
            )
            # in turn with the lines printed before it, and on the writer's thread while one
            # is on: a start or a stop writes to the terminal, and waits on Rich's lock, which a
            # write the terminal holds keeps
            _in_turn(self._status.start)
        _ACTIVE.append(self)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self in _ACTIVE:
            _ACTIVE.remove(self)
        status, self._status = self._status, None
        if status is not None:
            _in_turn(status.stop)

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Take the line down while something else writes to the terminal.

        Stopping is not cosmetic: a live region redirects stdout, and a `y/N` prompt writes
        without a newline, so under a running status the question is invisible until the
        answer has already been typed. In turn with what was printed before, as `__enter__`
        says, so the line comes down after those lines and before the question."""
        status = self._status
        if status is None:
            yield
            return
        _in_turn(status.stop)
        try:
            yield
        finally:
            _in_turn(status.start)

    # ── reading the run ─────────────────────────────────────────────────────────────

    def sink(self, event: Any) -> None:
        """A log observer. Never raises: the status line is decoration, and a decoration
        that failed to draw must not be counted as an event the run could not show."""
        with contextlib.suppress(Exception):
            self._read(event)

    def _read(self, event: Any) -> None:
        kind = str(getattr(event, "kind", ""))
        data: Mapping[str, Any] = getattr(event, "data", None) or {}
        if self._stopping and kind not in ("member_end", "run_end"):
            return
        if kind == "run_start":
            self.update("observing", step="")
        elif kind == "observation":
            self.update("observing", step=_step_of(data))
        elif kind == "llm_request":
            llm_id = data.get("llm_id") or "the first LLM it serves"
            # the previous answer's seconds beside the count, because the count alone says how
            # long this wait has been and nothing about how long it is likely to be
            last = (
                f" (last call {self._last_call_s:.1f} s)" if self._last_call_s is not None else ""
            )
            self.update(f"waiting on {data.get('provider')} {llm_id}{last}")
        elif kind == "llm" and "retry_in_s" in data:
            # the API could not answer the turn, and Roboglot waits before asking it again: the
            # line would otherwise say a verb is being chosen through a minute of nothing
            self.update(f"waiting {data['retry_in_s']:g} s to ask {data.get('provider')} again")
        elif kind == "llm":
            self.update(_answered(data))
            seconds = data.get("latency_s")
            if "error" not in data and isinstance(seconds, (int, float)):
                self._last_call_s = float(seconds)
        elif kind == "verb_start":
            from roboglot.log import fmt_params

            self.update(f"{data.get('name')}({fmt_params(data.get('params'))})")
        elif kind == "verb_end":
            self.update("observing")
        elif kind == "hand_off" and data.get("stage") == "released":
            # `how` and not the stage: a release the arm refused is still filed under the
            # stage it was asked for, and the line that invites somebody to pick the arm up
            # must only ever follow a release that actually happened
            if data.get("how") == "released":
                self.update("waiting for you to place the arm")
        elif kind in ("declare", "member_end", "run_end"):
            self.update("finishing")
        else:
            from roboglot.log import team_caption

            caption = team_caption(kind, data)
            if caption is not None:
                self.update(f"{caption[0].lower()} {caption[1]}")


def _answered(data: Mapping[str, Any]) -> str:
    """What the LLM's answer was, in the words of the line that stands until the verb starts.

    It said "choosing a verb", which was true while the LLM was being asked and false by the
    time the line said it: the `llm` record is the answer, written after the call came back. So
    it names the call the LLM chose, which is what the run is about to do, or says that the
    LLM answered without one, which is what the re-prompt that follows is about, or that the
    call failed. Only the first of several calls is named and runs, and the line says so."""
    from roboglot.log import asks_no_llm, fmt_params

    if "error" in data:
        return f"the call to {data.get('provider')} failed"
    who = "the pilot" if asks_no_llm(data) else "the LLM"
    calls = [call for call in data.get("tool_calls") or () if isinstance(call, Mapping)]
    if not calls:
        return f"{who} answered without a call"
    first = calls[0]
    chosen = f"{who} chose {first.get('name')}({fmt_params(first.get('arguments'))})"
    return chosen if len(calls) == 1 else f"{chosen}, the first of {len(calls)}"


@contextlib.contextmanager
def pause_status() -> Iterator[None]:
    """Take down whatever status line is up, for anyone who has no handle on it.

    The confirmation prompts are called from deep inside the executor with nothing but a
    question, which is exactly where a status line has to get out of the way. What is printed
    inside is said to a person, so a terminal that fell behind never has it dropped (`kept`)."""
    with kept():
        if not _ACTIVE:
            yield
            return
        with _ACTIVE[-1].paused():
            yield


@contextlib.contextmanager
def asking_a_person() -> Iterator[None]:
    """What `RunStatus.asking` says, for anyone who has no handle on the status line, and what is
    printed meanwhile is said to the person asked (`kept`)."""
    with kept():
        if not _ACTIVE:
            yield
            return
        with _ACTIVE[-1].asking():
            yield


@contextlib.contextmanager
def spinner(text: str, *, target: Console | None = None) -> Iterator[Callable[[str], None]]:
    """A spinner around one blocking call, yielding a way to say what it is doing now.

    Never around a print: on Rich 13.7, which is the floor this project declares, a second
    live region on one console raises, so this stands aside when a run status is already up,
    and it draws nothing at all when nobody is watching the stream. Nor while a command's
    writer is on (`writing`), whose thread alone starts and stops a live region then."""
    out = target if target is not None else err_console
    watching = out.is_terminal and not out.is_dumb_terminal
    if not watching or _ACTIVE or _writer is not None:
        yield lambda _message: None
        return
    with out.status(
        Text(text, style=STYLES["muted"]), spinner=glyphs_for(out).spinner, refresh_per_second=4
    ) as status:
        yield lambda message: status.update(Text(message, style=STYLES["muted"]))


def install_logging(level: int = 30) -> None:
    """Send Roboglot's own loggers through the same console as everything else.

    Nothing configured them, so a warning from the camera or the transport arrived through
    Python's last-resort handler: unformatted, and straight down the middle of a live region
    it knew nothing about. `serve-mcp` keeps its own plain handler, because there stdout is
    the wire and stderr is a log somebody greps.

    `propagate` is deliberately left alone. Turning it off would be the obvious way to stop
    a record being handled twice, but Roboglot never puts a handler on the root logger, so
    there is no second handler to stop, and anything that *does* put one there is entitled
    to see these records: `logging.basicConfig` in a host application, and pytest's own
    `caplog`, which is how four tests read what the MCP server logged.
    """
    import logging

    from rich.logging import RichHandler

    logger = logging.getLogger("roboglot")
    for handler in [h for h in logger.handlers if isinstance(h, RichHandler)]:
        logger.removeHandler(handler)
    logger.addHandler(
        RichHandler(
            console=err_console,
            level=level,
            show_time=False,
            show_path=False,
            markup=False,
            rich_tracebacks=False,
        )
    )
    logger.setLevel(level)
