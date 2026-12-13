"""Helpers the test modules share, so that each lives once and not in a copy per file.

Imported as the other helper modules here are: `from tests.support import until`. Not the
conftest, which is for fixtures and which pytest's documentation advises against importing.

Two rules keep it cheap and honest. Nothing at the top level is heavier than the standard
library, so a module that wants one helper pays for nothing else: `executor_for` imports
Roboglot inside. And a failure raises `AssertionError` with its own message, because pytest
rewrites a bare `assert` only in test modules and the conftest, and here it would fail with no
word of what was waited for.

A file that needs its own limit, poll interval or path binds it with `functools.partial`, so
the number stays beside the tests that chose it: `_until = partial(until_async, within_s=3.0)`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import os
import selectors
import socket
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import ModuleType

    from roboglot.safety import Executor

REAL_HOME = Path.home()
"""The home of whoever runs the suite, read when the conftest imports this and before its
`_home_in_tmp` moves every test's."""

XDG_FOLDERS = ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME")
"""The variables that name one folder of a home outright, wherever the home is."""

_REAL_HOME_VARIABLES = {
    name: os.environ[name] for name in ("HOME", "USERPROFILE", *XDG_FOLDERS) if name in os.environ
}

UNTIL_WITHIN_S = 10.0
"""How long `until` waits by default: a bound that ends a test whose condition never comes, not
a figure any test checks. A loaded machine that is slow to get there is slow here too, never
wrong, which a fixed sleep cannot say."""

HANG_S = 60.0
"""How long a test waits for something that has to come and that the machine alone can hold up: a
thread's start, a reply over loopback, a task's end. It ends a test that hangs, far past what the
busiest machine took, and no test checks it."""

UNTIL_EVERY_S = 0.01
"""How often `until` looks by default: the interval most of the copies it replaced used."""

UNTIL_WHAT = "it never came"
"""What `until` says it waited for when the caller names nothing."""

TABLE_BAR = chr(9474)
"""The vertical bar Rich draws between a table's columns."""

ELLIPSIS = chr(8230)
"""What Rich puts in place of the end of a cell too narrow for its text."""

WORDY_REASON = "\x1b[2J\x1b[H" + "the servo bus timed out and nothing answers on it " * 200
"""A reason far longer than any a robot gives, which begins by clearing the terminal and sending
the cursor home: what a broken peer, or one that is not what it claims, can put in one answer."""


def until(
    done: Callable[[], object],
    within_s: float = UNTIL_WITHIN_S,
    *,
    every_s: float = UNTIL_EVERY_S,
    what: str = UNTIL_WHAT,
) -> None:
    """Return as soon as `done()` is true; fail if it is still false after `within_s`.

    `done()` is asked before the clock is read, so a condition already true returns without a
    sleep, and one that comes true on the last look still counts. The clock is
    `time.monotonic`, which no change of the wall's time can move.
    """
    deadline = time.monotonic() + within_s
    while not done():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what} within {within_s:g} s")
        time.sleep(every_s)


async def until_async(
    done: Callable[[], object],
    within_s: float = UNTIL_WITHIN_S,
    *,
    every_s: float = UNTIL_EVERY_S,
    what: str = UNTIL_WHAT,
) -> None:
    """`until` for a test on an event loop: it sleeps with `asyncio.sleep`, so the loop's other
    tasks, which are what `done()` waits for, run while it waits.

    The bound is in the wall's seconds and never a count of the loop's turns: a slow machine
    spends turns before the work it waits for gets there, and the work may be on a thread, a
    socket or a child process the loop does not run.
    """
    deadline = time.monotonic() + within_s
    while not done():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what} within {within_s:g} s")
        await asyncio.sleep(every_s)


class HeldTerminal(io.StringIO):
    """A terminal whose writes wait while it is held, as a Windows console with a selection up
    or a terminal paused with Ctrl-S holds them, and go through once it is let go.

    `entered` is set by the first write that finds it held, so a test knows the terminal is
    holding one now. Every write that went through is kept in `writes`, in order, so a test can
    read what each one carried and in what order the writes came. Let it go in a `finally`: a
    write still held stops the thread that made it until then."""

    def __init__(self, *, held: bool = True) -> None:
        super().__init__()
        self._let_go = threading.Event()
        if not held:
            self._let_go.set()
        self.entered = threading.Event()
        self.writes: list[str] = []

    def hold(self) -> None:
        self.entered.clear()
        self._let_go.clear()

    def release(self) -> None:
        self._let_go.set()

    def write(self, s: str) -> int:
        if not self._let_go.is_set():
            self.entered.set()
            self._let_go.wait()
        self.writes.append(s)
        return super().write(s)


LOOP_TURNS = 10
"""How many times round `SteppedLoop.turns` lets the loop go after a test moves its clock: a timer
that came due runs in the first turn and the task it cancels unwinds in the second, so the rest
is margin, which costs no time."""


class SteppedLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock is the test's: it reads `now`, which moves only when the test
    moves it, so a deadline kept on the loop's clock, as `asyncio.timeout` keeps one, passes when
    the test says and at no other moment, however fast or slow the machine is. A scenario runs on
    one with `asyncio.Runner(loop_factory=SteppedLoop)`.

    A timer due later on this clock is waited for in real time once nothing else is ready, so a
    test drives the loop by letting it turn (`turns`), never by awaiting a timer."""

    def __init__(self, selector: selectors.BaseSelector | None = None) -> None:
        super().__init__(selector)
        self.now = 0.0

    def time(self) -> float:
        return self.now

    async def turns(self, count: int = LOOP_TURNS) -> None:
        """Let the loop go `count` times round, with nothing waited for on any clock."""
        for _ in range(count):
            await asyncio.sleep(0)


class _NoWait(selectors.DefaultSelector):
    """The selector under a `SkippingLoop`: asked to wait until the next timer, it moves the loop's
    clock to it in place of waiting."""

    loop: SkippingLoop

    def select(self, timeout: float | None = None) -> list[Any]:
        if timeout is None:
            raise AssertionError("nothing is left to run and no timer to skip to: it would hang")
        self.loop.now += max(0.0, timeout)
        return super().select(0)


class SkippingLoop(SteppedLoop):
    """A `SteppedLoop` that moves its own clock. Whenever nothing is left to run it skips to the
    next timer, at once, so everything that waits on the loop, sleeps, deadlines and the tasks that
    wait on one another, happens in the order its times give it and takes no time at all. No stall
    of the machine can put one of them before another, and none can make a deadline pass.

    Nothing on it may wait for a socket, a thread or a child process: the clock waits for none of
    them, and would run ahead. `tests.fake_robotd.in_no_time` runs a test on one, with the robot's
    end of the link held in memory."""

    def __init__(self) -> None:
        selector = _NoWait()
        super().__init__(selector)
        selector.loop = self
        self.now = 1000.0  # no clock of a machine that is up reads nought, which robotd's can say


class UnreadWriter:
    """A stream writer whose peer has stopped reading, as asyncio's is on a transport over its
    high-water mark: each line written is kept, and `drain` never returns. `draining` is set
    once a drain waits, so a test waits for that and not for a time. It is its own transport as
    far as a link that gives it up reaches: `abort` drops what was queued and is noted."""

    def __init__(self) -> None:
        self.written: list[bytes] = []
        self.draining = asyncio.Event()
        self.aborted = False

    @property
    def transport(self) -> UnreadWriter:
        return self

    def abort(self) -> None:
        self.aborted = True

    def write(self, data: bytes) -> None:
        self.written.append(data)

    async def drain(self) -> None:
        self.draining.set()
        await asyncio.Event().wait()


STUCK_BYTES = 16 * 2**20
"""Bytes of zero twists `stuck_link` queues: far past what loopback's kernel buffers take for a
peer that reads nothing, so asyncio keeps the rest and its writer stays paused."""

STUCK_PIECE = 2**16
"""How much each write of that fill carries. Windows takes one non-blocking send of any size
whole, and only the sends after the first find the kernel full, so the fill goes a piece at a
time, as a run's resends do."""


def zero_twist_line() -> bytes:
    """A zero twist, as the Microduck transport puts a `robot.move` on the wire."""
    import json

    from roboglot_microduck import upstream_api as up

    message = {"jsonrpc": up.JSONRPC_VERSION, "method": up.ROBOT_MOVE.name}
    message["params"] = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
    return (json.dumps(message, separators=(",", ":")) + "\n").encode()


async def stuck_link() -> tuple[asyncio.StreamReader, asyncio.StreamWriter, socket.socket]:
    """A stream pair over a loopback socketpair whose far end reads nothing, its writer filled
    with zero twists past its high-water mark and paused there, so asyncio's own drain and close
    wait on it as they do on a robot that stopped reading. The far end comes back too, to read
    what reaches it later, and `let_go` ends both."""
    from roboglot_microduck.transports.jsonrpc_unix import READER_LIMIT

    near, far = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=near, limit=READER_LIMIT)
    line = zero_twist_line()
    piece = line * (STUCK_PIECE // len(line))
    for _ in range(STUCK_BYTES // len(piece)):
        writer.write(piece)
    _low, high = writer.transport.get_write_buffer_limits()
    if writer.transport.get_write_buffer_size() <= high:
        raise AssertionError("loopback took the whole fill, so the link is not stuck")
    return reader, writer, far


async def let_go(writer: asyncio.StreamWriter, far: socket.socket) -> None:
    """End a `stuck_link`: its writer dropped, its far end closed, and the loop let turn."""
    writer.transport.abort()
    far.close()
    for _ in range(LOOP_TURNS):
        await asyncio.sleep(0)


def unused_port() -> int:
    """A loopback TCP port bound, read and let go, so nothing listens on it when this returns.

    A connection to it is refused, which is what most callers want. A caller that starts a
    server on it can race another process for it in the moment between, so such a test belongs
    where nothing else is running (the ROS contract runs in a container).
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def git_ls_files(root: Path, *args: str) -> list[str]:
    """The paths `git ls-files` names in `root`, in order, each once.

    Git runs with the real home, which it only reads. Its settings are there: the checkouts its
    owner calls safe, without which one owned by another user is refused, and the files they have
    it ignore everywhere, without which an editor's leavings would read as the project's. What
    git refuses raises `CalledProcessError`.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", *args],
        cwd=root,
        capture_output=True,
        check=True,
        env={**os.environ, **_REAL_HOME_VARIABLES},
    )
    return sorted({path for path in listed.stdout.decode("utf-8").split("\0") if path})


def one_line(text: str) -> str:
    """`text` with every run of whitespace, line breaks included, as one space, and none at the
    ends: what a terminal's wrapping does to a sentence, undone, so a plain `in` finds it.

    It leaves colour codes and table borders alone. Output that has them goes through
    `tests.conftest.plain_text`.
    """
    return " ".join(text.split())


def jpeg_claiming(width: int, height: int) -> bytes:
    """A 16 by 16 baseline JPEG whose frame header (SOF0) says `width` by `height`.

    `Image.open` reads only that header, so this is how a test serves a frame that claims to be
    enormous without making one: a decoder that went on would find 16 by 16 pixels of data
    behind a header promising millions, and a picture that size is never allocated by a test.
    """
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (90, 90, 90)).save(buf, format="JPEG", quality=80)
    data = bytearray(buf.getvalue())
    at = data.index(b"\xff\xc0")  # SOF0: marker, length (2), precision (1), height, width
    data[at + 5 : at + 7] = height.to_bytes(2, "big")
    data[at + 7 : at + 9] = width.to_bytes(2, "big")
    return bytes(data)


def png_claiming(width: int, height: int) -> bytes:
    """A 16 by 16 PNG whose header chunk (IHDR) says `width` by `height`, its checksum made
    good, so a reader takes the header as the PNG's own: `jpeg_claiming` for a PNG."""
    import io
    import zlib

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (90, 90, 90)).save(buf, format="PNG")
    data = bytearray(buf.getvalue())
    # signature (8), then IHDR: length (4), type (4), width (4), height (4), ..., checksum (4)
    data[16:20] = width.to_bytes(4, "big")
    data[20:24] = height.to_bytes(4, "big")
    data[29:33] = zlib.crc32(bytes(data[12:29])).to_bytes(4, "big")
    return bytes(data)


@contextmanager
def terminal_warnings() -> Iterator[list[warnings.WarningMessage]]:
    """Every warning raised inside, recorded as `warnings.catch_warnings(record=True)` records it,
    but for `ResourceWarning`.

    Python's own filters drop that one outside its development mode, so it never reaches a
    terminal. And the one recorded here need not be the code's under test: a socket another test
    left open can be finalized while this one runs, which is how four of them failed on CI a test
    that had raised none.
    """
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", ResourceWarning)
        yield warned


def load_script(path: Path, name: str) -> ModuleType:
    """The Python file at `path`, loaded as the module `name`, without importing it through any
    package: how a daemon, a bridge or a script that lives outside Roboglot is run.

    The module is put in `sys.modules` under `name` before it runs, because a dataclass with
    string annotations resolves them through `sys.modules` and fails for a module that is not
    there. A file loaded under its own name in each test module keeps one module's patches out
    of the other's.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"{path} could not be loaded as a module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def docs_script(name: str) -> ModuleType:
    """`scripts/<name>.py`, one of the scripts that write blocks into pages, imported as it is when
    it is run: with `scripts/` on the path, where the module they share is."""
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    sys.path.insert(0, scripts)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(scripts)


def executor_for(
    adapter: Any,
    manifest: Any = None,
    *,
    seeing: bool = False,
    with_manifest: bool = False,
    **fields: Any,
) -> Executor:
    """An executor over `adapter`, with the verbs `manifest` names (the adapter's own when none
    is given) and every other field at the executor's own default unless `fields` sets it.

    The executor's defaults are the safe ones: no contract, no detector, no manifest, and every
    confirmation denied. A test that needs more says so: `seeing` gives it a colour-blob
    detector of its own, `with_manifest` hands the manifest to the verbs (composites pick a
    strategy by it), and `contract=`, `confirm=` and the rest go through as given.
    """
    from roboglot.perception.color_blob import ColorBlobDetector
    from roboglot.safety import Executor
    from roboglot.verbs.registry import registry_from_manifest

    if manifest is None:
        manifest = adapter.manifest
    if manifest is None:
        raise AssertionError(f"{adapter!r} has no manifest: connect it first, or pass one")
    if seeing:
        fields.setdefault("detector", ColorBlobDetector())
    if with_manifest:
        fields.setdefault("manifest", manifest)
    return Executor(registry_from_manifest(manifest, adapter), adapter, **fields)


def verb_column(output: str) -> set[str]:
    """The names in the first column of a table `list-verbs` rendered.

    Searching the whole output is wrong: `approach_and`'s own description names `kick` and
    `grab` as example follow-up verbs, so a substring check finds verbs that are not there. A
    name Rich cut short for want of width fails here, rather than as a verb that is missing.
    """
    names = {
        line.split(TABLE_BAR)[1].strip()
        for line in output.splitlines()
        if line.count(TABLE_BAR) > 2
    }
    if any(ELLIPSIS in name for name in names):
        raise AssertionError(f"rendered too narrow, names elided: {names}")
    return names
