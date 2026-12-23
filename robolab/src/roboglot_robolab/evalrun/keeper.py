"""A command, and everything it starts, that never outlives the runner.

The runner starts every engine and every session under this small program (`kept.py`):

    python -I keeper.py [options] -- COMMAND...

The keeper's standard input is a pipe the runner holds, so the pipe's end is the runner's end,
however that came: a crash, a kill, a closed terminal. The keeper then ends the command and
everything the command started. On Windows they are all in one job object, which the system kills
with the keeper. Elsewhere they are one process group, and Linux hands the keeper whatever left it.

While the runner lives it speaks down the pipe, one line at a time:

- `say BASE64` hands those bytes to the command's standard input (`--feed`), and `hush` closes it.
- `interrupt` asks the command to end by itself, as Ctrl-C would, where there is a signal for it.
- `stop` ends everything now.
- `fly EPISODE ROWS` says that a pilot has the engine's episode EPISODE in the air, begun when the
  results file held ROWS rows, and `land` that it has none.

**An engine whose runner died in the middle of an episode** (`--linger-s`) is not killed at once.
That episode was flown and counts as it stands, and only the engine can say how it stands. So the
keeper says `end` in place of the pilot that died, leaves the engine alone until its row is written,
and ends it then, before it can begin an episode nobody flies. It holds `--lock` for as long as it
lives, which is how the next runner knows to wait.

This is standard library alone, and the wire's codec where it has to say `end`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LOCKED = 96
"""The keeper's exit code when another keeper holds the lock: nothing was started."""
NO_START = 97
"""Its exit code when the command could not be started, or not held: the words are on stderr."""
SWEEP_S = 5.0
"""How long the keeper looks for what the command left behind, once it has been told to die."""
LOOK_S = 0.25
"""How often a lingering keeper looks whether the row is there."""
WIRE_S = 10.0
"""How long the far end may take to answer the keeper: its wire answers at once."""
HOLD = 30.0
"""How many seconds an engine may show no change for each simulated second of its episode's time
limit. After an `end` RoboLab holds still until that limit, 15 steps for each simulated second. Its
docs put it at 1 to 2 steps a second (docs/environment_run.md at 364f1b88), and this allows for half
a step."""


def rows_in(path: Path) -> int:
    """How many whole lines a results file holds. A line still being written does not count."""
    try:
        return path.read_bytes().count(b"\n")
    except OSError:
        return 0


def take_lock(path: Path) -> int | None:
    """The file `path`, locked for as long as this process lives, or None where another holds it.
    The system lets go of it with the process, so a holder that died holds nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _hold_everything() -> None:
    """From here on, whatever this process starts dies with it.

    Windows: this process joins a job object of its own that is set to kill what is in it once its
    last handle closes, and it holds the only one. What it starts is in the job from birth.
    Linux: a grandchild whose parent has died becomes this process's child, wherever it moved."""
    if sys.platform == "win32":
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

        class Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", Basic),
                ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kill_on_close, extended_limits = 0x2000, 9
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        job = kernel32.CreateJobObjectW(None, None)
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = kill_on_close
        if (
            not job
            or not kernel32.SetInformationJobObject(
                job, extended_limits, ctypes.byref(limits), ctypes.sizeof(limits)
            )
            or not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    elif sys.platform == "linux":
        import ctypes

        set_child_subreaper = 36
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL(None, use_errno=True).prctl(set_child_subreaper, 1, 0, 0, 0)


class Keeper:
    """One command, its pipe to the runner, and what happens when either ends."""

    def __init__(self, options: argparse.Namespace, command: Sequence[str]) -> None:
        self.options = options
        self.command = list(command)
        self.child: subprocess.Popen[bytes] | None = None
        self.flying: tuple[int, int] | None = None
        """The engine's episode a pilot has in the air, and the rows there were when it began."""
        self.words: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        """What the runner says to the command, and None for its end."""

    def run(self) -> int:
        if self.options.lock is not None and take_lock(self.options.lock) is None:
            return LOCKED
        how: dict[str, Any] = {} if sys.platform == "win32" else {"process_group": 0}
        try:
            _hold_everything()
            self.child = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE if self.options.feed else subprocess.DEVNULL,
                **how,
            )
        except (OSError, ValueError) as e:
            sys.stderr.write(f"could not start {self.command[0]}: {e}\n")
            return NO_START
        if sys.platform != "win32":
            for asked in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(asked, lambda *_: self.end())
        if self.options.feed:
            threading.Thread(target=self._speak, name="keeper speak", daemon=True).start()
        threading.Thread(target=self._listen, name="keeper listen", daemon=True).start()
        code = self.child.wait()
        self._sweep()
        return code if code >= 0 else 128 - code

    def end(self) -> None:
        """Ends the command. What it started goes with it, in `_sweep` or with this process."""
        child = self.child
        if child is None or child.poll() is not None:
            return
        with contextlib.suppress(OSError):
            if sys.platform == "win32":
                child.kill()
            else:
                os.killpg(child.pid, signal.SIGKILL)

    # ── the runner's pipe ────────────────────────────────────────────────────────────────────

    def _listen(self) -> None:
        said = b""
        while True:
            try:
                more = os.read(0, 4096)
            except OSError:
                more = b""
            if not more:
                break
            *lines, said = (said + more).split(b"\n")
            for line in lines:
                # whatever a line holds, this thread reads on: it is the one that hears the
                # runner's end
                with contextlib.suppress(ValueError):
                    if self._told(line.decode("ascii", "replace").split()):
                        return
        # The runner is gone, and nothing it could still say will come.
        if self.flying is not None and self.options.linger_s > 0:
            with contextlib.suppress(Exception):
                self._linger(*self.flying)
        self.end()

    def _told(self, words: list[str]) -> bool:
        """Does what one line says, and answers whether it was the last word."""
        if words[:1] == ["fly"] and len(words) == 3:
            self.flying = (int(words[1]), int(words[2]))
        elif words == ["land"]:
            self.flying = None
        elif words[:1] == ["say"] and len(words) == 2:
            self.words.put(base64.b64decode(words[1]))
        elif words == ["hush"]:
            self.words.put(None)
        elif words == ["interrupt"]:
            if sys.platform != "win32" and self.child is not None:
                with contextlib.suppress(OSError):
                    self.child.send_signal(signal.SIGINT)
        elif words == ["stop"]:
            self.end()
            return True
        return False

    def _speak(self) -> None:
        """Hands on what the runner says to the command. On a thread of its own, since a command
        that does not read holds it up, and `stop` has to be heard all the same."""
        assert self.child is not None and self.child.stdin is not None
        with contextlib.suppress(OSError, ValueError):
            while (data := self.words.get()) is not None:
                self.child.stdin.write(data)
                self.child.stdin.flush()
        with contextlib.suppress(OSError, ValueError):
            self.child.stdin.close()

    # ── an episode whose runner died ─────────────────────────────────────────────────────────

    def _linger(self, episode: int, rows: int) -> None:
        """Says `end` for the pilot that is gone, and waits until the engine has written the row,
        has gone on to its next episode, or has ended."""
        began, allowed_s = time.monotonic(), self.options.linger_s
        port = int(json.loads(self.options.ready_file.read_text("utf-8"))["port"])
        while time.monotonic() - began < allowed_s and self._engine_runs():
            if rows_in(self.options.results) > rows:
                return
            try:
                status = self._say_end(port, episode)
            except (OSError, RuntimeError):
                status = {}
            allowed_s = max(allowed_s, HOLD * float(status.get("time_limit_s") or 0.0))
            if status and (status["episode"] != episode or status["phase"] in ("idle", "closing")):
                return
            time.sleep(LOOK_S)

    def _engine_runs(self) -> bool:
        return self.child is not None and self.child.poll() is None

    def _say_end(self, port: int, episode: int) -> dict[str, Any]:
        """The far end's status, once this has said `end` where the episode is still running and
        no pilot has yet. A seat still taken is the dead session's: its own keeper frees it."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from farend.wirecodec import WIRE, WireError, encode, receive
        finally:
            del sys.path[0]

        def ask(sock: socket.socket, kind: str, id: int, **said: Any) -> dict[str, Any]:
            sock.sendall(encode(kind, id, said))
            try:
                answer = receive(sock)
            except WireError as e:
                raise RuntimeError(str(e)) from e
            if answer is None or answer.kind == "refused":
                raise RuntimeError("refused" if answer is None else str(answer.header.get("why")))
            return answer.header

        def greet(role: str) -> tuple[socket.socket, dict[str, Any]]:
            sock = socket.create_connection(("127.0.0.1", port), WIRE_S)
            try:
                return sock, ask(sock, "hello", 1, wire=WIRE, role=role, who="keeper")["status"]
            except BaseException:
                sock.close()
                raise

        sock, status = greet("watch")
        sock.close()
        if (
            status["episode"] == episode
            and status["phase"] == "running"
            and not status["ended_by_pilot"]
        ):
            sock, status = greet("pilot")
            with sock:
                if status["episode"] == episode and status["phase"] == "running":
                    ask(sock, "end", 2, episode=episode, why="the runner died")
        return status

    # ── what the command left behind ─────────────────────────────────────────────────────────

    def _sweep(self) -> None:
        """Once the command has ended, ends what it started and left. On Windows the system does it
        as this process goes: they are in its job."""
        if sys.platform == "win32" or self.child is None:
            return
        with contextlib.suppress(OSError):
            os.killpg(self.child.pid, signal.SIGKILL)
        if sys.platform != "linux":
            return
        by = time.monotonic() + SWEEP_S
        while time.monotonic() < by:
            try:
                if os.waitpid(-1, os.WNOHANG)[0]:
                    continue
            except ChildProcessError:
                return
            for pid in _children():
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
            time.sleep(0.02)


def _children() -> list[int]:
    """This process's children on Linux, the ones it inherited among them."""
    found: list[int] = []
    for path in Path("/proc/self/task").glob("*/children"):
        with contextlib.suppress(OSError, ValueError):
            found += [int(pid) for pid in path.read_text().split()]
    return found


def parser() -> argparse.ArgumentParser:
    asked = argparse.ArgumentParser(prog="keeper.py", description="See this file's docstring.")
    asked.add_argument("--feed", action="store_true", help="give the command a pipe to read from")
    asked.add_argument("--lock", type=Path, help="a file to hold locked while this process lives")
    asked.add_argument("--linger-s", type=float, default=0.0, help="see the docstring")
    asked.add_argument("--ready-file", type=Path, help="the engine's, which names its port")
    asked.add_argument("--results", type=Path, help="the engine's episode_results.jsonl")
    return asked


def main(argv: Sequence[str] | None = None) -> int:
    given = list(sys.argv[1:] if argv is None else argv)
    if "--" not in given or given[-1] == "--":
        sys.stderr.write("keeper.py [options] -- COMMAND...\n")
        return 2
    at = given.index("--")
    options = parser().parse_args(given[:at])
    if options.linger_s > 0 and (options.ready_file is None or options.results is None):
        sys.stderr.write("--linger-s needs --ready-file and --results\n")
        return 2
    return Keeper(options, given[at + 1 :]).run()


if __name__ == "__main__":
    # `os._exit` and not `sys.exit`: the thread that reads the pipe may be blocked in a read, and
    # nothing here is left to flush.
    code = main()
    with contextlib.suppress(OSError, ValueError):
        sys.stderr.flush()
    os._exit(code)
