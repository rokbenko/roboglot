"""The CaaP guide's walk-through as it is written, with the dry run's simulated arm for the arm.

`docs/guides/caap/README.md` takes one program from an empty cell to a run on the arm, step by
step, and then a second program, CaaP's seed, through the same steps. Each command here is the
guide's own, read from the `$` line of the block that quotes its output or from its `bash` block,
and runs in a folder of the test's own under a home of the test's own, with the registry where a
person's is, `~/.roboglot`. Each output the guide quotes is held to what the command printed, with
the home cut to `C:\\Users\\<you>` and the server's port to its default, 9875, as the guide says.
Left out of the comparison are the time of day that a pass and a run's folder carry, and the code
the server says every pass is held to: roboglot-caap and roboglot-lerobot, each a version and a
digest of its source, which a release and any edit to its code move, and LeRobot's version, which
is the machine's, none on the CI jobs this runs on. The programs and task files the guide shows
are the ones that run, and the figures its prose reads off the cell, the program and the outputs
are theirs.

The server runs as the guide starts it, `roboglot policy serve` in a process of its own, as a
second terminal runs it, on a port the system gives it (`--port 0`) so that a server a person has
running on 9875 is never in the way. At the end it is killed, which is not what Ctrl+C does.
Ctrl+C runs the server's close, which stops it listening and ends a program still running. The
kill, `Popen.kill`, TerminateProcess on Windows, runs none of the server's code: no close, no
`finally`, no atexit. The system closes the server's socket and its pipes. Each program the test
runs has ended by then, and its child is gone: the server kills the child and waits for it before
it says the line the test waits for. A child still running when the test fails part way ends at
its next read from the server, whose pipe the kill closed, or at the 600 s of CPU time its job
object allows it (`CHILD_CPU_S`). The suite runs its other servers in-process, since
subprocess-and-sleep tests flake on this project's Windows machine (`tests/test_jetson_hostd.py`).
This one sleeps on nothing: it reads the server's lines as they come. And only a process of its
own prints what the guide quotes, the CLI's own lines at the start and the one it says as a
program ends.

The run is the guide's `roboglot run`, in this process, so that its arm can be the dry run's: the
simulated follower and world a check builds from the cell, the arm at its rest pose, on the
world's clock, put in through the two seams the arm's backend has for a test, the clock it takes
when given none and the follower it builds. No command here opens a serial port or a camera, and
none could if a seam moved: every library the backend could reach the arm's port or a camera
through is impossible to import while the test runs (`HARDWARE`), so a backend left to build its
own follower fails on its first import, as where LeRobot is not installed.

The cell is `tests/golden/caap_guide_cell.yaml`, whose spots were placed on the table by the arm's
chain: no arm measured it. Programs run on Windows only for now, so there the walk-through runs,
on a developer's machine and on CI's Windows jobs, alone after the parallel stage, since the
server's patience is on the wall's clock. Elsewhere it skips with the sandbox's own refusal
(`skip_where_the_host_refuses`).

With `ROBOGLOT_REFRESH_CAAP_GUIDE=1`, the test writes what each command printed into the guide in
place of what the guide quotes, and fails saying which: an output that changed takes one run to
refresh, and the diff to read.
"""

from __future__ import annotations

import ast
import dataclasses
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from roboglot import cli
from roboglot.cli import app
from roboglot.glotfile.schema import DEFAULT_SEGMENT_S
from roboglot.registry import Registry, RobotEntry
from roboglot_caap.cell import Cell, load_cell
from roboglot_caap.check import settings_for
from roboglot_caap.so101.dryrun.clock import WorldClock
from roboglot_caap.so101.dryrun.follower import SimulatedFollower, follower_config
from roboglot_caap.so101.dryrun.world import World
from roboglot_caap.so101.types import JOINTS
from roboglot_lerobot import real
from roboglot_lerobot.follower import FollowerConfig
from roboglot_lerobot.mock import REST
from roboglot_lerobot.real import LeRobotReal
from roboglot_lerobot.verbs import TOL_DEG
from tests.caap_helpers import skip_where_the_host_refuses

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "docs" / "guides" / "caap" / "README.md"
CELL = REPO / "tests" / "golden" / "caap_guide_cell.yaml"
EXAMPLES = REPO / "caap" / "examples"
SEED_ON_THE_ARM = REPO / "caap" / "results" / "arm" / "calibration" / "seed_policy_arm.py"

REFRESH = os.environ.get("ROBOGLOT_REFRESH_CAAP_GUIDE") == "1"
"""Write what each command printed into the guide, and fail saying so (the module's docstring)."""

WALK = "## A program on the arm, step by step"
BALL = "A program that answers a refusal"
ROBOT = "arm-01"
HOME = "C:\\Users\\<you>"
"""The home folder as the guide's outputs print it."""
URL = "http://127.0.0.1:9875"
"""Where the guide's server serves: its default port."""
SERVED_AT = re.compile(r"http://127\.0\.0\.1:\d+")
WIDE = {"COLUMNS": "400"}
"""Wide enough that no line folds, however long the test's home: the guide's lines fold nowhere,
but for the run's."""
TERMINAL = {"COLUMNS": "100"}
"""A terminal's width, at which the guide quotes the run: its panels are as wide as the terminal."""
ASKED = "[y/N]: "
ANSWERS = "y\ny\ny\n"
"""What a person types at the run's three questions."""
MASKS = (
    re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"),  # the time of day a pass is recorded at
    re.compile(r"(?<=runs\\)\d{8}-\d{6}(?=-)"),  # and the one a run's folder is named by
    # the code the server holds every pass to: roboglot-caap and roboglot-lerobot, whose versions
    # a release moves and whose digests any edit does, and LeRobot, whose version is the machine's
    re.compile(r"(?<=^roboglot-caap )\s*\S+$"),
    re.compile(r"(?<=^roboglot-lerobot )\s*\S+$"),
    re.compile(r"(?<=^lerobot )\s*(?:not installed|\d\S*)$"),
)
ARM_S = re.compile(r"(?:passed from (.+?): | after )(\d+\.\d) s of the arm's time")
"""The arm's time a check's verdict on a play says, with where the play started, or the server's
line on how a program ended says, with no start."""
SERVE_S = 120.0
"""The longest the server may take, on the wall's clock, to start or to say a program ended."""
HARDWARE = ("lerobot", "rustypot", "serial", "scservo_sdk", "dynamixel_sdk", "cv2")
"""Every library the arm's backend could reach the arm's port or a camera through, from the arm
package's upstream names (`roboglot_lerobot.upstream_api`): LeRobot, whose follower, bus and
cameras the backend builds; rustypot, the bus under LeRobot 0.7 that opens the port, and pyserial,
which LeRobot's `[feetech]` installs beside it; feetech-servo-sdk and dynamixel-sdk, the servo
SDKs LeRobot's buses spoke through before rustypot; and OpenCV, which LeRobot's cameras open a
camera with."""

runner = CliRunner()


def _walk() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    start = text.index(WALK)
    return text[start : text.index("\n## ", start + len(WALK))]


def _steps() -> dict[str, str]:
    """The walk-through's steps by their headings, each with its text."""
    parts = re.split(r"^### (.+)$", _walk(), flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _step(start: str) -> str:
    found = [text for heading, text in _steps().items() if heading.startswith(start)]
    assert len(found) == 1, f"the walk-through has {len(found)} steps headed {start!r}"
    return found[0]


def _blocks(text: str) -> list[tuple[str, str]]:
    """Each fenced block in `text`: its language and its text, a list item's indent taken off."""
    blocks = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        opened = re.match(r"^( *)```(\w*)\s*$", lines[i])
        i += 1
        if opened is None:
            continue
        indent, body = len(opened.group(1)), []
        while lines[i].strip() != "```":
            body.append(lines[i][indent:])
            i += 1
        i += 1
        blocks.append((opened.group(2), "\n".join(body) + "\n"))
    return blocks


def _block(step: str, language: str, index: int = 0) -> str:
    return [text for lang, text in _blocks(_step(step)) if lang == language][index]


def _quoted(start: str, index: int = 0) -> tuple[str, list[str]]:
    """The command the walk-through runs that starts `roboglot START`, from the `$` line of the
    block that quotes it, and the lines it quotes after that line. Where the walk-through quotes
    the same command twice, `index` says which."""
    found = []
    for language, text in _blocks(_walk()):
        first, *rest = text.rstrip("\n").split("\n")
        if language == "" and first.startswith(f"$ roboglot {start}"):
            found.append((first.removeprefix("$ "), rest))
    commands = {command for command, _ in found}
    assert len(commands) == 1, f"the walk-through quotes {commands} for `roboglot {start}`"
    assert index < len(found), f"the walk-through quotes `roboglot {start}` {len(found)} times"
    return found[index]


def _dollar_lines() -> list[str]:
    """The `$` line of every block in the walk-through that quotes a command's output."""
    return [
        text.split("\n", 1)[0]
        for language, text in _blocks(_walk())
        if language == "" and text.startswith("$ ")
    ]


def _argv(command: str) -> list[str]:
    argv = shlex.split(command, posix=False)
    assert argv[0] == "roboglot", command
    return argv[1:]


def _plain(text: str, home: Path) -> list[str]:
    """Output as the guide quotes it: the home cut to HOME, the server's port to its default, and
    no trailing spaces."""
    for spelling in {str(home.resolve()), str(home)}:
        text = text.replace(spelling, HOME)
    return [SERVED_AT.sub(URL, line).rstrip() for line in text.splitlines()]


def _masked(lines: list[str]) -> list[str]:
    for mask in MASKS:
        lines = [mask.sub("<when>", line) for line in lines]
    return lines


def _write_guide(text: str) -> None:
    with open(GUIDE, "w", encoding="utf-8", newline="") as f:
        f.write(text)


class _Quotes:
    """The guide's quotes, each held to what its command printed. With REFRESH, a quote that
    differs is written over with what was printed, and `done` fails saying which."""

    def __init__(self) -> None:
        self.held: list[str] = []
        self.refreshed: list[str] = []

    def hold(self, start: str, printed: list[str], index: int = 0) -> None:
        """What the block quoting `roboglot START` quotes after its `$` line, against `printed`.
        On a mismatch the message is the diff."""
        command, quoted = _quoted(start, index)
        first = f"$ {command}"
        self.held.append(first)
        if _masked(quoted) == _masked(printed):
            return
        if REFRESH:
            text = GUIDE.read_text(encoding="utf-8")
            block = re.compile(f"^```\n{re.escape(first)}\n(.*?)^```$", re.MULTILINE | re.DOTALL)
            found = list(block.finditer(text))[index]
            body = "".join(f"{line}\n" for line in printed)
            _write_guide(text[: found.start(1)] + body + text[found.end(1) :])
            self.refreshed.append(command)
            return
        diff = difflib.unified_diff(
            _masked(quoted), _masked(printed), "the guide", "printed", lineterm=""
        )
        pytest.fail(f"`{command}` prints otherwise than the guide quotes it:\n" + "\n".join(diff))

    def hold_said(self, said: str) -> None:
        """The server's line on how a program ended, against the guide's quote of it in its prose,
        which names the same program."""
        program = re.escape(said.split(" ", 1)[0])
        inline = re.compile(f"`({program} (?:finished|did not finish) [^`]*)`")
        found = inline.findall(_walk())
        assert len(found) == 1, f"the walk-through quotes {len(found)} lines like {said!r}"
        if found[0] == said:
            return
        if REFRESH:
            text = GUIDE.read_text(encoding="utf-8")
            assert text.count(f"`{found[0]}`") == 1, found[0]
            _write_guide(text.replace(f"`{found[0]}`", f"`{said}`"))
            self.refreshed.append(said.split(" ", 1)[0])
            return
        pytest.fail(f"the server said {said!r}, and the guide quotes {found[0]!r}")

    def done(self) -> None:
        """Every output the walk-through quotes was held, each as often as it is quoted, and none
        was refreshed."""
        assert sorted(self.held) == sorted(_dollar_lines()), (self.held, _dollar_lines())
        if self.refreshed:
            pytest.fail(
                "refreshed what the guide quotes of "
                + "; ".join(self.refreshed)
                + ". Read the diff, then run the test without ROBOGLOT_REFRESH_CAAP_GUIDE"
            )


def _run_as_quoted(
    start: str, home: Path, quotes: _Quotes, index: int = 0, exit_code: int = 0
) -> list[str]:
    """Run the command the guide quotes, hold what it printed to what the guide quotes, and give
    back what it printed. `index` is `_quoted`'s, and `exit_code` the one the guide's text says
    the command ends with."""
    command, _ = _quoted(start, index)
    result = runner.invoke(app, _argv(command), env=WIDE)
    printed = _plain(result.output, home)
    assert result.exit_code == exit_code, "\n".join(printed)
    quotes.hold(start, printed, index)
    return printed


def _arm_s(lines: list[str], start: str | None = None) -> float:
    """The arm's time that a check's verdict on its play from `start` says the program took,
    `start` as the verdict says it, or the server's line on how a program ended, for None."""
    found = [
        float(m.group(2)) for line in lines if (m := ARM_S.search(line)) and m.group(1) == start
    ]
    assert len(found) == 1, (start, lines)
    return found[0]


def _index(lines: list[str], test: Callable[[str], bool], start: int = 0) -> int:
    found = [i for i in range(start, len(lines)) if test(lines[i])]
    assert found, "\n".join(lines)
    return found[0]


def _as_a_person_sees_it(output: str, home: Path) -> list[str]:
    """A run's output as the guide quotes it: the `y` a person types after each question, which a
    terminal shows, its header cut, and the counts in its last panel."""
    lines = _plain(output.replace(ASKED, f"{ASKED}y\n"), home)
    top = _index(lines, lambda line: line.startswith("┌"))
    bottom = _index(lines, lambda line: line.startswith("└"), top)
    lines = lines[:top] + lines[bottom + 1 :]

    def inside(line: str) -> str:
        return line.strip("│").strip()

    counts = _index(lines, lambda line: inside(line).startswith("steps "))
    after = _index(lines, lambda line: inside(line).startswith("run dir "), counts)
    lines = lines[:counts] + lines[after:]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _stop_keys(output: str) -> str:
    """What the line a run's header ends with says, the keys that stop the arm, which the guide
    quotes in its prose, since it cuts the header."""
    lines = output.splitlines()
    top = _index(lines, lambda line: line.startswith("┌"))
    return lines[_index(lines, lambda line: line.startswith("└"), top)].strip("└┘─ ")


def _prose(step: str) -> str:
    """A step's prose on one line, its blocks left out."""
    text = re.sub(r"^ *```\w*\n.*?^ *```$", "", _step(step), flags=re.MULTILINE | re.DOTALL)
    return " ".join(text.split())


class _Server:
    """`roboglot policy serve` as the guide starts it, in a process of its own, as a person's
    second terminal runs it: on a port the system gives it (`--port 0`), so that a server already
    on the guide's 9875 is never in the way, its output read line by line as it comes, and killed
    on the way out, which runs none of its code (the module's docstring says what that leaves)."""

    def __init__(self, command: str) -> None:
        env = {**os.environ, **WIDE, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "roboglot", *_argv(command), "--port", "0"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.lines: list[str] = []
        self._came = threading.Condition()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            with self._came:
                self.lines.append(line.rstrip())
                self._came.notify_all()
        with self._came:
            self._came.notify_all()

    def wait_for(self, *texts: str) -> int:
        """Where in its lines the server first said any of `texts`, once it has."""
        deadline = time.monotonic() + SERVE_S
        with self._came:
            while True:
                for i, line in enumerate(self.lines):
                    if any(text in line for text in texts):
                        return i
                left = deadline - time.monotonic()
                if left <= 0 or (self.proc.poll() is not None and not self._reader.is_alive()):
                    said = "\n".join(self.lines)
                    pytest.fail(f"the server never said any of {texts!r}; it said:\n{said}")
                self._came.wait(min(left, 1.0))

    def url(self) -> str:
        found = re.search(r" at (http://127\.0\.0\.1:\d+)$", self.lines[self.wait_for("serving ")])
        assert found is not None, self.lines
        return found.group(1)

    def run(self, command: str) -> Result:
        """The guide's `roboglot run` against this server, with a person's answers, at a
        terminal's width."""
        argv = _argv(command)
        assert URL in argv, command
        argv = [self.url() if arg == URL else arg for arg in argv]
        return runner.invoke(app, argv, input=ANSWERS, env=TERMINAL)

    def ended(self, program: str) -> int:
        """Where in its lines the server said how `program` ended."""
        return self.wait_for(f"{program} finished ", f"{program} did not finish ")

    def __enter__(self) -> _Server:
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=SERVE_S)
        self._reader.join(timeout=SERVE_S)


def _simulated_arm(
    monkeypatch: pytest.MonkeyPatch, cell: Cell, start: tuple[float, ...]
) -> list[World]:
    """The arm a run connects to, the dry run's own: its simulated follower and world, built as
    a check builds them from `cell` (`roboglot_caap.check`), the arm standing at `start`, and its
    clock the world's, which steps the world as the run's loop sleeps. In through the two seams
    the backend has for a test, the clock it takes when given none and the follower it builds;
    so nothing opens a port. Each world a run connected to is in the list, in order."""
    settings = settings_for(cell, DEFAULT_SEGMENT_S, "the walk-through")
    scene = dataclasses.replace(settings.scene, start=start)
    connected: list[World] = []

    def clock() -> WorldClock:
        follower = SimulatedFollower(
            follower_config(settings.max_step_deg),
            start=dict(zip(JOINTS, scene.start, strict=True)),
            servo=settings.servo,
            stops=dict(cell.travel),
        )
        return WorldClock(World(scene, follower, cell.joint_map(), cell.tool_offset_m))

    def build(self: LeRobotReal) -> SimulatedFollower:
        world = self.clock.world  # type: ignore[attr-defined]
        world.follower.config = FollowerConfig(**self._config_kwargs())
        connected.append(world)
        return world.follower  # type: ignore[no-any-return]

    monkeypatch.setattr(real, "WallClock", clock)
    monkeypatch.setattr(LeRobotReal, "_build_robot", build)
    return connected


def _no_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every library in HARDWARE impossible to import until the test ends, and each of its
    modules already imported: an import of any raises ModuleNotFoundError, as where none is
    installed. So should a seam `_simulated_arm` patches move, the backend's own `_build_robot`
    fails on its first import, `lerobot`, and the run with it, on a machine where LeRobot is
    installed too, before anything reaches a port."""
    imported = {name for name in sys.modules if name.split(".", 1)[0] in HARDWARE}
    for name in sorted(imported | set(HARDWARE)):
        monkeypatch.setitem(sys.modules, name, None)


def test_the_programs_the_guide_shows_are_the_examples_and_ball_in_cup_is_caaps_seed() -> None:
    """The program the guide prints is `caap/examples/pick_and_place.py`, byte for byte, and
    `ball_in_cup.py` is CaaP's seed program as it ran on the arm, byte for byte, which is what the
    guide says it is. The `move()` and the ending the guide quotes from it are its own lines."""
    shown = _block("03.", "python")
    assert shown.encode("utf-8") == (EXAMPLES / "pick_and_place.py").read_bytes()
    seed = (EXAMPLES / "ball_in_cup.py").read_bytes()
    assert seed == SEED_ON_THE_ARM.read_bytes()
    move = _block("03.", "python", 1)
    ending = _block(BALL, "python")
    for quoted in (move, ending):
        assert quoted.encode("utf-8") in seed, quoted


def test_the_figures_the_walk_through_reads_off_its_files_and_outputs_are_theirs() -> None:
    """The figures in the walk-through's prose, held to the test cell, the program and the outputs
    the guide quotes that they are read off: a refresh that changes an output fails here until the
    prose says what the output now does."""
    cell = yaml.safe_load(CELL.read_text(encoding="utf-8"))
    speed = f"{cell['speeds']['arm_deg_s']:g}"
    program = ast.parse((EXAMPLES / "pick_and_place.py").read_text(encoding="utf-8"))
    params = next(
        ast.literal_eval(node.value)
        for node in program.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "PARAMS"
    )
    _, passed = _quoted("caap check programs/pick_and_place.py")
    opening = re.search(r"close_gripper: opening (\d+(?:\.\d+)?)$", "\n".join(passed), re.M)
    assert opening is not None, passed
    rows = [[part.strip() for part in row.split("│")[1:-1]] for row in passed if row[:1] == "│"]
    yaws = {abs(int(row[5])) for row in rows if row[1] == "execute"}
    assert len(yaws) == 1, rows
    _, ball = _quoted("caap check programs/ball_in_cup.py")
    refused = Counter(
        found.group(1) for line in ball if (found := re.search(r"\[t=(\S+)s\] plan refused", line))
    )
    first = refused[next(iter(refused))]
    counts, times = {2: "two", 3: "three", 4: "four"}, {1: "once", 2: "twice"}
    # the walk-through's arm rests more than the warning's distance inside every end
    inside = min(
        min(float(REST[joint]) - lo, hi - float(REST[joint]))
        for joint, (lo, hi) in cell["travel"].items()
        if joint != "gripper"
    )
    assert inside > TOL_DEG, inside
    said = {
        "02.": [
            f"or {TOL_DEG:g} degrees or less inside an end",
            f"where the joint reads more than {real.OUT_OF_RANGE_DEG:g} degrees outside",
            f"record a rest pose more than {TOL_DEG:g} degrees inside it",
            f"The test arm's rest pose is more than {TOL_DEG:g} degrees inside every end",
        ],
        "03.": [f"at the test cell's {speed} degrees a second"],
        "05.": [
            f"The jaws end at yaw {yaws.pop()} where the program asked for 0",
            f"the cell gives the cube's yaw period, {cell['yaw_period_deg']}",
            f"at an opening of {float(opening.group(1)):g}",
            f"in the {params['first_s']:g} s of the program's first planned move",
        ],
        BALL: [
            f"and the test cell allows {speed}",
            f"So {counts.get(len(refused), len(refused))} of its moves are refused at first, the "
            f"first of them {times.get(first, first)}",
        ],
    }
    for step, phrases in said.items():
        prose = _prose(step)
        for phrase in phrases:
            assert phrase in prose, f"{step} does not say {phrase!r}"


@pytest.mark.serial
def test_the_walk_through_runs_as_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From an empty cell to two programs run on the arm by name, each through its check, the
    server and a run, every output as the guide quotes it: each program's pass recorded, the
    server's line that it finished, and the cube in the bowl at the end of each run."""
    skip_where_the_host_refuses()
    _no_hardware(monkeypatch)
    monkeypatch.delenv("ROBOGLOT_REGISTRY_DIR")
    monkeypatch.delenv("ROBOGLOT_POLICY_TOKEN", raising=False)  # the token is the server's file
    home = Path.home()
    registry = Registry(None)
    assert registry.base == home / ".roboglot", "the registry is not where a person's is"
    quotes = _Quotes()

    # 01: the arm registered by name as lerobot:real, with its rest pose as `roboglot robot
    # rest-pose` records one, every joint the arm reads; nothing opens its port
    rest = {joint: float(REST[joint]) for joint in JOINTS}
    registry.add_robot(RobotEntry(name=ROBOT, spec="lerobot:real", address="COM9", rest_pose=rest))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    # 02: the template, the cell as filled in at the arm, and its check
    _run_as_quoted("caap cell new", home, quotes)
    cell = registry.base / "caap" / "cells" / f"{ROBOT}.yaml"
    shutil.copyfile(CELL, cell)
    _run_as_quoted("caap cell show", home, quotes)

    # 03 and 04: the program and its task file as the guide prints them
    (work / "programs").mkdir()
    (work / "programs" / "pick_and_place.py").write_bytes(_block("03.", "python").encode())
    (work / "pick_and_place.glot").write_bytes(_block("04.", "markdown").encode())

    # 05: the check, and its pass
    checked = _run_as_quoted("caap check programs/pick_and_place.py", home, quotes)

    # 05, the cell given 360: the first planned move refused, and no pass. Then the cell as it was,
    # whose pass holds again, since a pass is for the cell's bytes
    given = CELL.read_text(encoding="utf-8")
    assert given.count("\nyaw_period_deg: 90\n") == 1, given
    with open(cell, "w", encoding="utf-8", newline="") as f:
        f.write(given.replace("\nyaw_period_deg: 90\n", "\nyaw_period_deg: 360\n"))
    refused = _run_as_quoted(
        "caap check programs/pick_and_place.py", home, quotes, index=1, exit_code=1
    )
    assert any("refused too_fast" in line for line in refused), refused
    shutil.copyfile(CELL, cell)

    # 06 and 07: the server in a second terminal, and the run in the first, on the dry run's
    # arm, which stands at its rest pose as a run finds it
    worlds = _simulated_arm(monkeypatch, load_cell(ROBOT), tuple(rest[j] for j in JOINTS))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)  # a person at a terminal answers
    serve, _ = _quoted("policy serve")
    with _Server(serve) as server:
        command, _ = _quoted("run pick_and_place.glot")
        result = server.run(command)
        assert result.exit_code == 0, result.output
        quotes.hold("run pick_and_place.glot", _as_a_person_sees_it(result.output, home))
        keys = _stop_keys(result.output)
        assert f"`{keys}`" in _prose("07."), f"07 does not quote the header's last line, {keys}"
        said = server.lines[: server.ended("pick_and_place.py") + 1]
        quotes.hold("policy serve", _plain("\n".join(said), home))
    assert len(worlds) == 1
    assert worlds[0].truth()["in_bowl"], worlds[0].truth()
    # 06 says so: the program took longer on the arm than in the check's play from the cell's
    # home, and a little less than in its play from the arm's rest pose, where the run started
    # it too, since the check counts its segment from start to end and the server from the
    # program's first request to its last
    from_home = _arm_s(checked, "the cell's home")
    from_rest = _arm_s(checked, f"{ROBOT}'s rest pose")
    assert from_home < _arm_s(said[-1:]) < from_rest, (said[-1], checked)

    # ball_in_cup.py: CaaP's seed and its task file, its check, the server started again, and
    # the run the guide gives
    shutil.copyfile(EXAMPLES / "ball_in_cup.py", work / "programs" / "ball_in_cup.py")
    (work / "ball_in_cup.glot").write_bytes(_block(BALL, "markdown").encode())
    _run_as_quoted("caap check programs/ball_in_cup.py", home, quotes)
    with _Server(serve) as server:
        result = server.run(_block(BALL, "bash").strip())
        assert result.exit_code == 0, result.output
        assert "✓ SUCCESS" in result.output, result.output
        quotes.hold_said(server.lines[server.ended("ball_in_cup.py")].strip())
    assert len(worlds) == 2
    assert worlds[1].truth()["in_bowl"], worlds[1].truth()

    # a pass for each program, from both poses, held to the rest pose the run started from
    passes = (registry.base / "caap" / "passes.jsonl").read_text(encoding="utf-8")
    passed = [json.loads(line) for line in passes.splitlines()]
    assert [p["program"] for p in passed] == ["pick_and_place.py", "ball_in_cup.py"], passes
    for found in passed:
        assert found["rest_pose"] == rest, found
        assert [found["summary"][play]["ending"] for play in ("home", "rest")] == ["done"] * 2
    quotes.done()
