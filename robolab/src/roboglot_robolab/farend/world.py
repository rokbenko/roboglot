"""A small tabletop world, the engine `robolab:mock` runs behind the real far end.

Run as a program with this folder's parent on the path, never as a module of Roboglot's, since a
simulator's Python loads `farend/` without its parent package:

    PYTHONPATH=<.../src/roboglot_robolab> python -m farend.world

It takes the flags every engine takes, which `evalrun/__init__.py` lists, and `--time-limit S`, the
episode's length in simulated seconds:

    --port 0 --ready-file F --task T --num-runs 1 --run-index-offset 0 --output-dir D
    --action-space joint|abs_ik --init-pose-noise X [YAW_DEG] --seed 0 --farend-log L

Its first line on stdout is one JSON object, `{"port": 54321, "pid": 1234}`, printed once it
listens, and the ready file, where one is named, holds the same, written whole. It ends by itself
after its last episode, or when its stdin closes, so a parent that dies leaves nothing behind. Only
a pipe can close: started from a terminal or with no input it runs to its last episode.

With `--output-dir` it writes `episode_results.jsonl` there, one row per finished episode in
RoboLab's own keys, with its own verdict, which no message on the wire carries, and it skips the
runs that already have a row, as RoboLab does. An episode that was stopped has no row.

It plays as fast as it can, since simulated time is the only time it has, or beside the wall's
clock with `--realtime`. Once the pilot has ended its episode it holds the hand still to the time
limit, as RoboLab does, and takes no picture. An episode ends inside an `act` as RoboLab's does
too: the loop there stops at the step that ended it, and the reading after that step reaches
nobody.

`--fault` makes it go wrong on purpose, for the tests of what stands on the other side:
`nan-at=STEP` reads no numbers from that control step of an episode on, `slow-act=SECONDS` makes
every act last that much longer on the wall's clock, and `die-at=STEP` ends the process there with
nothing said and nothing closed.

What an episode is, and what in it is like the simulator and what is a simple rule, is `play.py`'s
to say; the things and the tasks are `tabletop.py`'s and the pictures `render.py`'s.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import signal
import stat
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .play import CAMERAS, STEP_S, World
from .server import FarEnd, write_ready
from .tabletop import TASKS
from .wirecodec import ACTION_SPACES, State

RESULTS = "episode_results.jsonl"
"""RoboLab's name for the file (robolab/core/logging/results.py)."""
POLICY = "roboglot"
"""What a row says flew the episode."""
DIED = 70
"""The exit code of `--fault die-at`."""


@dataclass(frozen=True)
class Faults:
    """What `--fault` asked for."""

    nan_at: int | None = None
    slow_act_s: float = 0.0
    die_at: int | None = None

    @classmethod
    def of(cls, said: Sequence[str]) -> Faults:
        """From the flag's own words, or a `ValueError` that says which are known."""
        known: dict[str, float] = {}
        for one in said:
            name, _, value = one.partition("=")
            try:
                number = float(value)
            except ValueError:
                number = math.nan
            if name not in ("nan-at", "slow-act", "die-at") or not 0 <= number < math.inf:
                raise ValueError(
                    f"{one!r} is no fault: nan-at=STEP, slow-act=SECONDS and die-at=STEP are"
                )
            known[name] = number
        steps = {name: int(known[name]) for name in ("nan-at", "die-at") if name in known}
        return cls(steps.get("nan-at"), known.get("slow-act", 0.0), steps.get("die-at"))


class Engine:
    """The program's one thread: episode after episode, each `act` played as the far end hands it
    over."""

    def __init__(
        self, far: FarEnd, *, faults: Faults | None = None, realtime: bool = False
    ) -> None:
        self.far = far
        self.faults = faults or Faults()
        self.realtime = realtime
        self.stopping = threading.Event()

    def stop(self) -> None:
        """End what is running, at its next step. Any thread may say it."""
        self.stopping.set()
        self.far.close()

    def fly(self, world: World, run: int) -> dict[str, Any] | None:
        """One episode, and its row, or None where it was stopped before its end."""
        spent = {"policy_inference": 0.0, "env_step": 0.0}
        self.far.begin(world.task.instruction, world.time_limit_s, run=run)
        last: np.ndarray | None = None
        trace: np.ndarray | None = None
        while not world.over:
            began = time.perf_counter()
            targets = self.far.next_targets(self._read(world), world.look, trace)
            spent["policy_inference"] += time.perf_counter() - began
            if targets is None:
                if self.stopping.is_set() or not self.far.status().ended_by_pilot:
                    return None
                self._hold(world, last)
                trace = None
                break
            began = time.perf_counter()
            trace = self._play(world, targets)
            spent["env_step"] += time.perf_counter() - began
            last = targets[-1]
        if self.stopping.is_set():
            return None
        if trace is None:
            self.far.over(self._read(world))
        else:
            self.far.over(None, trace[:-1])
        return _row(world, run, spent)

    def _play(self, world: World, targets: np.ndarray) -> np.ndarray:
        """Play every row, to the end of the episode at most: the readings after each."""
        rows: list[np.ndarray] = []
        began = time.monotonic()
        lasts = self.faults.slow_act_s + (len(targets) * world.step_s if self.realtime else 0.0)
        for i, target in enumerate(targets, 1):
            world.step(target)
            if self.faults.die_at is not None and world.steps >= self.faults.die_at:
                os._exit(DIED)
            state = self._read(world)
            self.far.stepped(state)
            rows.append(state.row())
            if lasts:
                due = began + lasts * i / len(targets)
                self.stopping.wait(max(0.0, due - time.monotonic()))
            if world.over or self.stopping.is_set():
                break
        return np.array(rows)

    def _hold(self, world: World, last: np.ndarray | None) -> None:
        """Hold what was last sent until the time is up."""
        if last is None:
            still = world.tool if world.action_space == "abs_ik" else world.q
            last = np.append(still, 0.0)
        while not world.over and not self.stopping.is_set():
            world.step(last)
            self.far.stepped(self._read(world))

    def _read(self, world: World) -> State:
        state = world.state()
        if self.faults.nan_at is None or world.steps < self.faults.nan_at:
            return state
        nothing = np.full(7, np.nan)
        return State(t=state.t, steps=state.steps, tool=nothing, q=nothing, gripper=math.nan)


# ── the rows ─────────────────────────────────────────────────────────────────────────────────


def _row(world: World, run: int, spent: Mapping[str, float]) -> dict[str, Any]:
    """The episode as RoboLab writes one down (robolab/eval/summarize.py, `build_run_summary`),
    with one environment, so that an episode's number is its run's."""
    steps, name = world.steps, world.task.name
    timing: dict[str, float] = {}
    for part, seconds in spent.items():
        timing[f"{part}_s"] = round(seconds, 3)
        timing[f"{part}_avg_ms"] = round(1000 * seconds / max(1, steps), 1)
    total = sum(spent.values())
    timing["wall_total_s"] = round(total, 3)
    timing["it_per_sec"] = round(steps / total, 2) if total > 0 else 0
    return {
        "env_name": name,
        "task_name": name,
        "run_name": f"{name}_{run}",
        "run": run,
        "episode": run,
        "env_id": 0,
        "policy": POLICY,
        "instruction": world.task.instruction,
        "attributes": [],
        "success": world.success,
        "episode_step": steps,
        "duration": steps * world.step_s,
        "dt": world.step_s,
        "metrics": {},
        "events": {},
        "instruction_fields": ["default"],
        "instruction_fields_used": ["default"],
        "instruction_type": "default",
        "timing": timing,
        "score": 1.0 if world.success else 0.0,
        "reason": None,
    }


def rows_of(path: Path) -> list[dict[str, Any]]:
    """The rows a results file holds. A line cut short by a crash is no row, as in RoboLab."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError):
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def _write_down(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    whole = not path.exists() or path.read_bytes()[-1:] in (b"", b"\n")
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(("" if whole else "\n") + json.dumps(row) + "\n")


# ── the program ──────────────────────────────────────────────────────────────────────────────


def _flags(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="farend.world", description="A small tabletop world behind the robolab far end."
    )
    parser.add_argument("--port", type=int, default=0, help="0, the default, takes a free one")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--task", default=next(iter(TASKS)), choices=list(TASKS))
    parser.add_argument("--num-runs", type=int, default=1)
    parser.add_argument("--run-index-offset", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--action-space", default="joint", choices=ACTION_SPACES)
    parser.add_argument("--init-pose-noise", type=float, nargs="+", metavar="X")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--farend-log", type=Path)
    parser.add_argument("--time-limit", type=float, metavar="S", help="simulated seconds")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--fault", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args(argv)
    noise = args.init_pose_noise
    if args.num_runs < 1 or args.run_index_offset < 0 or args.seed < 0:
        parser.error("--num-runs is at least 1, --run-index-offset and --seed at least 0")
    if noise and (len(noise) > 2 or not all(0 <= n < math.inf for n in noise)):
        parser.error("--init-pose-noise takes X [YAW_DEG], neither below 0")
    if args.time_limit is not None and not 0 < args.time_limit < math.inf:
        parser.error("--time-limit is some seconds")
    try:
        args.fault = Faults.of(args.fault)
    except ValueError as e:
        parser.error(str(e))
    return args


def _when_stdin_closes(do: Callable[[], None]) -> None:
    """Call `do` from a thread of its own once whoever holds the other end of stdin has gone."""
    try:
        mode = os.fstat(0).st_mode
    except OSError:
        return
    if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
        return

    def wait() -> None:
        with contextlib.suppress(OSError):
            while os.read(0, 4096):
                pass
        do()

    threading.Thread(target=wait, name="world stdin", daemon=True).start()


def _asked_to_stop(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None) -> int:
    args = _flags(argv)
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _asked_to_stop)
    far = FarEnd(
        engine="world",
        action_space=args.action_space,
        step_s=STEP_S,
        cameras=CAMERAS,
        versions={"python": platform.python_version(), "numpy": np.__version__},
        port=args.port,
        log=args.farend_log,
    )
    engine = Engine(far, faults=args.fault, realtime=args.realtime)
    far.start()
    try:
        sys.stdout.write(json.dumps({"port": far.port, "pid": os.getpid()}) + "\n")
        sys.stdout.flush()
        if args.ready_file:
            write_ready(args.ready_file, far.port)
        _when_stdin_closes(engine.stop)
        results = args.output_dir / RESULTS if args.output_dir else None
        have = rows_of(results) if results else []
        done = {row.get("episode") for row in have if row.get("env_name") == args.task}
        for run in range(args.run_index_offset, args.run_index_offset + args.num_runs):
            if run in done:
                continue
            world = World(
                args.task,
                seed=args.seed,
                run=run,
                action_space=args.action_space,
                noise=args.init_pose_noise,
                time_limit_s=args.time_limit,
            )
            row = engine.fly(world, run)
            if row is None:
                break
            if results:
                _write_down(results, row)
    except KeyboardInterrupt:
        pass
    finally:
        far.close()
    return 0


__all__ = ["CAMERAS", "RESULTS", "STEP_S", "TASKS", "Engine", "Faults", "World", "main", "rows_of"]


if __name__ == "__main__":
    raise SystemExit(main())
