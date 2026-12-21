"""A small tabletop world, the engine `robolab:mock` runs behind the real far end.

THE CONTRACT (lane E builds this). Run as a program with this folder's parent on the path, never as
a module of Roboglot's, since a simulator's Python loads `farend/` without its parent package:

    PYTHONPATH=<.../src/roboglot_robolab> python -m farend.world

It takes the flags every engine takes, which `evalrun/__init__.py` lists, and `--time-limit S`, the
episode's length in simulated seconds:

    --port 0 --ready-file F --task T --num-runs 1 --run-index-offset 0 --output-dir D
    --action-space abs_ik|joint --init-pose-noise X [YAW_DEG] --seed 0 --farend-log L

Its first line on stdout is one JSON object, `{"port": 54321, "pid": 1234}`, printed once it
listens, and the ready file, where one is named, holds the same, written whole. It ends by itself
after its last episode, or when its stdin closes, so a parent that dies leaves nothing behind.

With `--output-dir` it writes `episode_results.jsonl` there, one row per finished episode in
RoboLab's own keys, with its own verdict, which no message on the wire carries, and it skips the
runs that already have a row, as RoboLab does.

What an episode is, and what in it is like the simulator and what is a simple rule, is `play.py`'s
to say; the things and the tasks are `tabletop.py`'s and the pictures `render.py`'s.
"""

from __future__ import annotations

from collections.abc import Sequence

from .play import CAMERAS, STEP_S, World
from .tabletop import TASKS


def main(argv: Sequence[str] | None = None) -> int:
    raise NotImplementedError("lane E")


__all__ = ["CAMERAS", "STEP_S", "TASKS", "World", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
