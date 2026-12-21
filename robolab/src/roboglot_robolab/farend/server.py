"""The episode's state machine, between the wire and the engine's own thread.

THE CONTRACT (lane B builds this; lane E's world and the RoboLab client call it). An engine owns
its thread and steps its own simulation; it never touches a socket. It says when an episode begins
and ends, and whenever it has nothing left to play it asks for the next targets and stands still
until they come:

    far = FarEnd(engine="world", action_space="abs_ik", step_s=1 / 15, cameras=specs, versions={})
    far.start()                                  # binds, serves on threads of its own
    far.begin(instruction, time_limit_s, run=0)  # on the engine's thread, once per episode
    while not over:
        targets = far.next_targets(state, look, trace)
        if targets is None:                      # the pilot has ended: hold still from here on
            break
        ...                                      # play every row, one control step each
    far.over(state, trace)                       # the engine ended the episode, mid-play or not
    far.close()

`next_targets` first answers the `act` whose targets were just played, with `state` and `trace`,
and then blocks for as long as the pilot thinks, serving each `observe` by calling `look` on this
same thread. `over` answers an `act` still being played with what was played of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .wirecodec import CameraSpec, Look, State, Status

MAX_ACT_STEPS = 60
"""The most control steps one `act` may carry: four seconds at 15 Hz."""


class FarEnd:
    """See the module's docstring for how an engine uses it."""

    def __init__(
        self,
        *,
        engine: str,
        action_space: str,
        step_s: float,
        cameras: Sequence[CameraSpec],
        versions: Mapping[str, str] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        log: Path | None = None,
        max_act_steps: int = MAX_ACT_STEPS,
    ) -> None:
        """`log` is a JSON Lines file of what crossed, one row per request, with the wall time the
        engine stood waiting before each move: where the pilot's thinking time is measured."""
        raise NotImplementedError("lane B")

    @property
    def port(self) -> int:
        """The port it listens on, known once `start` has returned."""
        raise NotImplementedError("lane B")

    def start(self) -> None:
        raise NotImplementedError("lane B")

    def begin(self, instruction: str, time_limit_s: float, *, run: int) -> int:
        """A new episode, whose number this returns."""
        raise NotImplementedError("lane B")

    def next_targets(
        self, state: State, look: Look, trace: np.ndarray | None = None
    ) -> np.ndarray | None:
        """The next rows to play, `(n, 8)`, or None once the pilot has ended its episode. `trace`
        is `(m, STATE_WIDTH)`: the reading after each step of the targets just played."""
        raise NotImplementedError("lane B")

    def over(self, state: State | None = None, trace: np.ndarray | None = None) -> None:
        """The engine ended the episode. How is not asked and not said."""
        raise NotImplementedError("lane B")

    def status(self) -> Status:
        raise NotImplementedError("lane B")

    def close(self) -> None:
        raise NotImplementedError("lane B")
