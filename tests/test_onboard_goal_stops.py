"""A goal's stops end to end, as `roboglot onboard goal` sends them, on the service's own threads.

`tests/test_front.py` holds a goal's front and its stop rules on one event loop. Here a goal is
given as the service gives it: the real `Service._goal` and `Service._let_go`, on a stand-in
service that holds only the slot and the journal, a real `RunSlot` running the goal on a thread
and an event loop of its own, a real `AgentLoop` on the LeRobot mock arm with its rest pose, and a
socket pair whose far end is the terminal. Every stop crosses threads as it does in the service:
the reader thread, `call_soon_threadsafe`, the run's loop. The ops are the client's own:
`cli._follow_goal` is run against a person's Ctrl-Cs, and what it sent is sent at the moments
they press.

The stand-ins, and how faithful each is: the arm is `LeRobotMock`, the backend the suite folds and
stops everywhere, its last fold slowed by a sleep where a press must land in it, as
`tests/test_loop.py` slows it; the pilot never answers, so only a stop ends the run; the loop is
built as `Service._make_loop` builds a goal's, with the front's answerers and view and
`count_stops=None`, and with the arm's task file in place of the goal's, whose verbs are a
household robot's.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from roboglot import cli
from roboglot.agent.loop import AgentLoop, RunConfig
from roboglot.onboard.brain import RunSlot
from roboglot.onboard.control import Connection
from roboglot.onboard.service import STILL_ENDING, Service
from roboglot.release import FOLD_STOPPED
from roboglot_lerobot import LeRobotAdapter
from roboglot_lerobot.mock import LeRobotMock
from tests.support import HANG_S
from tests.test_loop import ARM_REST, AWAY_PAN, SLOW_FOLD_S, _arm_glot, _events
from tests.test_onboard_brain import robot_file


class NeverAnswers:
    """A pilot that never answers, so only a stop ends the run. `asked` is a thread's event: the
    run is on the slot's thread, and the test on its own."""

    name, llm_id, supports_vision = "stalling", "test", False

    def __init__(self) -> None:
        self.asked = threading.Event()

    async def step(self, system: Any, history: Any, tools: Any) -> Any:
        self.asked.set()
        await asyncio.sleep(HANG_S)
        raise AssertionError("a stop ends this run before its pilot answers")


def slow_last_fold(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """The fold the run ends with made to take `SLOW_FOLD_S`, setting off from `AWAY_PAN`, so a
    fold no press stopped plainly went on; the fold the run opens with is the real one. Returns
    what is set, on a thread's event, as the last fold begins."""
    real = LeRobotMock.go_to_rest
    began = threading.Event()
    folds: list[int] = []

    async def go_to_rest(self: LeRobotMock) -> Any:
        folds.append(1)
        if len(folds) > 1:
            self.joints["shoulder_pan"] = AWAY_PAN
            began.set()
            await asyncio.sleep(SLOW_FOLD_S)
        return await real(self)

    monkeypatch.setattr(LeRobotMock, "go_to_rest", go_to_rest)
    return began


class Goal:
    """One goal given over the service's own wiring, and the terminal's end of its socket."""

    def __init__(self, tmp_path: Path, pilot: Any) -> None:
        self.mock = LeRobotMock(rest_pose=ARM_REST)
        self.journal: list[str] = []
        self.loops: list[AgentLoop] = []
        self.seen: list[dict[str, Any] | None] = []

        def make(_glot: Any, _kind: str, front: Any) -> AgentLoop:
            loop = AgentLoop(
                RunConfig(
                    glot=_arm_glot(),
                    provider=pilot,
                    transport=LeRobotAdapter(self.mock),
                    runs_dir=tmp_path,
                    confirm=front.confirm,
                    decide=front.decide,
                    acknowledge=front.acknowledge,
                    view=front.view,
                    count_stops=None,
                )
            )
            self.loops.append(loop)
            return loop

        self.slot = RunSlot(
            robot_file(), make, safe_verbs=lambda: ["report_state", "stop"], log=self.journal.append
        )
        service = SimpleNamespace(slot=self.slot, log=self.journal.append)
        service._let_go = functools.partial(Service._let_go, service)
        ours, self.theirs = socket.socketpair()
        self.theirs.settimeout(HANG_S)
        self.client = Connection(self.theirs)
        given = Service._goal(service, {"op": "goal", "text": "look"}, Connection(ours))  # type: ignore[arg-type]
        assert given is None, given

    def send(self, op: dict[str, Any]) -> None:
        self.client.send(op)

    def read_until(self, ev: str) -> dict[str, Any] | None:
        """The terminal's lines up to the first `ev`, or None where the service let it go first."""
        while True:
            line = self.client.read()
            self.seen.append(line)
            if line is None or line.get("ev") == ev:
                return line

    def ended(self) -> AgentLoop:
        """The goal's run, once its thread has ended."""
        running = self.slot.running
        assert running is not None and running.thread is not None
        running.thread.join(HANG_S)
        assert not running.thread.is_alive(), "the goal's run never ended"
        (loop,) = self.loops
        return loop

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.slot.stop()
        running = self.slot.running
        if running is not None and running.thread is not None:
            running.thread.join(HANG_S)
        self.client.close()


def what_the_client_sends_for(presses: int) -> list[dict[str, Any]]:
    """The ops `roboglot onboard goal` sends for `presses` Ctrl-Cs made while it reads the goal's
    lines, before the run's end comes (`cli._follow_goal`)."""
    sent: list[dict[str, Any]] = []
    reads: list[Any] = [KeyboardInterrupt] * presses + [
        {"ev": "end", "outcome": "aborted", "reason": "", "exit_code": 1}
    ]

    def read() -> Any:
        item = reads.pop(0)
        if item is KeyboardInterrupt:
            raise KeyboardInterrupt
        return item

    cli._follow_goal(SimpleNamespace(read=read, send=sent.append), yes=False)
    return sent


def test_a_second_ctrl_c_at_the_goals_terminal_stops_the_fold_the_first_one_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C at `roboglot onboard goal` stops the run, and the run's last fold puts the arm
    down, as a person's first press asks. `roboglot onboard goal` sends every Ctrl-C after its
    first with `now`, to be let go at once, and the service let the terminal go and told the run
    nothing, so the fold went on to its pose under the hand that pressed twice, where a person's
    fresh press stops a fold everywhere else: the kill switch's second press, `q`, a team's
    switch. The second Ctrl-C stops the fold now, the record says so, and the terminal is let go
    as it asked. With the fold taking `SLOW_FOLD_S`, a fold this press did not stop went on to its
    pose and fails the test on the sequence, however slow the machine."""
    first, second = what_the_client_sends_for(2)
    assert second.get("now") is True, f"the client's second press is no longer `now`: {second}"
    began = slow_last_fold(monkeypatch)
    pilot = NeverAnswers()
    goal = Goal(tmp_path, pilot)
    try:
        assert pilot.asked.wait(HANG_S), "the goal's run never asked its pilot"
        goal.send(first)
        assert began.wait(HANG_S), "the fold the first Ctrl-C asked for never began"
        goal.send(second)
        assert goal.read_until("end") is None, f"the terminal was not let go: {goal.seen}"
        loop = goal.ended()
        assert goal.mock.sequence[-2:] == ["stop", "close"], (
            f"the second Ctrl-C ({second}) did not stop the fold, which went on to its pose: "
            f"{goal.mock.sequence}"
        )
        notes = [e["text"] for e in _events(loop.run_dir, "note")]
        assert FOLD_STOPPED in notes, notes
        notices = [line.get("text") for line in goal.seen if line and line["ev"] == "notice"]
        assert notices == [STILL_ENDING], goal.seen
    finally:
        goal.close()
