"""The far end of the robolab wire: one episode after another, one pilot at a time, and peers that
lie, stall and vanish while an engine that must never notice stands on the other side.

The engine here is a clock and no world: it plays a row by writing down that it did. The same file
runs under the simulator's own Python, where there is no Roboglot and `farend/` is found by path:
`ROBOGLOT_PY311=<python 3.11 with numpy and pytest>` runs it there too."""

from __future__ import annotations

import ast
import contextlib
import ctypes
import itertools
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.support import HANG_S, until

REPO = Path(__file__).resolve().parents[1]
FAREND = REPO / "robolab" / "src" / "roboglot_robolab" / "farend"

try:
    from roboglot_robolab.farend import server
    from roboglot_robolab.farend import wirecodec as wire
except ModuleNotFoundError:
    # the simulator's Python, where Roboglot is not installed
    sys.path.insert(0, str(FAREND.parent))
    from farend import server  # type: ignore[no-redef]
    from farend import wirecodec as wire  # type: ignore[no-redef]

CAMERAS = (wire.CameraSpec("shoulder", 8, 6), wire.CameraSpec("wrist", 4, 3))
DOWN = (0.7071067811865476, 0.0, 0.7071067811865476, 0.0)


def rows(count: int, at: float = 0.4) -> np.ndarray:
    listed = [[at + 0.01 * i, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0, 0.0] for i in range(count)]
    return np.array(listed, dtype=np.float64).reshape(-1, wire.TARGET_WIDTH)


def picture(spec: Any, shade: int = 7) -> Any:
    rgb = np.full((spec.height, spec.width, 3), shade, dtype=np.uint8)
    rgb[-1, -1] += 1  # with that one pixel it is a picture, and without it plain
    return wire.Camera(
        name=spec.name,
        rgb=rgb,
        depth=np.full((spec.height, spec.width), 0.75, dtype=np.float32),
        k=np.eye(3),
        pose=np.eye(4),
    )


def plain(spec: Any, shade: int = 0) -> Any:
    """What a renderer that has gone black gives, or a camera that is pressed against something."""
    return replace(picture(spec), rgb=np.full((spec.height, spec.width, 3), shade, dtype=np.uint8))


class Engine(threading.Thread):
    """An engine on a thread of its own. `lasts` is how many steps its simulator gives an episode.
    A test holds it in the middle of a play by clearing `go`."""

    def __init__(
        self,
        far: Any,
        *,
        lasts: int = 10_000,
        episodes: int = 1,
        look: Callable[[Sequence[str] | None], Sequence[Any]] | None = None,
        specs: Sequence[Any] = CAMERAS,
    ) -> None:
        super().__init__(name="engine", daemon=True)
        self.far = far
        self.lasts = lasts
        self.episodes = episodes
        self.specs = specs
        self.look = look or self._look
        self.go = threading.Event()
        self.go.set()
        self.playing = threading.Event()
        self.steps = 0
        self.played: list[np.ndarray] = []
        self.looked: list[Any] = []
        self.numbers: list[int] = []
        self.held = 0
        self.failed: BaseException | None = None

    def _look(self, names: Sequence[str] | None) -> list[Any]:
        self.looked.append(names)
        return [picture(s) for s in self.specs if names is None or s.name in names]

    def state(self) -> Any:
        tool = np.array([0.4 + 0.001 * self.steps, 0.0, 0.3, *DOWN])
        return wire.State(self.steps / 15, self.steps, tool, np.full(7, 0.1), 0.0)

    def run(self) -> None:
        try:
            for run in range(self.episodes):
                self._episode(run)
        except BaseException as e:
            self.failed = e

    def _episode(self, run: int) -> None:
        self.steps = 0
        self.numbers.append(self.far.begin("do the thing", 60.0, run=run))
        trace = None
        while self.steps < self.lasts:
            targets = self.far.next_targets(self.state(), self.look, trace)
            if targets is None:
                self.held += 1
                if self.far.status().phase == "closing":
                    return
                self.steps += 1  # the arm holds still and the simulator's clock runs on
                trace = None
                continue
            kept = []
            for row in targets:
                self.playing.set()
                assert self.go.wait(HANG_S)
                self.steps += 1
                self.played.append(row)
                kept.append(self.state().row())
                if self.steps >= self.lasts:
                    break
            self.playing.clear()
            trace = np.array(kept)
        self.far.over(self.state(), trace)

    def done(self) -> None:
        self.join(HANG_S)
        assert not self.is_alive(), "the engine is still standing somewhere"
        if self.failed is not None:
            raise self.failed


def connection(port: int) -> socket.socket:
    """One, asked for again where it is refused. Windows refuses it once the listener's queue is
    full, and a crowd fills that on a machine too busy to take it up as fast as it comes."""
    made: list[socket.socket] = []

    def taken() -> bool:
        with contextlib.suppress(ConnectionRefusedError):
            made.append(socket.create_connection(("127.0.0.1", port), HANG_S))
        return bool(made)

    until(taken, HANG_S, what="the far end took nobody up")
    return made[0]


class Client:
    """The other end, a request at a time over a blocking socket."""

    def __init__(self, port: int, role: str | None = "pilot", who: str = "a test") -> None:
        self.sock = connection(port)
        self.ids = itertools.count(1)
        if role is not None:
            self.welcome = self.ask("hello", wire=wire.WIRE, role=role, who=who)

    def send(self, kind: str, arrays: dict[str, np.ndarray] | None = None, **header: Any) -> int:
        id = next(self.ids)
        self.sock.sendall(wire.encode(kind, id, header, arrays))
        return id

    def read(self) -> Any:
        return wire.receive(self.sock)

    def ask(self, kind: str, arrays: dict[str, np.ndarray] | None = None, **header: Any) -> Any:
        id = self.send(kind, arrays, **header)
        answer = self.read()
        assert answer is not None, f"{kind} was answered by a hangup"
        assert answer.id == id
        return answer

    def act(self, episode: int, targets: np.ndarray) -> Any:
        return self.ask("act", {"targets": targets}, episode=episode)

    def gone(self) -> bool:
        """Whether the other end has hung up, reading what it still had to say."""
        try:
            while self.sock.recv(1 << 16):
                pass
        except ConnectionError:
            pass
        return True

    def close(self) -> None:
        self.sock.close()


def refused(answer: Any, code: str) -> str:
    assert answer.kind == "refused", answer
    assert answer.header["code"] == code, answer.header
    return str(answer.header["why"])


def far_end(**kwargs: Any) -> Any:
    said = {
        "engine": "a clock",
        "action_space": "joint",
        "step_s": 1 / 15,
        "cameras": CAMERAS,
        "versions": {"clock": "1"},
    }
    return server.FarEnd(**{**said, **kwargs})


def threads_of_the_far_end() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("farend")]


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """The far end's threads look up ten times as often and it leaves its peers a shorter word of
    goodbye, so that closing it takes a test no time. Its threads get as long to leave as a busy
    machine needs."""
    monkeypatch.setattr(server, "TICK_S", 0.02)
    monkeypatch.setattr(server, "CLOSING_S", 0.05)
    monkeypatch.setattr(server, "LEAVE_S", HANG_S)


@pytest.fixture
def far(tmp_path: Path) -> Iterator[Any]:
    one = far_end(log=tmp_path / "logs" / "farend.jsonl")
    one.start()
    try:
        yield one
    finally:
        one.close()
        assert threads_of_the_far_end() == [], "a thread outlived the far end"


@pytest.fixture
def engine(far: Any) -> Iterator[Engine]:
    one = Engine(far)
    try:
        yield one
    finally:
        one.go.set()
        far.close()
        if one.is_alive():
            one.done()


@pytest.fixture
def clients() -> Iterator[Callable[..., Client]]:
    made: list[Client] = []

    def connect(port: int, role: str | None = "pilot", who: str = "a test") -> Client:
        made.append(Client(port, role, who))
        return made[-1]

    try:
        yield connect
    finally:
        for client in made:
            client.close()


def running(far: Any) -> None:
    until(lambda: far.status().phase == "running", HANG_S, what="no episode began")


def log_of(tmp_path: Path) -> list[dict[str, Any]]:
    text = (tmp_path / "logs" / "farend.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


# ── one episode ──────────────────────────────────────────────────────────────────────────────


def test_the_welcome_says_what_this_far_end_is(far: Any, clients: Any) -> None:
    welcome = clients(far.port).welcome

    assert welcome.kind == "welcome"
    assert welcome.header["wire"] == wire.WIRE
    assert welcome.header["engine"] == "a clock"
    assert welcome.header["versions"] == {"clock": "1"}
    assert welcome.header["action_space"] == "joint"
    assert welcome.header["step_s"] == pytest.approx(1 / 15)
    assert welcome.header["max_act_steps"] == server.MAX_ACT_STEPS
    assert [wire.CameraSpec(**c) for c in welcome.header["cameras"]] == list(CAMERAS)
    status = wire.Status.from_header(welcome.header["status"])
    assert (status.phase, status.episode, status.pilot) == ("idle", 0, True)


def test_an_episode_is_looked_at_flown_and_ended(far: Any, engine: Engine, clients: Any) -> None:
    pilot = clients(far.port)
    engine.start()
    running(far)

    status = wire.Status.from_header(pilot.ask("status").header)
    assert (status.episode, status.run, status.instruction) == (1, 0, "do the thing")
    assert status.time_limit_s == 60.0

    seen = pilot.ask("observe", episode=1, cameras=None)
    assert seen.kind == "observation"
    cameras = wire.cameras_in(seen)
    assert [c.name for c in cameras] == ["shoulder", "wrist"]
    assert cameras[0].rgb.shape == (6, 8, 3)
    assert cameras[0].depth[0, 0] == 0.75
    assert wire.State.from_row(seen.array("state", (wire.STATE_WIDTH,))).steps == 0

    played = pilot.act(1, rows(5))
    assert played.kind == "played"
    assert (played.header["played"], played.header["over"]) == (5, False)
    trace = played.array("trace", (5, wire.STATE_WIDTH))
    assert [wire.State.from_row(row).steps for row in trace] == [1, 2, 3, 4, 5]
    assert wire.State.from_row(played.array("state", (wire.STATE_WIDTH,))).steps == 5
    np.testing.assert_array_equal(np.array(engine.played), rows(5))

    assert pilot.ask("end", episode=1, why="done").kind == "ended"
    assert far.status().ended_by_pilot


def test_named_cameras_and_none_at_all(far: Any, engine: Engine, clients: Any) -> None:
    pilot = clients(far.port)
    engine.start()
    running(far)

    one = pilot.ask("observe", episode=1, cameras=["wrist", "wrist"])
    assert [c.name for c in wire.cameras_in(one)] == ["wrist"]
    none = pilot.ask("observe", episode=1, cameras=[])
    assert wire.cameras_in(none) == []
    assert set(none.arrays) == {"state"}
    assert engine.looked == [["wrist"]], "the state alone needs no picture"


def test_the_end_of_an_episode_in_the_middle_of_a_move_is_answered(far: Any, clients: Any) -> None:
    engine = Engine(far, lasts=3)
    pilot = clients(far.port)
    engine.start()
    running(far)

    cut_short = pilot.act(1, rows(8))

    assert (cut_short.header["played"], cut_short.header["over"]) == (3, True)
    assert len(cut_short.array("trace", (None, wire.STATE_WIDTH))) == 3
    engine.done()
    assert far.status().phase == "over"
    assert "episode 1 is over" in refused(pilot.act(1, rows(1)), "episode_over")


def test_an_engine_that_lost_its_last_reading_says_so_in_numbers(far: Any, clients: Any) -> None:
    pilot = clients(far.port)
    far.begin("do the thing", 60.0, run=0)
    state = wire.State(0.0, 0, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)
    act = pilot.send("act", {"targets": rows(4)}, episode=1)
    assert far.next_targets(state, lambda names: ()) is not None

    far.over()

    answer = pilot.read()
    assert (answer.id, answer.kind, answer.header["over"]) == (act, "played", True)
    assert answer.header["played"] == 0
    last = wire.State.from_row(answer.array("state", (wire.STATE_WIDTH,)))
    assert last.steps == 0
    assert not last.readable, "a reading nobody took is not passed off as one"


def test_what_is_asked_during_a_move_waits_for_its_end(
    far: Any, engine: Engine, clients: Any
) -> None:
    pilot, watcher = clients(far.port), clients(far.port, "watch")
    engine.go.clear()
    engine.start()
    running(far)
    act = pilot.send("act", {"targets": rows(2)}, episode=1)
    assert engine.playing.wait(HANG_S)

    look = pilot.send("observe", episode=1, cameras=[])
    status = pilot.ask("status")
    assert status.kind == "status", "the status is answered while the move is played"
    assert status.header["waiting"] is False
    assert watcher.ask("status").header["waiting"] is False
    engine.go.set()

    assert [(m.id, m.kind) for m in (pilot.read(), pilot.read())] == [
        (act, "played"),
        (look, "observation"),
    ]
    until(lambda: far.status().waiting, HANG_S, what="the engine never waited again")


def test_the_status_is_answered_while_a_picture_is_taken(far: Any, clients: Any) -> None:
    taking, taken = threading.Event(), threading.Event()

    def slow(names: Any) -> list[Any]:
        taking.set()
        assert taken.wait(HANG_S)
        return []

    engine = Engine(far, look=slow)
    pilot = clients(far.port)
    engine.start()
    running(far)
    look = pilot.send("observe", episode=1, cameras=None)
    try:
        assert taking.wait(HANG_S)
        assert pilot.ask("status").header["waiting"] is True
    finally:
        taken.set()
    assert pilot.read().id == look
    far.close()
    engine.done()


# ── the end, and between two episodes ────────────────────────────────────────────────────────


def test_after_the_pilots_end_the_engine_never_waits_again(far: Any, clients: Any) -> None:
    engine = Engine(far, lasts=40)
    pilot = clients(far.port)
    engine.start()
    running(far)
    engine.go.clear()
    act = pilot.send("act", {"targets": rows(2)}, episode=1)
    assert engine.playing.wait(HANG_S)
    end = pilot.send("end", episode=1, why="finished")
    late = [pilot.send("act", {"targets": rows(1)}, episode=1) for _ in range(2)]
    engine.go.set()

    answers = {m.id: m for m in (pilot.read() for _ in range(4))}

    assert answers[act].kind == "played"
    assert answers[end].kind == "ended"
    for id in late:
        refused(answers[id], "episode_over")
    engine.done()
    assert engine.held == 38, "None at once, for every step the simulator still had to give"
    assert len(engine.played) == 2
    status = far.status()
    assert (status.phase, status.ended_by_pilot) == ("over", True)


def test_a_step_nothing_is_asked_at_is_counted_and_changes_nothing_else(
    far: Any, clients: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a move, and in a hold of 300 steps after the pilot's end. Whoever watches knows by it
    that the engine is at work, and to the pilot the episode is as over as it was."""
    monkeypatch.setattr(server, "SEAT_S", 0.05)
    pilot, watcher = clients(far.port), clients(far.port, "watch")

    def at(steps: int) -> Any:
        return wire.State(steps / 15, steps, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)

    def status() -> Any:
        return wire.Status.from_header(watcher.ask("status").header)

    far.begin("do the thing", 60.0, run=0)
    act = pilot.send("act", {"targets": rows(3)}, episode=1)
    assert len(far.next_targets(at(0), lambda names: ())) == 3
    asked = status()
    assert (asked.steps, asked.phase, asked.pilot, asked.waiting) == (0, "running", True, False)
    for steps in (1, 2, 3):
        far.stepped(at(steps))
        assert status() == replace(asked, steps=steps, t=steps / 15)

    pilot.send("end", episode=1, why="finished")
    trace = np.array([at(steps).row() for steps in (1, 2, 3)])
    assert far.next_targets(at(3), lambda names: (), trace) is None
    played, ended = pilot.read(), pilot.read()
    assert (played.id, played.header["played"], ended.kind) == (act, 3, "ended")
    ended = status()
    assert (ended.steps, ended.phase, ended.ended_by_pilot) == (3, "running", True)
    for steps in range(4, 304):
        far.stepped(at(steps))
        if steps % 50 == 0:
            assert status() == replace(ended, steps=steps, t=steps / 15)
    assert "ended this episode" in refused(pilot.act(1, rows(1)), "episode_over")
    assert "ended this episode" in refused(
        pilot.ask("observe", episode=1, cameras=None), "episode_over"
    )
    assert "a test" in refused(clients(far.port).welcome, "busy")

    far.over(at(304))

    over = log_of(tmp_path)[-1]
    assert (over["kind"], over["steps"], over["held"]) == ("over", 304, 301)


def test_what_no_llm_asked_for_is_told_apart_in_the_log_and_in_the_status(
    far: Any, clients: Any, tmp_path: Path
) -> None:
    """The second for which the arm is held still as an episode begins. Whoever took its steps for
    the pilot's would count an episode as flown in which no LLM has said a word. So they are told
    apart at every one of them, and by what was played and not by what was asked for."""
    pilot, watcher = clients(far.port), clients(far.port, "watch")

    def at(steps: int) -> Any:
        return wire.State(steps / 15, steps, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)

    def trace(*steps: int) -> np.ndarray:
        return np.array([at(one).row() for one in steps])

    def counted() -> tuple[int, int]:
        said = wire.Status.from_header(watcher.ask("status").header)
        return said.steps, said.unasked

    far.begin("do the thing", 60.0, run=0)
    pilot.send("act", {"targets": rows(3)}, episode=1, why="settling")
    pilot.send("act", {"targets": rows(4)}, episode=1)
    assert len(far.next_targets(at(0), lambda names: ())) == 3
    for steps in (1, 2):
        far.stepped(at(steps))
        assert counted() == (steps, steps)
    assert len(far.next_targets(at(3), lambda names: (), trace(1, 2, 3))) == 4
    assert counted() == (3, 3)
    far.stepped(at(4))
    assert counted() == (4, 3)
    far.over(at(5), trace(4, 5))
    assert counted() == (5, 3)

    far.begin("do the thing", 60.0, run=1)
    assert counted() == (0, 0)
    pilot.send("act", {"targets": rows(3)}, episode=2, why="settling")
    assert len(far.next_targets(at(0), lambda names: ())) == 3
    far.over(at(2), trace(1, 2))
    assert counted() == (2, 2)

    acts = [row for row in log_of(tmp_path) if row["kind"] == "act"]
    assert [(row.get("why"), row["asked"], row["played"]) for row in acts] == [
        ("settling", 3, 3),
        (None, 4, 2),
        ("settling", 3, 2),
    ]


def test_the_status_of_an_engine_that_hangs_stands_still_however_long(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(monkeypatch)
    watcher = clients(far.port, "watch")
    state = wire.State(0.0, 0, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)
    far.begin("do the thing", 60.0, run=0)
    pilot = clients(far.port)
    pilot.send("end", episode=1)
    assert far.next_targets(state, lambda names: ()) is None
    far.stepped(replace(state, t=1 / 15, steps=1))
    before = watcher.ask("status").header

    clock.now += 3600.0
    clock.looked_at_by("farend accept")

    assert (before["steps"], before["waiting"]) == (1, False)
    assert watcher.ask("status").header == before


def test_a_step_outside_an_episode_is_refused_and_one_as_it_closes_is_not(far: Any) -> None:
    state = wire.State(0.1, 1, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)
    with pytest.raises(RuntimeError, match="no episode is running"):
        far.stepped(state)
    far.begin("do the thing", 60.0, run=0)
    far.over()
    with pytest.raises(RuntimeError, match="no episode is running"):
        far.stepped(state)
    far.begin("do the thing", 60.0, run=1)
    far.close()
    far.stepped(state)
    assert (far.status().phase, far.status().steps) == ("closing", 1)


def test_an_end_said_twice_is_an_end(far: Any, clients: Any) -> None:
    pilot = clients(far.port)
    far.begin("do the thing", 60.0, run=0)
    pilot.send("end", episode=1)
    state = wire.State(0.0, 0, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)
    assert far.next_targets(state, lambda names: ()) is None
    assert pilot.read().kind == "ended"

    assert pilot.ask("end", episode=1, why="again").kind == "ended"
    assert "ended this episode" in refused(pilot.act(1, rows(1)), "episode_over")
    refused(pilot.ask("observe", episode=1, cameras=None), "episode_over")
    assert far.next_targets(state, lambda names: ()) is None

    assert far.begin("do another thing", 30.0, run=1) == 2
    status = far.status()
    assert (status.phase, status.episode, status.ended_by_pilot) == ("running", 2, False)


def test_a_move_meant_for_one_episode_never_lands_in_another(far: Any, clients: Any) -> None:
    engine = Engine(far, lasts=4, episodes=2)
    pilot = clients(far.port)
    assert "no episode has begun" in refused(pilot.act(1, rows(1)), "no_episode")
    refused(pilot.ask("end", episode=0), "no_episode")
    engine.start()
    running(far)

    assert "has not begun" in refused(pilot.act(2, rows(1)), "episode_over")
    assert pilot.act(1, rows(4)).header["over"] is True
    until(lambda: far.status().episode == 2, HANG_S, what="the second episode never began")
    assert "episode 1 is over" in refused(pilot.act(1, rows(1)), "episode_over")
    refused(pilot.ask("end", episode=1), "episode_over")
    assert pilot.act(2, rows(4)).header["over"] is True

    engine.done()
    assert engine.numbers == [1, 2]
    assert len(engine.played) == 8


def test_what_still_waits_when_the_episode_ends_is_refused_in_words(far: Any, clients: Any) -> None:
    engine = Engine(far, lasts=1)
    engine.go.clear()
    pilot = clients(far.port)
    engine.start()
    running(far)
    act = pilot.send("act", {"targets": rows(1)}, episode=1)
    assert engine.playing.wait(HANG_S)
    look = pilot.send("observe", episode=1, cameras=None)
    pilot.ask("status")  # the reader has taken the look up by now
    engine.go.set()

    first, second = pilot.read(), pilot.read()

    assert (first.id, first.kind) == (act, "played")
    assert second.id == look
    refused(second, "episode_over")
    engine.done()
    assert engine.looked == []


def test_an_episode_that_was_never_said_to_be_over_is_over_when_the_next_begins(
    far: Any, tmp_path: Path
) -> None:
    far.over()  # before any episode there is nothing to end
    far.begin("one", 10.0, run=0)
    far.begin("two", 10.0, run=1)
    far.over()
    far.over()
    assert [(r["kind"], r["episode"]) for r in log_of(tmp_path)] == [
        ("begin", 1),
        ("over", 1),
        ("begin", 2),
        ("over", 2),
    ]
    with pytest.raises(RuntimeError, match="begin"):
        far.next_targets(
            wire.State(0.0, 0, np.zeros(7), np.zeros(7), 0.0),
            lambda names: (),
        )


# ── the pilot's seat ─────────────────────────────────────────────────────────────────────────


def test_a_second_pilot_is_refused_and_takes_the_seat_once_it_is_free(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "SEAT_S", 0.0)
    first = clients(far.port, who="the first")
    second = clients(far.port)

    assert "the first" in refused(second.welcome, "busy")

    first.close()
    until(lambda: not far.status().pilot, HANG_S, what="the seat never came free")
    assert second.ask("hello", wire=wire.WIRE, role="pilot", who="the second").kind == "welcome"


def test_a_pilot_that_comes_back_at_once_waits_for_its_own_seat(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "SEAT_S", HANG_S)
    for _ in range(5):
        pilot = clients(far.port)
        assert pilot.welcome.kind == "welcome"
        pilot.close()


def test_the_next_pilot_takes_over_the_episode_of_one_that_hung_up(
    far: Any, engine: Engine, clients: Any, tmp_path: Path
) -> None:
    first = clients(far.port, who="the first")
    engine.go.clear()
    engine.start()
    running(far)
    first.send("act", {"targets": rows(3)}, episode=1)
    assert engine.playing.wait(HANG_S)
    first.send("act", {"targets": rows(5, at=0.6)}, episode=1)
    first.ask("status")
    first.close()

    second = clients(far.port, who="the second")
    assert second.welcome.header["status"]["episode"] == 1
    engine.go.set()
    answer = second.act(1, rows(2, at=0.2))

    assert answer.header["played"] == 2
    np.testing.assert_array_equal(
        np.array(engine.played),
        np.concatenate((rows(3), rows(2, at=0.2))),
        err_msg="what was in the air is played out, and what only waited is forgotten",
    )
    acts = [r for r in log_of(tmp_path) if r["kind"] == "act"]
    assert [(r["who"], r["dropped"], r["played"]) for r in acts[:1]] == [("the first", True, 3)]


def test_an_end_holds_though_its_pilot_hung_up_before_the_answer(far: Any, clients: Any) -> None:
    engine = Engine(far, lasts=12)
    pilot = clients(far.port)
    engine.go.clear()
    engine.start()
    running(far)
    pilot.send("act", {"targets": rows(2)}, episode=1)
    assert engine.playing.wait(HANG_S)
    pilot.send("end", episode=1, why="the session is over")
    pilot.close()
    until(lambda: not far.status().pilot, HANG_S, what="the seat never came free")
    engine.go.set()

    engine.done()

    assert len(engine.played) == 2
    assert far.status().ended_by_pilot


def test_a_watcher_watches(far: Any, engine: Engine, clients: Any) -> None:
    engine.start()
    running(far)
    watcher = clients(far.port, "watch")
    assert watcher.welcome.kind == "welcome"
    assert watcher.welcome.header["status"]["pilot"] is False

    for kind, arrays in (("act", {"targets": rows(1)}), ("observe", None), ("end", None)):
        assert kind in refused(watcher.ask(kind, arrays, episode=1), "role")
    refused(watcher.ask("hello", wire=wire.WIRE, role="pilot"), "bad_request")
    refused(watcher.ask("reset", episode=1), "bad_request")

    assert watcher.ask("status").header["ended_by_pilot"] is False
    assert engine.played == [] and engine.looked == []
    assert clients(far.port).act(1, rows(1)).kind == "played", "and the seat was free all along"


# ── what a request is held to ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("targets", "words"),
    [
        (rows(0), "1 to 60 steps"),
        (rows(61), "1 to 60 steps"),
        (np.full((2, 8), np.nan), "not a number"),
        (np.full((2, 8), 1e300), "larger than"),
        (np.zeros((2, 7)), "shape"),
        (np.zeros(8), "shape"),
        (np.zeros((2, 8), dtype=np.float32), "float32"),
    ],
)
def test_an_act_that_is_none_is_refused_and_the_next_is_played(
    far: Any, engine: Engine, clients: Any, targets: np.ndarray, words: str
) -> None:
    pilot = clients(far.port)
    engine.start()
    running(far)

    assert words in refused(pilot.act(1, targets), "bad_request")

    assert pilot.act(1, rows(1)).header["played"] == 1
    assert len(engine.played) == 1


@pytest.mark.parametrize("space", ["joint", "abs_ik"])
def test_a_pose_has_to_have_a_rotation_and_joints_are_none(clients: Any, space: str) -> None:
    """The same numbers are two poses, the second turned by no rotation, or two sets of joints."""
    far = far_end(action_space=space)
    far.start()
    engine = Engine(far)
    sent = np.array([[0.4, 0, 0.3, *DOWN, 0], [0.4, 0, 0.3, 0.9, 0, 0, 0, 0]])
    try:
        engine.start()
        running(far)
        pilot = clients(far.port)
        if space == "abs_ik":
            assert "target 1's rotation" in refused(pilot.act(1, sent), "bad_request")
            sent = sent[:1]
        assert pilot.act(1, sent).header["played"] == len(sent)
        np.testing.assert_array_equal(np.array(engine.played), sent)
    finally:
        far.close()
        engine.done()


def test_a_request_that_is_half_a_request_is_refused_in_words(
    far: Any, engine: Engine, clients: Any
) -> None:
    pilot = clients(far.port)
    engine.start()
    running(far)

    assert "names the episode" in refused(pilot.ask("observe"), "bad_request")
    refused(pilot.ask("observe", episode=True), "bad_request")
    refused(pilot.ask("observe", episode="1"), "bad_request")
    refused(pilot.ask("observe", episode=1, cameras="shoulder"), "bad_request")
    refused(pilot.ask("observe", episode=1, cameras=[1]), "bad_request")
    why = refused(pilot.ask("observe", episode=1, cameras=["ceiling"]), "bad_request")
    assert "ceiling" in why and "shoulder, wrist" in why
    assert "targets" in refused(pilot.ask("act", episode=1), "bad_request")
    refused(pilot.ask("teleport", episode=1), "bad_request")

    assert pilot.act(1, rows(1)).kind == "played"


class Eyes:
    """An engine's `look` that has a picture to give while `open` is true."""

    def __init__(self) -> None:
        self.open = False

    def __call__(self, names: Any) -> list[Any]:
        if not self.open:
            raise RuntimeError("the renderer has nothing")
        return [picture(spec) for spec in CAMERAS]


def test_a_picture_that_cannot_be_taken_costs_the_look_and_not_the_episode(
    far: Any, clients: Any, tmp_path: Path
) -> None:
    eyes = Eyes()
    engine = Engine(far, look=eyes)
    pilot = clients(far.port)
    engine.start()
    running(far)

    def look(*, opened: bool) -> Any:
        eyes.open = opened
        return pilot.ask("observe", episode=1, cameras=None)

    for _ in range(2):
        for _ in range(server.FAILED_LOOKS - 1):
            why = refused(look(opened=False), "bad_request")
            assert why.startswith("no picture: ") and "the renderer has nothing" in why
        assert pilot.act(1, rows(1)).header["played"] == 1
        assert look(opened=True).kind == "observation", "and one that is there is one again"
    pilot.send("end", episode=1)
    assert pilot.read().kind == "ended"
    far.close()
    engine.done()
    looks = [r for r in log_of(tmp_path) if r["kind"] == "observe"]
    assert "the renderer has nothing" in looks[0]["failed"]
    assert "failed" not in looks[2]


@pytest.mark.parametrize("in_one_episode", [True, False], ids=["in one", "over two"])
def test_an_engine_with_no_picture_to_give_is_told_to_end(
    far: Any, clients: Any, tmp_path: Path, in_one_episode: bool
) -> None:
    """It could step on for ever, and every episode in it would be judged as if it had been seen.
    To ask for the arm's reading alone is no look, and neither helps nor harms."""
    engine = Engine(far, look=Eyes(), lasts=1, episodes=2)
    pilot = clients(far.port)
    engine.start()
    running(far)
    refused(pilot.ask("observe", episode=1, cameras=None), "bad_request")
    episode = 1
    if not in_one_episode:
        assert pilot.act(1, rows(1)).header["over"] is True
        until(lambda: far.status().episode == 2, HANG_S, what="the second episode never began")
        episode = 2
    refused(pilot.ask("observe", episode=episode, cameras=["wrist"]), "bad_request")
    assert pilot.ask("observe", episode=episode, cameras=[]).kind == "observation"
    assert engine.is_alive()

    last = refused(pilot.ask("observe", episode=episode, cameras=None), "bad_request")

    assert "the renderer has nothing" in last, "the pilot is told that one failed too"
    with pytest.raises(RuntimeError, match=r"no picture at 3 looks in a row.*nothing"):
        engine.done()
    assert len([r for r in log_of(tmp_path) if "failed" in r]) == server.FAILED_LOOKS


def test_an_episode_its_pilot_ended_blind_is_not_one_to_judge(far: Any, clients: Any) -> None:
    """A pilot that sees nothing gives up sooner than the looks run out."""
    engine = Engine(far, look=Eyes())
    pilot = clients(far.port)
    engine.start()
    running(far)
    refused(pilot.ask("observe", episode=1, cameras=None), "bad_request")

    assert pilot.ask("end", episode=1, why="I see nothing").kind == "ended"

    with pytest.raises(RuntimeError, match="not one to judge"):
        engine.done()


@pytest.mark.parametrize("shades", [(0, 0), (9, 200)], ids=["both black", "each its own"])
def test_pictures_that_are_each_one_single_colour_are_a_failed_look(
    far: Any, clients: Any, tmp_path: Path, shades: tuple[int, int]
) -> None:
    """A renderer that goes black raises nothing, and every episode after that would be judged as
    if it had been seen."""
    engine = Engine(far, look=lambda _: [plain(*of) for of in zip(CAMERAS, shades, strict=True)])
    pilot = clients(far.port)
    engine.start()
    running(far)

    for _ in range(server.FAILED_LOOKS):
        why = refused(pilot.ask("observe", episode=1, cameras=None), "bad_request")
        assert why.startswith("no picture: ")
        assert "each of the 2 pictures is one single colour" in why

    with pytest.raises(RuntimeError, match=r"no picture at 3 looks in a row.*one single colour"):
        engine.done()
    looks = [r for r in log_of(tmp_path) if r["kind"] == "observe"]
    assert [r["cameras"] for r in looks] == [[]] * server.FAILED_LOOKS
    assert all("one single colour" in r["failed"] for r in looks)


def test_one_camera_alone_never_fails_a_look(far: Any, clients: Any) -> None:
    """A hand pressed against a surface may see one colour. That picture is given like any other,
    and it says nothing of the renderer: after a failed look it is no good one either."""
    pressed = {"wrist"}

    def look(names: Any) -> list[Any]:
        wanted = [spec for spec in CAMERAS if names is None or spec.name in names]
        return [plain(spec) if spec.name in pressed else picture(spec) for spec in wanted]

    engine = Engine(far, look=look)
    pilot = clients(far.port)
    engine.start()
    running(far)

    def sees(names: Any) -> list[str]:
        seen = pilot.ask("observe", episode=1, cameras=names)
        return [camera.name for camera in wire.cameras_in(seen)]

    for _ in range(server.FAILED_LOOKS):
        assert sees(["wrist"]) == ["wrist"]
    assert sees(None) == ["shoulder", "wrist"], "beside a picture of something"

    pressed.add("shoulder")
    for _ in range(server.FAILED_LOOKS - 1):
        refused(pilot.ask("observe", episode=1, cameras=None), "bad_request")
        assert sees(["wrist"]) == ["wrist"]
    assert engine.is_alive()
    refused(pilot.ask("observe", episode=1, cameras=None), "bad_request")
    with pytest.raises(RuntimeError, match="no picture at 3 looks in a row"):
        engine.done()


@pytest.mark.parametrize("high", [1, 40, 41, 95])
def test_one_pixel_that_differs_makes_it_a_picture(high: int) -> None:
    rgb = np.full((high, 5, 3), (1, 2, 3), dtype=np.uint8)
    assert server._one_colour(rgb)
    for at in itertools.product((0, -1), (0, -1), range(3)):
        other = rgb.copy()
        other[at] += 1
        assert not server._one_colour(other), at


# ── peers that are none ──────────────────────────────────────────────────────────────────────


def lie(header: bytes, payload: bytes = b"", *, says: tuple[int, int] | None = None) -> bytes:
    sizes = says or (len(header), len(payload))
    return wire.HEAD.pack(wire.MAGIC, *sizes) + header + payload


HOSTILE = {
    "a web page": b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n\r\n",
    "nothing but zeros": bytes(64),
    "a header longer than the wire takes": lie(b"", says=(2**31, 0)),
    "a payload longer than the wire takes": lie(b"{}", says=(2, 2**32 - 1)),
    "a payload longer than a request": lie(b"{}", says=(2, 32 * 1024 * 1024)),
    "a header that is not JSON": lie(b"\xff\xfe\x00"),
    "a header that is a list": lie(b"[1,2]"),
    "a header nested without end": lie(b"[" * 100_000),
    "a header with no id": lie(b'{"kind":"status"}'),
    "arrays past the payload": lie(
        b'{"kind":"status","id":1,"arrays":[{"name":"x","dtype":"f8","shape":[9]}]}'
    ),
    "a payload no array claims": lie(b'{"kind":"status","id":1}', b"spare"),
    "an array of objects": lie(
        b'{"kind":"status","id":1,"arrays":[{"name":"x","dtype":"O","shape":[1]}]}'
    ),
}


@pytest.mark.parametrize("greeted", [False, True], ids=["before hello", "after it"])
@pytest.mark.parametrize("bytes_sent", HOSTILE.values(), ids=HOSTILE.keys())
def test_bytes_that_are_not_this_wire_end_their_own_connection(
    far: Any, engine: Engine, clients: Any, bytes_sent: bytes, greeted: bool
) -> None:
    engine.start()
    running(far)
    hostile = clients(far.port, "pilot" if greeted else None)

    with contextlib.suppress(ConnectionError):
        hostile.sock.sendall(bytes_sent)

    assert hostile.gone()
    pilot = clients(far.port)
    assert pilot.act(1, rows(2)).header["played"] == 2


@pytest.mark.parametrize("said", [{"wire": 2}, {"wire": True}, {"wire": "1"}, {}])
def test_another_version_of_the_wire_is_told_so_and_let_go(
    far: Any, clients: Any, said: dict[str, Any]
) -> None:
    other = clients(far.port, None)
    why = refused(other.ask("hello", role="pilot", who="old", **said), "wire")
    assert "one checkout" in why
    assert other.gone()


def test_a_connection_begins_with_hello(far: Any, clients: Any) -> None:
    hasty = clients(far.port, None)
    assert "begins with hello" in refused(hasty.ask("status"), "wire")
    assert hasty.gone()


def test_half_a_message_and_then_silence_frees_the_seat(
    far: Any, engine: Engine, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.start()
    running(far)
    slow = clients(far.port)
    monkeypatch.setattr(server, "MESSAGE_S", 0.05)
    whole = wire.encode("act", 9, {"episode": 1}, {"targets": rows(4)})

    slow.sock.sendall(whole[:-40])

    assert "had not all arrived" in refused(slow.read(), "bad_request")
    assert slow.gone()
    monkeypatch.undo()
    assert clients(far.port).act(1, rows(1)).header["played"] == 1
    assert len(engine.played) == 1, "none of the half message was played"


def test_a_message_that_drips_is_held_to_the_same_deadline(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(monkeypatch)
    drip = clients(far.port)
    whole = wire.encode("status", 5)
    drip.sock.sendall(whole[:4])
    clock.looked_at_by("farend peer 1")

    clock.now += server.MESSAGE_S + 1
    with contextlib.suppress(ConnectionError):
        drip.sock.sendall(whole[4:5])

    assert "had not all arrived" in refused(drip.read(), "bad_request")


class Clock:
    """The far end's own clock, which passes when a test says so."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        self.reads: Counter[str] = Counter()
        monkeypatch.setattr(
            server,
            "time",
            SimpleNamespace(monotonic=self._read, time=self._wall, sleep=time.sleep),
        )

    def _read(self) -> float:
        self.reads[threading.current_thread().name] += 1
        return self.now

    def _wall(self) -> float:
        return 1_700_000_000.0 + self.now

    def looked_at_by(self, thread: str) -> None:
        """Returns once that thread waits: it has set its deadline and looked at it since."""
        seen = self.reads[thread]
        until(lambda: self.reads[thread] > seen + 3, HANG_S, what=f"{thread} never looked at it")


def test_a_connection_that_has_said_hello_may_idle_for_ever(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(monkeypatch)
    watcher, silent = clients(far.port, "watch"), clients(far.port, None)
    clock.looked_at_by("farend peer 1")
    clock.looked_at_by("farend peer 2")

    clock.now += 1e6

    assert "no hello" in refused(silent.read(), "bad_request")
    assert silent.gone()
    assert watcher.ask("status").header["phase"] == "idle"


def test_what_arrived_while_the_process_stood_still_is_read_though_its_time_is_up(
    far: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "MESSAGE_S", -1.0)
    here, there = socket.socketpair()
    with here, there:
        here.settimeout(HANG_S)
        there.sendall(wire.encode("hello", 1, {"wire": wire.WIRE, "role": "watch", "who": "me"}))
        assert far._read(server._Peer(here, 1), -1.0).header["who"] == "me"


def test_the_log_says_how_long_a_library_kept_this_end_from_its_turn(
    far: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One that holds Python's lock, as Isaac Sim's may while it loads a scene."""
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(500)
    else:
        ctypes.PyDLL(None).usleep(500_000)
    far.begin("do the thing", 60.0, run=0)
    far.over()
    clock = Clock(monkeypatch)
    far.begin("do the thing", 60.0, run=1)
    clock.now += 7.0
    far.over()
    far.begin("do the thing", 60.0, run=2)
    begun, _, _, over, after = log_of(tmp_path)
    assert 0.4 < begun["stalled_s"] < HANG_S
    assert over["stalled_s"] == pytest.approx(7.0 - server.TICK_S)
    assert after["stalled_s"] == 0.0, "it has been said already"


def test_a_pilot_that_never_reads_its_answers_stops_nothing_but_itself(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(monkeypatch)
    big = wire.CameraSpec("shoulder", 1280, 720)
    engine = Engine(far, specs=[big])
    engine.start()
    running(far)
    deaf, watcher = clients(far.port, who="deaf"), clients(far.port, "watch")

    for _ in range(server.MAX_OWED):
        deaf.send("observe", episode=1, cameras=None)
    until(lambda: len(engine.looked) == server.MAX_OWED, HANG_S, what="the engine stood still")
    assert watcher.ask("status").header["waiting"] is True, "the engine is done with all of them"
    clock.looked_at_by("farend peer 1 out")
    assert far.status().pilot

    clock.now += server.ANSWER_S + 1

    until(lambda: not far.status().pilot, HANG_S, what="the deaf one kept the seat")
    assert clients(far.port).act(1, rows(1)).header["played"] == 1
    far.close()
    engine.done()


def test_what_a_pilot_may_leave_waiting_is_bounded(far: Any, engine: Engine, clients: Any) -> None:
    pilot = clients(far.port)
    engine.go.clear()
    engine.start()
    running(far)
    pilot.send("act", {"targets": rows(1)}, episode=1)
    assert engine.playing.wait(HANG_S)

    asked = [pilot.send("observe", episode=1, cameras=[]) for _ in range(server.MAX_OWED + 3)]

    for id in asked[server.MAX_OWED - 1 :]:
        answer = pilot.read()
        assert answer.id == id
        assert "waiting already" in refused(answer, "bad_request")
    engine.go.set()
    assert [pilot.read().kind for _ in range(server.MAX_OWED)] == [
        "played",
        *["observation"] * (server.MAX_OWED - 1),
    ]
    assert pilot.ask("observe", episode=1, cameras=[]).kind == "observation", "and room again"


@pytest.fixture
def _room_for_sockets() -> Iterator[None]:
    """macOS starts a process with 256 file descriptors, and one test here opens more."""
    try:
        import resource
    except ImportError:
        yield
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 2048 if hard == resource.RLIM_INFINITY else min(2048, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.usefixtures("_room_for_sockets")
def test_two_hundred_connections_and_the_pilot_still_flies(
    far: Any, engine: Engine, clients: Any
) -> None:
    engine.start()
    running(far)
    crowd = [connection(far.port) for _ in range(200)]
    try:
        for i, sock in enumerate(crowd):
            with contextlib.suppress(OSError):
                if i % 4 == 1:
                    sock.sendall(b"GET / HTTP/1.1\r\n")
                elif i % 4 == 2:
                    sock.sendall(wire.encode("hello", 1, {"wire": 1, "role": "watch"}))
                elif i % 4 == 3:
                    sock.sendall(wire.HEAD.pack(wire.MAGIC, 90, 0) + b"{")

        pilot = clients(far.port)

        assert pilot.welcome.kind == "welcome"
        assert pilot.act(1, rows(3)).header["played"] == 3
        assert len(threads_of_the_far_end()) <= 2 * server.MAX_CONNECTIONS
        pilot.close()
    finally:
        for sock in crowd:
            sock.close()
    until(
        lambda: threads_of_the_far_end() == ["farend accept"],
        HANG_S,
        what="the crowd's threads never went",
    )


def test_a_full_house_refuses_in_words_and_lets_a_pilot_in(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "MAX_CONNECTIONS", 4)
    monkeypatch.setattr(server, "MAX_WATCHERS", 3)
    for _ in range(3):
        assert clients(far.port, "watch").welcome.kind == "welcome"
    fourth = clients(far.port, "watch")
    assert "watching already" in refused(fourth.welcome, "busy")

    pilot = clients(far.port)  # takes the place of the one that was refused

    assert pilot.welcome.kind == "welcome"
    assert fourth.gone()
    assert "open already" in refused(clients(far.port, None).read(), "busy")


def test_noise_of_every_kind_leaves_the_engine_flying(
    far: Any, engine: Engine, clients: Any
) -> None:
    engine.start()
    running(far)
    noise = random.Random(20261221)
    whole = wire.encode("act", 1, {"episode": 1}, {"targets": rows(3)})
    for i in range(60):
        peer = clients(far.port, "watch" if i % 2 else None)
        broken = bytearray(whole)
        for _ in range(noise.randint(1, 6)):
            broken[noise.randrange(len(broken))] = noise.randrange(256)
        with contextlib.suppress(OSError):
            peer.sock.sendall(bytes(broken[: noise.randint(1, len(broken))]))
        peer.close()

    assert clients(far.port).act(1, rows(2)).header["played"] == 2
    assert len(engine.played) == 2


# ── the far end's own end ────────────────────────────────────────────────────────────────────


def test_a_waiting_pilot_hears_that_the_engine_is_closing(
    far: Any, clients: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "CLOSING_S", HANG_S)
    pilot = clients(far.port)
    closer = threading.Thread(target=far.close, daemon=True)
    closer.start()
    until(lambda: far.status().phase == "closing", HANG_S, what="it never said so")

    assert pilot.ask("status").header["phase"] == "closing"
    refused(pilot.act(1, rows(1)), "closing")
    assert closer.is_alive(), "it waits for the pilot to have heard"
    pilot.close()

    closer.join(HANG_S / 2)
    assert not closer.is_alive(), "and no longer than that"
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", far.port), 1.0)


def test_closing_lets_an_engine_that_waits_go(far: Any, clients: Any) -> None:
    engine = Engine(far)
    pilot = clients(far.port)
    engine.start()
    until(lambda: far.status().waiting, HANG_S, what="the engine never waited")

    far.close()
    far.close()

    engine.done()
    assert engine.held == 1
    assert pilot.gone()
    assert threads_of_the_far_end() == []
    with pytest.raises(RuntimeError, match="closed"):
        far.begin("one more", 10.0, run=1)


def test_closing_in_the_middle_of_a_move_answers_it(far: Any, clients: Any) -> None:
    engine = Engine(far)
    engine.go.clear()
    pilot = clients(far.port)
    engine.start()
    running(far)
    act = pilot.send("act", {"targets": rows(2)}, episode=1)
    assert engine.playing.wait(HANG_S)

    far.close()

    answer = pilot.read()
    assert answer.id == act
    refused(answer, "closing")
    engine.go.set()
    engine.done()


def test_a_far_end_that_never_started_closes(tmp_path: Path) -> None:
    far = far_end(log=tmp_path / "never.jsonl")
    with pytest.raises(RuntimeError, match="start"):
        far.port  # noqa: B018
    far.close()
    far.close()
    assert not (tmp_path / "never.jsonl").exists()
    with pytest.raises(RuntimeError, match="once"):
        far.start()


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.4", "::", "example.com", ""])
def test_it_listens_on_this_machine_alone(host: str) -> None:
    with pytest.raises(ValueError, match="loopback alone"):
        far_end(host=host)


def test_what_an_engine_may_not_say_is_refused_at_once() -> None:
    with pytest.raises(ValueError, match="action_space"):
        far_end(action_space="delta")
    with pytest.raises(ValueError, match="control step"):
        far_end(step_s=0.0)
    with pytest.raises(ValueError, match="one name"):
        far_end(cameras=(CAMERAS[0], CAMERAS[0]))
    with pytest.raises(ValueError, match="time limit"):
        far_end().begin("do the thing", float("nan"), run=0)


# ── the log ──────────────────────────────────────────────────────────────────────────────────


def test_the_log_says_how_long_the_pilot_thought(
    far: Any, clients: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every number of it, on a clock that passes when the test says so: 20 s before the pilot is
    there, 3 s to its first look, 2 s to its move, 0.6 s of play, 5 s to its end."""
    clock = Clock(monkeypatch)

    def taking_half_a_second(names: Any) -> list[Any]:
        clock.now += 0.5
        return [picture(CAMERAS[1])]

    def state(steps: int) -> Any:
        return wire.State(steps / 15, steps, np.array([0.4, 0, 0.3, *DOWN]), np.zeros(7), 0.0)

    far.begin("do the thing", 60.0, run=7)
    clock.now += 20.0
    pilot = clients(far.port, who="the pilot")
    clock.now += 3.0
    pilot.send("observe", episode=1, cameras=["wrist"])
    until(lambda: len(far._requests) == 1, HANG_S, what="the look never came")
    asked = threading.Event()

    def think() -> None:
        assert pilot.read().kind == "observation"
        # The far end looks at its clock once more after it has answered, so that comes first.
        until(lambda: far._free_since == clock.now, HANG_S, what="the look was never noted")
        clock.now += 2.0
        pilot.send("act", {"targets": rows(9)}, episode=1)
        asked.set()

    thinking = threading.Thread(target=think, daemon=True)
    thinking.start()
    targets = far.next_targets(state(0), taking_half_a_second)
    assert asked.wait(HANG_S) and targets is not None
    clock.now += 0.6
    trace = np.array([state(i + 1).row() for i in range(9)])

    def finish() -> None:
        assert pilot.read().kind == "played"
        clock.now += 5.0
        pilot.send("end", episode=1, why="it is done")

    ending = threading.Thread(target=finish, daemon=True)
    ending.start()
    assert far.next_targets(state(9), taking_half_a_second, trace) is None
    ending.join(HANG_S)
    clock.now += 1.0
    far.over(state(30))

    begin, look, act, end, over = log_of(tmp_path)

    assert [r["kind"] for r in (begin, look, act, end, over)] == [
        "begin",
        "observe",
        "act",
        "end",
        "over",
    ]
    assert {r["episode"] for r in (begin, look, act, end, over)} == {1}
    assert {r["run"] for r in (begin, look, act, end, over)} == {7}
    assert begin["instruction"] == "do the thing"
    assert (begin["time_limit_s"], begin["pid"]) == (60.0, os.getpid())
    assert begin["wall"] == pytest.approx(1_700_001_000.0)

    assert look["wall"] == pytest.approx(1_700_001_023.0)
    assert (look["waited_s"], look["stood_s"], look["seated_s"]) == (23.0, 23.0, 3.0)
    assert (look["took_s"], look["cameras"], look["steps"]) == (0.5, ["wrist"], 0)
    assert "failed" not in look

    assert (act["waited_s"], act["stood_s"], act["seated_s"]) == (2.0, 25.5, 5.5)
    assert act["took_s"] == pytest.approx(0.6)
    assert (act["asked"], act["played"], act["over"], act["dropped"]) == (9, 9, False, False)
    assert (act["steps"], act["t"], act["who"]) == (9, pytest.approx(0.6), "the pilot")

    assert (end["waited_s"], end["stood_s"], end["why"]) == (5.0, 5.0, "it is done")
    assert (over["steps"], over["t"], over["ended_by_pilot"]) == (30, 2.0, True)
    assert over["held"] == 21, "from the step the pilot ended it at"
    assert over["wall"] == pytest.approx(1_700_001_032.1)


def test_a_log_that_cannot_be_written_does_not_stop_the_episode(
    far: Any, engine: Engine, clients: Any
) -> None:
    pilot = clients(far.port)
    engine.start()
    running(far)
    pilot.act(1, rows(1))

    class Full:
        def write(self, text: str) -> int:
            raise OSError(28, "No space left on device")

        flush = close = lambda self: None

    far._log_file.close()
    far._log_file = Full()

    assert pilot.act(1, rows(2)).header["played"] == 2
    assert pilot.act(1, rows(1)).header["played"] == 1


# ── the file that says an engine listens ─────────────────────────────────────────────────────


def test_the_ready_file_is_whole_and_replaced(tmp_path: Path) -> None:
    ready = tmp_path / "run" / "ready.json"
    server.write_ready(ready, 4321)
    server.write_ready(ready, 54321)
    assert json.loads(ready.read_text(encoding="utf-8")) == {"port": 54321, "pid": os.getpid()}
    assert [p.name for p in ready.parent.iterdir()] == ["ready.json"]


# ── what the simulator's Python can run ──────────────────────────────────────────────────────


@pytest.mark.parametrize("path", sorted(FAREND.glob("*.py")), ids=lambda path: path.name)
def test_the_far_end_imports_the_standard_library_and_numpy_alone(path: Path) -> None:
    allowed = set(sys.stdlib_module_names) | {"numpy"}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for name in node.names:
                assert name.name.partition(".")[0] in allowed, f"line {node.lineno}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert (node.module or "").partition(".")[0] in allowed, f"line {node.lineno}"
            else:
                assert node.level == 1, f"line {node.lineno} reaches out of farend/"


@pytest.mark.skipif(
    not os.environ.get("ROBOGLOT_PY311"),
    reason="ROBOGLOT_PY311 names no Python 3.11 with numpy and pytest",
)
def test_the_far_end_runs_on_the_simulators_python(tmp_path: Path) -> None:
    """Every test above once more, on a Python 3.11 with numpy, pytest and no Roboglot."""
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "ROBOGLOT_PY311"}
    env.pop("PYTHONPATH", None)
    ran = subprocess.run(
        [
            os.environ["ROBOGLOT_PY311"],
            "-W",
            "error::SyntaxWarning",
            "-m",
            "pytest",
            "--noconftest",
            "-c",
            str(ini),
            f"--rootdir={tmp_path}",
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / 'py311'}",
            str(Path(__file__).resolve()),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
        check=False,
    )
    assert ran.returncode == 0, ran.stdout[-6000:] + ran.stderr[-2000:]
    assert " passed" in ran.stdout and "failed" not in ran.stdout, ran.stdout[-2000:]
