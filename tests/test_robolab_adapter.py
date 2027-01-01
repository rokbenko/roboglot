"""Roboglot's end of the robolab wire: the transport, the arm as a robot, and the mock's process.

The far end here is this file's own script over a real socket. Its arm is where it was sent the
moment it was sent there, and it stalls, lies or hangs up only where a test has it do so. The last
part drives the real far end (`farend/server.py`), alone and with the small world behind it, which
is what `robolab:mock` is."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import math
import re
import socket
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from roboglot.adapters.base import AdapterError, RestResult
from roboglot.adapters.factory import RobotSpec, info, refusal
from roboglot.mcp_server import build_team_server
from roboglot.safety import Aborted, Executor, allow_all
from roboglot.transport.base import (
    Ack,
    HeartbeatError,
    Intent,
    TransportError,
    picture_format_of,
)
from roboglot.verbs.registry import Verb, VerbContext, VerbResult, registry_from_manifest
from roboglot_robolab import (
    BACKENDS,
    CONNECT,
    FIRST_CAMERA_FOV_DEG,
    NO_REST_POSE,
    NOT_OFFERED,
    RoboLabAdapter,
    conditions,
    describe,
    make,
    mock,
    robolab_verbs,
)
from roboglot_robolab import transport as end
from roboglot_robolab.farend import kinematics, play, server, tabletop
from roboglot_robolab.farend import wirecodec as wire
from roboglot_robolab.farend.geometry import (
    Window,
    base_for_point,
    multiply,
    pad_forward,
    point_ahead,
    segment,
    slerp,
    turned,
)
from roboglot_robolab.farend.kinematics import LIMITS_RAD
from roboglot_robolab.mock import FakeWorld
from roboglot_robolab.transport import (
    CLOSE_UP,
    DEFAULT_PORT,
    EPISODE_OVER,
    EpisodeOver,
    RoboLabTransport,
    parse_address,
)
from roboglot_robolab.verbs import ARRIVED_M
from tests.support import HANG_S, executor_for, until_async, unused_port

CAMERAS = (wire.CameraSpec("shoulder", 8, 6), wire.CameraSpec("wrist", 4, 3))
STEP_S = 1 / 15
START_Q = np.array(kinematics.START_RAD, dtype=np.float64)
HOME = kinematics.forward(START_Q)


def off(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """The start pose, moved by so many metres."""
    return HOME + np.array([x, y, z, 0.0, 0.0, 0.0, 0.0])


ASIDE = off(0.06, -0.03, -0.09)
"""A pose eleven centimetres from there, in reach, with the hand turned the same way."""
ASIDE_AND_TURNED = np.array([*ASIDE[:3], *multiply(ASIDE[3:], turned([1.0, 0.0, 0.0], 0.1))])
"""The same place, with the hand turned six degrees about its fingers."""
INSTRUCTION = "move the arm"
NAMED = re.compile("robolab|benchmark", re.IGNORECASE)
"""What nothing says that the pilot is handed."""
SIMULATED = re.compile("simulat|isaac", re.IGNORECASE)
"""And what it is not told of either as long as nothing is broken. The benchmark's form wants no
description of the simulator in what a policy takes in."""
REPO = Path(__file__).resolve().parents[1]


# ── a far end the test scripts ──────────────────────────────────────────────────────────────


class HangUp(Exception):
    """A far end that closes the connection in place of an answer, `last` being all it sent of
    one."""

    def __init__(self, last: bytes = b"") -> None:
        self.last = last


Step = Callable[[wire.Message], bytes | None]
"""One scripted answer: the bytes to send, or None for the truth after all."""


def hang_up(_message: wire.Message) -> bytes | None:
    raise HangUp


def truth(_message: wire.Message) -> bytes | None:
    return None


def silence(_message: wire.Message) -> bytes | None:
    return b""


def another_wire(message: wire.Message) -> bytes | None:
    return wire.encode("welcome", message.id, {"wire": wire.WIRE + 1})


def refusing(code: str, why: str) -> Step:
    def step(_message: wire.Message) -> bytes | None:
        raise wire.Refused(code, why)

    return step


def picture(spec: wire.CameraSpec) -> wire.Camera:
    """A picture whose every pixel says where it is."""
    v, u = np.mgrid[: spec.height, : spec.width]
    rgb = np.stack((20 * u, 30 * v, np.full_like(u, 40)), axis=2).astype(np.uint8)
    depth = (0.5 + 0.1 * u).astype(np.float32)
    k = np.array([[9.0, 0.0, spec.width / 2], [0.0, 9.0, spec.height / 2], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    pose[:3, 3] = (0.1, 0.2, 0.3)
    return wire.Camera(spec.name, rgb, depth, k, pose)


class Arm:
    """An arm that is where it was sent, or `short` of it by so much."""

    def __init__(self, space: str = "joint") -> None:
        self.space = space
        self.tool, self.q, self.gripper = HOME.copy(), START_Q.copy(), 0.0
        self.short = np.zeros(7)
        self.steps = 0
        self.t: float | None = None
        """What its clock reads, where that is not its steps'."""

    def state(self) -> wire.State:
        t = self.steps * STEP_S if self.t is None else self.t
        return wire.State(t, self.steps, self.tool - self.short, self.q, self.gripper)

    def step(self, row: np.ndarray) -> np.ndarray:
        """Play one row, and return the reading after it."""
        self.steps += 1
        self.gripper = float(row[7])
        if self.space == "joint":
            self.q, self.tool = row[:7].copy(), kinematics.forward(row[:7])
        else:
            self.tool = row[:7].copy()
        return self.state().row()


class Trailing(Arm):
    """An arm that follows as the simulator's drives do. It makes up the same share of what is
    left at every step, and so runs a fifth of a second behind a target that moves."""

    def step(self, row: np.ndarray) -> np.ndarray:
        share = 1 - math.exp(-STEP_S / kinematics.LAG_S)
        if self.space == "joint":
            there = self.q + share * (row[:7] - self.q)
        else:
            at, turn = self.tool[:3], self.tool[3:]
            there = np.append(at + share * (row[:3] - at), slerp(turn, row[3:7], share))
        return super().step(np.append(there, row[7]))


class Turned(Trailing):
    """One whose wrist turns by itself while its fingers are shut, as RoboLab's own does with
    something thin in them. Its drives are springs of 400 N m a radian."""

    own = np.array([0.0, 0.0, 0.0, 0.0, 33.0, 5.0, -12.0])

    def step(self, row: np.ndarray) -> np.ndarray:
        off = self.own / 400 if row[7] > 0.5 else np.zeros(7)
        return super().step(np.append(row[:7] + off, row[7]))


class Tabletop(Arm):
    """The arm of the small world the mock runs, begun at these joints. Its drives trail."""

    def __init__(self, q: np.ndarray) -> None:
        super().__init__("joint")
        self.world = play.World(next(iter(tabletop.TASKS)), action_space="joint")
        self.q, self.tool = q.copy(), kinematics.forward(q)
        self.world.q, self.world.tool = self.q, self.tool

    def step(self, row: np.ndarray) -> np.ndarray:
        now = self.world.step(row)
        self.steps, self.q, self.tool, self.gripper = now.steps, now.q, now.tool, now.gripper
        return self.state().row()


class Far:
    """A far end that answers the truth about its arm, but for what `script` has it answer to the
    next questions of a kind."""

    def __init__(self, *, space: str = "joint", running: bool = True) -> None:
        self.welcome: dict[str, Any] = {
            "wire": wire.WIRE,
            "engine": "scripted",
            "versions": {"scripted": "1"},
            "action_space": space,
            "step_s": STEP_S,
            "max_act_steps": 60,
            "cameras": [dataclasses.asdict(camera) for camera in CAMERAS],
        }
        self.arm = Arm(space)
        self.now = wire.Status()
        self.lasts = 10_000
        """How many steps its episodes last."""
        self.script: dict[str, list[Step]] = {}
        self.asked: list[wire.Message] = []
        self.go, self.playing = asyncio.Event(), asyncio.Event()
        """An act waits for the one and sets the other when it is about to be played."""
        self.go.set()
        self.failed: Exception | None = None
        self.writers: set[asyncio.StreamWriter] = set()
        self._engine = asyncio.Lock()
        if running:
            self.begin()

    def begin(self, instruction: str = INSTRUCTION) -> None:
        """Begin an episode, the next by number."""
        self.arm.steps = 0
        self.now = wire.Status(
            phase="running",
            episode=self.now.episode + 1,
            run=self.now.run + 1,
            instruction=instruction,
            time_limit_s=60.0,
        )

    def is_now(self, **changed: Any) -> None:
        self.now = dataclasses.replace(self.now, **changed)

    def kinds(self) -> list[str]:
        return [message.kind for message in self.asked]

    def roles(self) -> list[str]:
        """What each hello asked to be."""
        return [message.header["role"] for message in self.asked if message.kind == "hello"]

    @property
    def acts(self) -> list[np.ndarray]:
        """The targets of every act that reached it."""
        return [message.arrays["targets"] for message in self.asked if message.kind == "act"]

    # ── its answers ─────────────────────────────────────────────────────────────────────────

    def hello(self, message: wire.Message) -> bytes:
        said = {"status": self.now.header(), **self.welcome}
        return wire.encode("welcome", message.id, said)

    def status(self, message: wire.Message) -> bytes:
        return wire.encode("status", message.id, self.now.header())

    def observe(self, message: wire.Message) -> bytes:
        names = message.header["cameras"]
        taken = [picture(c) for c in CAMERAS if names is None or c.name in names]
        listed, arrays = wire.cameras_out(taken)
        arrays["state"] = self.arm.state().row()
        return wire.encode("observation", message.id, {"cameras": listed}, arrays)

    def act(self, message: wire.Message) -> bytes:
        return self.plays(message)

    def plays(self, message: wire.Message, most: int | None = None) -> bytes:
        """Play the act, or the first rows of it, to the end of the episode at most."""
        trace: list[np.ndarray] = []
        for row in message.arrays["targets"][:most]:
            trace.append(self.arm.step(row))
            if self.arm.steps >= self.lasts:
                self.is_now(phase="over")
                break
        said = {"played": len(trace), "over": self.now.phase == "over"}
        rows = np.array(trace).reshape(-1, wire.STATE_WIDTH)
        return wire.encode(
            "played", message.id, said, {"state": self.arm.state().row(), "trace": rows}
        )

    # ── its socket ──────────────────────────────────────────────────────────────────────────

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writers.add(writer)
        answering: set[asyncio.Task[None]] = set()
        try:
            while (message := await wire.receive_async(reader)) is not None:
                self.asked.append(message)
                answering.add(asyncio.create_task(self._answer(message, writer)))
        except (wire.WireError, OSError):
            pass
        finally:
            for task in answering:
                task.cancel()
            self.writers.discard(writer)
            writer.close()

    async def _answer(self, message: wire.Message, writer: asyncio.StreamWriter) -> None:
        try:
            if message.kind not in ("observe", "act"):
                writer.write(self._said(message))
                return
            async with self._engine:
                if message.kind == "act":
                    self.playing.set()
                    await self.go.wait()
                writer.write(self._said(message))
        except HangUp as e:
            writer.write(e.last)
            writer.close()
        except Exception as e:  # the test's own mistake, which `listening` raises
            self.failed = e
            writer.close()

    def _said(self, message: wire.Message) -> bytes:
        try:
            if message.kind in ("observe", "act"):
                here = self.now.phase == "running" and message.header["episode"] == self.now.episode
                if not here:
                    raise wire.Refused("episode_over", "that episode has ended")
            waiting = self.script.get(message.kind)
            said = waiting.pop(0)(message) if waiting else None
            return getattr(self, message.kind)(message) if said is None else said
        except wire.Refused as e:
            return wire.encode("refused", message.id, {"code": e.code, "why": e.why})

    def drop(self) -> None:
        """Close every connection it has."""
        for writer in list(self.writers):
            writer.close()


@contextlib.asynccontextmanager
async def listening(far: Far) -> AsyncIterator[str]:
    """The far end on a port of its own, whose address this gives."""
    server_ = await asyncio.start_server(far.serve, "127.0.0.1", 0)
    try:
        async with asyncio.timeout(HANG_S):
            yield f"127.0.0.1:{server_.sockets[0].getsockname()[1]}"
    finally:
        server_.close()
        far.drop()
    if far.failed is not None:
        raise far.failed


@contextlib.asynccontextmanager
async def flown(
    far: Far | None = None, *, only: int | None = None
) -> AsyncIterator[tuple[Far, RoboLabTransport]]:
    """A far end, and the transport connected to it, for its episode `only` where one is given."""
    far = far or Far()
    async with listening(far) as address:
        arm = RoboLabTransport(address if only is None else f"{address}/{only}")
        try:
            await arm.connect()
            yield far, arm
        finally:
            await arm.close()


LET_SETTLE = RoboLabTransport._let_settle


@pytest.fixture(autouse=True)
def at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The arm is not held still first, so that a test counts from its own first step on. The ones
    that are about that half second put it back."""

    async def nothing(_arm: RoboLabTransport) -> None:
        return

    monkeypatch.setattr(RoboLabTransport, "_let_settle", nothing)


def pose(tool: Any = ASIDE, *, steps: Any = 5, closed: Any = False, **along: Any) -> Intent:
    """`along` is what may come with it, `joints` or `speeds`: arrays, or None for none."""
    said = {"tool": [float(v) for v in tool], "closed": closed, "steps": steps}
    given = {name: np.asarray(v).tolist() for name, v in along.items() if v is not None}
    return Intent(kind="pose", params={**said, **given})


def jaws(*, opened: bool, steps: int = 4) -> Intent:
    return Intent(kind="gripper", params={"open": opened, "steps": steps})


async def read(arm: RoboLabTransport) -> dict[str, Any]:
    return (await arm.get_state()).extras


# ── the address ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("given", "found"),
    [
        (None, ("127.0.0.1", DEFAULT_PORT)),
        ("", ("127.0.0.1", DEFAULT_PORT)),
        ("127.0.0.1:9000", ("127.0.0.1", 9000)),
        ("LocalHost:9000", ("127.0.0.1", 9000)),
        ("localhost", ("127.0.0.1", DEFAULT_PORT)),
        (" :9000 ", ("127.0.0.1", 9000)),
        ("::1", ("::1", DEFAULT_PORT)),
        ("[::1]", ("::1", DEFAULT_PORT)),
        ("[::1]:9000", ("::1", 9000)),
    ],
)
def test_an_address_is_on_this_machine(given: str | None, found: tuple[str, int]) -> None:
    assert parse_address(given) == (*found, None)


@pytest.mark.parametrize(
    ("given", "found"),
    [
        ("127.0.0.1:9000/3", ("127.0.0.1", 9000, 3)),
        ("localhost/12", ("127.0.0.1", DEFAULT_PORT, 12)),
        ("/1", ("127.0.0.1", DEFAULT_PORT, 1)),
        ("[::1]:9000/2", ("::1", 9000, 2)),
    ],
)
def test_an_address_may_be_for_one_episode(given: str, found: tuple[str, int, int]) -> None:
    assert parse_address(given) == found


@pytest.mark.parametrize(
    "number", ["", "0", "-1", "+1", "1.5", "two", "1/2", "1 2", "\uff11", "9999999999"]
)
def test_an_episode_that_is_none_is_said_to_be_none(number: str) -> None:
    says = r"is no episode: after the / goes the number of one, from 1 on, as in 127.0.0.1:9000/1"
    with pytest.raises(TransportError, match=says):
        parse_address(f"127.0.0.1:9000/{number}")


@pytest.mark.parametrize(
    "given",
    [
        "10.0.0.5:9000",
        "0.0.0.0:9000",
        "somewhere.example:9000",
        "me@127.0.0.1:9000",
        "10.0.0.5:9000/3",
        "[fe80::1]:9000",
    ],
)
def test_another_machines_address_says_how_to_reach_it(given: str) -> None:
    with pytest.raises(TransportError) as refused:
        parse_address(given)
    said = str(refused.value)
    assert "no address on this machine" in said and "no password" in said
    assert "ssh -L 9000:127.0.0.1:9000 THAT-MACHINE" in said
    assert "--address 127.0.0.1:9000" in said


@pytest.mark.parametrize(
    "port", ["0", "65536", "-1", "wrist", "\uff11\uff12\uff13", "999999999999"]
)
def test_a_port_that_is_none_is_said_to_be_none(port: str) -> None:
    with pytest.raises(TransportError, match=r"is no port: give --address as 127.0.0.1:8795"):
        parse_address(f"127.0.0.1:{port}")


# ── connecting ──────────────────────────────────────────────────────────────────────────────


async def test_connecting_is_a_hello_and_one_reading_and_moves_nothing() -> None:
    async with flown() as (far, arm):
        assert far.asked[0].header == {"wire": wire.WIRE, "role": "pilot", "who": "roboglot"}
        assert far.asked[1].header == {"episode": 1, "cameras": []}
        assert (arm.engine, arm.versions) == ("scripted", {"scripted": "1"})
        assert (arm.cameras, arm.camera_keys) == (CAMERAS, ("shoulder", "wrist"))
        state = await arm.get_state()
        assert (state.t, arm.now()) == (0.0, 0.0)
        assert state.extras == {
            "tool": HOME.tolist(),
            "commanded": pytest.approx(HOME.tolist()),
            "closed": False,
            "gripper": 0.0,
            "q": START_Q.tolist(),
            "q_sent": None,
            "lead_s": kinematics.LEAD_S,
            "load_n": 0.0,
            "pinches": None,
            "weak": False,
            "loose": False,
            "turns": 0.0,
            "time_limit_s": 60.0,
            "seconds_left": 60.0,
            "step_s": STEP_S,
            "episode": 1,
            "over": False,
            "instruction": INSTRUCTION,
            "action_space": "joint",
        }
        assert far.kinds() == ["hello", "observe"], "a reading is kept and not asked for again"


@pytest.mark.parametrize(("measured", "closed"), [(0.02, False), (0.4, True), (math.nan, False)])
async def test_a_gripper_found_holding_something_is_taken_for_one_told_to_close(
    measured: float, closed: bool
) -> None:
    far = Far()
    far.arm.gripper = measured
    async with flown(far) as (_, arm):
        assert (await read(arm))["closed"] is closed


@pytest.mark.parametrize("space", ["joint", "abs_ik"])
@pytest.mark.parametrize("closure", [0.0, 0.4])
async def test_an_episode_begins_with_the_arm_held_as_it_stands_for_half_a_second(
    space: str, closure: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before anybody has looked. The far end is told what it is, and of no other move."""
    monkeypatch.setattr(RoboLabTransport, "_let_settle", LET_SETTLE)
    far = Far(space=space)
    far.arm.gripper = closure
    async with flown(far) as (_, arm):
        assert far.kinds() == ["hello", "observe", "act"]
        assert far.asked[2].header == {"episode": 1, "why": "settling"}
        (held,) = far.acts
        assert len(held) * STEP_S == pytest.approx(0.5, abs=STEP_S)
        stands = START_Q if space == "joint" else HOME
        assert held == pytest.approx(np.tile([*stands, closure > 0], (len(held), 1)), abs=1e-9)
        assert (await arm.get_state()).t == pytest.approx(len(held) * STEP_S)
        assert (await arm.send_intent(pose(closed=closure > 0))).accepted
        far.drop()
        await until_async(lambda: arm._link.lost is not None, what="it still has a connection")
        assert (await arm.send_intent(pose(HOME, closed=closure > 0))).accepted
        why = [message.header.get("why") for message in far.asked if message.kind == "act"]
        assert why == ["settling", None, None]


async def test_an_arm_that_somebody_has_moved_is_not_held_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RoboLabTransport, "_let_settle", LET_SETTLE)
    far = Far()
    far.arm.steps = 1
    async with flown(far):
        assert far.kinds() == ["hello", "observe"]


@pytest.mark.parametrize("ends", ["is refused", "ends the episode"])
async def test_a_first_half_second_that_is_not_played_costs_no_connection(
    ends: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(RoboLabTransport, "_let_settle", LET_SETTLE)
    far = Far()
    if ends == "is refused":
        far.script["act"] = [refusing("bad_request", "an act has no why")]
    else:
        far.lasts = 3
    async with flown(far) as (_, arm):
        over = ends == "ends the episode"
        assert (await read(arm))["over"] is over
        assert (await arm.send_intent(pose())).accepted is not over


async def test_it_waits_until_an_episode_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(end, "EPISODE_POLL_S", 0.0)
    far = Far(running=False)
    far.script["status"] = [truth, truth, lambda _: far.begin()]
    async with flown(far) as (_, arm):
        assert arm.episode == 1
        assert far.kinds() == ["hello", "status", "status", "status", "observe"]


async def test_an_episode_its_pilot_has_ended_is_not_bound_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(end, "EPISODE_POLL_S", 0.0)
    far = Far()
    far.is_now(ended_by_pilot=True)
    far.script["status"] = [truth, lambda _: far.begin()]
    async with flown(far) as (_, arm):
        assert arm.episode == 2


async def test_one_that_ends_before_its_first_reading_is_let_go_for_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """And a connection that drops while it waits for the next is opened again, for no episode."""
    monkeypatch.setattr(end, "EPISODE_POLL_S", 0.0)
    far = Far()
    far.script["observe"] = [refusing("episode_over", "that episode has ended")]
    far.script["status"] = [hang_up, truth]
    far.script["hello"] = [truth, lambda _: far.begin()]
    async with flown(far) as (_, arm):
        assert arm.episode == 2
        assert (await read(arm))["over"] is False
        assert (await arm.send_intent(pose())).accepted


async def test_no_episode_in_time_is_said_and_the_connection_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(end, "EPISODE_WAIT_S", 0.0)
    far = Far(running=False)
    async with listening(far) as address:
        with pytest.raises(TransportError, match=r"no episode began at .* start one there"):
            await RoboLabTransport(address).connect()
        await until_async(lambda: not far.writers, what="the connection stayed open")


async def test_a_session_for_one_episode_takes_the_seat_once_that_one_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Until then it watches, since the seat is another session's, and a connection that drops is
    opened again to watch on."""
    monkeypatch.setattr(end, "EPISODE_POLL_S", 0.0)
    far = Far()
    ends, begins = (lambda _: far.is_now(phase="over")), (lambda _: far.begin())
    far.script["status"] = [truth, hang_up, ends, truth, begins]
    async with flown(far, only=2) as (_, arm):
        assert arm.episode == 2
        assert far.roles() == ["watch", "watch", "pilot"]
        assert far.kinds()[-3:] == ["status", "hello", "observe"]
        assert far.kinds().count("observe") == 1
        assert far.asked[-1].header["episode"] == 2
        assert (await arm.send_intent(pose())).accepted


@pytest.mark.parametrize("waited", [False, True])
@pytest.mark.parametrize(
    ("now", "later"),
    [
        ({"phase": "over"}, ""),
        ({"ended_by_pilot": True}, ""),
        ({"episode": 3}, " and episode 3 is running"),
        ({"episode": 4, "phase": "over"}, " and episode 4 is over too"),
    ],
)
async def test_a_session_for_an_episode_that_is_over_is_refused_and_takes_no_seat(
    now: dict[str, Any], later: str, waited: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At once, or after it has waited for that one while an earlier one ran."""
    monkeypatch.setattr(end, "EPISODE_POLL_S", 0.0)
    far = Far()

    def comes(_: Any) -> None:
        far.begin()
        far.is_now(**now)

    if waited:
        far.script["status"] = [truth, comes]
    else:
        comes(None)
    async with listening(far) as address:
        says = f"episode 2 is over{later}: this session was started for episode 2 and takes no"
        with pytest.raises(TransportError, match=says):
            await RoboLabTransport(f"{address}/2").connect()
        await until_async(lambda: not far.writers, what="the connection stayed open")
    assert far.kinds() == (["hello", "status", "status"] if waited else ["hello"])
    assert far.roles() == ["watch"]


@pytest.mark.parametrize("before", ["its seat is taken", "its first reading"])
async def test_one_that_ends_as_its_session_sits_down_is_left_at_once(before: str) -> None:
    far = Far()
    if before == "its seat is taken":
        far.script["hello"] = [truth, lambda _: far.begin()]
    else:
        far.script["observe"] = [refusing("episode_over", "that episode has ended")]
        far.script["status"] = [lambda _: far.begin()]
    async with listening(far) as address:
        with pytest.raises(TransportError, match="episode 1 is over and episode 2 is running"):
            await RoboLabTransport(f"{address}/1").connect()
        await until_async(lambda: not far.writers, what="the connection stayed open")
    assert far.roles() == ["watch", "pilot"] and not far.acts
    assert all(m.header["episode"] == 1 for m in far.asked if m.kind == "observe")


async def test_one_episode_that_does_not_come_in_time_is_said_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(end, "EPISODE_WAIT_S", 0.0)
    far = Far()
    async with listening(far) as address:
        with pytest.raises(TransportError, match=r"no episode 2 began at .* within 0 s"):
            await RoboLabTransport(f"{address}/2").connect()
    assert far.kinds() == ["hello"]


async def test_a_simulator_shutting_down_is_not_waited_for() -> None:
    far = Far(running=False)
    far.is_now(phase="closing")
    async with listening(far) as address:
        with pytest.raises(TransportError, match="is shutting down"):
            await RoboLabTransport(address).connect()


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        ({"wire": 2}, "speaks version 2 of the wire and this Roboglot version 1: run both from"),
        ({"wire": None}, "speaks version None of the wire"),
        ({"action_space": "rel_ik"}, "takes rel_ik actions, and this side sends abs_ik or joint"),
        ({"action_space": [[]]}, "takes a list actions"),
        ({"max_act_steps": 10}, "plays 10 steps at a time at most, and a segment is up to 30"),
        ({"step_s": 0}, "control step is no length of time"),
        ({"step_s": True}, "control step is no length of time"),
        ({"cameras": None}, "list of cameras is not one"),
        ({"cameras": [{"name": "a", "width": 0, "height": 3}]}, "camera a has no size"),
        ({"cameras": [{"name": "", "width": 3, "height": 3}]}, "camera of no name"),
        ({"cameras": [{"name": CLOSE_UP, "width": 3, "height": 3}]}, "two cameras called close_up"),
        ({"status": None}, "no status"),
        ({"status": {"phase": "dancing"}}, "no phase this end knows"),
        ({"status": {"phase": "running", "episode": "1"}}, "counts are not counts"),
        ({"status": {"phase": "running", "time_limit_s": "long"}}, "times are not numbers"),
        ({"status": {"phase": "running", "pilot": 1}}, "flags are neither true nor false"),
        ({"status": {"phase": "running", "instruction": 7}}, "instruction is not text"),
    ],
)
async def test_a_far_end_this_side_cannot_drive_is_refused_in_words(
    changed: dict[str, Any], says: str
) -> None:
    far = Far()
    far.welcome.update(changed)
    async with listening(far) as address:
        with pytest.raises(TransportError, match=says):
            await RoboLabTransport(address).connect()
    assert far.kinds() == ["hello"]


async def test_a_far_end_with_another_pilot_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(end, "BUSY_POLL_S", 0.0)
    far = Far()
    far.script["hello"] = [refusing("busy", "another pilot is connected")] * 2
    async with flown(far):
        assert far.kinds() == ["hello", "hello", "hello", "observe"]


async def test_one_that_stays_busy_is_said_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(end, "BUSY_WAIT_S", 0.0)
    far = Far()
    far.script["hello"] = [refusing("busy", "another pilot is connected")]
    async with listening(far) as address:
        with pytest.raises(TransportError, match="cannot be used: another pilot is connected"):
            await RoboLabTransport(address).connect()


async def test_an_address_nothing_listens_on_says_what_to_start() -> None:
    with pytest.raises(TransportError) as refused:
        await RoboLabTransport(f"127.0.0.1:{unused_port()}").connect()
    said = str(refused.value)
    assert said.startswith("robolab: no connection to a simulator at 127.0.0.1:")
    assert "nothing listens there" in said and "docs/guides/robolab/README.md" in said


async def test_a_far_end_that_says_nothing_is_given_up_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(end, "HELLO_S", 0.05)
    far = Far()
    far.script["hello"] = [silence]
    async with listening(far) as address:
        with pytest.raises(TransportError, match=r"no answer to hello within 0.05 s"):
            await RoboLabTransport(address).connect()


async def test_nothing_is_asked_before_a_connection_and_after_a_close() -> None:
    async with listening(Far()) as address:
        arm = RoboLabTransport(address)
        assert arm.now() == 0.0, "which a session asks before it connects"
        with pytest.raises(TransportError, match=r"^not connected yet"):
            await arm.get_state()
        with pytest.raises(HeartbeatError, match=r"^not connected yet"):
            await arm.heartbeat()
        await arm.connect()
        with pytest.raises(TransportError, match=r"^robolab: a transport connects once"):
            await arm.connect()
        await arm.close()
        await arm.close()
        closed = r"^the connection to the simulator was closed from here"
        with pytest.raises(TransportError, match=closed):
            await arm.send_intent(pose())
        with pytest.raises(HeartbeatError, match=closed):
            await arm.heartbeat()


# ── its readings ────────────────────────────────────────────────────────────────────────────


async def test_a_reading_that_is_no_number_is_none_and_starts_no_move() -> None:
    far = Far()
    far.arm.tool, far.arm.q, far.arm.gripper = np.full(7, np.nan), np.full(7, np.nan), math.nan
    async with flown(far) as (_, arm):
        extras = await read(arm)
        assert [extras[k] for k in ("tool", "commanded", "q", "gripper")] == [None] * 4
        assert extras["state_stale"] is True
        ack = await arm.send_intent(pose())
        assert (ack.accepted, ack.reason) == (False, end.UNREADABLE)
        assert not far.acts

        far.arm = Arm()
        await arm.look()
        extras = await read(arm)
        assert extras["commanded"] == pytest.approx(HOME.tolist()) and "state_stale" not in extras
        assert (await arm.send_intent(pose())).accepted


@pytest.mark.parametrize("turn", [math.nan, 0.0])
async def test_the_tools_say_so_where_the_arm_cannot_be_read(turn: float) -> None:
    """What a simulator has lost reads as zeros as easily as NaN, and a quaternion of zeros is
    seven good numbers and no pose. The tools answer in words all the same, where their own
    arithmetic would raise."""
    far = Far()
    far.arm.tool[3:] = turn
    async with piloted(far) as (_, arm, executor):
        extras = (await arm.get_state()).extras
        assert (extras["tool"], extras["commanded"], extras["state_stale"]) == (None, None, True)
        assert extras["q"] == pytest.approx(START_Q.tolist()), "which is read as well as ever"
        for verb, params in (("observe", {}), ("report_state", {}), ("move_tool", {"z": 0.3})):
            said = await executor.run_verb(verb, params)
            assert said.ok is (verb != "move_tool") and "raised" not in said.summary
        assert not far.acts


async def test_the_clock_goes_on_by_the_steps_where_the_time_is_no_number() -> None:
    async with flown() as (far, arm):
        far.arm.t = math.nan
        await arm.send_intent(pose(steps=15))
        assert arm.now() == pytest.approx(1.0)
        far.arm.t = 0.2
        await arm.look()
        assert arm.now() == pytest.approx(1.0), "and it never goes back"
        assert (await read(arm))["seconds_left"] == pytest.approx(59.0)


# ── moving ──────────────────────────────────────────────────────────────────────────────────


async def test_a_pose_is_one_straight_segment_in_equal_strides() -> None:
    async with flown(Far(space="abs_ik")) as (far, arm):
        assert arm.last_trace is None
        ack = await arm.send_intent(pose(ASIDE, steps=3))
        assert (ack.accepted, ack.reason) == (True, None)
        [rows] = far.acts
        strides = np.array([HOME + (ASIDE - HOME) * i / 3 for i in (1, 2, 3)])
        assert rows[:, :7] == pytest.approx(strides) and not rows[:, 7].any()
        assert far.asked[-1].header == {"episode": 1}
        extras = await read(arm)
        assert extras["tool"] == extras["commanded"] == pytest.approx(ASIDE.tolist())
        assert arm.now() == pytest.approx(3 * STEP_S)
        trace = arm.last_trace
        assert trace is not None and trace[:, 1].tolist() == [1, 2, 3]
        assert trace[:, 2:9] == pytest.approx(strides)


async def test_a_segment_starts_from_the_pose_last_sent_and_not_from_where_the_arm_is() -> None:
    async with flown(Far(space="abs_ik")) as (far, arm):
        far.arm.short[2] = 0.01
        await arm.send_intent(pose(ASIDE))
        extras = await read(arm)
        assert extras["tool"][2] == pytest.approx(ASIDE[2] - 0.01)
        assert extras["commanded"] == pytest.approx(ASIDE.tolist())
        await arm.send_intent(pose(HOME, steps=2))
        assert far.acts[1][0, :7] == pytest.approx((ASIDE + HOME) / 2)


async def test_the_gripper_works_while_the_pose_is_held_and_stays_as_it_was_told() -> None:
    async with flown(Far(space="abs_ik")) as (far, arm):
        await arm.send_intent(pose(ASIDE))
        assert (await arm.send_intent(jaws(opened=False, steps=4))).accepted
        assert far.acts[1] == pytest.approx(np.tile([*ASIDE, 1.0], (4, 1)))
        extras = await read(arm)
        assert (extras["closed"], extras["gripper"]) == (True, 1.0)
        assert extras["commanded"] == pytest.approx(ASIDE.tolist())
        await arm.sleep(STEP_S)
        assert far.acts[2][:, 7].tolist() == [1.0], "a hold leaves it closed"
        await arm.send_intent(pose(HOME, closed=True, steps=2))
        assert far.acts[3][:, 7].tolist() == [1.0, 1.0]
        await arm.send_intent(jaws(opened=True, steps=2))
        assert (await read(arm))["closed"] is False


@pytest.mark.parametrize(
    ("kind", "params", "says"),
    [
        *(
            ("pose", {"tool": HOME.tolist(), "closed": False, "steps": steps}, "from 1 to 30, not")
            for steps in (0, 31, -1, True, 2.0, "3", None, math.nan)
        ),
        *(
            ("pose", {"tool": tool, "closed": False, "steps": 3}, "tool is seven numbers, x, y, z")
            for tool in (
                None,
                [0.4, 0.0, 0.3],
                [*HOME[:6], math.nan],
                [*HOME[:3], 0.0, 0.0, 0.0, 0.0],
                [10**400, *HOME[1:]],
                "over there",
                {"x": 0.4},
            )
        ),
        *(
            (
                "pose",
                {"tool": HOME.tolist(), "closed": False, "steps": 2, "joints": joints},
                "joints is seven angles in radians for each of the 2 steps",
            )
            for joints in (
                [[0.0] * 7],
                [[0.0] * 6] * 2,
                [[0.0] * 7, [0.0] * 6],
                [[math.nan] * 7] * 2,
                [[10**400] * 7] * 2,
                "folded",
                {},
            )
        ),
        ("pose", {"tool": HOME.tolist(), "closed": 1, "steps": 3}, "closed is true to hold the"),
        ("pose", {"tool": HOME.tolist(), "steps": 3}, "closed is true to hold the gripper closed"),
        ("gripper", {"steps": 3}, "open is true to open the gripper or false to close it"),
        ("gripper", {"open": "yes", "steps": 3}, "open is true to open the gripper"),
        ("gripper", {"open": True}, "steps is a whole number from 1 to 30, not None"),
        *(
            (kind, {**params, "steps": 3, "load_n": load}, "hand, from 0 to 30 newtons, not")
            for load in (-0.1, 30.1, math.nan, 10**400, "a lot")
            for kind, params in (
                ("gripper", {"open": False}),
                ("pose", {"tool": HOME.tolist(), "closed": True}),
            )
        ),
        ("move", {"vx": 0.1}, "takes pose and gripper intents, not move"),
    ],
)
async def test_what_is_no_segment_is_refused_in_words_and_never_sent(
    kind: Any, params: dict[str, Any], says: str
) -> None:
    async with flown() as (far, arm):
        ack = await arm.send_intent(Intent(kind=kind, params=params))
        assert not ack.accepted and says in (ack.reason or "")
        assert far.kinds() == ["hello", "observe"]


async def test_a_stop_sends_nothing_and_always_succeeds() -> None:
    async with flown() as (far, arm):
        await arm.stop()
        assert (await arm.send_intent(Intent.stop())).accepted
        far.drop()
        await arm.stop()
        assert arm.stop_error is None
        assert far.kinds() == ["hello", "observe"]


async def test_what_the_far_end_refuses_is_the_moves_answer_and_nothing_was_moved() -> None:
    async with flown() as (far, arm):
        far.script["act"] = [refusing("bad_request", "a target\nthat is \x1b[2J" + "far " * 200)]
        ack = await arm.send_intent(pose())
        said = ack.reason or ""
        assert not ack.accepted
        assert said.startswith("the simulator would not play it: a target that is ?[2Jfar far")
        assert len(said) < 400 and said.isprintable()
        assert (await read(arm))["commanded"] == pytest.approx(HOME.tolist())
        assert (await arm.send_intent(pose())).accepted


async def test_a_segment_played_in_part_says_how_much_and_is_not_sent_again() -> None:
    async with flown() as (far, arm):
        far.script["act"] = [lambda message: far.plays(message, 2)]
        ack = await arm.send_intent(pose(steps=5))
        assert not ack.accepted and "played 2 of its 5 steps" in (ack.reason or "")
        assert (await read(arm))["commanded"] == pytest.approx(segment(HOME, ASIDE, 5)[1].tolist())
        assert len(far.acts) == 1


@pytest.mark.parametrize("lasts", [2, 5])
async def test_an_episode_that_ends_in_a_segment_ends_whatever_comes_after(lasts: int) -> None:
    far = Far()
    far.lasts = lasts
    async with flown(far) as (_, arm):
        ack = await arm.send_intent(pose(steps=5))
        assert (ack.accepted, ack.reason) == ((True, None) if lasts == 5 else (False, EPISODE_OVER))
        assert (await read(arm))["over"] is True
        asked = len(far.asked)
        again = await arm.send_intent(jaws(opened=True))
        assert (again.accepted, again.reason) == (False, EPISODE_OVER)
        with pytest.raises(EpisodeOver):
            await arm.look()
        assert await arm.get_frames() == [] and arm.camera_error == EPISODE_OVER
        await arm.sleep(5.0)
        far.drop()
        await arm.heartbeat()
        assert len(far.asked) == asked, "and nothing more is sent"
        assert arm.now() == pytest.approx(lasts * STEP_S)


async def test_an_episode_that_has_ended_meanwhile_is_over_for_the_next_move() -> None:
    async with flown() as (far, arm):
        far.begin()
        ack = await arm.send_intent(pose())
        assert (ack.accepted, ack.reason) == (False, EPISODE_OVER)
        assert (await read(arm))["over"] is True and far.arm.steps == 0


# ── the joint action space, by the arm's own chain ──────────────────────────────────────────


async def test_in_joints_a_move_is_solved_from_the_joints_last_sent() -> None:
    async with flown(Far(space="joint")) as (far, arm):
        assert (await read(arm))["q_sent"] is None
        await arm.send_intent(jaws(opened=False, steps=2))
        assert far.acts[0] == pytest.approx(np.tile([*START_Q, 1.0], (2, 1)))

        assert (await arm.send_intent(pose(ASIDE, steps=12, closed=True))).accepted
        solved = kinematics.follow(segment(HOME, ASIDE, 12), START_Q)
        assert isinstance(solved, np.ndarray)
        assert far.acts[1] == pytest.approx(np.column_stack((solved, np.ones(12))))
        assert (await read(arm))["commanded"] == pytest.approx(ASIDE.tolist())
        assert kinematics.forward(far.acts[1][-1, :7])[:3] == pytest.approx(ASIDE[:3], abs=1e-3)

        far.arm.q = far.arm.q - 0.02  # it lags, as an arm does, and what is held is what was sent
        await arm.look()
        extras = await read(arm)
        assert extras["q"] == pytest.approx((solved[-1] - 0.02).tolist())
        assert extras["q_sent"] == pytest.approx(solved[-1].tolist())
        await arm.sleep(2 * STEP_S)
        assert far.acts[2] == pytest.approx(np.tile([*solved[-1], 1.0], (2, 1)))
        await arm.send_intent(pose(HOME, steps=12, closed=True))
        back = kinematics.follow(segment(ASIDE, HOME, 12), solved[-1])
        assert isinstance(back, np.ndarray)
        assert far.acts[3][:, :7] == pytest.approx(back)


def solved(line: np.ndarray, seed: np.ndarray) -> np.ndarray:
    found = kinematics.follow(line, seed)
    assert isinstance(found, np.ndarray), found
    return found


SIDEWAYS = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0])
"""Which way the elbow goes to the side, near enough, with the gripper where it is."""


async def test_in_joints_a_move_may_bring_its_own_and_the_next_goes_on_from_them() -> None:
    """These begin with the elbow to the side, so they are not what would be solved here, and the
    first is 0.04 rad further from where the arm was sent than a joint turns in one step."""
    given = solved(segment(HOME, ASIDE, 12), START_Q + 0.25 * SIDEWAYS).round(5)
    async with flown(Far(space="joint")) as (far, arm):
        assert (await arm.send_intent(pose(ASIDE, steps=12, joints=given))).accepted
        assert far.acts[0][:, :7] == pytest.approx(given)
        await arm.sleep(STEP_S)
        assert far.acts[1][0, :7] == pytest.approx(given[-1])
        await arm.send_intent(pose(HOME, steps=12))
        assert far.acts[2][:, :7] == pytest.approx(solved(segment(ASIDE, HOME, 12), given[-1]))


def speeds_on(joints: np.ndarray, start: np.ndarray) -> np.ndarray:
    """How fast each joint turns at every row, by the ways into it and out of it, and not at
    all at the last."""
    ways = np.diff(joints, axis=0, prepend=start[None]) / STEP_S
    return np.vstack(((ways[:-1] + ways[1:]) / 2, np.zeros((1, 7))))


async def test_joints_are_sent_ahead_by_what_they_trail_and_the_line_stays_the_line() -> None:
    """What is held next, and what the next move starts from, is the line and not the lead. A
    speed at the last row is sent as it came: only the verb knows that the arm rests there."""
    given = solved(segment(HOME, ASIDE, 12), START_Q)
    speeds = speeds_on(given, START_Q)
    speeds[-1] = 0.1
    async with flown() as (far, arm):
        assert (await arm.send_intent(pose(steps=12, joints=given, speeds=speeds))).accepted
        assert far.acts[0][:, :7] == pytest.approx(given + kinematics.LEAD_S * speeds)
        extras = await read(arm)
        assert extras["commanded"] == pytest.approx(ASIDE.tolist())
        assert extras["q_sent"] == pytest.approx(given[-1].tolist())
        await arm.sleep(STEP_S)
        assert far.acts[1][0, :7] == pytest.approx(given[-1])
        await arm.send_intent(pose(HOME, steps=12))
        assert far.acts[2][:, :7] == pytest.approx(solved(segment(ASIDE, HOME, 12), given[-1]))


def bent_up(joints: np.ndarray, loads: list[float]) -> np.ndarray:
    """Where drives of 400 N m a radian have to be sent for the joints to stand at these rows, with
    a weight of so many newtons at the tool point of a closed hand. It turns each joint down by as
    much as the point's height would change with that joint."""

    def height(q: np.ndarray) -> float:
        return float(point_ahead(kinematics.forward(q), pad_forward(1.0))[2])

    nudges = 1e-5 * np.eye(7)
    levers = [[(height(q + by) - height(q - by)) / 2e-5 for by in nudges] for q in joints]
    return joints + np.array(loads)[:, None] * np.array(levers) / 400


async def test_the_drives_are_sent_above_the_line_by_what_a_weight_bends_them() -> None:
    """Step by step and never at a jump. What comes next goes on with it, and the line stays what
    it is."""
    line = solved(segment(HOME, ASIDE, 6), START_Q)
    speeds = speeds_on(line, START_Q)
    async with flown() as (far, arm):
        await arm.send_intent(jaws(opened=False, steps=2))
        await arm.look()
        told = pose(steps=6, closed=True, joints=line, speeds=speeds, load_n=20.0)
        assert (await arm.send_intent(told)).accepted
        up = bent_up(line, [7.5, 15, 20, 20, 20, 20])
        assert far.acts[1][:, :7] == pytest.approx(up + kinematics.LEAD_S * speeds, abs=1e-6)
        extras = await read(arm)
        assert extras["load_n"] == 20.0
        assert extras["q_sent"] == pytest.approx(line[-1].tolist())
        assert extras["commanded"] == pytest.approx(ASIDE.tolist())
        await arm.sleep(2 * STEP_S)
        await arm.send_intent(jaws(opened=False, steps=2))
        end = np.tile(line[-1], (4, 1))
        assert np.concatenate(far.acts[2:])[:, :7] == pytest.approx(bent_up(end, [20] * 4))
        off_again = {"open": False, "steps": 4, "load_n": 0}
        assert (await arm.send_intent(Intent(kind="gripper", params=off_again))).accepted
        assert far.acts[-1][:, :7] == pytest.approx(bent_up(end, [12.5, 5, 0, 0]))
        assert (await read(arm))["load_n"] == 0.0


async def test_the_wrist_is_sent_against_what_turns_it_by_itself() -> None:
    """From when it is known, and the line stays the line. It is gone with the step that opens the
    hand, and so is what the wrist told of something thin."""
    far = Far()
    far.arm = Turned()
    async with flown(far) as (far, arm):
        assert (await arm.look()).pinches is False
        assert (await read(arm))["pinches"] is None
        for _ in range(4):
            await arm.send_intent(jaws(opened=False, steps=1))
        assert np.concatenate(far.acts)[:, :7] == pytest.approx(np.tile(START_Q, (4, 1)))
        extras = await read(arm)
        assert extras["pinches"] is True and (await arm.look()).pinches is True
        assert np.abs(np.subtract(extras["q"], START_Q)).max() > 0.05
        for _ in range(20):
            await arm.send_intent(pose(HOME, steps=1, closed=True, joints=START_Q[None]))
        extras = await read(arm)
        assert extras["q"] == pytest.approx(START_Q.tolist(), abs=1e-3)
        assert extras["q_sent"] == pytest.approx(START_Q.tolist())
        assert far.acts[-1][0, :7] == pytest.approx(START_Q - Turned.own / 400, abs=1e-3)
        await arm.send_intent(jaws(opened=True, steps=2))
        assert far.acts[-1][:, :7] == pytest.approx(np.tile(START_Q, (2, 1)))
        assert (await read(arm))["pinches"] is None


async def test_nobody_is_told_of_something_thin_where_the_simulator_solves_for_itself() -> None:
    async with flown(Far(space="abs_ik")) as (_, arm):
        await arm.look()
        for _ in range(6):
            await arm.send_intent(jaws(opened=False, steps=1))
        assert (await read(arm))["pinches"] is False


async def test_nothing_is_held_up_from_the_step_that_opens_the_hand() -> None:
    """A thing that stands bears its own weight then, and what still pulled at it would lift it."""
    async with flown() as (far, arm):
        closed = Intent(kind="gripper", params={"open": False, "steps": 4, "load_n": 20.0})
        assert (await arm.send_intent(closed)).accepted
        assert (await arm.send_intent(jaws(opened=True, steps=2))).accepted
        assert far.acts[1][:, :7] == pytest.approx(np.tile(START_Q, (2, 1)))
        await arm.send_intent(jaws(opened=False, steps=2))
        await arm.send_intent(pose(HOME, steps=2, closed=False, load_n=20.0))
        assert np.concatenate(far.acts[2:])[:, :7] == pytest.approx(
            np.tile(START_Q, (4, 1)), abs=1e-6
        ), "and it does not come back by itself"
        assert (await read(arm))["load_n"] == 0.0


async def test_what_was_held_up_can_be_taken_off_as_a_move_ends_early() -> None:
    closed = Intent(kind="gripper", params={"open": False, "steps": 4, "load_n": 20.0})
    async with flown() as (far, arm):
        assert (await arm.send_intent(closed)).accepted
        await arm.look()
        arm.let_off(5.0)
        extras = await read(arm)
        assert extras["load_n"] == 5.0 and extras["q_sent"] == extras["q"]
        stands = np.array([extras["q"]])
        await arm.sleep(STEP_S)
        assert far.acts[1][:, :7] == pytest.approx(bent_up(stands, [5.0]))
        far.go.clear()  # and while a segment is in the air, once that has played
        move = asyncio.create_task(arm.send_intent(jaws(opened=False, steps=1)))
        await far.playing.wait()
        arm.let_off(0.0)
        far.go.set()
        assert (await move).accepted
        stands = np.array([(await read(arm))["q"]])
        await arm.sleep(STEP_S)
        assert far.acts[3][:, :7] == pytest.approx(stands)


@pytest.mark.parametrize(
    "wrong", ["no number", "too fast", "too few", "no rows", "no joints", "joints that do not fit"]
)
async def test_speeds_that_are_of_no_use_are_left_out(wrong: str) -> None:
    """And the arm goes where it was sent without them."""
    line = solved(segment(HOME, ASIDE, 12), START_Q)
    joints: np.ndarray | None = line
    speeds = np.zeros((12, 7))
    if wrong == "no number":
        speeds[3, 2] = math.nan
    elif wrong == "too fast":
        speeds[3] = -1.001 * kinematics.SPEED_RAD_S
    elif wrong == "too few":
        speeds = speeds[1:] + 0.1
    elif wrong == "no rows":
        speeds = np.array("fast")
    else:  # they are of no line that is solved here
        joints = None if wrong == "no joints" else line + 0.3 * SIDEWAYS
        speeds = speeds + 0.1
    async with flown() as (far, arm):
        assert (await arm.send_intent(pose(steps=12, joints=joints, speeds=speeds))).accepted
        assert far.acts[0][:, :7] == pytest.approx(line)


async def test_no_joint_is_sent_past_its_limit_and_no_move_refused_for_the_lead() -> None:
    low, high = LIMITS_RAD.T
    start = np.array([*START_Q[:6], 2.35])
    given = np.tile(start, (5, 1))
    given[:, 6] = np.linspace(2.45, 2.85, 5)
    speeds = speeds_on(given, start)
    assert (given + kinematics.LEAD_S * speeds)[:, 6].max() > high[6] + 0.03
    far = Far()
    far.arm = Tabletop(start)
    async with flown(far) as (_, arm):
        end = kinematics.forward(given[-1])
        assert (await arm.send_intent(pose(end, joints=given, speeds=speeds))).accepted
        [rows] = far.acts
        assert rows[:, :7] == pytest.approx(np.clip(given + kinematics.LEAD_S * speeds, low, high))
        await arm.sleep(1.0)
        extras = await read(arm)
        assert extras["q"] == pytest.approx(given[-1].tolist(), abs=2e-3)
        assert extras["q_sent"] == pytest.approx(given[-1].tolist())


AHEAD_M = pad_forward(0.0)


async def flown_along(start: np.ndarray, poses: np.ndarray, *, led: bool) -> np.ndarray:
    """Fly a line of poses in the small world, three steps at a time, and hold its end for a
    second: the tool's pose after each step."""
    line = solved(poses, start)
    speeds = speeds_on(line, start)
    far = Far()
    far.arm = Tabletop(start)
    read_: list[np.ndarray] = []
    async with flown(far) as (_, arm):
        for i in range(0, len(poses), 3):
            now = slice(i, i + 3)
            along = {"joints": line[now], "speeds": speeds[now] if led else None}
            sent = pose(poses[now][-1], steps=len(poses[now]), **along)
            assert (await arm.send_intent(sent)).accepted
            assert arm.last_trace is not None
            read_.append(arm.last_trace)
        lead = kinematics.LEAD_S * speeds if led else 0.0
        assert np.concatenate(far.acts)[:, :7] == pytest.approx(line + lead)
        await arm.sleep(1.0)
        assert arm.last_trace is not None
        read_.append(arm.last_trace)
    return np.concatenate(read_)[:, 2:9]


async def test_a_tilt_on_the_spot_swings_less_when_the_joints_are_sent_ahead() -> None:
    out = solved(segment(HOME, off(x=0.24, z=-0.16), 30), START_Q)[-1]
    here = kinematics.forward(out)
    point, turn = point_ahead(here, AHEAD_M), multiply(here[3:], turned([0.0, 0.0, 1.0], 0.9))
    ways = [slerp(here[3:], turn, i / 12) for i in range(1, 13)]
    poses = np.array([base_for_point(point, way, AHEAD_M) for way in ways])

    async def swing(*, led: bool) -> float:
        tools = await flown_along(out, poses, led=led)
        off_it = [math.dist(point_ahead(tool, AHEAD_M), point) for tool in tools]
        assert off_it[-1] < 1e-3
        return max(off_it)

    without, with_them = await swing(led=False), await swing(led=True)
    assert without > 0.005 and with_them < 0.0025, (without, with_them)


async def test_a_move_whose_joints_are_sent_ahead_ends_sooner_and_never_past_its_end() -> None:
    poses = segment(HOME, off(x=0.15, y=0.13), 12)
    way = poses[-1, :3] - HOME[:3]
    long = float(np.linalg.norm(way))

    async def left(*, led: bool) -> np.ndarray:
        tools = await flown_along(START_Q, poses, led=led)
        return long - (tools[:, :3] - HOME[:3]) @ way / long

    without, with_them = await left(led=False), await left(led=True)
    assert with_them.min() > -1e-4
    assert int(np.argmax(with_them < 0.004)) + 4 <= int(np.argmax(without < 0.004))


async def test_joints_are_left_out_where_the_simulator_solves_for_itself() -> None:
    async with flown(Far(space="abs_ik")) as (far, arm):
        given = np.tile(START_Q, (3, 1))
        speeds = 0.1 + 0.0 * given
        along = pose(ASIDE, steps=3, closed=True, joints=given, speeds=speeds, load_n=20.0)
        assert (await arm.send_intent(along)).accepted
        assert far.acts[0][:, :7] == pytest.approx(segment(HOME, ASIDE, 3))
        extras = await read(arm)
        assert extras["q_sent"] is None, "since none ever was"
        assert extras["lead_s"] == 0.0
        assert extras["load_n"] is None


def unfit(fault: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joints that do not fit the segment they come with, for this reason and no other: the joints
    the arm is at, where the segment ends, and the rows."""
    if fault == "another place":
        return START_Q, ASIDE, solved(segment(HOME, off(y=0.06), 12), START_Q)
    if fault == "another turn":
        return START_Q, ASIDE, solved(segment(HOME, ASIDE_AND_TURNED, 12), START_Q)
    if fault == "a jump at first":
        return START_Q, ASIDE, solved(segment(HOME, ASIDE, 12), START_Q + 0.3 * SIDEWAYS)
    if fault == "too fast later":  # by 0.03 rad a step at most, which the first row alone may be
        across = off(y=0.45)
        return START_Q, across, solved(segment(HOME, across, 28), START_Q)[3::4]
    assert fault == "past a limit"
    at = np.array([*START_Q[:6], 2.88])
    rows = np.tile(at, (5, 1))
    rows[:, 6] += 0.012 * np.arange(1, 6)
    assert rows[-1, 6] > LIMITS_RAD[6, 1]
    return at, kinematics.forward(rows[-1]), rows


@pytest.mark.parametrize(
    "fault", ["another place", "another turn", "a jump at first", "too fast later", "past a limit"]
)
async def test_joints_that_do_not_fit_their_segment_are_not_sent(fault: str) -> None:
    """The pose is what was asked for, and it is solved here as if none had come along."""
    at, tool, given = unfit(fault)
    own = kinematics.follow(segment(kinematics.forward(at), tool, len(given)), at)
    far = Far(space="joint")
    far.arm.q, far.arm.tool = at, kinematics.forward(at)
    async with flown(far) as (_, arm):
        ack = await arm.send_intent(pose(tool, steps=len(given), joints=given))
    if isinstance(own, kinematics.Unreachable):
        assert (ack.accepted, ack.reason, far.acts) == (False, own.why, [])
    else:
        [rows] = far.acts
        assert rows[:, :7] == pytest.approx(own) and rows[:, :7] != pytest.approx(given)


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
async def test_a_move_of_the_tools_is_sent_as_the_tools_worked_it_out(space: str) -> None:
    """`move_tool` brings joints in the one action space and none in the other, and what it brings
    is what goes out, with the lead its speeds ask for: solved here again, a long line would end
    short. The arm reads a little off where it was sent, so that what this side would solve is
    not what the tool did."""
    far = Far(space=space)
    far.arm = Trailing(space)
    async with piloted(far) as (_, arm, executor):
        await arm.send_intent(jaws(opened=True, steps=1))
        far.arm.q = far.arm.q + np.array([0.05, 0.0, -0.05, 0.0, 0.0, 0.0, 0.0])
        await arm.look()
        sent: list[Intent] = []
        send = arm.transport.send_intent

        async def noted(intent: Intent) -> Ack:
            sent.append(intent)
            return await send(intent)

        arm.transport.send_intent = noted  # type: ignore[method-assign]
        assert (await executor.run_verb("move_tool", {"y": 0.15, "z": 0.2, "yaw": 40})).ok
        brought = 0
        for intent, rows in zip(sent, far.acts[1:], strict=True):
            if "joints" in intent.params:
                joints = np.array(intent.params["joints"])
                lead = kinematics.LEAD_S * np.array(intent.params.get("speeds", 0.0 * joints))
                assert rows[:, :7] == pytest.approx(np.clip(joints + lead, *LIMITS_RAD.T))
                brought += len(joints)
            elif space == "abs_ik":
                assert rows[-1, :7] == pytest.approx(np.array(intent.params["tool"]), abs=1e-4)
        assert brought > 5 if space == "joint" else brought == 0


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
async def test_a_pose_out_of_reach_is_refused_in_words_before_it_is_sent(space: str) -> None:
    async with flown(Far(space=space)) as (far, arm):
        ack = await arm.send_intent(pose(off(z=0.9), steps=30))
        assert not ack.accepted and "too high for the arm: lower it by" in (ack.reason or "")
        assert not far.acts
        assert (await read(arm))["commanded"] == pytest.approx(HOME.tolist())


@pytest.mark.parametrize(
    ("space", "word", "goes"),
    [("abs_ik", True, True), ("abs_ik", "yes", False), ("joint", True, False)],
)
async def test_a_pose_the_simulators_own_solver_was_asked_for_is_not_asked_for_again(
    space: str, word: Any, goes: bool
) -> None:
    """A verb says that of a line it has reckoned through. Where the arm is folded here, there is
    nothing to send all the same."""
    wanted = pose(off(z=0.9), steps=30).params
    async with flown(Far(space=space)) as (far, arm):
        ack = await arm.send_intent(Intent(kind="pose", params={**wanted, "reckoned": word}))
        assert ack.accepted is goes and len(far.acts) == goes
        assert not goes or far.acts[0][-1, :7] == pytest.approx(wanted["tool"])


async def test_in_joints_a_move_faster_than_a_joint_turns_is_refused_in_words() -> None:
    across = off(y=0.45)
    async with flown(Far(space="joint")) as (far, arm):
        ack = await arm.send_intent(pose(across, steps=3))
        assert not ack.accepted and "and its limit is" in (ack.reason or "")
        assert "times as long" in (ack.reason or "") and not far.acts
        assert (await arm.send_intent(pose(across, steps=30))).accepted


# ── time ────────────────────────────────────────────────────────────────────────────────────


async def test_a_sleep_holds_the_arm_for_simulated_time_and_no_less() -> None:
    async with flown(Far(space="abs_ik")) as (far, arm):
        await arm.send_intent(pose(ASIDE, steps=3))
        began = arm.now()
        await arm.sleep(3.0)
        assert [len(rows) for rows in far.acts[1:]] == [30, 15]
        assert all(row[:7] == pytest.approx(ASIDE) for rows in far.acts[1:] for row in rows)
        assert arm.now() - began == pytest.approx(3.0)
        await arm.sleep(0.1)
        assert len(far.acts[3]) == 2, "a step and a half is two"
        for none in (0.0, -1.0):
            await arm.sleep(none)
        assert len(far.acts) == 4


async def test_a_sleep_the_far_end_will_not_play_says_so() -> None:
    async with flown() as (far, arm):
        far.script["act"] = [refusing("bad_request", "not today")]
        with pytest.raises(TransportError, match=r"the arm was not held: .* not today"):
            await arm.sleep(1.0)


# ── seeing ──────────────────────────────────────────────────────────────────────────────────


async def test_a_look_is_every_camera_with_its_depth_and_lens_and_costs_no_time() -> None:
    async with flown() as (far, arm):
        assert arm.last_look is None
        seen = await arm.look()
        assert far.asked[-1].header == {"episode": 1, "cameras": None}
        assert list(seen.cameras) == ["shoulder", "wrist"] and seen.state.steps == 0
        for spec in CAMERAS:
            got, was = seen.cameras[spec.name], picture(spec)
            for part in ("rgb", "depth", "k", "pose"):
                assert np.array_equal(getattr(got, part), getattr(was, part)), part
        assert arm.last_look is seen
        assert arm.now() == 0.0 and not far.acts


async def test_the_mcp_server_is_asked_for_jpeg_by_the_adapter_it_holds() -> None:
    """The server reads it off the adapter, and not off the transport inside it."""
    async with flown() as (_, arm):
        assert picture_format_of(arm) == "jpeg"
        assert picture_format_of(RoboLabAdapter(arm)) == "jpeg"


async def test_the_pilots_pictures_are_the_looks_the_first_camera_first() -> None:
    async with flown() as (_, arm):
        frames = await arm.get_frames()
        assert [(f.name, f.primary) for f in frames] == [("shoulder", True), ("wrist", False)]
        for frame, spec in zip(frames, CAMERAS, strict=True):
            assert np.array_equal(np.asarray(frame.image), picture(spec).rgb)
        assert arm.camera_error is None
        first = await arm.get_frame()
        assert first is not None and first.size == (8, 6)


async def test_a_camera_that_gave_no_picture_is_named() -> None:
    def wrist_only(message: wire.Message) -> bytes:
        listed, arrays = wire.cameras_out([picture(CAMERAS[1])])
        arrays["state"] = Arm().state().row()
        return wire.encode("observation", message.id, {"cameras": listed}, arrays)

    async with flown() as (far, arm):
        arm.set_window(Window("shoulder", 0, 0, 4, 4, 2))
        far.script["observe"] = [wrist_only]
        assert [f.name for f in await arm.get_frames()] == ["wrist"]
        assert arm.camera_error == "no picture came from shoulder, close_up"
        far.script["observe"] = [wrist_only]
        assert await arm.get_frame() is None
        assert len(await arm.get_frames()) == 3 and arm.camera_error is None


async def test_pictures_that_cannot_be_had_are_none_and_say_why() -> None:
    async with flown() as (far, arm):
        far.script["observe"] = [refusing("bad_request", "the simulator could not take them")]
        assert await arm.get_frames() == []
        assert arm.camera_error == "the simulator could not take them"
        assert len(await arm.get_frames()) == 2 and arm.camera_error is None


async def test_a_close_up_is_cut_from_the_same_look_and_enlarged_without_sharpening() -> None:
    async with flown() as (far, arm):
        rgb = picture(CAMERAS[0]).rgb
        arm.set_window(Window("shoulder", left=2, top=1, width=4, height=3, scale=1))
        assert arm.camera_keys == ("shoulder", "wrist", CLOSE_UP)
        frames = await arm.get_frames()
        assert [f.name for f in frames] == list(arm.camera_keys) and not frames[2].primary
        assert np.array_equal(np.asarray(frames[2].image), rgb[1:4, 2:6])

        arm.set_window(Window("shoulder", left=2, top=1, width=4, height=3, scale=5))
        close = np.asarray((await arm.get_frames())[2].image)
        assert close.shape == (15, 20, 3)
        assert close[7, 2::5, 0].tolist() == rgb[2, 2:6, 0].tolist(), "each pixel's middle is it"
        cut = rgb[1:4, 2:6].reshape(-1, 3)
        assert (close.reshape(-1, 3).min(axis=0) >= cut.min(axis=0)).all()
        assert (close.reshape(-1, 3).max(axis=0) <= cut.max(axis=0)).all()
        assert (np.diff(close[..., 0].astype(int), axis=1) >= 0).all(), "and nothing rings"

        assert far.kinds().count("observe") == 3, "one look for all of them"
        arm.set_window(None)
        assert arm.window is None and len(await arm.get_frames()) == 2


@pytest.mark.parametrize(
    ("window", "says"),
    [
        (Window("elbow", 0, 0, 2, 2, 2), "no camera is called 'elbow': there are shoulder, wrist"),
        (Window("wrist", 0, 0, 5, 2, 2), "lies inside wrist's 4 by 3 pixels"),
        (Window("wrist", -1, 0, 2, 2, 2), "lies inside wrist's 4 by 3 pixels"),
        (Window("wrist", 0, 0, 0, 2, 2), "lies inside wrist's 4 by 3 pixels"),
        (Window("wrist", 0, 0, 2, 2, 0), "lies inside wrist's 4 by 3 pixels"),
        (Window("wrist", 0, 0, 2, 2, 1.5), "whole pixels, enlarged a whole number of times"),  # type: ignore[arg-type]
        (Window("wrist", 0, 0, 2, 2, 5000), "at most 4096 pixels a side"),
    ],
)
async def test_a_close_up_of_nothing_is_refused_and_the_last_one_kept(
    window: Window, says: str
) -> None:
    async with flown() as (_, arm):
        before = Window("wrist", 0, 0, 2, 2, 2)
        arm.set_window(before)
        with pytest.raises(ValueError, match=says):
            arm.set_window(window)
        assert arm.window is before


# ── the heartbeat ───────────────────────────────────────────────────────────────────────────


async def test_a_heartbeat_is_answered_while_a_segment_plays_and_moves_no_clock() -> None:
    async with flown() as (far, arm):
        far.go.clear()
        move = asyncio.create_task(arm.send_intent(pose()))
        await far.playing.wait()
        for _ in range(3):
            await arm.heartbeat()
        assert far.kinds()[2:] == ["act", "status", "status", "status"]
        assert not move.done() and arm.now() == 0.0
        far.go.set()
        assert (await move).accepted


async def test_a_far_end_that_hangs_fails_the_heartbeat_and_its_late_answer_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late: list[wire.Message] = []

    def held(message: wire.Message) -> bytes:
        late.append(message)
        return b""

    async with flown() as (far, arm):
        far.script["status"] = [held, lambda now: far.status(late[0]) + far.status(now)]
        with monkeypatch.context() as hurried:
            hurried.setattr(end, "STATUS_S", 0.05)
            with pytest.raises(HeartbeatError, match=r"no answer to status within 0.05 s"):
                await arm.heartbeat()
        await arm.heartbeat()
        assert far.kinds().count("hello") == 1, "and the connection still stands"


@pytest.mark.parametrize(
    "changed", [{"episode": 2}, {"run": 7}, {"phase": "over"}, {"ended_by_pilot": True}]
)
async def test_a_heartbeat_that_finds_another_episode_ends_this_one(
    changed: dict[str, Any],
) -> None:
    async with flown() as (far, arm):
        await arm.heartbeat()
        assert (await read(arm))["over"] is False
        far.is_now(**changed)
        await arm.heartbeat()
        assert (await read(arm))["over"] is True


# ── a connection that drops ─────────────────────────────────────────────────────────────────


async def test_a_dropped_connection_is_opened_again_and_bound_to_the_same_episode() -> None:
    async with flown() as (far, arm):
        far.script["observe"] = [hang_up]
        assert len((await arm.look()).cameras) == 2
        assert far.kinds() == ["hello", "observe", "observe", "hello", "observe"]
        assert far.asked[-1].header["episode"] == 1
        assert (await arm.send_intent(pose())).accepted


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
@pytest.mark.parametrize("played", [0, 2, 5])
async def test_a_segment_whose_answer_is_lost_is_counted_by_the_arm_and_never_sent_again(
    played: int, space: str
) -> None:
    async with flown(Far(space=space)) as (far, arm):

        def then_hang_up(message: wire.Message) -> bytes:
            far.plays(message, played)
            raise HangUp

        far.script["act"] = [then_hang_up]
        ack = await arm.send_intent(pose(ASIDE, steps=5, closed=True))
        if played == 5:
            assert ack.accepted
        else:
            assert f"{played} of the 5 steps were played" in (ack.reason or "")
        assert len(far.acts) == 1 and far.kinds().count("hello") == 2
        extras = await read(arm)
        path = [HOME, *segment(HOME, ASIDE, 5)]
        assert extras["commanded"] == pytest.approx(path[played].tolist())
        assert extras["closed"] is (played > 0) and extras["over"] is False
        assert arm.now() == pytest.approx(played * STEP_S)
        assert (await arm.send_intent(pose(HOME, steps=5))).accepted
        if space == "abs_ik":
            assert far.acts[1][-1, :7] == pytest.approx(HOME)


async def test_a_segment_that_was_never_answered_is_entered_before_the_next_goes_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with flown(Far(space="abs_ik")) as (far, arm):

        def plays_and_says_nothing(message: wire.Message) -> bytes:
            far.plays(message)
            return b""

        far.script["act"] = [plays_and_says_nothing]
        with monkeypatch.context() as hurried:
            hurried.setattr(end, "ACT_S", 0.05)
            with pytest.raises(TransportError, match="so the move may still be playing"):
                await arm.send_intent(pose(ASIDE, steps=5))
        await arm.send_intent(pose(HOME, steps=2))
        assert far.kinds()[2:] == ["act", "observe", "act"]
        assert far.acts[1][0, :7] == pytest.approx((ASIDE + HOME) / 2)


async def test_a_connection_that_dropped_while_nothing_was_asked_costs_no_move() -> None:
    async with flown() as (far, arm):
        far.drop()
        link = arm._link
        assert link is not None
        await until_async(lambda: link.lost, what="the drop was never noticed")
        assert (await arm.send_intent(pose())).accepted
        assert far.kinds() == ["hello", "observe", "hello", "observe", "act"]


async def test_a_reset_that_comes_with_a_part_of_the_answer_is_noticed() -> None:
    """Both in one turn of the loop, as Windows' own loop hands them over: the reader has been
    woken for the bytes by the time it is told of the loss, and goes on waiting for the rest of
    the answer."""
    async with flown() as (far, arm):
        far.go.clear()
        move = asyncio.create_task(arm.send_intent(pose()))
        await far.playing.wait()
        assert arm._link is not None
        heard = arm._link._writer.transport.get_protocol()
        assert isinstance(heard, asyncio.Protocol)
        answer = wire.encode("played", 1, {"played": 5, "over": False})
        heard.data_received(answer[: wire.HEAD.size])
        for _ in range(3):
            await asyncio.sleep(0)  # the reader's turn: it waits for the header now
        heard.data_received(answer[wire.HEAD.size : wire.HEAD.size + 3])
        heard.connection_lost(ConnectionResetError("reset"))
        far.go.set()
        assert (await move).accepted
        assert len(far.acts) == 1 and far.kinds().count("hello") == 2


async def test_two_that_notice_a_drop_at_once_open_one_connection() -> None:
    async with flown() as (far, arm):
        far.go.clear()
        move = asyncio.create_task(arm.send_intent(pose()))
        await far.playing.wait()
        far.script["status"] = [hang_up]
        await asyncio.gather(arm.heartbeat(), arm.heartbeat())
        far.go.set()
        await move
        assert far.kinds().count("hello") == 2


@pytest.mark.parametrize("only", [None, 1])
@pytest.mark.parametrize("instruction", [INSTRUCTION, "do another thing"])
async def test_an_episode_that_moved_on_behind_a_drop_is_over(
    instruction: str, only: int | None
) -> None:
    async with flown(only=only) as (far, arm):
        if instruction == INSTRUCTION:
            far.begin()
        else:
            far.is_now(instruction=instruction)
        far.script["observe"] = [hang_up]
        far.drop()
        with pytest.raises(EpisodeOver):
            await arm.look()
        ack = await arm.send_intent(pose())
        assert (ack.accepted, ack.reason) == (False, EPISODE_OVER)
        assert not far.acts and far.roles()[-1] == "pilot"


async def test_a_simulator_started_again_is_another_episode_though_the_number_is_the_same() -> None:
    async with flown() as (far, arm):
        await arm.send_intent(pose())
        far.arm = Arm()
        far.script["observe"] = [hang_up]
        with pytest.raises(EpisodeOver):
            await arm.look()
        assert (await read(arm))["over"] is True


async def test_a_far_end_that_cannot_be_reached_again_stays_lost_in_words() -> None:
    async with flown() as (far, arm):
        far.script = {"observe": [hang_up], "hello": [hang_up]}
        with pytest.raises(TransportError) as lost:
            await arm.look()
        said = str(lost.value)
        assert "was lost (the far end closed it), and opening it again failed" in said
        asked = len(far.asked)
        with pytest.raises(HeartbeatError) as beat:
            await arm.heartbeat()
        with pytest.raises(TransportError) as moved:
            await arm.send_intent(pose())
        assert str(beat.value) == str(moved.value) == said
        assert len(far.asked) == asked, "and nobody tries again"


@pytest.mark.parametrize(
    ("script", "hurried", "asks"),
    [
        ({"status": [hang_up, hang_up]}, "", "heartbeat"),
        ({"status": [hang_up], "hello": [hang_up]}, "", "heartbeat"),
        ({"status": [hang_up], "hello": [another_wire]}, "", "heartbeat"),
        ({"status": [refusing("bad_request", "no")]}, "", "heartbeat"),
        ({"status": [silence]}, "STATUS_S", "heartbeat"),
        ({"observe": [refusing("bad_request", "no")]}, "", "look"),
        ({"act": [refusing("bad_request", "no")]}, "", "sleep"),
        ({"act": [silence]}, "ACT_S", "sleep"),
    ],
)
async def test_what_goes_wrong_in_a_session_is_said_without_the_adapters_name(
    script: dict[str, list[Step]], hurried: str, asks: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pilot reads it, and is not told whose benchmark it flies in."""
    async with flown() as (far, arm):
        far.script = {kind: list(steps) for kind, steps in script.items()}
        if hurried:
            monkeypatch.setattr(end, hurried, 0.05)
        ask = {"heartbeat": arm.heartbeat, "look": arm.look, "sleep": lambda: arm.sleep(1.0)}
        with pytest.raises(TransportError) as said:
            await ask[asks]()
    assert not NAMED.search(str(said.value))


# ── peers that are not what they say ────────────────────────────────────────────────────────


def _observation(**changed: Any) -> Step:
    """An observation of the arm, but for these of its arrays (None leaves one out)."""

    def step(message: wire.Message) -> bytes:
        listed, arrays = wire.cameras_out([picture(c) for c in CAMERAS])
        arrays["state"] = Arm().state().row()
        for name, value in changed.items():
            name = name.replace("__", ".")
            arrays.pop(name, None)
            if value is not None:
                arrays[name] = value
        return wire.encode("observation", message.id, {"cameras": listed}, arrays)

    return step


def _half(message: wire.Message) -> bytes:
    whole = _observation()(message)
    assert whole is not None
    raise HangUp(whole[: len(whole) // 2])


def _from_a_camera_nobody_listed(message: wire.Message) -> bytes:
    listed, arrays = wire.cameras_out([picture(wire.CameraSpec("elbow", 4, 3))])
    arrays["state"] = Arm().state().row()
    return wire.encode("observation", message.id, {"cameras": listed}, arrays)


NO_STEPS = Arm().state().row()
NO_STEPS[1] = np.nan


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        (lambda _: b"HTTP/1.1 400 Bad Request\r\n\r\n", "not this wire"),
        (lambda _: wire.HEAD.pack(wire.MAGIC, wire.MAX_HEADER + 1, 0), "more than this wire takes"),
        (lambda _: wire.HEAD.pack(wire.MAGIC, 5, 0) + b"{nope", "a header that is not JSON"),
        (lambda _: wire.HEAD.pack(wire.MAGIC, 2, 0) + b"[]", "a header that is not an object"),
        (lambda m: wire.encode("observation", m.id + 9, {}), "answered something nobody asked"),
        (lambda m: wire.encode("played", m.id, {}), "answered observe with played"),
        (lambda _: wire.encode("refused", 0, {"why": "a bad\nhead"}), "far end broke off: a bad"),
        (_half, "ended inside a message"),
        (_observation(state=None), "carries no state"),
        (_observation(state=np.zeros(16)), "state has shape"),
        (_observation(state=NO_STEPS), "step count is not a count"),
        (_observation(wrist__rgb=np.zeros((9, 9, 3), np.uint8)), "wrist.rgb has shape"),
        (_observation(wrist__depth=None), "carries no wrist.depth"),
        (_from_a_camera_nobody_listed, "a picture from elbow, which the welcome did not list"),
    ],
)
async def test_an_answer_that_is_none_ends_in_words(answer: Step, says: str) -> None:
    async with flown() as (far, arm):
        far.script["observe"] = [answer, answer]
        with pytest.raises(TransportError) as lost:
            await arm.look()
        assert "was opened again and lost again" in str(lost.value) and says in str(lost.value)
        assert len((await arm.look()).cameras) == 2, "and one that comes to its senses is heard"


def _said_to_have_played(played: Any = 5, over: Any = False, trace: int = 5) -> Step:
    def step(message: wire.Message) -> bytes:
        state = Arm().state().row()
        rows = np.tile(state, (trace, 1))
        said = {"played": played, "over": over}
        return wire.encode("played", message.id, said, {"state": state, "trace": rows})

    return step


@pytest.mark.parametrize(
    "answer",
    [
        _said_to_have_played(played=99),
        _said_to_have_played(played=-1),
        _said_to_have_played(played="5"),
        _said_to_have_played(played=[[[]]]),
        _said_to_have_played(over="no"),
        _said_to_have_played(trace=6),
        lambda m: wire.encode("played", m.id, {"played": 5, "over": False}),
    ],
)
async def test_an_act_answered_with_nonsense_is_counted_by_the_arm(answer: Step) -> None:
    async with flown() as (far, arm):
        far.script["act"] = [answer]
        ack = await arm.send_intent(pose(steps=5))
        assert not ack.accepted and "0 of the 5 steps were played" in (ack.reason or "")
        assert (await read(arm))["commanded"] == pytest.approx(HOME.tolist())


# ── a verb that is ended ────────────────────────────────────────────────────────────────────


async def test_a_verb_ended_in_a_segment_leaves_it_playing_and_the_books_right() -> None:
    async with flown() as (far, arm):
        far.go.clear()
        move = asyncio.create_task(arm.send_intent(pose(ASIDE, steps=5)))
        await far.playing.wait()
        move.cancel()
        with pytest.raises(asyncio.CancelledError):
            await move
        reading = asyncio.create_task(arm.get_state())
        await arm.heartbeat()  # a whole round trip, in which a reading that did not wait came back
        assert not reading.done(), "where the arm is, is where it is once the segment has played"
        far.go.set()
        state = await reading
        for said in ("tool", "commanded"):
            assert state.extras[said] == pytest.approx(ASIDE.tolist(), abs=1e-6)
        assert state.t == pytest.approx(5 * STEP_S)


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
@pytest.mark.parametrize(
    "ended", ["by its verb", "by a stop", "with its verb", "for want of an answer"]
)
async def test_after_a_move_that_ends_early_the_arm_is_held_where_it_stands(
    ended: str, space: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is on its way there, and the pose sent last is ahead of it. A hold of that one would
    take it on."""
    far = Far(space=space)
    far.arm = Trailing(space)

    def plays_and_says_nothing(message: wire.Message) -> bytes:
        far.plays(message)
        return b""

    async with flown(far) as (_, arm):
        if ended == "by its verb":
            assert (await arm.send_intent(pose(ASIDE))).accepted
            arm.let_off()
        elif ended == "by a stop":
            assert (await arm.send_intent(pose(ASIDE))).accepted
            await arm.stop()
        elif ended == "with its verb":
            far.go.clear()
            move = asyncio.create_task(arm.send_intent(pose(ASIDE)))
            await far.playing.wait()
            move.cancel()
            with pytest.raises(asyncio.CancelledError):
                await move
            far.go.set()
        else:
            far.script["act"] = [plays_and_says_nothing]
            with monkeypatch.context() as hurried, pytest.raises(TransportError):
                hurried.setattr(end, "ACT_S", 0.05)
                await arm.send_intent(pose(ASIDE))
        extras = await read(arm)
        stood = far.arm.tool.copy()
        assert math.dist(stood[:3], HOME[:3]) > 0.03 < math.dist(stood[:3], ASIDE[:3])
        assert extras["commanded"] == pytest.approx(extras["tool"])
        assert extras["q_sent"] == (extras["q"] if space == "joint" else None)
        await arm.sleep(1.0)
        assert far.arm.steps == 20 and far.arm.tool == pytest.approx(stood)


async def test_an_arm_that_cannot_be_read_keeps_what_it_was_sent() -> None:
    """There is no saying where it stands. Held as it was, time can pass, and the next reading
    may be one."""
    async with flown() as (far, arm):
        assert (await arm.send_intent(pose(ASIDE))).accepted
        far.arm.short[0] = math.nan
        await arm.look()
        arm.let_off()
        extras = await read(arm)
        assert extras["tool"] is None and extras["commanded"] == pytest.approx(ASIDE.tolist())
        await arm.sleep(STEP_S)
        assert len(far.acts) == 2


async def test_a_segment_that_has_not_gone_out_when_its_verb_ends_does_not_go() -> None:
    """And the one that another verb waits for is not touched by it: that move goes on."""
    far = Far()
    far.arm = Trailing("joint")
    async with flown(far) as (_, arm):
        far.go.clear()
        first = asyncio.create_task(arm.send_intent(pose(ASIDE)))
        await far.playing.wait()
        second = asyncio.create_task(arm.send_intent(pose(HOME)))
        await arm.heartbeat()
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        far.go.set()
        assert (await first).accepted
        assert (await read(arm))["commanded"] == pytest.approx(ASIDE.tolist(), abs=1e-6)
        assert len(far.acts) == 1


async def test_a_close_in_the_middle_of_a_segment_ends_whoever_waits_for_it() -> None:
    async with flown() as (far, arm):
        far.go.clear()
        move = asyncio.create_task(arm.send_intent(pose()))
        await far.playing.wait()
        await arm.close()
        with pytest.raises(TransportError, match="closed from here"):
            await move


async def test_a_connect_that_is_cancelled_leaves_no_connection() -> None:
    far = Far(running=False)
    async with listening(far) as address:
        connecting = asyncio.create_task(RoboLabTransport(address).connect())
        await until_async(lambda: "status" in far.kinds(), what="it never waited for an episode")
        connecting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connecting
        await until_async(lambda: not far.writers, what="the connection stayed open")


# ── the arm as a robot ──────────────────────────────────────────────────────────────────────


async def stretch(ctx: VerbContext, _params: Any) -> VerbResult:
    """Three segments, one after another, as a tool cuts a move."""
    for tool in (ASIDE, HOME, ASIDE):
        ack = await ctx.transport.send_intent(pose(tool))
        if not ack.accepted:
            return VerbResult.fail(ack.reason or "refused, with no reason")
    return VerbResult.success("there, back and there")


@contextlib.asynccontextmanager
async def piloted(
    far: Far | None = None, **fields: Any
) -> AsyncIterator[tuple[Far, RoboLabAdapter, Executor]]:
    """A far end, the arm connected to it as `robolab:sim`, and an executor over that with
    `stretch` among its verbs."""
    far = far or Far()
    async with listening(far) as address:
        arm = make("sim", address=address)
        try:
            await arm.connect()
            executor = executor_for(arm, with_manifest=True, confirm=allow_all, **fields)
            executor.registry.register(
                Verb("stretch", "Out, back and out.", stretch, timeout_s=HANG_S)
            )
            yield far, arm, executor
        finally:
            await arm.close()


async def test_every_tool_but_stop_is_refused_once_the_episode_is_over() -> None:
    async with piloted() as (far, arm, executor):
        moved = await executor.run_verb("stretch")
        assert moved.ok and len(far.acts) == 3
        assert (await executor.run_verb("report_state")).ok
        far.is_now(phase="over")
        await arm.heartbeat()
        for verb in ("observe", "report_state"):
            refused = await executor.run_verb(verb)
            assert not refused.ok and EPISODE_OVER in refused.summary
        after = await executor.run_verb("stretch")
        assert not after.ok and EPISODE_OVER in after.summary
        stopped = await executor.run_verb("stop")
        assert stopped.ok and "velocity" not in stopped.summary, "which this arm has none of"
        assert len(far.acts) == 3


async def test_an_abort_lets_the_segment_play_out_and_sends_no_other() -> None:
    async with piloted() as (far, arm, executor):
        far.go.clear()
        running = asyncio.create_task(executor.run_verb("stretch"))
        await far.playing.wait()
        executor.abort.set()
        far.go.set()
        with pytest.raises(Aborted):
            await running
        extras = (await arm.get_state()).extras
        assert extras["commanded"] == pytest.approx(ASIDE.tolist(), abs=1e-5)
        assert len(far.acts) == 1 and arm.now() == pytest.approx(5 * STEP_S)


@pytest.mark.parametrize("space", ["joint", "abs_ik"])
@pytest.mark.parametrize("ended", ["by a stop", "by a refusal", "by a cancel", "by an abort"])
async def test_a_tool_that_ends_early_leaves_nothing_for_the_next_to_go_on_with(
    ended: str, space: str
) -> None:
    """The arm is on its way and trails what it was sent. Where the tool ended is where it
    stays, though the next one lets a second pass."""
    far, middle = Far(space=space), asyncio.Event()
    far.arm = Trailing(space)

    def holds_it(_message: wire.Message) -> None:
        far.go.clear()  # for the segment after this one
        middle.set()

    last = refusing("bad_request", "not today") if ended == "by a refusal" else holds_it
    far.script["act"] = [truth, truth, truth, last]
    async with piloted(far) as (_, arm, executor):
        there = {"x": 0.5, "y": 0.2, "z": 0.25}
        move = asyncio.create_task(executor.run_verb("move_tool", there))
        if ended != "by a refusal":
            await middle.wait()
            if ended == "by a stop":
                assert (await executor.run_verb("stop")).ok
            elif ended == "by a cancel":
                move.cancel()
            else:
                executor.abort.set()
            far.go.set()
        [said] = await asyncio.gather(move, return_exceptions=True)
        assert not getattr(said, "ok", False), said
        executor.abort.clear()
        point = (await arm.get_state()).extras["tool"][:3]
        stood = far.arm.tool.copy()
        assert math.dist(point, HOME[:3]) > 0.03 and point[2] > 0.3, "on its way"
        waited = await executor.run_verb("wait", {"seconds": 1})
        assert waited.ok, (said, waited.summary)
        assert far.arm.tool == pytest.approx(stood, abs=1e-4), said


async def test_a_dry_run_sends_nothing() -> None:
    async with piloted(dry_run=True) as (far, _arm, executor):
        await executor.run_verb("stretch")
        assert (await executor.run_verb("report_state")).ok
        assert not far.acts


@contextlib.asynccontextmanager
async def served(far: Far) -> AsyncIterator[tuple[RoboLabAdapter, ClientSession, str]]:
    """The arm behind the MCP server, a pilot's session with it, and the server's first
    words."""
    async with listening(far) as address:
        arm = make("sim", address=address)
        serving, _team = build_team_server(
            {"droid-01": arm},
            manifests={"droid-01": describe("sim")},
            yes=True,
            memory=False,
            log=False,
            heartbeat_period_s=0.01,
        )
        low = serving._lowlevel_server
        async with create_client_server_memory_streams() as (ours, theirs):
            options = low.create_initialization_options()
            task = asyncio.create_task(low.run(theirs[0], theirs[1], options))
            try:
                async with ClientSession(ours[0], ours[1]) as client:
                    yield arm, client, (await client.initialize()).instructions or ""
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


async def test_a_session_that_looks_judges_and_stops_lets_no_simulated_time_pass() -> None:
    """Over the MCP server, as a pilot flies it: what costs the episode time is a move, and
    nothing the server does by itself."""
    far = Far()
    async with served(far) as (arm, client, instructions):
        assert "Time passes only while a move plays" in instructions
        listed = await client.call_tool("robot_list_verbs", {})
        names = [verb.name for verb in describe("sim").verbs]
        assert all(name in json.dumps(listed.structured_content) for name in names)
        judged = {"verdict": "feasible", "reason": "in reach"}
        await client.call_tool("robot_assess_task", judged)
        looked = await client.call_tool("robot_observe", {})
        assert [part.type for part in looked.content].count("image") == 2
        for verb in ("report_state", "stop"):
            ran = await client.call_tool("robot_run_verb", {"verb": verb})
            assert ran.structured_content is not None
            assert ran.structured_content["ok"], ran.structured_content
        beats = far.kinds().count("status")
        await until_async(lambda: far.kinds().count("status") > beats + 2)
    assert "act" not in far.kinds() and arm.now() == 0.0
    assert (far.now.phase, far.kinds().count("end")) == ("running", 0), "and it ends no episode"


async def test_a_chain_that_ends_with_a_look_brings_the_pictures() -> None:
    """Run as a verb, this arm's `observe` takes no picture, since none would reach the pilot. At
    the end of a chain they do."""
    async with served(Far()) as (_arm, client, _):
        judged = {"verdict": "feasible", "reason": "in reach"}
        await client.call_tool("robot_assess_task", judged)
        steps = [{"verb": "wait", "params": {"seconds": 0.2}}, {"verb": "observe"}]
        ran = await client.call_tool("robot_run_verbs", {"steps": steps})
        kinds = [part.type for part in ran.content]
        report = json.loads(ran.content[0].text)
        assert (report["ok"], [step["verb"] for step in report["steps"]]) == (
            True,
            ["wait", "observe"],
        ), report
        assert kinds.count("image") == 2
        alone = await client.call_tool("robot_run_verb", {"verb": "observe"})
        assert alone.structured_content is not None and not alone.structured_content["ok"]


async def test_no_word_the_server_hands_the_pilot_names_the_benchmark() -> None:
    """Not its instructions, its tools, the arm's data or an answer, also where the connection
    is lost for good. What is left is `robot_list`'s `adapter`, which is the core's word and
    the name this robot goes by. And that the arm is simulated is told by nothing but the fault of
    a lost connection."""
    far = Far()
    far.welcome |= {"engine": "robolab", "versions": {"robolab": "1"}}
    async with served(far) as (_arm, client, instructions):
        said = {"instructions": instructions}
        said["tools"] = (await client.list_tools()).model_dump_json()

        async def ask(tool: str, **given: Any) -> None:
            answer = await client.call_tool(tool, given)
            texts = [part.text for part in answer.content if part.type == "text"]
            said[f"{tool} {given}"] = " ".join(texts)

        await ask("robot_list_verbs")
        await ask("robot_assess_task", verdict="feasible", reason="in reach")
        await ask("robot_observe")
        for verb, params in (("move_tool", {"z": 0.3}), ("move_tool", {"z": 3.0}), ("pick", {})):
            await ask("robot_run_verb", verb=verb, params=params)
        await ask("robot_list")
        assert not {what for what, words in said.items() if SIMULATED.search(words)}
        del said["robot_list {}"]  # it is asked again below, less the adapter's name
        far.script = {"act": [hang_up], "hello": [hang_up]}
        await ask("robot_run_verb", verb="wait", params={"seconds": 1})
        listed = (await client.call_tool("robot_list", {})).structured_content
        assert listed is not None
        [row] = listed["robots"]
        assert (row.pop("adapter"), row["backend"]) == ("robolab", "sim")  # `pack` tells the form
        assert "opening it again failed" in row["health_reason"]
        said["robot_list"] = json.dumps(listed)
    assert not {what for what, words in said.items() if NAMED.search(words)}


async def test_everything_a_verb_is_promised_is_the_transports_own() -> None:
    async with piloted() as (far, arm, _executor):
        flown_by = arm.transport
        assert arm.move_lock is flown_by.move_lock
        assert (arm.step_s, arm.now(), arm.stop_error) == (STEP_S, 0.0, None)
        assert await arm.look() is arm.last_look is flown_by.last_look
        window = Window("wrist", 0, 0, 2, 2, 3)
        arm.set_window(window)
        assert arm.window is flown_by.window is window
        assert [f.name for f in await arm.get_frames()] == list(arm.camera_keys)
        first = await arm.get_frame()
        assert first is not None and arm.camera_error is None
        await arm.sleep(STEP_S)
        await arm.stop()
        assert len(far.acts) == 1 and arm.last_trace is flown_by.last_trace is not None
        far.arm.short = off(x=0.01) - HOME
        await arm.look()
        arm.let_off()
        assert (await arm.get_state()).extras["commanded"][0] == pytest.approx(HOME[0] - 0.01)
        assert await arm.go_to_rest() == RestResult.none(NO_REST_POSE)
        assert arm.close_bound_s == flown_by.close_bound_s
        assert (arm.mobility, arm.supports_hand_off, arm.supports_rest_pose) == (
            "none",
            False,
            False,
        )


async def test_the_state_can_be_followed_and_that_moves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(end, "SUBSCRIBE_S", 0.0)
    async with piloted() as (far, arm, _executor):
        seen = [item async for _, item in _first(3, arm.subscribe("state"))]
        assert [item["topic"] for item in seen] == ["state"] * 3
        assert seen[0]["extras"]["episode"] == 1 and not far.acts


async def _first(count: int, items: AsyncIterator[Any]) -> AsyncIterator[tuple[int, Any]]:
    for i in range(count):
        yield i, await anext(items)


async def test_its_health_is_the_far_ends_word_and_the_episodes() -> None:
    async with piloted() as (far, arm, _executor):
        well = await arm.health()
        assert well.ok and well.extras["engine"] == "scripted"
        assert (well.extras["episode"], well.extras["over"]) == (1, False)
        far.script = {"status": [hang_up], "hello": [hang_up]}
        ill = await arm.health()
        assert not ill.ok and "opening it again failed" in (ill.reason or "")


# ── the arm as data ─────────────────────────────────────────────────────────────────────────


async def test_what_is_known_before_a_connection_is_what_is_known_after_one() -> None:
    async with piloted() as (_far, arm, _executor):
        assert arm.manifest is not None
        connected, static = arm.manifest.model_dump(), describe("sim").model_dump()
        said = {k: connected["extras"].pop(k) for k in list(connected["extras"]) if k not in static}
        flown_with = {k: said[k] for k in said if k not in static["extras"]}
        connected["extras"] = {k: said[k] for k in said if k in static["extras"]}
        assert connected == static
        assert flown_with == {
            "engine": "scripted",
            "versions": {"scripted": "1"},
            "action_space": "joint",
            "step_s": STEP_S,
            # as every robot's: the core reads names here, and joins them
            "cameras": [camera.name for camera in CAMERAS],
            "camera_sizes": {c.name: [c.width, c.height] for c in CAMERAS},
        }


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_manifest_is_built_from_whatever_tools_there_are(backend: str) -> None:
    arm = describe(backend)
    names = arm.verb_names()
    assert names == [*(name for name in robolab_verbs() if name != "stop"), "stop"]
    assert [verb.name for verb in arm.verbs if verb.core] == ["observe", "report_state", "stop"]
    assert arm.preconditions == {name: ["episode_running"] for name in names if name != "stop"}
    assert set(conditions()) == {"episode_running"}
    registry = registry_from_manifest(arm, make(backend))
    assert registry.names() == names
    assert "Nothing is sent, because nothing has to be" in registry.get("stop").description
    assert not set(NOT_OFFERED) & set(names) and arm.not_offered() == NOT_OFFERED
    assert arm.datasheet is not None and arm.datasheet.manipulator == "gripper"


def test_the_robots_row_says_where_it_runs_and_what_has_run() -> None:
    row = info("robolab")
    assert (row.backends, row.extra) == (("mock", "sim"), "roboglot[robolab]")
    assert row.tiers["mock"].name == "rehearsed"
    sim = row.tiers["sim"]
    assert (sim.name, sim.owner, sim.date) == ("bound", None, None), "nobody has named either yet"
    assert all(refusal(RobotSpec("robolab", backend)) is None for backend in BACKENDS)
    assert parse_address(CONNECT["sim"].default) == ("127.0.0.1", DEFAULT_PORT, None)
    assert (REPO / (CONNECT["sim"].docs or "")).is_file()


def test_the_first_cameras_lens_is_the_worlds() -> None:
    k = play.intrinsics(play.CAMERAS[0].name)
    wide = 2 * math.degrees(math.atan(play.CAMERAS[0].width / 2 / k[0, 0]))
    assert pytest.approx(wide, abs=0.05) == FIRST_CAMERA_FOV_DEG
    assert describe("sim").limits["camera_fov_deg"] == FIRST_CAMERA_FOV_DEG


@pytest.mark.parametrize(
    ("backend", "given", "says"),
    [
        ("sim", {"address": "10.0.0.5:8795"}, "ssh -L 8795:127.0.0.1:8795"),
        ("sim", {"camera_url": "http://127.0.0.1/x"}, "has the simulator's own cameras"),
        ("mock", {"camera_url": ["http://127.0.0.1/x"]}, "has the simulator's own cameras"),
        ("sim", {"rest_pose": {"a": 1.0}}, "rest pose"),
        ("mock", {"address": "127.0.0.1:8795"}, "starts a world of its own"),
    ],
)
def test_a_flag_with_nowhere_to_go_is_refused_in_words(
    backend: str, given: dict[str, Any], says: str
) -> None:
    with pytest.raises((AdapterError, TransportError), match=says):
        make(backend, **given)


def test_a_backend_nobody_has_is_refused_and_making_a_mock_starts_nothing() -> None:
    with pytest.raises(ValueError, match="unknown robolab backend 'real'"):
        make("real")
    arm = make("mock", robot_id="other-02")
    assert arm.robot_id == "other-02"
    assert isinstance(arm.transport.world, FakeWorld) and arm.transport.world.process is None
    assert make("sim").transport.port == DEFAULT_PORT


# ── the mock's process ──────────────────────────────────────────────────────────────────────


class RollCall:
    """Where a stand-in for the world connects as it starts. The system closes that connection
    with the process, whoever ends it, which says on every system that it has gone."""

    def __init__(self) -> None:
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(HANG_S)
        self._here: list[socket.socket] = []

    def world(self, then: str) -> FakeWorld:
        """A world that runs these lines once it has connected."""
        port = self._listener.getsockname()[1]
        lines = (
            "import json, os, socket, sys, time",
            f"held = socket.create_connection(('127.0.0.1', {port}))",
            then,
        )
        return FakeWorld([sys.executable, "-P", "-u", "-c", "\n".join(lines)])

    async def came(self) -> socket.socket:
        held, _ = await asyncio.to_thread(self._listener.accept)
        held.settimeout(HANG_S)
        self._here.append(held)
        return held

    @staticmethod
    async def went(held: socket.socket) -> bool:
        try:
            return await asyncio.to_thread(held.recv, 1) == b""
        except ConnectionResetError:
            return True

    def close(self) -> None:
        for held in (*self._here, self._listener):
            held.close()


@pytest.fixture
def roll_call() -> Iterator[RollCall]:
    call = RollCall()
    try:
        yield call
    finally:
        call.close()


def port_line(port: int = 5) -> str:
    return f"print(json.dumps({{'port': {port}, 'pid': os.getpid()}}))"


STAYS = "time.sleep(120)"
"""A world that does not end when its stdin closes, and that ends by itself all the same should a
test leave it."""


async def test_a_world_gives_its_port_and_ends_by_itself_with_its_stdin(
    roll_call: RollCall,
) -> None:
    world = roll_call.world(f"{port_line(54321)}\nsys.stdin.read()")
    try:
        assert await world.start() == 54321
        held = await roll_call.came()
        assert await world.last_words() is None, "it runs"
    finally:
        await world.close()
    assert world.process is not None and world.process.returncode == 0, "it was not killed"
    assert await roll_call.went(held)
    await world.close()


async def test_a_world_that_does_not_end_is_killed(
    roll_call: RollCall, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock, "END_S", 0.0)
    world = roll_call.world(f"{port_line()}\n{STAYS}")
    try:
        await world.start()
        held = await roll_call.came()
    finally:
        await world.close()
    assert world.process is not None and world.process.returncode != 0
    assert await roll_call.went(held)


@pytest.mark.parametrize(
    ("then", "says"),
    [
        ("sys.exit('no table to stand on')", r"gave no port\. .* ended \(exit 1\): no table to"),
        ("print('hello')\n" + STAYS, "wrote 'hello' where its port goes"),
        ("print('[1, 2]')\n" + STAYS, r"wrote '\[1, 2\]' where its port goes"),
        ("print(json.dumps({'port': 0}))\n" + STAYS, "where its port goes"),
    ],
)
async def test_a_world_with_no_port_to_give_is_ended_and_says_so(
    then: str, says: str, roll_call: RollCall, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock, "END_S", 0.0)
    monkeypatch.setattr(mock, "WORDS_S", 0.2 if STAYS in then else HANG_S)
    world = roll_call.world(then)
    with pytest.raises(TransportError, match=says):
        await world.start()
    assert await roll_call.went(await roll_call.came())


async def test_a_world_that_never_says_a_port_is_given_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("START_S", "END_S", "WORDS_S"):
        monkeypatch.setattr(mock, name, 0.0)
    world = FakeWorld([sys.executable, "-c", "import time; time.sleep(120)"])
    with pytest.raises(TransportError, match="said no port within 0 s"):
        await world.start()
    assert world.process is not None and world.process.poll() is not None


async def test_a_program_that_is_not_there_is_said_so() -> None:
    with pytest.raises(TransportError, match="the mock's world did not start"):
        await FakeWorld(["no-such-program-anywhere"]).start()


async def test_a_start_that_is_cancelled_leaves_no_world(
    roll_call: RollCall, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock, "END_S", 0.0)
    starting = asyncio.create_task(roll_call.world(STAYS).start())
    held = await roll_call.came()
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert await roll_call.went(held)


async def test_a_connect_that_is_cancelled_takes_its_world_with_it(
    roll_call: RollCall, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock, "END_S", 0.0)
    far = Far(running=False)
    async with listening(far) as address:
        world = roll_call.world(f"{port_line(parse_address(address)[1])}\n{STAYS}")
        connecting = asyncio.create_task(RoboLabTransport(name="mock", world=world).connect())
        held = await roll_call.came()
        await until_async(lambda: "status" in far.kinds(), HANG_S, what="it never connected")
        connecting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connecting
        assert await roll_call.went(held)


async def test_a_world_that_shuts_down_before_an_episode_says_why(
    roll_call: RollCall, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock, "WORDS_S", HANG_S)
    far = Far(running=False)
    far.is_now(phase="closing")
    async with listening(far) as address:
        line = port_line(parse_address(address)[1])
        world = roll_call.world(f"{line}\nsys.exit('no arm to move')")
        with pytest.raises(TransportError, match=r"shutting down\. .*\(exit 1\): no arm to move"):
            await RoboLabTransport(name="mock", world=world).connect()


async def test_a_world_that_dies_under_a_session_says_its_last_words(roll_call: RollCall) -> None:
    far = Far()
    async with listening(far) as address:
        port = parse_address(address)[1]
        dies = f"{port_line(port)}\nsys.stdin.read()\nsys.exit('the table fell over')"
        world = roll_call.world(dies)
        arm = RoboLabTransport(name="mock", world=world)
        try:
            await arm.connect()
            held = await roll_call.came()
            assert world.process is not None and world.process.stdin is not None
            world.process.stdin.close()
            assert await roll_call.went(held)
            far.script = {"observe": [hang_up], "hello": [hang_up]}
            with pytest.raises(TransportError, match=r"ended \(exit 1\): the table fell over"):
                await arm.look()
        finally:
            await arm.close()


# ── the real far end ────────────────────────────────────────────────────────────────────────


class Engine(threading.Thread):
    """The real far end's engine: this file's arm on a thread of its own, which waits for `go`
    before it plays an act, and one episode after another, each of so many steps at most."""

    def __init__(self, *, episodes: int = 1, lasts: int = 10_000) -> None:
        super().__init__(name="engine", daemon=True)
        self.episodes, self.lasts = episodes, lasts
        self.far = server.FarEnd(
            engine="threaded",
            action_space="joint",
            step_s=STEP_S,
            cameras=list(CAMERAS),
            versions={"threaded": "1"},
        )
        self.arm = Arm()
        self.go, self.playing = threading.Event(), threading.Event()
        self.go.set()

    def look(self, names: Sequence[str] | None) -> list[wire.Camera]:
        return [picture(c) for c in CAMERAS if names is None or c.name in names]

    def run(self) -> None:
        for run in range(self.episodes):
            self.arm = Arm()
            self.far.begin(INSTRUCTION, 60.0, run=run)
            trace: np.ndarray | None = None
            while self.arm.steps < self.lasts:
                rows = self.far.next_targets(self.arm.state(), self.look, trace)
                if rows is None:
                    return
                self.playing.set()
                self.go.wait(HANG_S)
                left = self.lasts - self.arm.steps
                trace = np.array([self.arm.step(row) for row in rows[:left]])
            self.far.over(self.arm.state(), trace)


@contextlib.contextmanager
def running(engine: Engine) -> Iterator[Engine]:
    engine.far.start()
    engine.start()
    try:
        yield engine
    finally:
        engine.go.set()
        engine.far.close()
        engine.join(HANG_S)


@pytest.fixture
def engine() -> Iterator[Engine]:
    with running(Engine()) as engine:
        yield engine


async def test_the_real_far_end_takes_the_pilot_back_in_the_middle_of_a_segment(
    engine: Engine,
) -> None:
    """The connection goes while the engine plays: the same episode is bound to again over a new
    one, and the segment is played once and counted."""
    arm = RoboLabTransport(f"127.0.0.1:{engine.far.port}")
    async with asyncio.timeout(HANG_S):
        try:
            await arm.connect()
            engine.go.clear()
            move = asyncio.create_task(arm.send_intent(pose(ASIDE, steps=5)))
            await until_async(engine.playing.is_set, HANG_S)
            first = arm._link
            assert first is not None
            first._writer.transport.abort()
            await until_async(lambda: arm._link is not first, HANG_S, what="it never came back")
            await arm.heartbeat()
            engine.go.set()
            assert (await move).accepted
            assert (await read(arm))["commanded"] == pytest.approx(ASIDE.tolist())
            assert (engine.arm.steps, arm.now()) == (5, pytest.approx(5 * STEP_S))
            assert (await arm.send_intent(pose(HOME))).accepted
        finally:
            await arm.close()


async def test_the_real_far_end_shutting_down_ends_the_episode_here(engine: Engine) -> None:
    arm = RoboLabTransport(f"127.0.0.1:{engine.far.port}")
    async with asyncio.timeout(HANG_S):
        try:
            await arm.connect()
            closing = asyncio.create_task(asyncio.to_thread(engine.far.close))
            await until_async(lambda: engine.far.status().phase == "closing", HANG_S)
            ack = await arm.send_intent(pose())
            assert (ack.accepted, ack.reason) == (False, EPISODE_OVER)
            await arm.heartbeat()
            await closing
        finally:
            await arm.close()
    assert engine.arm.steps == 0


async def test_a_session_for_one_episode_never_plays_in_another() -> None:
    """Two episodes of the real far end and a session for each, the second there before its episode
    is. A third is for the first again, and comes when that is over: it is told so, and the seat
    stays with whose episode it is."""
    with running(Engine(episodes=2, lasts=5)) as engine:
        first, second, late = (RoboLabTransport(f":{engine.far.port}/{n}") for n in (1, 2, 1))
        async with asyncio.timeout(HANG_S):
            try:
                waiting = asyncio.create_task(second.connect())
                await first.connect()
                assert (await first.send_intent(pose(steps=5))).accepted
                assert (await read(first))["over"] is True and first.episode == 1
                await first.close()
                await waiting
                with pytest.raises(TransportError, match="1 is over and episode 2 is running"):
                    await late.connect()
                assert (second.episode, engine.arm.steps) == (2, 0)
                assert (await second.send_intent(pose(steps=4))).accepted
                assert engine.arm.steps == 4
            finally:
                for arm in (first, second, late):
                    await arm.close()


async def test_the_mock_is_flown_by_its_tools_and_leaves_no_process() -> None:
    arm = make("mock")
    world = arm.transport.world
    assert isinstance(world, FakeWorld)
    try:
        await arm.connect()
        executor = executor_for(arm, with_manifest=True, confirm=allow_all)
        assert (await executor.run_verb("observe")).ok
        seen = arm.last_look
        assert seen is not None and list(seen.cameras) == [camera.name for camera in play.CAMERAS]
        assert arm.now() == 0.0
        tool = (await arm.get_state()).extras["tool"]
        there = [tool[0], tool[1] + 0.05, tool[2] - 0.05, *tool[3:]]
        assert (await arm.send_intent(pose(there, steps=15))).accepted
        await arm.sleep(1.0)
        extras = (await arm.get_state()).extras
        assert extras["tool"][:3] == pytest.approx(there[:3], abs=2e-3)
        assert (await arm.send_intent(jaws(opened=False, steps=15))).accepted
        assert (await arm.get_state()).extras["gripper"] == pytest.approx(1.0, abs=0.05)
        assert (await executor.run_verb("report_state")).ok
        assert arm.now() == pytest.approx(3.0)
    finally:
        await arm.close()
    assert world.process is not None and world.process.returncode == 0, "it ended by itself"


@pytest.mark.parametrize("space", ["joint", "abs_ik"])
async def test_the_mock_in_either_space_and_its_episodes_end(space: str) -> None:
    world = FakeWorld([*FakeWorld().command, "--action-space", space, "--time-limit", "2"])
    arm = RoboLabTransport(name="mock", world=world)
    robot = RoboLabAdapter(arm)
    try:
        await robot.connect()
        extras = await read(arm)
        assert (extras["action_space"], extras["time_limit_s"]) == (space, 2.0)
        executor = executor_for(robot, with_manifest=True, confirm=allow_all)
        moved = await executor.run_verb("move_tool", {"y": -0.04, "z": 0.28})
        assert moved.ok and 0.2 < arm.now() < 1.6, moved.summary
        extras = await read(arm)
        assert extras["tool"][1] == pytest.approx(-0.04, abs=ARRIVED_M + 1e-3)
        assert extras["seconds_left"] == pytest.approx(2.0 - arm.now())
        ack = await arm.send_intent(jaws(opened=False, steps=30))
        assert (ack.accepted, ack.reason) == (False, EPISODE_OVER)
        # RoboLab stops at the step that ends an episode, and what that step read reaches nobody
        extras = await read(arm)
        assert extras["over"] is True and 0.0 <= extras["seconds_left"] < 1.5 * STEP_S
        await arm.heartbeat()
    finally:
        await robot.close()


async def test_a_mock_that_dies_in_a_segment_says_how(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mock, "WORDS_S", HANG_S)  # a busy machine takes its time to end one
    arm = RoboLabTransport(
        name="mock", world=FakeWorld([*FakeWorld().command, "--fault", "die-at=3"])
    )
    try:
        await arm.connect()
        extras = await read(arm)
        with pytest.raises(TransportError, match=r"The mock's world has ended \(exit 70\)"):
            await arm.send_intent(pose(extras["tool"], steps=5))
    finally:
        await arm.close()
