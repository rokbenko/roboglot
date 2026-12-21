"""Roboglot's end of the robolab wire: the transport, the arm as a robot, and the mock's process.

The far end here is this file's own script over a real socket. Its arm is where it was sent the
moment it was sent there, and it stalls, lies or hangs up only where a test has it do so. The last
part drives the real far end (`farend/server.py`), alone and with the small world behind it, which
is what `robolab:mock` is."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import math
from collections.abc import AsyncIterator, Callable
from typing import Any

import numpy as np
import pytest

from roboglot.transport.base import HeartbeatError, Intent, TransportError
from roboglot_robolab import transport as end
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend import wirecodec as wire
from roboglot_robolab.farend.geometry import Window, segment
from roboglot_robolab.transport import (
    CLOSE_UP,
    DEFAULT_PORT,
    EPISODE_OVER,
    EpisodeOver,
    RoboLabTransport,
    parse_address,
)
from tests.support import HANG_S, until_async, unused_port

CAMERAS = (wire.CameraSpec("shoulder", 8, 6), wire.CameraSpec("wrist", 4, 3))
STEP_S = 1 / 15
START_Q = np.array(kinematics.START_RAD, dtype=np.float64)
HOME = kinematics.forward(START_Q)


def off(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """The start pose, moved by so many metres."""
    return HOME + np.array([x, y, z, 0.0, 0.0, 0.0, 0.0])


ASIDE = off(0.06, -0.03, -0.09)
"""A pose eleven centimetres from there, in reach, with the hand turned the same way."""
INSTRUCTION = "move the arm"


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

    def __init__(self, space: str = "abs_ik") -> None:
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


class Far:
    """A far end that answers the truth about its arm, but for what `script` has it answer to the
    next questions of a kind."""

    def __init__(self, *, space: str = "abs_ik", running: bool = True) -> None:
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
async def flown(far: Far | None = None) -> AsyncIterator[tuple[Far, RoboLabTransport]]:
    """A far end, and the transport connected to it."""
    far = far or Far()
    async with listening(far) as address:
        arm = RoboLabTransport(address)
        try:
            await arm.connect()
            yield far, arm
        finally:
            await arm.close()


def pose(tool: Any = ASIDE, *, steps: Any = 5, closed: Any = False) -> Intent:
    said = {"tool": [float(v) for v in tool], "closed": closed, "steps": steps}
    return Intent(kind="pose", params=said)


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
    assert parse_address(given) == found


@pytest.mark.parametrize(
    "given",
    [
        "10.0.0.5:9000",
        "0.0.0.0:9000",
        "somewhere.example:9000",
        "me@127.0.0.1:9000",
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
            "time_limit_s": 60.0,
            "seconds_left": 60.0,
            "step_s": STEP_S,
            "episode": 1,
            "over": False,
            "instruction": INSTRUCTION,
            "action_space": "abs_ik",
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
        with pytest.raises(TransportError, match="not connected yet"):
            await arm.get_state()
        with pytest.raises(HeartbeatError, match="not connected yet"):
            await arm.heartbeat()
        await arm.connect()
        with pytest.raises(TransportError, match="connects once"):
            await arm.connect()
        await arm.close()
        await arm.close()
        with pytest.raises(TransportError, match="closed from here"):
            await arm.send_intent(pose())
        with pytest.raises(HeartbeatError, match="closed from here"):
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
    async with flown() as (far, arm):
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
    async with flown() as (far, arm):
        far.arm.short[2] = 0.01
        await arm.send_intent(pose(ASIDE))
        extras = await read(arm)
        assert extras["tool"][2] == pytest.approx(ASIDE[2] - 0.01)
        assert extras["commanded"] == pytest.approx(ASIDE.tolist())
        await arm.send_intent(pose(HOME, steps=2))
        assert far.acts[1][0, :7] == pytest.approx((ASIDE + HOME) / 2)


async def test_the_gripper_works_while_the_pose_is_held_and_stays_as_it_was_told() -> None:
    async with flown() as (far, arm):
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
        ("pose", {"tool": HOME.tolist(), "closed": 1, "steps": 3}, "closed is true to hold the"),
        ("pose", {"tool": HOME.tolist(), "steps": 3}, "closed is true to hold the gripper closed"),
        ("gripper", {"steps": 3}, "open is true to open the gripper or false to close it"),
        ("gripper", {"open": "yes", "steps": 3}, "open is true to open the gripper"),
        ("gripper", {"open": True}, "steps is a whole number from 1 to 30, not None"),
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
        await arm.sleep(2 * STEP_S)
        assert far.acts[2] == pytest.approx(np.tile([*solved[-1], 1.0], (2, 1)))
        await arm.send_intent(pose(HOME, steps=12, closed=True))
        back = kinematics.follow(segment(ASIDE, HOME, 12), solved[-1])
        assert isinstance(back, np.ndarray)
        assert far.acts[3][:, :7] == pytest.approx(back)


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
async def test_a_pose_out_of_reach_is_refused_in_words_before_it_is_sent(space: str) -> None:
    async with flown(Far(space=space)) as (far, arm):
        ack = await arm.send_intent(pose(off(z=0.9), steps=30))
        assert not ack.accepted and "too high for the arm: lower it by" in (ack.reason or "")
        assert not far.acts
        assert (await read(arm))["commanded"] == pytest.approx(HOME.tolist())


async def test_in_joints_a_move_faster_than_a_joint_turns_is_refused_in_words() -> None:
    across = off(y=0.45)
    async with flown(Far(space="joint")) as (far, arm):
        ack = await arm.send_intent(pose(across, steps=3))
        assert not ack.accepted and "and its limit is" in (ack.reason or "")
        assert "times as long" in (ack.reason or "") and not far.acts
        assert (await arm.send_intent(pose(across, steps=30))).accepted


# ── time ────────────────────────────────────────────────────────────────────────────────────


async def test_a_sleep_holds_the_arm_for_simulated_time_and_no_less() -> None:
    async with flown() as (far, arm):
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
        assert arm.camera_error == "robolab: the simulator could not take them"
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
    async with flown() as (far, arm):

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


@pytest.mark.parametrize("instruction", [INSTRUCTION, "do another thing"])
async def test_an_episode_that_moved_on_behind_a_drop_is_over(instruction: str) -> None:
    async with flown() as (far, arm):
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
        assert not far.acts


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
