"""Roboglot's XLeRobot client against a fake host, over real loopback sockets.

This is what the `zmq` backend's 🧪 in `docs/adapters/status.md` rests on. It proves the client
is correct against our reading of `xlerobot_host.py` at the pin: the ports, the JSON, the
conflation, the watchdog, the base-write-on-every-action rule, and the deg/s wire unit. It
proves nothing about serial timing, calibration, or a real camera, and the status row says so.

The fake is `tests/fake_xlerobot_host.py`. Where a test needs to know exactly what the host
saw, it stops the fake's thread and pumps by hand, which is also how the conflation test can
be deterministic rather than a race.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import threading
import time
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest

from roboglot.registry import _torque_phrase
from roboglot.transport.base import CLOSE_STOP_NOTE, HeartbeatError, Intent, TransportError
from roboglot.verbs.core import _goes_on, _left_going
from roboglot.verbs.core import stop as stop_verb
from roboglot.verbs.registry import NoParams, VerbContext
from roboglot_xlerobot import XLerobotAdapter, zmq_host
from roboglot_xlerobot.verbs import GRIPPER_CLOSED, GRIPPER_OPEN, xlerobot_conditions
from roboglot_xlerobot.zmq_host import (
    CMD_PORT,
    OBS_PORT,
    XLerobotZmq,
    pick_camera,
    split_address,
)
from tests.fake_xlerobot_host import FakeXLerobotHost
from tests.support import HANG_S, until_async

pytest.importorskip("zmq", reason="the xlerobot zmq backend needs roboglot[xlerobot]")


# Wait for the fake's own loop to catch up, without sleeping a fixed amount.
_until = partial(
    until_async, within_s=HANG_S, what="the fake host never reached the expected state"
)


A_MINUTE_MS = 60_000.0
"""A watchdog window no machine is slow enough to outlast, for a test about a host that is
publishing: only a host gone quiet can make an observation that old."""


async def _connected(host: FakeXLerobotHost, **kwargs: object) -> XLerobotZmq:
    link = XLerobotZmq(address=host.address, **kwargs)  # type: ignore[arg-type]
    host.start()
    await link.connect()
    return link


# ── the address ────────────────────────────────────────────────────────────────────────


def test_the_observation_port_defaults_to_one_past_the_command_port() -> None:
    assert split_address(None) == ("127.0.0.1", CMD_PORT, OBS_PORT)
    assert split_address("tcp://10.0.0.4:5555") == ("10.0.0.4", 5555, 5556)
    assert split_address("10.0.0.4:7000") == ("10.0.0.4", 7000, 7001)
    # a host whose ports were assigned rather than configured says so
    assert split_address("tcp://10.0.0.4:7000?obs=9001") == ("10.0.0.4", 7000, 9001)


def test_a_camera_is_the_key_whose_value_is_a_string() -> None:
    """The seventeen state keys are floats; the host writes each camera as base64. A head
    camera wins over a wrist one, whose bearing means nothing for navigation."""
    assert pick_camera({"x.vel": 0.0, "left_arm_gripper.pos": 1.0}) is None
    assert pick_camera({"x.vel": 0.0, "left_wrist": "aGk="}) == "left_wrist"
    assert pick_camera({"left_wrist": "aGk=", "head": "aGk=", "right_wrist": "aGk="}) == "head"


# ── the handshake ──────────────────────────────────────────────────────────────────────


async def test_no_host_says_so_and_names_what_to_check() -> None:
    """There is no hello on this wire, so the handshake is "did an observation come back".
    The failure has to name the two things that are actually usually wrong."""
    link = XLerobotZmq(address="tcp://127.0.0.1:59999?obs=59998", connect_timeout_s=0.3)
    with pytest.raises(TransportError, match="no observation"):
        await link.connect()
    await link.close()


async def test_connecting_finds_the_camera_on_the_wire() -> None:
    with FakeXLerobotHost(cameras=("head",)) as host:
        link = await _connected(host)
        assert link.camera_available and link.camera_key == "head"
        frame = await link.get_frame()
        assert frame is not None and frame.size == (32, 32)
        await link.close()


async def test_a_blind_host_loses_exactly_the_camera_verbs() -> None:
    """A stock cart ships with every camera commented out, so this is the common case."""
    with FakeXLerobotHost(cameras=()) as host:
        link = await _connected(host)
        adapter = XLerobotAdapter(link)
        manifest = await adapter.connect()
        assert not link.camera_available
        assert "camera" not in manifest.sensors
        for verb in ("observe", "go_to", "search_scan", "approach_and"):
            assert not manifest.provides(verb)
        assert await link.get_frame() is None
        await link.close()


async def test_a_camera_that_failed_to_encode_is_advertised_but_yields_no_frame() -> None:
    """Upstream sets the key to "" when cv2.imencode fails rather than dropping it, so the
    camera is real and the frame is not."""
    with FakeXLerobotHost(cameras=("head",), broken_camera=True) as host:
        link = await _connected(host)
        assert link.camera_available and link.camera_key == "head"
        assert await link.get_frame() is None
        await link.close()


# ── units on the wire ──────────────────────────────────────────────────────────────────


async def test_turn_rate_goes_out_in_degrees_per_second() -> None:
    """Roboglot speaks rad/s and this wire is deg/s. Sending rad/s straight through would be a
    57x error on a 12 kg cart, which is the worst bug this adapter could have."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        assert (await link.send_intent(Intent.move(vx=0.2, wz=1.0))).accepted
        await _until(lambda: host.state["theta.vel"] != 0.0)
        assert host.state["theta.vel"] == pytest.approx(math.degrees(1.0), rel=1e-6)
        assert host.state["x.vel"] == pytest.approx(0.2)

        # and it comes back the other way, with the next observation the host sends: read once,
        # straight after sending, this raced that observation and lost on a full machine
        async def turning() -> float:
            for _ in range(300):
                wz = (await link.get_state()).extras["twist"]["wz"]
                if wz != 0.0:
                    return wz
                await asyncio.sleep(0.01)
            return 0.0

        assert await turning() == pytest.approx(1.0, rel=1e-6)
        await link.close()


async def test_joint_positions_read_back_off_the_wire() -> None:
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        assert (await link.send_intent(Intent.joint({"left_arm_elbow_flex": 42.0}, 0.2))).accepted
        await _until(lambda: host.state["left_arm_elbow_flex.pos"] == 42.0)

        async def read_back() -> float | None:
            state = await link.get_state()
            return state.extras["joints"].get("left_arm_elbow_flex")

        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline:
            if await read_back() == pytest.approx(42.0):
                break
            await asyncio.sleep(0.01)
        assert await read_back() == pytest.approx(42.0)
        await link.close()


async def test_a_bare_gripper_intent_still_commands_a_goal() -> None:
    """`Intent.gripper(open=...)` names no position, and the verb's own goals are what usually
    fill that in. A gripper that reported `holding` while moving nothing would be a lie, so the
    backend derives the goal rather than trusting the caller to have supplied one."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        # Open first. The fake starts every key at 0.0, which is also the closed goal, so
        # closing first would wait on a value that was already there.
        assert host.state["right_arm_gripper.pos"] == 0.0, "the starting value"
        assert (await link.send_intent(Intent.gripper(open=True))).accepted
        await _until(lambda: host.state["right_arm_gripper.pos"] == GRIPPER_OPEN)
        assert link.holding["right"] is False

        assert (await link.send_intent(Intent.gripper(open=False))).accepted
        await _until(lambda: host.state["right_arm_gripper.pos"] == GRIPPER_CLOSED)
        assert link.holding == {"left": False, "right": True}
        await link.close()


async def test_an_unknown_joint_is_refused_as_data_not_raised() -> None:
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        ack = await link.send_intent(Intent.joint({"head_motor_1": 10.0}, 0.2))
        assert not ack.accepted and "unknown joints" in str(ack.reason)
        await link.close()


# ── the two behaviours that are easy to get wrong ──────────────────────────────────────


async def test_two_intents_in_one_host_cycle_both_land_despite_conflate() -> None:
    """CONFLATE keeps only the newest message, so a client that sent one message per intent
    would silently lose the first. This client re-sends the whole desired action instead, so the
    last action the host reads is whole by itself, whether or not libzmq had the two in time to
    make one of them."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        host.stop()  # nothing is reading now, so the next two sends conflate into one
        close_left = Intent(
            kind="gripper",
            params={"side": "left", "open": False, "positions": {"left_arm_gripper": 0.0}},
        )
        assert (await link.send_intent(close_left)).accepted
        assert (await link.send_intent(Intent.move(vx=0.25))).accepted
        read = len(host.actions)

        def driven() -> bool:
            host.pump(publish=False)
            return host.state["x.vel"] == pytest.approx(0.25)

        await until_async(driven, HANG_S, what="the drive command never arrived")
        assert len(host.actions) - read in (1, 2), host.actions
        newest = host.actions[-1]
        assert newest["left_arm_gripper.pos"] == pytest.approx(0.0), "the gripper was lost"
        await link.close()


async def test_an_arm_command_commands_zero_base_velocity() -> None:
    """Upstream writes the wheels on every action, so an arms-only command halts the base.
    Roboglot reproduces that deliberately rather than leaving it to emerge."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        assert (await link.send_intent(Intent.move(vx=0.25))).accepted
        await _until(lambda: host.state["x.vel"] == pytest.approx(0.25))
        assert (await link.send_intent(Intent.joint({"right_arm_wrist_roll": 12.0}, 0.2))).accepted
        await _until(lambda: host.state["right_arm_wrist_roll.pos"] == 12.0)
        assert host.state["x.vel"] == 0.0, "moving an arm stops the cart"
        await link.close()


# ── stopping ───────────────────────────────────────────────────────────────────────────


async def test_stop_zeroes_the_wheels_and_holds_the_arms_where_they_are() -> None:
    """Stop is a hold, never a collapse: the wheels zeroed and an arm that has arrived staying
    there. A reading the client has not caught up on must not move it, which is the bug a fake
    caught at this adapter's bring-up (ADR-0026), and what makes any of it safe is that Roboglot
    never sends the disconnect that would disable torque."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        await link.send_intent(Intent.joint({"left_arm_shoulder_pan": 33.0}, 0.2))
        await _until(lambda: host.state["left_arm_shoulder_pan.pos"] == 33.0)
        await link.send_intent(Intent.move(vx=0.25))
        await _until(lambda: host.state["x.vel"] == pytest.approx(0.25))

        await link.stop()
        await _until(lambda: host.state["x.vel"] == 0.0)
        # the arm stays where it was asked to go: a stop must not send it back to where the last
        # reading had it before the goal landed
        assert host.state["left_arm_shoulder_pan.pos"] == pytest.approx(33.0)
        held = host.actions[-1]
        assert held["left_arm_shoulder_pan.pos"] == pytest.approx(33.0), "the goal still stands"
        assert all(v == 0.0 for k, v in held.items() if k.endswith(".vel")), "the wheels zeroed"
        assert "head_motor_1.pos" not in held, "Roboglot never commands the head, even to hold it"
        await link.close()


@pytest.fixture
def _a_slow_machine_is_no_stale_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """How long a stop looks for a reading is what these leave to the fake's own 30 Hz."""
    monkeypatch.setattr(zmq_host, "HOLD_READ_S", 30.0)


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
async def test_a_stop_holds_an_arm_on_its_way_where_it_reads() -> None:
    """A stop that left the goal alone was a stop for the wheels: the arm finished its move, with
    a person's hand in the way or not. The reading becomes the goal, and the goal stays that for
    every send after it, since each one carries the whole desired action."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        key = "left_arm_shoulder_pan.pos"
        await link.send_intent(Intent.joint({"left_arm_shoulder_pan": 80.0}, 2.0))
        await _until(lambda: host.state[key] == 80.0)
        host.slow = {key}
        host.state[key] = 12.0

        await link.stop()
        await _until(lambda: host.actions[-1][key] == pytest.approx(12.0))
        assert link.stop_left_going == ()
        await link.send_intent(Intent.move(vx=0.1))
        await _until(lambda: host.state["x.vel"] == pytest.approx(0.1))
        assert host.actions[-1][key] == pytest.approx(12.0), "the old goal came back"
        await link.close()


class _Wire:
    """A host that has published what it was given, and takes commands. No sockets, so what is read
    when is what the test says."""

    def __init__(self, *published: dict[str, float]) -> None:
        self.published = list(published)
        self.told: list[str] = []
        self.said: list[dict[str, float]] = []

    def open(self, host: str, cmd_port: int, obs_port: int) -> None: ...

    def send(self, text: str) -> None:
        self.told.append("send")
        self.said.append(json.loads(text))

    def recv(self, timeout_ms: int) -> str | None:
        self.told.append("recv")
        return json.dumps(self.published.pop(0)) if self.published else None

    def close(self) -> None: ...


async def test_a_stop_throws_away_a_reading_that_was_waiting_and_uses_the_next() -> None:
    """The socket keeps the newest message however long it has sat there, and nothing on the wire
    says how old it is. With the host stuck on a camera a stop read one half a second old, sent the
    arm back as far as it had gone since, and said it was held. The next one to come in can be as
    old, where the host stuck between reading its motors and publishing them, with the servo gone
    on, so it is the one after that."""
    key = "left_arm_elbow_flex.pos"
    wire = _Wire({key: 3.0}, {key: 7.0}, {key: 12.0})
    link = XLerobotZmq(client=wire)
    link._desired[key] = 80.0
    link._unheld.add(key)
    await link.stop()
    assert wire.said[-1][key] == pytest.approx(12.0)
    assert link.stop_left_going == ()


async def test_a_stop_that_finds_only_what_was_waiting_holds_nothing_and_says_so() -> None:
    """A host that has stopped publishing, what it last sent still on its way."""
    key = "left_arm_elbow_flex.pos"
    wire = _Wire({key: 3.0}, {key: 7.0})
    link = XLerobotZmq(client=wire)
    link._desired[key] = 80.0
    link._unheld.add(key)
    await link.stop()
    assert wire.said[-1][key] == pytest.approx(80.0), "a goal built from the old reading"
    assert link.stop_left_going == ("left_arm_elbow_flex",)


ORDERS_SEEDS = 300
"""How many orders of their socket calls two stops at once are run in, at each most a call waits:
as many as the AlohaMini's were searched in when its two stops at once were found to race."""


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
@pytest.mark.parametrize("most", [1, 3, 7], ids=["a-step", "three-steps", "seven-steps"])
async def test_two_stops_at_once_never_send_an_arm_on_after_one_of_them_has_held_it(
    most: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each stop says the goals at once, waits for readings of its own and holds a joint on its way
    where it reads, once for each goal. Two at once, as the heartbeat's and the executor's, wait for
    the link's lock in turn, and what one had built before the other held the joint, written after
    the hold, sent the arm on to the goal it had just been stopped short of. Each socket call is
    made on the event loop here after up to `most` of its steps, which a seed draws, so a seed is
    one order of the two stops' calls, the same on any machine."""
    key, goal = "left_arm_elbow_flex.pos", 80.0
    failed: dict[int, list[float]] = {}
    for seed in range(ORDERS_SEEDS):
        # an arm on its way, a degree further at each reading, and more readings than two stops take
        wire = _Wire(*({key: 10.0 + at} for at in range(50)))
        link = XLerobotZmq(client=wire)
        link._desired[key] = goal
        link._unheld.add(key)
        draw = random.Random(seed)

        async def call(fn: Callable[..., Any], *args: Any, draw: random.Random = draw) -> Any:
            for _ in range(draw.randrange(most + 1)):
                await asyncio.sleep(0)
            return fn(*args)

        monkeypatch.setattr(link, "_call", call)
        await asyncio.gather(link.stop(), link.stop())
        said = [payload[key] for payload in wire.said]
        held = next((at for at, value in enumerate(said) if value != goal), len(said))
        if goal in said[held:]:
            failed[seed] = said
    assert not failed, f"{len(failed)} of {ORDERS_SEEDS} orders, by seed: {failed}"


async def _in_order(fn: Callable[..., Any], *args: Any) -> Any:
    """A socket call made on the event loop, in the order it is asked for."""
    await asyncio.sleep(0)
    return fn(*args)


async def _its_own_word(link: XLerobotZmq) -> tuple[str | None, bool]:
    """A stop, and what its caller reads of it as it ends, in the step it ends in."""
    await link.stop()
    return link.stop_error, link.stop_unconfirmed


async def test_a_stop_that_went_out_reads_as_one_that_did_where_another_begins_as_it_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop to a host that publishes nothing went out, set `stop_unconfirmed`, and read what was
    waiting. Another began as it read, the heartbeat's beside the executor's, and its first line
    set both fields back. The first found nothing and said that no observation had come, with the
    flag false beside it, and the core read that as a stop that did not go out (`STOP_FATES`), of
    one that did. Each stop sets both as it ends, from what it found."""
    wire = _Wire()
    link = XLerobotZmq(client=wire)
    later: list[asyncio.Future[tuple[str | None, bool]]] = []

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        await asyncio.sleep(0)
        if fn == link._recv_locked and not later:
            later.append(asyncio.ensure_future(_its_own_word(link)))
            await asyncio.sleep(0)  # it begins, and reads as soon as that is done
        return fn(*args)

    monkeypatch.setattr(link, "_call", call)
    first = await _its_own_word(link)
    await later[0]
    assert wire.said, "the test's own premise: the first stop was written"
    assert first[0] is not None and "no observation" in first[0], first
    assert first[1], f"a stop that went out reads as one that did not: {first[0]}"


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
async def test_of_two_stops_at_once_each_caller_reads_its_own_where_one_could_not_be_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One stop's words could not be written, the other's could, to a host still publishing. The
    one link's fields said what each stop had found so far, as it went: the one that went out was
    told the other could not be sent, or the one that could not was read as gone out. Each sets
    both as it ends, from what it found, and its caller reads them then."""
    key, goal = "left_arm_elbow_flex.pos", 80.0
    wire = _Wire(*({key: 10.0 + at} for at in range(40)))
    link = XLerobotZmq(client=wire)
    link._desired[key] = goal
    link._unheld.add(key)
    failing: list[asyncio.Future[tuple[str | None, bool]]] = []
    send = wire.send

    def gone_for_one(text: str) -> None:
        if failing and asyncio.current_task() is failing[0]:
            raise OSError("the cable went")
        send(text)

    monkeypatch.setattr(wire, "send", gone_for_one)
    monkeypatch.setattr(link, "_call", _in_order)
    went_out = asyncio.ensure_future(_its_own_word(link))
    failing.append(asyncio.ensure_future(_its_own_word(link)))
    landed, lost = await asyncio.gather(went_out, failing[0])
    assert wire.said[-1][key] != goal, "the test's own premise: the one that went out held it"
    assert lost[0] is not None and "could not be sent" in lost[0] and not lost[1], lost
    assert landed == (None, False), landed


@pytest.mark.parametrize(
    ("key", "before", "intent", "named"),
    [
        ("left_arm_elbow_flex.pos", 30.0, Intent.joint({"left_arm_elbow_flex": 80.0}), None),
        ("right_arm_gripper.pos", GRIPPER_CLOSED, Intent.gripper(open=True), GRIPPER_OPEN),
    ],
    ids=["a-joint", "a-hand"],
)
async def test_a_goal_set_while_a_stops_word_waited_is_left_out_for_a_joint_and_said_for_a_hand(
    key: str,
    before: float,
    intent: Intent,
    named: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop's word is built as it is written, which can be after a verb set a goal while it
    waited for the link's lock: a hand-back opens a hand after a stop that went on by itself, past
    the executor. Built so, the stop said a joint's goal first, a stop that sent the arm somewhere.
    It names a joint at its hold or at the goal it had as the stop began, and leaves out one set
    since, which the host keeps as it has it. A hand is never held, so no stop has a goal of its
    own for one, and it is named at the goal it has: said at its old goal, it was shut again on
    whoever had reached in."""
    wire = _Wire(*({key: before} for _ in range(10)))
    link = XLerobotZmq(client=wire)
    link._connected = True
    link._desired[key] = before
    stop_said: list[dict[str, float]] = []

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        if fn == link._stop_locked and not stop_said:
            verb = asyncio.ensure_future(link.send_intent(intent))
            # its thread waits for the lock while the verb sets a goal
            await until_async(lambda: link._desired[key] != before, HANG_S, every_s=0)
            out = fn(*args)
            stop_said.append(wire.said[-1])
            assert (await verb).accepted
            return out
        if fn == link._send_locked:  # the verb's own word goes after the stop's
            await until_async(lambda: stop_said, HANG_S, every_s=0)
        return await _in_order(fn, *args)

    monkeypatch.setattr(link, "_call", call)
    await link.stop()
    assert stop_said and stop_said[0].get(key) == named, stop_said[0]


async def test_a_goal_sent_between_a_hold_and_its_word_is_not_sent_on_by_the_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The elbow on its way, and a stop holds it. Before the stop's last word is written a verb
    running beside it says the elbow's goal again, as one that says its goal each tick does, so the
    elbow is on its way once more, to the goal it had as the stop began. The stop's word named it
    there, sent it on to the goal it had just been held short of, and said it was held. Every word
    of a stop under way names its holds, and the elbow is said to be one that may go on, since the
    verb's own word can still come after the stop's."""
    key, goal = "left_arm_elbow_flex.pos", 80.0
    wire = _Wire(*({key: 10.0 + at} for at in range(10)))
    link = XLerobotZmq(client=wire)
    link._connected = True
    link._desired[key] = goal
    link._unheld.add(key)
    verb: list[Any] = []

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        if fn == link._stop_locked and link._stops and not link._unheld and not verb:
            # the hold is made, and the stop's last word is next: the verb says the goal again
            verb.append(await link.send_intent(Intent.joint({"left_arm_elbow_flex": goal})))
        return await _in_order(fn, *args)

    monkeypatch.setattr(link, "_call", call)
    await link.stop()
    assert verb and verb[0].accepted, "the test's own premise: the verb's word went out"
    assert wire.said[-1][key] != goal, f"the stop's last word: {wire.said[-1]}"
    assert link.stop_left_going == ("left_arm_elbow_flex",), link.stop_left_going


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
async def test_a_verbs_word_written_after_a_stop_sends_on_no_arm_the_stop_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The elbow is on its way, and a verb says its goal again, as one that says its goal each tick
    does. Its word waits for the link's lock, as behind a slow call, and a stop comes meanwhile,
    holds the elbow where it reads and says so. The word had been built before the hold, with the
    goal the stop held the elbow short of, and written after the stop's last word it was the newest
    the host had: the elbow went on toward that goal until the next word, after the stop's caller
    was told it was held. Every word reads the arms as it is written now."""
    key, goal = "left_arm_elbow_flex.pos", 80.0
    wire = _Wire(*({key: 10.0 + at} for at in range(10)))
    link = XLerobotZmq(client=wire)
    link._connected = True
    assert (await link.send_intent(Intent.joint({"left_arm_elbow_flex": goal}))).accepted
    stopping: list[asyncio.Future[tuple[str, ...]]] = []

    async def told() -> tuple[str, ...]:
        await link.stop()
        return link.stop_left_going

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        if fn == link._send_locked and asyncio.current_task() is verb and not stopping:
            # a stop comes, and the verb's thread waits for the lock until it is over
            stopping.append(asyncio.ensure_future(told()))
            await until_async(stopping[0].done, HANG_S, every_s=0)
        return await _in_order(fn, *args)

    monkeypatch.setattr(link, "_call", call)
    verb = asyncio.ensure_future(link.send_intent(Intent.joint({"left_arm_elbow_flex": goal})))
    assert (await verb).accepted
    left_going = await stopping[0]
    held = [word[key] for word in wire.said if word[key] != goal]
    assert held and left_going == (), f"the test's own premise: it was held ({wire.said})"
    assert wire.said[-1][key] != goal, (
        f"the stop held the elbow at {held[-1]} and said so, and the verb's word written after it "
        f"sent it on to {wire.said[-1][key]}"
    )


async def _a_verb_beside_a_stop_in_an_order(
    seed: int, most: int, monkeypatch: pytest.MonkeyPatch
) -> list[float] | None:
    """What each word said of the elbow where a verb that says its goal again, a stop and the
    heartbeat make their socket calls in the order `seed` draws, with the elbow on its way, if a
    word after the stop's hold named the goal it was held short of and the stop said it was held,
    or None. Each call is made on the event loop after up to `most` of its steps, as for two stops
    at once, and the verb's after up to `most` of the others' calls as well, as a thread the lock
    is not fair to."""
    key, goal = "left_arm_elbow_flex.pos", 80.0
    # an arm on its way, a degree further at each reading, and more readings than all of them take
    wire = _Wire(*({key: 10.0 + at} for at in range(50)))
    link = XLerobotZmq(client=wire)
    link._connected = True
    link._desired[key] = goal
    link._unheld.add(key)
    draw, calls = random.Random(seed), [0]

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        for _ in range(draw.randrange(most + 1)):
            await asyncio.sleep(0)
        if asyncio.current_task() is verb:
            after = calls[0] + draw.randrange(most + 1)
            await until_async(lambda: calls[0] >= after or rest.done(), HANG_S, every_s=0)
        else:
            calls[0] += 1
        return fn(*args)

    monkeypatch.setattr(link, "_call", call)
    verb = asyncio.ensure_future(link.send_intent(Intent.joint({"left_arm_elbow_flex": goal})))
    rest = asyncio.gather(link.stop(), link.heartbeat())
    ack = await verb
    await rest
    assert ack.accepted, ack.reason
    said = [payload[key] for payload in wire.said]
    held = next((at for at, value in enumerate(said) if value != goal), len(said))
    return said if link.stop_left_going == () and goal in said[held:] else None


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
@pytest.mark.parametrize("most", [1, 3, 7], ids=["a-step", "three-steps", "seven-steps"])
async def test_a_verbs_word_beside_a_stop_sends_on_no_arm_the_stop_held_whatever_the_order(
    most: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test above holds the verb's word back in one place. Here the verb's word, the stop and
    the heartbeat wait for the link's lock in turn, in each of `ORDERS_SEEDS` orders, as a busy
    machine runs their threads. Where the stop says the elbow is held, no word written after its
    hold names the goal it was held short of."""
    failed = {
        seed: said
        for seed in range(ORDERS_SEEDS)
        if (said := await _a_verb_beside_a_stop_in_an_order(seed, most, monkeypatch)) is not None
    }
    assert not failed, f"{len(failed)} of {ORDERS_SEEDS} orders, by seed: {failed}"


def test_a_hold_puts_the_goals_in_place_whole_so_a_thread_copying_them_has_one_state() -> None:
    """A stop's thread copies the goals as it writes, and the loop may hold the arms meanwhile.
    Held a joint at a time in place, a copy taken then could have one joint held and the next still
    on its way. The goals are made anew and put in place whole, so what a thread has in hand is all
    of them as they were before the hold, and the next copy all of them after it."""
    elbow, pan = "left_arm_elbow_flex.pos", "left_arm_shoulder_pan.pos"
    link = XLerobotZmq(client=_Wire())
    link._desired.update({elbow: 80.0, pan: 80.0})
    link._unheld.update({elbow, pan})
    link._state = {elbow: 30.0, pan: 40.0}
    in_hand = link._desired
    before = dict(in_hand)
    link._hold_the_arms(True)
    assert in_hand == before, "the goals a thread had in hand were changed under it"
    assert (link._desired[elbow], link._desired[pan]) == (30.0, 40.0)


async def test_the_wheels_do_not_wait_on_a_reading() -> None:
    """It can take a cycle of the host's to come, or never come. The base is 12 kg on a floor."""
    key = "left_arm_elbow_flex.pos"
    wire = _Wire()
    link = XLerobotZmq(client=wire)
    link._desired["x.vel"] = 0.2
    link._desired[key] = 80.0
    link._unheld.add(key)
    await link.stop()
    assert wire.told[0] == "send"
    assert wire.said[0]["x.vel"] == 0.0


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
async def test_a_stop_leaves_the_gripper_and_a_joint_nobody_sent_a_goal() -> None:
    """What it reads would open a hand squeezing something against its goal, and every failed verb
    ends in a stop. A joint with no goal from Roboglot is holding what its host holds it at."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        grip = "right_arm_gripper.pos"
        other = "left_arm_gripper.pos"
        await link.send_intent(Intent(kind="gripper", params={"open": False, "side": "right"}))
        await link.send_intent(Intent.joint({"left_arm_gripper": 70.0}, 0.2))
        await _until(lambda: host.state[grip] == GRIPPER_CLOSED)
        await _until(lambda: host.state[other] == 70.0)
        host.slow = {grip, other}
        host.state[grip] = 31.0
        host.state[other] = 41.0
        await link.send_intent(Intent.joint({"left_arm_elbow_flex": 5.0}, 0.2))

        await link.stop()
        assert link.stop_left_going == ()
        assert link._desired[grip] == GRIPPER_CLOSED, "the jaws were sent what they read"
        assert link._desired[other] == pytest.approx(70.0)
        assert "left_arm_wrist_flex.pos" not in link._desired
        await link.close()


@pytest.mark.usefixtures("_a_slow_machine_is_no_stale_link")
async def test_a_joint_is_held_once_for_each_goal_it_is_sent() -> None:
    """A servo under load reads below its goal, so sending it its reading lets it sink by that much,
    and every failed verb ends in a stop: an arm held every time walks down a stop at a time."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        key = "right_arm_elbow_flex.pos"
        await link.send_intent(Intent.joint({"right_arm_elbow_flex": 50.0}, 1.0))
        await _until(lambda: host.state[key] == 50.0)
        host.slow = {key}
        host.state[key] = 20.0
        await link.stop()
        assert link._desired[key] == pytest.approx(20.0)

        host.state[key] = 19.0  # it sinks
        await link.stop()
        assert link._desired[key] == pytest.approx(20.0), "a second stop walked it down"

        # a new goal is a new move, which a stop has to be able to end
        await link.send_intent(Intent.joint({"right_arm_elbow_flex": 90.0}, 1.0))
        host.state[key] = 33.0
        await link.stop()
        assert link._desired[key] == pytest.approx(33.0)
        await link.close()


async def test_a_stop_with_no_reading_leaves_the_goal_says_so_and_holds_at_the_next_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pilot is told which joint goes on, and a stop asked for again holds it after all. The
    host stalls for longer than a hold waits and then goes on, so the stop is known to have reached
    it. Its window is a minute, so that no slow machine reads as a silent host."""
    monkeypatch.setattr(zmq_host, "HOLD_READ_S", 0.1)
    with FakeXLerobotHost() as host:
        link = await _connected(host, stale_limit_ms=A_MINUTE_MS)
        key = "left_arm_wrist_flex.pos"
        await link.send_intent(Intent.joint({"left_arm_wrist_flex": 60.0}, 1.0))
        await _until(lambda: host.state[key] == 60.0)
        host.slow = {key}
        host.state[key] = 15.0
        host.stop()  # it publishes nothing from here
        hold = link._hold_the_arms

        def then_it_goes_on(fresh: bool) -> None:
            hold(fresh)
            if not fresh:
                host.start()  # too late for the hold

        monkeypatch.setattr(link, "_hold_the_arms", then_it_goes_on)
        ctx = VerbContext(transport=XLerobotAdapter(link))
        answer = await stop_verb(ctx, NoParams())
        assert answer.ok
        assert "no recent reading to hold left_arm_wrist_flex from" in answer.summary
        assert "it goes on to the goal sent" in answer.summary
        assert answer.data["not_held"] == ["left_arm_wrist_flex"]
        assert link._desired[key] == pytest.approx(60.0)
        assert all(link._desired[k] == 0.0 for k in ("x.vel", "y.vel", "theta.vel"))

        monkeypatch.setattr(zmq_host, "HOLD_READ_S", 30.0)
        await link.stop()
        assert link.stop_left_going == ()
        assert link._desired[key] == pytest.approx(15.0)
        await link.close()


async def test_a_stop_says_a_joint_was_sent_a_goal_while_it_went_on_and_not_that_it_had_no_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stop held the wrist from a reading taken after it began, and a verb sent the wrist a goal
    while the stop went on, so the stop left it going. The pilot was told there was no recent
    reading to hold it from, which was not so: what Roboglot knows is that a goal came meanwhile,
    which the next word can carry once the stop is over."""
    monkeypatch.setattr(zmq_host, "HOLD_READ_S", 30.0)  # a slow test is no silent host
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        joint = "left_arm_wrist_flex"
        await link.send_intent(Intent.joint({joint: 60.0}, 1.0))
        await _until(lambda: host.state[f"{joint}.pos"] == 60.0)
        hold, sent = link._hold_the_arms, []

        def then_a_goal(fresh: bool) -> None:
            hold(fresh)
            if fresh and not sent:  # held from a reading, and sent somewhere again
                goal = link.send_intent(Intent.joint({joint: 30.0}, 1.0))
                sent.append(asyncio.ensure_future(goal))

        monkeypatch.setattr(link, "_hold_the_arms", then_a_goal)
        answer = await stop_verb(VerbContext(transport=XLerobotAdapter(link)), NoParams())
        assert sent and (await sent[0]).accepted, "the test's own premise"
        await link.close()
    assert answer.ok and answer.data["not_held"] == [joint], answer.summary
    assert "no recent reading" not in answer.summary, answer.summary
    assert f"{joint} was sent a goal while the stop went on" in answer.summary, answer.summary


async def test_a_stop_that_never_read_a_joint_says_so_though_a_goal_came_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wrist is on its way and the host stalls as the stop begins, so the stop has no reading
    to hold it from and holds nothing. Then a verb sends the wrist another goal while the stop goes
    on, and the host goes on too. The pilot was told only that a goal came, as of a joint it may
    have read and held before it came, where no stop held the wrist and it goes on to whichever
    goal the host has. A joint the stop had no reading to hold is said to have had none, and the
    arm verbs read the same split (`_left_going`, `_goes_on`)."""
    monkeypatch.setattr(zmq_host, "HOLD_READ_S", 0.1)
    with FakeXLerobotHost() as host:
        link = await _connected(host, stale_limit_ms=A_MINUTE_MS)
        joint = "left_arm_wrist_flex"
        key = f"{joint}.pos"
        await link.send_intent(Intent.joint({joint: 60.0}, 1.0))
        await _until(lambda: host.state[key] == 60.0)
        host.slow = {key}
        host.state[key] = 15.0
        host.stop()  # it publishes nothing from here
        hold, sent = link._hold_the_arms, []

        def then_a_goal(fresh: bool) -> None:
            hold(fresh)
            if not fresh and not sent:  # nothing read, nothing held, and then a goal comes
                goal = link.send_intent(Intent.joint({joint: 30.0}, 1.0))
                sent.append(asyncio.ensure_future(goal))
                host.start()  # it goes on, too late for the hold

        monkeypatch.setattr(link, "_hold_the_arms", then_a_goal)
        adapter = XLerobotAdapter(link)
        answer = await stop_verb(VerbContext(transport=adapter), NoParams())
        assert sent and (await sent[0]).accepted, "the test's own premise: the goal was taken"
        split, arm = _left_going(adapter), _goes_on(adapter)
        await link.close()
    assert answer.ok and answer.data["not_held"] == [joint], answer.summary
    assert f"no recent reading to hold {joint} from" in answer.summary, answer.summary
    assert split == ([joint], []), f"the arm verbs read {split}"
    assert arm is not None and "with no recent reading to hold it from" in arm, arm


async def test_a_stop_that_held_a_joint_says_it_was_sent_a_goal_though_a_later_stop_had_no_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two stops at once, as a verb's and the heartbeat's on a link that fails. The first holds the
    wrist from a reading taken after it began, and a verb sends the wrist another goal while it
    goes on. The host publishes nothing from then on, and a second stop, begun after the goal, has
    no reading to hold the wrist by, while the first's last word waits for its turn, as a thread
    can. Then the host goes on, and reads that word. The first stop's words named the wrist at its
    hold until the goal came, so it was sent a goal meanwhile. Were the want of a reading of the
    last stop to try taken for every stop's, the first's pilot would be told it had no recent
    reading to hold the wrist from, and the arm verbs the same (`_under_way`)."""
    monkeypatch.setattr(zmq_host, "HOLD_READ_S", 30.0)  # a slow test is no silent host
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        joint = "left_arm_wrist_flex"
        await link.send_intent(Intent.joint({joint: 60.0}, 1.0))
        await _until(lambda: host.state[f"{joint}.pos"] == 60.0)
        hold, call, release = link._hold_the_arms, link._call, asyncio.Event()
        sent: list[asyncio.Future[Any]] = []
        later: list[asyncio.Future[Any]] = []

        def then_a_goal(fresh: bool) -> None:
            hold(fresh)
            if fresh and not sent:  # held from a reading, and sent somewhere again
                host.stop()  # it publishes nothing from here
                monkeypatch.setattr(zmq_host, "HOLD_READ_S", 0.1)  # so the next stop has none
                goal = link.send_intent(Intent.joint({joint: 30.0}, 1.0))
                sent.append(asyncio.ensure_future(goal))
                later.append(asyncio.ensure_future(link.stop()))

        async def waiting(fn: Callable[..., Any], *args: Any) -> Any:
            # the first stop's word after its hold waits until the second has ended
            if fn == link._stop_locked and later and asyncio.current_task() not in (*sent, *later):
                await release.wait()
            return await call(fn, *args)

        monkeypatch.setattr(link, "_hold_the_arms", then_a_goal)
        monkeypatch.setattr(link, "_call", waiting)
        adapter = XLerobotAdapter(link)
        first = asyncio.ensure_future(stop_verb(VerbContext(transport=adapter), NoParams()))
        await until_async(lambda: bool(later) and later[0].done(), HANG_S, every_s=0)
        link.stale_limit_ms = A_MINUTE_MS  # a slow machine is no silent host
        host.start()  # and it goes on, so the first stop is known to have reached it
        release.set()
        answer = await first
        assert (await sent[0]).accepted, "the test's own premise: the goal was taken"
        split = _left_going(adapter)
        await link.close()
    assert answer.ok and answer.data["not_held"] == [joint], answer.summary
    assert "no recent reading" not in answer.summary, answer.summary
    assert f"{joint} was sent a goal while the stop went on" in answer.summary, answer.summary
    assert split == ([], [joint]), f"the arm verbs read {split}"


async def test_stop_is_safe_when_the_host_has_already_gone() -> None:
    """The executor calls stop exactly when things have gone wrong. Raising there would turn a
    stop into a failed verb and hide that the host's own watchdog is what stopped the base."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        host.close()
        await link.stop()  # must not raise
        await link.close()


# ── the deadman, from both ends ────────────────────────────────────────────────────────


async def test_silence_trips_the_hosts_watchdog_and_stops_the_base() -> None:
    """The window matters. At a 50 ms watchdog and a 30 Hz fake there are barely two pumps
    between the move landing and the watchdog zeroing it, so the observation of a moving base
    was a coin flip on a loaded machine. Half a second is still fast and is not a race."""
    with FakeXLerobotHost(watchdog_s=0.5) as host:
        link = await _connected(host)
        await link.send_intent(Intent.move(vx=0.25))
        # On the applied action, which is append-only, rather than on `state`, which the
        # watchdog zeroes again a moment later: catching a transient value on a real clock
        # against a real host thread is a race that a busy machine loses.
        await _until(lambda: any(a.get("x.vel") == pytest.approx(0.25) for a in host.actions))

        # A trip AFTER the move landed. `watchdog_trips` is cumulative, so waiting for `>= 1`
        # can be satisfied by a trip that happened before it.
        tripped = host.watchdog_trips
        await _until(lambda: host.watchdog_trips > tripped, within_s=5.0)
        assert host.state["x.vel"] == 0.0
        await link.close()


async def test_a_stale_reading_is_a_heartbeat_failure_not_a_reading() -> None:
    """Nothing on the wire is timestamped and upstream's own client serves its cache on a
    timeout. A stopped robot must not look like a moving one.

    The limit is the host's own window rather than a tighter one, because a loaded runner
    can starve the fake's thread for longer than 50 ms and fail the live heartbeat this test
    needs to pass first. And the socket is drained once after the host stops, because its
    last cycle may have published an observation nobody has read, and a heartbeat that finds
    it is right to call it fresh. The silence this test is about starts after that."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        await link.heartbeat()
        host.stop()
        await link.get_state()  # take whatever the host's last cycle left in the socket
        await asyncio.sleep(link.stale_limit_ms / 1000.0 + 0.2)
        with pytest.raises(HeartbeatError, match="no observation"):
            await link.heartbeat()
        state = await link.get_state()
        assert state.extras["stale_ms"] > link.stale_limit_ms
        await link.close()


class _Padded(FakeXLerobotHost):
    """The twin, its observations padded with one more string key, `pad`, to `size` bytes as the
    wire carries them once `size` is set: an observation as large as a host's with big cameras,
    with none of the cost of a camera."""

    size: int | None = None
    made = 0
    """How many observations it has begun."""

    def observation(self) -> dict[str, Any]:
        self.made += 1
        obs = super().observation()
        if (size := self.size) is not None:  # read once: a test changes it as the twin runs
            obs["pad"] = ""
            obs["pad"] = "x" * (size - len(json.dumps(obs)))
        return obs


MARK = ("left_arm_wrist_roll", 42.0)
"""A joint the twin is set to before it sends the observation a test is about, so a test can tell
that observation from every one before it: no verb here moves that joint."""

READ_WITHIN_S = 30.0
"""How long a test gives an observation, or its refusal, to come over loopback: long enough for
any machine, so it is the transport and not the machine's speed that says what came."""

ANY_MACHINE = {"timeout_s": READ_WITHIN_S, "connect_timeout_s": READ_WITHIN_S}
"""The transport's own waits, for a test whose twin writes tens of megabytes in this same process:
on a full machine that alone can outlast a call's two seconds, and it says nothing of a host."""


def _marked(state: Any) -> bool:
    joint, value = MARK
    return bool(state.extras["joints"].get(joint) == pytest.approx(value))


async def _sends_one(host: _Padded, link: XLerobotZmq, size: int) -> None:
    """The twin sends one observation of `size` bytes, marked, and nothing else: its own loop is
    stopped first, and what its last cycle left is taken."""
    host.stop()
    await link.get_state()
    host.state[f"{MARK[0]}.pos"] = MARK[1]
    host.size = size
    host.pump()


async def test_an_observation_as_large_as_the_bound_reads_as_any_other() -> None:
    """The observation socket refuses a message past `OBSERVATION_MAX_BYTES`, every camera's raw
    frame as base64 writes it: one exactly that large is a host's own and reads as one does, its
    joints and its camera. An observation the twin sends, padded, never a real camera."""
    with _Padded() as host:
        link = await _connected(host, **ANY_MACHINE)
        try:
            await _sends_one(host, link, zmq_host.OBSERVATION_MAX_BYTES)
            deadline = time.monotonic() + READ_WITHIN_S
            while not _marked(await link.get_state()):
                assert time.monotonic() < deadline, "an observation at the bound never read"
                await asyncio.sleep(0.01)
            assert link.camera_key == "head"
            frame = await link.get_frame()
            assert frame is not None and frame.size == (32, 32)
        finally:
            await link.close()


async def test_an_observation_past_the_bound_is_refused_unread_and_the_host_said_to_be() -> None:
    """Nothing bounded an observation's size, so libzmq took one of any size whole before Roboglot
    saw it, and it was parsed on the event loop, camera strings and all: a host sending full-size
    cameras, or anything bound to the port, held the memory and the loop for as long as that took.
    The socket refuses one past the bound now, unread, and the heartbeat and a stop say the host's
    observations are refused, not that it has gone silent. The window is nothing here, so every
    heartbeat says why it fails; what the test waits for is the refusal, however long it takes."""
    with _Padded() as host:
        link = await _connected(host, stale_limit_ms=0.0, **ANY_MACHINE)
        try:
            await _sends_one(host, link, zmq_host.OBSERVATION_MAX_BYTES + 1)
            deadline = time.monotonic() + READ_WITHIN_S
            said = ""
            while "refused" not in said:
                assert time.monotonic() < deadline, f"the refusal was never said: {said}"
                try:
                    await link.heartbeat()
                except HeartbeatError as e:
                    said = str(e)
                assert not _marked(await link.get_state()), "it was taken and parsed"
            assert said.startswith("xlerobot: no observation for "), said
            assert f"larger than the {zmq_host.OBSERVATION_MAX_BYTES:,} bytes" in said, said
            assert "stopped answering" not in said, said
            await link.stop()
            assert link.stop_error is not None and "refused" in link.stop_error, link.stop_error
            assert "not known to have reached it" in link.stop_error, link.stop_error
            state = await link.get_state()
            state.extras["stale_ms"] = A_MINUTE_MS  # past the precondition's own window as well
            shut = xlerobot_conditions()["link_fresh"](state)
            assert shut is not None and "refused" in shut and "restarting" not in shut, shut
        finally:
            await link.close()


async def test_a_connect_to_a_host_that_is_refused_says_so_and_can_be_made_again() -> None:
    """A connect waits for an observation, and with every one of the host's refused it waited out
    its time and asked whether the host was running, which it was. It says what was refused and
    what to do about it, as soon as it knows. What it says to do works: the same transport
    connects again once the host's cameras are smaller, where a link that kept its refusal past
    its close refused that host as well."""
    with _Padded() as host:
        host.size = zmq_host.OBSERVATION_MAX_BYTES + 1
        host.start()
        link = XLerobotZmq(address=host.address, **ANY_MACHINE)
        try:
            with pytest.raises(TransportError, match="observations are refused") as raised:
                await link.connect()
            assert "Make its cameras fewer or smaller" in str(raised.value)
            assert "Is the host running" not in str(raised.value)
            await link.close()
            assert link._link.refused, "the refusal this is about"
            host.size, made = None, host.made
            # the second observation begun from here on is begun after the change, and so is small,
            # with the one before it dropped, since nobody is connected to take it
            await _until(lambda: host.made >= made + 2, within_s=READ_WITHIN_S)
            await link.connect()
            assert link.camera_key == "head"
        finally:
            await link.close()


async def test_a_host_that_exits_is_said_to_be_silent_and_never_refused() -> None:
    """libzmq closes the observation link when the host exits as it does on a message past the
    bound, and says both in the same event. It tries a link the host closed again at once, and
    that tells them apart: a host that has exited has stopped answering, as it was always said to
    have, and nobody is told to make its cameras smaller. What is waited for is that the link saw
    the close, and what the heartbeat then says."""
    with FakeXLerobotHost() as host:
        link = await _connected(host, stale_limit_ms=0.0, **ANY_MACHINE)
        try:
            host.close()
            deadline = time.monotonic() + READ_WITHIN_S
            said = ""
            while link._link._up or "stopped answering" not in said:
                assert time.monotonic() < deadline, f"said of a host that has exited: {said}"
                try:
                    await link.heartbeat()
                except HeartbeatError as e:
                    said = str(e)
            await link.stop()
            assert link.stop_error is not None and "refused" not in link.stop_error
        finally:
            await link.close()


class _Monitor:
    """libzmq's monitor of the observation link, scripted: what it has said already, and what it
    says next to whoever waits for it, which a look that does not wait misses."""

    def __init__(self, said: list[int], then: list[int]) -> None:
        self.said, self.then = said, then

    def poll(self, timeout_ms: int) -> bool:
        if not self.said and timeout_ms > 0 and self.then:
            self.said.append(self.then.pop(0))
        return bool(self.said)


@pytest.mark.parametrize("tried_again", [True, False], ids=["the-host-exited", "it-was-refused"])
def test_a_closed_link_is_refused_only_when_libzmq_does_not_go_on_to_try_it(
    tried_again: bool,
) -> None:
    """That a link has closed, and that it is tried again, are two events a moment apart, and a
    look that fell between them took a host that had just exited for one whose observations are
    refused, which `connect` raises at once. The second is waited for now, as long as libzmq waits
    before it tries. A scripted monitor, so the moment is the test's and not the machine's."""
    import zmq

    link = zmq_host._PyZmqLink()
    link._up = True
    link._obs = SimpleNamespace(getsockopt=lambda option: 100)
    again = [zmq.EVENT_CONNECT_RETRIED] if tried_again else []
    link._watch = _Monitor([zmq.EVENT_DISCONNECTED], again)
    link._event = lambda watch: {"event": watch.said.pop(0)}
    link._watched()
    assert link.refused is not tried_again


def test_a_link_that_is_opened_has_refused_nothing() -> None:
    """A refusal outlived its link: until the next one's handshake was read, a connect made again
    was told that the host's observations are refused, of a host that had sent nothing yet."""
    link = zmq_host._PyZmqLink()
    link.refused = link._up = True
    link.open("127.0.0.1", 59999, 59998)  # nobody there: no handshake, and nothing to read
    try:
        assert not link.refused and not link._up
    finally:
        link.close()


async def test_a_close_to_a_host_gone_silent_says_its_stop_where_the_close_is_read() -> None:
    """A run's last stop that came back unconfirmed or failed reached only the record, since
    nothing reads `stop_error` after a close. The close says its own stop in `close_note` now,
    as the rosbridge close says its zero Twist, which a run, an onboard goal, a team member and
    drive say after it, and `robot list --probe` shortens as a stop, never as torque left on.
    A close to a host still publishing has nothing to say, however long the machine takes:
    its window is a minute there, so only the host going quiet can make it stale."""
    with FakeXLerobotHost() as host:
        adapter = XLerobotAdapter(await _connected(host, stale_limit_ms=A_MINUTE_MS))
        await adapter.close()
        assert adapter.close_note is None, adapter.close_note
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        adapter = XLerobotAdapter(link)
        try:
            host.stop()  # stuck in a cycle: nothing read, nothing published
            await link.get_state()  # take whatever its last cycle left in the socket
            await asyncio.sleep(link.stale_limit_ms / 1000.0 + 0.2)
        finally:
            await adapter.close()
        note = adapter.close_note
        assert note is not None and note.startswith(CLOSE_STOP_NOTE), note
        assert "not known to have reached" in note, note
        assert "torque" not in _torque_phrase(note), _torque_phrase(note)


class _Publishing:
    """The host's socket pair as the transport sees it, publishing only when the test says
    (`publish`): an observation is waiting exactly when the test has put one there."""

    def __init__(self) -> None:
        self.waiting: list[str] = []
        self.sent: list[str] = []

    def open(self, host: str, cmd_port: int, obs_port: int) -> None:
        return None

    def send(self, text: str) -> None:
        self.sent.append(text)

    def recv(self, timeout_ms: int) -> str | None:
        return self.waiting.pop() if self.waiting else None

    def close(self) -> None:
        return None

    def publish(self) -> None:
        self.waiting.append(json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}))


class _MovedClock:
    """`time` as the transport's module reads it, its `monotonic` moved by the test, so how old
    the newest observation is is the test's to say and not the machine's."""

    def __init__(self) -> None:
        self.t = time.monotonic()

    def monotonic(self) -> float:
        return self.t

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


class _Timetable:
    """The host's socket pair on the test's own clock. An observation comes in at each of `times`,
    the newest one waits until it is read, and a wait for one moves the clock on to when it comes,
    or to the end of the wait."""

    def __init__(self, clock: _MovedClock, *times: float) -> None:
        self.clock, self.times = clock, sorted(times)
        self.sent: list[float] = []
        """When each word went out."""
        self.said: list[dict[str, float]] = []

    def open(self, host: str, cmd_port: int, obs_port: int) -> None:
        return None

    def send(self, text: str) -> None:
        self.sent.append(self.clock.t)
        self.said.append(json.loads(text))

    def recv(self, timeout_ms: int) -> str | None:
        until = self.clock.t + timeout_ms / 1000.0
        if not self.times or self.times[0] > until:
            self.clock.t = until
            return None
        self.clock.t = max(self.clock.t, self.times[0])
        self.times = [at for at in self.times if at > self.clock.t]
        return json.dumps({"left_arm_elbow_flex.pos": 10.0, "x.vel": 0.0})

    def close(self) -> None:
        return None


CYCLE_S = 1.0 / 30.0
"""How often the host publishes."""
WINDOW_S = zmq_host.STALE_LIMIT_MS / 1000.0


def _published(cycle_s: float, until_s: float) -> list[float]:
    """When a host's observations come in, one every `cycle_s` from 0 on, the last at `until_s` at
    the latest."""
    return [at * cycle_s for at in range(int(until_s / cycle_s) + 1)]


async def _on_the_clock(
    monkeypatch: pytest.MonkeyPatch, times: list[float]
) -> tuple[XLerobotZmq, _Timetable, float]:
    """A link connected to a host whose observations come in at `times`, on a clock the test moves,
    and what that clock says at 0."""
    clock = _MovedClock()
    monkeypatch.setattr(zmq_host, "time", clock)
    began = clock.t
    host = _Timetable(clock, *(began + at for at in times))
    link = XLerobotZmq(client=host)
    await link.connect()
    return link, host, began


@pytest.mark.parametrize(
    ("times", "read", "asked", "says", "within_s"),
    [
        pytest.param(_published(CYCLE_S, 9.0), None, 2.01, False, CYCLE_S, id="publishing"),
        pytest.param(_published(0.4, 9.0), None, 2.01, False, 0.4, id="publishing-slowly"),
        pytest.param(_published(CYCLE_S, 1.0), None, 3.0, True, WINDOW_S, id="hung-for-long"),
        pytest.param(_published(CYCLE_S, 1.0), 0.99, 1.01, True, WINDOW_S, id="hung-just-now"),
        pytest.param(_published(CYCLE_S, 1.0), 1.1, 1.3, True, 0.3, id="hung-and-read-since"),
        pytest.param(_published(CYCLE_S, 1.0), 1.1, 3.0, True, 0.0, id="known-to-be-quiet"),
    ],
)
async def test_a_stop_goes_by_an_observation_that_comes_in_after_it(
    times: list[float],
    read: float | None,
    asked: float,
    says: bool,
    within_s: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PUSH socket says nothing of whether the host read a stop, so the stop goes by whether the
    host still publishes. It took the newest observation waiting for a sign of that, and a host that
    hangs leaves its last one waiting as a rule: `stop` said it had stopped the wheels, and they
    went on turning. One that was waiting says nothing now, whether the host hung long ago or a
    moment ago, and the stop waits for the next. A host nobody had read for a while is no silent
    one: its next observation is a cycle away at most, slow as the cycle may be.

    `times` is when the host's observations come in, `read` is when something else read them last,
    and the stop is asked for at `asked`. It goes out then, before any of the waiting, and says what
    it found within `within_s` of that, and a poll more: a host already quiet for its whole window
    is not waited for again."""
    link, host, began = await _on_the_clock(monkeypatch, times)
    if read is not None:
        host.clock.t = began + read
        await link.get_state()
    host.clock.t = began + asked
    await link.stop()
    assert host.sent == [began + asked], "the wheels' zero, once and before it waits"
    waited = host.clock.t - host.sent[-1]
    assert link.stop_unconfirmed is says, link.stop_error
    assert waited <= within_s + zmq_host.HOLD_READ_POLL_MS / 1000.0 + 1e-6, waited
    if says:
        assert link.stop_error is not None
        assert "not known to have reached it" in link.stop_error, link.stop_error
    else:
        assert link.stop_error is None
    await link.close()


async def test_a_stop_that_held_an_arm_goes_by_its_last_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stop's first word stops the wheels, the two readings that come in after it say where to
    hold the elbow, and its last word holds it there. A host that hangs just as that goes out has
    not read the hold, and the elbow goes on to its goal: the stop said that it was held. Whatever
    came in before the last word says nothing of whether the host read it."""
    link, host, began = await _on_the_clock(monkeypatch, _published(CYCLE_S, 9.0))
    link._desired["left_arm_elbow_flex.pos"] = 80.0
    link._unheld.add("left_arm_elbow_flex.pos")
    host.clock.t = began + 1.0
    send = host.send

    def hangs_at_the_last(text: str) -> None:
        send(text)
        if len(host.sent) == 2:
            host.times = [at for at in host.times if at <= host.clock.t]

    monkeypatch.setattr(host, "send", hangs_at_the_last)
    await link.stop()
    held = link.stop_left_going == () and len(host.sent) == 2
    assert held, "the test's own premise: two words, and a reading between them to hold it from"
    assert link.stop_unconfirmed, link.stop_error
    await link.close()


async def test_a_stop_that_waits_to_hear_of_its_host_keeps_no_hold_for_another_stop_to_say(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop holds the elbow at 10 and waits to hear of its host, which has stalled. Meanwhile a
    verb sends the elbow to 60, and another stop comes. That one has no reading to hold the elbow
    from, so its words leave the goal at 60. A stop's word names every hold of the stops that still
    have one to say, and counted through its wait too, the first sent the elbow back to 10."""
    joint, stall = "left_arm_elbow_flex", 1.0 + 2.5 * CYCLE_S
    times = [at for at in _published(CYCLE_S, 9.0) if not stall < at < 1.4]
    link, host, began = await _on_the_clock(monkeypatch, times)
    link._connected = True
    link._desired[f"{joint}.pos"] = 80.0
    link._unheld.add(f"{joint}.pos")
    later: list[asyncio.Future[Any]] = []

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        if fn == link._recv_locked and len(host.sent) == 2 and not later:
            # the first stop's last word is out, and it is about to look for what comes in after it
            later.append(asyncio.ensure_future(link.send_intent(Intent.joint({joint: 60.0}, 1.0))))
            await later[0]
            later.append(asyncio.ensure_future(link.stop()))
        return await _in_order(fn, *args)

    monkeypatch.setattr(link, "_call", call)
    host.clock.t = began + 1.0
    await link.stop()
    await later[1]
    goals = [word[f"{joint}.pos"] for word in host.said]
    assert goals[:3] == [80.0, 10.0, 60.0], "the test's own premise: held, and then sent on"
    assert len(goals) == 5 and goals[3:] == [60.0, 60.0], goals
    assert link.stop_left_going == (joint,), link.stop_left_going
    assert link.stop_error is None, link.stop_error


async def test_a_stop_never_raises_whatever_it_reads_of_its_host() -> None:
    """The executor calls stop exactly when things have gone wrong. An observation that parses and
    cannot be read, here a number no float holds, ended the stop in an error of its own after its
    word had gone out. What the stop knows is that it went out, and that it read nothing after."""
    host = _Publishing()
    link = XLerobotZmq(client=host)
    host.waiting.append(json.dumps({"x.vel": 10**400}))
    await link.stop()
    assert host.sent, "it went out"
    assert link.stop_unconfirmed and link.stop_error is not None, link.stop_error
    assert "no observation could be read after it" in link.stop_error, link.stop_error


async def test_a_stop_goes_by_an_observation_that_something_else_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heartbeat reads the same socket, and one more observation is all that comes in after a
    stop: whoever reads it, the host sent it after the stop went out, and the stop says nothing
    against itself. Were each to wait for one of its own, a stop beside other readers would wait on
    and then doubt a host that had answered."""
    link, host, began = await _on_the_clock(monkeypatch, [0.0, 0.1])
    host.clock.t = began + 0.09
    beats: list[asyncio.Future[None]] = []

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        if fn == link._recv_locked and args[0] > 0 and not beats:
            # the stop has found the socket empty, and the beat is the one that waits first
            beats.append(asyncio.ensure_future(link.heartbeat()))
            await beats[0]
        return await _in_order(fn, *args)

    monkeypatch.setattr(link, "_call", call)
    await link.stop()
    assert beats and beats[0].done() and not host.times, "the test's own premise: the beat read it"
    assert link.stop_error is None, link.stop_error


async def test_a_stop_counts_the_reading_that_a_hold_threw_away_as_one_that_came(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop with an arm to hold throws away the reading that was waiting, which can be from before
    it, and waits a fifth of a second for two more. A host whose cycle is longer than that sends it
    none, so the elbow goes on. The one thrown away had come all the same, and with nobody having
    read the host for a while the stop said that no observation had come in all that time."""
    link, host, began = await _on_the_clock(monkeypatch, _published(0.4, 9.0))
    link._desired["left_arm_elbow_flex.pos"] = 80.0
    link._unheld.add("left_arm_elbow_flex.pos")
    host.clock.t = began + 2.01
    await link.stop()
    assert link.stop_left_going == ("left_arm_elbow_flex",), "the test's own premise: no hold"
    assert link.stop_error is None, link.stop_error
    await link.close()


async def test_a_stop_counts_an_observation_that_is_still_being_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heartbeat has just read an observation, and is parsing it, which takes as long as its
    camera frames are large. A stop meanwhile finds the socket empty, and went by when the loop had
    last been handed one, a beat ago: it said that a host publishing all along had gone silent."""
    link, host, began = await _on_the_clock(monkeypatch, _published(CYCLE_S, 9.0))
    host.clock.t = began + 2.001
    parsing, go_on = threading.Event(), threading.Event()

    class _Json:
        def loads(self, text: str) -> Any:
            if not parsing.is_set():  # the heartbeat's, and no other
                parsing.set()
                assert go_on.wait(HANG_S)
            return json.loads(text)

        def __getattr__(self, name: str) -> Any:
            return getattr(json, name)

    monkeypatch.setattr(zmq_host, "json", _Json())
    beat = asyncio.ensure_future(link.heartbeat())
    try:
        await until_async(parsing.is_set, HANG_S, every_s=0.001)
        await link.stop()
        assert link.stop_error is None, link.stop_error
    finally:
        go_on.set()
        await beat
    await link.close()


async def test_a_machine_held_up_while_a_stop_waits_is_no_silent_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A busy machine can keep the stop's thread from the socket for longer than the host's window,
    with the host publishing all along. What came in meanwhile is read before the host is called
    quiet."""
    link, host, began = await _on_the_clock(monkeypatch, _published(CYCLE_S, 9.0))
    host.clock.t = began + 2.001
    recv, held_up = host.recv, []

    def slowly(timeout_ms: int) -> str | None:
        observation = recv(timeout_ms)
        if timeout_ms > 0 and observation is None:  # its time is up, and its thread is not let on
            host.clock.t += 2 * WINDOW_S
            held_up.append(timeout_ms)
        return observation

    monkeypatch.setattr(host, "recv", slowly)
    await link.stop()
    assert held_up, "the test's own premise: the stop waited, and was held up"
    assert link.stop_error is None, link.stop_error
    await link.close()


class _Numbered(FakeXLerobotHost):
    """The twin, each of its observations numbered, so a test can tell that its last one is read."""

    made = 0

    def observation(self) -> dict[str, Any]:
        self.made += 1
        return {**super().observation(), "made": self.made}


async def test_a_stop_to_a_host_that_has_just_hung_does_not_say_that_the_wheels_stopped() -> None:
    """Over the real sockets, as in a run: the host hangs as it drives, a moment after it published,
    and the pilot's `stop` comes right then. It answered `stopped (velocity zeroed)`. The host's
    last observation is read first, since one still on its way would come in after the stop and
    speak for the host. The watchdog's time is long here, so that a slow machine leaves it none to
    stop the wheels in before the host hangs, and after that it does not run."""
    with _Numbered(watchdog_s=HANG_S) as host:
        link = await _connected(host)
        try:
            assert (await link.send_intent(Intent.move(0.2, 0.0, 0.0))).accepted
            await _until(lambda: host.state["x.vel"] == 0.2)
            host.stop()  # it reads nothing and publishes nothing from here
            deadline = time.monotonic() + READ_WITHIN_S
            while link._state["made"] < host.made:
                assert time.monotonic() < deadline, "the host's last observation never came"
                await link.get_state()
            answer = await stop_verb(VerbContext(transport=XLerobotAdapter(link)), NoParams())
            assert host.state["x.vel"] == 0.2, "the test's own premise: the wheels turn on"
            assert not answer.ok, answer.summary
            assert "not known to have reached" in answer.summary, answer.summary
        finally:
            await link.close()


def _on_a_loop() -> bool:
    """Whether the calling thread is running an event loop: the loop's thread is, a worker that
    `asyncio.to_thread` started is not."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def test_an_observation_is_parsed_in_the_thread_that_received_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The receive ran in a worker thread, and the JSON it handed over was parsed on the event loop,
    camera strings included, so every task on the loop, the heartbeat's among them, waited for the
    largest message a host sends to be read. It is parsed in the worker that received it now.
    `json` as the transport's module reads it, noting where each parse ran."""
    on_the_loop: list[bool] = []

    class _Json:
        def loads(self, text: str) -> Any:
            on_the_loop.append(_on_a_loop())
            return json.loads(text)

        def __getattr__(self, name: str) -> Any:
            return getattr(json, name)

    monkeypatch.setattr(zmq_host, "json", _Json())
    host = _Publishing()
    host.publish()  # what the connect reads
    link = XLerobotZmq(client=host)
    await link.connect()
    host.publish()
    await link.get_state()
    assert on_the_loop == [False, False]
    await link.close()


async def test_a_stop_to_a_host_gone_silent_says_it_is_not_known_to_have_reached_it() -> None:
    """A PUSH socket takes a send whether anything reads it or not, and the transport kept no
    `stop_error`, so a stop to a host stuck in a cycle said "stopped (velocity zeroed)" while the
    host's watchdog, which runs in that same loop, never ran and the wheels kept turning; the
    heartbeat said that watchdog "has already stopped the base". ZMQ says nothing of a dead
    peer. What the transport can know is that no observation has come within the host's own
    watchdog window, and that is what it says, and only then: a stop to a host still publishing
    reads as before. While it publishes its window is a minute, so the machine's speed cannot
    make it stale; once it is stuck, its own."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        adapter = XLerobotAdapter(link)
        ctx = VerbContext(transport=adapter)
        window_ms, link.stale_limit_ms = link.stale_limit_ms, A_MINUTE_MS
        try:
            assert (await link.send_intent(Intent.move(0.2, 0.0, 0.0))).accepted
            await _until(lambda: host.state["x.vel"] == 0.2)
            assert (await stop_verb(ctx, NoParams())).summary == "stopped (velocity zeroed)"
            assert (await link.send_intent(Intent.move(0.2, 0.0, 0.0))).accepted
            await _until(lambda: host.state["x.vel"] == 0.2)
            link.stale_limit_ms = window_ms
            host.stop()  # stuck in a cycle: nothing read, nothing published, no watchdog run
            await link.get_state()  # take whatever its last cycle left in the socket
            await asyncio.sleep(link.stale_limit_ms / 1000.0 + 0.2)
            with pytest.raises(HeartbeatError, match="if its loop still runs") as beat:
                await link.heartbeat()
            assert "already stopped" not in str(beat.value)
            result = await stop_verb(ctx, NoParams())
            assert not result.ok and "not known to have reached" in result.summary, result.summary
            # it went out, and is said to have, not to have been undeliverable
            assert result.summary.startswith("stop went out but is not known to have reached")
            assert host.state["x.vel"] == 0.2, "the stuck host read the stop after all"
        finally:
            await link.close()  # an open socket keeps its context, and the run, alive


async def test_the_state_never_claims_a_pose_or_a_battery() -> None:
    """There is no odometry anywhere in the observation and no data link to the power
    station, so both are unknowable rather than merely unknown."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)
        state = await link.get_state()
        assert (state.x, state.y, state.theta) == (None, None, None)
        assert state.battery_percent is None
        adapter = XLerobotAdapter(link)
        await adapter.connect()
        assert (await adapter.health()).battery_percent is None
        await link.close()


async def test_a_host_that_dies_mid_verb_is_a_refusal_and_not_a_crash() -> None:
    """The host exits by itself after an hour, and there is no supervisor anywhere upstream
    to restart it, so this is a scheduled event rather than a rare one. Refusal is data: the
    pilot must be told the link is gone, not handed a ZMQ error through the executor's
    catch-all, which reads like a crash in Roboglot."""
    with FakeXLerobotHost() as host:
        link = await _connected(host)

        def gone(*args: object, **kwargs: object) -> None:
            raise RuntimeError("Again: Resource temporarily unavailable")

        link._link.send = gone  # type: ignore[union-attr, method-assign]
        ack = await link.send_intent(Intent.move(vx=0.1))
        assert not ack.accepted
        assert "stopped answering" in str(ack.reason)
        assert "restart it on the robot" in str(ack.reason)
        await link.close()
