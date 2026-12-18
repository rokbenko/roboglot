"""The experimental robot transport against a fake robotd over TCP loopback.

The fake answers as a robotd at the pin does (`upstream_api.RELEASE`): its hello and its
subscribe answer, a state frame of that release's shape every tick, reporting the twist it was
last asked for, and params decoded the way robotd decodes them, where a member it does not know
is refused by name. Switches make it a robotd of another release: another API version, calls it
does not have, a `robot.move` it does not take, no pick-up detector, no `frames`. So this proves
our framing, handshake, deadman feeding and error handling against what upstream's source says,
not that a real duck agrees.

The tests that take `member` run on two bodies of the family, the Microduck and a stand-in for any
other body of it, over the fake of each in `tests/fake_robotd.py`, and hold each to its own words.
The Microduck is the only robot of its family that ships, and the family's code is written for
every body that answers robotd's calls, so the stand-in, which only the tests build, is what keeps
that code covered for a body with less than the Microduck.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import io
import itertools
import json
import logging
import math
import re
import sys
import threading
import time
import urllib.error
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from roboglot.glotfile.parser import parse_glot_text
from roboglot.passport_courtesy import Courtesy
from roboglot.perception import ASSUMED_LENS
from roboglot.perception.base import Detection
from roboglot.safety import WHILE_PAUSED, Aborted, Executor, Heartbeat
from roboglot.space.places import PlaceBook, PlaceStore
from roboglot.transport.base import (
    HeartbeatError,
    Intent,
    RobotState,
    TransportError,
    spatial_of,
    twist_shown_since_of,
)
from roboglot.transport.mock import MockTransport
from roboglot.verbs.core import MOVE_RESEND_S, TICK_S, TURN_RATE, SearchScanParams, scan_steps
from roboglot.verbs.registry import STOP_ENDED, NoParams, Verb, VerbContext, VerbRegistry
from roboglot_microduck import MicroduckAdapter
from roboglot_microduck import upstream_api as up
from roboglot_microduck.body import MICRODUCK
from roboglot_microduck.drivers import AS_ASKED, Driver
from roboglot_microduck.transports import jsonrpc_unix
from roboglot_microduck.transports.jsonrpc_unix import (
    CAMERA_FPS,
    GAZE_HOLD_S,
    HELD_FOR_A_VERB,
    MEDIAD_FRAME_FPS,
    MOVE_ECHO_FRAMES,
    READER_LIMIT,
    SHARED_GAZE_HOLD_S,
    STATE_HZ,
    STOP_SHOWN_FRAMES,
    JsonRpcUnixTransport,
    camera_stale_after_s,
    default_address,
    move_echo_after_s,
    parse_address,
    release_key,
    state_stale_after_s,
)
from roboglot_microduck.verbs import (
    STAND_UP_POLL_S,
    STAND_UP_WAIT_S,
    _fitted,
    implementations_for,
    verbs_for,
)
from roboglot_microduck.webrtc import WebRtcCamera
from tests.fake_robotd import (
    CURRENT_API,
    DOWN_ON_THE_FLOOR,
    FLOOR,
    HEAD,
    MEMBERS,
    NO_HEAD,
    NO_VERSION,
    PARAMS,
    STAND_IN,
    STOCK_POLICIES,
    STOCK_SKILLS,
    THEIR_HEAD,
    THEIR_TWIST,
    UPRIGHT,
    Chase,
    FakeRobotd,
    Member,
    driven_by,
    in_no_time,
    on_its_own_loop,
    serving,
)
from tests.support import (
    WORDY_REASON,
    SteppedLoop,
    UnreadWriter,
    executor_for,
    let_go,
    stuck_link,
    until_async,
    unused_port,
)

GLOT = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n  allow: [walk, kick, quack, gaze]\n"
    "success: [x]\n---\n# Task\nx\n"
)
#: Every verb that moves the duck, for the tests of what a duck that is not standing refuses.
MOVERS = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n"
    "  allow: [walk, go_to, search_scan, kick, gaze, sit, stand, stand_up]\n"
    "success: [x]\n---\n# Task\nx\n"
)


@pytest.fixture
async def robotd():
    fake = FakeRobotd()
    await fake.start()
    yield fake
    await fake.stop()


@pytest.fixture(params=MEMBERS, ids=lambda member: member.body.name)
def member(request: pytest.FixtureRequest) -> Member:
    """Each body of the family in turn, with the fake that answers for it, for the tests of what
    the family's transport does on a Microduck and on the stand-in alike."""
    return request.param


@pytest.fixture
async def robot(member: Member):
    """A started fake of this body of the family, the way `robotd` is a Microduck's."""
    fake = member.fake()
    await fake.start()
    yield fake
    await fake.stop()


def _transport(adapter: MicroduckAdapter) -> JsonRpcUnixTransport:
    assert isinstance(adapter.transport, JsonRpcUnixTransport)
    return adapter.transport


# The verbs a connected body offers, through an executor that allows every one that moves
# it, as a run's is.
_executor = partial(executor_for, contract=MOVERS.frontmatter, with_manifest=True)


async def _until(t: JsonRpcUnixTransport, check: Callable[[dict[str, Any]], bool]) -> None:
    """Wait until the transport has read a state frame `check` accepts, which is when a change
    made on the fake has reached Roboglot. The fake sends one every tenth of a second."""
    for _ in range(200):
        if check(t._last_state or {}):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(
        f"the transport never read the frame the fake was changed to: {t._last_state}"
    )


async def _landed(t: JsonRpcUnixTransport) -> None:
    """Return once the fake has read every line the transport sent before this one.

    Notifications get no reply, so a test cannot wait on them directly. A request can be: the
    fake reads one connection in order, so by the time it answers this, it has recorded every
    `robot.move` written ahead of it."""
    await t.request(up.ROBOT_HEALTH.name)


def _moves(fake: FakeRobotd) -> int:
    return sum(1 for n in fake.notifications if n["method"] == up.ROBOT_MOVE.name)


def _move_calls(fake: FakeRobotd) -> int:
    """Every `robot.move` that reached the fake, however it was framed."""
    return fake.methods().count(up.ROBOT_MOVE.name)


def _heads(fake: FakeRobotd) -> int:
    return sum(1 for n in fake.notifications if n["method"] == up.ROBOT_HEAD.name)


#: The calls that move a joint, every one of which Roboglot sends for some verb.
MOVING_CALLS = {
    up.ROBOT_MOVE.name,
    up.ROBOT_HEAD.name,
    up.ROBOT_LOOK.name,
    up.ROBOT_DO.name,
    up.ROBOT_ENABLE.name,
}


def _drives_itself(fake: FakeRobotd) -> None:
    """Switch the robot to driving itself, and let its brain write the legs and the head once."""
    fake.autonomous = True
    fake.autod([0.1, 0.0, 0.2], [0.0, 0.0, 0.4, 0.0])


def _plays_by_itself(fake: FakeRobotd) -> None:
    fake.soccer = Chase(head=[0.0, 0.2, 0.3, 0.0], twist=[0.0, 0.0, 0.5])


def _follows_a_dot(fake: FakeRobotd) -> None:
    fake.laser = Chase(head=[0.0, 0.2, 0.3, 0.0], twist=[0.1, 0.0, 0.0])


def _follows_a_duck(fake: FakeRobotd) -> None:
    fake.follow = Chase(head=[0.0, 0.1, -0.3, 0.0], twist=[0.1, 0.0, -0.2])


def _on_its_own_no_more(fake: FakeRobotd) -> None:
    """Every driver of the robot's own off again."""
    fake.autonomous, fake.laser, fake.soccer, fake.follow = False, None, None, None


#: What puts each of the robot's own drivers on it, by the key its state frame says so under.
DRIVERS = {
    "autonomous": _drives_itself,
    "soccer": _plays_by_itself,
    "laser": _follows_a_dot,
    "follow": _follows_a_duck,
}

#: What a refusal has to say while one has the robot, on each body: what has it, and what a person
#: beside it does about that, since nothing Roboglot sends ends one.
SAYS = {
    ("microduck", "autonomous"): ("robotd's autonomous mode is on", "`robotctl autonomous off`"),
    ("microduck", "soccer"): ("robotd is playing soccer by itself", "`robotctl soccer off`"),
    ("microduck", "laser"): ("robotd's laser tracking has the duck", "`robotctl laser-track off`"),
    ("microduck", "follow"): ("robotd's follower has the duck", "`[follow] enabled = false`"),
    ("standin", "autonomous"): (
        "the stand-in's own behaviours are on",
        "Ask whoever is with the stand-in",
    ),
    ("standin", "soccer"): ("it is playing soccer by itself", "Ask whoever is with the stand-in"),
    ("standin", "laser"): ("laser tracking has it", "Ask whoever is with the stand-in"),
    ("standin", "follow"): ("its follower has it", "Ask whoever is with the stand-in"),
}

#: The three that robotd's own loop puts a client's moving twist before: "a client stick that is
#: deflected wins over the dot", and soccer and the follower share the duck the same way
#: (`up.STATE_LASER`, `up.STATE_SOCCER`, `up.STATE_FOLLOW`). Autonomous mode is a client like any
#: other, and the stand-in's four have no `past`, so its shim puts nothing before any of them.
GIVE_WAY = ("soccer", "laser", "follow")

#: Each robot of the family and each driver of its own that gives way to nothing Roboglot sends.
TO_NOTHING = [
    pytest.param(member, driver, id=f"{member.body.name}-{driver}")
    for member in MEMBERS
    for driver in DRIVERS
    if member.body.name != "microduck" or driver not in GIVE_WAY
]


async def _frames(t: JsonRpcUnixTransport, check: Callable[[dict[str, Any]], bool]) -> None:
    """Wait until the newest frame the transport has read is one `check` accepts."""
    await until_async(lambda: check(t._last_state or {}), 30.0, what="a frame that says so")


async def _measured_up(t: JsonRpcUnixTransport) -> None:
    """Wait until robotd's own measure of up, where it gives one, has had `up.UPRIGHT_FOR_S` of
    frames to say so since one that could not: a frame with no gravity in it says nothing of it."""
    await until_async(
        lambda: t._upright(t._last_state or {}) is not False, 30.0, what="the robot never read up"
    )


async def _next_frames(t: JsonRpcUnixTransport, count: int) -> list[dict[str, Any]]:
    """The next `count` frames the transport reads, in order."""
    frames: list[dict[str, Any]] = []
    while len(frames) < count:
        read = t._frames_read
        await until_async(lambda read=read: t._frames_read > read, 30.0, what="the next frame")
        frames.append(dict(t._last_state or {}))
    return frames


def _legs(frame: dict[str, Any]) -> list[float]:
    """The twist robotd went by on a frame's tick, whoever asked for it: `move.requested`, where one
    of its own drivers puts its own (`up.MOVE_ECHO`)."""
    return list(frame["move"]["requested"])


async def test_handshake_and_intents(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    assert t.hello == {
        "api_version": CURRENT_API,
        "daemon_version": up.RELEASE.removeprefix("daemon-v"),
        "revision": up.PIN[:7],
    }
    assert (await t.send_intent(Intent.move(0.1, 0.0, 0.2))).accepted
    notifications = await robotd.wait_notifications(1)
    assert notifications[-1] == {
        "jsonrpc": "2.0",
        "method": "robot.move",
        "params": {"vx": 0.1, "vy": 0.0, "vyaw": 0.2},
    }
    assert (await t.send_intent(Intent.do("kick_right"))).accepted
    assert not (await t.send_intent(Intent(kind="do", params={"skill": "moonwalk"}))).accepted
    assert (await t.send_intent(Intent.sound("greet", "hi"))).accepted
    assert robotd.requests[-1]["params"] == {"tag": "greet"}  # text never goes on the wire
    await t.heartbeat()
    state = await t.get_state()
    assert state.battery_percent == 66.0
    await t.stop()
    assert robotd.requests[-1]["method"] == "robot.stop"
    await t.close()


async def test_walk_verb_feeds_deadman_over_the_wire(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    ex = Executor(registry, t, contract=GLOT.frontmatter)
    result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.3})
    assert result.ok
    notifications = await robotd.wait_notifications(3)
    moves = [n for n in notifications if n["method"] == "robot.move"]
    assert len(moves) == 3
    assert [r["method"] for r in robotd.requests][-1] == "robot.stop"
    await t.close()


async def test_subscribe_yields_state_and_posture(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    gen = t.subscribe("state")
    first = await asyncio.wait_for(gen.__anext__(), timeout=2)
    assert first["topic"] == "robot.state" and first["policy"] == "walk"
    state = await t.get_state()
    assert state.posture == "standing" and state.policy == "walk"
    await gen.aclose()
    await t.close()


async def test_a_robotd_newer_than_the_read_is_served_and_says_so(
    registry: VerbRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    """It used to be refused at connect, which is how every robotd release from daemon-v0.12.0
    on was a closed socket, the first of them six days after the read. No robotd refuses a peer
    for a different number, and a call whose shape moved refuses itself by name
    (`up.VERSION_SKEW`), so a newer one is served now, and the log, `doctor` and every state
    say which robot it is and that Roboglot has not read it."""
    newer = CURRENT_API + 1
    fake = FakeRobotd(api_version=newer)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        with caplog.at_level(logging.WARNING, logger="roboglot.transport.jsonrpc"):
            await t.connect()
        warning = t.runtime_warning or ""
        assert f"API v{newer}" in warning and f"API v{CURRENT_API}" in warning
        assert "newer" in warning and up.RELEASE in warning
        assert any(r.getMessage() == warning for r in caplog.records), caplog.records
        state = await t.get_state()
        assert state.extras["robotd"] == {
            "api_version": newer,
            "read": CURRENT_API,
            "floor": FLOOR,
            "daemon_version": up.RELEASE.removeprefix("daemon-v"),
            "revision": up.PIN[:7],
            "warning": warning,
            "state_frames": True,
            "mediad_frame": None,
        }
        # and served: the duck walks
        result = await Executor(registry, t, contract=GLOT.frontmatter).run_verb(
            "walk", {"vx": 0.1, "duration_s": 0.2}
        )
        assert result.ok, result.summary
        await t.close()
    finally:
        await fake.stop()


async def test_the_version_roboglot_was_written_against_is_the_one_upstream_ships(
    member: Member,
) -> None:
    """A robot older than the oldest contract Roboglot has read is refused, not guessed at, whether
    a robotd or a shim answers `hello`.

    `API_VERSION` was 16 for a week after upstream had moved to 23, and nothing here noticed
    because the fake was pinned to the same stale number. It was then 23 while every robotd
    release from daemon-v0.12.0 on said 27 or more, and Roboglot refused each of them. Naming the
    number means a bump has to come past this test rather than sliding through with the fake,
    and so does the floor, the oldest read: 16 stays refused, and so does the version just
    below the floor, in words that name both numbers.
    """
    # Named, not `>= 79`: a bump has to come past this line and past a fresh read of upstream,
    # rather than sailing through because the number only went up. 41 was daemon-v0.16.1's, read
    # on 2026-10-08, 50 was daemon-v0.18.8's, read on 2026-11-08, 68 was daemon-v0.23.1's, read on
    # 2026-12-03, 75 was daemon-v0.24.2's, read on 2026-12-12, and 79 is daemon-v0.25.0's, read on
    # 2026-12-18.
    assert CURRENT_API == 79, "re-read duck-ipc-proto at a new pin before changing this"
    assert FLOOR == 23, "the floor is the oldest contract Roboglot has read end to end"
    for below in (16, FLOOR - 1):
        fake = member.fake(api_version=below)
        await fake.start()
        try:
            t = JsonRpcUnixTransport(fake.address, body=member.body)
            with pytest.raises(TransportError) as refused:
                await t.connect()
            said = str(refused.value)
            assert f"API v{below}, older than API v{FLOOR}" in said, said
            assert t._pump is None and t._writer is None  # and nothing is left open
        finally:
            await fake.stop()


async def test_a_robotd_older_than_the_read_but_not_the_floor_is_served_and_warned_about() -> None:
    """The floor is the oldest version Roboglot has read, not a promise about every version
    between it and the pin: daemon-v0.15.0 to daemon-v0.15.2 all say API 37, and only the last
    reports `safety.picked_up`. So an older robotd is warned about as a newer one is."""
    fake = FakeRobotd(api_version=FLOOR, picked_up=None)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        warning = t.runtime_warning or ""
        assert f"API v{FLOOR}" in warning and "older" in warning, warning
        state = await t.get_state()
        assert state.extras["robotd"]["warning"] == warning
        assert state.extras["pickup_detection"] is False
        await t.close()
    finally:
        await fake.stop()


async def test_the_version_read_connects_without_a_warning(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    assert t.runtime_warning is None
    record = (await t.get_state()).extras["robotd"]
    assert record["api_version"] == record["read"] == CURRENT_API and record["warning"] is None
    await t.close()


@pytest.mark.parametrize(
    "answered",
    [NO_VERSION, None, str(CURRENT_API), float(CURRENT_API), True],
    ids=["missing", "null", "string", "float", "bool"],
)
async def test_a_hello_that_names_no_version_is_refused(member: Member, answered: object) -> None:
    """Whatever answered `hello` without an integer `api_version` is not a robot Roboglot can
    check against anything, a robotd or a shim alike. It used to be served, because the old gate
    compared only a version that was there, and `True` passed as the number 1 would have."""
    fake = member.fake(api_version=answered)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(fake.address, body=member.body)
        with pytest.raises(TransportError, match="not a version number"):
            await t.connect()
    finally:
        await fake.stop()


async def test_a_socket_with_no_hello_is_not_robotd() -> None:
    """tofd, for one, answers every call but its two streams with METHOD_NOT_FOUND, `hello`
    included, so `--address` pointed at the wrong socket says so rather than reading as a
    robotd that lacks a call."""
    fake = FakeRobotd(missing=frozenset({up.HELLO.name}))
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        with pytest.raises(TransportError) as refused:
            await t.connect()
        assert refused.value.code == up.ERR_METHOD_NOT_FOUND
        assert "is not robotd" in str(refused.value) and up.SOCKET_ROBOTD.name in str(refused.value)
    finally:
        await fake.stop()


async def test_an_unhealthy_robot_fails_the_heartbeat(member: Member, robot: FakeRobotd) -> None:
    """The heartbeat is a run's watchdog, and `robot.health` is what it asks: a robot that says it
    is not healthy fails it with the reason it gave, on the transport and through the adapter's
    `health()`, whichever body it is."""
    robot.healthy = False
    adapter = await member.connected(robot)
    with pytest.raises(HeartbeatError, match=re.escape(robot.unhealthy_reason)):
        await _transport(adapter).heartbeat()
    health = await adapter.health()
    assert not health.ok and robot.unhealthy_reason in (health.reason or "")
    await adapter.disconnect()


async def test_what_the_robot_says_goes_on_escaped_and_cut_to_one_bound(member: Member) -> None:
    """The robot's words went on whole and raw: a health reason into the heartbeat's failure, an
    error's message into the refusal of every call, a refused intent's reason into its `Ack`,
    though the same file cut a policy label to 60 characters. One answer could fill the record
    and the LLM's next prompt, and carry a sequence that clears a terminal. Each is cut to one
    bound now, with every unprintable character written as its escape, and an ordinary reason
    reads exactly as it did, on either body."""
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
    ordinary = "servo bus timeout"

    async def health_reason(said: str) -> str:
        async def answer(_method: str, _params: Any = None) -> Any:
            return {"healthy": False, "reason": said}

        t.request = answer  # type: ignore[method-assign]
        with pytest.raises(HeartbeatError) as failed:
            await t.heartbeat()
        return str(failed.value)

    async def error_message(said: str) -> str:
        waiting: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        t._pending[7] = waiting
        t._answered(7, {"jsonrpc": "2.0", "id": 7, "error": {"code": up.ERR_BUSY, "message": said}})
        return str(waiting.exception())

    async def intent_reason(said: str) -> str:
        return t._ack({"accepted": False, "reason": said}).reason or ""

    for passed_on in (health_reason, error_message, intent_reason):
        before = await passed_on(ordinary)
        assert before.endswith(ordinary), (passed_on.__name__, before)
        ours = before.removesuffix(ordinary)
        assert (
            before
            == {
                "health_reason": f"{member.body.words.unhealthy}: {ordinary}",
                "error_message": f"{up.ERR_BUSY}: {ordinary}",
                "intent_reason": ordinary,
            }[passed_on.__name__]
        ), "an ordinary reason reads as it did"
        wordy = await passed_on(WORDY_REASON)
        assert "\x1b" not in wordy and "\\x1b[2J" in wordy, (passed_on.__name__, wordy[:80])
        assert wordy.startswith(ours) and len(wordy) - len(ours) == jsonrpc_unix.SAID_CHARS, (
            passed_on.__name__,
            len(wordy),
        )


async def test_the_skills_a_gated_body_listed_go_into_a_refusal_escaped_and_cut() -> None:
    """On a body that gates its skills on its robot's list, a `do` for a skill the shim did not
    list is refused with every skill it did list, as it named them, so one name could clear the
    terminal and fill the refusal the pilot reads. Each name goes on as the shim's other words do
    now."""
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=STAND_IN)
    t.subscribed = {"skills": [WORDY_REASON, "wave"]}
    ack = await t.send_intent(Intent(kind="do", params={"skill": "kick"}))
    reason = ack.reason or ""
    assert not ack.accepted and "\x1b" not in reason, reason[:80]
    assert len(reason) < 2 * jsonrpc_unix.SAID_CHARS + 200, len(reason)
    t.subscribed = {"skills": ["sit", "stand"]}
    ordinary = (await t.send_intent(Intent(kind="do", params={"skill": "kick"}))).reason or ""
    assert "(sit, stand)" in ordinary, ordinary


async def test_the_release_a_peer_named_goes_into_the_state_escaped_and_cut(member: Member) -> None:
    """`doctor`'s row passes `daemon_version` and `revision` through `peer_words`, and the same
    two words went into every `get_state()` as `extras.<health_key>` whole and raw, the state the
    pilot's observation and the record carry. They go on bounded there too, and the record the
    release is compared by keeps them as they came."""
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
    t.answered = {
        "api_version": t.api_version,
        "read": t.api_version,
        "floor": t.api_version,
        "daemon_version": WORDY_REASON,
        "revision": WORDY_REASON,
        "warning": None,
    }
    t._last_health = {}
    record = (await t.get_state()).extras[member.body.health_key]
    for key in ("daemon_version", "revision"):
        said = str(record[key])
        assert "\x1b" not in said and len(said) <= jsonrpc_unix.SAID_CHARS, (key, len(said))
    assert t.answered["daemon_version"] == WORDY_REASON, "the record compared by is as it came"
    t.answered.update(daemon_version="0.16.1", revision=None)
    record = (await t.get_state()).extras[member.body.health_key]
    assert (record["daemon_version"], record["revision"]) == ("0.16.1", None)


def test_the_cut_never_ends_inside_an_escape() -> None:
    """`peer_words` escaped first and cut after, so the cut could fall inside an escape it wrote,
    leaving the reader a backslash and half a code before the ellipsis. An escape is kept whole
    or not at all now."""
    keep = jsonrpc_unix.SAID_CHARS - 3  # what the cut keeps before its "..."
    said = jsonrpc_unix.peer_words("a" * (keep - 2) + "\x1b[2J")  # the escape starts at the cut
    kept = said.removesuffix("...")
    assert said != kept and len(said) <= jsonrpc_unix.SAID_CHARS, "cut"
    assert not re.search(r"\\(x[0-9a-f]?|u[0-9a-f]{0,3}|U[0-9a-f]{0,7})?$", kept), said[-12:]


def test_an_ordinary_reason_reads_as_it_did() -> None:
    """Printable words that fit, in any script, come back unchanged, and so does a long one cut
    as it was, and `None` reads "None", as the f-strings it replaced did."""
    for words in (
        "servo bus timeout",
        "batería baja",
        "電池残量低下",
        "x" * jsonrpc_unix.SAID_CHARS,
    ):
        assert jsonrpc_unix.peer_words(words) == words
    long = "y" * (jsonrpc_unix.SAID_CHARS + 1)
    assert jsonrpc_unix.peer_words(long) == long[: jsonrpc_unix.SAID_CHARS - 3] + "..."
    assert jsonrpc_unix.peer_words(None) == "None"


async def test_connection_refused_is_clean() -> None:
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1")
    with pytest.raises(TransportError, match="cannot connect"):
        await t.connect()


def test_parse_address() -> None:
    assert parse_address("unix:///run/robotd.sock") == ("unix", "/run/robotd.sock", None)
    assert parse_address("tcp://duck.local:9870") == ("tcp", "duck.local", 9870)
    with pytest.raises(TransportError):
        parse_address("http://nope")


@pytest.mark.parametrize(
    "typed", ["tcp://rok:s3cret-duck@duck.local:nine", "ws://rok:s3cret-duck@duck.local:9870"]
)
def test_an_address_refused_is_quoted_without_its_password(typed: str) -> None:
    """A robotd behind a password is reached with it in `--address`, and both refusals quoted
    the address whole. Each quotes it as the run's record has it (`redacted_url`)."""
    with pytest.raises(TransportError) as refused:
        parse_address(typed)
    said = str(refused.value)
    assert "s3cret-duck" not in said and "***@duck.local" in said, said


async def test_a_failed_connect_and_the_camera_line_quote_no_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`tcp://user:pw@duck:9870` reads as a host with the password in it, so the connect that
    fails quoted it whole, and the camera's line quoted an IP camera's url with its password.
    Both quote them as the run's record has them. No connection is made: the open is refused."""

    async def refused(*_args: Any, **_kwargs: Any) -> Any:
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(asyncio, "open_connection", refused)
    t = JsonRpcUnixTransport(
        "tcp://rok:s3cret-duck@127.0.0.1:1",
        camera_url="http://rok:s3cret-cam@127.0.0.1:1/frame.jpg",
    )
    with pytest.raises(TransportError) as failed:
        await t.connect()
    said = str(failed.value)
    assert "s3cret-duck" not in said and "tcp://***@127.0.0.1:1" in said, said
    camera = t.camera_error or ""
    assert "s3cret-cam" not in camera and "http://***@127.0.0.1:1/frame.jpg" in camera, camera


@pytest.mark.parametrize(
    "typed", ["tcp://rok:s3cret-duck@[duck.local:nine", "tcp://rok:s3cret-duck@[duck.local:9870"]
)
async def test_an_address_the_parser_cannot_read_is_quoted_without_its_password(
    typed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One stray `[` makes the parser raise, and the redaction gave back an address it could not
    read as it was typed, so the refusal and the failed connect quoted its password."""

    async def refused(*_args: Any, **_kwargs: Any) -> Any:
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(asyncio, "open_connection", refused)
    with pytest.raises(TransportError) as failed:
        if typed.endswith("nine"):
            parse_address(typed)
        else:
            await JsonRpcUnixTransport(typed).connect()
    said = str(failed.value)
    assert "s3cret-duck" not in said and "tcp://***@[duck.local" in said, said


def test_the_default_address_is_robotds_own_socket_whatever_duck_runtime_dir_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DUCK_RUNTIME_DIR` moves the directory upstream's daemons publish their identity files in,
    never robotd's socket, which is a literal `--socket` default (`up.RUNTIME_DIR_ENV`). Roboglot
    read it on the machine it ran on, so in a shell that set it, for upstream's tests or a daemon
    run by hand, the default named a socket no robotd creates."""
    monkeypatch.setenv(up.RUNTIME_DIR_ENV.name, "/home/someone/duck-runtime")
    assert default_address() == f"unix://{up.SOCKET_ROBOTD.name}" == "unix:///run/robotd.sock"
    assert JsonRpcUnixTransport().address == default_address()


#: The address a test hands each body on Windows, and the words that name the forward it needs.
FORWARDS = {
    "microduck": ("unix:///run/robotd.sock", "ssh -L"),
    "standin": ("unix:///run/standin.sock", "ssh -L 9870:<socket> <robot>"),
}


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows hint only fires on Windows")
async def test_a_unix_socket_on_windows_names_the_forward(member: Member) -> None:
    """Windows has no unix sockets to dial, so an address that names one is refused with the ssh
    forward that reaches it, in the words of the body it was for."""
    address, forward = FORWARDS[member.body.name]
    with pytest.raises(TransportError, match=re.escape(forward)):
        await JsonRpcUnixTransport(address, body=member.body).connect()


async def test_connect_subscribes_so_state_arrives_without_anyone_iterating(
    robotd: FakeRobotd,
) -> None:
    """The bug this file could not see: `robot.subscribe` was only ever sent by `subscribe()`.

    Nothing in the CLI, the agent loop, the MCP server or the executor iterates that generator,
    and upstream does not push state until asked — so on hardware every frame-derived fact was
    permanently empty while reading as safe.
    """
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    assert [r["method"] for r in robotd.requests] == ["hello", "robot.subscribe"]
    assert t.subscribed == {"accepted": True, **STOCK_POLICIES, "skills": STOCK_SKILLS}

    state = await t.get_state()  # no subscribe() call anywhere in this test
    assert state.policy == "walk" and state.posture == "standing"
    assert state.extras["fall_detection"] is True
    await t.close()


async def test_a_duck_nobody_is_watching_reads_as_unknown_never_as_standing(
    robotd: FakeRobotd,
) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    t._last_state_at = None  # the stream never started
    state = await t.get_state()
    assert state.posture == "unknown"
    assert state.extras["fall_detection"] is False
    # `fallen` is a plain bool and still False here, which is exactly why posture and
    # fall_detection have to carry the difference.
    assert state.fallen is False
    await t.close()


async def test_silence_and_a_frame_with_no_safety_block_are_not_a_standing_robot(
    member: Member, robot: FakeRobotd
) -> None:
    """Frames arriving is not the same as frames that say anything about falling. A frame with no
    `safety` block is no verdict, whatever its label says, and a robot reads standing again only
    once a frame carries one, and where robotd measures up, once its frames have said so for as
    long as robotd wants (`_measured_up`). Once the link is gone no frame is believed at all, and
    the reason says so in the words of the body that went silent."""
    robot.drop_state = {"safety"}
    adapter = await member.connected(robot)
    state = await adapter.get_state()
    assert state.posture == "unknown" and state.extras["fall_detection"] is False
    assert "carries no safety block" in state.extras["posture_reason"]
    robot.drop_state = set()
    await _until(_transport(adapter), lambda s: "safety" in s)
    await _measured_up(_transport(adapter))
    assert (await adapter.get_state()).posture == "standing"
    robot.hang_up()
    await asyncio.sleep(0.2)
    state = await adapter.get_state()
    gone = {
        "microduck": "the link to robotd is gone",
        "standin": "the link to the shim is gone",
    }[member.body.name]
    assert state.posture == "unknown" and gone in state.extras["posture_reason"]
    await adapter.disconnect()


async def test_stale_state_stops_being_believed(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    assert (await t.get_state()).posture == "standing"
    t._last_state_at = time.monotonic() - 10 * state_stale_after_s(t.state_hz)
    state = await t.get_state()
    assert state.posture == "unknown" and state.extras["fall_detection"] is False
    await t.close()


async def test_a_fallen_duck_refuses_to_walk(registry: VerbRegistry) -> None:
    fake = FakeRobotd(fallen=True)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        assert (await t.get_state()).posture == "fallen"
        ex = Executor(registry, t, contract=GLOT.frontmatter)
        result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
        assert not result.ok and "fallen" in result.summary
        assert not [r for r in fake.notifications if r["method"] == "robot.move"]
        await t.close()
    finally:
        await fake.stop()


async def test_a_blind_duck_refuses_to_walk(registry: VerbRegistry, robotd: FakeRobotd) -> None:
    """`fallen: false` from a stream that never started must not read as permission to walk."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    t._last_state_at = None
    ex = Executor(registry, t, contract=GLOT.frontmatter)
    result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
    assert not result.ok and "cannot tell" in result.summary
    assert not [r for r in robotd.notifications if r["method"] == "robot.move"]
    await t.close()


async def test_a_dead_camera_stops_handing_out_its_last_good_frame(robotd: FakeRobotd) -> None:
    """A cached frame that never expires is worse than no frame at all.

    `go_to` steers on `get_frame()` every tick for up to 20 s. A camera that died with the
    ball in shot would show the ball in shot forever, and the duck would walk at it. Callers
    already treat a missing frame as a reason to stop, so expiry is what turns a dead camera
    back into a stop.
    """
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", camera_url="http://example/x.jpg")
    t._camera_task = object()  # type: ignore[assignment]  # pretend the capture loop is running
    t._frame = Image.new("RGB", (8, 8))

    t._frame_at = time.monotonic()
    assert await t.get_frame() is not None
    t._frame_at = time.monotonic() - 10 * camera_stale_after_s(t.camera_fps)
    assert await t.get_frame() is None
    assert t.frame_age_s() is None


async def test_camera_serves_the_newest_frame_from_memory(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", camera_url="http://example/x.jpg")
    made = Image.new("RGB", (8, 8), (1, 2, 3))

    async def fake_fetch() -> Image.Image:
        return made

    t._fetch_frame = fake_fetch  # type: ignore[method-assign]
    await t.connect()
    for _ in range(100):  # the capture loop runs on its own clock
        if t._frame is not None:
            break
        await asyncio.sleep(0.01)
    assert await t.get_frame() is made
    health = t.camera_health()
    assert health["ok"] is True and health["size"] == [8, 8] and health["error"] is None
    await t.close()


async def test_stop_says_when_it_could_not_be_delivered(robotd: FakeRobotd) -> None:
    """A stop into a dead socket used to be swallowed, so the log claimed a stop it never sent."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    await t.stop()
    assert t.stop_error is None

    t._writer = None  # the link is gone, which is exactly when a stop gets asked for
    await t.stop()  # must not raise: this runs from the exception paths
    assert t.stop_error is not None and "not connected" in t.stop_error
    assert (await t.get_state()).extras["stop_error"] == t.stop_error
    await t.close()


async def test_roboglot_never_sends_the_two_methods_that_move_or_drop_every_joint(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """`robot.init` moves every joint and `robot.relax` collapses the robot.

    docs/adapters/microduck/README.md promises neither is ever sent. Nothing asserted it, and both
    names are one typo away from `robot.enable` in the same match statement.
    """
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    ex = Executor(registry, t, contract=GLOT.frontmatter)
    for verb, params in (
        ("walk", {"vx": 0.1, "duration_s": 0.2}),
        ("kick", {"leg": "left"}),
        ("quack", {"text": "hi"}),
        ("gaze", {"direction": "left"}),
    ):
        await ex.run_verb(verb, params)
    await t.stop()
    spoken = {r["method"] for r in robotd.requests} | {n["method"] for n in robotd.notifications}
    assert not spoken & {"robot.init", "robot.relax"}
    await t.close()


async def test_a_sitting_policy_reads_as_sitting(registry: VerbRegistry) -> None:
    """`sit` is the label robotd reports while the sit-stand network holds the seat.

    This used `sit_rise`, which no robotd has ever reported, and passed because `sit` was
    matched as a substring. The match is exact now, and `sit_rise` reads as unknown."""
    fake = FakeRobotd(policy="sit")
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        assert (await t.get_state()).posture == "sitting"
        # and a sitting duck is refused a walk, rather than dragged along the floor
        ex = Executor(registry, t, contract=GLOT.frontmatter)
        result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
        assert not result.ok and "sitting" in result.summary
        await t.close()
    finally:
        await fake.stop()


async def test_a_malformed_line_does_not_kill_the_pump(robotd: FakeRobotd) -> None:
    """One unparseable line must not take the connection down with it."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", request_timeout_s=0.05)
    await t.connect()
    with pytest.raises(TransportError):
        await t.request("robot.neverAnswered")  # the fake answers this with junk
    assert t._pump is not None and not t._pump.done()
    await t.heartbeat()  # and the link still works afterwards
    assert (await t.get_state()).battery_percent == 66.0
    await t.close()


async def test_a_request_with_no_answer_times_out_and_forgets_itself(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", request_timeout_s=0.05)
    await t.connect()
    with pytest.raises(TransportError, match="no answer within"):
        await t.request("robot.neverAnswered")
    assert not t._pending  # a timed-out request must not leak its future
    await t.close()


def test_a_stop_a_heartbeat_and_a_twist_end_by_their_deadline_on_a_link_that_stops_reading(
    member: Member,
) -> None:
    """`request()` waited for its line to drain before its deadline began, and `notify()` had no
    deadline at all, so on a link whose peer, or the tunnel to it, stopped reading with the socket
    open, the drain never returned: a stop never came back, the heartbeat never failed and a
    twist waited for good, though each promises to end. The write, the drain and the answer are
    one deadline now, `request_timeout_s`, and a notification's drain has the same one. The drain
    is held open by a writer that never takes the line, and the loop's clock is the test's, so
    nothing here waits on the machine's speed."""
    with asyncio.Runner(loop_factory=SteppedLoop) as runner:
        runner.run(_held_by_a_link_that_stops_reading(member))


async def _held_by_a_link_that_stops_reading(member: Member) -> None:
    """Each call on a link of its own, since the first deadline gives a link up: what it had
    queued is dropped and every call after fails at once, without a line written."""
    loop = asyncio.get_running_loop()
    assert isinstance(loop, SteppedLoop)
    ended: dict[str, asyncio.Task[Any]] = {}
    for name in ("stop", "heartbeat", "twist"):
        t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
        unread = UnreadWriter()
        t._writer = unread  # type: ignore[assignment]
        bound = t.request_timeout_s
        calls: dict[str, Callable[[], Coroutine[Any, Any, Any]]] = {
            "stop": t.stop,
            "heartbeat": t.heartbeat,
            "twist": lambda t=t: t.notify(up.ROBOT_MOVE.name, {"vx": 0.0, "vy": 0.0, "wz": 0.0}),
        }
        task = asyncio.ensure_future(calls[name]())
        await unread.draining.wait()
        loop.now += bound / 2
        await loop.turns()
        assert not task.done(), f"the {name} ended at half its deadline"
        loop.now += bound / 2
        await loop.turns()
        assert task.done(), f"the {name} still waits on its drain, past request_timeout_s"
        ended[name] = task
        assert unread.aborted and t._lost is not None, f"the {name}'s link was not given up"
        assert len(unread.written) == 1 and not t._pending
        if name == "stop":
            assert task.result() is None, "a stop never raises"
            assert t.stop_error is not None and f"no answer within {bound:g}s" in t.stop_error
        later = asyncio.ensure_future(t.heartbeat())
        await loop.turns()
        assert later.done() and isinstance(later.exception(), HeartbeatError), "a later call"
        assert len(unread.written) == 1, "a call after the link was given up wrote a line"
    beat = ended["heartbeat"].exception()
    assert isinstance(beat, HeartbeatError) and "no answer within" in str(beat)
    twist = ended["twist"].exception()
    assert isinstance(twist, TransportError) and "took nothing within" in str(twist)


@pytest.mark.parametrize(
    ("what", "intent", "line"),
    [
        ("twist", Intent.move(vx=0.2), {"vx": 0.2, "vy": 0.0, "vyaw": 0.0}),
        ("pose", Intent(kind="pose", params={"pitch": 0.2}), {"pitch": 0.2}),
        ("skill", Intent(kind="do", params={"skill": "kick"}), {"skill": "kick"}),
    ],
)
def test_a_line_refused_at_its_deadline_never_reaches_the_robot(
    member: Member, what: str, intent: Intent, line: dict[str, Any]
) -> None:
    """A line the socket took nothing of within `request_timeout_s` was refused, and was left in
    the writer's buffer on a link nobody gave up, so the moment the far end read again it went
    out after its refusal: a twist, a pose no stop undoes, a skill refused as "no answer within
    2s". The link is given up at the deadline now, what was queued on it dropped, and nothing
    refused reaches the body. The writer is asyncio's own over a loopback socketpair whose far
    end reads nothing, filled past its high-water mark, and the loop's clock is the test's."""
    if (what == "pose" and not member.body.poses) or (
        what == "skill" and member.body.skill_verbs is not None
    ):
        pytest.skip(f"{member.body.name} sends no {what} this way")
    with asyncio.Runner(loop_factory=SteppedLoop) as runner:
        runner.run(_refused_then_read(member, intent, line))


async def _refused_then_read(member: Member, intent: Intent, line: dict[str, Any]) -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, SteppedLoop)
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
    t._move_refusal = lambda *_: None  # type: ignore[method-assign]
    reader, writer, far = await stuck_link()
    t._reader, t._writer = reader, writer
    t._pump = asyncio.create_task(t._read_loop())
    try:
        sending = asyncio.ensure_future(t.send_intent(intent))
        await loop.turns()
        loop.now += t.request_timeout_s
        await loop.turns()
        ack = sending.result()
        assert not ack.accepted and f"within {t.request_timeout_s:g}s" in (ack.reason or ""), ack
        sent = json.dumps(line, separators=(",", ":")).encode()
        far.setblocking(False)  # the far end reads again, as a robot does once let go
        received = bytearray()
        while sent not in received[-4096:]:  # until the refused line, or the link's end
            try:
                chunk = await loop.sock_recv(far, 2**20)
            except OSError:
                break
            if not chunk:
                break
            received += chunk
        assert sent not in received[-4096:], (
            f"the {intent.kind} refused with {ack.reason!r} went out once the link read again"
        )
        assert t._lost is not None, "and the link was not given up"
    finally:
        await let_go(writer, far)


def test_a_heartbeat_a_stop_and_a_twist_at_once_each_end_by_their_own_deadline(
    member: Member,
) -> None:
    """Three calls queued on one paused writer each end by their own `request_timeout_s`, none
    behind another, and the stop says it did not land."""
    with asyncio.Runner(loop_factory=SteppedLoop) as runner:
        runner.run(_three_at_once(member))


async def _three_at_once(member: Member) -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, SteppedLoop)
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
    reader, writer, far = await stuck_link()
    t._reader, t._writer = reader, writer
    t._pump = asyncio.create_task(t._read_loop())
    bound = t.request_timeout_s
    try:
        calls = [
            asyncio.ensure_future(t.heartbeat()),
            asyncio.ensure_future(t.stop()),
            asyncio.ensure_future(t.notify(up.ROBOT_MOVE.name, {"vx": 0.0})),
        ]
        await loop.turns()
        loop.now += bound * 0.99
        await loop.turns()
        assert not any(c.done() for c in calls), "ended before the deadline"
        loop.now += bound * 0.02
        await loop.turns()
        assert all(c.done() for c in calls), "one waited behind another"
        assert "no answer within" in str(calls[0].exception())
        assert "took nothing within" in str(calls[2].exception())
        assert t.stop_error and calls[1].result() is None
        assert not t._pending
    finally:
        await let_go(writer, far)


def test_a_close_on_a_link_that_stopped_reading_ends(member: Member) -> None:
    """A close waited on `wait_closed()` with no deadline, and asyncio closes a socket only once
    what is queued has gone, so on a link that stopped reading a run's teardown never ended. A
    close waits as long as a line may take now, `request_timeout_s`, and past it drops the link
    and what was queued, on either body."""
    with asyncio.Runner(loop_factory=SteppedLoop) as runner:
        runner.run(_closed_on_a_stuck_link(member))


async def _closed_on_a_stuck_link(member: Member) -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, SteppedLoop)
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
    reader, writer, far = await stuck_link()
    t._reader, t._writer = reader, writer
    t._pump = asyncio.create_task(t._read_loop())
    try:
        closing = asyncio.ensure_future(t.close())
        await loop.turns()
        loop.now += t.request_timeout_s / 2
        await loop.turns()
        assert not closing.done(), "a close gave up before its time"
        loop.now += t.request_timeout_s / 2
        await loop.turns()
        assert closing.done(), (
            f"close() still waits on wait_closed() for {writer.transport.get_write_buffer_size()} "
            "bytes nobody reads, past request_timeout_s"
        )
    finally:
        await let_go(writer, far)


class _Prompt:
    """A writer whose drain returns at once, as asyncio's does under its high-water mark."""

    def __init__(self) -> None:
        self.written: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(data)

    async def drain(self) -> None:
        return None


def test_a_cancel_that_lands_as_the_answer_arrives_is_not_swallowed(member: Member) -> None:
    """Python 3.11's `wait_for` returned the answer and dropped a cancel landing in the same turn,
    and the executor's one cancel of a verb was lost with it. `asyncio.timeout` raises it, on
    every Python."""
    with asyncio.Runner(loop_factory=SteppedLoop) as runner:
        runner.run(_cancelled_as_answered(member))


async def _cancelled_as_answered(member: Member) -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, SteppedLoop)
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1", body=member.body)
    t._writer = _Prompt()  # type: ignore[assignment]
    asking = asyncio.ensure_future(t.request(up.ROBOT_HEALTH.name))
    await loop.turns(1)
    (req_id,) = t._pending
    t._answered(req_id, {"jsonrpc": "2.0", "id": req_id, "result": {"healthy": True}})
    asking.cancel()
    await loop.turns()
    assert asking.cancelled(), "a cancel that landed as the answer did was swallowed"


async def test_a_substituted_sound_says_it_was_substituted(robotd: FakeRobotd) -> None:
    """Seven tags and no TTS, so substituting is right — doing it silently was not."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    ack = await t.send_intent(Intent.sound("trumpet", "ta-da"))
    assert ack.accepted and ack.reason is not None and "not a duck sound" in ack.reason
    assert robotd.requests[-1]["params"] == {"tag": "chirp"}
    assert (await t.send_intent(Intent.sound("greet", "hi"))).reason is None
    await t.close()


async def test_an_upstream_error_carries_its_code(robotd: FakeRobotd) -> None:
    """`BUSY` and `PERMISSION_DENIED` are different answers, and both were flattened to text.
    So are a call robotd does not have and a member of one it does not know, the two ways a
    robotd from another release refuses, each by name."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    with pytest.raises(TransportError) as caught:
        await t.request("robot.notAMethod")
    assert caught.value.code == up.ERR_METHOD_NOT_FOUND and "robot.notAMethod" in str(caught.value)
    with pytest.raises(TransportError) as caught:
        await t.request(up.ROBOT_LOOK.name, {"x": 1.0, "elevation": 0.2})
    assert caught.value.code == up.ERR_INVALID_PARAMS and "`elevation`" in str(caught.value)
    # on the version Roboglot read, which upstream does not promise means the same calls
    assert f"API v{CURRENT_API}" in str(caught.value) and "has not read" in str(caught.value)
    await t.close()


async def test_no_camera_without_url(robotd: FakeRobotd) -> None:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    assert await t.get_frame() is None
    await t.close()


# ── the robot at the pin ─────────────────────────────────────────────────────────────────

#: Every verb of the Microduck's that reaches robotd's socket without a camera.
WIRE_VERBS = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n"
    "  allow: [walk, kick, quack, gaze, stand_up]\nsuccess: [x]\n---\n# Task\nx\n"
)


async def test_nothing_roboglot_sends_is_a_member_robotd_does_not_know(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """Every params type robotd decodes denies unknown fields, so a member it does not know is
    refused by name, on that one call. That is how a robotd from another release says a call
    changed shape, and a notification gets no answer at all: a `robot.move` robotd refused
    would be a walk Roboglot reported and the duck never took. The fake decodes the way robotd
    does at the pin, and every verb that reaches the socket, a held gaze, a pose and a stop go
    through it with nothing refused."""
    robotd.fallen, robotd.recover_on_enable = True, True  # so that stand_up has to ask
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.sleep = _quick  # type: ignore[method-assign]
    ex = Executor(registry, t, contract=WIRE_VERBS.frontmatter)
    for verb, params in (
        ("stand_up", {}),
        ("walk", {"vx": 0.1, "duration_s": 0.2}),
        ("kick", {"leg": "left"}),
        ("quack", {"text": "hi"}),
        ("gaze", {"direction": "left"}),
    ):
        result = await ex.run_verb(verb, params)
        assert result.ok, (verb, result.summary)
    await until_async(
        lambda: _heads(robotd) > 0,
        30.0,
        what="the gaze going out again as robot.head did not happen",
    )
    assert (await t.send_intent(Intent(kind="pose", params={"z": 0.0, "pitch": 0.1}))).accepted
    await t.stop()
    await _landed(t)
    assert robotd.rejected == []
    sent = {r["method"] for r in robotd.requests} | {n["method"] for n in robotd.notifications}
    wire = (up.HELLO, up.ROBOT_SUBSCRIBE, up.ROBOT_ENABLE, up.ROBOT_MOVE, up.ROBOT_DO)
    wire += (up.ROBOT_SOUND, up.ROBOT_LOOK, up.ROBOT_HEAD, up.ROBOT_POSE, up.ROBOT_STOP)
    wire += (up.ROBOT_HEALTH,)
    assert {ref.name for ref in wire} <= sent
    await t.close()


async def test_a_call_the_robot_does_not_have_fails_the_verb_that_needs_it(
    registry: VerbRegistry,
) -> None:
    """A robotd from another release answers METHOD_NOT_FOUND naming a call it does not have,
    which is the refusal upstream put where the version gate was. The verb that needed the call
    fails with the code, the name and both versions, instead of reporting what the duck did not
    do, since a robot Roboglot has not read is served now and this is how it says no."""
    newer = CURRENT_API + 1
    fake = FakeRobotd(api_version=newer, missing=frozenset({up.ROBOT_LOOK.name}))
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        ex = Executor(registry, t, contract=GLOT.frontmatter)
        result = await ex.run_verb("gaze", {"direction": "left"})
        assert not result.ok and str(up.ERR_METHOD_NOT_FOUND) in result.summary
        assert up.ROBOT_LOOK.name in result.summary
        assert f"robotd speaks API v{newer} and Roboglot read API v{CURRENT_API}" in result.summary
        await t.close()
    finally:
        await fake.stop()


async def test_the_state_lists_as_assumed_only_what_upstream_api_calls_unverified(
    robotd: FakeRobotd,
) -> None:
    """`extras.assumptions` is what the pilot is told not to take for the robot's own work, so
    nothing read in robotd's source belongs in it. Posture was its one entry until the policy
    labels were read at the pin. On a robot with no camera what is left is stand_up's
    `robot.enable`, which upstream does not promise gets a fallen duck up, and the lens assumed
    for a tall or a wide `/frame` joins it while one is in use
    (`test_the_first_frame_from_mediad_is_taken_for_the_lens_its_shape_names`)."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    listed = (await t.get_state()).extras["assumptions"]
    assert listed == [up.STAND_UP_RPC.name]
    assert set(listed) <= {ref.name for ref in up.refs_by_status("UNVERIFIED")}
    await t.close()


# ── posture fails closed ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("label", "posture"), [("walk", "standing"), ("stand", "standing")])
async def test_the_two_labels_that_stand_the_duck_up(label: str, posture: str) -> None:
    fake = FakeRobotd(policy=label, skills=STOCK_SKILLS)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert state.posture == posture and state.extras["posture_reason"] is None
        await t.close()
    finally:
        await fake.stop()


@pytest.mark.parametrize(
    "label",
    [
        "sit_rise",  # no robotd says this; the substring match read it as sitting
        "rise",
        "ground_pick",
        "skill",
        "held",
        "homing",
        "rest",
        "limp_fall",
        "limp_pose",
        "kick_left",  # one of the robot's own skills
        "kick_left:unwind",
        "moonwalk",  # whatever a newer robotd adds
    ],
)
async def test_every_other_label_reads_as_unknown_and_refuses_a_walk(
    registry: VerbRegistry, label: str
) -> None:
    """robotd reports far more labels than the three Roboglot reads, and every one without `sit`
    in it used to read as standing unless the duck had fallen, so a duck in somebody's hands,
    one riding a fall down, one halfway through a kick and whatever a newer robot adds could
    each be sent a walk. Each now reads as unknown, says which label it was, and refuses twice:
    in the precondition, and in the transport, for a caller that never checked one."""
    fake = FakeRobotd(policy=label, skills=STOCK_SKILLS)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert state.posture == "unknown" and state.extras["fall_detection"] is True
        assert repr(label) in state.extras["posture_reason"]

        ex = Executor(registry, t, contract=GLOT.frontmatter)
        result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
        assert not result.ok and result.summary.startswith("cannot walk: posture is unknown")
        assert repr(label) in result.summary

        ack = await t.send_intent(Intent.move(0.1, 0.0, 0.0))
        assert not ack.accepted and repr(label) in (ack.reason or "")
        await _landed(t)
        assert _moves(fake) == 0
        await t.close()
    finally:
        await fake.stop()


async def test_a_skill_named_like_a_gait_is_still_a_skill() -> None:
    """robotd keeps only `ground_pick` and `sit_toggle` back from the names a policy set may
    give a skill, so a set can call one `walk`. The robot's own skill list is read first."""
    fake = FakeRobotd(policy="walk", skills=["walk"])
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert (
            state.posture == "unknown"
            and "also one of its skills" in state.extras["posture_reason"]
        )
        await t.close()
    finally:
        await fake.stop()


async def test_a_frame_that_names_no_policy_is_unknown() -> None:
    fake = FakeRobotd(policy=None)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert state.posture == "unknown" and "names no policy" in state.extras["posture_reason"]
        await t.close()
    finally:
        await fake.stop()


async def test_a_limp_duck_is_not_standing_whatever_its_label_says(registry: VerbRegistry) -> None:
    """`safety.limp` is robotd dropping the gains so the duck yields. Read before the label,
    which on its own would have stood this one up."""
    fake = FakeRobotd(policy="walk", limp=True)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert state.posture == "unknown" and "safety.limp" in state.extras["posture_reason"]
        ex = Executor(registry, t, contract=GLOT.frontmatter)
        result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
        assert not result.ok and "safety.limp" in result.summary
        await _landed(t)
        assert _moves(fake) == 0
        await t.close()
    finally:
        await fake.stop()


async def test_a_duck_somebody_holds_is_held_before_it_is_fallen(registry: VerbRegistry) -> None:
    """Held at an angle, a duck reads as fallen as well as picked up. "Fallen; run stand_up
    first" sent the pilot to the one verb that asks the policy to drive, with the legs in a
    person's hands. Being held is read first, everything that moves the duck refuses on it,
    `stand_up` among them, and nothing that moves a joint goes out."""
    fake = FakeRobotd(policy="held", picked_up=True, fallen=True)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert state.posture == "unknown" and state.extras["picked_up"] is True
        assert "holding" in state.extras["posture_reason"]

        ex = Executor(registry, t, contract=MOVERS.frontmatter)
        for verb, params in (
            ("walk", {"vx": 0.1, "duration_s": 0.2}),
            ("kick", {"leg": "left"}),
            ("gaze", {"direction": "left"}),
            ("stand", {}),
            ("stand_up", {}),
        ):
            result = await ex.run_verb(verb, params)
            assert not result.ok and "holding" in result.summary, (verb, result.summary)
            assert "stand_up first" not in result.summary, verb
        await _landed(t)
        spoken = {r["method"] for r in fake.requests} | {n["method"] for n in fake.notifications}
        assert not spoken & {"robot.move", "robot.do", "robot.look", "robot.enable"}
        await t.close()
    finally:
        await fake.stop()


async def _quick(seconds: float) -> None:
    """A verb's sleeps cut to what the fake needs: a frame or three to answer in."""
    await asyncio.sleep(min(seconds, 0.3))


def _polled(t: JsonRpcUnixTransport) -> None:
    """`stand_up`'s reads, every quarter second for up to ten, cut short, on a clock that keeps
    the time they say they waited, which the verb reads. The fake pushes a frame every tenth of a
    second, so a new state reaches it within a few reads."""
    waited = [0.0]

    async def sleep(seconds: float) -> None:
        waited[0] += seconds
        await asyncio.sleep(min(seconds, 0.03))

    t.sleep = sleep  # type: ignore[method-assign]
    t.now = lambda: waited[0]  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("policy", "fallen", "recovers", "enabled", "ok", "summary"),
    [
        ("walk", False, False, False, True, "already upright"),
        ("sit", False, False, False, False, "the duck is upright and seated: run stand"),
        ("walk", True, True, True, True, "upright"),
        ("homing", False, True, True, True, "upright"),
        ("homing", False, False, True, False, "posture is unknown (robotd reports policy 'homing'"),
        ("walk", True, False, True, False, "robotd does not promise to get a fallen duck up"),
    ],
    ids=["standing", "seated", "fallen", "unknown", "unknown-after", "fallen-stays-down"],
)
async def test_stand_up_reads_the_duck_before_it_asks_the_policy_to_drive(
    registry: VerbRegistry,
    policy: str,
    fallen: bool,
    recovers: bool,
    enabled: bool,
    ok: bool,
    summary: str,
) -> None:
    """`robot.enable` is motion. It went out before anything was read, to a duck already on its
    feet and to one on its seat as much as to one on the floor, and afterwards a duck that was
    merely not fallen was called upright. Now a fallen duck and one that is `unknown` for a
    reason other than a person holding it are asked, and only one that reads standing after is
    called upright. One still down afterwards was told an onboard recovery had not finished, and
    on daemon-v0.16.1 robotd runs none (`up.FALLEN_IS_A_REPORT`)."""
    fake = FakeRobotd(policy=policy, fallen=fallen)
    fake.recover_on_enable = recovers
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        _polled(t)
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        assert result.ok is ok and summary in result.summary, result.summary
        assert ("robot.enable" in [r["method"] for r in fake.requests]) is enabled
        await t.close()
    finally:
        await fake.stop()


@pytest.mark.parametrize(
    ("policy", "fallen", "limp"),
    [
        ("limp_fall", False, True),  # riding the fall down: unknown, on safety.limp
        ("limp_fall", True, True),  # landed, and still limp: fallen
        ("limp_pose", True, False),  # being posed on the floor: fallen
        ("limp_pose", False, False),  # being posed where it does not read as down: unknown
    ],
    ids=["limp", "limp-landed", "posed-landed", "posed"],
)
async def test_stand_up_says_robotd_still_has_the_duck_after_a_fall(
    registry: VerbRegistry, policy: str, fallen: bool, limp: bool
) -> None:
    """From daemon-v0.16.2 robotd goes limp as it predicts a fall, poses the duck and only then
    hands it back to the policy (`up.LIMP_FALL`). A duck robotd still had in that sequence when
    `stand_up` gave up on it was told only that its posture was unknown, or, once it had landed
    and read as fallen, that robotd does not promise to get a fallen duck up and that it may
    need a hand. It is told robotd still has it and hands it back once it has posed it, and to
    run the verb again.

    With upstream's defaults the sequence is over within about 2.1 s, so robotd still has the duck
    at the end of the wait only after a fall it caught during it, and the fake catches one as the
    request arrives and never lets it go. Before it, the duck is down with the policy driving it,
    as robotd leaves one once its sequence is over, and the request goes out as it does to any
    duck that is down."""
    fake = FakeRobotd(policy="walk", fallen=True)
    fake.on_enable = {"policy": policy, "fallen": fallen, "limp": limp}
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        _polled(t)
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        said = result.summary
        assert not result.ok and "may need a hand" not in said, said
        assert f"robotd is still answering the fall itself (policy {policy!r}: " in said, said
        assert up.NOT_STANDING_LABELS[policy] in said and "run stand_up again in a moment" in said
        assert "robot.enable" in [r["method"] for r in fake.requests]
        await t.close()
    finally:
        await fake.stop()


@pytest.mark.parametrize(
    ("policy", "fallen", "limp", "then", "ok", "summary"),
    [
        ("limp_fall", False, True, {"policy": "stand", "limp": False}, True, "upright"),
        ("limp_pose", True, False, {"policy": "stand", "fallen": False}, True, "upright"),
        ("limp_pose", True, False, {"policy": "walk"}, False, "so it may need a hand"),
    ],
    ids=["limp-then-up", "posed-then-up", "posed-then-down"],
)
async def test_stand_up_judges_a_duck_robotd_hands_back_before_it_reads_again(
    registry: VerbRegistry,
    policy: str,
    fallen: bool,
    limp: bool,
    then: dict[str, Any],
    ok: bool,
    summary: str,
) -> None:
    """A duck robotd has in its limp-fall sequence when `stand_up` is asked is back with the
    policy within about 2.1 s by default (`up.LIMP_FALL`), well inside the wait `stand_up` gives
    it. It is judged then like any other duck: upright as soon as it stands, and told it may need
    a hand if it is still down when the wait is over. The label on the first frame is not what it
    is told about, since robotd no longer has the duck. The request goes out first, and to a robot
    already enabled it changes nothing."""
    fake = FakeRobotd(policy=policy, fallen=fallen, limp=limp)
    fake.on_enable = then
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        _polled(t)
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        said = result.summary
        assert result.ok is ok and summary in said and "still answering" not in said, said
        assert "robot.enable" in [r["method"] for r in fake.requests]
        await t.close()
    finally:
        await fake.stop()


async def test_stand_up_waits_for_a_duck_the_policy_gets_up_late(
    registry: VerbRegistry,
) -> None:
    """`stand_up` read the duck once, three seconds after its request, and a duck the policy got
    up a moment later had already been told it may need a hand. It reads the duck as it waits,
    up to `STAND_UP_WAIT_S`, and a duck that stands six seconds in is upright. Nothing is sent
    while it waits but the one request."""
    from roboglot_microduck.verbs import STAND_UP_WAIT_S

    fake = FakeRobotd(policy="walk", fallen=True)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        clock = _Tries(t, fake, {6.0: {"fallen": False, "policy": "stand"}})
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        assert result.ok and result.summary == f"upright after {clock.now:.1f} s", result.summary
        assert result.data["waited_s"] == round(clock.now, 2), result.data
        assert clock.now == 6.0 < STAND_UP_WAIT_S, clock.now
        methods = [r["method"] for r in fake.requests]
        assert methods.count("robot.enable") == 1
        assert not {"robot.move", "robot.do", "robot.look", "robot.head"} & set(methods), methods
        await t.close()
    finally:
        await fake.stop()


async def test_stand_up_stops_waiting_for_a_duck_somebody_picks_up(
    registry: VerbRegistry,
) -> None:
    """A duck somebody picks up while `stand_up` waits for it is in their hands, and the wait
    ends there rather than running on to judge legs a person is holding."""
    from roboglot_microduck.verbs import STAND_UP_WAIT_S

    fake = FakeRobotd(policy="walk", fallen=True)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        clock = _Tries(t, fake, {1.0: {"picked_up": True}})
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        assert not result.ok and result.summary.startswith("asked the policy to run, but"), (
            result.summary
        )
        assert clock.now == 1.0 < STAND_UP_WAIT_S, clock.now
        await t.close()
    finally:
        await fake.stop()


#: A duck lying on its front, as gravity reads in its trunk: 58 degrees over, where robotd's limp
#: fall leaves one, which is "a hair short of fall_gravity_z, so not fallen"
#: (`up.FALLEN_IS_A_REPORT`).
ON_ITS_FRONT = [math.sin(math.radians(58.0)), 0.0, -math.cos(math.radians(58.0))]
#: What robotd makes of a duck as it tries a stand-up again, by the attributes of the fake: the
#: policy at work on it, posing it between two tries, parked once it is out of tries, and up.
TRYING = {"policy": "walk", "fallen": True}
POSING = {"policy": "limp_pose", "fallen": True}
PARKED = {"policy": "held", "fallen": True}
UP = {"policy": "walk", "fallen": False}


class _Tries:
    """`stand_up`'s wait on a clock of its own, with what robotd makes of the duck by that clock:
    `then` says what it is from each moment on, in seconds after the request. The wait goes on
    after a change only once the transport has read it for as long as robotd wants a duck to be up
    (`up.UPRIGHT_FOR_S`), and after any poll only with a frame young enough to be believed, so
    nothing here hangs on how fast the machine is or on when it holds this process up."""

    def __init__(
        self, t: JsonRpcUnixTransport, fake: FakeRobotd, then: dict[float, dict[str, Any]]
    ) -> None:
        self.t, self.fake, self.now = t, fake, 0.0
        self.then = sorted(then.items())
        t.sleep = self.sleep  # type: ignore[method-assign]
        t.now = lambda: self.now  # type: ignore[method-assign]

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        changed = False
        while self.then and self.then[0][0] <= self.now:
            changed = True
            for name, value in self.then.pop(0)[1].items():
                setattr(self.fake, name, value)
        if changed:
            await self.seen()
        await asyncio.sleep(0)
        young = state_stale_after_s(self.t.state_hz) / 2
        await until_async(
            lambda: (self.t.state_age_s() or 0.0) < young, 30.0, what="a fresh frame did not come"
        )

    async def seen(self) -> None:
        """Wait until the transport has read what the fake is now for `up.UPRIGHT_FOR_S`. A frame
        from before the change may have been under way, so the second read from here is the first
        sure to show it, and the span runs from when that one was taken, by the frames' own clock as
        the transport's does."""
        t, read = self.t, self.t._frames_read

        def taken() -> float:
            return (t._last_state or {})["t_ns"] / 1e9

        await until_async(
            lambda: t._frames_read >= read + 2, 30.0, what="a frame that shows it did not come"
        )
        first = taken()
        await until_async(
            lambda: taken() - first >= up.UPRIGHT_FOR_S,
            30.0,
            what="the frames after it did not come",
        )


async def _stands_up(
    fake: FakeRobotd, registry: VerbRegistry, then: dict[float, dict[str, Any]]
) -> tuple[Any, float, FakeRobotd]:
    """`stand_up` on the duck `fake` is, which becomes what `then` says, and how long after its
    request it ended, by the clock it waits on."""
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        clock = _Tries(t, fake, then)
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        await t.close()
        return result, clock.now, fake
    finally:
        await fake.stop()


@pytest.mark.parametrize(
    ("then", "ended", "ok", "said"),
    [
        ({3.0: POSING, 4.0: TRYING, 12.0: UP}, 12.0, True, "upright after 12.0 s"),
        ({13.75: POSING, 14.5: PARKED}, 15.5, False, "so the duck needs a hand"),
        ({}, 16.5, False, "the duck is still down 16 s later"),
        ({16.0: POSING}, 16.5, False, "It poses the duck again after each try at standing it up"),
    ],
    ids=["up-late", "parked", "down", "posing"],
)
async def test_stand_up_waits_out_robotds_own_tries_at_a_stand_up(
    registry: VerbRegistry, then: dict[float, dict[str, Any]], ended: float, ok: bool, said: str
) -> None:
    """From daemon-v0.21.0 robotd gives the policy three seconds to get a duck up, poses it and
    hands it over again, three times, and then parks it (`up.STAND_UP_WATCH`). `stand_up` gave up
    ten seconds after its request, in the middle of that: a duck the last try was getting up was
    told it may need a hand, and one robotd parked at fourteen seconds was never waited for, so
    nobody was told that nothing but a hand would do. It waits for as long as all of the tries can
    take, sixteen and a half seconds, and for no longer, ends as soon as the duck is up, and ends
    on a duck robotd has parked a second after it was. The robotd here is of the release that
    brought the tries, since from the one that gets a duck on its wheels up with the walking gait
    the wait is longer (`test_stand_up_waits_out_a_rollers_longer_tries`)."""
    fake = _at(up.STAND_UP_WATCH_SINCE, **TRYING)
    result, waited, fake = await _stands_up(fake, registry, then)
    assert result.ok is ok and said in result.summary, result.summary
    assert waited == ended, (waited, result.summary)
    assert fake.methods().count(up.ROBOT_ENABLE.name) == 1, "it asks once, and waits"
    sent = MOVING_CALLS & set(fake.methods())
    assert sent == {up.ROBOT_ENABLE.name}, sent


def _at(since: tuple[int, int, int], **duck: Any) -> FakeRobotd:
    """A fake robotd whose `hello` names the release `since`."""
    fake = FakeRobotd(**duck)
    fake.daemon_version = ".".join(str(n) for n in since)
    return fake


#: What robotd makes of a duck on its wheels as it gets it up, from daemon-v0.25.0: the walking gait
#: at work on it, labelled for the standing network it is kept in (`up.STAND_UP_WATCH`).
ROLLING = {"policy": "stand", "fallen": True}


def _still_down_at_the_pin() -> str:
    """What `stand_up` says of a duck still down once it has waited out robotd's tries on the
    release `FakeRobotd` names, the pin's: a roller's tries, which are the longer ones from the
    release that gets a duck on its wheels up with the walking gait, to the poll that ends the
    wait."""
    get_up = MICRODUCK.get_up
    assert get_up is not None and get_up.longer is not None
    since, within_s = get_up.longer
    pin = release_key(up.RELEASE.removeprefix("daemon-v"))
    assert pin is not None and pin >= (*since, 1), up.RELEASE
    waited = math.ceil(within_s / STAND_UP_POLL_S) * STAND_UP_POLL_S
    return f"the duck is still down {waited:.0f} s later"


@pytest.mark.parametrize(
    "since",
    [up.STAND_UP_WATCH_SINCE, up.ROLLER_GETUP_SINCE],
    ids=lambda since: ".".join(str(n) for n in since),
)
async def test_stand_up_waits_out_a_rollers_longer_tries(
    registry: VerbRegistry, since: tuple[int, int, int]
) -> None:
    """From daemon-v0.25.0 robotd gets a duck on its wheels up with the walking gait, and wants it
    up for a whole second before it hands it back to the roller network, where a walking duck is
    up after a fifth of one. Each try is longer by the difference, so all of a roller's tries can
    take longer than all of a walking duck's (`up.STAND_UP_WATCH`). Nothing in the state says
    which mode the duck is in, and `stand_up` gave up in the middle of a roller's last try,
    telling a duck robotd was getting up that it may need a hand. A duck on its wheels gets up
    here, on a robotd of the release that brought the tries and on one of the release that gets
    it up with the walking gait. From that release `stand_up` waits as long as a roller's tries
    can take, and on a release before it as long as it did."""
    get_up = MICRODUCK.get_up
    assert get_up is not None and get_up.longer is not None
    rolls_from, rolling_s = get_up.longer
    late = get_up.within_s + 2 * STAND_UP_POLL_S  # past a walking duck's tries, inside a roller's
    assert late < rolling_s
    result, waited, _ = await _stands_up(_at(since, **ROLLING), registry, {late: UP})
    if since < rolls_from:
        assert waited == math.ceil(get_up.within_s / STAND_UP_POLL_S) * STAND_UP_POLL_S
        assert f"the duck is still down {waited:.0f} s later" in result.summary, result.summary
    else:
        assert result.ok and result.summary == f"upright after {late:.1f} s", result.summary
        assert waited == late


@pytest.mark.parametrize(
    ("said", "waits"),
    [
        (None, "release"),
        (True, "release"),
        ("18", "release"),
        (math.nan, "release"),
        (-1.0, "release"),
        (18, "said"),
        (19.5, "said"),
        (math.inf, "longest"),
        (1000, "longest"),
    ],
    ids=["unsaid", "flag", "text", "nan", "negative", "whole", "fraction", "inf", "too-long"],
)
async def test_stand_up_waits_as_long_as_its_transport_read_off_the_release(
    said: Any, waits: str
) -> None:
    """`stand_up` waits as long as the transport read off the release the robot named
    (`extras.stand_up_within_s`), in whole seconds or not, and where the transport said nothing it
    can use, as long as all of robotd's tries can take on the release that brought them. It never
    waits longer than the longest of any release, which its timeout is sized for."""
    get_up = MICRODUCK.get_up
    assert get_up is not None and get_up.longer is not None
    longest_s = get_up.longer[1]
    waits_s = {"release": get_up.within_s, "said": said, "longest": longest_s}[waits]
    assert waits != "said" or get_up.within_s < said < longest_s, said
    waited = math.ceil(waits_s / STAND_UP_POLL_S) * STAND_UP_POLL_S
    extras: dict[str, Any] = {"retries_stand_up": True, "upright": False}
    if said is not None:
        extras["stand_up_within_s"] = said
    down = RobotState(policy="walk", posture="fallen", fallen=True, extras=extras)
    mock = MockTransport(states=[down])
    ended = await verbs_for(MICRODUCK)["stand_up"].execute(VerbContext(transport=mock), NoParams())
    assert not ended.ok, ended.summary
    assert f"the duck is still down {waited:.0f} s later" in ended.summary, ended.summary
    assert mock.now() == pytest.approx(waited), ended.summary


async def test_stand_up_says_at_once_that_robotd_has_parked_the_duck(
    registry: VerbRegistry,
) -> None:
    """A duck robotd has parked has its policy enabled already, so `robot.enable` only sets the flag
    again and nothing moves until somebody stands the duck on its feet (`up.STAND_UP_WATCH`).
    `stand_up` asked, waited ten seconds and said of it that the duck was still down and robotd
    does not promise to get it up, or that its posture was unknown, and a pilot that ran the verb
    again got the same. A second of nothing driving it is enough, and the line says what robotd
    did, what a person has to do, and that asking again does nothing."""
    result, waited, fake = await _stands_up(FakeRobotd(**PARKED), registry, {})
    said = result.summary
    assert not result.ok and said.startswith("asked the policy to run, and 1 s later "), said
    assert "tried to stand up and given up on" in said and "stand it on its feet" in said, said
    assert "Asking again changes nothing" in said, said
    assert waited == STAND_UP_POLL_S + up.STAND_UP_RESUME_S, waited
    assert fake.methods().count(up.ROBOT_ENABLE.name) == 1


async def test_a_moment_in_which_nothing_drives_the_duck_is_not_a_parked_one(
    registry: VerbRegistry,
) -> None:
    """robotd hands a parked duck back once somebody has stood it on its feet and it has stood still
    for a second (`up.STAND_UP_WATCH`). `stand_up` calls a duck parked only when a whole second of
    readings said nothing else, and the wait goes on through less, however often less comes: each
    time robotd parks the duck is a second of its own."""
    then = {
        **{1.0: POSING, 1.25: PARKED, 2.0: TRYING},
        **{2.5: POSING, 2.75: PARKED, 3.5: UP},
    }
    result, waited, _ = await _stands_up(FakeRobotd(**TRYING), registry, then)
    assert result.ok and result.summary == "upright after 3.5 s", result.summary
    assert waited == 3.5


def _becomes(fake: FakeRobotd, then: dict[float, dict[str, Any]]) -> None:
    """What robotd makes of the duck from each moment on, by the attributes of the fake, in seconds
    from now on a clock that skips ahead."""
    loop = asyncio.get_running_loop()
    for after, change in then.items():
        loop.call_later(after, lambda change=change: vars(fake).update(change))


@contextlib.asynccontextmanager
async def _a_duck_to_stand_up(
    fake: FakeRobotd, then: dict[float, dict[str, Any]]
) -> AsyncIterator[tuple[MicroduckAdapter, Executor]]:
    """`fake`, connected with a heartbeat as a run has one, about to be asked to stand up and
    becoming what `then` says from here on."""
    async with serving(fake) as duck:
        adapter = await MEMBERS[0].connected(duck)
        ex = _executor(adapter)
        beat = Heartbeat(adapter, ex.abort, period_s=0.5)
        beat.start()
        _becomes(duck, then)
        yield adapter, ex
        await beat.stop()
        await adapter.disconnect()


#: What `stand_up` says of a duck robotd has parked, none of which is so of any other duck that
#: nothing drives.
OF_A_PARKED_DUCK = ("given up on", "hands it back to its policy", "Asking again changes nothing")


@in_no_time
async def test_a_policy_waiting_for_its_filter_is_not_said_to_be_a_parked_duck() -> None:
    """A robotd that has only just come up drives nothing until its orientation filter has settled,
    a few seconds of samples: "IMU converging (keep the robot still) - the policy starts when it is
    ready" (robotd/src/main.rs:4226-4235). An enable ramps the joints home, labelled `homing`, and
    every tick after that and before the filter is ready is `held` (main.rs:4302-4316, :4480). Then
    the policy takes the duck and stands it up, with nobody's hand. `stand_up` gave such a duck a
    second and said that robotd had given up on it and that a person should stand it on its feet,
    which sent somebody's hands to a duck about to get up by itself. It waits, and says it is up."""
    then = {
        0.1: {"policy": "homing"},
        2.1: {"policy": "held"},  # home, and the filter not ready yet
        4.0: TRYING,  # ready: the policy has the duck
        6.0: UP,
    }
    async with _a_duck_to_stand_up(FakeRobotd(policy="held"), then) as (_, ex):
        stood = await ex.run_verb("stand_up", {})
        assert stood.ok and stood.summary.startswith("upright after 6."), stood.summary


@pytest.mark.parametrize("ready", [False, True], ids=["settling", "settled"])
@in_no_time
async def test_a_duck_at_home_is_parked_only_once_its_filter_has_settled(ready: bool) -> None:
    """The same wait on joints that were home already, which robotd ramps nowhere: every tick from
    before the request to the policy's first is `held`, as every tick of a parked duck is, for which
    an enable changes nothing either. robotd's health says whether the filter is ready, and while it
    is not a duck is waiting for that. With it ready, a `held` the request did nothing to is a duck
    robotd has given up on, and it is told so after a second."""
    duck = FakeRobotd(policy="held")
    duck.imu = {"ready": ready, "stale_blocks": 0}
    then = {3.0: {**TRYING, "imu": {"ready": True}}, 5.0: UP}
    async with _a_duck_to_stand_up(duck, {} if ready else then) as (_, ex):
        stood = await ex.run_verb("stand_up", {})
        assert stood.ok is not ready, stood.summary
        if ready:
            assert all(words in stood.summary for words in OF_A_PARKED_DUCK), stood.summary
            assert " 1 s later " in stood.summary, stood.summary


@in_no_time
async def test_a_policy_somebody_switched_off_is_not_said_to_be_a_parked_duck() -> None:
    """A person with the gamepad switches the policy off with Start at any moment, and a duck
    thrashing on the floor is when they do. robotd then holds it with nothing driving it
    (`robot.enable {on: false}`, main.rs:6658-6685), which is not a duck it has given up on: that
    one it poses first (main.rs:3854-3870). `stand_up` said it was, after a second, and that asking
    again would change nothing, where asking again is what starts a policy that is off. It is waited
    for like any duck that is still down, and asked again, it gets up."""
    duck = FakeRobotd(**TRYING)
    async with _a_duck_to_stand_up(duck, {1.0: {"policy": "held"}}) as (_, ex):
        first = await ex.run_verb("stand_up", {})
        assert not first.ok and _still_down_at_the_pin() in first.summary, first.summary
        assert not [words for words in OF_A_PARKED_DUCK if words in first.summary], first.summary
        duck.on_enable = UP
        again = await ex.run_verb("stand_up", {})
        assert again.ok, again.summary


@pytest.mark.parametrize(
    ("runs", "parked_at"),
    [
        ([("held", 4, "limp_pose")] * 9, 1.25),
        ([("walk", 1, None)] + [("held", 4, "limp_pose")] * 8, 1.5),
        ([("held", 1, None)] * 9, 1.25),
        ([("walk", 1, None)] + [("held", 2, "walk")] * 8, None),
        ([("homing", 2, "held")] + [("held", 3, "homing")] * 8, None),
        # parked, handed back and parked again between two readings: a second of its own each time
        ([("held", 4, "limp_pose")] * 3 + [("held", 7, "limp_pose")] * 6, 2.0),
    ],
    ids=["posed", "posed-later", "there-already", "switched-off", "homed", "parked-twice"],
)
async def test_which_held_is_a_parked_duck(
    runs: list[tuple[str, int, str | None]], parked_at: float | None
) -> None:
    """What each reading of `stand_up`'s wait says drove the tick, which run of that label it is and
    what came before it, from the one the request went out on, and when in the wait the duck is
    called parked: a second into a `held` that robotd posed the duck before, or that the request did
    nothing to, and into no other."""
    readings = [
        RobotState(
            policy=label,
            posture="fallen",
            fallen=True,
            extras={
                "retries_stand_up": True,
                "upright": False,
                "policy_run": {"number": number, "after": after},
            },
        )
        for label, number, after in [runs[0], *runs]
    ]
    mock = MockTransport(states=readings)
    ended = await verbs_for(MICRODUCK)["stand_up"].execute(VerbContext(transport=mock), NoParams())
    assert not ended.ok
    said = "given up on" in ended.summary
    assert said is (parked_at is not None), ended.summary
    if parked_at is not None:
        assert mock.now() == pytest.approx(parked_at), ended.summary


@pytest.mark.parametrize("driver", GIVE_WAY)
@in_no_time
async def test_a_duck_on_the_floor_with_its_policy_off_can_be_asked_up_past_a_dot(
    driver: str,
) -> None:
    """Only autonomous mode gets its duck up by itself, which is why `stand_up` stays out of its
    way. Laser tracking and soccer do not: with the policy off they ask for a twist nothing drives,
    and wait for the policy. A duck on the floor with its policy off and either of them on is driven
    by nobody, the enable is the one thing that gets it up, and `stand_up` refused to send it, in
    words that had the robot walking after the ball. It asks, and says whose the duck is once it is
    up."""
    duck = FakeRobotd(policy="held", fallen=True)
    setattr(duck, driver, Chase(head=[0.0, 0.2, 0.3, 0.0], twist=[0.0, 0.0, 0.0]))
    duck.on_enable = UP
    async with _a_duck_to_stand_up(duck, {}) as (_, ex):
        stood = await ex.run_verb("stand_up", {})
        assert stood.ok and stood.summary.startswith("upright after "), stood.summary
        assert SAYS["microduck", driver][0] in stood.summary.partition(", and now ")[2]
        assert duck.methods().count(up.ROBOT_ENABLE.name) == 1


@in_no_time
async def test_a_dot_seen_for_a_moment_does_not_end_the_wait_for_a_duck_getting_up() -> None:
    """Laser tracking is meant to be left on, and a duck being worked upright sweeps its camera
    across the room, so a red lamp can be its dot for a moment. robotd's own tries go on through it
    (main.rs:3799-3811), and `stand_up`, which sends nothing more anyway, ended its wait at that
    frame and answered that it had failed over a duck that was up a second later."""
    duck = FakeRobotd(**TRYING)
    duck.laser = Chase()  # on, with no dot in sight
    dot = Chase(head=[0.0, 0.2, 0.3, 0.0], twist=[0.1, 0.0, 0.0])
    then = {1.0: {"laser": dot}, 1.3: {"laser": Chase()}, 2.0: UP}
    async with _a_duck_to_stand_up(duck, then) as (_, ex):
        stood = await ex.run_verb("stand_up", {})
        assert stood.ok and stood.summary.startswith("upright after 2."), stood.summary


def test_a_duck_rocking_through_vertical_over_a_late_link_is_not_upright(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """robotd calls a duck up once it has been up for a fifth of a second by its own clock, "so a
    robot rocking through vertical on its way up is not called standing" (main.rs:244-245). Roboglot
    counted that fifth between the moments frames came. Here the duck is up in two frames a tenth of
    a second apart and down in the one before, and the second of the two is held up on the way by as
    long as a resent segment is: it was upright for as long as the next frame took to come. Every
    frame carries when it was taken (`up.STATE_T_NS`), which odometry is timed by already. One that
    does not is still timed by when it came, and nothing is measured across the two."""
    now = 100.0
    monkeypatch.setattr(jsonrpc_unix, "time", SimpleNamespace(monotonic=lambda: now))
    fake = FakeRobotd(policy="walk")
    period = 1.1 * up.UPRIGHT_FOR_S / 2  # two of them are the measure and a little more

    def upright(late_s: float, *, robots: Callable[[int], bool]) -> list[bool | None]:
        """What the transport makes of the duck at each of four frames, the third `late_s` late and
        each with robotd's clock on it where `robots` says."""
        nonlocal now
        t = JsonRpcUnixTransport("tcp://127.0.0.1:1")
        t.answered = {"api_version": CURRENT_API, "daemon_version": fake.daemon_version}
        made = []
        for tick, down in enumerate([True, False, False, False]):
            fake.gravity = ON_ITS_FRONT if down else [0.0, 0.0, -1.0]
            frame = fake.frame()["params"]
            frame["t_ns"] = round((50.0 + tick * period) * 1e9)
            if not robots(tick):
                del frame["t_ns"], frame["t"]
            now = 100.0 + tick * period + (late_s if tick == 2 else 0.0)
            t._took_state(frame)
            made.append(t._upright(frame))
        return made

    late = 0.95 * period  # it comes just before the next
    assert upright(late, robots=lambda _: True) == [False, False, False, True]
    assert upright(late, robots=lambda _: False) == [False, False, True, True]
    assert upright(0.0, robots=lambda tick: tick != 2) == [False, False, False, False]


async def test_a_duck_lying_just_short_of_fallen_is_not_upright(registry: VerbRegistry) -> None:
    """robotd's `fallen` is a trunk more than 60 degrees over, and its own answer to a fall leaves a
    duck on its front at 58, with the policy driving it and the label `walk`. `stand_up` read that
    as standing, said `already upright` of a duck on the floor and asked for nothing. It goes by
    robotd's own measure of up, on a robotd that has one, and asks, and calls the duck upright once
    it is."""
    fake = FakeRobotd(policy="walk")
    fake.gravity = ON_ITS_FRONT
    result, waited, _ = await _stands_up(fake, registry, {5.0: {"gravity": None}})
    assert result.ok and result.summary == "upright after 5.0 s", result.summary
    assert waited == 5.0
    assert fake.methods().count(up.ROBOT_ENABLE.name) == 1, "a duck on the floor is asked for"

    fake = FakeRobotd(policy="walk")
    fake.gravity = ON_ITS_FRONT
    result, waited, _ = await _stands_up(fake, registry, {})
    assert not result.ok and _still_down_at_the_pin() in result.summary, result.summary


async def test_a_duck_rocking_through_vertical_is_not_upright(registry: VerbRegistry) -> None:
    """A policy working a duck up rocks it, and a single frame on the way past vertical read as a
    duck on its feet. robotd asks for a fifth of a second of it, "so a robot rocking through
    vertical on its way up is not called standing" (`up.STAND_UP_WATCH`), and so does `stand_up`:
    every frame of that long has to say so."""
    fake = FakeRobotd(policy="walk")
    fake.rocking = itertools.cycle([ON_ITS_FRONT, [0.0, 0.0, -1.0]])
    result, waited, _ = await _stands_up(fake, registry, {4.0: {}, 8.0: {"rocking": None}})
    assert result.ok and result.summary == "upright after 8.0 s", result.summary
    assert waited == 8.0


@pytest.mark.parametrize("release", ["0.18.8", "0.20.1", "0.21.0-rc.1", None])
async def test_a_robotd_that_tries_no_stand_up_again_is_waited_for_as_it_was(
    registry: VerbRegistry, release: str | None
) -> None:
    """Nothing before daemon-v0.21.0 tries a stand-up again or parks a duck, and nothing there says
    when a duck is up but the label and `fallen`, so `stand_up` waits ten seconds, calls `held` a
    posture nobody can tell, and takes a duck that reads as standing for one that stands, word for
    word as it did. A robotd that names no release, as one whose own build cannot say, is taken for
    one of them."""

    def older(**duck: Any) -> FakeRobotd:
        fake = FakeRobotd(api_version=50, **duck)
        fake.daemon_version = release
        return fake

    result, waited, _ = await _stands_up(older(**TRYING), registry, {})
    assert waited == STAND_UP_WAIT_S == 10.0
    assert result.summary == (
        "asked the policy to run, and the duck is still down 10 s later: robotd does not promise "
        "to get a fallen duck up, so it may need a hand"
    )
    result, waited, _ = await _stands_up(older(policy="held"), registry, {})
    assert waited == 10.0 and result.summary.startswith(
        "asked the policy to run, and 10 s later posture is unknown (robotd reports policy 'held'"
    ), result.summary
    result, waited, _ = await _stands_up(older(policy="limp_pose"), registry, {})
    assert waited == 10.0 and "once it has posed it, so run stand_up again" in result.summary
    lying = older(policy="walk")
    lying.gravity = ON_ITS_FRONT
    result, _, _ = await _stands_up(lying, registry, {})
    assert result.ok and result.summary == "already upright"


@pytest.mark.parametrize("release", ["current", "0.20.1"], ids=["measured", "before-the-measure"])
async def test_a_duck_on_its_front_is_refused_a_walk_until_robotd_measures_it_up(
    registry: VerbRegistry, release: str
) -> None:
    """robotd's own answer to a fall leaves a duck on its front at 58 degrees, short of the 60
    its `fallen` takes, with the label `walk` (`up.FALLEN_IS_A_REPORT`). `stand_up` went by
    robotd's own measure of up already, but posture read `standing` of that duck, and a walk was
    sent to a duck lying on the floor. Where robotd measures up, from daemon-v0.21.0, the duck
    reads `unknown` until it is up by that measure, with the reason naming it, and a walk is
    refused with nothing sent. A robotd from before that gives no such measure, so the fixed
    angle of `fallen` is all there is, and the duck reads as it did."""
    fake = FakeRobotd(policy="walk")
    if release != "current":
        fake = FakeRobotd(api_version=50, policy="walk")
        fake.daemon_version = release
    fake.gravity = ON_ITS_FRONT
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        state = await t.get_state()
        assert not state.fallen
        if release != "current":
            assert state.posture == "standing" and state.extras["upright"] is None
            await t.close()
            return
        limit = math.degrees(math.acos(-up.UPRIGHT_GRAVITY_Z))
        why = (
            "robotd measures the duck's trunk 58 degrees from upright, past the "
            f"{limit:.0f} it calls up, so it is not up: run stand_up"
        )
        assert state.posture == "unknown" and state.extras["posture_reason"] == why, state
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb(
            "walk", {"vx": 0.1, "duration_s": 0.2}
        )
        assert not result.ok and f"posture is unknown ({why})" in result.summary, result.summary
        await _landed(t)
        assert "robot.move" not in {n["method"] for n in fake.notifications}

        fake.gravity = None  # stood up
        await until_async(
            lambda: t._upright(t._last_state or {}) is True, 30.0, what="the duck never read up"
        )
        state = await t.get_state()
        assert state.posture == "standing" and state.extras["posture_reason"] is None, state
        await t.close()
    finally:
        await fake.stop()


async def test_stand_up_stops_waiting_for_a_duck_its_own_brain_takes(
    registry: VerbRegistry,
) -> None:
    """Switched to driving itself while `stand_up` waits, the duck is autod's to get up, and what
    became of it after that is nothing the request did. The wait ends there and says whose the duck
    is, rather than run on and judge it."""
    fake = FakeRobotd(**TRYING)
    result, waited, _ = await _stands_up(fake, registry, {2.0: {"autonomous": True}})
    said = result.summary
    assert not result.ok and said.startswith("asked the policy to run, but robotd"), said
    assert all(words in said for words in SAYS["microduck", "autonomous"]), said
    assert waited == 2.0, waited


def test_stand_up_has_the_time_its_wait_takes() -> None:
    """The executor ends a verb at its own timeout, fifteen seconds for `stand_up` whatever it waits
    for, so a wait of sixteen and a half would have ended as a timeout that says nothing of the
    duck. Each body's timeout leaves its own wait the same five seconds it always had, and the wait
    is what robotd's tries add up to, by its defaults: the fall it may be riding down, then four
    times three seconds and a ramp. From daemon-v0.25.0, which gets a duck on its wheels up with
    the walking gait, each try is longer by the second robotd wants a roller up for, less the
    fifth it wants of a walking duck, and the timeout leaves that longer wait its five
    seconds."""
    get_up = MICRODUCK.get_up
    assert get_up is not None and get_up.since == (0, 21, 0)
    assert get_up.within_s == 1.5 + 0.6 + 4 * (3.0 + 0.6) == 16.5
    assert get_up.longer == ((0, 25, 0), 1.5 + 0.6 + 4 * (3.0 + 1.0 - 0.2 + 0.6))
    assert get_up.longer[1] == 19.7
    assert verbs_for(MICRODUCK)["stand_up"].timeout_s == 24.7
    assert STAND_IN.get_up is None and verbs_for(STAND_IN)["stand_up"].timeout_s == 15.0


async def test_stand_up_asks_nothing_of_a_duck_nobody_can_see(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """With no state arriving, Roboglot cannot see whether the duck is down or in somebody's
    hands, so it does not ask the policy to drive it either way."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    assert robotd._stream is not None
    robotd._stream.cancel()  # the stream stops, and nothing marks the last frame fresh again
    with contextlib.suppress(asyncio.CancelledError):
        await robotd._stream
    robotd._stream = None
    t._last_state_at = None
    result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
    assert not result.ok and "nothing is reporting" in result.summary
    assert "robot.enable" not in [r["method"] for r in robotd.requests]
    await t.close()


@pytest.mark.parametrize(("policy", "fallen"), [("walk", True), ("homing", False)])
async def test_stand_up_asks_nothing_of_a_duck_whose_robot_cannot_say_it_is_held(
    registry: VerbRegistry, policy: str, fallen: bool
) -> None:
    """A robotd from before its pick-up detector leaves `safety.picked_up` out of every frame,
    and the floor serves every release back to daemon-v0.11.0 now. `picked_up` read as False
    there, so a duck held at an angle, which reads as fallen, was sent `robot.enable`, and the
    legs moved in the hands holding it. Not knowing whether the duck is held is refused here as
    not knowing its posture is refused a walk, and the state says the pick-up is unknown."""
    fake = FakeRobotd(policy=policy, fallen=fallen, picked_up=None)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        extras = (await t.get_state()).extras
        assert extras["picked_up"] is None and extras["pickup_detection"] is False
        result = await Executor(registry, t, contract=MOVERS.frontmatter).run_verb("stand_up", {})
        assert not result.ok and "does not report whether somebody is holding" in result.summary
        assert "robot.enable" not in [r["method"] for r in fake.requests]
        await t.close()
    finally:
        await fake.stop()


#: What a test leaves out of a `safety` block, as against a value it writes there.
_ABSENT = object()


def _block(base: dict[str, Any], key: str, value: object) -> dict[str, Any]:
    block = dict(base)
    if value is _ABSENT:
        del block[key]
    else:
        block[key] = value
    return block


async def _what_roboglot_makes_of(member: Member, safety: dict[str, Any]) -> dict[str, Any]:
    """What Roboglot makes of a robot whose every frame carries `safety`: the state it reads,
    whether a twist a verb sends is accepted, whether a walk, a `stand_up` and, on a body that
    turns its head, a `gaze` run, and which calls went out for them. `walked` is the walk verb's
    own `robot.move`, told apart from the bare twist sent before it, and `moved` any `robot.move`
    at all. The robot stands up a moment after it is asked to, so a `stand_up` that asks ends
    quickly."""
    fake = member.fake()
    fake.safety_block = safety
    fake.stand_after_s = 0.3
    await fake.start()
    try:
        adapter = await member.connected(fake)
        t = _transport(adapter)
        state = await adapter.get_state()
        verb = _Verb(t)
        twist = await verb.send(Intent.move(0.1, 0.0, 0.0))
        await verb.end()
        await _landed(t)  # the bare twist has reached the fake, so the walk's are told from it
        before_the_walk = len(fake.methods())
        ex = _executor(adapter)
        walked = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.3})
        stood = await ex.run_verb("stand_up", {})
        looked = await ex.run_verb("gaze", {"direction": "left"}) if member.body.looks else None
        await _landed(t)
        sent = fake.methods()
        await adapter.disconnect()
    finally:
        await fake.stop()
    return {
        "posture": state.posture,
        "reason": state.extras["posture_reason"],
        "fall_detection": state.extras["fall_detection"],
        "pickup_detection": state.extras["pickup_detection"],
        "picked_up": state.extras["picked_up"],
        "twist_accepted": twist.accepted,
        "walk_ok": walked.ok,
        "stand_up_ok": stood.ok,
        "stand_up_said": stood.summary,
        "gaze_ok": None if looked is None else looked.ok,
        "moved": "robot.move" in sent,
        "walked": "robot.move" in sent[before_the_walk:],
        "enabled": "robot.enable" in sent,
        "head_moved": bool({"robot.look", "robot.head"} & set(sent)),
    }


@pytest.mark.parametrize(
    "value", [1, "true", {"held": True}, [True]], ids=["1", "string", "object", "list"]
)
@pytest.mark.parametrize("key", ["fallen", "picked_up", "limp"])
async def test_a_safety_flag_roboglot_cannot_read_moves_nothing(
    member: Member, key: str, value: object
) -> None:
    """Null is a flag not reported, but a `1`, a `"true"`, an object or a list is a flag sent in a
    shape Roboglot cannot read, and a robot Roboglot cannot vouch for. Reading it as absent let a
    walk out: `picked_up: 1` beside `policy: walk` read as standing and sent three robot.move, and
    so did `limp: "true"`, while `picked_up: "false"` read as held for being a word that is not
    empty, and `fallen: "false"` read as a robot on the floor. It reads as `unknown` now, the
    reason quotes the value, and nothing that moves it goes out, on its feet or on the floor: a
    twist a verb sends, a walk, `stand_up`, and the head too, since the flag may be the one that
    says somebody holds it."""
    for base in (UPRIGHT, DOWN_ON_THE_FLOOR):
        made = await _what_roboglot_makes_of(member, _block(base, key, value))
        assert made["posture"] == "unknown", (base, made)
        assert f"safety.{key} is {json.dumps(value)}" in made["reason"], made["reason"]
        assert not made["twist_accepted"], (base, made)
        assert not made["walk_ok"] and not made["stand_up_ok"], (base, made)
        if member.body.looks:
            assert made["gaze_ok"] is False, (base, made)
        assert not made["moved"] and not made["enabled"], (base, made)
        assert not made["head_moved"], (base, made)


async def test_a_microduck_sends_the_skills_robotd_keeps_back_from_its_list() -> None:
    """robotd answers `robot.subscribe` with the skills a policy set gives it, and keeps
    `ground_pick` and `sit_toggle` back from that list, so a Microduck sends them unlisted and
    offers `grab`, `sit` and `stand` whatever the list says. Only a body that gates its skills on
    the list (`Body.skill_verbs`), as the stand-in does, refuses a skill it was not told of."""
    fake = FakeRobotd()
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        manifest = await MicroduckAdapter(t).connect()
        assert {"sit", "stand", "kick", "grab"} <= set(manifest.verb_names())
        for skill in ("ground_pick", "sit_toggle"):
            assert skill not in STOCK_SKILLS
            assert (await t.send_intent(Intent.do(skill))).accepted, skill
        sent = [r["params"]["skill"] for r in fake.requests if r["method"] == "robot.do"]
        assert sent == ["ground_pick", "sit_toggle"]
        await t.close()
    finally:
        await fake.stop()


@pytest.mark.parametrize("key", ["fallen", "picked_up", "limp"])
async def test_a_null_safety_flag_reads_as_the_key_being_absent(member: Member, key: str) -> None:
    """`fallen`, `picked_up` and `limp` count only as JSON booleans. A null `fallen` used to read
    as a fall detector saying all clear, and a null `picked_up` as a pick-up detector saying
    nobody holds the robot, so walks went out and `stand_up` asked legs nobody could vouch for to
    drive. Null now reads exactly as the key being absent, as not reported, on a robot on its
    feet and on one on the floor."""
    for base in (UPRIGHT, DOWN_ON_THE_FLOOR):
        given = await _what_roboglot_makes_of(member, _block(base, key, None))
        absent = await _what_roboglot_makes_of(member, _block(base, key, _ABSENT))
        # the reason and what `stand_up` said may say which of the two it read, and nothing else
        # may differ
        reason = given.pop("reason")
        absent.pop("reason")
        given.pop("stand_up_said")
        absent.pop("stand_up_said")
        assert key != "fallen" or "safety.fallen is null" in reason, reason
        assert given == absent, (base, given, absent)


async def test_a_null_fall_or_pick_up_flag_sends_nothing_its_absence_would_not(
    member: Member,
) -> None:
    """The two that move a robot nobody can vouch for, said outright. A frame with `fallen` in it
    used to count as a frame that said, so a null read as the fall detector saying all clear. With
    `fallen` null nothing reports falls, so no walk goes out and `stand_up` refuses, saying
    nothing is reporting. With `picked_up` null nothing reports whether somebody holds the robot,
    so `stand_up` refuses a robot on the floor rather than ask its legs to drive. `limp` null is
    not limp."""
    blind = await _what_roboglot_makes_of(member, _block(UPRIGHT, "fallen", None))
    assert blind["fall_detection"] is False and blind["posture"] == "unknown"
    assert "safety.fallen is null" in blind["reason"], blind["reason"]
    assert not blind["moved"] and not blind["enabled"]
    assert not blind["stand_up_ok"] and "nothing is reporting" in blind["stand_up_said"]
    unheld = await _what_roboglot_makes_of(member, _block(DOWN_ON_THE_FLOOR, "picked_up", None))
    assert unheld["pickup_detection"] is False and unheld["picked_up"] is None
    assert not unheld["enabled"]
    loose = await _what_roboglot_makes_of(member, _block(UPRIGHT, "limp", None))
    assert loose["posture"] == "standing" and loose["walk_ok"] and loose["walked"]


@pytest.mark.parametrize(
    ("safety", "policy"),
    [({"fallen": "x" * 5000, "picked_up": False}, "walk"), (None, "p" * 5000)],
    ids=["fallen", "policy"],
)
async def test_a_reason_quotes_no_more_than_a_short_piece_of_what_the_robot_sent(
    member: Member, robot: FakeRobotd, safety: dict[str, Any] | None, policy: str
) -> None:
    """`posture_reason` goes into every refusal that quotes it and into the log, and a peer
    decides how long a value is: a `policy` or a `safety.fallen` of a megabyte was quoted whole."""
    robot.policy = policy
    robot.safety_block = safety
    adapter = await member.connected(robot)
    state = await adapter.get_state()
    reason = state.extras["posture_reason"]
    assert state.posture == "unknown" and len(reason) < 200, reason
    assert reason.count("x") + reason.count("p") < 100, reason
    await adapter.disconnect()


@pytest.mark.parametrize(
    ("answer", "percent"),
    [
        ({"healthy": True, "battery": 80}, None),
        ({"healthy": True, "battery": "80%"}, None),
        ({"healthy": True, "battery": [80]}, None),
        ({"healthy": True, "battery": {"percent": "80%"}}, None),
        ({"healthy": True, "battery": {"percent": None}}, None),
        ([80], None),
        ({"healthy": True, "battery": {"percent": 55}}, 55.0),
    ],
    ids=["number", "string", "list", "string-percent", "null-percent", "answer-a-list", "object"],
)
async def test_a_battery_that_is_not_an_object_reads_as_no_battery(
    member: Member, robot: FakeRobotd, answer: object, percent: float | None
) -> None:
    """`robot.health`'s `battery` is an object whose `percent` is a number. Anything else is no
    battery, and every state read goes on: a `battery` of `80` used to raise out of each one, and
    the executor reads the robot before every verb, so no verb could run on one that answered so."""
    robot.answers["robot.health"] = answer
    adapter = await member.connected(robot)
    state = await adapter.get_state()
    assert state.battery_percent == percent
    health = await adapter.health()
    assert health.ok and health.battery_percent == percent
    assert (await _executor(adapter).run_verb("walk", {"vx": 0.1, "duration_s": 0.3})).ok
    assert "robot.move" in robot.methods()
    await adapter.disconnect()


class _Verb:
    """A verb's own task, which makes the calls a test hands it, one at a time, in order.

    The executor runs every verb as a task of its own, and the transport keeps a walk and its
    hold by the task that sent the twists, until that task ends. A test that sent its twists
    from its own task would be one verb from first to last, so it sends them through one of
    these, and ends it where the verb would end."""

    def __init__(self, t: JsonRpcUnixTransport) -> None:
        self.t = t
        self._calls: asyncio.Queue[Any] = asyncio.Queue()
        self.task = asyncio.create_task(self._run(), name="a verb")

    async def _run(self) -> None:
        while (call := await self._calls.get()) is not None:
            make, answer = call
            try:
                answer.set_result(await make())
            except Exception as e:
                answer.set_exception(e)

    async def _do(self, make: Callable[[], Any]) -> Any:
        answer = asyncio.get_running_loop().create_future()
        await self._calls.put((make, answer))
        return await answer

    async def send(self, intent: Intent) -> Any:
        return await self._do(lambda: self.t.send_intent(intent))

    async def stop(self) -> None:
        await self._do(self.t.stop)

    async def end(self) -> None:
        await self._calls.put(None)
        await self.task


async def test_a_move_held_back_holds_every_move_until_its_verb_ends(
    member: Member, robot: FakeRobotd
) -> None:
    """The robot reading standing again is not enough: the verb that was walking when it stopped
    standing is still sending, and what it sends is the walk it was doing before. While it is
    held back the state reads `unknown` and says why, where `report_state` said `standing` of a
    robot whose walk Roboglot was holding back, with nothing saying so.

    Nor is the verb's own stop. It used to lift the hold, which was right for a verb whose stop
    is its last act, and wrong for `search_scan`, which stops after every turn and turns again:
    a scan held back for a robot picked up between two turns sent the next turn once the robot
    was put down. The hold lasts until the verb ends, through its own stops and through a stop
    sent as an intent, and the next verb, a task of its own, starts without it, on either body
    and in that body's words."""
    holding = {
        "microduck": "somebody is holding the duck",
        "standin": "somebody is holding the stand-in",
    }[member.body.name]
    t = JsonRpcUnixTransport(robot.address, body=member.body)
    await t.connect()
    walk = _Verb(t)
    assert (await walk.send(Intent.move(0.1, 0.0, 0.0))).accepted

    robot.picked_up, robot.policy = True, "held"
    await _until(t, lambda s: s["safety"].get("picked_up") is True)
    ack = await walk.send(Intent.move(0.1, 0.0, 0.0))
    assert not ack.accepted and holding in (ack.reason or "")

    robot.picked_up, robot.policy = False, "walk"
    await _until(t, lambda s: s["safety"].get("picked_up") is False and s["policy"] == "walk")
    state = await t.get_state()
    assert state.posture == "unknown" and "holding" in state.extras["move_hold"]
    assert state.extras["posture_reason"].startswith(HELD_FOR_A_VERB)
    assert "holding" in t.safety["move_hold"], "doctor reads the hold here"
    ack = await walk.send(Intent.move(0.1, 0.0, 0.0))
    assert not ack.accepted and "until the verb that was moving it ends" in (ack.reason or "")

    await walk.stop()  # the verb's own stop, as `search_scan` sends between two turns
    ack = await walk.send(Intent.move(0.1, 0.0, 0.0))
    assert not ack.accepted and "holding" in (ack.reason or ""), "its own stop lifted the hold"
    assert (await t.get_state()).posture == "unknown"
    await _landed(t)
    assert _move_calls(robot) == 1, "only the move from before the robot was picked up went out"

    await walk.end()
    state = await t.get_state()
    assert state.posture == "standing" and state.extras["move_hold"] is None
    nxt = _Verb(t)  # the next verb starts without the hold
    assert (await nxt.send(Intent.move(0.1, 0.0, 0.0))).accepted
    await _landed(t)
    assert _move_calls(robot) == 2

    # the stop a caller sends as an intent is the same robot.stop, and lifts the hold no more
    robot.policy = "homing"
    await _until(t, lambda s: s["policy"] == "homing")
    assert not (await nxt.send(Intent.move(0.1, 0.0, 0.0))).accepted
    robot.policy = "walk"
    await _until(t, lambda s: s["policy"] == "walk")
    assert (await nxt.send(Intent.stop())).accepted
    assert not (await nxt.send(Intent.move(0.1, 0.0, 0.0))).accepted
    await nxt.end()
    last = _Verb(t)
    assert (await last.send(Intent.move(0.1, 0.0, 0.0))).accepted
    await _landed(t)
    assert _move_calls(robot) == 3
    await last.end()
    await t.close()


class _BallAhead:
    """A detector that always sees the ball dead ahead, `distance_m` away."""

    name = "ball_ahead"

    def __init__(self, distance_m: float) -> None:
        self.distance_m = distance_m

    def detect(self, image: Image.Image) -> list[Detection]:
        return [
            Detection(
                label="ball",
                cx=0.5,
                cy=0.5,
                area=0.01,
                bearing_deg=0.0,
                est_distance_m=self.distance_m,
            )
        ]


def _seeing(fake: FakeRobotd) -> JsonRpcUnixTransport:
    """A transport to `fake` whose camera hands out one blank picture, for the verbs that steer
    on a frame; the detector a test hands the executor decides what is in it."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}", camera_url="http://example/x.jpg")
    picture = Image.new("RGB", (8, 8))

    async def fetch() -> Image.Image:
        return picture

    t._fetch_frame = fetch  # type: ignore[method-assign]
    return t


class _NothingThere:
    """A detector that sees nothing, so `search_scan` turns on to its last step."""

    name = "nothing_there"

    def detect(self, image: Image.Image) -> list[Detection]:
        return []


async def _ended(task: asyncio.Task[Any], what: str) -> Any:
    """`task`'s result once it has ended, which a test waits for rather than sleeps for."""
    await until_async(task.done, 30.0, what=f"{what} did not happen")
    return task.result()


async def _cancelled(*tasks: asyncio.Task[Any] | None) -> None:
    for task in tasks:
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


async def test_a_duck_picked_up_during_go_to_does_not_walk_off_when_it_is_put_down(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """`go_to`'s precondition was read when it started, and it sent its next twist ten times a
    second whatever became of the last. A duck picked up halfway through would have had a fresh
    twist waiting for it the whole time, and walked off on it the moment it was put down, since
    robotd's policy drives whatever twist is freshest. The first `robot.move` after the pick-up
    is held back, and `go_to` ends there, stopped, saying why, where it used to steer on without
    a twist until its timeout and then say only that it had timed out."""
    t = _seeing(robotd)
    await t.connect()
    assert t.camera_working
    ex = Executor(registry, t, contract=MOVERS.frontmatter, detector=_BallAhead(distance_m=1.0))
    going = asyncio.create_task(ex.run_verb("go_to", {"target": "ball", "timeout_s": 30}))
    try:
        # after its look go_to waits for robotd to let go of any glance (`head_fade_s`), and the
        # gaze hold may send robot.head meanwhile, so it is steering once three moves are out
        await until_async(lambda: _moves(robotd) >= 3, 10.0, what="go_to steering did not happen")

        asked = len(robotd.requests)
        robotd.picked_up, robotd.policy = True, "held"  # somebody picks the duck up
        await _until(t, lambda s: s["safety"].get("picked_up") is True)
        await _landed(t)
        held_at = _moves(robotd)
        result = await _ended(going, "go_to ending at the twist held back")
    finally:
        await _cancelled(going)
    said = "go_to: a twist was refused, so the body stopped: the duck stopped standing (somebody"
    assert not result.ok and result.summary.startswith(said), result.summary
    assert "holding the duck" in result.data["move_refused"]
    # The stop go_to sent as it ended, wherever it fell among the requests after the pick-up:
    # its refused twist can land between the frame that showed the pick-up and `_landed`'s own
    # request, which a clock as fine as Linux's lets happen and Windows' coarse one hid.
    sent = [r["method"] for r in robotd.requests[asked:]]
    assert up.ROBOT_STOP.name in sent, sent

    robotd.picked_up, robotd.policy = False, "walk"  # and puts it down on its feet
    await _until(t, lambda s: s["safety"].get("picked_up") is False and s["policy"] == "walk")
    await _landed(t)
    assert _moves(robotd) == held_at, "a robot.move went out after the duck was picked up"
    assert (await t.get_state()).extras["move_hold"] is None, "the hold ended with go_to"

    walked = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.3})  # a new verb walks again
    await _landed(t)
    assert walked.ok and _moves(robotd) > held_at
    await t.close()


@pytest.mark.parametrize("other", ["stop", "walk"])
async def test_a_stop_from_another_call_does_not_set_a_held_go_to_walking(
    registry: VerbRegistry, robotd: FakeRobotd, other: str
) -> None:
    """The hold was one flag that any stop cleared. Over MCP every call is a task of its own, so
    a `go_to` held back for a duck somebody had picked up was set walking again, onto the duck
    once it was put down, by the pilot's `stop` from another call, or by the stop a second walk
    sent on its way out once the same hold had refused it. The hold belongs to the verbs that
    were walking, and only each one's own stop lets it go.

    `go_to` waits here on a frame that does not come, past its last re-send, so the pick-up is
    seen in the state rather than through a twist it sends: a verb that sends nothing while the
    duck is in somebody's hands is held back all the same.

    The pilot's `stop` from another call now ends the `go_to` beside it at its next twist
    (ADR-0067), so it never walks again rather than having that twist refused by the hold. The
    stop a second walk sends on its way out is no `stop` verb, and the hold still refuses."""
    t = _seeing(robotd)
    await t.connect()
    seeing = asyncio.Event()
    seeing.set()
    see = t.get_frame

    async def gated() -> Image.Image | None:
        await seeing.wait()
        return await see()

    t.get_frame = gated  # type: ignore[method-assign]
    ex = Executor(registry, t, contract=MOVERS.frontmatter, detector=_BallAhead(distance_m=1.0))
    going = asyncio.create_task(ex.run_verb("go_to", {"target": "ball", "timeout_s": 30}))
    walking: asyncio.Task[Any] | None = None
    try:
        await until_async(lambda: _moves(robotd) >= 3, 10.0, what="go_to steering did not happen")
        if other == "walk":  # a second call, walking beside go_to
            walking = asyncio.create_task(ex.run_verb("walk", {"vx": 0.1, "duration_s": 10.0}))
        mark = len(robotd.notifications)
        seeing.clear()
        # go_to re-sends its twist for one deadman window while it waits, then zeroes it once
        zero = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        await until_async(
            lambda: any(n["params"] == zero for n in robotd.notifications[mark:]),
            30.0,
            what="go_to's last re-send, a zero twist did not happen",
        )

        asked = len(robotd.requests)
        robotd.picked_up, robotd.policy = True, "held"  # somebody picks the duck up
        await _until(t, lambda s: s["safety"].get("picked_up") is True)
        await _landed(t)
        held_at = _moves(robotd)
        if other == "stop":
            assert (await ex.run_verb("stop")).ok
        else:
            assert walking is not None
            walked = await _ended(walking, "the walk ending at the twist held back")
            assert not walked.ok and "holding the duck" in walked.summary, walked.summary
        # wherever it fell: the walk's refused twist, and the stop after it, can come before
        # `_landed`'s own request on a clock as fine as Linux's
        sent = [r["method"] for r in robotd.requests[asked:]]
        assert up.ROBOT_STOP.name in sent, f"another call's stop went out: {sent}"

        robotd.picked_up, robotd.policy = False, "walk"  # and puts it down on its feet
        await _until(t, lambda s: s["safety"].get("picked_up") is False and s["policy"] == "walk")
        state = await t.get_state()
        assert not going.done() and state.posture == "unknown", state.extras["posture_reason"]
        assert "holding the duck" in state.extras["move_hold"]
        # a third call is refused before it sends anything, and stand_up asks the policy nothing
        refused = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.3})
        assert not refused.ok and "still running" in refused.summary, refused.summary
        refused = await ex.run_verb("stand_up", {})
        assert not refused.ok and "still running" in refused.summary, refused.summary

        seeing.set()  # the frame go_to was waiting on comes
        result = await _ended(going, "go_to ending at the twist held back")
    finally:
        await _cancelled(going, walking)
    if other == "stop":
        said = "go_to: a stop was sent while it ran, so the body stopped"
        assert result.data.get("ended_by") == STOP_ENDED, result.data
    else:
        said = (
            "go_to: a twist was refused, so the body stopped: the duck stopped standing (somebody"
        )
    assert not result.ok and result.summary.startswith(said), result.summary
    await _landed(t)
    assert _moves(robotd) == held_at, "a robot.move went out after the duck was picked up"
    assert "robot.enable" not in [r["method"] for r in robotd.requests]
    state = await t.get_state()
    assert state.posture == "standing" and state.extras["move_hold"] is None
    await t.close()


async def test_a_duck_picked_up_while_a_scan_looks_between_turns_ends_the_scan(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """`search_scan` stops the duck after every turn and looks, and the turn's stop took the
    scan off the verbs walking, so a duck picked up while the scan looked was not held for it:
    the frame that showed the pick-up held back nothing, and a duck put back down before the
    look ended turned on with the scan's next turn. A verb that has walked is one of them until
    it ends now, so the pick-up holds the scan, and its next turn is refused."""
    t = _seeing(robotd)
    await t.connect()
    t.head_fade_s = 0.0
    looking = asyncio.Event()
    looking.set()
    see = t.get_frame
    looks = 0

    async def gated() -> Image.Image | None:
        nonlocal looks
        looks += 1
        if looks == 2:  # the look after the first turn waits until the test lets it go
            looking.clear()
            await looking.wait()
        return await see()

    t.get_frame = gated  # type: ignore[method-assign]
    ex = Executor(registry, t, contract=MOVERS.frontmatter, detector=_NothingThere())
    params = {"target": "ball", "step_deg": 45, "max_steps": 4}
    scanning = asyncio.create_task(ex.run_verb("search_scan", params))
    try:
        await until_async(
            lambda: not looking.is_set(), 30.0, what="the look after the first turn did not happen"
        )
        turned = _moves(robotd)
        robotd.picked_up, robotd.policy = True, "held"  # somebody picks the duck up
        await _until(t, lambda s: s["safety"].get("picked_up") is True)
        robotd.picked_up, robotd.policy = False, "walk"  # and puts it down before the look ends
        await _until(t, lambda s: s["safety"].get("picked_up") is False and s["policy"] == "walk")
        looking.set()
        result = await _ended(scanning, "the scan ending at its next turn")
    finally:
        await _cancelled(scanning)
    said = "search_scan: a twist was refused, so the scan stopped after 1 of 4 turns (45°): "
    assert not result.ok and result.summary.startswith(said), result.summary
    assert "the duck stopped standing (somebody" in result.summary, result.summary
    await _landed(t)
    assert _moves(robotd) == turned, "a turn went out after the duck was picked up"
    await t.close()


# ── a robotd Roboglot has not read ─────────────────────────────────────────────────────────


def _drop_by_switch(fake: FakeRobotd) -> None:
    fake.drop_moves = True


def _drop_by_renaming(fake: FakeRobotd) -> None:
    # a robotd whose MoveParams call the turn rate `wz`, as a newer one might: Roboglot's `vyaw`
    # is then a member it does not know, which it refuses by name, to nobody, as a notification
    fake.params["robot.move"] = (frozenset({"vx", "vy", "wz"}), frozenset())


@pytest.mark.parametrize("drop", [_drop_by_switch, _drop_by_renaming], ids=["dropped", "renamed"])
async def test_a_move_robotd_did_not_take_holds_every_move_until_its_verb_ends(
    robotd: FakeRobotd, drop: Callable[[FakeRobotd], None]
) -> None:
    """robotd answers no notification, so a `robot.move` it could not parse used to be a walk
    Roboglot reported and the duck never took, and serving a robotd Roboglot has not read is what
    makes one likely. Its own state says what it was last asked for (`up.MOVE_ECHO`): a twist
    that state has not shown, once robotd has answered a call Roboglot made after it and a few
    frames have come since, holds every `robot.move` back, the way a duck that stops standing
    does, until the verb that sent it ends, its own stops along the way included. The state
    says so before the next twist is tried."""
    drop(robotd)
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    walk = _Verb(t)
    assert (await walk.send(Intent.move(0.1, 0.0, 0.0))).accepted  # nothing to judge yet
    await until_async(
        lambda: t.safety["move_hold"] is not None, 30.0, what="the echo's verdict did not happen"
    )
    asked = [r["method"] for r in robotd.requests]
    assert up.ROBOT_HEALTH.name in asked, "robotd was asked whether it had read the twist"
    ack = await walk.send(Intent.move(0.1, 0.0, 0.0))
    reason = ack.reason or ""
    assert not ack.accepted and reason.startswith("robotd has not taken robot.move"), reason
    assert "has since answered a call Roboglot made after it" in reason
    assert "still says it was asked for [0, 0, 0]" in reason
    # both things that look like this from here: a robotd that could not parse the twist, and
    # another client, a gamepad's padd among them, sending one after it (`up.PAD_DRIVES`)
    assert "could not parse" in reason and "another client" in reason
    if drop is _drop_by_renaming:  # refused by name, to nobody, as a notification is
        refused = [why for method, why in robotd.rejected if method == up.ROBOT_MOVE.name]
        assert refused and refused[0].startswith("unknown field `vyaw`"), robotd.rejected
    echo = (await t.get_state()).extras["move_echo"]
    assert echo["taken"] is False and echo["twist"] == [0.1, 0.0, 0.0]
    assert echo["requested"] == [0.0, 0.0, 0.0]
    assert echo["after_s"] >= move_echo_after_s(t.state_hz)
    await _landed(t)
    assert _moves(robotd) == 1, "a robot.move went out after the robot's state had not shown one"

    # robotd taking twists again does not lift the hold, nor does the verb's own stop: the verb
    # that ran into it has to end
    robotd.drop_moves, robotd.params = False, dict(PARAMS)
    ack = await walk.send(Intent.move(0.1, 0.0, 0.0))
    reason = ack.reason or ""
    assert not ack.accepted and reason.startswith("robotd has not taken robot.move"), reason
    assert "until the verb that was moving it ends" in reason
    await walk.stop()
    assert not (await walk.send(Intent.move(0.2, 0.0, 0.0))).accepted
    await walk.end()
    nxt = _Verb(t)
    assert (await nxt.send(Intent.move(0.2, 0.0, 0.0))).accepted
    await _until(t, lambda s: s["move"]["requested"] == [0.2, 0.0, 0.0])
    assert t.move_echo is not None and t.move_echo["taken"] is True
    assert t.move_echo["twist"] == [0.2, 0.0, 0.0]
    await nxt.end()
    await t.close()


async def test_a_frame_read_late_is_not_taken_for_robotds_answer(robotd: FakeRobotd) -> None:
    """A frame robotd built before a twist reached it can be read well after the twist went
    out: when Roboglot's own process stalls with the frame still in its socket, and every frame
    robotd sends while a link holds Roboglot's own lines back. Counted from the send, either read
    as robotd not taking the twist, and held back a walk it took. The echo counts only frames
    read after robotd has answered a call Roboglot made after the twist, `MOVE_ECHO_FRAMES` of
    them, so a stall delays the verdict rather than inventing one.

    The stream is stopped and the frames handed to the transport one at a time, all of them
    built before the twist, so nothing about this machine's timing decides the outcome. The
    timeout is long, so that robotd not answering at all, a verdict of its own, cannot come
    first."""
    robotd.drop_moves = True  # the state never shows the twist, so every frame here is stale
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", request_timeout_s=60.0)
    await t.connect()
    assert robotd._stream is not None
    robotd._stream.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await robotd._stream
    robotd._stream = None
    await _landed(t)  # every frame the stream wrote has been read; from here, only these
    stale = robotd.frame()["params"]
    robotd.link.clear()  # robotd reads nothing more for now, the question Roboglot asks included
    t._took_state(stale)  # so the duck reads standing however long the lines above took
    assert (await t.send_intent(Intent.move(0.1, 0.0, 0.0))).accepted
    sent = t._unshown[0]
    sent.at -= 10 * move_echo_after_s(t.state_hz)  # long enough ago that time has closed it
    for _ in range(3 * MOVE_ECHO_FRAMES):
        t._took_state(stale)  # read now, built before the twist could show in it
        assert (await t.send_intent(Intent.move(0.1, 0.0, 0.0))).accepted
    assert sent.heard is None, "nothing robotd answered says it has read the twist"
    robotd.link.set()  # robotd reads everything it was sent, answers, and takes no twist
    await until_async(lambda: sent.heard is not None, 30.0, what="robotd's answer did not happen")
    for _ in range(MOVE_ECHO_FRAMES - 1):
        t._took_state(stale)
        assert (await t.send_intent(Intent.move(0.1, 0.0, 0.0))).accepted
    t._took_state(stale)
    ack = await t.send_intent(Intent.move(0.1, 0.0, 0.0))
    assert not ack.accepted and (ack.reason or "").startswith("robotd has not taken robot.move")
    await t.close()


async def test_a_walk_a_link_held_back_for_a_while_is_taken_and_never_held(
    robotd: FakeRobotd,
) -> None:
    """A link that holds Roboglot's lines back for longer than the echo window, as one lost
    segment on an ssh tunnel does until it is sent again, used to stop a walk robotd took.
    Frames kept coming, each showing the twist from before the stall, so every twist sent into
    it read as refused after three of them, and a `go_to` stopped dead on a healthy robot,
    which then took each twist in the order sent once the stall cleared. robotd's answers are
    held back with the twists, and the echo counts from them now, so the walk goes on.

    Each twist differs from the last, as `go_to`'s do while the ball drifts across the
    picture, so no frame from before the stall can show one by value. The timeout is long, so
    that the question Roboglot asks during the stall is still waiting for its answer when the
    stall ends, rather than counted as one robotd did not answer."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", request_timeout_s=60.0)
    await t.connect()
    turn = 0.0

    async def tick() -> None:
        nonlocal turn
        turn += 0.001
        ack = await t.send_intent(Intent.move(0.1, 0.0, turn))
        assert ack.accepted, ack.reason
        await asyncio.sleep(MOVE_RESEND_S)

    await tick()
    await _until(t, lambda s: s["move"]["requested"][2] > 0)  # robotd shows the walk
    robotd.link.clear()
    frames, since, window = t._frames_read, time.monotonic(), move_echo_after_s(t.state_hz)
    # three windows' worth of frames and of time, none showing a twist sent into the stall
    while t._frames_read - frames < 3 * MOVE_ECHO_FRAMES or time.monotonic() - since < 3 * window:
        await tick()
    newest = turn
    robotd.link.set()  # robotd reads them all, takes each in the order sent, and shows the last
    await _until(t, lambda s: s["move"]["requested"][2] >= newest)
    for _ in range(2 * MOVE_ECHO_FRAMES):  # and the walk goes on
        await tick()
    assert t.safety["move_hold"] is None
    assert t.move_echo is not None and t.move_echo["taken"] is True
    await t.stop()
    await t.close()


async def test_a_walk_asks_robotd_once_as_it_starts(robotd: FakeRobotd) -> None:
    """Asked only once a twist had gone the window unshown, robotd's answer came a round trip
    and three frames later still, and a walk as short as one of `search_scan`'s turns ended on
    its own stop first, which writes off every twist before it, so a turn robotd never took was
    counted as turned. Each walk asks once, as it starts, and no more while robotd shows it."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    before = len(robotd.requests)

    def asked() -> list[dict[str, Any]]:
        return [r for r in robotd.requests[before:] if r["method"] == up.ROBOT_HEALTH.name]

    for _ in range(MOVE_ECHO_FRAMES + 1):  # sent at once, so no window closes on any of them
        assert (await t.send_intent(Intent.move(0.1, 0.0, 0.0))).accepted
    await until_async(
        lambda: bool(asked()), 30.0, what="robotd being asked as the walk started did not happen"
    )
    await t.stop()
    assert len(asked()) == 1, "asked once a walk, not once a twist"
    await t.close()


async def test_a_robotd_that_does_not_answer_cannot_be_said_to_take_a_walk(
    robotd: FakeRobotd,
) -> None:
    """A link that holds the question Roboglot asks for longer than a call may wait is the link
    the heartbeat gives up on too. robotd cannot be shown to have read the twists, so they are
    held back as twists it has not taken, and the refusal says the question went unanswered."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    t.request_timeout_s = move_echo_after_s(t.state_hz)  # short, and set past the handshake
    robotd.link.clear()
    assert (await t.send_intent(Intent.move(0.1, 0.0, 0.0))).accepted
    await until_async(
        lambda: t.safety["move_hold"] is not None, 30.0, what="the echo's verdict did not happen"
    )
    ack = await t.send_intent(Intent.move(0.1, 0.0, 0.0))
    reason = ack.reason or ""
    assert not ack.accepted and reason.startswith("robotd has not taken robot.move"), reason
    assert f"did not answer the {up.ROBOT_HEALTH.name}" in reason and "no answer within" in reason
    robotd.link.set()
    await t.close()


async def test_a_walk_the_robot_does_not_take_stops_and_says_so(
    member: Member, robot: FakeRobotd
) -> None:
    """`robot.move` is a notification, so a robot that cannot parse one says nothing back, and
    the walk used to say `walked` for every twist it had sent, taken or not. Its state goes on
    showing the old twist, so after three frames the slice after the echo's verdict fails the
    walk, the verb stops the robot as it does on any refusal, and the pilot is told what the
    robot's state said instead, in the words of the body that said it."""
    robot.drop_moves = True
    adapter = await member.connected(robot)
    t = _transport(adapter)
    duration = 10 * move_echo_after_s(t.state_hz)
    result = await _executor(adapter).run_verb("walk", {"vx": 0.1, "duration_s": duration})
    said = {
        "microduck": "robotd has not taken robot.move",
        "standin": "the stand-in's shim has not taken robot.move",
    }[member.body.name]
    assert not result.ok and said in result.summary, result.summary
    assert t.move_echo is not None and t.move_echo["taken"] is False
    assert t.move_echo["requested"] == [0.0, 0.0, 0.0]
    assert robot.requests[-1]["method"] == up.ROBOT_STOP.name
    await _landed(t)
    sent = _move_calls(robot)
    assert sent < 10, f"the walk went on through {sent} twists"
    await adapter.disconnect()


@pytest.mark.parametrize(
    ("other", "release"),
    [
        ("emotion", "0.18.8"),
        ("emotion", "0.19.0"),
        ("stick", "0.18.8"),
        ("zero", "0.18.7"),
        ("zero", None),
    ],
    ids=["an-emotion", "a-newer-one", "a-pad-stick", "an-older-one", "no-release-named"],
)
async def test_a_walk_an_emotion_stops_names_the_emotion_as_a_cause(
    registry: VerbRegistry, robotd: FakeRobotd, other: str, release: str | None
) -> None:
    """While an emotion plays robotd reports a zero twist in place of the one it was asked for,
    and nothing in its state says one is playing (`up.MOVE_ECHO`), so a walk under way when
    somebody presses a stock pad's Y or a bumper stops as one robotd did not take, which is
    right: the duck is not doing what Roboglot asked. The words named a twist robotd could not
    parse and another client's alone, which sent the pilot and the robot's owner looking for a
    bug or a second program when the pad was the thing to look at. They name an emotion too
    now, when the state said a zero twist, and not when it showed another client's moving one,
    which no emotion leaves. Nor on a robotd from before daemon-v0.18.8, the first release that
    plays one, though two of the releases before it report API 50 as it does, nor on one whose
    hello names no release: there an emotion, a pad button that starts one and a log line that
    says so would each send whoever read the words looking for something that is not there."""
    robotd.daemon_version = release
    if other == "emotion":
        robotd.emotion = "yes"  # the left bumper of a pad nobody has configured
    elif other == "stick":
        robotd.drop_moves, robotd.twist = True, [0.2, 0.0, 0.0]  # a stick held forward
    else:
        robotd.drop_moves = True  # the state goes on saying zero, as an emotion's would
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    duration = 10 * move_echo_after_s(t.state_hz)
    result = await Executor(registry, t, contract=GLOT.frontmatter).run_verb(
        "walk", {"vx": 0.1, "duration_s": duration}
    )
    said = result.summary
    assert not result.ok and "robotd has not taken robot.move" in said, said
    if other == "stick":
        assert "still says it was asked for [0.2, 0, 0]" in said, said
        assert "emotion" not in said, said
    elif other == "zero":
        assert "still says it was asked for [0, 0, 0]" in said, said
        assert "emotion" not in said, said
    else:
        assert _moves(robotd) and not robotd.rejected, "robotd took every twist it was sent"
        assert "still says it was asked for [0, 0, 0]" in said, said
        # the cause Roboglot cannot see, and where the pilot and the owner can
        assert "or an emotion was playing" in said, said
        assert "a stock pad's Y and bumpers" in said and "'emotion started'" in said, said
    assert "could not parse" in said and "another client" in said, said
    await t.close()


@pytest.mark.parametrize(
    ("named", "key", "plays"),
    [
        ("0.18.8", (0, 18, 8, 1), True),
        ("0.18.10", (0, 18, 10, 1), True),
        ("1.0.0+abc123", (1, 0, 0, 1), True),
        ("0.18.7", (0, 18, 7, 1), False),
        ("0.18.8-rc.1", (0, 18, 8, 0), False),
        ("0.18", None, False),
        ("v0.18.8", None, False),
        ("0.18.8-", None, False),
        (None, None, False),
        (18, None, False),
    ],
)
def test_a_daemon_version_is_read_as_the_release_it_names(
    named: object, key: object, plays: bool
) -> None:
    """robotd names its crate's version in `hello`, and whether it can play an emotion is read
    off it, so a pre-release of daemon-v0.18.8 comes before daemon-v0.18.8, `0.18.10` after
    `0.18.9`, and anything that is not three numbers names no release and plays none."""
    assert release_key(named) == key
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1")
    t.answered = {"daemon_version": named}
    assert t._plays_emotions() is plays


@pytest.mark.parametrize("verb", ["go_to", "search_scan"])
async def test_a_verb_that_steers_stops_on_a_robotd_that_does_not_take_its_twists(
    registry: VerbRegistry, robotd: FakeRobotd, verb: str
) -> None:
    """`go_to` and `search_scan` threw away what the transport said of a twist robotd had not
    taken. `go_to` ran out its timeout and said it had timed out, and `search_scan` reported a
    full sweep of a duck that never turned, the ball not in it, which a pilot reads as the room
    being empty. Each stops at the first twist held back now and says what robotd showed
    instead, which is what the hardware checklist tells the operator a walk ends with once a
    pad's stops or its stick have the twist robotd shows. The turns are a quarter turn each,
    longer than the echo takes to judge."""
    robotd.drop_moves = True
    t = _seeing(robotd)
    await t.connect()
    detector: Any = _BallAhead(distance_m=1.0) if verb == "go_to" else _NothingThere()
    params: dict[str, Any] = (
        {"target": "ball", "timeout_s": 30}
        if verb == "go_to"
        else {"target": "ball", "step_deg": 90, "max_steps": 4}
    )
    ex = Executor(registry, t, contract=MOVERS.frontmatter, detector=detector)
    result = await ex.run_verb(verb, params)
    assert not result.ok and result.summary.startswith(f"{verb}: a twist was refused, so ")
    assert "robotd has not taken robot.move" in result.summary, result.summary
    if verb == "search_scan":
        assert "the scan stopped after 0 of 4 turns (0°)" in result.summary, result.summary
        assert result.data["steps"] == 0
    assert robotd.requests[-1]["method"] == up.ROBOT_STOP.name
    await t.close()


#: One-way delays for the slow-link tests, in robotd's frame periods at the rate Roboglot
#: subscribes at. The echo's verdict on a walk comes a round trip and `MOVE_ECHO_FRAMES` frame
#: periods after its first twist, so over the first a verdict can land inside one of
#: `search_scan`'s turns through an alpha's lens, and over the others only after the turn's last
#: twist, where the turn's own stop used to undo it: the scan then turned through every step of
#: a robotd that took none of them and said the target was not there.
SLOW_LINKS = (1.0, 2.5, 4.0)


def _through(address: str) -> JsonRpcUnixTransport:
    """A transport to `address` on mediad's own `/frame`, whose camera hands out one picture as tall
    as an alpha's upright 720p, so that Roboglot takes the lens it assumes for an alpha from it as
    a run does (`up.ALPHA_UPRIGHT_FOV`), at the rate any other camera is asked at, which keeps
    the looks between turns as short as a test wants them."""
    t = JsonRpcUnixTransport(address, camera_url="http://127.0.0.1:1/frame", camera_fps=CAMERA_FPS)
    picture = Image.new("RGB", (9, 16))

    async def fetch() -> Image.Image:
        return picture

    t._fetch_frame = fetch  # type: ignore[method-assign]
    return t


class _NothingThrough:
    """A detector that sees nothing through a lens `fov_deg` wide, so `search_scan` takes its
    step from the lens and turns on to its last step."""

    name = "nothing_through"

    def __init__(self, fov_deg: float) -> None:
        self.fov_deg = fov_deg

    def detect(self, image: Image.Image) -> list[Detection]:
        return []


class _Closing:
    """A detector that sees the ball dead ahead, nearer by `step_m` at every look, so that `go_to`
    reaches it after a few: a robotd that takes its twists lets it get there."""

    name = "closing"

    def __init__(self, start_m: float, step_m: float) -> None:
        self.distance_m = start_m + step_m
        self.step_m = step_m

    def detect(self, image: Image.Image) -> list[Detection]:
        self.distance_m -= self.step_m
        return [
            Detection(
                label="ball",
                cx=0.5,
                cy=0.5,
                area=0.01,
                bearing_deg=0.0,
                est_distance_m=self.distance_m,
            )
        ]


async def _over_a_slow_link(
    registry: VerbRegistry,
    fake: FakeRobotd,
    periods: float,
    verb: str,
    params: dict[str, Any],
    detector: Callable[[JsonRpcUnixTransport], Any],
) -> Any:
    """Run `verb` against `fake` through a link `periods` frame periods slow each way, connected
    over a quick one first, since the handshake is not what these tests are about, and return
    its result. The head's fade wait is left out for the same reason. The verb is handed the
    adapter, as a run hands it over, and not the transport inside it: `search_scan` reads which
    turns robotd took off the object it is handed, and the adapter used to hide it.

    Only on a clock that skips ahead (`in_no_time`). These ran in the wall's seconds, over two
    sockets, and on a busy runner a stop's answer, four periods there and four back, came after the
    two seconds the transport waits for one: the scan ended on the stop, and the test failed on a
    link that was slower than its own."""
    await fake.start()
    t = _through(fake.address)
    try:
        await t.connect()
        assert t.camera_working and t.camera_fov_deg is not None
        t.head_fade_s = 0.0
        fake.delay = periods / STATE_HZ
        ex = Executor(
            registry, MicroduckAdapter(t), contract=MOVERS.frontmatter, detector=detector(t)
        )
        return await ex.run_verb(verb, params)
    finally:
        await t.close()
        await fake.stop()


def _turn_ticks(step_deg: float) -> int:
    """How many twists one of `search_scan`'s turns of `step_deg` sends (`_turn`)."""
    return max(1, round(math.radians(step_deg) / TURN_RATE / TICK_S))


@pytest.mark.parametrize("periods", SLOW_LINKS)
@in_no_time
async def test_a_scan_over_a_slow_link_stops_when_robotd_takes_no_turn(
    registry: VerbRegistry, periods: float
) -> None:
    """On a robotd that takes no `robot.move`, `search_scan` over a slow link turned through every
    step and said the target was not there, or stopped part way and said it had turned as far as
    it had sent. The echo's verdict on a turn came after the turn's last twist, and the stop that
    ended the turn let go of the hold and wrote off the twists the verdict was about. The hold
    lasts until the scan ends now, a turn's twists are judged on every frame robotd sent before
    it read the stop, and the scan counts only the turns robotd's state showed it took: it stops
    at the first turn after the verdict, saying robotd has not taken robot.move and that robotd
    confirmed none of the turns Roboglot sent."""
    fake = FakeRobotd(drop_moves=True)
    result = await _over_a_slow_link(
        registry,
        fake,
        periods,
        "search_scan",
        {"target": "ball"},
        lambda t: _NothingThrough(t.camera_fov_deg or 0.0),
    )
    summary = result.summary
    assert not result.ok and "not found" not in summary, summary
    assert summary.startswith("search_scan: a twist was refused, so the scan stopped"), summary
    assert "robotd has not taken robot.move" in summary, summary
    assert result.data["steps"] == 0, "the scan claimed turns robotd never took"
    claimed = re.search(
        r"after 0 of|confirmed none of the \d+ turns sent to it|did not confirm the turn sent",
        summary,
    )
    assert claimed, summary
    step, _ = scan_steps(SearchScanParams(target="ball"), _alpha_lens())
    assert _moves(fake) <= _turn_ticks(step), "a turn went out after the verdict on the first"


@pytest.mark.parametrize("periods", SLOW_LINKS)
@in_no_time
async def test_go_to_over_a_slow_link_stops_when_robotd_takes_no_twist(
    registry: VerbRegistry, periods: float
) -> None:
    """`go_to` stops at the first twist held back on a robotd that takes none, over a slow link
    as over a quick one. It sends no stop of its own before it ends, so its walk was never
    written off, and it has to stay that way."""
    fake = FakeRobotd(drop_moves=True)
    result = await _over_a_slow_link(
        registry,
        fake,
        periods,
        "go_to",
        {"target": "ball", "timeout_s": 30},
        lambda t: _BallAhead(distance_m=1.0),
    )
    said = "go_to: a twist was refused, so the body stopped: robotd has not taken robot.move"
    assert not result.ok and result.summary.startswith(said), result.summary


@pytest.mark.parametrize("periods", SLOW_LINKS)
@in_no_time
async def test_a_robotd_that_takes_every_twist_is_scanned_and_reached_over_a_slow_link(
    registry: VerbRegistry, periods: float
) -> None:
    """The same links, on a robotd that takes every twist: no turn is held back, the scan ends
    not finding what is not there after the steps it was asked for, each of them confirmed, and
    `go_to` reaches a ball that comes closer. A link that slow holds back robotd's answers with
    its frames, and a frame read after a stop's answer is not counted against the walk before
    the stop, so neither verb is stopped on a twist robotd took."""
    steps = 2
    scanned = FakeRobotd()
    # side by side, each over a link and to a robot of its own, since nothing here is about the
    # two of them together and each takes a few round trips of a slow link
    found, reached = await asyncio.gather(
        _over_a_slow_link(
            registry,
            scanned,
            periods,
            "search_scan",
            {"target": "ball", "max_steps": steps},
            lambda t: _NothingThrough(t.camera_fov_deg or 0.0),
        ),
        _over_a_slow_link(
            registry,
            FakeRobotd(),
            periods,
            "go_to",
            {"target": "ball", "timeout_s": 30},
            lambda t: _Closing(start_m=1.0, step_m=0.25),
        ),
    )
    step, _ = scan_steps(SearchScanParams(target="ball", max_steps=steps), _alpha_lens())
    assert found.summary == f"ball not found after {steps} steps ({steps * step:.0f}°)", found
    assert _moves(scanned) == steps * _turn_ticks(step)
    assert reached.ok and reached.summary.startswith("reached the ball"), reached.summary


def _alpha_lens() -> float:
    """The lens Roboglot assumes for an alpha's upright `/frame`, worked out as `_through`'s
    transport works it out from its picture (`up.ALPHA_UPRIGHT_FOV`)."""
    half = math.radians(up.IMX219_FOV_DEG) / 2
    return math.degrees(2 * math.atan(math.tan(half) * 9 / 16))


@pytest.mark.parametrize("takes", [False, True], ids=["takes-none", "takes-every-twist"])
async def test_a_scan_in_steps_too_short_to_judge_one_by_one_stops_when_robotd_takes_none(
    registry: VerbRegistry, robotd: FakeRobotd, takes: bool
) -> None:
    """The shortest turn `search_scan` makes holds fewer of robotd's frames than a verdict on a
    walk takes, and the scan's stop after each turn wrote off whatever the frames had said, so on
    a robotd that took none of them a scan of such turns said the ball was not in the arc it had
    swept, an arc the duck never turned through. A verb's walks are counted together until it
    ends now, so a few turns judge it. On a robotd that takes every twist each of those turns is
    still long enough for a frame robotd built after the turn's first twist to show it, so the
    scan counts every turn it made and ends as it always did."""
    # the shortest step a scan may be given
    step = float(SearchScanParams.model_json_schema()["properties"]["step_deg"]["minimum"])
    assert math.radians(step) / TURN_RATE > 2 / STATE_HZ, "a turn too short for two frames"
    robotd.drop_moves = not takes
    t = _seeing(robotd)
    await t.connect()
    t.head_fade_s = 0.0
    ex = Executor(registry, t, contract=MOVERS.frontmatter, detector=_NothingThere())
    steps = 4
    params = {"target": "ball", "step_deg": step, "max_steps": steps}
    result = await ex.run_verb("search_scan", params)
    summary = result.summary
    if takes:
        assert summary == f"ball not found after {steps} steps ({steps * step:.0f}°)", summary
        assert _moves(robotd) == steps * _turn_ticks(step)
    else:
        assert not result.ok and "not found" not in summary, summary
        assert "robotd has not taken robot.move" in summary and result.data["steps"] == 0, summary
        assert _moves(robotd) < steps * _turn_ticks(step), "every turn went out"
    await t.close()


async def _hand_frames_over(fake: FakeRobotd, t: JsonRpcUnixTransport) -> None:
    """Stop the fake's stream, so that from here the test hands the transport each frame itself
    (`FakeRobotd.frame`, built as it is handed over), and nothing about this machine's timing
    decides what robotd is said to have shown."""
    assert fake._stream is not None
    fake._stream.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await fake._stream
    fake._stream = None
    await _landed(t)  # every frame the stream wrote has been read
    t._took_state(fake.frame()["params"])  # and the duck reads standing however long that took


async def test_a_verbs_walks_are_judged_together_on_the_frames_before_each_stop() -> None:
    """A walk is judged only on the frames robotd sent before it read the stop that ended it,
    since robotd zeroes its twist as it reads a stop and answers the stop before it sends
    another frame (`up.LINES_IN_ORDER`, `up.MOVE_ECHO`). Each frame after the answer would say
    the twist was not taken of any robotd, so none of them counts. A walk too short for a verdict
    on its own is not written off at its stop either, as it used to be: the walks of one verb
    are counted together, each less the first frame after robotd's answer, until the verb ends,
    so a scan whose every turn is too short for a verdict is judged all the same."""
    fake = FakeRobotd(drop_moves=True)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}", request_timeout_s=60.0)
        await t.connect()
        await _hand_frames_over(fake, t)
        verb = _Verb(t)
        assert (await verb.send(Intent.move(0.0, 0.0, 1.0))).accepted
        first = t._unshown[0]
        first.at -= 10 * move_echo_after_s(t.state_hz)  # long enough ago that time has closed it
        await until_async(
            lambda: first.heard is not None,
            30.0,
            what="robotd's answer to the walk's question did not happen",
        )
        for _ in range(MOVE_ECHO_FRAMES - 1):  # one frame short of a verdict on one walk
            t._took_state(fake.frame()["params"])
        await verb.stop()
        for _ in range(3 * MOVE_ECHO_FRAMES):  # built after robotd zeroed its twist for the stop
            t._took_state(fake.frame()["params"])
        assert t.safety["move_hold"] is None, "frames after a stop counted against the walk before"

        assert (await verb.send(Intent.move(0.0, 0.0, 1.0))).accepted  # the verb's next walk
        second = t._unshown[-1]
        await until_async(
            lambda: second.heard is not None,
            30.0,
            what="robotd's answer to the next walk's did not happen",
        )
        for _ in range(MOVE_ECHO_FRAMES - 1):
            t._took_state(fake.frame()["params"])
        ack = await verb.send(Intent.move(0.0, 0.0, 1.0))
        reason = ack.reason or ""
        assert not ack.accepted and reason.startswith("robotd has not taken robot.move"), reason
        assert "in 2 walks with a stop between each" in reason, reason
        assert "still said it was asked for [0, 0, 0]" in reason, reason
        await verb.end()
        assert t.safety["move_hold"] is None, "the hold outlived its verb"
        await t.close()
    finally:
        await fake.stop()


async def test_a_stop_robotd_never_answered_leaves_the_walk_before_it_unjudged() -> None:
    """robotd zeroes its twist as it reads a stop, and only its answer says which frames came
    before that. A stop whose answer never comes, lost on its way back, leaves nothing to say so,
    and every frame after it shows the twist zeroed, so counted against the walk before it they
    would say robotd had not taken twists it took. That walk is written off unjudged instead, as
    every walk before a stop used to be."""
    fake = FakeRobotd()  # takes every twist
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}", request_timeout_s=60.0)
        await t.connect()
        await _hand_frames_over(fake, t)
        verb = _Verb(t)
        assert (await verb.send(Intent.move(0.1, 0.0, 0.0))).accepted
        sent = t._unshown[0]
        sent.at -= 10 * move_echo_after_s(t.state_hz)
        await until_async(
            lambda: sent.heard is not None,
            30.0,
            what="robotd's answer to the walk's question did not happen",
        )
        assert fake.twist == [0.1, 0.0, 0.0], "robotd took the twist, though no frame has shown it"
        fake.unanswered.add(up.ROBOT_STOP.name)
        t.request_timeout_s = move_echo_after_s(t.state_hz)  # short, and set past the handshake
        await verb.stop()
        assert t.stop_error is not None and fake.twist == [0.0, 0.0, 0.0]
        for _ in range(3 * MOVE_ECHO_FRAMES):  # each shows the twist the stop zeroed
            t._took_state(fake.frame()["params"])
        assert t.safety["move_hold"] is None, "a walk robotd took was judged on frames after a stop"
        assert (await verb.send(Intent.move(0.1, 0.0, 0.0))).accepted
        await verb.end()
        await t.close()
    finally:
        await fake.stop()


async def test_a_walk_robotd_takes_is_shown_and_never_held(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """The same walk on a robotd that takes every twist runs its whole length, and the state
    says how long after it went out robotd showed the last one."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    duration = 3 * move_echo_after_s(t.state_hz)
    result = await Executor(registry, t, contract=GLOT.frontmatter).run_verb(
        "walk", {"vx": 0.1, "duration_s": duration}
    )
    assert result.ok, result.summary
    await _landed(t)
    assert _moves(robotd) == round(duration / MOVE_RESEND_S)
    echo = t.move_echo
    assert echo is not None and echo["taken"] is True and echo["twist"] == [0.1, 0.0, 0.0]
    await t.close()


# ── the robot's own drivers ──────────────────────────────────────────────────────────────

#: Every verb of either body that needs no camera, for what a robot one of its own drivers has
#: refuses and what it goes on taking.
ALL_BUT_SEEING = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n"
    "  allow: [walk, kick, grab, gaze, sit, stand, stand_up, quack]\n"
    "success: [x]\n---\n# Task\nx\n"
)


@pytest.mark.parametrize(("member", "driver"), TO_NOTHING)
async def test_a_robot_one_of_its_own_drivers_has_is_sent_nothing_that_moves_it(
    member: Member, robot: FakeRobotd, driver: str
) -> None:
    """A robotd from daemon-v0.21.0 can let the duck do as it likes, and one from daemon-v0.19.0 and
    after it can have it follow a laser dot or a ball, and from daemon-v0.23.2 a duck or a person
    (`up.STATE_AUTONOMOUS`, `up.STATE_LASER`, `up.STATE_SOCCER`, `up.STATE_FOLLOW`). Its frames
    say so in blocks Roboglot did not read, and the label goes on
    saying `walk`, so a duck walking about by itself read as standing and took every verb: a walk
    whose twists took turns on the legs with its own brain's, a kick from wherever it had wandered.
    While a driver that gives way to nothing has the robot, every verb that moves it is refused
    before anything goes out, in words that name what has it and what a person beside it can do,
    and so are a move and a look from a caller that never checked. What only speaks goes on, and a
    stop goes out whoever has the robot, since no robotd refuses one. Once the driver is off, the
    robot walks for Roboglot again. On the stand-in all four are such drivers, since none of its
    own says that its shim puts anything before it."""
    adapter = await member.connected(robot)
    t = _transport(adapter)
    ex = executor_for(adapter, contract=ALL_BUT_SEEING.frontmatter, with_manifest=True)
    assert (await t.get_state()).extras["own_driver"] is None
    DRIVERS[driver](robot)
    await _until(t, lambda s: driver in s)
    whose, ends = SAYS[member.body.name, driver]

    state = await t.get_state()
    assert state.posture == "standing", "the label says walk, whoever drives the legs"
    assert state.extras["own_driver"]["name"] == driver
    for verb, params in (
        ("walk", {"vx": 0.1, "duration_s": 0.2}),
        ("kick", {"leg": "left"}),
        ("grab", {}),
        ("gaze", {"direction": "left"}),
        ("sit", {}),
        ("stand", {}),
    ):
        if verb != "walk" and verb not in member.body.verbs:
            continue
        result = await ex.run_verb(verb, params)
        said = result.summary
        assert not result.ok and said.startswith(f"cannot {verb}: "), (verb, said)
        assert whose in said and ends in said, (verb, said)
    unchecked = _Verb(t)  # a task of its own, as whoever sends one without the executor has
    for intent in (Intent.move(0.1, 0.0, 0.0), Intent.look(1.0, 0.3, 0.0)):
        ack = await unchecked.send(intent)
        assert not ack.accepted, intent
        if intent.kind == "move" or member.body.looks:
            assert whose in (ack.reason or "") and ends in (ack.reason or ""), ack.reason
    await unchecked.end()

    assert (await ex.run_verb("quack", {"text": "hi"})).ok
    await ex.run_verb("stop", {})
    assert (await t.send_intent(Intent.stop())).accepted
    await _landed(t)
    assert robot.methods().count(up.ROBOT_STOP.name) == 2, "a stop goes out whoever has the robot"
    assert not MOVING_CALLS & set(robot.methods()), robot.methods()

    _on_its_own_no_more(robot)
    await _until(t, lambda s: driver not in s)
    assert (await t.get_state()).extras["own_driver"] is None
    assert (await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})).ok
    await adapter.disconnect()


@pytest.mark.parametrize(("member", "driver"), TO_NOTHING)
async def test_a_walk_ends_where_one_of_the_robots_own_drivers_takes_it(
    member: Member, robot: FakeRobotd, driver: str
) -> None:
    """Somebody can switch the duck to driving itself in the middle of a walk of Roboglot's. The
    walk went on sending its twists against the duck's own brain, and at best ended some frames
    later saying that robotd had not taken them and another client might have the legs. It ends at
    its first twist after the frame that says so, naming the driver and what ends it, its stop goes
    out, and nothing more that moves the duck does until the driver is off, the next verb's twists
    included."""
    adapter = await member.connected(robot)
    t = _transport(adapter)
    ex = _executor(adapter)
    whose, ends = SAYS[member.body.name, driver]
    walking = asyncio.create_task(ex.run_verb("walk", {"vx": 0.1, "duration_s": 10.0}))
    try:
        await until_async(lambda: _moves(robot) >= 3, 30.0, what="the walk starting did not happen")
        DRIVERS[driver](robot)
        await _until(t, lambda s: driver in s)
        await _landed(t)
        taken_at = _moves(robot)
        result = await _ended(walking, "the walk ending at the twist held back")
    finally:
        await _cancelled(walking)
    said = result.summary
    assert not result.ok and said.startswith("move refused: ") and whose in said, said
    assert "until the verb that was moving it ends" in said and ends in said, said
    assert up.ROBOT_STOP.name in robot.methods(), "the walk's own stop went out"

    state = await t.get_state()
    assert state.extras["move_hold"] is None, "the hold ended with the walk"
    assert state.extras["own_driver"]["name"] == driver
    again = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
    assert not again.ok and again.summary.startswith("cannot walk: ") and whose in again.summary
    await _landed(t)
    assert _moves(robot) == taken_at, "a robot.move went out after robotd said whose the duck is"
    assert (t.move_echo or {}).get("taken") is not False, "robotd took every twist it was sent"
    await adapter.disconnect()


@pytest.mark.parametrize("driver", GIVE_WAY)
@in_no_time
async def test_a_walk_goes_past_a_dot_or_a_ball_and_says_what_has_the_duck_after_it(
    driver: str,
) -> None:
    """robotd gives a client's moving twist the legs over both, for as long as one younger than the
    deadman keeps coming, and Roboglot's do, ten a second against half of one. So a walk is what
    takes a duck away from where a dot or a ball is walking it, and it was refused with them, with
    nothing left in its place: a stop is one of the zero twists both put their own in place of. It
    goes out, every frame while it lasts goes by it, and it is the walk it says it was. Once it is
    over the driver has the duck again, and its answer says that, off a frame from after its stop,
    with what ends it and that `sit` halts the duck. Without the dot it says what it always did."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        whose, ends = SAYS["microduck", driver]
        went_by: list[list[float]] = []
        took = t._took_state

        def seen(params: Any) -> None:
            went_by.append(_legs(params))
            took(params)

        async with driven_by(duck, driver):
            await _frames(t, lambda s: driver in s)
            t._took_state = seen  # type: ignore[method-assign]
            walked = await ex.run_verb("walk", {"vx": -0.1, "duration_s": 1.0})
            mine, theirs = went_by.count([-0.1, 0.0, 0.0]), went_by.count(THEIR_TWIST)
            assert walked.ok and mine > theirs, (mine, theirs, walked.summary)
            said = walked.summary
            over, _, now = said.partition(", and now ")
            assert over == "walked vx=-0.10 vy=0.00 wz=0.00 for 1.0s", said
            assert whose in now and ends in now and "`sit` halts the duck's legs" in now, said
            assert t.stop_error is None, "the walk's own stop is no brake that failed"
            assert _legs(t._last_state or {}) == THEIR_TWIST, (
                "and the frame it was read off says so"
            )
        await _frames(t, lambda s: driver not in s)
        plain = await ex.run_verb("walk", {"vx": -0.1, "duration_s": 1.0})
        assert plain.ok and plain.summary == over, plain.summary
        await adapter.disconnect()


@in_no_time
async def test_a_walk_that_has_the_legs_is_not_ended_for_a_dot_that_has_the_head() -> None:
    """A dot that shows while Roboglot walks takes the head and not the legs: the frame says `head`
    and no `walk`, and goes by Roboglot's twist. The walk was ended for it, its stop zeroed the
    twist, and that is what gave the dot the legs: the duck turned and walked to the dot for the
    rest of the time it had been asked to walk away from it."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        duck.laser = Chase()  # on, with no dot in sight
        began = t.now()
        walking = asyncio.create_task(ex.run_verb("walk", {"vx": -0.1, "duration_s": 2.0}))
        await _frames(t, lambda s: _legs(s) == [-0.1, 0.0, 0.0])
        async with driven_by(duck, "laser"):
            await _frames(t, lambda s: bool(s["laser"].get("head")))
            shown = dict(t._last_state or {})
            assert "walk" not in shown["laser"] and _legs(shown) == [-0.1, 0.0, 0.0], shown
            assert (await t.get_state()).extras["move_hold"] is None
            walked = await walking
        assert walked.ok and walked.summary.startswith("walked vx=-0.10 "), walked.summary
        assert t.now() - began >= 2.0, "it ran to its end"
        await adapter.disconnect()


@in_no_time
async def test_a_walk_of_nothing_does_not_go_past_a_dot() -> None:
    """What robotd puts before the dot is a twist that moves, and one of zero asks for nothing, so a
    `move` at no speed, which a pilot may ask for to stand still a while, would have answered that
    it walked at 0.00 for a second over a duck the dot had walked off meanwhile."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        async with driven_by(duck, "laser"):
            await _frames(_transport(adapter), lambda s: "laser" in s)
            stood = await _executor(adapter).run_verb("walk", {"vx": 0.0, "duration_s": 1.0})
            assert not stood.ok and "laser tracking has the duck" in stood.summary, stood.summary
        assert up.ROBOT_MOVE.name not in duck.methods()
        await adapter.disconnect()


@pytest.mark.parametrize("driver", GIVE_WAY)
@in_no_time
async def test_a_duck_a_dot_or_a_ball_walks_can_be_sat_down_and_got_up(driver: str) -> None:
    """The one thing Roboglot can send that halts such a duck and keeps it halted: robotd walks no
    duck on its seat, whoever asks, starts no kick from it, and neither driver stands one up, as
    autonomous mode does. `sit` was refused with everything else. `stand` goes out as well, and
    says whose the duck is once it is on its feet, since it walks off then."""
    async with serving(FakeRobotd()) as duck:
        duck.sits = True
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        whose, ends = SAYS["microduck", driver]
        async with driven_by(duck, driver):
            await _frames(t, lambda s: driver in s)
            sat = await ex.run_verb("sit", {})
            assert sat.ok and sat.summary == "now sitting", sat.summary
            assert (await t.get_state()).posture == "sitting"
            stood = await ex.run_verb("stand", {})
            assert stood.ok and stood.summary.startswith("now standing, and now "), stood.summary
            assert whose in stood.summary and ends in stood.summary, stood.summary
        assert [r["params"] for r in duck.requests if r["method"] == up.ROBOT_DO.name] == [
            {"skill": "sit_toggle"}
        ] * 2
        await adapter.disconnect()


@pytest.mark.parametrize("driver", GIVE_WAY)
@in_no_time
async def test_what_looks_first_or_goes_by_what_it_saw_is_refused_past_a_dot_or_a_ball(
    driver: str,
) -> None:
    """Between two steps of these the head or the legs are the driver's: a bearing is off by what
    the head was turned, a ball is no longer where it was seen, and a walk to a place goes by a
    place the duck has been walked away from. Each is refused as it starts, in words that name what
    has the duck, what halts it and what ends it, and nothing that moves the duck goes out. That is
    every verb the duck has but the ones that do what they were asked (`drivers.AS_ASKED`) and the
    ones that move nothing, so a verb added later is refused as well until somebody names it."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        manifest = await adapter.connect()
        ex = executor_for(adapter, with_manifest=True, detector=_BallAhead(distance_m=1.0))
        whose, ends = SAYS["microduck", driver]
        asks: dict[str, dict[str, Any]] = {
            "go_to": {"target": "ball"},
            "search_scan": {"target": "ball"},
            "approach_and": {"target": "ball", "then": "kick"},
            "go_to_place": {"name": "the mat"},
            "gaze": {"direction": "left"},
            "kick": {"leg": "left"},
            "grab": {},
        }
        assert set(asks) == set(manifest.verb_names()) - WHILE_PAUSED - AS_ASKED
        async with driven_by(duck, driver):
            await _frames(t, lambda s: driver in s)
            for verb, params in asks.items():
                said = (await ex.run_verb(verb, params)).summary
                assert said.startswith(f"cannot {verb}: ") and whose in said, said
                assert "nothing that looks first or goes by what it saw" in said, said
                assert "`sit` halts the duck's legs" in said and ends in said, said
            loose = _Verb(t)  # a call made outside any verb, which nobody can say what it goes by
            for intent in (
                Intent.move(0.1, 0.0, 0.0),
                Intent.look(1.0, 0.3, 0.0),
                Intent.do("kick_left"),
                Intent.enable(True),
                Intent(kind="pose", params={"pitch": 0.1}),
            ):
                ack = await loose.send(intent)
                assert not ack.accepted and whose in (ack.reason or ""), (intent, ack.reason)
            await loose.end()
            assert not (MOVING_CALLS | {up.ROBOT_POSE.name}) & set(duck.methods()), duck.methods()
        await adapter.disconnect()


@pytest.mark.parametrize("driver", ["laser", "follow"])
@in_no_time
async def test_a_dot_or_the_follower_that_has_the_head_alone_keeps_a_look_from_starting(
    driver: str,
) -> None:
    """Laser tracking and the follower each take the head and the legs as two halves, and either
    half can be switched off on the robot (`[laser] walk`, `[follow] walk`), so a block can say
    `head` and no `walk` (`up.STATE_LASER`, `up.STATE_FOLLOW`). A look the head was turned for is
    off by what the driver turned, so a verb that looks first is refused then as it is while the
    driver has the legs, in words that name what has the duck and what ends it, and nothing that
    moves the duck goes out."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        ex = executor_for(adapter, with_manifest=True, detector=_BallAhead(distance_m=1.0))
        whose, ends = SAYS["microduck", driver]
        setattr(duck, driver, Chase(head=[0.0, 0.1, -0.3, 0.0]))
        await _frames(t, lambda s: (s.get(driver) or {}).get("head") is True)
        assert "walk" not in (t._last_state or {})[driver], "the driver has the legs as well"
        for verb, params in (("gaze", {"direction": "left"}), ("go_to", {"target": "ball"})):
            said = (await ex.run_verb(verb, params)).summary
            assert said.startswith(f"cannot {verb}: ") and whose in said and ends in said, said
            assert "nothing that looks first or goes by what it saw" in said, said
        assert not (MOVING_CALLS | {up.ROBOT_POSE.name}) & set(duck.methods()), duck.methods()
        _on_its_own_no_more(duck)
        await adapter.disconnect()


def test_every_verb_of_the_family_is_told_what_it_may_do_past_a_driver() -> None:
    """The set of names is the one place that says which kind a verb is, so a name in it that no
    body has would let nothing through, and a verb the core gains, or an adapter does, has to be of
    the second kind without anybody remembering to say so."""

    async def spin(ctx: Any, _: Any) -> Any:
        raise AssertionError("never run")

    known = {name for body in (MICRODUCK, STAND_IN) for name in implementations_for(body)}
    assert known >= AS_ASKED, AS_ASKED - known
    driven = RobotState(
        posture="standing",
        extras={"own_driver": _follows("laser"), "fall_detection": True},
    )
    for body in (MICRODUCK, STAND_IN):
        for name, verb in implementations_for(body).items():
            refused = [why for pre in verb.preconditions if (why := pre(driven)) is not None]
            assert bool(refused) is (name not in AS_ASKED | WHILE_PAUSED), (body.name, name)
    later = _fitted(MICRODUCK, Verb("spin", "Spin round.", spin))
    assert [pre(driven) for pre in later.preconditions] != [None], "a verb nobody has named"


def _follows(driver: str) -> dict[str, Any]:
    """`extras.own_driver` while `driver` has the duck."""
    words = MICRODUCK.words.own_drivers[driver]
    return Driver(driver, words.what, words.past, words.end)._asdict()


@pytest.mark.parametrize(
    "verb", ["walk", "gaze", "kick", "sit", "stand_up", "pose"], ids=lambda verb: verb
)
@in_no_time
async def test_nothing_moves_a_duck_a_driver_took_after_the_precondition_was_read(
    verb: str,
) -> None:
    """A precondition is read once, and a driver can take the duck between that and the verb's one
    call. The transport reads every frame, so by the time the call is about to be written it knows.
    It refused a `robot.move` and a `robot.look` on it, whoever asked, and passed on a `robot.do`, a
    `robot.enable` and a `robot.pose`: a kick, a seat and a policy given back went out to a duck
    whose own brain had it, and answered that they had been done. One check is made for all of
    them now. Autonomous mode is switched on here as the verb hands its intent over, and the intent
    waits for a frame that says so."""
    call = {
        "walk": up.ROBOT_MOVE.name,
        "gaze": up.ROBOT_LOOK.name,
        "kick": up.ROBOT_DO.name,
        "sit": up.ROBOT_DO.name,
        "stand_up": up.ROBOT_ENABLE.name,
        "pose": up.ROBOT_POSE.name,  # which no verb sends
    }[verb]
    async with serving(FakeRobotd(fallen=verb == "stand_up")) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        send = t.send_intent

        async def raced(intent: Intent) -> Any:
            duck.autonomous = True
            await _frames(t, lambda s: s.get("autonomous") is True)
            return await send(intent)

        t.send_intent = raced  # type: ignore[method-assign]
        if verb == "pose":
            ack = await asyncio.create_task(
                t.send_intent(Intent(kind="pose", params={"pitch": 0.1}))
            )
            ok, said = ack.accepted, ack.reason or ""
        else:
            params = {"duration_s": 0.2} if verb == "walk" else {}
            result = await _executor(adapter).run_verb(verb, params)
            ok, said = result.ok, result.summary
        assert not ok and "robotd's autonomous mode is on" in said, said
        await _landed(t)
        assert call not in duck.methods(), f"{call} went out, and {verb} answered {said!r}"
        await adapter.disconnect()


@in_no_time
async def test_a_walk_a_driver_took_after_its_last_twist_says_so() -> None:
    """A walk is ended by its next twist, and the last has none after it, and a nudge of a tenth of
    a second is nothing but a last one. Switched to driving itself in the last slice of a walk, the
    duck was said to have `walked ... for 0.5s`, with nothing said of what had it and went on
    walking it. The walk's own stop says it, as any stop does, and a walk its stop did not end is
    no walk that worked."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        slices, sleep = 0, t.sleep

        async def last_slice(seconds: float) -> None:
            nonlocal slices
            slices += 1
            await sleep(seconds)
            if slices == 5:  # half a second of a twist every tenth of one
                duck.autonomous = True
                await _frames(t, lambda s: s.get("autonomous") is True)

        t.sleep = last_slice  # type: ignore[method-assign]
        walked = await _executor(adapter).run_verb("walk", {"vx": 0.1, "duration_s": 0.5})
        assert slices == 5 and not walked.ok, walked.summary
        assert walked.summary.startswith(
            "walked vx=0.10 vy=0.00 wz=0.00 for 0.5s. But move's stop went out, and the robot may "
            "still be driving itself: robotd's autonomous mode is on"
        ), walked.summary
        assert walked.data["stop_driven_on"] is True, walked.data
        await adapter.disconnect()


# ── a stop that does not stop the robot ─────────────────────────────────────────────────


@pytest.mark.parametrize("driver", DRIVERS)
@in_no_time
async def test_a_stop_says_what_goes_on_driving_the_robot_and_what_ends_that(
    member: Member, driver: str
) -> None:
    """`robot.stop` zeroes the twist robotd's clients share and ends none of the four
    (`up.ROBOT_STOP`), and the frames Roboglot itself reads say which has the robot and go on
    showing its twist. The stop answered `ok: stopped (velocity zeroed)` all the same, to a pilot,
    and to a person at `roboglot drive`, each of whom had nothing more to reach for.
    It goes out as it did, and its answer is not ok and not `stopped`: it says that it went out,
    what goes on driving the robot and what ends that. On the stand-in it says what the shim's
    frames say and nothing of what a stop does there, which its words leave unsaid. Once nothing
    has the robot a stop stops it, and says so as it always did."""
    async with serving(member.fake()) as robot:
        adapter = await member.connected(robot)
        t = _transport(adapter)
        ex = _executor(adapter)
        whose, ends = SAYS[member.body.name, driver]
        async with driven_by(robot, driver):
            await _frames(t, lambda s: driver in s)
            stopped = await ex.run_verb("stop", {})
            after = await _next_frames(t, 3)
            assert all(_legs(f) == THEIR_TWIST for f in after), "the stand-in's driver walks on"
            said = stopped.summary
            assert not stopped.ok and "stopped" not in said, said
            assert said.startswith(
                "stop went out, and the robot may still be driving itself: "
            ) and said.endswith(MEMBER_ENDS[member.body.name, driver]), said
            assert whose in said and ends in said, said
            assert stopped.data == {"stop_driven_on": True}, stopped.data
            assert (await t.get_state()).extras["stop_error"] in said
        assert up.ROBOT_STOP.name in robot.methods()
        await _frames(t, lambda s: driver not in s)
        again = await ex.run_verb("stop", {})
        assert again.ok and again.summary == "stopped (velocity zeroed)", again.summary
        assert t.stop_error is None and t.stop_driven_on is False
        await adapter.disconnect()


#: How each body's answer to a stop closes: what a person beside the robot does, after what still
#: goes past the driver where something does.
MEMBER_ENDS = {
    ("microduck", "autonomous"): "`robotctl autonomous off` on it",
    ("microduck", "soccer"): "or to press any button of its gamepad",
    ("microduck", "laser"): "or to run `robotctl laser-track off` on it",
    ("microduck", "follow"): "with `sudo robotctl configure` on it, which needs no restart",
    ("standin", "autonomous"): "Ask whoever is with the stand-in to switch its own behaviours off",
    ("standin", "soccer"): "Ask whoever is with the stand-in to end the game",
    ("standin", "laser"): "to take the laser away or to switch the tracking off",
    ("standin", "follow"): "Ask whoever is with the stand-in to switch the following off",
}


@in_no_time
async def test_a_stop_beside_a_walk_past_a_dot_says_that_the_dot_has_the_legs_again() -> None:
    """While a walk has the legs no frame says that the dot does, and the twist the stop zeroes is
    all that keeps it from them: on the next tick the duck sets off after it. Read off the newest
    frame there is as the stop is answered, the duck was stopped. The answer is read off the second
    frame after it, the first that cannot be one built before robotd read the stop. The walk the
    stop ended says where it ended, and what has the duck."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        async with driven_by(duck, "laser"):
            walking = asyncio.create_task(ex.run_verb("walk", {"vx": -0.1, "duration_s": 10.0}))
            await _frames(t, lambda s: _legs(s) == [-0.1, 0.0, 0.0] and "walk" not in s["laser"])
            duck.laser = Chase(twist=list(THEIR_TWIST))  # which has the head of it as well by then
            await _frames(t, lambda s: not {"walk", "head"} & set(s["laser"]))
            stopped = await ex.run_verb("stop", {})
            assert not stopped.ok and "laser tracking has the duck" in stopped.summary, stopped
            ended = await walking
            assert not ended.ok and ended.data["ended_by"] == STOP_ENDED, ended
            assert ended.summary.startswith("move: a stop was sent while it ran, so it stopped "), (
                ended.summary
            )
            assert ", and now robotd's laser tracking has the duck" in ended.summary, ended.summary
        await adapter.disconnect()


@in_no_time
async def test_a_stop_waits_for_a_frame_only_where_a_driver_is_on() -> None:
    """What the answer waits for costs a stop two frames, and a duck none of its own drivers is on
    has nothing to wait for: its stop ends as robotd answers it, as it did. Where one is on and no
    frame comes to say who has the duck, a stop waits for as long as a frame is believed and leaves
    it open, since a duck that a dot was on a second ago is not one to call stopped."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        began, read = t.now(), t._frames_read
        await t.stop()
        assert t.now() == began and t._frames_read == read and t.stop_error is None

        duck.laser = Chase()  # on, with no dot in sight
        await _frames(t, lambda s: "laser" in s)
        await t.stop()
        assert t.stop_error is None, "and no dot has it"

        assert duck._stream is not None
        duck._stream.cancel()  # the last frame there will be
        began = t.now()
        await t.stop()
        assert t.now() - began == pytest.approx(state_stale_after_s(STATE_HZ))
        assert t.stop_driven_on and "none has come since the stop to say" in (t.stop_error or "")
        await adapter.disconnect()


@pytest.mark.parametrize("bare", [False, True], ids=["robotds-block", "a-bare-block"])
@in_no_time
async def test_a_stop_while_the_followers_block_says_it_is_on_waits_to_see_who_has_the_legs(
    member: Member, bare: bool
) -> None:
    """A walk has the legs, so the follower, on with a target and `[follow] head = false`, has
    neither part, and its block carries no flag. The pilot's stop zeroes the twist, and the follower
    takes the legs on the next tick. A stop waits for the frames after it where a frame says one of
    the robot's own drivers is on, and it asked that of the block's truth: robotd's block has
    `camera` in it and was waited on, but a block with no `camera`, `{}`, as a shim that sends the
    two flags alone sends it, read as off, and the stop answered `stopped (velocity zeroed)` of a
    duck the follower walked on. robotd sends the block only while the follower is on
    (`up.STATE_FOLLOW`), so it is on whatever is in it."""
    async with serving(member.fake()) as robot:
        if bare:
            driven = robot._driven

            def flags_alone() -> tuple[list[float], list[float], dict[str, Any]]:
                head, twist, says = driven()
                if isinstance(block := says.get("follow"), dict):
                    says["follow"] = {k: v for k, v in block.items() if k in ("walk", "head")}
                return head, twist, says

            robot._driven = flags_alone  # type: ignore[method-assign]
        adapter = await member.connected(robot)
        t = _transport(adapter)
        ex = _executor(adapter)
        robot.follow = Chase()  # on, with nothing in sight yet
        walking = asyncio.create_task(ex.run_verb("walk", {"vx": 0.1, "duration_s": 5.0}))
        await _frames(t, lambda s: "follow" in s and _legs(s) == [0.1, 0.0, 0.0])
        robot.follow = Chase(twist=[0.0, 0.0, 0.4])  # a target, and the legs alone
        await _next_frames(t, 2)
        block = (t._last_state or {})["follow"]
        assert not {"walk", "head"} & set(block) and (block == {}) is bare, block
        stopped = await ex.run_verb("stop", {})
        after = await _next_frames(t, 1)
        assert after[0]["follow"].get("walk") is True and _legs(after[0]) == [0.0, 0.0, 0.4]
        whose, ends = SAYS[member.body.name, "follow"]
        said = stopped.summary
        assert not stopped.ok and whose in said and ends in said, said
        walking.cancel()
        with contextlib.suppress(BaseException):
            await walking
        await adapter.disconnect()


#: What each driver's end alone asks of whoever is with the robot, which an answer that names more
#: than one driver says for each of them.
ASKS = {
    ("microduck", "autonomous"): "`robotctl autonomous off`",
    ("microduck", "soccer"): "`robotctl soccer off`",
    ("microduck", "laser"): "`robotctl laser-track off`",
    ("microduck", "follow"): "`[follow] enabled = false`",
    ("standin", "autonomous"): "to switch its own behaviours off",
    ("standin", "soccer"): "to end the game",
    ("standin", "laser"): "to take the laser away or to switch the tracking off",
    ("standin", "follow"): "to switch the following off",
}

FOLLOWERS = [0.1, 0.0, -0.2]
"""The follower's twist, where it walks the duck that another driver has a part of as well."""


def _parked_on_a_dot(fake: FakeRobotd) -> None:
    """A dot under the beak: laser tracking keeps the head on it and asks for a zero twist
    (robotd/src/laser.rs:303-306), and its block says `walk` all the same (`up.STATE_LASER`)."""
    fake.laser = Chase(head=list(THEIR_HEAD), twist=[0.0, 0.0, 0.0])


def _a_dot_the_head_alone_follows(fake: FakeRobotd) -> None:
    """`[laser] walk = false`: the dot asks for the head and no twist at all."""
    fake.laser = Chase(head=list(THEIR_HEAD))


def _a_ball_lined_up(fake: FakeRobotd) -> None:
    """Soccer standing the duck still to line a kick up: a zero twist
    (robotd/src/soccer.rs:420-486)."""
    fake.soccer = Chase(head=list(THEIR_HEAD), twist=[0.0, 0.0, 0.0])


def _autod_standing_still(fake: FakeRobotd) -> None:
    """autod standing the duck still and looking aside, as it does with `cmd = [0.0; 3]`
    (autod/src/brain.rs:956). robotd's autonomous-off switches the laser and soccer off with it, and
    leaves the follower on (robotd/src/main.rs:6346-6362)."""
    fake.autonomous = True
    fake.autod([0.0, 0.0, 0.0], list(THEIR_HEAD))


#: Each way another of the robot's own drivers keeps a part of the duck while it leaves the legs to
#: the follower, by the key that driver's frame says it under. robotd's loop asks the follower last,
#: and it takes a twist the one before it left zero (robotd/src/main.rs:3034-3072 at the pin), so
#: the frame says both have the duck and the twist robotd goes by (`move.requested`) is the
#: follower's.
SPLITS: dict[str, tuple[str, Callable[[FakeRobotd], None]]] = {
    "a-dot-parked-on": ("laser", _parked_on_a_dot),
    "a-dot-the-head-alone-follows": ("laser", _a_dot_the_head_alone_follows),
    "a-ball-lined-up": ("soccer", _a_ball_lined_up),
    "autod-standing-still": ("autonomous", _autod_standing_still),
}


async def _split(fake: FakeRobotd, t: JsonRpcUnixTransport, how: str) -> str:
    """Put the follower and the driver `how` names on the duck, wait for a frame that says both have
    it and goes by the follower's twist, and return that driver's key."""
    other, put = SPLITS[how]
    put(fake)
    fake.follow = Chase(head=[0.0, 0.1, -0.3, 0.0], twist=list(FOLLOWERS))

    def both(s: dict[str, Any]) -> bool:
        return other in s and (s.get("follow") or {}).get("walk") is True

    await _frames(t, both)
    assert _legs(t._last_state or {}) == FOLLOWERS, t._last_state
    return other


def _names_both_the_follower_first(said: str, body: str, other: str) -> None:
    """`said` names the follower and `other`, the follower first, since its twist is the one robotd
    goes by, with what ends each, and the request every end opens with is made once."""
    first, second = SAYS[body, "follow"][0], SAYS[body, other][0]
    assert first in said and second in said, said
    assert said.index(first) < said.index(second), said
    assert ASKS[body, "follow"] in said and ASKS[body, other] in said, said
    assert said.count("Ask whoever is with") == 1, said


@pytest.mark.parametrize("how", SPLITS)
@in_no_time
async def test_a_stop_names_every_driver_that_has_a_part_the_one_with_the_legs_first(
    member: Member, how: str
) -> None:
    """The pilot's stop lands on a duck whose legs go by the follower's twist while a dot, a ball or
    autod keeps a part of it. Its answer is all a person beside the duck is told: what has it, and
    what ends that. It named the one robotd's loop asks first alone, a dot on the floor, the ball
    or autonomous mode, and gave `robotctl laser-track off`, `robotctl soccer off` or `robotctl
    autonomous off` as the end, and done as it said the follower went on walking the duck after a
    person. It names both, the follower first, with what ends each. On the stand-in the same,
    through the same frames and its own words."""
    async with serving(member.fake()) as robot:
        adapter = await member.connected(robot)
        t = _transport(adapter)
        other = await _split(robot, t, how)
        stopped = await _executor(adapter).run_verb("stop", {})
        assert not stopped.ok and stopped.data == {"stop_driven_on": True}, stopped.summary
        _names_both_the_follower_first(stopped.summary, member.body.name, other)
        await adapter.disconnect()


@pytest.mark.parametrize("how", SPLITS)
@in_no_time
async def test_a_refusal_and_the_state_name_every_driver_that_has_a_part(
    member: Member, how: str
) -> None:
    """The same split, as a pilot reads it each step, in `extras.own_driver` and the state line,
    and in the refusal of a verb that moves the duck. Each named the driver the loop asks first
    alone. What is refused still goes by the one that lets the least through: past a dot or a ball
    and the follower a `move` goes, and past autonomous mode nothing."""
    async with serving(member.fake()) as robot:
        adapter = await member.connected(robot)
        t = _transport(adapter)
        other = await _split(robot, t, how)
        body = member.body.name
        state = await adapter.get_state()
        told = state.extras["own_driver"]
        assert told["name"] == f"follow+{other}" and told["sure"] is True, told
        _names_both_the_follower_first(told["what"] + ". " + told["end"], body, other)
        gives_way = body == "microduck" and other in GIVE_WAY
        assert bool(told["past"]) is gives_way, told
        assert f"drives-itself=follow+{other}-more-in-extras.own_driver" in state.summary()
        refused = await _executor(adapter).run_verb("kick", {"leg": "left"})
        assert not refused.ok and refused.summary.startswith("cannot kick: "), refused.summary
        _names_both_the_follower_first(refused.summary, body, other)
        moved = await _executor(adapter).run_verb("walk", {"vx": -0.1, "duration_s": 0.2})
        assert moved.ok is gives_way, moved.summary
        await adapter.disconnect()


@pytest.mark.parametrize("how", [how for how, (other, _) in SPLITS.items() if other in GIVE_WAY])
@in_no_time
async def test_a_walk_past_two_drivers_says_both_have_the_duck_once_it_is_over(how: str) -> None:
    """A `move` goes past a dot or a ball and the follower at once, and once it is over its answer
    says what has the duck, off a frame from after its stop (`drivers.as_asked`). The legs go by the
    follower's twist then, and it said that a dot on the floor, or the ball, had them."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        other = await _split(duck, t, how)
        walked = await _executor(adapter).run_verb("walk", {"vx": -0.1, "duration_s": 0.5})
        assert walked.ok and _legs(t._last_state or {}) == FOLLOWERS, walked.summary
        over, _, now = walked.summary.partition(", and now ")
        assert over == "walked vx=-0.10 vy=0.00 wz=0.00 for 0.5s", walked.summary
        _names_both_the_follower_first(now, "microduck", other)
        assert now.count("`sit` halts the duck's legs") == 1, now
        await adapter.disconnect()


@in_no_time
async def test_doing_what_a_stop_says_ends_it_leaves_nothing_walking_the_duck() -> None:
    """What a person beside the duck does with a stop's answer: what it says ends what has the duck.
    The answer named the dot alone, and with laser tracking switched off as it said, the follower
    went on walking the duck after its target."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        await _split(duck, t, "a-dot-parked-on")
        said = (await _executor(adapter).run_verb("stop", {})).summary
        assert ASKS["microduck", "laser"] in said, said
        duck.laser = None  # done, as the stop said
        await _frames(t, lambda s: "laser" not in s and "follow" in s)
        assert _legs(t._last_state or {}) == FOLLOWERS, "the follower walks the duck on"
        assert ASKS["microduck", "follow"] in said, said
        duck.follow = None  # and that done as well
        await _frames(t, lambda s: "follow" not in s)
        assert (await _executor(adapter).run_verb("stop", {})).ok
        await adapter.disconnect()


@in_no_time
async def test_a_stop_no_frame_follows_names_every_driver_that_is_on(member: Member) -> None:
    """Laser tracking is on with no dot in sight, and the follower with a target and `[follow] head
    = false`, so while a walk has the legs neither block says a part. The stream ends as the
    pilot's stop goes out, so no frame says which takes the legs once the stop has zeroed the
    twist. The answer named the first block present alone, the laser, and gave its end, and nothing
    of the follower, which is what takes them. It names every block present, with each one's end."""
    async with serving(member.fake()) as robot:
        adapter = await member.connected(robot)
        t = _transport(adapter)
        robot.laser = Chase()  # on, with nothing in sight
        robot.follow = Chase(twist=list(FOLLOWERS))  # a target, and the legs alone
        walking = asyncio.create_task(
            _executor(adapter).run_verb("walk", {"vx": -0.1, "duration_s": 5.0})
        )
        await _frames(t, lambda s: _legs(s) == [-0.1, 0.0, 0.0] and {"laser", "follow"} <= set(s))
        assert not {"walk", "head"} & set((t._last_state or {})["follow"]), t._last_state
        assert robot._stream is not None
        robot._stream.cancel()  # the last frame there will be
        await t.stop()
        said = t.stop_error or ""
        assert t.stop_driven_on and "none has come since the stop" in said, said
        body = member.body.name
        assert "laser and follow are on" in said, said
        assert ASKS[body, "laser"] in said and ASKS[body, "follow"] in said, said
        assert said.count("Ask whoever is with") == 1, said
        walking.cancel()
        with contextlib.suppress(BaseException):
            await walking
        await adapter.disconnect()


def _the_follower_has_a_part(state: dict[str, Any]) -> bool:
    block = state.get("follow")
    return isinstance(block, dict) and (block.get("walk") is True or block.get("head") is True)


def _twists_that_move_after(fake: FakeRobotd, mark: int) -> list[dict[str, Any]]:
    """The `robot.move` notifications that reached `fake` after its first `mark` and ask for one."""
    sent = (n["params"] for n in fake.notifications[mark:] if n["method"] == up.ROBOT_MOVE.name)
    return [twist for twist in sent if any(twist.values())]


@pytest.mark.parametrize("verb", ["go_to", "search_scan"])
@in_no_time
async def test_a_verb_that_steers_ends_where_the_follower_takes_the_duck_in_the_middle(
    verb: str,
) -> None:
    """The follower comes on with a target in the middle of a walk to a ball a metre and a half
    ahead, or of a scan that finds nothing. `go_to` centred the head, which is nobody's, so the
    follower takes it at once and the bearing it steers by is off by what it turned, and the scan's
    stop after each turn zeroes the twist and gives the follower the legs. Each ends there, naming
    the follower and what ends it, and no twist that moves goes out after the frame that showed it
    but the one already on its way: neither turns on over a duck the follower walks."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        seen = _BallAhead(distance_m=1.5) if verb == "go_to" else _NothingThere()
        ex = executor_for(adapter, with_manifest=True, detector=seen)
        going = asyncio.create_task(ex.run_verb(verb, {"target": "ball"}))
        await _frames(t, lambda s: any(_legs(s)) and not _the_follower_has_a_part(s))
        duck.follow = Chase(head=[0.0, 0.1, -0.3, 0.0], twist=list(FOLLOWERS))
        await _frames(t, _the_follower_has_a_part)
        shown = len(duck.notifications)
        ended = await going
        whose, ends = SAYS["microduck", "follow"]
        said = ended.summary
        assert not ended.ok and whose in said and ends in said, said
        assert len(_twists_that_move_after(duck, shown)) <= 1, duck.notifications[shown:]
        await adapter.disconnect()


@pytest.mark.parametrize("driver", DRIVERS)
@in_no_time
async def test_a_robot_met_is_not_promised_a_pause_the_duck_does_not_keep(driver: str) -> None:
    """A robot met over Robot Passport asks this one to hold still. Roboglot runs `stop` for it, and
    its answer goes to the other robot, which plans on it: on a duck that one of its own drivers
    walks it was `ok: stopped, and holding still for 5 s`, over a duck walking on. The pause is
    declined, as it is by a robot that could not stop. Only the handler's own coroutine is run here,
    on the executor's loop, as the handler's thread has it run."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        ex.open_to_peers = True
        courtesy = Courtesy(ex, asyncio.get_running_loop())
        async with driven_by(duck, driver):
            await _frames(t, lambda s: driver in s)
            answer = await courtesy._paused(5)
            assert answer.result == "no" and answer.reason == "it could not stop", answer
        await _frames(t, lambda s: driver not in s)
        assert (await courtesy._paused(5)).result == "ok"
        await adapter.disconnect()


@pytest.mark.parametrize("stays", [True, False], ids=["stays", "goes-again"])
@in_no_time
async def test_go_to_says_the_body_stopped_only_where_it_did(stays: bool) -> None:
    """`go_to` ends at the first twist refused, and said `so the body stopped` whatever the stop it
    then sent had done: of a duck that a dot walked on as it spoke. It says that its walk ended
    there, that its stop went out, and that the duck may still be driving itself, and the reason
    once. Where the dot has gone by the time of the stop, the body did stop."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        ex = _executor(adapter, detector=_BallAhead(distance_m=1.0))
        going = asyncio.create_task(ex.run_verb("go_to", {"target": "ball", "timeout_s": 30}))
        await until_async(lambda: _moves(duck) >= 3, 30.0, what="go_to steering did not happen")
        async with driven_by(duck, "laser"):
            await _frames(t, lambda s: bool((s.get("laser") or {}).get("head")))
            if not stays:
                duck.laser = None
                await _frames(t, lambda s: "laser" not in s)
            ended = await going
        said = ended.summary
        refused = (
            "robotd's laser tracking has the duck: its legs or its head are following a dot on the "
            "floor. "
        )
        so = "its walk ended there" if stays else "the body stopped"
        assert said.startswith(f"go_to: a twist was refused, so {so}: {refused}"), said
        assert said.count("following a dot") == 1, said
        told = "But go_to's stop went out, and the robot may still be driving itself, for the same"
        assert (told in said) is stays and ("stop_driven_on" in ended.data) is stays, said
        await adapter.disconnect()


class _SeenOnce:
    """A detector that sees nothing until `seen` is set, and then a ball in the middle of every
    picture, as a ball beside the dot the head is following is in the middle of the picture."""

    name = "seen_once"

    def __init__(self) -> None:
        self.seen = False

    def detect(self, image: Image.Image) -> list[Detection]:
        return _BallAhead(distance_m=1.0).detect(image) if self.seen else []


@in_no_time
async def test_a_scan_whose_look_was_refused_reports_no_bearing_off_the_driven_head() -> None:
    """`search_scan` centres the head again after each of its turns, and reads the next picture's
    bearings as the duck's. It threw that look's answer away, where the look it opens with ends it,
    so once a dot had the head and the look was refused, a ball in the next picture ended the scan
    as found, dead ahead, over a head turned 34 degrees, and nothing said that the dot had the duck.
    The scan ends on it, with how far it had turned and what has the duck. The dot comes here after
    the scan's first turn, with the duck standing."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        eye = _SeenOnce()
        ex = _executor(adapter, detector=eye)
        send, answers = t.send_intent, []

        async def watched(intent: Intent) -> Any:
            """Put the dot down as the scan is about to centre its head again after its first turn,
            and go on once a frame has shown it."""
            if intent.kind != "look":
                return await send(intent)
            if len(answers) == 1:
                duck.laser = Chase(head=[0.0, 0.2, 0.6, 0.0], twist=[0.0, 0.0, 0.0])
                await _frames(t, lambda s: bool((s.get("laser") or {}).get("head")))
                eye.seen = True
            answers.append(await send(intent))
            return answers[-1]

        t.send_intent = watched  # type: ignore[method-assign]
        scanned = await ex.run_verb("search_scan", {"target": "ball", "max_steps": 3})
        head = (await t.get_state()).extras["head_yaw_deg"]
        assert len(answers) == 2 and head == pytest.approx(math.degrees(0.6), abs=1.0)
        said = scanned.summary
        assert not scanned.ok and said.startswith(
            "search_scan: the look that centres the head was refused, so the scan stopped after 1 "
            "of 3 turns "
        ), said
        assert "robotd's laser tracking has the duck" in said and scanned.data["steps"] == 1, said
        await adapter.disconnect()


async def test_a_go_to_waiting_with_the_duck_stopped_does_not_walk_on_from_a_dot(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """Laser tracking has the legs only while no client is asking for them, and a twist of zero asks
    for nothing (`up.STATE_LASER`). `go_to` sends one when no frame comes for a while, so a dot that
    shows then walks the duck off, and a frame that comes while it does would have had `go_to`
    steer on from wherever the dot had taken the duck, with the dot taking the legs back at every
    zero. The frame that says the dot has the duck holds `go_to` back though it sends nothing, and
    it ends at its next twist, also once the dot has gone again."""
    t = _seeing(robotd)
    await t.connect()
    seeing = asyncio.Event()
    seeing.set()
    see = t.get_frame

    async def gated() -> Image.Image | None:
        await seeing.wait()
        return await see()

    t.get_frame = gated  # type: ignore[method-assign]
    ex = Executor(registry, t, contract=MOVERS.frontmatter, detector=_BallAhead(distance_m=1.0))
    going = asyncio.create_task(ex.run_verb("go_to", {"target": "ball", "timeout_s": 30}))
    try:
        await until_async(lambda: _moves(robotd) >= 3, 30.0, what="go_to steering did not happen")
        mark = len(robotd.notifications)
        seeing.clear()
        zero = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        await until_async(
            lambda: any(n["params"] == zero for n in robotd.notifications[mark:]),
            30.0,
            what="go_to's last re-send, a zero twist, did not happen",
        )
        await _landed(t)
        stopped_at = _moves(robotd)
        _follows_a_dot(robotd)
        await _until(t, lambda s: (s.get("laser") or {}).get("walk") is True)
        _on_its_own_no_more(robotd)  # the dot is gone before go_to's frame comes
        await _until(t, lambda s: "laser" not in s)
        state = await t.get_state()
        assert not going.done() and state.posture == "unknown"
        assert "laser tracking has the duck" in state.extras["move_hold"]
        seeing.set()
        result = await _ended(going, "go_to ending at the twist held back")
    finally:
        await _cancelled(going)
    said = "go_to: a twist was refused, so the body stopped: robotd's laser tracking has the duck"
    assert not result.ok and result.summary.startswith(said), result.summary
    assert "`robotctl laser-track off`" in result.summary
    await _landed(t)
    assert _moves(robotd) == stopped_at, "a robot.move went out after the dot had the duck"
    await t.close()


async def test_stand_up_asks_nothing_of_a_duck_that_gets_up_by_itself(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """In autonomous mode a fallen duck is autod's to get up: it cuts the policy for two seconds so
    that the duck settles, and gives it back for a second try (`up.STATE_AUTONOMOUS`). `stand_up`
    sent its `robot.enable` into that, which gives the policy back while autod still waits with the
    duck limp. It is refused with the mode named, where `has fallen; run stand_up first`, from the
    verbs that need the duck upright, would send the pilot to it."""
    robotd.fallen, robotd.autonomous = True, True
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    ex = Executor(registry, t, contract=MOVERS.frontmatter)
    for verb, params in (("stand_up", {}), ("walk", {"vx": 0.1}), ("gaze", {"direction": "left"})):
        result = await ex.run_verb(verb, params)
        said = result.summary
        assert not result.ok and said.startswith(f"cannot {verb}: "), said
        assert "robotd's autonomous mode is on" in said and "stand_up first" not in said, said
    assert not MOVING_CALLS & set(robotd.methods()), robotd.methods()
    await t.close()


async def test_somebody_holding_the_duck_is_said_before_what_drives_it(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """The one thing a refusal may never leave out is that the legs are in somebody's hands, and
    switching autonomous mode off is no answer to that."""
    robotd.picked_up, robotd.policy, robotd.autonomous = True, "held", True
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    ex = Executor(registry, t, contract=MOVERS.frontmatter)
    for verb, params in (("walk", {"vx": 0.1}), ("gaze", {"direction": "left"}), ("stand_up", {})):
        result = await ex.run_verb(verb, params)
        assert not result.ok and "somebody is holding the duck" in result.summary, result.summary
    ack = await t.send_intent(Intent.move(0.1, 0.0, 0.0))
    assert not ack.accepted and "somebody is holding the duck" in (ack.reason or ""), ack.reason
    assert (await t.get_state()).extras["own_driver"]["name"] == "autonomous", "and the state says"
    await t.close()


@pytest.mark.parametrize(
    "state",
    [
        {"laser": {"camera": "looking at 1 Hz"}},
        {"laser": {"camera": "looking at 15 Hz", "walk": False, "head": None}},
        {"soccer": {"autonomous": False, "phase": "manual", "camera": "", "kicks": 0}},
        {"follow": {"seen": {"duck": 0, "person": 0}}},
        {"autonomous": False, "laser": None, "soccer": None, "follow": None},
    ],
    ids=["no-dot", "dot-not-followed", "soccer-by-hand", "nothing-to-follow", "off-and-said"],
)
async def test_a_mode_that_moves_nothing_takes_nothing_from_roboglot(
    registry: VerbRegistry, robotd: FakeRobotd, state: dict[str, Any]
) -> None:
    """Laser tracking is meant to be left on while somebody drives: with no dot in sight it asks for
    nothing, and the duck does what it was asked to, and the follower with nothing in sight is the
    same (`up.STATE_FOLLOW`). Soccer by hand moves nothing either, the pad does. Reading the mode
    for a driver would refuse every walk for as long as one is on, so only the parts that say the
    robot is driving itself are read, and a duck with a mode on and nothing driving it walks, looks
    and holds its gaze."""
    robotd.extra_state = state
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = 0.0
    assert (await t.get_state()).extras["own_driver"] is None
    ex = Executor(registry, t, contract=GLOT.frontmatter)
    looked = await ex.run_verb("gaze", {"direction": "left"})
    assert looked.ok, looked.summary
    walked = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
    assert walked.ok, walked.summary
    looked = await ex.run_verb("gaze", {"direction": "left"})  # the walk's stop ended the first
    assert looked.ok, looked.summary
    await until_async(
        lambda: _heads(robotd) >= 3, 30.0, what="the gaze going out three more times did not happen"
    )
    assert t._gaze is not None and t.gaze_released is None
    await t.close()


@pytest.mark.parametrize(
    ("state", "said"),
    [
        ({"autonomous": "on"}, 'autonomous is "on"'),
        ({"autonomous": 1}, "autonomous is 1"),
        ({"laser": True}, "laser is true"),
        ({"laser": {"head": {"at": 1}}}, 'laser.head is {"at": 1}'),
        ({"laser": {"walk": 1}}, "laser.walk is 1"),
        ({"soccer": {"autonomous": "true"}}, 'soccer.autonomous is "true"'),
        ({"soccer": ["a ball"] * 100}, 'soccer is ["a ball", '),
        ({"follow": True}, "follow is true"),
        ({"follow": {"head": "yes"}}, 'follow.head is "yes"'),
        ({"follow": 0}, "follow is 0"),
        ({"follow": []}, "follow is []"),
        ({"follow": ""}, 'follow is ""'),
        ({"laser": 0}, "laser is 0"),
        ({"autonomous": 0}, "autonomous is 0"),
        ({"soccer": []}, "soccer is []"),
    ],
)
async def test_a_driver_roboglot_cannot_read_moves_nothing(
    member: Member, robot: FakeRobotd, state: dict[str, Any], said: str
) -> None:
    """A word where robotd writes true, or a block whose shape moved in a release Roboglot has not
    read, may be the duck driving itself. Read for true it would have to be guessed, and for false
    it was a duck nothing drives. It is neither: what moves the robot is refused, with the value
    quoted, cut as every other value a frame carries is. A stop goes out, and its answer leaves open
    what it ended, where it used to say that the robot had stopped. A value Python reads as false,
    a `0`, an empty list or an empty word, is one of them as well: the walk was refused on it, and
    the stop after it waited for nothing and said `stopped`, since it asked whether a driver was on
    by the value's truth."""
    robot.extra_state = state
    adapter = await member.connected(robot)
    t = _transport(adapter)
    whose = {"microduck": "robotd's state frame says ", "standin": "the shim's state frame says "}
    ex = _executor(adapter)
    result = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
    assert not result.ok and whose[member.body.name] + said in result.summary, result.summary
    ack = await t.send_intent(Intent.move(0.1, 0.0, 0.0))
    assert not ack.accepted and said in (ack.reason or ""), ack.reason
    assert len(ack.reason or "") < 1000, len(ack.reason or "")
    stopped = await ex.run_verb("stop", {})
    assert not stopped.ok and said in stopped.summary, stopped.summary
    assert "leaves it open whether" in stopped.summary and "stopped" not in stopped.summary
    assert up.ROBOT_STOP.name in robot.methods()
    assert not MOVING_CALLS & set(robot.methods()), robot.methods()
    may = "may-drive-itself" in (await adapter.get_state()).summary()
    assert may, "and the one line a pilot reads each step leaves it open as well"
    await adapter.disconnect()


#: What a shim of the family may say under `follow`, which nobody has read one send, and what
#: Roboglot makes of each: nothing has the robot, its follower has it, or a value nobody can read
#: leaves it open whether anything has.
SHIM_FOLLOWS: list[tuple[Any, str]] = [
    (False, "free"),
    (None, "free"),
    ({}, "free"),
    ({"camera": "off"}, "free"),
    ({"walk": False, "head": False}, "free"),
    ({"walk": None}, "free"),
    ({"walk": True}, "driven"),
    ({"head": True}, "driven"),
    ({"walk": True, "head": "yes"}, "driven"),
    (True, "open"),
    (1, "open"),
    ("on", "open"),
    ({"walk": "yes"}, "open"),
    ({"head": 1}, "open"),
]


@pytest.mark.parametrize(
    ("value", "verdict"), SHIM_FOLLOWS, ids=[json.dumps(value) for value, _ in SHIM_FOLLOWS]
)
@in_no_time
async def test_what_a_shim_says_of_its_follower_is_read_as_robotds_is(
    value: Any, verdict: str
) -> None:
    """The stand-in's shim says what drives it the way robotd does, and its follower has no `past`,
    so its shim puts no client's twist before it, and where a frame says the follower has a part, a
    walk is refused before anything goes out, and the stop after it says what has the robot. A
    value that is neither a block, true, false nor null leaves it open, and a block with no flag in
    it, or with its flags false or null, is a follower that has nothing, as on a Microduck: the walk
    goes, and the stop, which waits to see, says it stopped."""
    stand_in = next(member for member in MEMBERS if member.body is STAND_IN)
    async with serving(stand_in.fake()) as shim:
        shim.extra_state = {"follow": value}
        adapter = await stand_in.connected(shim)
        t = _transport(adapter)
        ex = _executor(adapter)
        await _frames(t, lambda s: "follow" in s)
        walked = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.3})
        stopped = await ex.run_verb("stop", {})
        moves = _move_calls(shim)
        if verdict == "free":
            assert walked.ok and moves > 0, walked.summary
            assert stopped.ok and stopped.summary == "stopped (velocity zeroed)", stopped.summary
        else:
            whose = "its follower has it" if verdict == "driven" else "which Roboglot cannot read"
            assert not walked.ok and whose in walked.summary, walked.summary
            assert "switch the following off" in walked.summary and moves == 0, walked.summary
            told = whose if verdict == "driven" else "leaves it open whether"
            assert not stopped.ok and told in stopped.summary, stopped.summary
        await adapter.disconnect()


@pytest.mark.parametrize(
    ("state", "told", "goes_past"),
    [
        ({"laser": {"walk": True}}, "laser", True),
        ({"laser": {"walk": True, "head": 1}}, "laser", True),
        ({"laser": {"walk": True}, "soccer": {"autonomous": 1}}, "laser+soccer?", False),
        ({"laser": {"head": True}, "autonomous": "on"}, "autonomous?+laser", False),
        (
            {"laser": {"head": True}, "autonomous": True, "soccer": 1},
            "autonomous+soccer?+laser",
            False,
        ),
        ({"follow": {"head": True}}, "follow", True),
        ({"follow": {"walk": True}, "laser": {"head": True}}, "follow+laser", True),
        ({"follow": {"walk": True}, "laser": {"walk": True, "head": True}}, "follow+laser", True),
        ({"laser": {"walk": True}, "follow": {"head": True}}, "laser+follow", True),
        ({"follow": {"walk": True}, "soccer": {"autonomous": 1}}, "follow+soccer?", False),
        ({"follow": {"head": True}, "autonomous": True}, "autonomous+follow", False),
        ({"follow": {"walk": True}, "autonomous": True}, "follow+autonomous", False),
        (
            {"autonomous": True, "soccer": {"autonomous": True, "walk": True}},
            "soccer+autonomous",
            False,
        ),
        (
            {"autonomous": True, "soccer": {"autonomous": True, "head": True}},
            "autonomous+soccer",
            False,
        ),
        (
            {"soccer": {"autonomous": True, "walk": True}, "follow": {"walk": True}},
            "follow+soccer",
            True,
        ),
        ({"soccer": 1}, "soccer?", False),
    ],
)
def test_of_what_a_frame_says_every_driver_with_a_part_is_told_and_the_least_let_through_goes(
    state: dict[str, Any], told: str, goes_past: bool
) -> None:
    """Where a frame says that more than one of the robot's own drivers has a part of it, the one
    told was the one that lets the least through, and of a dot and the follower the dot, the one
    robotd's loop asks first, though the follower had the legs: done as it said, the duck walked on.
    Each is told now, the one whose twist robotd goes by first, which is the last its loop asks that
    says `walk`, soccer's as well, which has the legs while autonomous mode plays with a ball, and
    the others in the order they are named in. What is refused still goes by the one that lets the
    least through: a value nobody can read and a driver that gives way to nothing let nothing past,
    so neither does a frame that says one of them beside a dot. It is sure where one of them is.
    Another value in the block of a dot that has the duck anyway says nothing more."""
    driver = jsonrpc_unix._own_driver(state)
    assert driver is not None
    names = told.split("+")
    assert driver.name == "+".join(name.removesuffix("?") for name in names)
    unread = sum(name.endswith("?") for name in names)
    assert driver.what.count("which Roboglot cannot read") == unread, driver.what
    assert driver.sure is (unread < len(names))
    assert driver.gives_way is goes_past


def test_an_answer_that_names_more_than_one_driver_says_what_they_share_once() -> None:
    """Each driver is told in its own words and with its own end, as one answer a person reads,
    and what every one of them says is said once: a sentence two share, and the request every end
    opens with. A note that one of them has, as autonomous mode's that a stop does not switch it
    off, comes before the request. What goes past the dot, the ball and the follower names roller
    mode, which does not sit from daemon-v0.25.0 (`up.ROBOT_DO`), and the release, since a duck
    in roller mode sits on one before it."""
    said: dict[str, str] = {}
    for key, value in (
        ("laser", {"head": True}),
        ("soccer", {"autonomous": True}),
        ("autonomous", True),
    ):
        driver = jsonrpc_unix._own_driver({"follow": {"walk": True}, key: value})
        assert driver is not None, key
        said[key] = driver.said
    follower = (
        "robotd's follower has the duck: its legs or its head are following a duck or a person, "
        "and "
    )
    stays = (
        "`sit` halts the duck's legs, though from daemon-v0.25.0 not in roller mode, and a `move` "
        "has them for as long as it lasts"
    )
    configure = (
        "Ask whoever is with the duck to set `[follow] enabled = false` with `sudo robotctl "
        "configure` on it, which needs no restart, and to "
    )
    assert said["laser"] == (
        f"{follower}robotd's laser tracking has the duck: its legs or its head are following a dot "
        f"on the floor. A stop does not end it. {stays}. {configure}take the laser away, or to run "
        "`robotctl laser-track off` on it"
    )
    assert said["soccer"] == (
        f"{follower}robotd is playing soccer by itself: it walks the duck after the ball, turns "
        f"its head and kicks. A stop does not end it. A stop does not end the game. {stays}. "
        f"{configure}run `robotctl soccer off` on it, or to press any button of its gamepad"
    )
    assert said["autonomous"] == (
        f"{follower}robotd's autonomous mode is on: the duck drives itself, its legs and its head, "
        f"and makes way for nobody but a gamepad in use. A stop does not switch it off. "
        f"{configure}run `robotctl autonomous off` on it"
    )
    stand_in = jsonrpc_unix._own_driver(
        {"autonomous": True, "laser": {"head": True}, "follow": {"walk": True}}, body=STAND_IN
    )
    assert stand_in is not None and stand_in.said == (
        "the stand-in's state says its follower has it, with its legs or its head following what "
        "it sees, and the stand-in's own behaviours are on, as its state says (autonomous), so it "
        "drives itself, "
        "and the stand-in's state says laser tracking has it, with its legs or its head following "
        "a dot. "
        "Ask whoever is with the stand-in to switch the following off, and to switch its own "
        "behaviours off, and to take the laser away or to switch the tracking off"
    )


def test_doctor_says_when_one_of_the_robots_own_drivers_has_it() -> None:
    """`doctor` is the checklist's go/no-go gate, and a duck in autonomous mode passed it: standing,
    healthy, every row green, about to walk off as it pleased. The health block names the driver, as
    a warning: the checklist says to abort on that row, which was drawn as plainly as the policy and
    the posture above it. The line a pilot reads each step says it too, as it says a body nobody
    sees fall: it was `posture=standing policy=walk` of a duck on its way out of the room."""
    with on_its_own_loop(FakeRobotd) as fake:
        from roboglot import doctor
        from roboglot_microduck import describe

        def rows() -> dict[str, Any]:
            address = f"tcp://127.0.0.1:{fake.port}"
            report = doctor.probe("microduck:jsonrpc", describe("jsonrpc"), address, None, None)
            assert report.ok and report.error is None, report
            return {row.what.strip(): row for row in report.rows}

        assert "own_driver" not in rows(), "a duck nothing of its own drives has no such row"
        fake.autonomous = True
        row = rows()["own_driver"]
        assert "robotd's autonomous mode is on" in row.value
        assert "`robotctl autonomous off`" in row.value and row.state == "warn"
    state = RobotState(posture="standing", policy="walk")
    assert state.summary() == "posture=standing policy=walk"
    state.extras["own_driver"] = _follows("laser")
    assert state.summary() == (
        "posture=standing policy=walk drives-itself=laser-more-in-extras.own_driver"
    )


@in_no_time
async def test_a_second_call_waits_for_the_one_a_driver_that_came_and_went_held() -> None:
    """Two calls at once from an MCP client. `go_to` waits for a picture while a dot takes the duck
    and goes again, and a `walk` is asked for meanwhile, which would go past a dot. It is refused
    with what the hold is for, since the duck reads as unknown for as long as a verb is held back, a
    stop from beside ends the `go_to`, and the next walk goes out."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        seeing = asyncio.Event()
        seeing.set()
        see = t.get_frame

        async def gated() -> Image.Image | None:
            await seeing.wait()
            return await see()

        t.get_frame = gated  # type: ignore[method-assign]
        ex = _executor(adapter, detector=_BallAhead(distance_m=1.0))
        going = asyncio.create_task(ex.run_verb("go_to", {"target": "ball", "timeout_s": 60}))
        await until_async(lambda: _moves(duck) >= 3, 30.0, what="go_to steering did not happen")
        seeing.clear()
        await _frames(t, lambda s: not any(_legs(s)))  # go_to's zero twist, with no picture
        _follows_a_dot(duck)
        await _frames(t, lambda s: "laser" in s)
        _on_its_own_no_more(duck)
        await _frames(t, lambda s: "laser" not in s)
        await _landed(t)
        sent = _moves(duck)
        second = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
        assert not second.ok and "laser tracking has the duck" in second.summary, second.summary
        assert second.summary.endswith("wait for it to end"), second.summary
        await _landed(t)
        assert _moves(duck) == sent, "nothing went out for either"
        assert (await ex.run_verb("stop", {})).ok, "and no dot has the duck by now"
        seeing.set()
        ended = await going
        assert not ended.ok and "a stop was sent while it ran" in ended.summary, ended.summary
        third = await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})
        assert third.ok, third.summary
        await adapter.disconnect()


@pytest.mark.parametrize("leaves", [False, True], ids=["stays", "leaves"])
@in_no_time
async def test_a_driver_that_comes_before_the_first_twist_lets_none_out(leaves: bool) -> None:
    """The driver takes the duck while `go_to` waits out its centring look, after its precondition,
    and has it still at the first twist: none goes out. One that has gone by then is nothing to
    hold, since nothing of the verb's had walked, and the walk starts on a picture taken after."""
    async with serving(FakeRobotd()) as duck:
        t = _seeing(duck)
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        ex = _executor(adapter, detector=_BallAhead(distance_m=1.0))
        going = asyncio.create_task(ex.run_verb("go_to", {"target": "ball", "timeout_s": 4}))
        await until_async(
            lambda: up.ROBOT_LOOK.name in duck.methods(), 30.0, what="the look did not go out"
        )
        async with driven_by(duck, "laser"):
            await _frames(t, lambda s: "laser" in s)
            if leaves:
                duck.laser = None
                await until_async(lambda: _moves(duck) > 0, 30.0, what="no twist went out")
                assert (await ex.run_verb("stop", {})).ok
            result = await going
        assert leaves or "laser tracking has the duck" in result.summary, result.summary
        await _landed(t)
        assert bool(_moves(duck)) is leaves
        await adapter.disconnect()


@in_no_time
async def test_a_walk_a_driver_took_whose_stop_gets_no_answer_says_both() -> None:
    """The pair: the duck is switched to driving itself, and the stop that follows the refused twist
    is never answered. The result names the driver, and the stop that could not be delivered rather
    than one that the duck took and drove on past."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        walking = asyncio.create_task(ex.run_verb("walk", {"vx": 0.1, "duration_s": 10.0}))
        await until_async(lambda: _moves(duck) >= 3, 30.0, what="the walk starting did not happen")
        duck.unanswered = {up.ROBOT_STOP.name}
        async with driven_by(duck, "autonomous"):
            walked = await walking
        assert not walked.ok and "autonomous mode is on" in walked.summary, walked.summary
        assert "But move's stop could not be delivered" in walked.summary, walked.summary
        assert t.stop_error and not t.stop_driven_on and "stop_driven_on" not in walked.data
        await adapter.disconnect()


@pytest.mark.parametrize("ending", ["abort", "cancel", "pause", "stop", "hang-up"])
@in_no_time
async def test_every_way_out_of_stand_ups_longer_wait_ends_it_at_once(ending: str) -> None:
    """`stand_up`'s wait for all of robotd's tries at a stand-up, ended a moment after its request
    by a heartbeat or a Ctrl-C (the run's abort), by a caller that goes away, by a pause granted
    to a robot met, by a stop from beside it and by the link's end. Each ends it within a poll or
    two, a stop has gone out where there is a link for one, and nothing is left running."""
    async with serving(FakeRobotd(fallen=True)) as duck:
        adapter = await MEMBERS[0].connected(duck)
        ex = _executor(adapter)
        clock = asyncio.get_running_loop()
        standing = asyncio.create_task(ex.run_verb("stand_up", {}))
        await until_async(
            lambda: up.ROBOT_ENABLE.name in duck.methods(), 30.0, what="the request did not go out"
        )
        stops, began = duck.methods().count(up.ROBOT_STOP.name), clock.time()
        if ending == "abort":
            ex.abort.set()
            with pytest.raises(Aborted):
                await standing
        elif ending == "cancel":
            standing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await standing
        elif ending == "pause":
            ex.pause_for(1.0)
            assert not (await standing).ok
        elif ending == "stop":
            assert (await ex.run_verb("stop", {})).ok
            assert "this stopped waiting for it to get up" in (await standing).summary
        else:
            duck.hang_up()
            assert "nothing reports whether it is upright" in (await standing).summary
        assert clock.time() - began <= 2 * STAND_UP_POLL_S, ending
        if ending != "hang-up":
            assert duck.methods().count(up.ROBOT_STOP.name) > stops
        assert not ex._moving and not ex._leashes
        await adapter.disconnect()


@in_no_time
async def test_a_driver_on_a_frame_with_no_safety_moves_nothing_and_is_said_by_the_stop(
    member: Member,
) -> None:
    """A frame that says `autonomous` and carries no `safety` at all, or one that is null: every
    verb that moves the body is refused as on a body nobody can see, a look as on a driven one, and
    the stop goes out and says what the frame says has the robot. Once frames say both again and the
    driver is off, and the robot has been up by robotd's own measure for as long as robotd wants
    where it gives one (`_measured_up`), it walks."""
    async with serving(member.fake()) as robot:
        adapter = await member.connected(robot)
        t = _transport(adapter)
        ex = _executor(adapter)
        whose, _ = SAYS[member.body.name, "autonomous"]
        robot.autonomous = True
        for extra, dropped in (({}, {"safety"}), ({"safety": None}, set())):
            robot.extra_state, robot.drop_state = extra, dropped
            await _frames(
                t, lambda s: s.get("autonomous") is True and not isinstance(s.get("safety"), dict)
            )
            for verb in ("walk", "kick", "sit", "stand_up"):
                result = await ex.run_verb(verb, {})
                assert not result.ok and "nothing is reporting" in result.summary, result.summary
            ack = await asyncio.create_task(t.send_intent(Intent.look(1.0, 0.3, 0.0)))
            assert not ack.accepted
            stopped = await ex.run_verb("stop", {})
            assert not stopped.ok and whose in stopped.summary, stopped.summary
        assert not MOVING_CALLS & set(robot.methods()), robot.methods()
        robot.extra_state, robot.drop_state, robot.autonomous = {}, set(), False
        await _frames(t, lambda s: "autonomous" not in s and isinstance(s.get("safety"), dict))
        await _measured_up(t)
        assert (await ex.run_verb("walk", {"vx": 0.1, "duration_s": 0.2})).ok
        await adapter.disconnect()


@in_no_time
async def test_a_gaze_and_a_walk_at_once_keep_their_own_from_a_dot_and_lose_it_to_a_brain() -> None:
    """A gaze one call holds and a walk another makes, over a dot: the gaze keeps the head and the
    walk the legs, so neither is the dot's and both go on. Autonomous mode then takes both: the walk
    ends at its next twist, the gaze is let go of, and nothing goes out after."""
    async with serving(FakeRobotd()) as duck:
        adapter = await MEMBERS[0].connected(duck)
        t = _transport(adapter)
        ex = _executor(adapter)
        assert (await ex.run_verb("gaze", {"direction": "left"})).ok
        walking = asyncio.create_task(ex.run_verb("walk", {"vx": 0.1, "duration_s": 10.0}))
        await until_async(lambda: _moves(duck) >= 3, 30.0, what="the walk starting did not happen")
        _follows_a_dot(duck)
        await _frames(t, lambda s: "laser" in s)
        heads = _heads(duck)
        await until_async(
            lambda: _heads(duck) >= heads + 3, 30.0, what="the gaze going out again did not happen"
        )
        assert not walking.done() and t._gaze is not None
        duck.laser, duck.autonomous = None, True
        walked = await walking
        assert "autonomous mode is on" in walked.summary, walked.summary
        await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
        await _landed(t)
        sent = len(duck.notifications)
        await asyncio.sleep(3 * SHARED_GAZE_HOLD_S)
        await _landed(t)
        assert len(duck.notifications) == sent, duck.notifications[sent:]
        await adapter.disconnect()


@pytest.mark.parametrize(
    "release", [None, "", "dev", 23, ["0.23.1"], "0.21", "v0.23.1", "0.20.99", "0.21.0-rc.2"]
)
@in_no_time
async def test_a_release_that_cannot_be_told_is_an_older_one(release: Any) -> None:
    """A `hello` that names no release, one that cannot be read and one from before: waited for and
    judged as before, and nothing raises."""
    duck = FakeRobotd()
    duck.daemon_version = release
    async with serving(duck):
        adapter = await MEMBERS[0].connected(duck)
        extras = (await adapter.get_state()).extras
        assert extras["retries_stand_up"] is False and extras["upright"] is None
        assert extras["stand_up_within_s"] is None
        assert (await adapter.health()).ok
        await adapter.disconnect()


@pytest.mark.parametrize(
    ("release", "tier"),
    [("0.20.1", None), ("0.21.0", 0), ("0.24.2", 0), ("0.25.0-rc.1", 0), ("0.25.0", 1)],
)
@in_no_time
async def test_how_long_robotds_tries_can_take_is_read_off_the_release_it_names(
    release: str, tier: int | None
) -> None:
    """How long all of robotd's tries at a stand-up can take is not on the wire, so it comes from
    the release `hello` names (`Body.get_up`): none before the tries came, a walking duck's from
    there, and a roller's from the release that gets a duck on its wheels up with the walking
    gait, which a pre-release of it does not promise."""
    get_up = MICRODUCK.get_up
    assert get_up is not None and get_up.longer is not None
    within_s = None if tier is None else (get_up.within_s, get_up.longer[1])[tier]
    duck = FakeRobotd()
    duck.daemon_version = release
    async with serving(duck):
        adapter = await MEMBERS[0].connected(duck)
        extras = (await adapter.get_state()).extras
        assert extras["stand_up_within_s"] == within_s
        assert extras["retries_stand_up"] is (tier is not None)
        await adapter.disconnect()


# ── a link that fails ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("junk", "answer"),
    [
        ('{{"jsonrpc":"2.0","id":"x","result":1}}', "x"),
        ('{{"jsonrpc":"2.0","id":[{id}],"result":1}}', "list"),
        ('{{"jsonrpc":"2.0","id":true,"result":1}}', "bool"),
        ('{{"jsonrpc":"2.0","id":{id},"error":null,"result":{{"healthy":true}}}}', "null-error"),
        ('{{"jsonrpc":"2.0","id":{id},"error":"boom"}}', "string-error"),
    ],
    ids=["string-id", "list-id", "bool-id", "null-error", "string-error"],
)
async def test_no_one_line_ends_the_link(robotd: FakeRobotd, junk: str, answer: str) -> None:
    """An answer whose `id` was a word or a list raised out of the task that reads robotd's
    socket, and so did an answer to a waiting call whose `error` was not an object, a JSON-RPC
    1.0 peer's null beside its result among them. The task died without a word, and every
    answer after it, the real one right behind the bad line included, waited out its timeout.
    An id Roboglot did not send answers nothing, a null error beside a result is the result,
    and an error that is not an object fails the call it answers, saying what came."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    robotd.junk = [junk.format(id=t._next_id)]
    if answer == "string-error":
        with pytest.raises(TransportError, match="an error Roboglot cannot read: 'boom'"):
            await t.request(up.ROBOT_HEALTH.name)
    else:
        health = await t.request(up.ROBOT_HEALTH.name)
        assert isinstance(health, dict) and health["healthy"] is True
    assert t._pump is not None and not t._pump.done()
    await t.heartbeat()  # and the link still works afterwards
    await t.close()


class _Dropped:
    """The writer of a socket that has dropped, as asyncio leaves it: a line is taken and goes
    nowhere, and waiting for it to drain raises, `ConnectionResetError` on most systems."""

    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        raise ConnectionResetError("Connection lost")

    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


async def test_a_dropped_socket_fails_every_call_the_way_each_promises(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """Waiting for a line to drain into a dropped socket raises the socket's own error, and the
    transport let it out: `heartbeat` raised it where `HeartbeatError` is promised, which is all
    `health()` catches, `send_intent` where an `Ack` is, `get_state` where a state reading
    `unknown` is, and `stop`, which promises never to raise. Out of a verb's stop inside the
    executor's own handler for the verb's failure, it took the whole call with it."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    gone = t._writer
    t._writer = _Dropped()  # type: ignore[assignment]
    t._last_health = None  # so get_state has to ask
    try:
        with pytest.raises(HeartbeatError, match="the link to robotd is gone"):
            await t.heartbeat()
        ack = await t.send_intent(Intent.stop())
        assert not ack.accepted and "the link to robotd is gone" in (ack.reason or "")
        await t.get_state()
        await t.stop()  # must not raise
        assert t.stop_error is not None and "Connection lost" in t.stop_error
        result = await Executor(registry, t, contract=GLOT.frontmatter).run_verb(
            "walk", {"vx": 0.1, "duration_s": 0.3}
        )
        assert not result.ok and "the link to robotd is gone" in result.summary, result.summary
    finally:
        t._writer = gone
        await t.close()


async def test_a_robotd_that_hung_up_is_said_to_have_at_once(robotd: FakeRobotd) -> None:
    """The first call after robotd closed the socket, a stop as often as not, waited out the
    whole timeout for an answer nobody could send, and was then put down to a slow robot. The
    task reading the socket saw the close, and every call after it says so at once, while the
    state stops believing the last frame there will ever be."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", request_timeout_s=60.0)
    await t.connect()
    robotd.hang_up()
    await until_async(
        lambda: t._pump is not None and t._pump.done(),
        30.0,
        what="the reader seeing it did not happen",
    )
    async with asyncio.timeout(t.request_timeout_s / 2):
        await t.stop()
    assert t.stop_error is not None and "robotd closed the connection" in t.stop_error
    state = await t.get_state()
    assert state.posture == "unknown" and "the link to robotd is gone" in (
        state.extras["posture_reason"] or ""
    )
    await t.close()


@pytest.mark.parametrize(
    "answered",
    [
        {"ok": False, "reason": "the policy is not driving"},
        {},
        None,
        {"accepted": "yes"},
        {"ok": True},
    ],
    ids=["renamed", "empty", "null", "not-a-bool", "ok-true"],
)
async def test_an_answer_with_no_accepted_is_not_a_yes(
    member: Member, robot: FakeRobotd, answered: object
) -> None:
    """robotd writes `accepted` on every `IntentResult`, at the floor and at the pin, so an
    answer without it is not one Roboglot has read: a robot newer than the read, which is served
    now, whose result moved. It read as accepted, so a kick the robot refused was reported as a
    kick. It is a refusal now, naming what came back, straight from `send_intent` and from the
    verb that sent it."""
    robot.answers[up.ROBOT_DO.name] = answered
    adapter = await member.connected(robot)
    ack = await adapter.send_intent(Intent.do("kick_left"))
    assert not ack.accepted and "carries no accepted" in (ack.reason or "")
    result = await _executor(adapter).run_verb("kick", {})
    assert not result.ok and "carries no accepted" in result.summary, result.summary
    assert repr(answered)[:20] in result.summary
    await adapter.disconnect()


async def test_a_socket_that_answers_hello_but_not_robot_subscribe_is_not_robotd() -> None:
    """updaterd shares robotd's protocol and answers `hello` with a version of its own, and
    refuses every `robot.*` call by name (`up.OTHER_DAEMONS_ANSWER_HELLO`). An ssh forward to
    its socket passed the handshake, and the refusal of `robot.subscribe` was put down to a
    robotd built from a protocol Roboglot had not read, which sent the reader to upstream's version
    notes when the fix was the socket the forward points at."""
    fake = FakeRobotd(missing=frozenset({up.ROBOT_SUBSCRIBE.name}))
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        with pytest.raises(TransportError) as caught:
            await t.connect()
        said = str(caught.value)
        assert "it is not robotd" in said and up.SOCKET_ROBOTD.name in said, said
        assert up.SOCKET_UPDATERD.name in said and "has not read" not in said, said
    finally:
        await fake.stop()


#: What asyncio's StreamReader takes in a line unless it is told otherwise, 64 KiB.
ASYNCIO_DEFAULT_LIMIT = 2**16


async def test_a_state_frame_longer_than_asyncios_default_line_is_read(
    robotd: FakeRobotd,
) -> None:
    """`robot.state` has grown with every release since API 24, and robotd bounds nothing it
    writes. A line over asyncio's default limit raised out of the pump, which died without a
    word, and every answer after it was a timeout."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    pose = {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}
    count = (READER_LIMIT // 2) // len(json.dumps(pose))
    robotd.extra_state = {"skeleton": [pose] * count}
    assert ASYNCIO_DEFAULT_LIMIT < len(json.dumps(robotd.frame())) < READER_LIMIT
    await until_async(
        lambda: len((t._last_state or {}).get("skeleton") or ()) == count,
        30.0,
        what="a state frame longer than asyncio's default line reaching Roboglot did not happen",
    )
    assert (await t.get_state()).posture == "standing"
    await t.close()


async def test_a_line_over_the_limit_is_skipped_and_the_link_lives(robotd: FakeRobotd) -> None:
    """A line longer than the reader takes is let go of, and the next one is read: the pump
    lives, a request is still answered, and state frames still arrive."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    sent = robotd.frames_sent
    robotd.extra_state = {"skeleton": "x" * (2 * READER_LIMIT)}
    await until_async(
        lambda: robotd.frames_sent >= sent + 2, 30.0, what="two long lines going out did not happen"
    )
    robotd.extra_state = {}
    after = time.monotonic()
    await t.heartbeat()  # answered, so the pump read past both long lines
    await until_async(
        lambda: t._last_state_at is not None and t._last_state_at > after,
        30.0,
        what="a state frame after the long lines did not happen",
    )
    assert t._pump is not None and not t._pump.done()
    assert (await t.get_state()).posture == "standing"
    await t.close()


@pytest.mark.parametrize(
    ("picked_up", "detection"),
    [(False, True), (True, True), (None, False)],
    ids=["reported", "held", "older-than-the-detector"],
)
async def test_the_state_says_whether_the_robot_reports_a_pickup(
    picked_up: bool | None, detection: bool
) -> None:
    """A robotd from before its pick-up detector leaves `safety.picked_up` out, which reads as
    never picked up, so a duck in somebody's hands is sent walks like any other. The version
    cannot say which robot that is, so the state says, from the frame itself."""
    fake = FakeRobotd(picked_up=picked_up, policy="held" if picked_up else "walk")
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        extras = (await t.get_state()).extras
        assert extras["pickup_detection"] is detection
        # a frame without the key says nothing either way, which is not "nobody holds it"
        assert extras["picked_up"] is picked_up
        assert t.safety == {"pickup_detection": detection, "move_hold": None}
        t._last_state_at = None  # a stream that never started says neither
        extras = (await t.get_state()).extras
        assert extras["pickup_detection"] is None and extras["picked_up"] is None
        assert t.safety == {"move_hold": None}
        await t.close()
    finally:
        await fake.stop()


@pytest.mark.parametrize("reports", [True, False], ids=["frames", "older-than-frames"])
async def test_the_state_says_whether_the_robot_reports_its_frames(reports: bool) -> None:
    fake = FakeRobotd(reports_frames=reports)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        assert (await t.get_state()).extras["robotd"]["state_frames"] is reports
        await t.close()
    finally:
        await fake.stop()


@pytest.mark.parametrize(
    ("path", "answers", "recorded"),
    [
        (up.MEDIAD_FRAME_PATH, True, True),
        (up.MEDIAD_FRAME_PATH, False, False),
        ("/x.jpg", True, None),
    ],
    ids=["answered", "silent", "another-camera"],
)
async def test_the_state_says_whether_mediads_frame_answered(
    robotd: FakeRobotd, path: str, answers: bool, recorded: bool | None
) -> None:
    """mediad's `GET /frame` arrived in daemon-v0.13.0, so a robotd the floor serves may have
    nothing there. Roboglot knows only when `--camera-url` asks it, and says so then."""
    t = JsonRpcUnixTransport(
        f"tcp://127.0.0.1:{robotd.port}", camera_url=f"http://127.0.0.1:1{path}"
    )
    picture = Image.new("RGB", (8, 8))

    async def fetch() -> Image.Image:
        if not answers:
            raise OSError("connection refused")
        return picture

    t._fetch_frame = fetch  # type: ignore[method-assign]
    await t.connect()
    assert (await t.get_state()).extras["robotd"]["mediad_frame"] is recorded
    await t.close()


def _probed(**kwargs: Any) -> Any:
    from roboglot import doctor
    from roboglot_microduck import describe

    with on_its_own_loop(FakeRobotd, **kwargs) as fake:
        address = f"tcp://127.0.0.1:{fake.port}"
        report = doctor.probe("microduck:jsonrpc", describe("jsonrpc"), address, None, None)
    assert report.ok and report.error is None, report
    return report


def test_doctor_says_which_robotd_answered_and_what_it_cannot_see() -> None:
    """`doctor` is the hardware checklist's go/no-go gate, so the robot's release, a version
    Roboglot has not read and a robotd with no pick-up detector are on its screen before
    anything moves: a row for the first, advice for the other two."""
    newer = CURRENT_API + 1
    report = _probed(api_version=newer, picked_up=None)
    rows = {row.what: row for row in report.rows}
    release = up.RELEASE.removeprefix("daemon-v")
    assert rows["  robotd"].value == f"{release}, API v{newer}, revision {up.PIN[:7]}"
    assert (rows["  pickup_detection"].value, rows["  pickup_detection"].state) == ("False", "warn")
    advice = "\n".join(report.advisories)
    assert f"API v{newer}" in advice and "newer than" in advice, advice
    assert "nothing on this robot reports when somebody is holding it" in advice

    report = _probed()
    rows = {row.what: row for row in report.rows}
    assert (rows["  pickup_detection"].value, rows["  pickup_detection"].state) == ("True", "plain")
    # what Roboglot holds back for a verb still running, which on doctor's own connection is none
    assert (rows["  move_hold"].value, rows["  move_hold"].state) == ("none", "plain")
    advice = "\n".join(report.advisories)
    assert "API v" not in advice and "holding" not in advice, advice


def test_doctors_row_for_the_peer_shows_its_release_escaped_and_cut_to_one_bound(
    member: Member,
) -> None:
    """The release and the revision a robot's `hello` names went into `doctor`'s row for it
    whole and raw, so one answer could carry a sequence that clears the terminal onto the
    checklist's go/no-go screen, or a line as long as it liked. Both go on as the robot's other
    words do now, escaped and cut to the one bound, on either body, and a real release reads as
    it did."""
    hello: dict[str, Any] = {"api_version": CURRENT_API, "daemon_version": "0.16.1"}
    before = member.body.health_line(hello | {"revision": "d818af5"})
    assert "0.16.1" in before and "revision d818af5" in before, before
    line = member.body.health_line(
        {**hello, "daemon_version": WORDY_REASON, "revision": WORDY_REASON}
    )
    assert "\x1b" not in line and line.count("\\x1b[2J") == 2, line[:80]
    assert len(line) <= len(before) + 2 * jsonrpc_unix.SAID_CHARS, len(line)


# ── the gaze hold, and where the camera points ──────────────────────────────────────────

#: How often a held gaze goes out again in these tests: twenty times as often as on a robot, so a
#: test sees a run of re-sends in the time a robot would send one.
HOLD_S = GAZE_HOLD_S / 20


async def _looked(fake: FakeRobotd, bearing_deg: float = 30.0) -> JsonRpcUnixTransport:
    """A transport connected to `fake` that has looked `bearing_deg` to the left, as `gaze` does,
    and whose hold has gone out again at least once since. The fake does not glance, so there is
    no glance for the hold to wait out before it judges what the head shows."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = 0.0
    rad = math.radians(bearing_deg)
    assert (await t.send_intent(Intent.look(math.cos(rad), math.sin(rad), 0.0))).accepted
    sent = _heads(fake)
    await until_async(
        lambda: _heads(fake) > sent, 30.0, what="the held gaze going out again did not happen"
    )
    return t


async def _nothing_more_goes_out(t: JsonRpcUnixTransport, fake: FakeRobotd) -> None:
    """Wait ten hold periods, and check that no `robot.head` reached the fake in them."""
    await _landed(t)
    sent = _heads(fake)
    await asyncio.sleep(10 * HOLD_S)
    await _landed(t)
    assert _heads(fake) == sent, "robot.head kept going out"


async def test_a_gaze_is_sent_again_until_something_ends_it(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """Since daemon-v0.16.1 robotd glances around on its own once two seconds have passed since
    anybody last steered the head and it has then counted the duck still for two more
    (`up.IDLE_HEAD`), so one `robot.look` no longer holds a gaze, and a pilot's `observe` after
    its `gaze` could be taken from a head looking somewhere else. The head the look answered with
    goes back as `robot.head`, as upstream says to, at half robotd's wait, and the state says
    what is held."""
    assert JsonRpcUnixTransport().gaze_hold_s == GAZE_HOLD_S == up.IDLE_AFTER_S / 2
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    result = await Executor(registry, t, contract=GLOT.frontmatter).run_verb(
        "gaze", {"direction": "left"}
    )
    assert result.ok, result.summary
    answered = dict(zip(HEAD, robotd.head, strict=True))
    await until_async(
        lambda: _heads(robotd) >= 3, 30.0, what="the gaze going out three more times did not happen"
    )
    sent = [n["params"] for n in robotd.notifications if n["method"] == up.ROBOT_HEAD.name]
    assert all(params == answered for params in sent), sent
    state = await t.get_state()
    assert state.extras["gaze_hold"] == {"head": answered, "every_s": HOLD_S, "paused": None}
    assert state.extras["gaze_released"] is None and robotd.rejected == []
    await t.close()


@pytest.mark.parametrize(
    ("api", "every_s"),
    [
        (50, 1.0),  # daemon-v0.18.8, the pin before this one
        (up.CLIENT_HEAD_SINCE_API - 1, 1.0),
        (up.CLIENT_HEAD_SINCE_API, 0.5),
        (CURRENT_API, 0.5),
    ],
)
async def test_a_gaze_is_held_twice_as_often_against_a_robotd_whose_drivers_take_the_head(
    api: int, every_s: float
) -> None:
    """From API 52 robotd's laser tracking, and soccer after it, take the head from a client whose
    last word on it is a second old (`up.CLIENT_HEAD`), and the hold sent one a second, half of the
    two seconds robotd waits before it glances. So a gaze was its own only until the next re-send
    came a moment late. It goes out every half second there, and a robotd from before either
    driver is sent it once a second, as it was, by the same transport connected again."""
    fake = FakeRobotd(api_version=CURRENT_API)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        await t.connect()
        assert t.gaze_hold_s == SHARED_GAZE_HOLD_S == 0.5
        await t.close()
        fake.api_version = api
        await t.connect()
        assert t.gaze_hold_s == every_s
        assert (await t.send_intent(Intent.look(1.0, 0.3, 0.0))).accepted
        assert (await t.get_state()).extras["gaze_hold"]["every_s"] == every_s
        await t.close()

        quicker = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}", gaze_hold_s=HOLD_S)
        await quicker.connect()
        assert quicker.gaze_hold_s == HOLD_S, "a caller that asked for more often gets it"
        await quicker.close()
    finally:
        await fake.stop()


class _LateLink:
    """A transport's socket with `fake` at the other end of it and no machine in between: each line
    is in the fake's hands, in the order written, as long after it was written as the next of
    `late_s`, on the loop's own clock."""

    def __init__(self, fake: FakeRobotd, late_s: Iterator[float]) -> None:
        self.fake, self.late_s = fake, late_s
        self.landed: list[str] = []

    def write(self, data: bytes) -> None:
        line = json.loads(data)
        asyncio.get_running_loop().call_later(next(self.late_s), self._land, line)

    def _land(self, line: dict[str, Any]) -> None:
        self.landed.append(line["method"])
        self.fake._take(line["method"], line["params"])

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        return None


def test_a_held_gaze_keeps_the_head_from_a_dot_over_a_link_that_is_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """robotd gives the head to the dot it follows once a client's last head command is a second
    old. The hold re-sent its gaze every second, so each one landed as the one before it ran out
    and the head swung over to the dot whenever a link was a moment late: here every other
    line is held up for nine tenths of the time between two. Half a second apart they still land
    inside the second, and the head stays where the pilot pointed it for as long as somebody walks
    the duck past the dot. Nothing here waits on the machine: the loop's clock, the transport's and
    the fake's are the one the test moves, and the rule is the fake's own, robotd's
    (`FakeRobotd._driven`)."""
    with asyncio.Runner(loop_factory=SteppedLoop) as runner:
        runner.run(_gaze_against_a_dot(monkeypatch))


async def _gaze_against_a_dot(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, SteppedLoop)
    monkeypatch.setattr(jsonrpc_unix, "time", SimpleNamespace(monotonic=loop.time))
    fake = FakeRobotd()
    fake.clock = loop.time
    t = JsonRpcUnixTransport("tcp://127.0.0.1:1")
    answers = {
        up.HELLO.name: {"api_version": CURRENT_API, "daemon_version": None, "revision": None},
        up.ROBOT_SUBSCRIBE.name: {"accepted": True, "skills": STOCK_SKILLS},
        up.ROBOT_STOP.name: {"accepted": True},
    }

    async def answered(method: str, _params: dict[str, Any] | None = None) -> Any:
        return answers[method]

    t.request = answered  # type: ignore[method-assign]
    t._took_state(fake.frame()["params"])
    await t._handshake()
    link = _LateLink(fake, itertools.cycle((0.9 * SHARED_GAZE_HOLD_S, 0.0)))
    t._writer = link  # type: ignore[assignment]

    gaze = (0.0, 0.1, 0.5, 0.0)  # where the robot.look that has just landed turned the head
    fake._head_to(list(gaze))
    t._hold(gaze)
    await loop.turns()  # the hold waits from now
    _follows_a_dot(fake)
    for _tick in range(100):  # ten seconds, with a frame every tenth of one
        loop.now = round(loop.now + 0.1, 3)
        await loop.turns()
        # somebody walks the duck, so what is left for the dot to take is the head
        fake._take(up.ROBOT_MOVE.name, {"vx": 0.1}, client="padd")
        frame = fake.frame()["params"]
        t._took_state(frame)
        assert frame["head"] == pytest.approx(gaze), (loop.now, frame["laser"])
    assert t._gaze is not None and t.gaze_released is None, t.gaze_released
    assert link.landed.count(up.ROBOT_HEAD.name) >= 19, link.landed

    stopping = asyncio.ensure_future(t.stop())  # which waits for the frames that say what it ended
    for _frame in range(STOP_SHOWN_FRAMES):
        await loop.turns()
        t._took_state(fake.frame()["params"])
    await stopping
    loop.now += up.CLIENT_HEAD_S  # and once nothing holds it, the dot has the head in a second
    await loop.turns()
    fake._take(up.ROBOT_MOVE.name, {"vx": 0.1}, client="padd")
    assert fake.frame()["params"]["laser"]["head"] is True
    await t.close()


async def test_a_later_look_replaces_the_held_gaze(robotd: FakeRobotd) -> None:
    """A hold that went on sending the head of the look before would pull the head back from
    the one after, so the old hold ends before the new look goes out, and every `robot.head`
    after it is the new head."""
    t = await _looked(robotd, 30.0)
    before = dict(zip(HEAD, robotd.head, strict=True))
    rad = math.radians(-30.0)
    assert (await t.send_intent(Intent.look(math.cos(rad), math.sin(rad), 0.0))).accepted
    after = dict(zip(HEAD, robotd.head, strict=True))
    assert after != before
    at = robotd.looked_at[-1]

    def later() -> list[Any]:
        heads = robotd.notifications[at:]
        return [n["params"] for n in heads if n["method"] == up.ROBOT_HEAD.name]

    await until_async(
        lambda: len(later()) >= 3, 30.0, what="the new gaze going out three times did not happen"
    )
    assert all(params == after for params in later()), later()
    await t.close()


@pytest.mark.parametrize("how", ["stop()", "stop intent", "stop verb"])
async def test_a_stop_ends_the_held_gaze(
    registry: VerbRegistry, robotd: FakeRobotd, how: str
) -> None:
    """The `stop` verb is what the pilot is told to reach for when anything looks wrong, and the
    heartbeat sends the same stop when the link is in doubt. A hold that went on pulling the
    head back every second after either would be Roboglot still steering the robot."""
    t = await _looked(robotd)
    if how == "stop()":
        await t.stop()
    elif how == "stop intent":
        assert (await t.send_intent(Intent.stop())).accepted
    else:
        assert (await Executor(registry, t, contract=GLOT.frontmatter).run_verb("stop", {})).ok
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None and extras["gaze_released"] == "stopped"
    await _nothing_more_goes_out(t, robotd)
    await t.close()


def _gaze_tasks() -> list[asyncio.Task[Any]]:
    """Every hold still running on this loop, found by the name `_hold` gives its task rather
    than through the transport, which is what loses track of one."""
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == "roboglot-jsonrpc-gaze" and not task.done()
    ]


async def test_two_looks_at_once_leave_one_hold_and_a_stop_ends_it(robotd: FakeRobotd) -> None:
    """Every call a pilot makes over MCP runs as a task of its own, and nothing makes one wait
    for another, so a `gaze` and a `go_to` sent together are two looks waiting on their answers
    at once. Each ended the hold before it went out, when there was none yet to end, and each
    answer then started one. The transport kept only the second, so the first went on sending
    its head every period after every stop, with nothing able to reach it and the state saying
    no gaze was held. Only the newest look holds, the one robotd took last, and a stop ends it."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = 0.0
    looks = (Intent.look(1.0, 0.5, 0.0), Intent.look(1.0, -0.5, 0.0))
    acks = await asyncio.gather(*(t.send_intent(look) for look in looks))
    assert all(ack.accepted for ack in acks), acks
    newest = dict(zip(HEAD, robotd.head, strict=True))  # robotd took the second look last
    await until_async(
        lambda: _heads(robotd) >= 3, 30.0, what="the held gaze going out three times did not happen"
    )
    sent = [n["params"] for n in robotd.notifications if n["method"] == up.ROBOT_HEAD.name]
    assert all(params == newest for params in sent), sent
    assert len(_gaze_tasks()) == 1
    await t.stop()
    await _nothing_more_goes_out(t, robotd)
    assert _gaze_tasks() == []
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None and extras["gaze_released"] == "stopped"
    await t.close()


@pytest.mark.parametrize("how", ["stop()", "stop intent"])
async def test_a_look_still_waiting_on_its_answer_when_a_stop_comes_holds_nothing(
    robotd: FakeRobotd, how: str
) -> None:
    """A look's answer can come back after a stop that went out behind it: the pilot's `stop`
    sent beside a `gaze`, or a stop while a slow link holds the look's answer up. The hold used
    to start from that answer, so `robot.head` went out every period after the stop that was to
    end it. A look whose answer comes after a stop starts no hold."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = 0.0
    robotd.link.clear()  # robotd reads nothing more for now, so the look waits on its answer
    look = asyncio.create_task(t.send_intent(Intent.look(1.0, 0.5, 0.0)))
    await until_async(
        lambda: len(t._pending) == 1, 30.0, what="the look on the wire did not happen"
    )
    stopping = t.stop() if how == "stop()" else t.send_intent(Intent.stop())
    stop = asyncio.ensure_future(stopping)
    await until_async(
        lambda: len(t._pending) == 2, 30.0, what="the stop on the wire behind it did not happen"
    )
    robotd.link.set()  # robotd takes both in the order sent, and answers the look first
    assert (await look).accepted
    await stop
    arrived = [method for _, method in robotd.arrived]
    assert arrived[-2:] == [up.ROBOT_LOOK.name, up.ROBOT_STOP.name], arrived
    await _nothing_more_goes_out(t, robotd)
    assert _heads(robotd) == 0 and _gaze_tasks() == []
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None and extras["gaze_released"] == "stopped"
    await t.close()


async def test_a_look_answered_while_the_connection_closes_holds_nothing(
    robotd: FakeRobotd, caplog: pytest.LogCaptureFixture
) -> None:
    """`close()` ends the hold first, while the socket is still open, so that no hold wakes to a
    writer that is gone and warns about a link nobody broke. A look whose answer landed while
    `close()` was still shutting the rest down started a hold all the same, after it, and that
    hold's first `robot.head` met the closed writer and warned exactly that."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = 0.0
    robotd.link.clear()
    look = asyncio.create_task(t.send_intent(Intent.look(1.0, 0.5, 0.0)))
    await until_async(
        lambda: len(t._pending) == 1, 30.0, what="the look on the wire did not happen"
    )

    async def camera() -> None:
        # a camera that takes until the look has its answer to shut down, so that the answer
        # lands while `close()` is still at work
        try:
            await asyncio.Event().wait()
        finally:
            await look

    t._camera_task = asyncio.create_task(camera())
    await asyncio.sleep(0)
    robotd.link.set()
    with caplog.at_level(logging.WARNING, logger=jsonrpc_unix.log.name):
        await t.close()
        assert (await look).accepted
        await asyncio.sleep(10 * HOLD_S)
    assert t._gaze is None and _gaze_tasks() == []
    assert t.gaze_released == "the connection was closed"
    assert "gaze hold" not in caplog.text, caplog.text


def _pick_up(fake: FakeRobotd, held: bool) -> None:
    fake.picked_up, fake.policy = held, "held" if held else "walk"


def _go_limp(fake: FakeRobotd, limp: bool) -> None:
    fake.limp = limp


def _fall(fake: FakeRobotd, fallen: bool) -> None:
    fake.fallen = fallen


def _kick(fake: FakeRobotd, kicking: bool) -> None:
    fake.policy = "kick_left" if kicking else "walk"  # one of the robot's own skills


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_pick_up, "somebody is holding the duck"),
        (_go_limp, "safety.limp"),
        (_fall, "the duck has fallen"),
        (_kick, "'kick_left'"),
    ],
    ids=["picked-up", "limp", "fallen", "off-the-allowlist"],
)
async def test_a_held_gaze_waits_while_the_duck_is_not_standing_or_sitting(
    robotd: FakeRobotd, change: Callable[[FakeRobotd, bool], None], said: str
) -> None:
    """Roboglot moves nothing of a duck it cannot vouch for, and the head is part of it, so no
    `robot.head` goes out while the duck is in somebody's hands, limp, fallen or on a label
    other than `walk`, `stand` or `sit`. Those pass, so the hold waits rather than ends, and the
    head goes out again once the duck stands."""
    t = await _looked(robotd)
    change(robotd, True)
    await until_async(
        lambda: t._read().posture not in ("standing", "sitting"),
        30.0,
        what="the change did not happen",
    )
    await _nothing_more_goes_out(t, robotd)
    hold = (await t.get_state()).extras["gaze_hold"]
    assert hold is not None and said in (hold["paused"] or ""), hold

    change(robotd, False)
    await until_async(
        lambda: t._read().posture == "standing", 30.0, what="the duck standing again did not happen"
    )
    sent = _heads(robotd)
    await until_async(
        lambda: _heads(robotd) > sent, 30.0, what="the held gaze going out again did not happen"
    )
    assert (await t.get_state()).extras["gaze_hold"]["paused"] is None
    await t.close()


async def test_a_head_somebody_else_steers_is_let_go_of(robotd: FakeRobotd) -> None:
    """`robot.state.head` is the head slot every client writes, a gamepad posing the head among
    them, ten times a second. Pulling it back every second would be the fight upstream's own idle
    wait exists to spare such a client, so once the head moves away from the held one, the hold
    lets go and says why. robotd smooths a new head in over several frames, and so does the fake
    here."""
    robotd.head_alpha = 0.5
    t = await _looked(robotd, 30.0)
    robotd.steering = [0.0, 0.0, math.radians(-40.0), 0.0]  # a pad turns the head the other way
    await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None
    released = extras["gaze_released"] or ""
    assert released.startswith("overridden: robot.state.head went from"), released
    assert "another client is steering the head" in released
    await _nothing_more_goes_out(t, robotd)
    await t.close()


@pytest.mark.parametrize("driver", DRIVERS)
async def test_a_gaze_is_let_go_of_once_one_of_the_robots_own_drivers_has_the_duck(
    robotd: FakeRobotd, driver: str
) -> None:
    """A held gaze went out on against whatever had the duck. autod writes the head fifty times a
    second, so the head twitched back to the gaze at every re-send, and a dot that walks the duck
    off takes the head as soon as a re-send is late. The hold let go only where
    `robot.state.head` moved off the gaze, and then said that another client was steering the head,
    which sent whoever read it looking for a second program. It ends at the frame that says what
    has the duck, says which that is, and sends the head nothing more."""
    t = await _looked(robotd)
    DRIVERS[driver](robotd)
    await _until(t, lambda s: driver in s)
    await _landed(t)
    sent = _heads(robotd)
    await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None
    released = extras["gaze_released"] or ""
    assert released.startswith(f"overridden: {SAYS['microduck', driver][0]}"), released
    await _nothing_more_goes_out(t, robotd)
    assert _heads(robotd) == sent, "a robot.head went out after robotd said whose the duck is"
    await t.close()


@pytest.mark.parametrize(("release", "named"), [("0.18.8", True), ("0.18.7", False)])
async def test_a_gaze_an_emotion_may_have_taken_says_so_where_one_can_play(
    robotd: FakeRobotd, release: str, named: bool
) -> None:
    """An emotion has the head while it plays and nothing in the state says one is, so a gaze let
    go during one said another client was steering the head, which sent whoever read it looking
    for a second program. Only a robotd from the release that plays them names it."""
    robotd.daemon_version = release
    robotd.head_alpha = 0.5
    t = await _looked(robotd, 30.0)
    robotd.steering = [0.0, 0.0, math.radians(-40.0), 0.0]
    await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
    released = (await t.get_state()).extras["gaze_released"] or ""
    assert "another client is steering the head" in released
    assert ("an emotion is playing" in released) is named, released
    assert "or robotd is not taking Roboglot's robot.head" in released
    await t.close()


async def test_a_head_held_still_off_the_gaze_is_somebody_elses(robotd: FakeRobotd) -> None:
    """robotd's smoothing is a setting, and at 1 it passes every head straight through. A gamepad
    posing the head sends its pose at least ten times a second, so Roboglot's re-send has the slot
    only until the pad's next one, and long before the hold looks again the head is back on the
    pad's pose: the two frames it reads then show the same head. The hold let go only of a head
    moving away from the held one, so it went on pulling the head toward the gaze every period
    for as long as the pad held it. With Roboglot alone robotd closes the head on the held one
    every frame, so a head off it that comes no closer is somebody else's.

    The fake's pad writes the slot before every frame, which is what the frames a robot's hold
    reads a period after its re-send show, and it takes the slot while the hold still waits out
    the fade after the look, so no frame the hold judges shows the head on its way anywhere."""
    robotd.head_alpha = 1.0  # robotd passes the head slot straight through
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = 10 * HOLD_S
    rad = math.radians(30.0)
    assert (await t.send_intent(Intent.look(math.cos(rad), math.sin(rad), 0.0))).accepted
    robotd.steering = [0.0, 0.0, math.radians(-20.0), 0.0]  # a pad holds the head to the right
    await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None
    released = extras["gaze_released"] or ""
    assert released.startswith("overridden: robot.state.head came no closer to"), released
    assert "another client is steering the head" in released
    await _nothing_more_goes_out(t, robotd)
    await t.close()


async def _waiting(t: JsonRpcUnixTransport, fake: FakeRobotd, change: Any) -> Any:
    """Let the hold judge the head once, then make `change` to the duck and wait for the hold to
    wait on it, and hand back the gaze held."""
    gaze = t._gaze
    assert gaze is not None
    judged = gaze.since + t.head_fade_s + 3 * t.gaze_hold_s
    await until_async(
        lambda: time.monotonic() > judged, 30.0, what="the hold judging the head did not happen"
    )
    change(fake, True)
    await until_async(lambda: gaze.paused is not None, 30.0, what="the hold waiting did not happen")
    return gaze


async def _past_robotds_wait() -> None:
    """Wait twice robotd's IDLE_AFTER, as the test has set it, from now. A frame read later than
    that since the hold last sent the head shows no glance only if the frames the hold read in
    between say so."""
    waited = time.monotonic()
    await until_async(
        lambda: time.monotonic() > waited + 2 * up.IDLE_AFTER_S,
        30.0,
        what="robotd's wait did not happen",
    )


@pytest.mark.parametrize("change", [_pick_up, _go_limp, _kick], ids=["held", "limp", "kicking"])
async def test_a_head_turned_while_the_hold_waits_is_not_taken_back(
    robotd: FakeRobotd,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[FakeRobotd, bool], None],
) -> None:
    """Nothing goes out while the duck is held, limp or in a skill, and the hold takes up again
    once it stands. Somebody holding the duck can turn its head meanwhile: padd centres it with
    one `robot.head` as it leaves its head mode, and `robotctl` turns it once. The hold sent its
    own head straight back as the duck stood, and judged nothing for a fade and a period after,
    so it never saw the other head. robotd does not count a duck still in any of those three,
    and glances only at one it has counted still for IDLE_AFTER (`up.IDLE_HEAD`), so a head
    that moved off the held one while the hold waited is somebody else's however long the wait,
    and the hold lets it have it rather than turn it back. robotd's wait is set to twenty hold
    periods here, and the head turns after twice that, when only the frames read while the hold
    waits can say that robotd has not glanced."""
    monkeypatch.setattr(up, "IDLE_AFTER_S", 20 * HOLD_S)
    robotd.head_alpha = 0.5  # robotd smooths a new head in over several frames
    t = await _looked(robotd, 30.0)
    await _waiting(t, robotd, change)
    await _past_robotds_wait()
    sent = _heads(robotd)
    robotd.head = [0.0, 0.0, 0.0, 0.0]  # one robot.head from another client: the head centred
    await _until(t, lambda s: abs(s["head"][HEAD.index("head_yaw")]) < math.radians(1.0))
    change(robotd, False)
    await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
    assert _heads(robotd) == sent, "the held head went out over the other client's"
    released = t.gaze_released or ""
    assert released.startswith("overridden: robot.state.head"), released
    await _nothing_more_goes_out(t, robotd)
    await t.close()


async def test_a_head_turned_while_the_duck_is_briefly_down_is_not_taken_back(
    robotd: FakeRobotd, monkeypatch: pytest.MonkeyPatch
) -> None:
    """robotd may glance at a duck on the floor, which its policy goes on driving outside
    robotd's limp-fall sequence (`up.FALLEN_IS_A_REPORT`), but only once nobody has steered the
    head for IDLE_AFTER and it has then counted the duck still for IDLE_AFTER more
    (`up.IDLE_HEAD`). So no frame read within IDLE_AFTER of the hold's last `robot.head` can show
    a glance, and a head off the held one in such a frame is somebody else's, fallen duck or not.
    robotd's wait is set long here, so that every frame of this fall is read within it on a
    loaded machine too."""
    monkeypatch.setattr(up, "IDLE_AFTER_S", 200 * HOLD_S)
    robotd.head_alpha = 0.5
    t = await _looked(robotd, 30.0)
    await _waiting(t, robotd, _fall)
    sent = _heads(robotd)
    robotd.head = [0.0, 0.0, 0.0, 0.0]  # one robot.head from another client: the head centred
    await until_async(lambda: t._gaze is None, 30.0, what="the hold letting go did not happen")
    assert _heads(robotd) == sent, "the held head went out over the other client's"
    released = t.gaze_released or ""
    assert released.startswith("overridden: robot.state.head"), released
    _fall(robotd, False)
    await _nothing_more_goes_out(t, robotd)
    await t.close()


@pytest.mark.parametrize(
    ("change", "idle_after_s"),
    [(_fall, 20 * HOLD_S), (_pick_up, HOLD_S / 4)],
    ids=["fallen", "seen-too-far-apart"],
)
async def test_a_pause_robotd_may_have_glanced_in_is_not_judged_as_it_ends(
    robotd: FakeRobotd,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[FakeRobotd, bool], None],
    idle_after_s: float,
) -> None:
    """Outside robotd's limp-fall sequence, its policy goes on driving a duck on the floor
    (`up.FALLEN_IS_A_REPORT`), and nothing in such a fallen duck's frame stops robotd counting it
    still, so once IDLE_AFTER has passed since the hold's last `robot.head` it may glance at one.
    Nor can frames read further apart than IDLE_AFTER rule a glance out between them, whatever
    each says, since a whole IDLE_AFTER of a still duck fits in. A head off the held one after
    such a pause may be robotd's own, so the hold sends its head again as before and judges
    nothing until a glance it lets go of has faded. robotd's wait is set to twenty hold periods
    for the fall, which the head turns well after, and to less than the time between two frames
    for the duck held."""
    monkeypatch.setattr(up, "IDLE_AFTER_S", idle_after_s)
    robotd.head_alpha = 0.5
    t = await _looked(robotd, 30.0)
    gaze = await _waiting(t, robotd, change)
    await _past_robotds_wait()
    sent = _heads(robotd)
    robotd.head = [0.0, 0.0, 0.0, 0.0]  # off the held head, as a glance puts it
    await _until(t, lambda s: abs(s["head"][HEAD.index("head_yaw")]) < math.radians(1.0))
    change(robotd, False)
    await until_async(
        lambda: _heads(robotd) > sent, 30.0, what="the held gaze going out again did not happen"
    )
    reads = t._frames_read
    await until_async(
        lambda: t._frames_read >= reads + 5, 30.0, what="five more state frames did not happen"
    )
    assert t._gaze is gaze and t.gaze_released is None, t.gaze_released
    await t.close()


@pytest.mark.parametrize("pause", [False, True], ids=["held", "held-across-a-pause"])
async def test_a_head_still_closing_on_the_held_one_is_not_somebody_elses(
    robotd: FakeRobotd, pause: bool
) -> None:
    """robotd's smoothing is a setting, and a robot set to smooth slowly shows a head that is
    not yet the held one for many frames after the look. It closes on it every frame, which no
    other client's head does, so the hold keeps it, and keeps it across a pause in which the
    head went on closing in while nothing went out."""
    robotd.head_alpha = 0.1
    t = await _looked(robotd, 30.0)
    if pause:
        gaze = await _waiting(t, robotd, _pick_up)
        reads = t._frames_read
        await until_async(
            lambda: t._frames_read >= reads + 3,
            30.0,
            what="three frames while it waits did not happen",
        )
        _pick_up(robotd, False)
        await until_async(
            lambda: gaze.paused is None, 30.0, what="the hold taking up again did not happen"
        )
    reads = t._frames_read
    await until_async(
        lambda: t._frames_read >= reads + 10, 30.0, what="ten more state frames did not happen"
    )
    held = dict(zip(HEAD, robotd.head, strict=True))
    assert robotd.shown != robotd.head, "the fake's head reached the held one, proving nothing"
    assert t._gaze is not None and t.gaze_released is None, t.gaze_released
    assert (await t.get_state()).extras["gaze_hold"]["head"] == held
    await t.close()


@pytest.mark.parametrize(
    "failure",
    [ConnectionResetError("Connection lost"), TransportError("not connected")],
    ids=["socket-died", "writer-gone"],
)
async def test_a_link_that_fails_under_the_hold_ends_it_quietly(
    robotd: FakeRobotd, failure: Exception
) -> None:
    """A `robot.head` that cannot be written ends the hold, and not with an exception nobody
    reads: a socket that died raises `ConnectionResetError` out of the drain rather than
    `TransportError`. The heartbeat answers for the link, and the state stops saying a gaze is
    held."""
    t = await _looked(robotd)
    task = t._gaze_task
    assert task is not None

    async def broken(method: str, params: dict[str, Any]) -> None:
        raise failure

    t.notify = broken  # type: ignore[method-assign]
    await until_async(task.done, 30.0, what="the hold ending did not happen")
    assert not task.cancelled() and task.exception() is None
    extras = (await t.get_state()).extras
    assert extras["gaze_hold"] is None
    assert str(failure) in (extras["gaze_released"] or ""), extras["gaze_released"]
    await t.close()


async def test_closing_the_connection_ends_the_held_gaze(robotd: FakeRobotd) -> None:
    t = await _looked(robotd)
    task = t._gaze_task
    await t.close()
    assert task is not None and task.cancelled()
    assert t._gaze is None and t._gaze_task is None
    assert t.gaze_released == "the connection was closed"


@pytest.mark.parametrize(
    "answered",
    [
        NO_HEAD,
        [0.0, 0.0, 0.5, 0.0],
        {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.5},
        {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.5, "head_roll": 0.0, "eye": 0.0},
        {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": "0.5", "head_roll": 0.0},
        {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": True, "head_roll": 0.0},
        {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": math.inf, "head_roll": 0.0},
    ],
    ids=["absent", "a-list", "three-joints", "a-fifth-joint", "a-string", "a-bool", "infinite"],
)
async def test_a_look_answered_with_no_head_to_send_back_holds_nothing(
    robotd: FakeRobotd, answered: Any
) -> None:
    """The hold sends `LookResult.head` back as it came, and `HeadParams` sets a joint it is not
    sent to 0, so only exactly its four joints, each a number, are held. Anything else would be
    a joint zeroed or guessed on every re-send, and no hold beats that."""
    robotd.look_head = answered
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    assert (await t.send_intent(Intent.look(1.0, 0.5, 0.0))).accepted
    await _nothing_more_goes_out(t, robotd)
    assert _heads(robotd) == 0 and t._gaze is None
    assert (await t.get_state()).extras["gaze_hold"] is None
    await t.close()


async def test_a_dry_run_holds_no_gaze(registry: VerbRegistry, robotd: FakeRobotd) -> None:
    """A dry run sends nothing, and the hold starts only from a look robotd answered, so a dry
    run's `gaze` leaves nothing behind that goes on sending."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    ex = Executor(registry, t, contract=GLOT.frontmatter, dry_run=True)
    result = await ex.run_verb("gaze", {"direction": "left"})
    assert result.ok and result.data.get("dry_run") is True
    await _nothing_more_goes_out(t, robotd)
    assert _heads(robotd) == 0 and up.ROBOT_LOOK.name not in [r["method"] for r in robotd.requests]
    await t.close()


@pytest.mark.parametrize(
    ("yaw_deg", "pitch_deg"), [(30.0, 0.0), (-45.0, 0.0), (0.0, 14.0), (20.0, -10.0)]
)
async def test_the_state_says_where_the_camera_points(
    robotd: FakeRobotd, yaw_deg: float, pitch_deg: float
) -> None:
    """`head_yaw_deg` says where the head points, and a head sweep (`search_scan`) starts from it.
    The real duck never said, so on a robot the camera read as straight ahead wherever the head
    had turned. `frames.camera` is where robotd's own FK puts the camera, and its optical axis is
    the answer."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    look = Intent.look(math.cos(yaw), math.sin(yaw), math.tan(pitch))
    assert (await t.send_intent(look)).accepted
    await _until(t, lambda s: s["head"] == robotd.head)
    extras = (await t.get_state()).extras
    assert extras["head_yaw_deg"] == pytest.approx(yaw_deg, abs=0.05)
    assert extras["head_pitch_deg"] == pytest.approx(pitch_deg, abs=0.05)
    assert extras["head_pose_from"] == "frames.camera"
    await t.close()


async def test_without_frames_the_head_yaw_joint_says_where_the_camera_points(
    member: Member, robot: FakeRobotd
) -> None:
    """A robotd from before API 24 reports no `frames`, and the stand-in's shim reports none. The
    measured head_yaw joint turns the camera left when it is positive, which upstream's FK test
    pins (`up.HEAD_YAW_SIGN`), so it gives the yaw, and nothing at all comes from a frame that is
    too old. On a body Roboglot turns the head of the state also says there is no pitch and that
    the yaw came from the joint; a body it sends no look has no pose to report."""
    robot.reports_frames = False
    adapter = await member.connected(robot)
    t = _transport(adapter)
    yaw = math.radians(30.0)
    if member.body.looks:
        assert (await t.send_intent(Intent.look(math.cos(yaw), math.sin(yaw), 0.1))).accepted
    else:
        robot.head[HEAD.index("head_yaw")] = yaw  # nothing Roboglot sends turns this head
    await _until(t, lambda s: (s.get("joints") or [0.0] * 15)[7] != 0.0)
    extras = (await t.get_state()).extras
    assert extras["head_yaw_deg"] == 30.0
    if member.body.looks:
        assert extras["head_pitch_deg"] is None and extras["head_pose_from"] == "joints"
    t._last_state_at = None
    extras = (await t.get_state()).extras
    assert extras["head_yaw_deg"] is None
    if member.body.looks:
        assert extras["head_pose_from"] is None
    await adapter.disconnect()


@pytest.mark.parametrize(
    ("api", "fade"),
    [
        (up.IDLE_HEAD_SINCE_API, up.IDLE_FADE_S),
        (CURRENT_API + 1, up.IDLE_FADE_S),
        (up.IDLE_HEAD_SINCE_API - 1, 0.0),
        (FLOOR, 0.0),
    ],
    ids=["first-to-glance", "newer", "older", "floor"],
)
async def test_the_head_fade_is_robotds_on_a_robotd_that_glances(api: int, fade: float) -> None:
    """`go_to` and `search_scan` wait `head_fade_s` after centring the head, so it is robotd's
    FADE on a release that glances and nothing on one that does not, and the adapter, which is
    what those verbs are handed, says the same. A body whose head moves only when asked says 0."""
    fake = FakeRobotd(api_version=api)
    await fake.start()
    try:
        t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{fake.port}")
        assert t.head_fade_s == 0.0
        await t.connect()
        assert t.head_fade_s == fade and MicroduckAdapter(t).head_fade_s == fade
        await t.close()
    finally:
        await fake.stop()
    assert MicroduckAdapter(MockTransport()).head_fade_s == 0.0


async def test_the_adapter_passes_on_which_turns_the_robot_showed(
    member: Member, robot: FakeRobotd
) -> None:
    """Nothing answers a `robot.move`, so `search_scan` counts the turns it made by the ones the
    robot's state showed it took, and reads that off what it is handed, which in a run is the
    adapter. The adapter did not pass it on, so a run's scan counted the turns it sent. The mock
    says nothing of the kind, and must not read as a body that took none."""
    adapter = await member.connected(robot)
    t = _transport(adapter)
    assert adapter.twist_shown_since == t.twist_shown_since

    async def verb() -> bool | None:
        since = adapter.now()
        assert (await adapter.send_intent(Intent.move(0.0, 0.0, 0.5))).accepted
        await _until(t, lambda s: s["move"]["requested"] == [0.0, 0.0, 0.5])
        return twist_shown_since_of(adapter, since)

    assert await asyncio.create_task(verb()) is True
    assert twist_shown_since_of(member.adapter(MockTransport()), 0.0) is None
    await adapter.disconnect()


async def test_go_to_lets_a_glance_fade_before_it_steers(
    registry: VerbRegistry, robotd: FakeRobotd
) -> None:
    """robotd fades a glance out over FADE once a look arrives, rather than dropping it, so a
    frame taken straight after `go_to` centred the head could come from a head still most of a
    glance off, and `go_to` would turn toward a ball that is not there. Through the adapter, as
    a run hands it to the verb, nothing that moves the duck goes out until FADE after the look:
    this ball is close enough that the first frame ends the walk, so the stop comes then."""
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", camera_url="http://example/x.jpg")
    picture = Image.new("RGB", (8, 8))

    async def fetch() -> Image.Image:
        return picture

    t._fetch_frame = fetch  # type: ignore[method-assign]
    adapter = MicroduckAdapter(t)
    await adapter.connect()
    ex = Executor(registry, adapter, contract=MOVERS.frontmatter, detector=_BallAhead(0.1))
    result = await ex.run_verb("go_to", {"target": "ball", "timeout_s": 30})
    assert result.ok, result.summary
    looked = next(at for at, method in robotd.arrived if method == up.ROBOT_LOOK.name)
    stopped = next(at for at, method in robotd.arrived if method == up.ROBOT_STOP.name)
    assert _moves(robotd) == 0
    # asyncio may wake a timer up to one tick of its clock early
    early = time.get_clock_info("monotonic").resolution
    assert stopped - looked >= up.IDLE_FADE_S - early, stopped - looked
    assert adapter.head_fade_s == up.IDLE_FADE_S
    await adapter.close()


@pytest.mark.parametrize("after", ["the look", "a pause"])
async def test_a_glance_fading_out_is_not_somebody_elses_head(
    robotd: FakeRobotd, monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    """robotd fades a glance out rather than dropping it, and while it fades, the head it reports
    can swing away from the held one with the glance riding on it. So nothing is judged on frames
    read before `head_fade_s` and a hold period have passed since the head was last sent its
    target: since the look, and since the first re-send after a pause robotd may have glanced
    in, which is when robotd starts to let go of whatever it glanced at while nothing went out.
    A duck that lies fallen for longer than robotd's wait is one, since robotd's policy goes on
    driving it. The fade is this test's, and so is robotd's wait in the pause, twenty hold
    periods, and the glance is the fake's, frames swinging away, which after a pause start
    before the duck is back on its feet and go on after."""
    fade = 40 * HOLD_S
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}", gaze_hold_s=HOLD_S)
    await t.connect()
    t.head_fade_s = fade
    assert (await t.send_intent(Intent.look(1.0, 0.5, 0.0))).accepted
    gaze = t._gaze
    assert gaze is not None
    if after == "a pause":
        monkeypatch.setattr(up, "IDLE_AFTER_S", 20 * HOLD_S)
        # the window after the look closes first, then the duck falls and lies there past
        # robotd's wait, robotd glances at it, and the duck is righted while the glance is still
        # under way
        looked = gaze.since
        await until_async(
            lambda: time.monotonic() > looked + fade + 2 * HOLD_S,
            30.0,
            what="the window did not happen",
        )
        _fall(robotd, True)
        await until_async(
            lambda: gaze.paused is not None, 30.0, what="the hold pausing did not happen"
        )
        await _past_robotds_wait()
        robotd.glance = [0.05 * k for k in range(1, 11)]
        await until_async(
            lambda: len(robotd.glance) < 8, 30.0, what="the glance under way did not happen"
        )
        _fall(robotd, False)
        await until_async(
            lambda: gaze.paused is None, 30.0, what="the hold taking up again did not happen"
        )
    else:
        robotd.glance = [0.05, 0.1, 0.15]  # swinging away from the held head, frame by frame
    sent = time.monotonic()  # the head was sent its target a moment ago, by the look or a re-send
    await until_async(lambda: not robotd.glance, 30.0, what="the glance going by did not happen")
    reads = t._frames_read
    await until_async(
        lambda: t._frames_read >= reads + 3 and time.monotonic() > sent + fade + 5 * HOLD_S,
        30.0,
        what="the frames after the glance, and five hold periods past the fade did not happen",
    )
    assert t._gaze is gaze and t.gaze_released is None, t.gaze_released
    await t.close()


# ── mediad's /frame, the camera the docs start with ─────────────────────────────────────

#: What mediad's `/frame` answers when it cannot hand a frame out (mediad/src/web.rs:123-124).
UNAVAILABLE = b"Camera snapshot unavailable; retry when capture is running.\n"
#: The words of it that a reader of Roboglot's error should be shown.
UNAVAILABLE_SAID = UNAVAILABLE.decode().strip()
#: A contract under which the two verbs that need a frame may run.
SEES = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n  allow: [observe, go_to]\n"
    "success: [x]\n---\n# Task\nx\n"
)


def _png(width: int, height: int) -> bytes:
    picture = io.BytesIO()
    Image.new("RGB", (width, height), (40, 80, 120)).save(picture, "PNG")
    return picture.getvalue()


class SnapshotServer:
    """An HTTP camera on loopback that answers each GET with the next reply of its script, and
    with the last one for ever after: 200 and a PNG, or a status and a reason, as mediad's
    `/frame` answers. A reply may name a delay too, which the answer waits out once the request
    has arrived, as mediad's picture, taken when the request reaches it, then takes to encode
    and to come down a tunnel. It counts the requests, so a test can tell a camera waited for
    from one given up on, and notes when each arrived."""

    def __init__(self, *replies: tuple[int, bytes] | tuple[int, bytes, float]) -> None:
        self.replies = list(replies)
        self.requests = 0
        self.arrived: list[float] = []
        """When each request arrived, on this machine's monotonic clock."""
        self._lock = threading.Lock()
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                status, body, delay = server._next()
                time.sleep(delay)
                self.send_response(status)
                self.send_header("Content-Type", "image/png" if status == 200 else "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )

    def _next(self) -> tuple[int, bytes, float]:
        with self._lock:
            self.requests += 1
            self.arrived.append(time.monotonic())
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        status, body, *delay = reply
        return status, body, float(delay[0]) if delay else 0.0

    def url(self, path: str = up.MEDIAD_FRAME_PATH) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def __enter__(self) -> SnapshotServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(30)


def test_mediads_frame_is_asked_for_at_a_rate_of_its_own() -> None:
    """Every `GET /frame` has the duck encode a PNG of its whole picture, which nobody has
    measured on a robot, so mediad's route is asked at `MEDIAD_FRAME_FPS` and every other camera
    at `CAMERA_FPS`, as before. The rate is what the snapshot loop's period and the age a frame
    may reach both come from. A rate the caller chooses still wins."""
    address = "tcp://127.0.0.1:1"
    route = f"http://127.0.0.1:8080{up.MEDIAD_FRAME_PATH}"
    assert JsonRpcUnixTransport(address, camera_url=route).camera_fps == MEDIAD_FRAME_FPS
    assert MEDIAD_FRAME_FPS < CAMERA_FPS, "mediad's route is asked for less than any camera"
    for other in (
        "http://127.0.0.1:9872/snapshot.jpg",
        f"http://127.0.0.1:8080{up.MEDIAD_FRAME_PATH}/x",
        "webrtc://127.0.0.1:8443",
        None,
    ):
        assert JsonRpcUnixTransport(address, camera_url=other).camera_fps == CAMERA_FPS, other
    chosen = JsonRpcUnixTransport(address, camera_url=route, camera_fps=CAMERA_FPS + 1)
    assert chosen.camera_fps == CAMERA_FPS + 1


async def test_a_503_at_connect_is_waited_through_until_a_frame_comes(robotd: FakeRobotd) -> None:
    """mediad's `/frame` answers 503 while it cannot hand a frame out, and its body says to try
    again. One failure of any kind used to end the wait at connect, and with it the camera for
    the whole run, since whether a run can see is decided there once. Roboglot asks again now,
    until a frame comes or the wait runs out."""
    with SnapshotServer((503, UNAVAILABLE), (503, UNAVAILABLE), (200, _png(720, 1280))) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=60.0
        )
        await t.connect()
        try:
            assert t.camera_working and camera.requests >= 3
            assert t.camera_error is None and t.camera_health()["error"] is None
        finally:
            await t.close()


async def test_a_camera_still_unavailable_when_the_wait_runs_out_is_none_and_says_why(
    robotd: FakeRobotd,
) -> None:
    """A mediad that answers 503 for the whole wait gives the run no camera, and the last thing
    it said is what `camera_health()`, the state and `camera_error` say, mediad's reason
    included, which urllib's own words for a 503 leave out."""
    with SnapshotServer((503, UNAVAILABLE)) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=3.0
        )
        await t.connect()
        try:
            assert not t.camera_working
            assert camera.requests > 1, "it asked again before it gave up"
            state = await t.get_state()
            for told in (t.camera_health()["error"], state.extras["camera"]["error"]):
                assert told is not None and "503" in told and UNAVAILABLE_SAID in told, told
            assert t.camera_error == f"GET {camera.url()}: {t.camera_health()['error']}"
        finally:
            await t.close()


@pytest.mark.parametrize("answer", ["404", "refused"])
async def test_a_url_with_nothing_behind_it_is_given_up_on_at_once(
    robotd: FakeRobotd, answer: str
) -> None:
    """A refused connection, or the 404 of a robot older than the route, is not a camera coming
    up, and waiting out the rest of the wait for it would only put off saying so."""
    wait = 60.0
    with SnapshotServer((404, b"Not Found\n")) as camera:
        url = camera.url() if answer == "404" else f"http://127.0.0.1:{unused_port()}/frame"
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=url, camera_wait_s=wait
        )
        started = time.monotonic()
        await t.connect()
        took = time.monotonic() - started
        try:
            assert not t.camera_working and took < wait / 4, took
            error = t.camera_health()["error"]
            assert error, "and it says why"
            if answer == "404":
                assert error.startswith("HTTP 404"), error
        finally:
            await t.close()


async def test_a_snapshot_that_runs_out_of_time_is_asked_for_again(robotd: FakeRobotd) -> None:
    """A duck busy encoding a PNG can be slow to answer, and a request that runs out of time
    comes back from urllib in either of two forms, a bare `TimeoutError` while reading and a
    `URLError` around one while connecting. Both are waited through at connect."""
    t = JsonRpcUnixTransport(
        f"tcp://127.0.0.1:{robotd.port}",
        camera_url=f"http://127.0.0.1:1{up.MEDIAD_FRAME_PATH}",
        camera_wait_s=60.0,
    )
    failures: list[Exception] = [
        TimeoutError("timed out"),
        urllib.error.URLError(TimeoutError("timed out")),
    ]
    picture = Image.new("RGB", (8, 8))

    async def fetch() -> Image.Image:
        if failures:
            raise failures.pop(0)
        return picture

    t._fetch_frame = fetch  # type: ignore[method-assign]
    await t.connect()
    try:
        assert t.camera_working and not failures
    finally:
        await t.close()


@pytest.mark.parametrize(
    ("path", "size", "assumed"),
    [
        (up.MEDIAD_FRAME_PATH, (720, 1280), up.ALPHA_UPRIGHT_FOV),
        (up.MEDIAD_FRAME_PATH, (1280, 720), up.BETA_UPRIGHT_FOV),
        (up.MEDIAD_FRAME_PATH, (640, 360), up.BETA_UPRIGHT_FOV),
        (up.MEDIAD_FRAME_PATH, (640, 480), None),
        (up.MEDIAD_FRAME_PATH, (720, 720), None),
        ("/snapshot.png", (720, 1280), None),
        ("/snapshot.png", (1280, 720), None),
    ],
    ids=[
        "tall-frame",
        "wide-frame",
        "wide-360p-frame",
        "wide-4:3-frame",
        "square-frame",
        "another-camera-tall",
        "another-camera-wide",
    ],
)
async def test_the_first_frame_from_mediad_is_taken_for_the_lens_its_shape_names(
    robotd: FakeRobotd, path: str, size: tuple[int, int], assumed: up.UpstreamRef | None
) -> None:
    """The PNG carries no lens, and `serve-mcp` has no `--fov-deg` to give one, so a body with
    none is measured through the default 90 degrees. On a stock robot only an alpha's camera,
    turned upright for the PNG, gives a picture taller than wide, so a tall first frame from
    mediad's route is taken for the IMX219's 62 degrees running down the picture. Only a beta's
    GC2093, which sits upright, gives one wider than tall, 16:9 at every size mediad streams,
    and the PNG is the whole frame it took, across whose width the focal length of upstream's
    solve of the beta's lens gives 85.2 degrees. A wide frame got no lens until that solve was
    read, and a 16:9 one is taken for it now. Either lens goes in the manifest, and every state
    names the assumption it rests on. A wide picture of any other shape, such as a 4:3
    webcam's served at `/frame`, which no mediad gives, a square one, and any other camera are
    left without one."""
    with SnapshotServer((200, _png(*size))) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(path), camera_wait_s=60.0
        )
        adapter = MicroduckAdapter(t)
        manifest = await adapter.connect()
        try:
            assert t.camera_working
            extras = (await t.get_state()).extras
            assert extras["camera"]["fov_given"] is False
            if assumed is None:
                assert t.camera_fov_deg is None and "camera_fov_deg" not in manifest.limits
                assert ASSUMED_LENS not in manifest.extras
                assert extras["assumptions"] == [up.STAND_UP_RPC.name]
                assert extras["camera"]["fov_deg"] is None
                return
            width, height = size
            if assumed is up.ALPHA_UPRIGHT_FOV:
                half = math.radians(up.IMX219_FOV_DEG) / 2
                lens = math.degrees(2 * math.atan(math.tan(half) * width / height))
                # what the assumption itself says the lens is, at this very shape
                assert f"{lens:.1f} degrees at {width} by {height}" in assumed.note
            else:
                # the field the solve's focal length gives across the frame's width, at every
                # size mediad streams
                lens = up.GC2093_FOV_DEG
                assert f"its solve's focal length, {lens:g} degrees across" in assumed.name
            assert t.camera_fov_deg == pytest.approx(lens)
            assert manifest.limits["camera_fov_deg"] == pytest.approx(lens)
            # named beside the lens, so the detector measures through it uncalibrated
            assert manifest.extras[ASSUMED_LENS] == assumed.name
            assert extras["assumptions"] == [up.STAND_UP_RPC.name, assumed.name]
            assert extras["camera"]["fov_deg"] == round(lens, 1)
            assert extras["camera"]["fov_assumed"] == assumed.name
        finally:
            await adapter.disconnect()


@pytest.mark.parametrize(
    ("first", "then", "assumed"),
    [
        ((720, 1280), (1280, 720), up.ALPHA_UPRIGHT_FOV),
        ((1280, 720), (720, 1280), up.BETA_UPRIGHT_FOV),
    ],
    ids=["tall-then-wide", "wide-then-tall"],
)
async def test_the_lens_is_the_first_frames_and_stays(
    robotd: FakeRobotd, first: tuple[int, int], then: tuple[int, int], assumed: up.UpstreamRef
) -> None:
    """The detector reads its lens off the manifest, which is built once, at connect, so the
    lens the transport reports and the assumption every state names stay the first frame's
    whatever shape a later frame is."""
    t = JsonRpcUnixTransport(
        f"tcp://127.0.0.1:{robotd.port}",
        camera_url=f"http://127.0.0.1:1{up.MEDIAD_FRAME_PATH}",
        camera_wait_s=60.0,
    )
    frames = [Image.new("RGB", first), Image.new("RGB", then)]

    async def fetch() -> Image.Image:
        return frames.pop(0) if len(frames) > 1 else frames[0]

    t._fetch_frame = fetch  # type: ignore[method-assign]
    await t.connect()
    try:
        lens = t.camera_fov_deg
        assert lens is not None
        await until_async(
            lambda: t._frame is not None and t._frame.size == then,
            30.0,
            what="a frame of the other shape did not happen",
        )
        assert t.camera_fov_deg == lens
        listed = (await t.get_state()).extras["assumptions"]
        assert listed == [up.STAND_UP_RPC.name, assumed.name], listed
    finally:
        await t.close()


async def test_a_frame_is_as_old_as_its_request_and_not_its_download(robotd: FakeRobotd) -> None:
    """mediad takes the picture a `/frame` answers with when the request reaches it, then encodes
    it and sends it down the tunnel, and Roboglot started a frame's age only once the last of it
    had arrived, which left all of that out: a PNG that took a while to come was handed out as
    if it had just been taken. Its age runs from the request now, and the moment the frame says
    it was taken is the request's."""
    slow = 0.6
    with SnapshotServer((200, _png(720, 1280)), (200, _png(720, 1280), slow)) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=60.0
        )
        await t.connect()
        try:
            first = t._frame
            await until_async(
                lambda: t._frame is not first,
                30.0,
                what="a frame that took a while to come did not happen",
            )
            age, taken = t.frame_age_s(), t.frame_taken_at()
            # both ends of the wait are read off a clock that may tick only every few milliseconds
            tick = time.get_clock_info("monotonic").resolution
            assert age is not None and age >= slow - tick, age
            assert taken is not None and taken <= t.now() - slow + tick, (taken, t.now())
        finally:
            await t.close()


async def test_a_frame_slower_to_come_than_the_window_is_never_handed_out(
    robotd: FakeRobotd,
) -> None:
    """A PNG that trickled in over several seconds was handed out as fresh however long it took,
    since its age began once it had all come, and urllib's timeout bounds each read rather than
    the request. Counted from the request, a frame that took longer to come than the window
    Roboglot steers on is already too old when it arrives: it is not handed out, and the camera
    says why."""
    window = camera_stale_after_s(MEDIAD_FRAME_FPS)
    with SnapshotServer((200, _png(720, 1280)), (200, _png(720, 1280), window + 0.3)) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=60.0
        )
        await t.connect()
        try:
            first = t._frame
            await until_async(
                lambda: t._frame is not first, 30.0, what="the slow frame did not happen"
            )
            assert await t.get_frame() is None
            assert t.frame_taken_at() is None
            assert t.camera_error is not None and f"older than the {window:g} s" in t.camera_error
        finally:
            await t.close()


@pytest.mark.parametrize(
    ("path", "says"),
    [(up.MEDIAD_FRAME_PATH, True), ("/snapshot.png", False)],
    ids=["mediad", "other"],
)
async def test_only_mediads_frame_says_when_it_was_taken(
    robotd: FakeRobotd, path: str, says: bool
) -> None:
    """mediad's `/frame` takes its picture after the request reaches it, so the request's moment
    is one the picture is no older than. Any other HTTP camera may hand out a picture it took
    before it was asked, so its frames say nothing of when, and nor does a WebRTC frame here: from
    daemon-v0.23.2 the track says when each was taken, in a header Roboglot does not read."""
    with SnapshotServer((200, _png(720, 1280))) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(path), camera_wait_s=60.0
        )
        await t.connect()
        try:
            frame = await t.get_frame()
            assert frame is not None and t._frame_at is not None
            if says:
                assert t.frame_taken_at() == t._frame_at - t._t0
            else:
                assert t.frame_taken_at() is None
            # and through the adapter, which is what a run hands the verbs
            assert MicroduckAdapter(t).frame_taken_at() == t.frame_taken_at()
        finally:
            await t.close()
    webrtc = JsonRpcUnixTransport("tcp://127.0.0.1:1", camera_url="webrtc://127.0.0.1:8443")
    assert webrtc.frame_taken_at() is None
    assert MicroduckAdapter(MockTransport()).frame_taken_at() is None


async def test_mediads_frame_says_how_long_one_frame_takes_to_follow_the_last(
    robotd: FakeRobotd,
) -> None:
    """`go_to` tells from the camera's period whether its steering law keeps up with it, and the
    snapshot loop asks mediad again a period after it last asked, or once the last fetch is done
    when that took longer. So the period is the rate's own while frames come quickly, and the
    slow fetch's once one is slow. A camera whose frames say nothing of when they were taken
    says no period, and nor does a body that hands out no such frames, through the adapter."""
    slow = 1.0
    with SnapshotServer((200, _png(16, 16)), (200, _png(720, 1280), slow)) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=60.0
        )
        await t.connect()
        try:
            # the rate's own while the first fetch took less than a period, which a small frame
            # does, and asked of the fetch it measured: a loaded machine took 0.7 s over a
            # full-size first frame, and the bare rate was then the wrong answer
            assert t._frame is not None, "connect() waits for the first frame, and so its fetch"
            assert t.frame_period_s == max(1 / MEDIAD_FRAME_FPS, t._fetch_s)
            first = t._frame
            await until_async(
                lambda: t._frame is not first,
                30.0,
                what="a frame that took a while to come did not happen",
            )
            tick = time.get_clock_info("monotonic").resolution
            assert t.frame_period_s is not None and t.frame_period_s >= slow - tick
            assert MicroduckAdapter(t).frame_period_s == t.frame_period_s
        finally:
            await t.close()
    for other in ("http://127.0.0.1:1/snapshot.png", "webrtc://127.0.0.1:8443"):
        assert JsonRpcUnixTransport("tcp://127.0.0.1:1", camera_url=other).frame_period_s is None
    assert MicroduckAdapter(MockTransport()).frame_period_s is None


@pytest.mark.parametrize(
    ("size", "assumed"),
    [((720, 1280), up.ALPHA_UPRIGHT_FOV), ((1280, 720), up.BETA_UPRIGHT_FOV)],
    ids=["tall-frame", "wide-frame"],
)
async def test_fov_deg_takes_the_assumed_lens_off_the_state(
    robotd: FakeRobotd, size: tuple[int, int], assumed: up.UpstreamRef
) -> None:
    """`--fov-deg` replaced the lens the detector measures through and nothing else, so every
    state went on listing the lens assumed from a tall `/frame` and showing its degrees as the
    camera's. The loop hands the flag to the body, through the adapter, and from then on the state
    lists no such assumption and `extras.camera` shows the lens given, over WebRTC as well. The
    lens assumed from a wide `/frame`, a beta's, gives way to the flag the same way."""
    with SnapshotServer((200, _png(*size))) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=60.0
        )
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        try:
            extras = (await t.get_state()).extras
            assert assumed.name in extras["assumptions"]
            assert extras["camera"]["fov_assumed"] == assumed.name
            adapter.lens_given(50.0)
            extras = (await t.get_state()).extras
            assert extras["assumptions"] == [up.STAND_UP_RPC.name]
            said = extras["camera"]
            assert (said["fov_deg"], said["fov_assumed"], said["fov_given"]) == (50.0, None, True)
        finally:
            await adapter.disconnect()
    webrtc = JsonRpcUnixTransport("tcp://127.0.0.1:1", camera_url="webrtc://127.0.0.1:8443")
    webrtc._webrtc = WebRtcCamera("webrtc://127.0.0.1:8443")
    webrtc._webrtc._took_video(
        {"width": 1280, "height": 720, "rotate": 90, "intrinsics": dict(up.ALPHA_SOLVE)}
    )
    assert webrtc.camera_health()["fov_given"] is False
    webrtc.lens_given(50.0)
    health = webrtc.camera_health()
    assert (health["fov_deg"], health["fov_given"]) == (50.0, True)
    MicroduckAdapter(MockTransport()).lens_given(50.0)  # a body that keeps no record of its lens


def test_camera_error_says_why_get_frame_has_nothing() -> None:
    """Nothing yet, the newest fetch's failure, or a frame too old to steer on, and None while a
    frame is there to hand out. No `--camera-url` is None too: `observe` says that itself."""
    address = "tcp://127.0.0.1:1"
    assert JsonRpcUnixTransport(address).camera_error is None
    t = JsonRpcUnixTransport(address, camera_url=f"http://127.0.0.1:1{up.MEDIAD_FRAME_PATH}")
    assert t.camera_error == f"no frame has come from {t.camera_url} yet"
    t._frame_error = "HTTP 503 Service Unavailable"
    assert t.camera_error == f"GET {t.camera_url}: HTTP 503 Service Unavailable"
    t._frame, t._frame_at, t._frame_error = Image.new("RGB", (8, 8)), time.monotonic(), None
    assert t.camera_error is None
    window = camera_stale_after_s(t.camera_fps)
    t._frame_at = time.monotonic() - 10 * window
    assert t.camera_error is not None and f"older than the {window:g} s" in t.camera_error


async def test_a_verb_that_finds_no_frame_says_why(
    robotd: FakeRobotd, registry: VerbRegistry
) -> None:
    """`observe`, `go_to` and `search_scan` quote `camera_error` off what they were handed when a
    frame does not come, which on a run is the adapter. `microduck:jsonrpc` had none to give, so
    a verb said only that it got no frame while `camera_health()` knew mediad's 503."""
    with SnapshotServer((200, _png(720, 1280)), (503, UNAVAILABLE)) as camera:
        t = JsonRpcUnixTransport(
            f"tcp://127.0.0.1:{robotd.port}", camera_url=camera.url(), camera_wait_s=60.0
        )
        adapter = MicroduckAdapter(t)
        await adapter.connect()
        try:
            assert t.camera_working, "a frame came, and then the camera stopped answering"
            await until_async(
                lambda: t.frame_age_s() is None and t._frame_error is not None,
                30.0,
                what="the frame going stale behind 503s did not happen",
            )
            ex = Executor(registry, adapter, contract=SEES.frontmatter, detector=_BallAhead(1.0))
            for verb, params in (("observe", {}), ("go_to", {"target": "ball", "timeout_s": 20})):
                result = await ex.run_verb(verb, params)
                assert not result.ok, verb
                assert "503" in result.summary and UNAVAILABLE_SAID in result.summary, (
                    verb,
                    result.summary,
                )
            assert adapter.camera_error == t.camera_error is not None
        finally:
            await adapter.disconnect()


def test_doctor_prints_the_cameras_last_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """`doctor` is the checklist's go/no-go gate, and the camera's rows are where somebody sees
    why a `/frame` camera gave nothing: mediad's own 503, the last thing it said after Roboglot
    waited through it."""
    from roboglot import doctor
    from roboglot_microduck import describe

    monkeypatch.setattr(jsonrpc_unix, "FIRST_FRAME_WAIT_S", 1.0)
    with SnapshotServer((503, UNAVAILABLE)) as camera, on_its_own_loop(FakeRobotd) as fake:
        address = f"tcp://127.0.0.1:{fake.port}"
        report = doctor.probe("microduck:jsonrpc", describe("jsonrpc"), address, camera.url(), None)
    rows = {row.what: row for row in report.rows}
    assert not report.ok and rows["camera"].value == "no frame"
    error = rows["  error"]
    assert error.state == "fail" and "503" in error.value and UNAVAILABLE_SAID in error.value
    assert camera.requests > 1


# ── odometry ──────────────────────────────────────────────────────────────────────────


async def _connected(robotd: FakeRobotd) -> JsonRpcUnixTransport:
    t = JsonRpcUnixTransport(f"tcp://127.0.0.1:{robotd.port}")
    await t.connect()
    return t


def _x_of(t: JsonRpcUnixTransport) -> float | None:
    fix = t.spatial.fix() if t.spatial is not None else None
    return fix.pose.x if fix is not None and fix.pose is not None else None


async def test_robotds_odometry_is_a_pose_in_extras_and_never_in_x_y_theta(
    robotd: FakeRobotd,
) -> None:
    """robotd has sent `odom` on every frame since before the pin, and Roboglot passed it through
    raw and read nothing of it. It is a pose now, which says it is odometry, and the adapter
    passes the source on by name. `x`, `y` and `theta` stay empty: the odometry is the duck's
    own frame, said as such under `where`, and not a frame anything else shares."""
    t = await _connected(robotd)
    robotd.odom = {"position": [0.4, -0.2, 0.06], "yaw": 0.5}
    await until_async(
        lambda: _x_of(t) == 0.4, 30.0, what="the duck's odometry reaching Roboglot did not happen"
    )
    state = await t.get_state()
    where = state.extras["where"]
    assert where["kind"] == "odometry" and where["frame"].startswith("odom:")
    assert (where["x"], where["y"], where["yaw"]) == (0.4, -0.2, 0.5)
    assert "where=odometry(0.40, -0.20, 0.50 rad, walked " in state.summary()
    assert (state.x, state.y, state.theta) == (None, None, None)
    assert spatial_of(t) is t.spatial and MicroduckAdapter(t).spatial is t.spatial
    assert MicroduckAdapter(MockTransport()).spatial is None
    await t.close()


async def test_a_robotd_from_before_the_estimator_gives_the_duck_no_pose(
    robotd: FakeRobotd,
) -> None:
    robotd.reports_odom = False
    t = await _connected(robotd)
    assert spatial_of(t) is None
    state = await t.get_state()
    assert "where" not in state.extras and "where=" not in state.summary()
    await t.close()


@pytest.mark.parametrize("walking", [True, False], ids=["mid-walk", "between-verbs"])
async def test_a_pick_up_orphans_every_place_marked_before_it(
    robotd: FakeRobotd, tmp_path: Path, walking: bool
) -> None:
    """Contact odometry follows feet on the floor, so a duck picked up and put down elsewhere
    reads the pose it left. A place marked before is a place in a frame that ended, whether a
    verb was walking when the duck was lifted or not: the frames are read either way."""
    robotd.odom = {"position": [0.05, 0.0, 0.06], "yaw": 0.0}
    t = await _connected(robotd)
    source = t.spatial
    assert source is not None
    await until_async(lambda: source.fix().localized, 5, what="a first pose did not happen")
    book = PlaceBook(PlaceStore("microduck:jsonrpc", tmp_path), source)
    book.mark("sofa")
    if walking:
        robotd.twist = [0.1, 0.0, 0.0]
    robotd.picked_up = True
    await until_async(
        lambda: source.fix().lost == "picked up", 5, what="the pick-up did not happen"
    )
    robotd.picked_up, robotd.twist = False, [0.0, 0.0, 0.0]
    await until_async(
        lambda: source.fix().localized, 5, what="the duck back on its feet did not happen"
    )
    (view,) = book.views()
    assert view.status == "orphaned"
    assert view.reason == "it was marked on odometry that has started again since"
    await t.close()


async def test_a_frozen_robot_clock_walks_nowhere_and_one_that_goes_back_begins_again(
    robotd: FakeRobotd,
) -> None:
    """Freshness is the robot's own clock moving on, not frames arriving: a stream that sends
    its last frame again has walked nowhere, and a clock that goes back is a robotd that started
    over, whose frame cannot be the one places were marked in."""
    t = await _connected(robotd)
    source = t.spatial
    assert source is not None
    robotd.extra_state = {"t_ns": 5_000_000_000}
    robotd.odom = {"position": [0.05, 0.0, 0.06], "yaw": 0.0}
    await until_async(
        lambda: source.fix().t == 5.0 and _x_of(t) == 0.05,
        30.0,
        what="a frozen clock did not happen",
    )
    walked, before = source.fix().walked_m, source.fix().frame
    robotd.odom = {"position": [0.1, 0.0, 0.06], "yaw": 0.0}
    await until_async(lambda: _x_of(t) == 0.1, 5, what="a step on the frozen clock did not happen")
    assert source.fix().walked_m == walked, "a step counted with no time passing"
    robotd.extra_state = {"t_ns": 1_000_000_000}
    await until_async(lambda: source.fix().t == 1.0, 5, what="the clock going back did not happen")
    after = source.fix().frame
    assert before is not None and after is not None and after.epoch == before.epoch + 1
    await t.close()


async def test_odometry_that_stays_at_zero_through_a_walk_is_no_odometry(
    robotd: FakeRobotd,
) -> None:
    """robotd with `--fake` has no servos to read, and its estimator never moves: a second of a
    walk robotd's state showed it taking, with not a millimetre of odometry, is no pose."""
    t = await _connected(robotd)
    source = t.spatial
    assert source is not None
    robotd.twist = [0.2, 0.0, 0.0]
    await until_async(
        lambda: "stayed at zero" in (source.fix().lost or ""), 10, what="zeros did not happen"
    )
    assert source.fix().pose is None
    await t.close()


async def test_odometry_with_no_fresh_state_frame_is_no_pose(
    robotd: FakeRobotd, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = await _connected(robotd)
    source = t.spatial
    assert source is not None
    await until_async(lambda: source.fix().localized, 5, what="a first pose did not happen")
    monkeypatch.setattr(t, "state_age_s", lambda: 9.0)
    assert source.fix().lost == "the newest robot.state frame is 9.0 s old"
    await t.close()
