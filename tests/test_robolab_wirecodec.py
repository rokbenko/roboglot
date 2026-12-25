"""The wire between Roboglot and the simulator's process, message by message and byte by byte.

`farend/wirecodec.py` runs on both sides, so these tests run on both Pythons: here inside
Roboglot's environment, and on Python 3.11 with numpy alone, as Isaac Sim's is, with the
`roboglot_robolab` folder on the path (the first lines below).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import socket
import struct
import threading
from typing import Any

import numpy as np
import pytest

try:
    from roboglot_robolab.farend import geometry
    from roboglot_robolab.farend import wirecodec as wire
except ModuleNotFoundError:  # a simulator's Python, which has `farend` and no Roboglot
    from farend import geometry  # type: ignore[no-redef]
    from farend import wirecodec as wire  # type: ignore[no-redef]


def _parts(data: bytes) -> tuple[bytes, bytes]:
    header, payload = wire.lengths(data[: wire.HEAD.size])
    rest = data[wire.HEAD.size :]
    assert len(rest) == header + payload
    return rest[:header], rest[header:]


def _raw(header: Any, payload: bytes = b"") -> bytes:
    text = header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
    return wire.HEAD.pack(wire.MAGIC, len(text), len(payload)) + text + payload


def test_a_message_comes_back_as_it_was_sent() -> None:
    """Every kind of number the wire carries, with NaN and inf in the arrays, which is where a
    reading that blew up has to survive: JSON has no word for either."""
    arrays = {
        "state": np.array([0.5, math.nan, math.inf], dtype=np.float64),
        "depth": np.array([[1.5, math.inf]], dtype=np.float32),
        "rgb": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        "none": np.empty((0, 8), dtype=np.float64),
    }
    data = wire.encode("observation", 7, {"episode": 3, "why": "čšž"}, arrays)
    got = wire.decode(*_parts(data))
    assert (got.kind, got.id, got.header) == ("observation", 7, {"episode": 3, "why": "čšž"})
    assert set(got.arrays) == set(arrays)
    for name, sent in arrays.items():
        assert got.arrays[name].dtype == sent.dtype and got.arrays[name].shape == sent.shape
        np.testing.assert_array_equal(got.arrays[name], sent)


def test_an_array_that_is_not_contiguous_is_sent_as_it_reads() -> None:
    sent = np.arange(12, dtype=np.float64).reshape(3, 4).T[::2]
    got = wire.decode(*_parts(wire.encode("act", 1, arrays={"targets": sent})))
    np.testing.assert_array_equal(got.arrays["targets"], sent)


def test_a_header_with_no_word_in_json_and_an_array_of_another_kind_are_refused_unsent() -> None:
    with pytest.raises(wire.WireError):
        wire.encode("status", 1, {"t": math.nan})
    with pytest.raises(wire.WireError, match="does not carry"):
        wire.encode("act", 1, arrays={"targets": np.zeros(3, dtype=np.int64)})


@pytest.mark.parametrize(
    "head",
    [
        struct.pack(">4sII", b"GET ", 10, 0),
        struct.pack(">4sII", wire.MAGIC, wire.MAX_HEADER + 1, 0),
        struct.pack(">4sII", wire.MAGIC, 10, wire.MAX_PAYLOAD + 1),
        struct.pack(">4sII", wire.MAGIC, 0xFFFFFFFF, 0xFFFFFFFF),
    ],
    ids=["another protocol", "a long header", "a large payload", "both at their most"],
)
def test_a_head_that_is_not_this_wire_is_refused_before_anything_is_read(head: bytes) -> None:
    """The lengths are a stranger's claim, so they are held to the wire's bounds before a byte is
    allocated for them."""
    with pytest.raises(wire.WireError):
        wire.lengths(head)


ENTRY = {"name": "a", "dtype": "f8", "shape": [1]}
BAD: dict[str, tuple[Any, bytes]] = {
    "not JSON": (b"{", b""),
    "not UTF-8": (b"\xff\xfe", b""),
    "a list": ([1], b""),
    "nested past reading": (b"[" * 100_000, b""),
    "no kind": ({"id": 1}, b""),
    "an id that is a word": ({"kind": "act", "id": "1"}, b""),
    "an id that is true": ({"kind": "act", "id": True}, b""),
    "arrays that are no list": ({"kind": "act", "id": 1, "arrays": {}}, b""),
    "more arrays than any message has": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "shape": [0]}] * (wire.MAX_ARRAYS + 1)},
        b"",
    ),
    "an entry that is a word": ({"kind": "act", "id": 1, "arrays": ["a"]}, b""),
    "a dtype that runs code": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "dtype": "O"}]},
        b"\0" * 8,
    ),
    "a dtype that is a list": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "dtype": "f2"}]},
        b"\0" * 8,
    ),
    "a negative length": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "shape": [-1]}]},
        b"\0" * 8,
    ),
    "a length that is true": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "shape": [True]}]},
        b"\0" * 8,
    ),
    "a shape whose product overflows": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "shape": [2**26, 2**26, 2**26, 2**26]}]},
        b"\0" * 8,
    ),
    "five dimensions": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "shape": [1, 1, 1, 1, 1]}]},
        b"\0" * 8,
    ),
    "an array past the payload": (
        {"kind": "act", "id": 1, "arrays": [{**ENTRY, "shape": [2]}]},
        b"\0" * 8,
    ),
    "bytes no array claims": ({"kind": "act", "id": 1, "arrays": [ENTRY]}, b"\0" * 9),
}


@pytest.mark.parametrize("case", BAD, ids=list(BAD))
def test_a_header_that_lies_is_an_error_in_words_and_nothing_else(case: str) -> None:
    """Whatever a header claims, the one way out is `WireError`: no other exception, and no array
    the bytes do not hold."""
    header, payload = BAD[case]
    text, body = _parts(_raw(header, payload))
    with pytest.raises(wire.WireError):
        wire.decode(text, body)


def test_the_arrays_of_a_message_are_held_to_what_was_asked() -> None:
    message = wire.decode(*_parts(wire.encode("played", 1, arrays={"state": np.zeros((2, 3))})))
    assert message.array("state", (None, 3)).shape == (2, 3)
    for name, shape, dtype in (
        ("trace", (2, 3), "f8"),
        ("state", (3, 3), "f8"),
        ("state", (2, 3, 1), "f8"),
        ("state", (2, 3), "f4"),
    ):
        with pytest.raises(wire.WireError):
            message.array(name, shape, dtype)


def test_a_state_is_one_row_and_says_whether_it_can_be_acted_on() -> None:
    state = wire.State(t=1.25, steps=19, tool=np.arange(7.0), q=np.arange(7.0) / 10, gripper=0.375)
    row = state.row()
    assert row.shape == (wire.STATE_WIDTH,)
    back = wire.State.from_row(row)
    assert (back.t, back.steps, back.gripper) == (1.25, 19, 0.375)
    np.testing.assert_array_equal(back.tool, state.tool)
    np.testing.assert_array_equal(back.q, state.q)
    assert back.readable
    for at in (0, 2, 9, 16):
        blown = row.copy()
        blown[at] = math.nan
        assert not wire.State.from_row(blown).readable, at
    uncounted = row.copy()
    uncounted[1] = -1
    for wrong in (row[:-1], np.full(wire.STATE_WIDTH, math.nan), uncounted):
        with pytest.raises(wire.WireError):
            wire.State.from_row(wrong)


@pytest.mark.parametrize(
    ("length", "readable"),
    [(0.0, False), (0.99e-9, False), (1.01e-9, True), (1.0, True)],
)
def test_a_quaternion_of_no_length_cannot_be_acted_on(length: float, readable: bool) -> None:
    """Whatever makes a pose of it raises, by the same bound. The wire has a copy of that one,
    since `geometry` imports the wire."""
    tool = np.array([0.3, 0.0, 0.2, 0.0, length, 0.0, 0.0])
    state = wire.State(t=0.0, steps=0, tool=tool, q=np.zeros(7), gripper=0.0)
    assert state.readable is readable
    with contextlib.nullcontext() if readable else pytest.raises(ValueError):
        geometry.as_pose(tool)


def test_a_status_crosses_whole_and_an_unknown_phase_is_refused() -> None:
    said: dict[str, Any] = {"phase": "running", "episode": 4, "run": 3, "steps": 22}
    sent = wire.Status(**said, time_limit_s=60.0, t=1.5, unasked=15)
    header = json.loads(json.dumps(sent.header()))
    assert wire.Status.from_header({**header, "a later field": 1}) == sent
    del header["unasked"]  # as a far end has it that is older than this field
    assert wire.Status.from_header(header) == wire.Status(**said, time_limit_s=60.0, t=1.5)
    with pytest.raises(wire.WireError):
        wire.Status.from_header({**header, "phase": "winning"})


def _camera(name: str = "wrist") -> wire.Camera:
    return wire.Camera(
        name=name,
        rgb=np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3),
        depth=np.array([[1, 2, math.inf], [3, 4, 5]], dtype=np.float32),
        k=np.diag([500.0, 500.0, 1.0]),
        pose=np.eye(4),
    )


def test_cameras_cross_with_what_turns_their_pixels_into_points() -> None:
    listed, arrays = wire.cameras_out([_camera("left"), _camera("wrist")])
    message = wire.decode(*_parts(wire.encode("observation", 1, {"cameras": listed}, arrays)))
    left, wrist = wire.cameras_in(message)
    assert (left.name, wrist.name) == ("left", "wrist")
    for name in ("rgb", "depth", "k", "pose"):
        np.testing.assert_array_equal(getattr(wrist, name), getattr(_camera(), name))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda h, a: h.pop("cameras"),
        lambda h, a: h["cameras"][0].pop("name"),
        lambda h, a: h["cameras"][0].update(width="3"),
        lambda h, a: h["cameras"][0].update(width=4),
        lambda h, a: a.pop("wrist.k"),
        lambda h, a: a.update({"wrist.depth": np.zeros((2, 3))}),
    ],
    ids=["no list", "no name", "a width in words", "a wrong width", "no K", "depth in f8"],
)
def test_a_camera_that_is_not_what_its_entry_says_is_refused(spoil: Any) -> None:
    listed, arrays = wire.cameras_out([_camera()])
    header: dict[str, Any] = {"cameras": listed}
    spoil(header, arrays)
    message = wire.decode(*_parts(wire.encode("observation", 1, header, arrays)))
    with pytest.raises(wire.WireError):
        wire.cameras_in(message)


def test_targets_are_finite_rows_and_no_more_of_them_than_the_far_end_takes() -> None:
    def act(rows: np.ndarray) -> wire.Message:
        return wire.decode(*_parts(wire.encode("act", 1, arrays={"targets": rows})))

    assert wire.targets_in(act(np.zeros((60, 8))), 60).shape == (60, 8)
    for rows in (np.zeros((61, 8)), np.zeros((0, 8)), np.full((1, 8), math.nan)):
        with pytest.raises(wire.Refused) as refused:
            wire.targets_in(act(rows), 60)
        assert refused.value.code == "bad_request" and refused.value.code in wire.CODES
    with pytest.raises(wire.WireError):
        wire.targets_in(act(np.zeros((1, 7))), 60)


def _pair() -> tuple[socket.socket, socket.socket]:
    left, right = socket.socketpair()
    left.settimeout(10)
    right.settimeout(10)
    return left, right


def test_messages_are_read_off_a_socket_one_at_a_time_however_they_arrive() -> None:
    """The bytes of two messages and a third's first half, in pieces of every size, are two
    messages and then an error, since the connection ended inside the third."""
    one = wire.encode("act", 1, arrays={"targets": np.ones((4, 8))})
    two = wire.encode("status", 2)
    left, right = _pair()

    def feed() -> None:
        data = one + two + one[: len(one) // 2]
        for at in range(0, len(data), 7):
            left.sendall(data[at : at + 7])
        left.close()

    feeding = threading.Thread(target=feed, daemon=True)
    feeding.start()
    try:
        first, second = wire.receive(right), wire.receive(right)
        assert first is not None and second is not None
        assert (first.id, second.id) == (1, 2)
        with pytest.raises(wire.WireError, match="ended"):
            wire.receive(right)
    finally:
        feeding.join(10)
        right.close()


def test_a_connection_that_closes_between_two_messages_has_simply_ended() -> None:
    left, right = _pair()
    left.sendall(wire.encode("status", 1))
    left.close()
    try:
        assert wire.receive(right) is not None
        assert wire.receive(right) is None
    finally:
        right.close()


def test_the_asyncio_reader_reads_the_same_bytes_the_same_way() -> None:
    message = wire.encode("act", 1, arrays={"targets": np.ones((4, 8))})

    async def read(data: bytes) -> list[wire.Message | None]:
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        found: list[wire.Message | None] = []
        while True:
            found.append(await wire.receive_async(reader))
            if found[-1] is None:
                return found

    got = asyncio.run(read(message + message))
    assert [m.id if m else None for m in got] == [1, 1, None]
    for cut in (3, wire.HEAD.size, wire.HEAD.size + 5, len(message) - 1):
        with pytest.raises(wire.WireError):
            asyncio.run(read(message[:cut]))
    with pytest.raises(wire.WireError):
        asyncio.run(read(b"HTTP/1.1 200 OK\r\n\r\n"))
