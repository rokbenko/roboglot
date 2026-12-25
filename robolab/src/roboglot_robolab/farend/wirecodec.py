"""The wire between Roboglot and the simulator's process: its framing, its messages, its types.

One message is a fixed head, a JSON header and the raw bytes of its arrays:

    magic "RGL1" | header length, u32 | payload length, u32 | header, UTF-8 JSON | payload

The header names each array's dtype and shape in the order their bytes follow, little-endian and
C-ordered. Pictures and depth cross as they are, so nothing is encoded or lost between the
simulator's camera and the pilot's tools, and a reading that blew up arrives as the NaN it is.

Roboglot's side always asks and the far end always answers, with the request's `id` in the answer,
so a `status` can be asked and answered while a move is still being played. What is asked:

- `hello` carries `wire`, `role` (`pilot` or `watch`) and `who`. The answer is `welcome`: `wire`,
  `engine`, `versions`, `action_space`, `step_s`, `max_act_steps`, `cameras` (each a `CameraSpec`'s
  fields) and `status`.
- `status` carries nothing. The answer is `status`, `Status`'s fields, given at once by the wire's
  own thread, whatever the engine is doing.
- `observe` carries `episode` and `cameras` (names, or null for all). The answer is `observation`:
  `cameras`, and the arrays `state`, `<name>.rgb`, `<name>.depth`, `<name>.k` and `<name>.pose`.
- `act` carries `episode` and the array `targets`, and `why`, in words, where no LLM asked for it:
  `Status.unasked` counts its steps. The answer, once they have been played, is `played`: `played`
  (how many rows were), `over`, and the arrays `state` and `trace`, the reading after each row.
- `end` carries `episode` and `why`. The answer is `ended`.

Anything the far end will not do is answered `refused`, with a `code` from `CODES` and `why` in
words. One pilot at a time; any number of watchers, who may ask `hello` and `status` alone.

**Only `act` lets simulated time pass.** Its targets are one row per control step, played in order
and to the end unless the episode ends first. In `abs_ik` a row is the pose of the gripper's
`base_link` in the robot-root frame and the gripper, `[x, y, z, qw, qx, qy, qz, closed]`; in
`joint` it is the seven joint targets in radians and the gripper. `closed` above 0.5 closes.

What is never on this wire: the simulator's ground truth, the task's name, and RoboLab's verdict.
`over` says the episode has ended and not how.

This module runs on both sides, so it is standard library and numpy, from Python 3.11 on.
"""

from __future__ import annotations

import asyncio
import json
import math
import socket
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

WIRE = 1
"""The wire's version. Both ends say theirs in the hello, and unlike versions refuse each other."""
MAGIC = b"RGL1"
HEAD = struct.Struct(">4sII")
MAX_HEADER = 256 * 1024
"""The longest header either end reads. A header is names, shapes and one instruction."""
MAX_PAYLOAD = 64 * 1024 * 1024
"""The largest payload either end reads: three cameras at 1280 by 720, colour and depth, are
19.4 MB."""
MAX_ARRAYS = 64
DTYPES: dict[str, np.dtype[Any]] = {
    "u1": np.dtype("u1"),
    "f4": np.dtype("<f4"),
    "f8": np.dtype("<f8"),
}
"""What an array may hold: pictures, depth, and every other number."""

ACTION_SPACES = ("abs_ik", "joint")
ROLES = ("pilot", "watch")
PHASES = ("idle", "running", "over", "closing")
"""Before the first episode, during one, between two, and once the engine is shutting down."""
CODES = (
    "wire",  # another version of the wire, or a first message that was no hello
    "busy",  # another pilot is connected
    "role",  # a watcher asked for what only the pilot may
    "bad_request",  # malformed: the words say what of it
    "no_episode",  # none has begun
    "episode_over",  # the episode named is not the one running
    "closing",  # the engine is shutting down
)

STATE_WIDTH = 17
"""One reading as a row: time, steps, the tool's pose, the joints, the gripper (`State.row`)."""
TARGET_WIDTH = 8
NO_TURN = 1e-9
"""A quaternion shorter than this is no rotation, by the bound `geometry.unit` has: a body that
was never set reads as four zeros."""


class WireError(Exception):
    """What arrived is not this wire, or not all of it did. The connection is of no more use."""


class Refused(Exception):
    """The far end answered, and will not do it: `code` is one of `CODES`, the words are for a
    person or a pilot."""

    def __init__(self, code: str, why: str) -> None:
        super().__init__(why)
        self.code = code
        self.why = why


@dataclass(frozen=True)
class State:
    """One reading of the arm, with the episode's own clock.

    Any number but `steps` may be NaN, and the pose's quaternion may have no length, since a
    simulator's physics can blow up and what it then reads is what crosses: `readable` says
    whether this one can be acted on."""

    t: float
    """Simulated seconds since the episode began."""
    steps: int
    """Control steps played since the episode began."""
    tool: np.ndarray
    """`base_link`'s pose in the robot-root frame, `[x, y, z, qw, qx, qy, qz]`, metres."""
    q: np.ndarray
    """The arm's seven joints, radians."""
    gripper: float
    """The gripper's measured closure, 0 open and 1 closed, as RoboLab's `gripper_pos` gives it."""

    @property
    def readable(self) -> bool:
        return bool(
            math.isfinite(self.t)
            and np.isfinite(self.tool).all()
            and math.hypot(*self.tool[3:]) >= NO_TURN
            and np.isfinite(self.q).all()
            and math.isfinite(self.gripper)
        )

    def row(self) -> np.ndarray:
        return np.concatenate(
            (
                [float(self.t), float(self.steps)],
                np.asarray(self.tool, dtype=np.float64).reshape(7),
                np.asarray(self.q, dtype=np.float64).reshape(7),
                [float(self.gripper)],
            )
        )

    @classmethod
    def from_row(cls, row: np.ndarray) -> State:
        values = np.asarray(row, dtype=np.float64)
        if values.shape != (STATE_WIDTH,):
            raise WireError(f"a state is {STATE_WIDTH} numbers and this has shape {values.shape}")
        if not math.isfinite(values[1]) or values[1] < 0:
            raise WireError("a state's step count is not a count")
        return cls(
            t=float(values[0]),
            steps=int(values[1]),
            tool=values[2:9].copy(),
            q=values[9:16].copy(),
            gripper=float(values[16]),
        )


@dataclass(frozen=True)
class CameraSpec:
    """One camera the far end offers, before any picture is taken."""

    name: str
    width: int
    height: int


@dataclass(frozen=True)
class Camera:
    """One camera's picture with what turns its pixels into points."""

    name: str
    rgb: np.ndarray
    """`(height, width, 3)`, uint8."""
    depth: np.ndarray
    """`(height, width)`, float32: metres along the camera's axis, not along the ray, and inf where
    nothing was hit."""
    k: np.ndarray
    """The 3 by 3 intrinsic matrix, in pixels of `rgb`."""
    pose: np.ndarray
    """4 by 4, the camera in the robot-root frame at the moment of the picture: x right in the
    picture, y down, z the way it looks. The far end converts whatever its engine uses."""


@dataclass(frozen=True)
class Status:
    """What a watcher may know: enough to run episodes, and nothing the pilot is scored on."""

    phase: str = "idle"
    episode: int = 0
    """The far end's own count of episodes begun, from 1. Every `observe`, `act` and `end` names
    it, so a move meant for one episode never lands in the next."""
    run: int = -1
    """The engine's own index of this episode: RoboLab's run index within its task."""
    instruction: str = ""
    time_limit_s: float = 0.0
    t: float = 0.0
    steps: int = 0
    pilot: bool = False
    """Whether a pilot is connected."""
    waiting: bool = False
    """Whether the engine stands still, waiting for the pilot's next move."""
    ended_by_pilot: bool = False
    unasked: int = 0
    """How many of `steps` were played of what no LLM asked for: of an `act` that carried a `why`.
    A far end from before there was such a thing says nothing of it."""

    def header(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_header(cls, header: Mapping[str, Any]) -> Status:
        known = {name: header[name] for name in cls.__dataclass_fields__ if name in header}
        if known.get("phase") not in PHASES:
            raise WireError(f"a status of no phase this end knows: {known.get('phase')!r}")
        return cls(**known)


@dataclass(frozen=True)
class Message:
    """One message as it was read: `header` without the framing's own keys, and its arrays."""

    kind: str
    id: int
    header: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    def array(self, name: str, shape: Sequence[int | None], dtype: str = "f8") -> np.ndarray:
        """The array `name`, held to `shape` (None for any length) and `dtype`."""
        got = self.arrays.get(name)
        if got is None:
            raise WireError(f"{self.kind} carries no {name}")
        if len(got.shape) != len(shape) or any(
            want is not None and have != want for have, want in zip(got.shape, shape, strict=True)
        ):
            raise WireError(f"{self.kind}'s {name} has shape {got.shape}, not {tuple(shape)}")
        if got.dtype != DTYPES[dtype]:
            raise WireError(f"{self.kind}'s {name} holds {got.dtype}, not {DTYPES[dtype]}")
        return got


def encode(
    kind: str,
    id: int,
    header: Mapping[str, Any] | None = None,
    arrays: Mapping[str, np.ndarray] | None = None,
) -> bytes:
    """One message, whole. A number in the header that is not finite is refused here, since JSON
    has no word for it: numbers that may be NaN travel in an array."""
    listed: list[dict[str, Any]] = []
    parts: list[bytes] = []
    for name, value in (arrays or {}).items():
        array = np.asarray(value)
        code = next((c for c, d in DTYPES.items() if d == array.dtype), None)
        if code is None:
            raise WireError(f"{kind}'s {name} holds {array.dtype}, which this wire does not carry")
        listed.append({"name": name, "dtype": code, "shape": list(array.shape)})
        parts.append(np.ascontiguousarray(array, dtype=DTYPES[code]).tobytes())
    said = {**(header or {}), "kind": kind, "id": id, "arrays": listed}
    try:
        text = json.dumps(said, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except ValueError as e:
        raise WireError(f"{kind}: {e}") from e
    payload = b"".join(parts)
    if len(text) > MAX_HEADER or len(payload) > MAX_PAYLOAD:
        raise WireError(f"{kind} is too large to send: {len(text)} and {len(payload)} bytes")
    return HEAD.pack(MAGIC, len(text), len(payload)) + text + payload


def lengths(head: bytes) -> tuple[int, int]:
    """The header's and the payload's lengths from a message's first `HEAD.size` bytes, checked
    before anything is read or allocated for them."""
    magic, header, payload = HEAD.unpack(head)
    if magic != MAGIC:
        raise WireError(f"not this wire: a message began {magic!r}")
    if header > MAX_HEADER or payload > MAX_PAYLOAD:
        raise WireError(f"a message claims {header} and {payload} bytes, more than this wire takes")
    return int(header), int(payload)


def decode(text: bytes, payload: bytes) -> Message:
    """The message whose header and payload these are."""
    try:
        header = json.loads(text.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise WireError(f"a header that is not JSON: {e}") from e
    if not isinstance(header, dict):
        raise WireError("a header that is not an object")
    kind, id_, listed = header.pop("kind", None), header.pop("id", None), header.pop("arrays", [])
    if not isinstance(kind, str) or isinstance(id_, bool) or not isinstance(id_, int):
        raise WireError("a message with no kind or no id")
    if not isinstance(listed, list) or len(listed) > MAX_ARRAYS:
        raise WireError("a message whose list of arrays is not one")
    arrays: dict[str, np.ndarray] = {}
    at = 0
    for entry in listed:
        name, dtype, shape = _array_entry(entry)
        count = math.prod(shape)
        size = count * dtype.itemsize
        if at + size > len(payload):
            raise WireError(f"{kind}'s {name} runs past the payload")
        arrays[name] = np.frombuffer(payload, dtype=dtype, count=count, offset=at).reshape(shape)
        at += size
    if at != len(payload):
        raise WireError(f"{kind} carries {len(payload) - at} bytes no array claims")
    return Message(kind=kind, id=id_, header=header, arrays=arrays)


def _array_entry(entry: Any) -> tuple[str, np.dtype[Any], tuple[int, ...]]:
    if not isinstance(entry, dict):
        raise WireError("an array with no entry")
    name, code, shape = entry.get("name"), entry.get("dtype"), entry.get("shape")
    if not isinstance(name, str) or code not in DTYPES or not isinstance(shape, list):
        raise WireError(f"an array this wire does not carry: {entry!r}"[:200])
    if len(shape) > 4 or any(
        isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= MAX_PAYLOAD for n in shape
    ):
        raise WireError(f"{name} has a shape that is not one: {shape!r}"[:200])
    return name, DTYPES[code], tuple(shape)


def receive(sock: socket.socket) -> Message | None:
    """The next message off a blocking socket, or None when the other end closed between two."""
    head = _exactly(sock, HEAD.size, may_end=True)
    if head is None:
        return None
    header, payload = lengths(head)
    text = _exactly(sock, header)
    body = _exactly(sock, payload)
    assert text is not None and body is not None
    return decode(text, body)


def _exactly(sock: socket.socket, count: int, *, may_end: bool = False) -> bytes | None:
    got = bytearray(count)
    view = memoryview(got)
    at = 0
    while at < count:
        n = sock.recv_into(view[at:], count - at)
        if n == 0:
            if may_end and at == 0:
                return None
            raise WireError(f"the connection ended {count - at} bytes into a message")
        at += n
    return bytes(got)


async def receive_async(reader: asyncio.StreamReader) -> Message | None:
    """`receive`, off an asyncio stream."""
    try:
        head = await reader.readexactly(HEAD.size)
    except asyncio.IncompleteReadError as e:
        if not e.partial:
            return None
        raise WireError("the connection ended inside a message's head") from e
    header, payload = lengths(head)
    try:
        text = await reader.readexactly(header)
        body = await reader.readexactly(payload)
    except asyncio.IncompleteReadError as e:
        raise WireError("the connection ended inside a message") from e
    return decode(text, body)


def cameras_out(cameras: Sequence[Camera]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """An observation's cameras as a header list and arrays."""
    listed: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    for camera in cameras:
        height, width = camera.rgb.shape[:2]
        listed.append({"name": camera.name, "width": int(width), "height": int(height)})
        arrays[f"{camera.name}.rgb"] = np.asarray(camera.rgb, dtype=np.uint8)
        arrays[f"{camera.name}.depth"] = np.asarray(camera.depth, dtype=DTYPES["f4"])
        arrays[f"{camera.name}.k"] = np.asarray(camera.k, dtype=DTYPES["f8"])
        arrays[f"{camera.name}.pose"] = np.asarray(camera.pose, dtype=DTYPES["f8"])
    return listed, arrays


def cameras_in(message: Message) -> list[Camera]:
    """The cameras of an `observation`, each held to the shapes its entry claims."""
    listed = message.header.get("cameras")
    if not isinstance(listed, list):
        raise WireError("an observation with no list of cameras")
    found: list[Camera] = []
    for entry in listed:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise WireError("an observation with a camera of no name")
        name, height, width = entry["name"], entry.get("height"), entry.get("width")
        if not isinstance(height, int) or not isinstance(width, int):
            raise WireError(f"{name} has no size")
        found.append(
            Camera(
                name=name,
                rgb=message.array(f"{name}.rgb", (height, width, 3), "u1"),
                depth=message.array(f"{name}.depth", (height, width), "f4"),
                k=message.array(f"{name}.k", (3, 3)),
                pose=message.array(f"{name}.pose", (4, 4)),
            )
        )
    return found


def targets_in(message: Message, most: int) -> np.ndarray:
    """An `act`'s targets, held to between 1 and `most` rows of finite numbers. In `abs_ik` a row's
    quaternion is the pilot side's to make a unit one, and is refused where it is far from it."""
    targets = message.array("targets", (None, TARGET_WIDTH))
    if not 1 <= len(targets) <= most:
        raise Refused("bad_request", f"an act is 1 to {most} steps and this has {len(targets)}")
    if not np.isfinite(targets).all():
        raise Refused("bad_request", "a target that is not a number")
    return targets


Look = Callable[[Sequence[str] | None], Sequence[Camera]]
"""How the far end asks its engine for pictures of now, by camera name or all of them. Called on
the engine's own thread alone."""


__all__ = [
    "ACTION_SPACES",
    "CODES",
    "MAGIC",
    "MAX_HEADER",
    "MAX_PAYLOAD",
    "PHASES",
    "ROLES",
    "STATE_WIDTH",
    "TARGET_WIDTH",
    "WIRE",
    "Camera",
    "CameraSpec",
    "Look",
    "Message",
    "Refused",
    "State",
    "Status",
    "WireError",
    "cameras_in",
    "cameras_out",
    "decode",
    "encode",
    "lengths",
    "receive",
    "receive_async",
    "targets_in",
]
