"""The robolab adapter: the simulated DROID Franka of NVIDIA's RoboLab-120, as a Roboglot robot.

Not one of the robots in Roboglot's catalogue and in no extra but its own: a benchmark's arm, which
exists only while RoboLab's process runs it. Roboglot starts no simulator. RoboLab runs in its own
Python with this package's far end beside it (`farend/`, `bridge/robolab/`), and this adapter
speaks to that over loopback.

Two backends. `sim` is RoboLab. `mock` is the same transport and the same far end over a small
tabletop world, for the suite and for a rehearsal with no GPU.

What the pilot can do is `verbs.py`'s, and this file knows none of it by name: the manifest is
built from what `robolab_verbs()` returns, each under the one condition they share, that the
episode is still running.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from PIL import Image

from roboglot.adapters.base import AdapterError, RestResult, camera_urls, refuse_rest_pose
from roboglot.adapters.catalogue import Connect, Tier
from roboglot.adapters.manifest import (
    Datasheet,
    Figure,
    Frame,
    Health,
    RobotManifest,
    SafetyAuthority,
    VerbSpec,
    verb_spec,
)
from roboglot.transport.base import Ack, CameraFrame, Intent, RobotState, TransportError
from roboglot.verbs.core import CORE
from roboglot.verbs.registry import NoParams, Precondition, Verb, VerbContext, VerbResult
from roboglot_robolab.verbs import conditions as _conditions
from roboglot_robolab.verbs import robolab_verbs

if TYPE_CHECKING:
    import numpy as np

    from roboglot_robolab.farend.geometry import Window
    from roboglot_robolab.transport import RoboLabTransport, Seen

__version__ = "0.37.0"
"""Kept in step with Roboglot's own version by scripts/set_version.py. It lives here rather
than being read from the core, because this file is all an adapter's sdist contains."""

BACKENDS = ("mock", "sim")
DEFAULT_ID = "droid-01"
STATUS = "a benchmark's simulated arm: mock rehearsed, sim not run yet"
SUMMARY = "the simulated DROID Franka of NVIDIA's RoboLab-120"
EXTRA = "roboglot[robolab]"
TIERS = {
    "mock": Tier("rehearsed"),
    # no owner and no date, because nobody has named either: a run on the simulator gives both
    "sim": Tier("bound", note="RoboLab's simulator, which it has never run on"),
}
FAMILY = "arm"
ROUTE = "bridge"
CONNECT = {
    "sim": Connect(
        address="`127.0.0.1:PORT`, the far end's port on this machine, or `127.0.0.1:PORT/N` for "
        "its episode N and no other. The wire has no password, so another machine's is reached "
        "through an SSH tunnel",
        default="127.0.0.1:8795",
        example="127.0.0.1:8795",
        camera="none: the simulator's own cameras come with it",
        on_robot="RoboLab with this package's far end (`bridge/robolab/run.py`), and an episode "
        "of it running",
        first="Where RoboLab runs on another machine: `ssh -L 8795:127.0.0.1:8795 THAT-MACHINE`",
        docs="docs/guides/robolab/README.md",
    )
}

NO_REST_POSE = (
    "a benchmark's arm is parked nowhere: its simulator puts it where each episode starts, and a "
    "move at the end of one that the pilot did not ask for would count as the pilot's"
)
"""Why `go_to_rest()` answers none, and why `make()` refuses a recorded rest pose."""

STOP_SAYS = (
    "End whatever move is under way. Nothing is sent, because nothing has to be: time passes only "
    "while a move plays, so the arm ends the part of it that is playing, two seconds at most, and "
    "stands still."
)
"""The `stop` verb's description, since the core's speaks of a body that has to be told."""
STOPPED = (
    "stopped: no more of a move is sent, and the arm stands still as soon as the part it is in has "
    "played"
)
"""What `stop` answers. The core's words are that a velocity was zeroed, which nothing here has."""

NOT_OFFERED = {
    **dict.fromkeys(
        ("pick", "place"),
        "nothing here chooses a grasp or a path: the pilot does, one move at a time",
    ),
    "manipulate": "no learned policy drives this arm",
    "move_joints": "the pilot moves the gripper's fingertips, and the joints follow",
}
"""The verbs other arms have and this one leaves out, with why, for `extras.not_offered`."""

FIRST_CAMERA_FOV_DEG = 104.0
"""How wide the first camera sees: 2 atan(5.376 / 2 / 2.1), by the aperture and the focal length
RoboLab gives its shoulder cameras (`robolab/variations/camera.py` at 364f1b88). From reading. It is
what a detector measures through where one is asked for; the tools here use the lens that comes with
every picture."""

BLURB = (
    "a Franka arm with a two-finger gripper, fixed at a table and seen from over its shoulder and "
    "from its wrist. Time passes only while a move plays, so looking and thinking cost none of it"
)
"""What the pilot is told it flies, after the words "which is". Nothing that it is handed here says
that the arm is simulated or by what: the benchmark's form wants no description of its simulator in
what a policy takes in."""

FRANKA = "Franka Research 3 datasheet v2.6, July 2026"
"""Whose figures the arm's are: the ones Roboglot's own described body carries
(`roboglot/adapters/bodies/franka-research-3.yaml`). RoboLab's arm is that arm's predecessor by its
joints' names, `panda_joint1` to `panda_joint7` (`robolab/robots/droid.py` at 364f1b88)."""
ROBOTIQ = "Robotiq 2F-85 product sheet"
"""Whose figure the gripper's is: an 85 mm stroke
(blog.robotiq.com, Product-sheet-Adaptive-Grippers-EN.pdf)."""


def _datasheet() -> Datasheet:
    return Datasheet(
        manipulator="gripper",
        arms=1,
        tethered=True,
        terrain="indoor_flat",
        mass_kg=Figure(value=18.3, confidence="official", source=FRANKA, note="the arm alone"),
        dof=Figure(
            value=8, confidence="official", source=FRANKA, note="7 axes, and the gripper's one"
        ),
        payload_kg=Figure(
            value=3,
            confidence="official",
            source=FRANKA,
            note="at the flange, so the gripper's own mass comes out of it",
        ),
        reach_m=Figure(
            value=0.855,
            confidence="official",
            source=FRANKA,
            note="the arm's own at full stretch, and less with its fingers pointing down",
        ),
        cannot=[
            "move its base: what is out of reach from where it stands stays out of reach",
            f"take hold of anything wider than the 85 mm its gripper opens to ({ROBOTIQ})",
        ],
        notes=["these figures are the real arm's, by its makers"],
    )


async def _stop(ctx: VerbContext, _: NoParams) -> VerbResult:
    await ctx.transport.stop()
    return VerbResult.success(STOPPED)


STOP = dataclasses.replace(CORE["stop"], description=STOP_SAYS, execute=_stop)
"""The core's `stop`, always allowed and never waiting, in words that are true of this arm."""


def _verb_specs() -> list[VerbSpec]:
    """Every verb there is, the core's under the core's names, and `stop` last."""
    own = implementations()
    specs = [verb_spec(verb, core=name in CORE) for name, verb in own.items() if name != "stop"]
    return [*specs, verb_spec(own["stop"], core=True)]


def robolab_manifest(
    backend: str, robot_id: str | None = None, *, connected: Mapping[str, Any] | None = None
) -> RobotManifest:
    """The arm as data. The same before and after a connection, but for `connected`, what the far
    end said of itself, which goes in the extras so that a record says what was flown."""
    verbs = _verb_specs()
    return RobotManifest(
        id=robot_id or DEFAULT_ID,
        vendor="Franka Robotics",
        model="DROID Franka",
        embodiment="arm",
        mobility="none",
        intents=["pose", "gripper"],
        sensors=["camera", "joint_state"],
        verbs=verbs,
        preconditions={v.name: ["episode_running"] for v in verbs if v.name != "stop"},
        # no brake of its own and no deadman, and none is missed: the simulator stands still
        # whenever Roboglot sends nothing, which is all that a silence can do to it
        safety_authority=SafetyAuthority(native="none", deadman=False, heartbeat_hz=2.0),
        frame=Frame(
            reference="base",
            note="metres from the arm's base: x forward over the table, y to the arm's left, z up",
        ),
        limits={"camera_fov_deg": FIRST_CAMERA_FOV_DEG},
        backend=backend,
        blurb=BLURB,
        datasheet=_datasheet(),
        extras={"not_offered": dict(NOT_OFFERED), **(connected or {})},
    )


class RoboLabAdapter:
    """A `RobotAdapter` over `RoboLabTransport`, on either backend. What a verb finds on
    `ctx.transport` is this, so everything the transport promises a verb is passed on by name."""

    name = "robolab"
    supports_hand_off = False
    supports_rest_pose = False
    rest_pose_refusal = NO_REST_POSE
    """Why `roboglot robot rest-pose` records no pose for it, in the words `go_to_rest()` gives."""

    def __init__(self, transport: RoboLabTransport, *, robot_id: str | None = None) -> None:
        self.transport = transport
        self.backend = transport.name
        self.robot_id = robot_id or DEFAULT_ID
        self.manifest: RobotManifest | None = None

    async def connect(self) -> RobotManifest:
        await self.transport.connect()
        self.manifest = robolab_manifest(self.backend, self.robot_id, connected=self._flown())
        return self.manifest

    def _flown(self) -> dict[str, Any]:
        """What the far end said of itself."""
        return {
            "engine": self.transport.engine,
            "versions": dict(self.transport.versions),
            "action_space": self.transport.action_space,
            "step_s": self.transport.step_s,
            "cameras": [camera.name for camera in self.transport.cameras],
            "camera_sizes": {
                camera.name: [camera.width, camera.height] for camera in self.transport.cameras
            },
        }

    async def disconnect(self) -> None:
        await self.transport.close()

    async def close(self) -> None:
        await self.disconnect()

    @property
    def close_bound_s(self) -> float:
        return self.transport.close_bound_s

    # ── the arm ─────────────────────────────────────────────────────────────────────────────

    async def get_state(self) -> RobotState:
        return await self.transport.get_state()

    async def send_intent(self, intent: Intent) -> Ack:
        return await self.transport.send_intent(intent)

    def let_off(self, load_n: float | None = None) -> None:
        self.transport.let_off(load_n)

    async def stop(self) -> None:
        await self.transport.stop()

    @property
    def stop_error(self) -> str | None:
        return self.transport.stop_error

    def now(self) -> float:
        return self.transport.now()

    async def sleep(self, seconds: float) -> None:
        await self.transport.sleep(seconds)

    @property
    def step_s(self) -> float:
        """How long one control step is, simulated seconds, or 0 before there is a connection."""
        return self.transport.step_s

    @property
    def last_trace(self) -> np.ndarray | None:
        return self.transport.last_trace

    @property
    def move_lock(self) -> asyncio.Lock:
        return self.transport.move_lock

    async def go_to_rest(self) -> RestResult:
        return RestResult.none(NO_REST_POSE)

    # ── its cameras ─────────────────────────────────────────────────────────────────────────

    async def look(self) -> Seen:
        return await self.transport.look()

    @property
    def last_look(self) -> Seen | None:
        return self.transport.last_look

    async def get_frame(self) -> Image.Image | None:
        return await self.transport.get_frame()

    async def get_frames(self) -> list[CameraFrame]:
        return await self.transport.get_frames()

    @property
    def camera_keys(self) -> tuple[str, ...]:
        return self.transport.camera_keys

    @property
    def picture_format(self) -> str:
        return self.transport.picture_format

    @property
    def camera_error(self) -> str | None:
        return self.transport.camera_error

    @property
    def window(self) -> Window | None:
        return self.transport.window

    def set_window(self, window: Window | None) -> None:
        self.transport.set_window(window)

    # ── its link ────────────────────────────────────────────────────────────────────────────

    async def heartbeat(self) -> None:
        await self.transport.heartbeat()

    async def health(self) -> Health:
        try:
            await self.transport.heartbeat()
            state = await self.transport.get_state()
        except TransportError as e:
            return Health(ok=False, reason=str(e))
        shown = ("episode", "over", "seconds_left", "gripper")
        return Health(
            ok=True, extras={**self._flown(), **{key: state.extras[key] for key in shown}}
        )

    def subscribe(self, topic: str) -> AsyncIterator[dict[str, Any]]:
        return self.transport.subscribe(topic)

    # ── its verbs ───────────────────────────────────────────────────────────────────────────

    def preconditions(self) -> dict[str, Precondition]:
        return conditions()

    def implementations(self) -> dict[str, Verb]:
        return implementations()

    @property
    def mobility(self) -> str:
        return "none"


# ── what the factory calls ──────────────────────────────────────────────────────────────────


def describe(backend: str, robot_id: str | None = None) -> RobotManifest:
    """Static, and what a connected arm reads as but for what its far end says of itself."""
    return robolab_manifest(backend, robot_id)


def implementations() -> dict[str, Verb]:
    return {"stop": STOP, **robolab_verbs()}


def conditions() -> dict[str, Precondition]:
    return _conditions()


def make(
    backend: str,
    *,
    robot_id: str | None = None,
    address: str | None = None,
    camera_url: str | Sequence[str] | None = None,
    token: str | None = None,
    rest_pose: dict[str, float] | None = None,
) -> RoboLabAdapter:
    """`address` is `sim`'s far end, on this machine alone, and with `/N` at its end that far end's
    episode N alone (`transport.parse_address`). `mock` starts its own world when it connects and
    not before, and takes none. Both refuse a rest pose and a camera url, which have nowhere to go.
    `token` is accepted and unused, as the factory calls every adapter's `make` with the same
    keywords: the wire has no password, which is why it is kept to one machine."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown robolab backend {backend!r}; choose one of {BACKENDS}")
    refuse_rest_pose("robolab", rest_pose)
    if camera_urls(camera_url):
        raise AdapterError(
            f"robolab:{backend} has the simulator's own cameras, so --camera-url has nowhere to go"
        )
    from roboglot_robolab.transport import RoboLabTransport

    if backend == "mock":
        if address:
            raise AdapterError(
                "robolab:mock starts a world of its own and connects to that, so --address has "
                "nowhere to go: robolab:sim connects to a far end that is running"
            )
        from roboglot_robolab.mock import FakeWorld

        transport = RoboLabTransport(name="mock", world=FakeWorld())
    else:
        transport = RoboLabTransport(address, name="sim")
    return RoboLabAdapter(transport, robot_id=robot_id)


__all__ = [
    "BACKENDS",
    "CONNECT",
    "DEFAULT_ID",
    "TIERS",
    "RoboLabAdapter",
    "conditions",
    "describe",
    "implementations",
    "make",
    "robolab_manifest",
]
