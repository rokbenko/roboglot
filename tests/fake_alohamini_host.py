"""A behaviour twin of upstream's `alohamini_host.py`, on loopback sockets, with no robot.

Two of them, written from the host's source, since robots run either. `FakeAlohaMiniHost` is the
host as it was from ab4462b (2026-07-24), the commit Roboglot first read, until 2026-09-11.
`FakeAlohaMiniMainHost` is the one upstream's main has had since, as it is at the pin
(`adapters/alohamini/src/roboglot_alohamini/upstream_api.py`), and `FakeAlohaMiniOlderHost` is the
older one again in the turns that one counts. Each reproduces the semantics that
decide whether a stop is real, bugs included, because the bugs are the point. The first one's:

- `send_action` indexes `x.vel`, `y.vel` and `theta.vel` with no default, so a payload missing
  one raises **before** the lift is touched and before any bus write: the whole action is
  discarded and `last_cmd_time` is never refreshed.
- `LiftAxis.apply_action` is two independent `if key in action` blocks with no else. Neither
  key means no write at all, so the velocity register latches and the lift keeps travelling.
  Both keys means the velocity branch runs last and wins.
- `home()` leaves full-speed descent in that register, because upstream's zeroing write is
  commented out.
- the watchdog calls `stop_motion()`, which is the base and the lift and never the arms.

What neither can prove: serial timing, calibration, real camera behaviour, or whether the arms
physically move. They prove Roboglot's client is correct against our reading of the host, which
is what `docs/adapters/status.md` claims and no more.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections import deque
from io import BytesIO
from typing import Any
from uuid import uuid4

import zmq
from PIL import Image

ARM_JOINTS_6DOF = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)
ARM_JOINTS_5DOF = tuple(j for j in ARM_JOINTS_6DOF if j != "wrist_yaw")
VEL_KEYS = ("x.vel", "y.vel", "theta.vel")
LIFT_HEIGHT_KEY = "lift_axis.height_mm"
LIFT_VEL_KEY = "lift_axis.vel"
WATCHDOG_S = 1.0
LOOP_HZ = 30.0
HOME_DESCENT_VELOCITY = -1300
KP_VEL = 300.0
V_MAX = 1300.0
ON_TARGET_MM = 1.0

# The numbers of upstream's main, each at 92b05d1 under src/lerobot/robots/alohamini/
MAIN_LOOP_HZ = 50.0  # config_alohamini.py:193
MAIN_SOFT_MIN_MM, MAIN_SOFT_MAX_MM, MAIN_DESCENT_FLOOR_MM = 0.0, 600.0, 5.0  # lift_axis.py:27-29
MAIN_PENDING = 8  # alohamini_host.py:257
MM_PER_UNIT_S = 131.0 / 4096.0
"""How far the lift goes in a second for each unit of its register, 41.6 mm at `V_MAX`: the 131 mm
lead of an alohamini2 (model_specs.py:69), 4096 ticks a turn (lift_axis.py:57), and a unit of one
tick a second, as upstream converts the wheels' (alohamini.py:586-596). Nothing upstream states the
lift's own speed, and nobody here has measured one."""
ARM_UNITS_S = 200.0 * 2000.0 / 2730.0
"""How fast an arm joint goes, about 147 normalised units a second: `arm_goal_velocity`, 2000 ticks
a second (config_alohamini.py:139), over a shoulder pan calibrated over 240 degrees, 2730 ticks for
its 200 units. Nothing is lost to its acceleration, its load or the current limit, so an arm here is
as fast as upstream lets one be, and a real one is cut off sooner."""


def _tiny_jpeg(colour: tuple[int, int, int] = (200, 90, 30), size: int = 32) -> bytes:
    """One JPEG at quality 70, which is what the host encodes at."""
    buf = BytesIO()
    Image.new("RGB", (size, size), colour).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def state_keys(model: str) -> tuple[str, ...]:
    joints = ARM_JOINTS_5DOF if model == "alohamini1" else ARM_JOINTS_6DOF
    return (
        *(f"arm_{side}_{j}.pos" for side in ("left", "right") for j in joints),
        *VEL_KEYS,
        LIFT_HEIGHT_KEY,
    )


class FakeAlohaMiniHost:
    loop_hz = LOOP_HZ

    def __init__(
        self,
        *,
        model: str = "alohamini2",
        cameras: tuple[str, ...] = ("forward", "wrist_right"),
        arm_torque: bool = True,
        calibrated: bool = True,
        watchdog_s: float = WATCHDOG_S,
    ) -> None:
        self.ctx = zmq.Context()
        # LINGER 0 at creation so a fake left unclosed by a failing test cannot hold the
        # interpreter's exit in term(), which is forever with the default linger
        self.cmd = self.ctx.socket(zmq.PULL)
        self.cmd.setsockopt(zmq.LINGER, 0)
        self.cmd.setsockopt(zmq.CONFLATE, 1)
        self.cmd_port = self.cmd.bind_to_random_port("tcp://127.0.0.1")
        self.obs = self.ctx.socket(zmq.ROUTER)
        self.obs.setsockopt(zmq.LINGER, 0)
        self.obs.setsockopt(zmq.SNDHWM, 3)
        self.obs.setsockopt(zmq.RCVHWM, 3)
        self.obs_port = self.obs.bind_to_random_port("tcp://127.0.0.1")

        self.model = model
        self.cameras = cameras
        self.arm_torque = arm_torque
        self.calibrated = calibrated
        self.watchdog_s = watchdog_s
        self.frame = _tiny_jpeg()
        self.state: dict[str, float] = dict.fromkeys(state_keys(model), 0.0)
        self.state[LIFT_HEIGHT_KEY] = 120.0
        # home() ran and left full-speed descent in the register with no zero after it
        self.lift_goal_velocity: int = HOME_DESCENT_VELOCITY if calibrated else 0
        self.actions: list[dict[str, Any]] = []
        self.slow: set[str] = set()
        """State keys a goal does not land on at once: a servo takes its time, and a test says
        where one has got to by writing `state`."""
        self.rejected: list[dict[str, Any]] = []
        """Payloads that raised, exactly as the host's `except Exception` swallows them."""
        self.watchdog_trips = 0
        self._last_cmd = time.monotonic()
        self._running = False
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> str:
        return f"tcp://127.0.0.1:{self.cmd_port}?obs={self.obs_port}"

    # ── the host's own logic ────────────────────────────────────────────────────────

    def apply(self, action: dict[str, Any]) -> None:
        """`AlohaMini.send_action`, faithfully, including the order it does things in."""
        # base_goal_vel["x.vel"] and friends: no .get, no default. This raises before the
        # lift is touched and before any bus write, so the whole action is lost.
        vel = {k: float(action[k]) for k in VEL_KEYS}

        # self.lift.apply_action(action) comes next, and its two ifs are independent
        if LIFT_HEIGHT_KEY in action:
            err = float(action[LIFT_HEIGHT_KEY]) - self.state[LIFT_HEIGHT_KEY]
            v = 0.0 if abs(err) <= ON_TARGET_MM else max(-V_MAX, min(V_MAX, KP_VEL * err))
            self.lift_goal_velocity = int(v)
        if LIFT_VEL_KEY in action:
            # runs last, so a payload carrying both keys ends here and the lift freezes
            self.lift_goal_velocity = int(max(-V_MAX, min(V_MAX, int(action[LIFT_VEL_KEY]))))

        for key, value in action.items():
            if (
                key.endswith(".pos")
                and key in self.state
                and self.arm_torque
                and key not in self.slow
            ):
                self.state[key] = float(value)
        for key in VEL_KEYS:
            self.state[key] = vel[key]
        self.actions.append(dict(action))

    def observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = dict(self.state)
        obs["_image_encoding"] = "jpeg"
        obs["_images"] = list(self.cameras)
        # Roboglot's own host wrapper adds these; a stock host has neither
        obs["roboglot_arm_torque"] = self.arm_torque
        obs["roboglot_calibrated"] = self.calibrated
        return obs

    def _multipart(self) -> list[bytes]:
        parts = [json.dumps(self.observation()).encode("utf-8")]
        for cam in self.cameras:
            parts.extend([cam.encode("utf-8"), self.frame])
        return parts

    def pump(self) -> None:
        """One host cycle: command, watchdog, lift integration, then at most one reply."""
        try:
            action = dict(json.loads(self.cmd.recv_string(zmq.NOBLOCK)))
            try:
                self.apply(action)
                self._last_cmd = time.monotonic()
            except Exception:
                # the host logs and carries on, and crucially does NOT refresh last_cmd_time
                self.rejected.append(action)
        except zmq.Again:
            pass

        if time.monotonic() - self._last_cmd > self.watchdog_s:
            # robot.stop_motion(): the base and the lift, and never the arms
            if any(self.state[k] for k in VEL_KEYS) or self.lift_goal_velocity:
                self.watchdog_trips += 1
            for key in VEL_KEYS:
                self.state[key] = 0.0
            self.lift_goal_velocity = 0

        self.state[LIFT_HEIGHT_KEY] += self.lift_goal_velocity * (60.0 / V_MAX)

        with contextlib.suppress(zmq.Again):
            request = self.obs.recv_multipart(flags=zmq.NOBLOCK)
            identity, token = request[0], request[-1]
            self.obs.send_multipart([identity, token, *self._multipart()], flags=zmq.NOBLOCK)

    # ── running it like the robot would ─────────────────────────────────────────────

    def start(self) -> None:
        self._running = True

        def loop() -> None:
            while self._running:
                self.pump()
                time.sleep(1.0 / self.loop_hz)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def close(self) -> None:
        self.stop()
        self.cmd.close(linger=0)
        self.obs.close(linger=0)
        self.ctx.term()

    def __enter__(self) -> FakeAlohaMiniHost:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class FakeAlohaMiniMainHost(FakeAlohaMiniHost):
    """The same robot under the host upstream's main has now: what it takes, from whom, and how its
    lift is stopped are what changed for a client. Lines are at 92b05d1 (2026-12-17), under
    src/lerobot/robots/alohamini/.

    - **A command is checked whole before any of it moves anything.** One key outside the robot's
      state keys, or one value that is no finite number, and none of it is taken
      (alohamini_host.py:323-329). `lift_axis.vel` is such a key (alohamini.py:319, 335-336), so
      the stop that names it is refused with its wheels' zeros. What is not taken renews nothing
      (alohamini_host.py:349-350).
    - **One client at a time.** Another's command is dropped without a word
      (alohamini_host.py:330, command_owner.py:22-23), and a client that gives no name is "legacy"
      (command_owner.py:13). Only the watchdog frees the host (alohamini_host.py:370).
    - **The lift has no zero of its own.** Each command taken is one step from the height read in
      that cycle (alohamini.py:878), toward a target held to the lift's limits, and zero only
      within a millimetre of it (lift_axis.py:170-199). The height comes first where both keys do,
      and with neither nothing is written (200, 225).
    - **The watchdog waits for a first command**, so nothing zeroes what homing left in the lift's
      register before one is taken, and it fires once (alohamini_host.py:265, 351-355). It sends
      every arm joint to where it reads before it stops the base and the lift (365-368).
    - **An arm takes its time** to a goal (`arm_units_s`), so that watchdog finds one on its way and
      stops it there. The host keeps the goals it has taken and sends them again with each command
      (alohamini.py:845), so a joint no command names stays where it was last sent.
    - **A request is read before the motors are** (alohamini_host.py:288-300), so no answer is
      older than its request. Its pictures are encoded beside the loop, so it goes out a cycle
      later at the earliest, in its turn (400-443).
    - **The state says which host this is and who has it**: `_safety` (alohamini_host.py:386-396),
      which no host before 2026-09-11 sends. And when it last wrote arm goals, beside the time, on
      its own clock (alohamini.py:992, 998): each command it takes does, once it has any goal to
      write (926-936), and it has one from its first watchdog on at the latest.

    It counts time in its own turns, fifty to a second (config_alohamini.py:193), so what it does
    between two messages is the same on any machine."""

    loop_hz = MAIN_LOOP_HZ

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.turns = 0
        self.lift_speed = float(self.lift_goal_velocity)
        """What the lift does, where `lift_goal_velocity` is what its register says."""
        self.lift_follows = 1.0
        """How much of the way to its register's speed the lift gets in one turn. 1.0 is at once."""
        self.lift_held = False
        """The lift stays where it is, whatever its register says: it has met something, or its
        servo is off."""
        self.lift_speed_unread = False
        """The host's read of the lift's own speed fails, and it leaves the field out
        (lift_axis.py:152-155)."""
        self.owner: str | None = None
        self.epoch = 0
        self.session = uuid4().hex
        self.arm_units_s = ARM_UNITS_S
        """How far a joint goes toward its goal in a second. One in `slow` goes nowhere."""
        self.arm_goals: dict[str, float] = {}
        self.dropped: list[dict[str, Any]] = []
        """Commands from a client other than the one that has control, which no log names."""
        self.other_client: dict[str, float] | None = None
        """What another client, upstream's own, sends each turn that Roboglot sends nothing."""
        self._sequences: dict[str, int] = {}
        self._arms_written_at: float | None = None
        self._armed = False
        self._taken_at = 0
        self._sampled: dict[str, float] = {}
        self._pending: deque[tuple[int, list[bytes]]] = deque()

    def checked(self, action: dict[str, Any]) -> dict[str, float]:
        """alohamini_host.py:322-329: every key and every value, before any of it moves anything."""
        taken: dict[str, float] = {}
        for key, value in action.items():
            number = float(value)
            if key not in self.state or not math.isfinite(number):
                raise ValueError(f"Invalid actuator target: {key}")
            taken[key] = number
        if not taken:
            raise ValueError("Received command contains no finite numeric action values.")
        return taken

    def apply(self, action: dict[str, Any]) -> None:
        """`AlohaMini.send_action`, of a command that was checked."""
        taken = self.checked(action)
        if LIFT_HEIGHT_KEY in taken:  # with neither of its keys, nothing is written (225)
            self.lift_goal_velocity = self._step(taken[LIFT_HEIGHT_KEY])
        for key in VEL_KEYS:  # one left out is zero (alohamini.py:863)
            self.state[key] = taken.get(key, 0.0)
        # every arm goal ever taken goes out again with each command (alohamini.py:845)
        goals = {k: v for k, v in taken.items() if k.endswith(".pos")}
        self._write_arms({**self.arm_goals, **goals})

    def _write_arms(self, goals: dict[str, float]) -> None:
        """alohamini.py:926-936."""
        self.arm_goals = goals
        if goals:
            self._arms_written_at = self.turns / self.loop_hz

    def _step(self, target_mm: float) -> int:
        """lift_axis.py:170-198."""
        target = min(max(target_mm, MAIN_SOFT_MIN_MM), MAIN_SOFT_MAX_MM)
        height = self.state[LIFT_HEIGHT_KEY]
        err = target - height
        v = 0.0 if abs(err) <= ON_TARGET_MM else max(-V_MAX, min(V_MAX, KP_VEL * err))
        if v < 0 and height <= MAIN_DESCENT_FLOOR_MM:
            v = 0.0
        if (height >= MAIN_SOFT_MAX_MM and v > 0) or (height <= MAIN_SOFT_MIN_MM and v < 0):
            v = 0.0
        return int(v)

    def _accept(self, who: dict[str, Any]) -> bool:
        """command_owner.py:12-33."""
        client = who.get("client_id", "legacy")
        if who and (who["control_epoch"], who["host_session_id"]) != (self.epoch, self.session):
            return False
        if self.owner is not None and self.owner != client:
            return False
        if who:
            if who["sequence"] <= self._sequences.get(client, -1):
                return False
            self._sequences[client] = who["sequence"]
        self.owner = client
        return True

    def _take(self, text: str) -> None:
        """alohamini_host.py:308-347."""
        action = dict(json.loads(text))
        who = action.pop("_command", {})
        try:
            self.checked(action)
        except Exception:
            self.rejected.append(action)  # which the host logs, and goes on (337-338)
            return
        if not self._accept(who):
            self.dropped.append(action)
            return
        self.apply(action)
        self._armed, self._taken_at = True, self.turns
        self.actions.append(action)

    def _watch(self) -> None:
        """alohamini_host.py:351-370."""
        if not self._armed or self.turns - self._taken_at <= self.watchdog_s * self.loop_hz:
            return
        self.watchdog_trips += 1
        self._write_arms({k: v for k, v in self.state.items() if k.endswith(".pos")})
        for key in VEL_KEYS:
            self.state[key] = 0.0
        self.lift_goal_velocity = 0
        self._armed = False
        self.owner = None
        self.epoch += 1

    def as_upstreams_client(self, action: dict[str, float]) -> str:
        """`action` as upstream's own client sends it, saying who it is and that it has read what
        the host last said (alohamini_client.py:661-669)."""
        client = "c0ffee"
        who = {
            "client_id": client,
            "sequence": self._sequences.get(client, 0) + 1,
            "host_session_id": self.session,
            "control_epoch": self.epoch,
        }
        return json.dumps({**action, "_command": who})

    def observation(self) -> dict[str, Any]:
        # the motors as they were read before the command, and who has control as it is after it
        obs = {**super().observation(), **self._sampled}
        if self.lift_speed_unread:
            obs.pop(LIFT_VEL_KEY, None)
        # one with no arm in its state was started with `--no_follower`, and that one has written
        # none since it started (alohamini.py:240-244, 302, 926-936)
        armless = not any(key.startswith("arm_") for key in self.state)
        obs["_robot_metadata"] = {  # alohamini_host.py:128-140
            "schema_version": 1,
            "robot_model": self.model,
            "motors": {},
            "cameras": list(self.cameras),
            "lift_axis": {
                "soft_min_mm": MAIN_SOFT_MIN_MM,
                "soft_max_mm": MAIN_SOFT_MAX_MM,
                "descent_floor_mm": MAIN_DESCENT_FLOOR_MM,
            },
        }
        obs["_safety"] = {  # alohamini_host.py:386-396 and alohamini.py:989-999
            "version": 1,
            "host_session_id": self.session,
            "sampled_at_monotonic_s": self.turns / self.loop_hz,
            "requested_targets": dict(self.arm_goals),
            "accepted_targets": dict(self.arm_goals),
            "accepted_at_monotonic_s": None if armless else self._arms_written_at,
            "watchdog_active": self.epoch > 0 and not self._armed,
            "watchdog_events": self.watchdog_trips,
            "command_watchdog_timeout_s": self.watchdog_s,
            "command": {},
            "control_owner": self.owner,
            "control_epoch": self.epoch,
            "target_source": "command" if self._armed else "none",
        }
        return obs

    def turn(
        self, command: str | None = None, request: tuple[bytes, bytes] | None = None
    ) -> list[list[bytes]]:
        """One turn of the host's loop (alohamini_host.py:279-450), with the newest command there
        is and at most one request, and the answers it sends by its end, each as its frames."""
        self.turns += 1
        self.lift_speed += (self.lift_goal_velocity - self.lift_speed) * self.lift_follows
        if self.lift_held:
            self.lift_speed = 0.0
        else:  # down to the end that homing found and called nothing (lift_axis.py:140)
            went = self.lift_speed * MM_PER_UNIT_S / self.loop_hz
            self.state[LIFT_HEIGHT_KEY] = max(0.0, self.state[LIFT_HEIGHT_KEY] + went)
        reach = self.arm_units_s / self.loop_hz if self.arm_torque else 0.0
        for key in self.arm_goals.keys() - self.slow:
            off = self.arm_goals[key] - self.state[key]
            self.state[key] += max(-reach, min(reach, off))
        # the servo's own speed beside it, whose sign is the servo's (lift_axis.py:41, 151-153)
        self._sampled = {**self.state, LIFT_VEL_KEY: int(-self.lift_speed)}
        if command is None and self.other_client is not None:
            command = self.as_upstreams_client(self.other_client)
        if command is not None:
            self._take(command)
        self._watch()
        if request is not None:
            identity, token = request
            obs = self.observation()
            pictures = [] if token.endswith(b":state") else list(self.cameras)  # 145
            obs["_images"] = pictures
            parts = [identity, token, json.dumps(obs).encode("utf-8")]
            for cam in pictures:
                parts.extend([cam.encode("utf-8"), self.frame])
            self._pending.append((self.turns + (1 if pictures else 0), parts))
        ready: list[list[bytes]] = []
        while self._pending and self._pending[0][0] <= self.turns:
            ready.append(self._pending.popleft()[1])
        return ready

    def pump(self) -> None:
        request: tuple[bytes, bytes] | None = None
        command: str | None = None
        if len(self._pending) < MAIN_PENDING:
            with contextlib.suppress(zmq.Again):
                asked = self.obs.recv_multipart(flags=zmq.NOBLOCK)
                request = (asked[0], asked[-1])
        with contextlib.suppress(zmq.Again):
            command = self.cmd.recv_string(zmq.NOBLOCK)
        for parts in self.turn(command, request):
            with contextlib.suppress(zmq.Again):
                self.obs.send_multipart(parts, flags=zmq.NOBLOCK)


class FakeAlohaMiniOlderHost(FakeAlohaMiniMainHost):
    """The same robot under a host from before 2026-09-11, in main's turns: the control for what
    Roboglot says to both, with the same lift, the same arms and the same clock. `FakeAlohaMiniHost`
    is that host on a clock of its own, and the one to read for what it does with a payload. What is
    another here than on main:

    - its state has no `_safety`, it takes commands from anybody, and any key it knows;
    - it has a zero for the lift, its velocity, which wins over a height (lift_axis.py:167, 193 at
      ab4462b);
    - its watchdog leaves the arms to the goals they have (alohamini_host.py:188-193 at ab4462b).
      From 2026-09-08 to 2026-09-11 it sent them to where they read, as main's does, with nothing in
      the state to tell it by (alohamini_host.py:322-343 at 004cedd): `holds_arms`."""

    def __init__(self, *, holds_arms: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.holds_arms = holds_arms
        # at ab4462b its second runs from the start (155, 188), and at 004cedd from a first command
        self._armed = not holds_arms

    def checked(self, action: dict[str, Any]) -> dict[str, float]:
        return {key: float(value) for key, value in action.items()}

    def apply(self, action: dict[str, Any]) -> None:
        super().apply(action)
        if LIFT_VEL_KEY in action:
            self.lift_goal_velocity = int(action[LIFT_VEL_KEY])

    def _accept(self, who: dict[str, Any]) -> bool:
        return True

    def _watch(self) -> None:
        goals = dict(self.arm_goals)
        super()._watch()
        if not self.holds_arms:
            self.arm_goals = goals

    def observation(self) -> dict[str, Any]:
        obs = super().observation()
        del obs["_safety"], obs["_robot_metadata"]
        return obs
