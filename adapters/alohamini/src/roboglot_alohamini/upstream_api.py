"""The only file in Roboglot allowed to spell an AlohaMini name (ADR-0027).

Every constant is tagged VERIFIED (read from upstream source, link given) or UNVERIFIED (an
assumption of ours, with what Roboglot does about it). `docs/adapters/alohamini/README.md` is the
human-readable version; `tests/test_upstream_api.py` proves UNVERIFIED names are only
reachable from the experimental `zmq` backend.

Source of truth: https://github.com/liyiteng/lerobot_alohamini at commit
92b05d1a3978577fa87f84f6ed0f17beed8e4c8b (main, 2026-12-17; read 2026-12-18). A commit hash is the
only pin available: the newest of its releases, v0.6.0 (2026-07-12), has a host that pushes its
observations unasked (a zmq.PUSH, alohamini_host.py:36 there), which Roboglot's DEALER cannot read.
The hardware repository
https://github.com/liyiteng/AlohaMini (commit 17c6a98d, 2026-07-01) holds the CAD and the bill
of materials and no software Roboglot uses: its own README says lerobot_alohamini is the single
source of truth for software.

Robots run two kinds of host, and Roboglot speaks to both. 9e5eb5a (2026-09-11) is where they part:
from it on the host checks a command whole and takes one client's at a time, and from the same
commit on its state carries `_safety`, which no host before it sends, so that one field tells them
apart. Read at every commit to its package from ab4462b713aeb24d0473f1ec6c8812290ab19510 (main,
2026-07-24), which Roboglot read first, on 2026-09-05, to the pin. The refs below are the newer
host's, at the pin. Where Roboglot's code still rests on what the older one does, the ref it belongs
to says so in its note, with the line at ab4462b, and the one number Roboglot takes from the older
host alone, its loop's rate, has a ref of its own: the commit that made it 50, which the nightly
does not read as a file, since what an older commit says never moves.

From the pin on, a host holds an arm joint that strains and makes no headway, against something or
under too heavy a load, where it reads, until a goal for it comes back the other way or the host
restarts, and an arm's over-current no longer ends it (`STALLED_JOINT_IS_HELD`,
`ARM_OVERCURRENT_IS_ONLY_WARNED_OF`). Its answers differ from those of the host before it in naming
a joint it holds, which Roboglot does not read, and in the time it last wrote the arms, which a
hold set between two commands moves, as a hand's hold already did: that can only make a stop read
as taken sooner (`COMMAND_WRITES_THE_ARMS`). Nothing Roboglot sends changes for it, and an arm verb
ends on what the joints read on either.

Roboglot never imports it. The project is a **fork of LeRobot that calls itself `lerobot`**, is
not published to PyPI, and installs only from a 133 MB git clone on Python 3.12 with torch. A
name collision with HuggingFace's own package is not a dependency Roboglot can express, so the
adapter speaks the ZeroMQ host protocol below and imports nothing.

Nothing here has been run against an AlohaMini.
"""

from __future__ import annotations

from roboglot.upstream import UpstreamRef

REPO = "https://github.com/liyiteng/lerobot_alohamini"
PIN = "92b05d1a3978577fa87f84f6ed0f17beed8e4c8b"  # main, 2026-12-17
READ_ON = "2026-12-18"
FIFTY_HZ = "df180ca52edf0d4cfecc2fc4b4ce586f1b85a137"  # 2026-08-29, in main from 2026-09-09: 50 Hz

REPO_HW = "https://github.com/liyiteng/AlohaMini"
PIN_HW = "17c6a98d79881a45ab869c1f392ed89c0723a298"  # main, 2026-07-01


def src(path: str, line: int | None = None) -> str:
    return f"{REPO}/blob/{PIN}/{path}" + (f"#L{line}" if line else "")


def hw(path: str, line: int | None = None) -> str:
    return f"{REPO_HW}/blob/{PIN_HW}/{path}" + (f"#L{line}" if line else "")


_ROOT = "src/lerobot/robots/alohamini"
_ROBOT = f"{_ROOT}/alohamini.py"
_CONFIG = f"{_ROOT}/config_alohamini.py"
_HOST = f"{_ROOT}/alohamini_host.py"
_OWNER = f"{_ROOT}/command_owner.py"
_CLIENT = f"{_ROOT}/alohamini_client.py"
_LIFT = f"{_ROOT}/lift_axis.py"
_SPECS = f"{_ROOT}/model_specs.py"

LICENCE = "Apache-2.0"

# ── the ZeroMQ host protocol ─────────────────────────────────────────────────────────────

PORT_ZMQ_CMD = UpstreamRef(
    "5555",
    "VERIFIED",
    src(_HOST, 39),
    "AlohaMiniHostConfig.port_zmq_cmd (config_alohamini.py:175), which the host BINDS zmq.PULL "
    "to, so Roboglot CONNECTS PUSH.",
)
PORT_ZMQ_OBSERVATIONS = UpstreamRef(
    "5556",
    "VERIFIED",
    src(_HOST, 47),
    "AlohaMiniHostConfig.port_zmq_observations (config_alohamini.py:176), which the host BINDS "
    "zmq.ROUTER to, so Roboglot CONNECTS DEALER. This is request/reply, not a stream: nothing "
    "arrives unasked.",
)
BINDS_EVERY_ADDRESS = UpstreamRef(
    "tcp://*:",
    "VERIFIED",
    src(_HOST, 39),
    "how the host binds both its sockets, there and on line 47, as at ab4462b (lines 34 and 42), "
    "and the camera stream its own, from a thread of its own, with --camera-stream "
    "(camera_stream.py:172): every address the robot has. AlohaMiniHostConfig has no field for "
    "another, and the host no flag. Nothing on the wire is authenticated, so Roboglot's host "
    "wrapper refuses to start that way unless --allow-no-token, and its --bind puts one address "
    "in place of the star as each socket binds.",
)
CMD_SOCKET_CONFLATE = UpstreamRef(
    "zmq.CONFLATE = 1",
    "VERIFIED",
    src(_HOST, 38),
    "on the command socket only. Only the newest command survives, so Roboglot merges every "
    "pending intent into one action and sends exactly once per tick.",
)
OBSERVATION_REQUEST_WINDOW = UpstreamRef(
    "3",
    "VERIFIED",
    src(_HOST, 45),
    "observation_request_window (config_alohamini.py:178), as SNDHWM and on the next line RCVHWM "
    "of the ROUTER. The host consumes at most one request credit per loop, so a client may have a "
    "few requests in flight.",
)
OBSERVATION_REQUEST_REPLY = UpstreamRef(
    "recv_multipart / send_multipart",
    "VERIFIED",
    src(_HOST, 290),
    "the client sends a token, the host replies [identity, token, *observation_parts] "
    "(line 438). DEALER strips the identity, so Roboglot sees [token, state_json, ...]. The "
    "request is read before the motors are (line 300), so no answer is older than its request. Its "
    "pictures are encoded beside the loop, so it goes out a cycle later at the earliest, in its "
    "turn. A token that ends in :state gets no pictures (line 145), and Roboglot's are digits. At "
    "ab4462b the motors were read first (alohamini_host.py:196, 205).",
)
OBSERVATION_MULTIPART = UpstreamRef(
    "build_observation_multipart",
    "VERIFIED",
    src(_HOST, 69),
    "parts[0] is the state as JSON; each camera then adds two frames, its name and its JPEG "
    "bytes (line 102).",
)
IMAGE_ENCODING = UpstreamRef(
    '"_image_encoding": "jpeg"',
    "VERIFIED",
    src(_HOST, 86),
    "always jpeg at this pin. A legacy base64-in-JSON path still exists in upstream's client, "
    "so Roboglot refuses any other value rather than guessing.",
)
IMAGES_LIST = UpstreamRef(
    '"_images"',
    "VERIFIED",
    src(_HOST, 104),
    "the host names the cameras it actually sent, and rewrites parts[0] afterwards (line 105) "
    "so the list really is in the JSON. Upstream's own client discards it; Roboglot reads it, "
    "which is how the manifest describes itself instead of trusting a config it cannot see.",
)
CAMERA_JPEG_QUALITY = UpstreamRef(
    "cv2.IMWRITE_JPEG_QUALITY, 70",
    "VERIFIED",
    src(_HOST, 95),
    "fixed, with no config knob: Roboglot never sees a raw sensor frame. A camera that fails to "
    "encode is skipped entirely rather than sent empty (line 98).",
)
WATCHDOG_TIMEOUT_MS = UpstreamRef(
    "1000",
    "VERIFIED",
    src(_CONFIG, 190),
    "AlohaMiniHostConfig.watchdog_timeout_ms. Counted from the last command that was taken and "
    "written (alohamini_host.py:346): one refused or dropped does not put it off.",
)
WATCHDOG_WAITS_FOR_A_COMMAND = UpstreamRef(
    "has_received_command",
    "VERIFIED",
    src(_HOST, 352),
    "the watchdog fires only once a command has been taken, and then once, so a host nobody has "
    "commanded never zeroes what home() left in the lift's register. At ab4462b it fired a second "
    "after the host started (alohamini_host.py:155, 188).",
)
WATCHDOG_ACTION = UpstreamRef(
    "robot.stop_motion()",
    "VERIFIED",
    src(_HOST, 368),
    "what the host does on silence: stop_motion is the base and the lift. Then it frees the robot "
    "for another client (line 370). At ab4462b this was all it did (alohamini_host.py:193).",
)
WATCHDOG_HOLDS_THE_ARMS = UpstreamRef(
    "hold_action",
    "VERIFIED",
    src(_HOST, 362),
    "and first it sends every arm joint to where it reads, the grippers among them, with the base "
    "at zero (line 365). So a second after Roboglot's last command an arm on its way is stopped, "
    "and the goal of a hand closed on something is where that hand stands, and no longer closed. "
    "At ab4462b the arms kept theirs. This came with 004cedd (2026-09-08), three days before "
    "_safety, so there are hosts that do it and say nothing to tell them by: on every host an arm "
    "verb says its goal for as long as it waits, and no command names one half a second old.",
)
CONNECTION_TIME_S = UpstreamRef(
    "6000",
    "VERIFIED",
    src(_CONFIG, 187),
    "the host's own lifetime; `while duration < host.connection_time_s` at alohamini_host.py:"
    "279, then it disconnects the robot and exits. Roughly an hour and forty minutes.",
)
MAX_LOOP_FREQ_HZ = UpstreamRef(
    "50",
    "VERIFIED",
    src(_CONFIG, 193),
    "one command, one observation and at most one request per cycle, on one thread, with the JPEGs "
    "on others. At ab4462b it was 30 (config_alohamini.py:87).",
)
OLDER_MAX_LOOP_FREQ_HZ = UpstreamRef(
    "30",
    "VERIFIED",
    f"{REPO}/commit/{FIFTY_HZ}",
    "max_loop_freq_hz of the older host, from ab4462b (config_alohamini.py:87) until this commit, "
    "df180ca (2026-08-29, in main from bf10139 of 2026-09-09), made it 50 (line 94 there), before "
    "9e5eb5a gave the state _safety. So a host that says no _safety runs at 30 Hz or at 50. Its "
    "loop takes the newest command once a cycle and sleeps out the rest of 1/max_loop_freq_hz "
    "(alohamini_host.py:173 and 227 at ab4462b), so a stop said again sooner than a 30 Hz cycle "
    "can be taken once. The ref cites the commit, which no branch moves: cited as ab4462b's line, "
    "which main no longer has, it read as changed every night.",
)
CLIENT_POLLING_TIMEOUT_MS = UpstreamRef(
    "200",
    "VERIFIED",
    src(_CONFIG, 241),
    "upstream's own client poll window, which must exceed one host cycle at 50 Hz.",
)
CLIENT_CONNECT_TIMEOUT_S = UpstreamRef(
    "5",
    "VERIFIED",
    src(_CONFIG, 242),
    "there is no hello on this wire, so a handshake is the first observation coming back.",
)

# ── what the host says of itself, and whose commands it takes ────────────────────────────

SAFETY_STATUS = UpstreamRef(
    '"_safety"',
    "VERIFIED",
    src(_HOST, 386),
    "in the state JSON of every host since 9e5eb5a (2026-09-11) and of none before it, the commit "
    "that also made the host check a command whole and take one client's at a time. So this field "
    "is how Roboglot tells which host it speaks to, and which stop that host takes.",
)
CONTROL_OWNER = UpstreamRef(
    '"control_owner": command_owner.owner',
    "VERIFIED",
    src(_HOST, 393),
    "null for nobody, the id of the client whose commands are being taken, or `legacy` for one "
    "that gives none. Roboglot refuses to move a robot another client has, and a stop says it was "
    "not taken.",
)
COMMAND_WRITES_THE_ARMS = UpstreamRef(
    '"accepted_at_monotonic_s": self._arm_sent_at',
    "VERIFIED",
    src(_ROBOT, 998),
    "when the host last wrote arm goals, beside the time as it says so (line 992), both on its own "
    "clock and in every host that says _safety. Each command it takes writes every arm goal it has "
    "(lines 845 and 926-936), and it has one for each joint from its first watchdog on at the "
    "latest; its current protection writes one between two commands where it changes it (line "
    "983), a gripper's hold and, from the pin on, a joint's (STALLED_JOINT_IS_HELD). So a host "
    "whose newest write is older than a command has not taken it, and a stop is not over then. A "
    "newer write shows less: the protection's, or a command said a little before.",
)
ONE_CLIENT_AT_A_TIME = UpstreamRef(
    "if self.owner is not None and self.owner != client:",
    "VERIFIED",
    src(_OWNER, 22),
    "another client's command is dropped, with no log line and no answer (alohamini_host.py:330), "
    "until the watchdog frees the robot, a second after the last command it took. Upstream's own "
    "client sends nothing while another has control (alohamini_client.py:700).",
)
UNNAMED_CLIENT_IS_LEGACY = UpstreamRef(
    'metadata.get("client_id", "legacy")',
    "VERIFIED",
    src(_OWNER, 13),
    "a command with no `_command` beside its keys. Roboglot sends none, as no client did before "
    "2026-09-11: a named command is dropped for a session, an epoch or a sequence the host does "
    "not expect (lines 14-28), and a stop that has to be right about three numbers is a worse "
    "stop. And every unnamed client is one client, so any Roboglot can stop what another started.",
)

# ── the action and observation contract ──────────────────────────────────────────────────

STATE_FEATURES = UpstreamRef(
    "AlohaMini._state_ft",
    "VERIFIED",
    src(_ROBOT, 310),
    "both arms' joint keys, then x.vel, y.vel, theta.vel and lift_axis.height_mm. action_features "
    "is the same set (line 336).",
)
COMMAND_IS_CHECKED_WHOLE = UpstreamRef(
    "if key not in robot.action_features or not math.isfinite(numeric_value):",
    "VERIFIED",
    src(_HOST, 325),
    "one key that is not a state key, or one value that is no finite number, and none of the "
    "command is taken: it is logged on the robot and answered by nothing. So Roboglot names only "
    "keys such a host's newest answer shows. At ab4462b the host took what it knew of a command "
    "(alohamini_host.py:176).",
)
LIFT_VEL_IS_NOT_A_STATE_KEY = UpstreamRef(
    '# "lift_axis.vel"',
    "VERIFIED",
    src(_ROBOT, 319),
    "commented out of _state_ft, so a command that carries it is refused whole, the wheels' zeros "
    "with it. A host from before 9e5eb5a takes it, and there it is the only thing that stops the "
    "lift, so Roboglot sends it to one that says no _safety and to no other.",
)
ARM_KEY_PREFIXES = UpstreamRef(
    'startswith("arm_left_")',
    "VERIFIED",
    src(_ROBOT, 851),
    "and arm_right_ on line 858, both with a .pos suffix, and both requiring the motor to "
    "exist on that bus. Every arm goal taken so far goes out again with each command (line 845), "
    "so one Roboglot leaves out stays where it was last sent.",
)
BASE_VEL_KEYS_DEFAULT_TO_ZERO = UpstreamRef(
    'action.get(key, 0.0)) for key in ("x.vel", "y.vel", "theta.vel")',
    "VERIFIED",
    src(_ROBOT, 863),
    "a base velocity left out is zero. At ab4462b it raised KeyError (alohamini.py:708), before "
    "the lift was touched and before any bus write, so the ENTIRE action was discarded, arms "
    "included, and the watchdog was not put off. Every payload Roboglot sends carries all three.",
)
BASE_IS_ALWAYS_WRITTEN = UpstreamRef(
    'self.left_bus.sync_write("Goal_Velocity", base_wheel_goal_vel)',
    "VERIFIED",
    src(_ROBOT, 938),
    "unconditional, so every accepted action commands the wheels. An arms-only action would "
    "still stop the base, which is why Roboglot zeroes velocity explicitly on an arm command "
    "rather than letting it happen by accident.",
)
BASE_SPEED_IS_READ = UpstreamRef(
    'self.left_bus.sync_read("Present_Velocity", self.base_motors)',
    "VERIFIED",
    src(_ROBOT, 737),
    "x.vel, y.vel and theta.vel of an answer are the wheels' own speed in that cycle, and not what "
    "they were last sent. A stop to a host with _safety reads them: that an unnamed client has "
    "control says nothing of whose command the wheels turn by.",
)
ARM_SERVO_GAINS = UpstreamRef(
    'self.left_bus.write("I_Coefficient", name, 0)',
    "VERIFIED",
    src(_ROBOT, 548),
    "and the right arm's on line 574: a proportional and a derivative term (lines 546 and 549) and "
    "no integral one, so a loaded joint settles short of its goal and stays there. That is why an "
    "arm verb takes a joint within five units of its goal for one that got there.",
)
ARM_PROFILE_JOINTS = UpstreamRef(
    "ARM_PROFILE_JOINTS",
    "VERIFIED",
    src(_SPECS, 15),
    "so-arm-5dof has six joints; the three 6dof profiles have seven, inserting wrist_yaw "
    "between wrist_flex and wrist_roll.",
)
ROBOT_SPECS = UpstreamRef(
    "ROBOT_SPECS",
    "VERIFIED",
    src(_SPECS, 56),
    "alohamini1 is so-arm-5dof with a 84 mm/rev lead and 0.05 m wheels; alohamini2, alohamini2pro "
    "and alohamini2edu are 6dof with 131 mm/rev and 0.063 m wheels. The edu is the pro with other "
    "cameras, and reads here as an alohamini2, whose joints it has.",
)
ARM_STATE_KEYS = UpstreamRef(
    'f"{prefix}_{joint}.pos"',
    "VERIFIED",
    src(_SPECS, 109),
    "with prefixes arm_left and arm_right (line 114), giving keys like arm_left_gripper.pos.",
)
ROBOT_MODEL_DEFAULTS_DISAGREE = UpstreamRef(
    'robot_model: str = "alohamini2"',
    "VERIFIED",
    src(_CONFIG, 129),
    "the host's own config says alohamini2, but the host's --robot_model flag defaults to "
    "alohamini1 and overwrites it (alohamini_host.py:165 and 213), and the client's config says "
    "alohamini1 (line 215), so a host runs whatever its flag says and nothing cross-checks that "
    "against the client. Roboglot derives the model from the observed key set instead of from any "
    "config, so a mismatch is impossible rather than silent.",
)

# ── the lift, which is where a stop is won or lost ───────────────────────────────────────

LIFT_APPLY_ACTION_HAS_NO_ELSE = UpstreamRef(
    "LiftAxis.apply_action",
    "VERIFIED",
    src(_LIFT, 157),
    "`if` the height (line 170), `elif` the velocity (line 200), no else and no unconditional "
    "write. An action carrying neither lift key writes nothing at all, so the "
    "servo keeps its last Goal_Velocity and KEEPS TRAVELLING, while the command itself "
    "refreshes the watchdog that would have stopped it. At ab4462b the two were independent ifs "
    "(lines 167 and 193), so with both keys the velocity won and the lift was frozen.",
)
LIFT_HOME_LEAVES_FULL_SPEED_IN_THE_REGISTER = UpstreamRef(
    '#self._bus.write("Goal_Velocity", name, 0)',
    "VERIFIED",
    src(_LIFT, 134),
    "commented out. home() drives down at home_down_speed (line 109, value 1300 at line 32) "
    "and then disables torque (line 135) instead of zeroing the register. connect() calls it "
    "on every calibrated robot (alohamini.py:377), so the first command Roboglot sends after "
    "connecting is a stop, and the first one a host with _safety takes is one as well.",
)
LIFT_STOP = UpstreamRef(
    "LiftAxis.stop",
    "VERIFIED",
    src(_LIFT, 227),
    "writes Goal_Velocity 0. Reached from AlohaMini.stop_lift (alohamini.py:1191), and so from the "
    "watchdog and from no command.",
)
LIFT_HEIGHT_OF_THE_SAME_CYCLE = UpstreamRef(
    "current_height_mm=self._feedback_lift_height_mm",
    "VERIFIED",
    src(_ROBOT, 878),
    "one command is one step toward its height from where the lift was read in that same cycle, "
    "and the step stands until the next command or the watchdog. The height is held to the lift's "
    "limits first (lift_axis.py:171-174).",
)
LIFT_SPEED_IN_THE_STATE = UpstreamRef(
    'self._bus.read("Present_Velocity", self.cfg.name, normalize=False)',
    "VERIFIED",
    src(_LIFT, 153),
    "the lift servo's own speed, read right after its height (line 151) in the units of the "
    "register that drives it, and left out where that one read fails (lines 152-155). It is no "
    "state key and is in every answer all the same, since the host sends the whole observation "
    "(alohamini_host.py:384). A stop to a host with _safety reads it, to tell a lift at rest from "
    "one that is passing where it is held.",
)
CLIENT_HOLDS_THE_LIFT_WHERE_IT_READS = UpstreamRef(
    "re-latch to feedback",
    "VERIFIED",
    src(_CLIENT, 614),
    "how upstream's own client stops the lift, and the only way the wire leaves one since 9e5eb5a: "
    "with no lift key pressed it sends the height it last read as the target, every cycle. "
    "Roboglot's stop to a host with _safety does the same until the lift is still.",
)
LIFT_VEL_REACHES_THE_BUS = UpstreamRef(
    'self._bus.write("Goal_Velocity", self.cfg.name, v * self.cfg.dir_sign)',
    "VERIFIED",
    src(_LIFT, 219),
    "outside the try that wraps get_height_mm (lines 205-218), so a zero still reaches the bus "
    "even when the position read fails. Zero also passes both guards untouched, because the "
    "descent floor tests v < 0 and the soft limits test v > 0 or v < 0. Only a command that names "
    "the velocity gets here, so only on a host from before 9e5eb5a (line 212 at ab4462b).",
)
LIFT_VEL_IS_CAST_BEFORE_THE_TRY = UpstreamRef(
    "v = int(action[key_v])",
    "VERIFIED",
    src(_LIFT, 202),
    "so on a host from before 9e5eb5a None, a string or a NaN raises out of send_action, is "
    "swallowed by the host's handler, and the stop silently does nothing for a full watchdog "
    "window. Roboglot sends ints (line 195 at ab4462b).",
)
LIFT_LIMITS = UpstreamRef(
    "soft_min_mm 0.0, soft_max_mm 600, descent_floor_mm 5.0",
    "VERIFIED",
    src(_LIFT, 27),
    "the floor is 5 mm, not 0, and it is a real refusal rather than a clamp to zero.",
)
LIFT_CONTROL_GAINS = UpstreamRef(
    "kp_vel 300, v_max 1300, on_target_mm 1.0",
    "VERIFIED",
    src(_LIFT, 37),
    "one proportional step per received command, so the command rate is the control rate: at "
    "2 Hz the lift would move in coarse bursts between corrections. Roboglot runs it at 10. And "
    "zero is written only within on_target_mm of the height sent, which on a host with _safety is "
    "the only zero a command can write. With a 131 mm lead, 4096 ticks a turn (line 57) and a "
    "register in ticks a second, as the wheels' is converted (alohamini.py:586-596), kp_vel comes "
    "to 9.6 a second: steps 0.1 s apart toward one height bring the lift to it, and steps toward a "
    "height read that long ago each overshoot by nearly as much as the last.",
)
LIFT_CONFIGURE_IS_COMMENTED_OUT = UpstreamRef(
    "# self.lift.configure()",
    "VERIFIED",
    src(_ROBOT, 578),
    "so the lift's VELOCITY operating mode is set only inside home(), which runs only when the "
    "robot is calibrated (alohamini.py:376-380). On an uncalibrated robot a Goal_Velocity "
    "write has undefined meaning, which is why Roboglot makes calibration a precondition.",
)

# ── stopping, and what it does not cover ─────────────────────────────────────────────────

STOP_BASE_IS_NOT_RETRIED = UpstreamRef(
    "num_retry=0",
    "VERIFIED",
    src(_ROBOT, 1188),
    "the emergency wheel write is not retried if the serial packet is lost, and the base and "
    "the lift share the left bus. Roboglot sends its stop more than once for that reason.",
)
STOP_MOTION_SKIPS_THE_ARMS = UpstreamRef(
    "AlohaMini.stop_motion",
    "VERIFIED",
    src(_ROBOT, 1195),
    "stop_base() plus stop_lift() and nothing else. What the watchdog does about the arms it does "
    "before this (WATCHDOG_HOLDS_THE_ARMS).",
)
DISCONNECT_GOES_LIMP = UpstreamRef(
    "AlohaMini.disconnect",
    "VERIFIED",
    src(_ROBOT, 1288),
    "stop_motion(), then bus.disconnect(disable_torque_on_disconnect) with that flag "
    "defaulting to True (config_alohamini.py:121), so a loaded arm falls. Roboglot never sends "
    "it: stop means stop, not collapse.",
)
ARM_TORQUE_IS_NEVER_ENABLED = UpstreamRef(
    "# self.left_bus.enable_torque()",
    "VERIFIED",
    src(_ROBOT, 554),
    "and the right arm's on line 576, both commented out, while configure() disables torque on "
    "both buses (lines 529 and 557). Nothing else in the driver enables it: the only "
    "Torque_Enable write in the package is a zero in lift_axis.home(), and neither "
    "configure_motors nor write_calibration touches torque. As shipped the arms are limp, so "
    "Roboglot cannot honour a hold through a stock host and does not pretend to. Whether a servo "
    "with its torque off acts on a goal it is sent all the same, as the watchdog's hold of every "
    "arm joint would want, no source settles.",
)
OVERCURRENT_TRIP_EXITS_THE_PROCESS = UpstreamRef(
    "sys.exit(1)",
    "VERIFIED",
    src(_ROBOT, 1281),
    "after a wheel or the lift has drawn twice its rated current for 0.65 s, or 0.8 of its stall "
    "current for 0.08 s (lines 51-55), the host stops, disconnects and kills itself. From the pin "
    "on an arm's motor no longer does that (ARM_OVERCURRENT_IS_ONLY_WARNED_OF); on a host before "
    "it, any motor's did. At ab4462b it was 20 reads of any motor running over 2000 mA "
    "(alohamini.py:189, 660). Roboglot treats the host vanishing as an expected safety outcome, "
    "not a crash to retry through.",
)
ARM_OVERCURRENT_IS_ONLY_WARNED_OF = UpstreamRef(
    'if name.startswith("arm_"):',
    "VERIFIED",
    src(_ROBOT, 1246),
    "a motor of an arm, a gripper's among them, over either limit that ends the host "
    "(OVERCURRENT_TRIP_EXITS_THE_PROCESS) is warned of once a second (line 1250) and ends nothing: "
    "where a joint strains and makes no headway it is held instead (STALLED_JOINT_IS_HELD). A body "
    "joint that draws that much within 2 degrees of its goal, or while it still comes nearer, is "
    "not held either, and the host does nothing more about it. From the pin on; on a host before "
    "it an arm's over-current ended the host, as a wheel's or the lift's does. Roboglot reads no "
    "current.",
)
STALLED_JOINT_IS_HELD = UpstreamRef(
    "self._joint_hold_goal[motor] = hold_goal",
    "VERIFIED",
    src(_ROBOT, 1133),
    "an arm joint, not a gripper, that draws 1.5 times its rated current (line 86) while its goal "
    "is 2 degrees or more away and has come less than 0.2 degrees nearer it in 0.15 s (lines "
    "48-50) is held where it reads, by the command that finds it so (lines 908 and 914) or between "
    "two (line 974), and _safety lists it in joint_holds (line 994). Every goal for it is then "
    "that reading until one comes at least a unit back the other way (lines 280 and 1153), or the "
    "host restarts, though what stopped it has gone. A joint against something and one under a "
    "load too heavy for it are held alike, so one held on its way up is freed by a goal back down. "
    "In main from the pin on (ab6fb5b, 2026-11-03); a host before it only warned of a stall. "
    "Roboglot reads no joint_holds: an arm verb ends on what the joints read, and a held joint "
    "reads where it was held.",
)
CURRENT_LIMITS = UpstreamRef(
    "_MOTOR_CURRENT_RATINGS_MA",
    "VERIFIED",
    src(_ROBOT, 58),
    "rated and stall mA of each servo: sts3215 900 and 2700, sts3095 2200 and 9800, sts3250 1400 "
    "and 4200. A gripper that draws 500 mA is sent no further than about where it stands, whatever "
    "its servo (line 262), and a joint that strains and makes no headway is held where it reads "
    "(STALLED_JOINT_IS_HELD). Raw counts scale by 6.5 to mA (line 47).",
)
MAX_RELATIVE_TARGET_DEFAULT = UpstreamRef(
    "max_relative_target: float | dict[str, float] | None = None",
    "VERIFIED",
    src(_CONFIG, 134),
    "no per-step arm clamp unless the owner sets one, and it never applies to the base or the "
    "lift. Roboglot validates every goal against the manifest before sending. Since 004cedd "
    "(2026-09-08) the servos themselves bound how fast an arm goes, at arm_goal_velocity 2000 and "
    "arm_acceleration 100 in their own units (lines 139-140).",
)

# ── units ────────────────────────────────────────────────────────────────────────────────

THETA_VEL_IS_DEGPS = UpstreamRef(
    "theta_cmd  : Rotational velocity (deg/s)",
    "VERIFIED",
    src(_ROBOT, 620),
    "Roboglot's wz is rad/s, so the adapter multiplies by 180/pi outbound and by pi/180 inbound. "
    "A pass-through would be a 57x error.",
)
BASE_KINEMATICS_NEGATE_X_AND_Y = UpstreamRef(
    "velocity_vector = np.array([-x, -y, theta_rad])",
    "VERIFIED",
    src(_ROBOT, 641),
    "and the feedback path negates them back (lines 720-721), so command and observation agree "
    "with each other. Whether either agrees with physical forward is a wiring question no "
    "source read can settle: see BASE_SIGN_CONVENTION.",
)
USE_DEGREES_DEFAULT = UpstreamRef(
    "use_degrees: bool = False",
    "VERIFIED",
    src(_CONFIG, 145),
    "so arm joints are normalised -100..100 and grippers 0..100, NOT degrees.",
)
SPEED_LEVELS = UpstreamRef(
    '[{"xy": 0.15, "theta": 45}, {"xy": 0.2, "theta": 60}, {"xy": 0.25, "theta": 75}]',
    "VERIFIED",
    src(_CLIENT, 99),
    "upstream's own three teleop tiers, starting at slow (line 104). Roboglot takes 0.25 m/s and "
    "75 deg/s as the ceiling.",
)
CAMERAS_CONFIG = UpstreamRef(
    "alohamini_cameras_config",
    "VERIFIED",
    src(_CONFIG, 23),
    "five positions declared, of which only forward (line 25) and wrist_right (line 32) are "
    "uncommented. Enabling another means editing Python on the robot and restarting the host. An "
    "alohamini2edu has six of its own, every one enabled (line 66).",
)

# ── what Roboglot assumes ──────────────────────────────────────────────────────────────────

BASE_SIGN_CONVENTION = UpstreamRef(
    "BASE_SIGN_CONVENTION",
    "UNVERIFIED",
    src(_ROBOT, 641),
    "whether a positive x.vel drives the robot forward in Roboglot's sense depends on wheel "
    "mounting and motor polarity, which no source read can settle. Roboglot sends +x for forward "
    "and says so; the bring-up step is to drive +x briefly and watch which way it goes.",
)
CAMERA_COLOUR_ORDER = UpstreamRef(
    "CAMERA_COLOUR_ORDER",
    "UNVERIFIED",
    src(_HOST, 95),
    "the chain swaps twice: the camera config defaults to RGB, cv2.imencode treats its input "
    "as BGR, and upstream's client decodes with IMREAD_COLOR back to BGR. Net, the bytes most "
    "likely hold RGB in stored order, so Roboglot decodes with Pillow and does NOT swap. One "
    "photograph of a red object retires this.",
)
LIFT_TRAVEL_SPEED = UpstreamRef(
    "LIFT_TRAVEL_SPEED",
    "UNVERIFIED",
    src(_LIFT, 38),
    "v_max is 1300 raw velocity units and nothing states what that is in mm/s, so the lift "
    "verb's duration estimate is a guess. Roboglot gates the verb behind a confirmation and "
    "gives it a generous timeout rather than pretending to know. A stop to a host with _safety "
    "does not rest on it either: it waits for the lift to read still, however fast it was.",
)
USE_DEGREES_IS_NOT_CHECKED = UpstreamRef(
    "USE_DEGREES_IS_NOT_CHECKED",
    "UNVERIFIED",
    src(_HOST, 122),
    "use_degrees is host-side config, and a host built with degrees would make every joint number "
    "mean something else. A host with _safety names each motor's normalization in _robot_metadata "
    "and ab4462b named none, and Roboglot reads none: it declares normalised units in the manifest "
    "and says so.",
)
ARM_TORQUE_NEEDS_THE_ROBOGLOT_HOST = UpstreamRef(
    "ARM_TORQUE_NEEDS_THE_ROBOGLOT_HOST",
    "UNVERIFIED",
    src(_ROBOT, 554),
    "Roboglot's own host wrapper enables arm torque and advertises itself in the state JSON. "
    "That the wrapper is running is something Roboglot asserts from a field it puts there "
    "itself, not something upstream reports, and the arm verbs are unavailable without it.",
)
OBSERVATION_STALENESS = UpstreamRef(
    "OBSERVATION_STALENESS",
    "UNVERIFIED",
    src(_ROBOT, 805),
    "a host with _safety stamps its state in _host_timing, on the robot's clock, and an older one "
    "stamps nothing. Roboglot reads no stamp: it stamps on arrival and refuses "
    "to surface a reading whose sequence did not advance, so a reading is older than it says by as "
    "long as the answer took. Upstream's client serves its cache on a timeout, which starts as {} "
    "(alohamini_client.py:83), so the very first miss yields a dict with no state keys at all.",
)
THREAD_SAFETY = UpstreamRef(
    "THREAD_SAFETY",
    "UNVERIFIED",
    src(_HOST, 160),
    "the host's sockets stay on its one loop thread and nothing documents their thread safety, so "
    "Roboglot serialises every send and receive under one lock in a worker thread.",
)
BATTERY = UpstreamRef(
    "BATTERY",
    "UNVERIFIED",
    src(_ROBOT, 310),
    "no battery, voltage or temperature appears in the state features, so battery_percent is "
    "None and the manifest declares no battery sensor. A battery abort can never fire here.",
)
ODOMETRY = UpstreamRef(
    "ODOMETRY",
    "UNVERIFIED",
    src(_ROBOT, 310),
    "the state carries x.vel, y.vel and theta.vel and no pose at all, so go_to closes the loop "
    "on the camera alone and a lost target has no dead-reckoned fallback.",
)


def all_refs() -> list[UpstreamRef]:
    return [v for v in globals().values() if isinstance(v, UpstreamRef)]


def refs_by_status(status: str) -> list[UpstreamRef]:
    return [r for r in all_refs() if r.status == status]
