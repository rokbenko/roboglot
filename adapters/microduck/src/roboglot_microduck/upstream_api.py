"""The only file in Roboglot allowed to spell an upstream Microduck method name.

Every constant is tagged VERIFIED (read from upstream source, link given) or UNVERIFIED
(designed upstream but not shipped, or an assumption of ours). `docs/adapters/microduck/README.md`
is the human-readable version of this file; `tests/test_upstream_api.py` proves that
UNVERIFIED names are only reachable from the experimental transport.

Pinned and read on 2026-12-18, at daemon-v0.25.0 (API 79), the newest release that day. The pin
is a release rather than whatever `main` was on the day, because a robot runs a release.

This is the seventh read. The first, on 2026-08-28, was against `main` with no pin, and in the
week after it upstream went from API 16 to 23 and `Skill` stopped being an enum, which a moving
link could not show (ADR-0022). The second, on 2026-09-04, pinned `main` at bc41fb5 on API 23.
Roboglot's handshake accepted that number and no other, so it refused every robotd release from
daemon-v0.12.0 (API 27) on at connect. It now serves any number from API_FLOOR up and warns on
every one but API_VERSION, which is upstream's own rule (VERSION_SKEW, ADR-0051): a robot
Roboglot has not read is refused by the calls that changed, by name, rather than by its number.
The third, on 2026-10-08, pinned daemon-v0.16.1 (d818af5) on API 41, the fourth, on 2026-11-08,
daemon-v0.18.8 (4a763dd) on API 50, the fifth, on 2026-12-03, daemon-v0.23.1 (93b26bb) on API 68,
and the sixth, on 2026-12-12, daemon-v0.24.2 (db5f4b2) on API 75.

From the sixth read to this one, nothing Roboglot sends or reads is gone or renamed either. The four
bumps from 75 to 79 add the chorale's pieces from the Hub, a twist for one run of a configured skill
in `robot.do` (v77), which Roboglot does not send, the shell colour and stickers its owner picked
for the duck, and why a configured skill would not load (v79). What changed is what robotd does with
a duck in roller mode, from daemon-v0.25.0: it does not sit when asked (ROBOT_DO), it gets up after
a fall with the walking gait, in tries that take longer than a walking duck's (STAND_UP_WATCH), it
is watched for a pick-up (SAFETY_PICKED_UP), and it does not run autonomous mode (STATE_AUTONOMOUS).
No state frame says which mode a duck is in, and Roboglot does not ask robot.mode (ROBOT_MODE), so
`stand_up` waits as long as a roller's tries can take, and what Roboglot says halts a duck the dot,
the ball or the follower walks names roller mode as the one `sit` does not. A configured skill whose
file would not load costs that skill alone, and robotd reports itself degraded (SKILLS,
ROBOT_HEALTH). A robot is seeded with the policy set v11, which is v10 and a copy of v10's velstand
for a roller to get up with (VELSTAND).

From the fifth read to the sixth, nothing Roboglot sends or reads is gone or renamed either. The
seven bumps from 68 to 75 add a skill that starts from the seat (v69), robotd's own follower and
the detectors it follows with (v71), and change what Roboglot does not send or read: the chorale's
beacon, the laser's dot test, the owner's switch for OS updates, the drive mode from a phone and
a hold on NFC tags. From daemon-v0.23.2 robotd can follow a duck or a person, a fourth driver of
its own, which shares the robot as laser tracking does (STATE_FOLLOW). A seated duck starts a
skill whose `entry_pose` is seated, which a skill is only where its manifest or `robotctl policy
add` says so (POLICY_LABELS_DRIVEN), and `media.detections` names the detector each box is from
(FEATURE_STREAM). From daemon-v0.24.0 a subscription gets the rate it asks for, where a frame
that came a hair early used to be dropped (LINES_IN_ORDER).

Between the two reads before that `duck-ipc-proto` only grew: no method, params member, result
field, error code or socket path it had is gone or renamed. Most of the eighteen bumps from 50 to
68 add calls Roboglot does not make (laser tracking, soccer, the autonomous brain, NFC tags, the
map, photos, the speaker's volume). What they add to the types Roboglot sends and reads is
optional and left out of the wire while it is empty: who a client is, in `hello`'s params and
beside the twist it sent (HELLO, ROBOT_STATE), a smoothing rate of its own for one `robot.head`
(ROBOT_HEAD), an eighth sound (SOUND_TAGS), and in `robot.state` the blocks that say one of
robotd's own drivers has the duck (STATE_AUTONOMOUS, STATE_SOCCER, STATE_LASER). Roboglot reads
those where they are there, and a robotd that sends none is an older one, or one whose drivers
are off.

What robotd does has changed more than its shapes have. From daemon-v0.19.0 it can follow a laser
dot, and from daemon-v0.21.0 play soccer by itself and let a brain of its own, `autod`, drive the
duck. Each writes the legs' twist and the head beside its clients, and none makes way for
Roboglot as a client waiting its turn would, so Roboglot sends nothing that moves a duck one of
them has. A client's head command counts against the laser, the ball and the follower for a
second and no longer (CLIENT_HEAD), which is how often a held gaze has to go out again. From
daemon-v0.21.0 robotd also keeps at a stand-up that stalls, three times over, and then parks the
duck until somebody stands it on its feet (STAND_UP_WATCH). The walk a robot is seeded with went
back to an older network (VELSTAND), a gamepad's full stick back asks for 0.3 m/s
(NO_TWIST_CLAMP), and `mediad` listens on the robot's own loopback alone (MEDIAD_FRAME_HTTP).
Before that, from daemon-v0.16.2 `limp_fall` is on by default (LIMP_FALL), from daemon-v0.17.9
the idle look-around takes the head over rather than adding to it (IDLE_HEAD), and from
daemon-v0.18.8 `robot.do` plays an emotion as well as a skill, which robotd holds the twist at
zero for (MOVE_ECHO).

Nothing here has been run against a physical Microduck.
"""

from __future__ import annotations

from roboglot.upstream import Status, UpstreamRef

REPO = "https://github.com/pollen-robotics/microduck"
PIN = "3115056a205ac51f06e6938239820f43a360fbcb"  # daemon-v0.25.0, 2026-12-17
RELEASE = "daemon-v0.25.0"
"""The tag the pin is. robotd answers hello with its crate's version as `daemon_version`, which
is this without the `daemon-v` on a robot that runs the release."""
READ_ON = "2026-12-18"


def src(path: str, line: int | None = None) -> str:
    return f"{REPO}/blob/{PIN}/{path}" + (f"#L{line}" if line else "")


_PROTO = "duck-ipc-proto/src/lib.rs"
_ROBOTD_DOC = "docs/design/robotd-design.md"
_ARCH_DOC = "docs/design/architecture.md"

IPC_PROTO = src(_PROTO)
ARCH_DOC = src(_ARCH_DOC)
ROBOTD_DOC = src(_ROBOTD_DOC)
WEBRTC_DOC = src("docs/design/remote-webrtc.md")


__all__ = ["Status", "UpstreamRef"]  # re-exported: this file's own refs are the Microduck's

# ── protocol ────────────────────────────────────────────────────────────────────────────

JSONRPC_VERSION = "2.0"
API_VERSION = UpstreamRef(
    "79",
    "VERIFIED",
    src(_PROTO, 790),
    "duck-ipc-proto API_VERSION at the pin: the version Roboglot read, and the one it sends in "
    "hello. It was 16 on 2026-08-28, 23 at the pin of 2026-09-04, 41 at the pin of 2026-10-08, "
    "daemon-v0.16.1, 50 at the pin of 2026-11-08, daemon-v0.18.8, 68 at the pin of 2026-12-03, "
    "daemon-v0.23.1, and 75 at the pin of 2026-12-12, daemon-v0.24.2. A robotd on any version from "
    "API_FLOOR up is served, as upstream's own clients serve one (VERSION_SKEW), and one on any "
    "version but this is warned about: in the log, in doctor and in every state's extras.robotd. "
    "The version notes for v51 to v68 (lib.rs:520-676) add calls Roboglot does not make, and "
    "optional members to what it sends and reads: v52 laser tracking (STATE_LASER), v58 soccer "
    "(STATE_SOCCER), v60 who sent the twist, a client's own name in hello, a smoothing rate for "
    "one robot.head and the switch of the robot's own brain (ROBOT_STATE, HELLO, ROBOT_HEAD, "
    "STATE_AUTONOMOUS), and v63 an eighth sound (SOUND_TAGS). Those for v69 to v75 "
    "(lib.rs:678-747) add v69 skills that start from the seat (POLICY_LABELS_DRIVEN), v71 the "
    "follower and a label on each box of media.detections (STATE_FOLLOW, FEATURE_STREAM), and "
    "change what Roboglot does not send or read: v70 the chorale's beacon, v72 the laser's dot "
    "test, v73 os.set, v74 robot.setMode over Bluetooth and v75 nfc.hold. Those for v76 to v79 "
    "(lib.rs:749-789) change nothing Roboglot sends or reads: v76 the chorale's pieces from the "
    "Hub and robot.chorale_pieces, v77 a twist for one run of a configured skill, "
    "DoParams.command, which is left out of the wire while it is absent and which Roboglot does "
    "not send (ROBOT_DO), v78 the shell colour and stickers its owner picked for the duck, and v79 "
    "why a configured skill would not load, in robot.skills, which Roboglot does not call, where "
    "such a skill used to take every policy down (SKILLS). Nothing Roboglot sends or reads is "
    "gone. daemon-v0.23.2 shipped v69 to v72 on API 72, daemon-v0.24.0 is API 72 as well, "
    "daemon-v0.24.1 is API 73, and daemon-v0.25.0 shipped v76 to v79 on API 79.",
)
API_FLOOR = UpstreamRef(
    "23",
    "VERIFIED",
    src(_PROTO, 165),
    "The oldest duck-ipc-proto Roboglot has read end to end. The read at bc41fb5 on "
    "2026-09-04 was on API 23, which is the version note this cites, and daemon-v0.11.0 was the "
    "first release on it. Everything Roboglot sends has the same shape there as at the pin, and so "
    "does everything it reads but safety.picked_up, frames, autonomous, soccer, laser and follow, "
    "which a robotd that old does not report. A robotd below this is refused at connect, and so is a "
    "hello that names no version, which is not a robotd Roboglot can check against anything.",
)
VERSION_SKEW = UpstreamRef(
    "No daemon refuses a call because this number differs",
    "VERIFIED",
    src(_PROTO, 57),
    "Upstream's rule for two peers on different versions (lib.rs:51-82). 'A bump promises "
    "nothing in either direction', and no daemon refuses a peer over the number: robotd answers "
    "hello without comparing (robotd/src/main.rs:7116), and robotctl warns once and carries on, "
    "because 'a call that cannot be served will name itself' (robotctl/src/main.rs:2306-2307). "
    "'What refuses instead' is the call: a method a release does not have is METHOD_NOT_FOUND "
    "naming it, and a params member it does not know is INVALID_PARAMS naming the member, since "
    "every params type denies unknown fields. A notification gets neither, because nothing "
    "answers one, which is what MOVE_ECHO is for. The doc comment above the rule still says 'A "
    "peer speaking a different version is refused rather than misparsed' (lib.rs:39-40); the rule "
    "and robotd's own hello say otherwise.",
)
FRAMING = UpstreamRef(
    "NDJSON: one JSON-RPC 2.0 object per line",
    "VERIFIED",
    src(_ARCH_DOC, 247),
    "'Wire format: JSON-RPC 2.0, one object per line (NDJSON).'",
)
LINES_IN_ORDER = UpstreamRef(
    "robotd reads a connection's lines in order",
    "VERIFIED",
    src("robotd/src/main.rs", 5590),
    "One task per connection reads its lines one at a time (robotd/src/main.rs:5584-5758). A "
    "robot.move is stored as it is read, before the next line is (main.rs:5714-5721), as every "
    "other notification is applied (main.rs:5723-5730), and a request is answered before the "
    "line after it is read (main.rs:5752-5756). So an answer to any call Roboglot wrote after a "
    "robot.move says robotd has read and stored that twist, which is when MOVE_ECHO can first "
    "show it. State frames reach the connection from a broadcast the control loop publishes into, "
    "decimated to the rate asked for (main.rs:5658-5666), so one built just before the twist was "
    "stored can still go out after that answer, and none built after it can be held back past "
    "the next. From daemon-v0.24.0 the decimation keeps a schedule by each frame's own t_ns, so a "
    "subscription gets the rate it asks for, where comparing each frame with the last one sent "
    "dropped every one that came a hair early and 'a 50 Hz request off a 50 Hz loop got ~32 Hz' "
    "(main.rs:5523-5533). It still only drops frames and never holds one back, and Roboglot's ten "
    "a second come as asked, where each frame due a hair early used to go for the next tick's, "
    "as few as 8.3 a second. The same task writes the frames and the answers, a line at a time, "
    "and writes a request's answer straight after it handles the request, so every frame written "
    "before the answer to a robot.stop was built before the stop zeroed the twist (MOVE_ECHO), and "
    "the twists before the stop show in those frames or in none.",
)
OTHER_DAEMONS_ANSWER_HELLO = UpstreamRef(
    "updaterd answers hello too",
    "VERIFIED",
    src("updater/src/ipc.rs", 659),
    "updaterd shares duck-ipc-proto with robotd and answers hello with its own API_VERSION, "
    "release and revision (updater/src/ipc.rs:659-670), and every robot.* call, robot.subscribe "
    "among them, with METHOD_NOT_FOUND 'robot.* is served by robotd, not updaterd', because "
    "'Reaching this means a client aimed the wrong socket' (ipc.rs:983-1029). So a hello that "
    "passes does not say which daemon answered it, and a robot.subscribe that is "
    "METHOD_NOT_FOUND, a call every robotd from API_FLOOR up has, says it was not robotd.",
)
RUNTIME_DIR_ENV = UpstreamRef(
    "DUCK_RUNTIME_DIR",
    "VERIFIED",
    src(_PROTO, 910),
    "Moves runtime_root(), the directory each daemon publishes /run/<service>/identity.json under "
    "(lib.rs:898-919), and nothing else: 'Not a configuration knob for a robot — nothing on the "
    "board sets it', it exists for upstream's tests and for a daemon run by hand. robotd's socket "
    "is a literal --socket default, SOCKET_ROBOTD (robotd/src/main.rs:374), which it does not "
    "move, and scripts/duck-sim names each simulated robotd's socket itself. Roboglot does not read "
    "it: with no --address, it connects to SOCKET_ROBOTD.",
)

SOCKET_ROBOTD = UpstreamRef("/run/robotd.sock", "VERIFIED", src(_PROTO, 862))
SOCKET_CONFIGD = UpstreamRef("/run/configd.sock", "VERIFIED", src(_PROTO, 863))
SOCKET_UPDATERD = UpstreamRef("/run/updaterd.sock", "VERIFIED", src(_PROTO, 838))
SOCKET_PADD = UpstreamRef("/run/padd/pad.sock", "VERIFIED", src(_PROTO, 870), "pad.input only")
SOCKET_TOFD = UpstreamRef("/run/tofd/tof.sock", "VERIFIED", src(_PROTO, 875), "tof.stream only")
SOCKET_MEDIA = UpstreamRef(
    "/run/mediad/media.sock",
    "VERIFIED",
    src(_PROTO, 883),
    "mediad's own socket, for media.frame only, and local-only: 'a raw camera frame is for a "
    "recorder or perception process on the robot, not a multi-megabyte WebRTC control reply'.",
)

# ── methods we use ──────────────────────────────────────────────────────────────────────

HELLO = UpstreamRef(
    "hello",
    "VERIFIED",
    src(_PROTO, 971),
    "params {api_version, client?}; result {api_version, daemon_version, revision}. The last two "
    "are always on the wire and may be null: revision is null 'for a build that did not come from "
    "CI'. client is a name the caller gives itself, from v60 (lib.rs:3092-3094), which robotd "
    "remembers for the connection and reports beside the twist it sent (ROBOT_STATE): padd and "
    "autod give one. A robotd before v60 refuses a hello that carries it (lib.rs:605-606), and "
    "Roboglot sends none, so a twist of its own is one robotd names nobody for.",
)
ROBOT_MOVE = UpstreamRef(
    "robot.move",
    "VERIFIED",
    src(_PROTO, 1052),
    "NOTIFICATION (no id). params {vx, vy, vyaw} m/s, rad/s, trunk frame; x fwd, y left, +vyaw left. "
    "Continuous: robotd's deadman zeroes velocity when these stop arriving.",
)
ROBOT_STOP = UpstreamRef(
    "robot.stop",
    "VERIFIED",
    src(_PROTO, 1059),
    "request; zero velocity, NOT limp. robotd never refuses it (robotd/src/main.rs:7036-7039): "
    "it zeroes the one twist its clients share, and that is all it does, so it does not end what "
    "one of robotd's own drivers is doing. Laser tracking and soccer put a twist of their own in "
    "place of a zero one on the same tick (STATE_LASER, STATE_SOCCER), and autod sends its next "
    "one within a tick of its own, 50 a second (STATE_AUTONOMOUS).",
)
ROBOT_HEAD = UpstreamRef(
    "robot.head",
    "VERIFIED",
    src(_PROTO, 1054),
    "NOTIFICATION {neck_pitch, head_pitch, head_yaw, head_roll} rad, HEAD_PARAMS, in joint space, "
    "and from v60 alpha, a smoothing rate for that one target, which Roboglot does not send and a "
    "robotd before v60 refuses (lib.rs:3139-3147 and :605-606). robotd stores it as it arrives, "
    "from any client, in the one head slot robot.look writes too (robotd/src/main.rs:5773-5778), "
    "and robot.state.head reports that slot smoothed toward each new value a little every control "
    "tick (main.rs:4243-4246 and :5015). While the idle look-around runs it takes the head over: "
    "the slot's head is scaled down as the look-around fades in, and its glances are added "
    "(main.rs:4289-4290). While an emotion plays it has the head as it has the twist "
    "(main.rs:3285-3294, robotd/src/emotion.rs:96-99), so robot.state.head shows the emotion's, as "
    "it shows the laser's or the ball's while one of those has the head (CLIENT_HEAD). And any "
    "program on the robot may write the slot: from daemon-v0.22.0 the photo sequence an NFC tag "
    "starts points the head, with nothing in the state to name it (nfc/src/photo.rs:15-18). "
    "Roboglot sends it for one thing, to hold a gaze: the head a robot.look answered with, sent "
    "again every GAZE_HOLD_S, and every SHARED_GAZE_HOLD_S to a robotd whose own drivers contest "
    "the head (IDLE_HEAD, CLIENT_HEAD).",
)
ROBOT_LOOK = UpstreamRef(
    "robot.look",
    "VERIFIED",
    src(_PROTO, 1057),
    "request {x, y, z, neck_pitch} trunk-frame point -> {head, clamped}. LookResult.head is "
    "'What was handed to the same path robot.head feeds — resend these to hold the gaze' "
    "(lib.rs:3170), which since daemon-v0.16.1 matters: see IDLE_HEAD. The head it answers with "
    "carries no alpha, which robotd leaves out when nobody set one (robotd/src/main.rs:6578-6591).",
)
#: HeadParams: the four head joints robot.head takes and LookResult.head answers with, in the
#: order robot.state.head carries them (lib.rs:3134-3148). The type defaults a joint it is not
#: sent to 0, and denies a member it does not know, alpha among them before v60 (ROBOT_HEAD).
HEAD_PARAMS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
ROBOT_DO = UpstreamRef(
    "robot.do",
    "VERIFIED",
    src(_PROTO, 1108),
    "request {skill} -> IntentResult {accepted, reason?}. Answered on accept/refuse, not on "
    "completion: 'a refusal names the scripted move already holding the robot'. From "
    "daemon-v0.18.8 it plays an emotion as well as a skill (SKILLS, MOVE_ECHO). From v77 it takes "
    "a twist for one run of a configured skill too, command, which is left out of the wire while "
    "it is absent and which Roboglot does not send (lib.rs:763-774). From daemon-v0.25.0 robotd "
    "refuses sit_toggle for a duck in roller mode that is not seated, 'roller mode does not sit — "
    "the wheels cannot take the seat', and still stands a seated one (robotd/src/main.rs:6454-6462 "
    "and :6614-6615, robotd/src/control.rs:102-104 and :697-708). So on wheels Roboglot's sit "
    "fails with robotd's reason, and padd's sit for a pad that is gone is refused as well "
    "(PAD_DRIVES). A configured skill whose file would not load is refused by name there, 'is "
    "configured but its policy would not load', unless the release ships a skill of that name, "
    "which runs in its place (main.rs:853-890 and :6620-6621), where such a skill used to take "
    "every policy down (SKILLS).",
)
ROBOT_POSE = UpstreamRef(
    "robot.pose",
    "VERIFIED",
    src(_PROTO, 1113),
    "NOTIFICATION {z, roll, pitch, active} standing body pose offsets",
)
ROBOT_ENABLE = UpstreamRef(
    "robot.enable",
    "VERIFIED",
    src(_PROTO, 1061),
    "request {on, toggle?} -> {accepted, reason?}; `toggle` is #[serde(default)], so sending "
    "{on} alone is valid. This is POLICY execution, not a flag: upstream says it 'can bring a "
    "limp robot up as a side effect of being asked to drive', so treat it as motion.",
)
ROBOT_INIT = UpstreamRef(
    "robot.init",
    "VERIFIED",
    src(_PROTO, 1079),
    "power the joints and ramp to the home pose; MOVES EVERY JOINT. Roboglot never sends this.",
)
ROBOT_RELAX = UpstreamRef(
    "robot.relax",
    "VERIFIED",
    src(_PROTO, 1085),
    "torque off — the robot collapses. Roboglot never sends this.",
)
ROBOT_SOUND = UpstreamRef(
    "robot.sound", "VERIFIED", src(_PROTO, 1128), "request {tag, hold?}; tags only, no TTS"
)
ROBOT_SUBSCRIBE = UpstreamRef(
    "robot.subscribe",
    "VERIFIED",
    src(_PROTO, 1401),
    "request {hz?} -> SubscribeResult, then robot.state notifications. State is NOT pushed "
    "until this is sent. The answer also carries what is constant for the process: "
    "{accepted, walk?, stand?, unavailable?, sitstand?, ground_pick?, skills[]}.",
)
ROBOT_STATE = UpstreamRef(
    "robot.state",
    "VERIFIED",
    src(_PROTO, 5775),
    "notification {t, move{requested,applied,source?,limited_by?}, head[4], policy, "
    "safety{fallen,limp,gravity,gain?,picked_up}, loop{hz,missed}, joints, targets, velocities?, "
    "currents_ma?, impact_guard?, odom, theremin?, laser?, soccer?, follow?, autonomous?, chorale?, "
    "t_ns, imu?, frames?, skeleton?, hearing?}. head is the head robotd commands this tick: the slot "
    "robot.look and robot.head write, smoothed, and taken over by the idle look-around while it "
    "runs (ROBOT_HEAD). move.source, from v60, is the name the client gave itself whose robot.move "
    "is in the slot, and absent when it gave none (lib.rs:6032-6036). impact_guard, from v53, is "
    "read off the servos only while somebody subscribes, one more bus transaction a tick on servos "
    "that have the guard (robotd/src/main.rs:4994-5006).",
)
STATE_AUTONOMOUS = UpstreamRef(
    "robot.state.autonomous",
    "VERIFIED",
    src(_PROTO, 5862),
    "True while 'The duck on its own is switched on', and absent while it is off, from v60 "
    "(lib.rs:5862-5865), which first shipped in daemon-v0.21.0, on API 61. The switch is robotd's, "
    "robot.autonomous. It is off by default and begins each boot as [autonomous] enabled says "
    "(robotd-params/src/lib.rs:456, robotd/src/main.rs:1532-1539), and `robotctl autonomous "
    "on|off`, an NFC tag and a phone move it until the next (docs/design/autonomous.md:26-44). "
    "While it is on, the robot's own brain, autod, drives the duck as any client does "
    "(docs/design/architecture.md:90): it sends robot.move and robot.head on every tick of its "
    "own, 50 a second, zeros included while it stands (autod/src/main.rs:61 and :1089-1106), sits "
    "the duck down and stands it up, turns laser tracking and soccer on, and cuts the policy and "
    "gives it back to get the duck up after a fall (autod/src/main.rs:921-996). 'There is no "
    "arbitration inside robotd: every intent slot is last-writer-wins' "
    "(docs/design/autonomous.md:111), and autod stands aside for two drivers alone, a pad that is "
    "in use, which it knows by a move.source of 'padd', and a ball game somebody else started "
    "(autod/src/main.rs:876-914). A walk of Roboglot's would take turns on the legs with autod's, "
    "ten twists a second against fifty. So while it is true Roboglot sends nothing that moves the "
    "duck, ends what it was doing, and says what switches it off. It does not switch it off "
    "itself: whoever switched it on is the one to. robotd switches laser tracking and a ball game "
    "off with it, and leaves the follower as it was (robotd/src/main.rs:6706-6735; STATE_FOLLOW). "
    "From daemon-v0.25.0 it is not for a duck in roller mode: robot.autonomous on one is refused, "
    "'the duck on its own does not run in roller mode yet', and a boot in roller mode leaves it "
    "off whatever [autonomous] enabled says (main.rs:191-193, :1532-1539 and :6710-6723, "
    "docs/design/autonomous.md:36-40). A switch to roller turns it off, as a switch of mode has "
    "since daemon-v0.24.2 (ROBOT_SET_MODE). This, STATE_SOCCER, STATE_LASER and STATE_FOLLOW are "
    "read off every frame, and which of the four has the duck is extras.own_driver. What Roboglot "
    "sends while one has is one rule, in roboglot_microduck/drivers.py.",
)
STATE_SOCCER = UpstreamRef(
    "robot.state.soccer",
    "VERIFIED",
    src(_PROTO, 5857),
    "What soccer mode is doing, absent while it is off, from v58 (lib.rs:5855-5857), which first "
    "shipped in daemon-v0.21.0, on API 61. 'Soccer mode itself moves nothing: it is what a pad "
    "daemon reads' (lib.rs:1202-1203). Its autonomous is true while the robot plays by itself "
    "(lib.rs:3733-3735), and then robotd's own loop turns the duck until the camera finds a purple "
    "ball, walks it there, lines a foot up and kicks (robotd/src/soccer.rs:16-25), sharing the "
    "robot as laser tracking does (robotd/src/main.rs:3169-3230; STATE_LASER). It asks for a twist "
    "with no ball in sight too, so it has the legs whenever no client's twist is fresh and moving, "
    "and it queues its kick then (main.rs:3231-3241). `robotctl soccer on|auto|off`, an NFC tag, a "
    "phone and the pad switch it (docs/robot/cheatsheet.md:1241-1259). Roboglot takes the duck for "
    "robotd's while autonomous is true, and a game played by hand, on the pad, for no driver at "
    "all. A walk of Roboglot's goes past it and a seat halts it, as with the dot, and as with the "
    "dot a duck in roller mode does not sit from daemon-v0.25.0 (STATE_LASER).",
)
STATE_LASER = UpstreamRef(
    "robot.state.laser",
    "VERIFIED",
    src(_PROTO, 5854),
    "What laser tracking sees and does, absent while it is off, from v52 (lib.rs:5851-5854), which "
    "first shipped in daemon-v0.19.0, on API 53. It follows a red dot on the floor with the head "
    "and walks to it, and 'It shares the robot with every other driver rather than taking it: a "
    "client stick that is deflected wins over the dot, and with no dot in sight the robot does "
    "what it was asked to' (lib.rs:1149-1151). In the control loop that is: on every tick the "
    "dot's twist takes the place of the clients' unless theirs is younger than the deadman and not "
    "zero, and the dot's head the place of theirs unless theirs is younger than CLIENT_HEAD_S and "
    "not centred (robotd/src/main.rs:3141-3166). The block says which of the two it took on that "
    "tick: head, 'The head is following the dot this tick', and walk, the legs "
    "(duck-ipc-proto/src/lib.rs:3593-3599), which is true of a duck parked on the dot as well, "
    "whose twist is zero. So a stop does not end it, and nor does a walk of Roboglot's, which only "
    "goes first while it lasts. What halts such a duck is its seat: while it sits, its controller "
    "puts the seat's own command in place of whoever's twist (robotd/src/control.rs:823-829), "
    "starts no scoop, 'One move at a time and none from the seat' (control.rs:629), and no skill "
    "but one whose entry_pose is seated, from v69, which 'runs in the seat's place and hands the "
    "seat back when it ends' (control.rs:35-38). A skill is seated only where its manifest or "
    "`robotctl policy add` says so, 'absent is standing' (robotd-params/src/lib.rs:2473-2474). The "
    "only skills the laser, soccer and the follower ask for are soccer's kicks, and none of the "
    "three asks the duck to get up. From daemon-v0.25.0 a duck in roller mode does not sit when "
    "asked (ROBOT_DO), and neither the laser nor soccer is barred from one "
    "(robotd/src/main.rs:6683-6701), so there nothing Roboglot sends halts the dot's walk but a "
    "walk of its own, for as long as it lasts. It is off by default "
    "(robotd-params/src/lib.rs:1470), and `robotctl laser-track on|off`, an NFC tag and a phone "
    "switch it (docs/robot/cheatsheet.md:1168-1179). Roboglot takes the duck for the laser's while "
    "either is true, and not for as long as tracking is on: with no dot it asks for nothing, 'so "
    "it can be left on while driving'.",
)
STATE_FOLLOW = UpstreamRef(
    "robot.state.follow",
    "VERIFIED",
    src(_PROTO, 5861),
    "What the follower sees and does, absent while it is off, from v71 (lib.rs:5858-5861), which "
    "first shipped in daemon-v0.23.2, on API 72. It keeps the head on a duck or a person and walks "
    "the duck after it, 'stopping 20 cm from a duck and 30 cm from a person' "
    "(docs/robot/cheatsheet.md:1212-1239), and it shares the robot 'exactly as the laser does', "
    "after the laser and soccer (robotd/src/follow.rs:31-33): on every tick its twist and its "
    "head take the place of the clients' on the same two tests as the dot's, so it never drives "
    "against the laser or soccer either (robotd/src/main.rs:3245-3283; STATE_LASER). The block "
    "says which it took: head, 'The head is following the target this tick', and walk, 'The legs "
    "are the follower's this tick' (duck-ipc-proto/src/lib.rs:3955-3960). With nothing in sight "
    "or remembered it asks for neither (follow.rs:223-229). So a stop does not end it, a walk of "
    "Roboglot's goes first while it lasts, and a seat halts its legs, as with the dot, where a "
    "duck in roller mode has none from daemon-v0.25.0 (ROBOT_DO). It is off by default and has no "
    "switch of its own: `[follow] enabled`, which `sudo robotctl configure` edits, applies live "
    "(deploy/robotd.toml:640-651), and a drive-mode switch, which turns the laser, soccer and "
    "autonomous mode off, leaves it on (robotd/src/main.rs:483-495 and :6809-6811). Roboglot takes "
    "the duck for the follower's while either is true, and not for as long as following is on.",
)
CLIENT_HEAD = UpstreamRef(
    "a client's head command outranks robotd's own drivers for a second",
    "VERIFIED",
    src("robotd/src/main.rs", 119),
    "LASER_CLIENT_HEAD, 'How recently a client must have sent a non-zero head pose for it to win "
    "over laser tracking', is one second, since 'robot.look sets it once and it stays. A client "
    "that set one a minute ago is not steering the head now, and the dot should have it' "
    "(robotd/src/main.rs:114-119). Laser tracking, autonomous soccer and the follower all go by "
    "it, and a head with every joint within 0.001 rad of the middle is nobody's however fresh it "
    "is (main.rs:3146-3147, :3213-3214 and :3263-3264). So one robot.look holds the head against a "
    "dot for a second, and a gaze holds it for as long as each re-send lands within a second of "
    "the one before. Roboglot sends a held gaze every SHARED_GAZE_HOLD_S, half of that, to a robotd "
    "from CLIENT_HEAD_SINCE_API up, the version that brought laser tracking, and every "
    "GAZE_HOLD_S, as before, to one older. A head held straight ahead cannot be kept from the dot "
    "that way, and Roboglot lets go of it once the state says the dot, the ball or the follower "
    "has it (STATE_LASER, STATE_SOCCER, STATE_FOLLOW).",
)
#: How old a client's head command may grow before robotd's laser tracking, autonomous soccer and
#: follower take the head over it (CLIENT_HEAD), and the API version laser tracking came with: 52,
#: which first shipped in daemon-v0.19.0 on 53 (STATE_LASER). Nothing contests the head of one
#: older.
CLIENT_HEAD_S = 1.0
CLIENT_HEAD_SINCE_API = 52
STATE_ODOM = UpstreamRef(
    "robot.state.odom",
    "VERIFIED",
    src(_PROTO, 6021),
    "{position: [x, y, z] in metres, z the trunk's height above the ground plane; yaw in "
    "radians} (lib.rs:6021-6026). 'The contact-odometry estimate: trunk pose in the world frame "
    "the IMU chose at boot. There is no magnetometer and no absolute reference', the frame being "
    "'wherever the robot was when it came up' (lib.rs:6016-6019). The field is `default` "
    "(lib.rs:5842-5846), so a robotd from before the estimator sends no key, which Roboglot reads "
    "as no odometry. Roboglot reads it as a pose whose frame lasts one connection and begins again "
    "when the duck is picked up, falls or rides a fall down (roboglot.space.odometry).",
)
STATE_T_NS = UpstreamRef(
    "robot.state.t_ns",
    "VERIFIED",
    src(_PROTO, 5870),
    "CLOCK_MONOTONIC at the tick in nanoseconds, 'the same clock as TofFrame::t_ns, so a mapper "
    "can put a state sample and a depth frame on one axis'; zero from a daemon predating it, "
    "where 't is still the loop's own elapsed time' (lib.rs:5870-5874). Roboglot times odometry by "
    "it, and by t on a robotd that sends no t_ns.",
)
TOF_FOV = UpstreamRef(
    "the head's ToF sees 45 degrees per axis",
    "VERIFIED",
    src("kinematics/src/tof.rs", 34),
    "'The sensor's square field of view, degrees per axis' is 45 by 45, 'per ST's datasheet for "
    "both generations' (kinematics/src/tof.rs:32-34), an 8 by 8 grid of zones across it "
    "(tof.rs:28-29). A walk to a place takes it, with mapd's range, for what the duck's map "
    "sees from each stop (MapdSource.view).",
)
TOF_FOV_DEG = 45.0
"""TOF_FOV, as a number."""
#: The order robot.state.joints is indexed in, JOINT_NAMES (lib.rs:930-946): the left leg, the
#: neck, head and mouth, then the right leg.
JOINT_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
MOVE_ECHO = UpstreamRef(
    "robot.state.move.requested",
    "VERIFIED",
    src("robotd/src/main.rs", 5010),
    "The twist robotd was last asked for, as it was asked. robot.move stores [vx, vy, vyaw] "
    "untouched (robotd/src/main.rs:5715) and every state frame reports it as requested, beside "
    "applied, the twist the control loop hands its controller: the one asked for, or zero once the "
    "deadman finds it stale, smoothed toward each new value and held at zero through robotd's "
    "limp-fall sequence (main.rs:4229-4242, :4282-4283). robotd's own test holds requested to what "
    "was asked: 'what the client asked for must survive to the stream' (main.rs:10083), so the "
    "deadman does not zero it. robot.stop does, and is answered at once (main.rs:7036-7039, "
    "robotd/src/intents.rs:406-409). So does an emotion, new in daemon-v0.18.8: while robot.do "
    "plays one, robotd puts a zero twist in place of the one asked for on every tick of it, and "
    "requested reports that zero (robotd/src/emotion.rs:12-17 and :96-97, main.rs:3285-3294). And "
    "from daemon-v0.19.0 one of robotd's own drivers puts its own twist there, on every tick it "
    "has the legs (STATE_LASER, STATE_SOCCER), which the same frame says, so Roboglot reads who "
    "has the duck before it judges a twist: without that, a twist no client sent read as another "
    "client's. robot.move is a notification, so robotd answers nothing when it cannot parse one, "
    "and this is the only place Roboglot can see whether a twist was taken. Once the state has "
    "gone a few frames without showing one it sent, counted over the walks of a verb up to each "
    "stop, Roboglot sends no robot.move until the verb that sent it ends. An emotion that plays "
    "while a verb walks, one a stock pad's Y or bumpers start among them (PAD_DRIVES), ends the "
    "walk that way, since nothing in the state says an emotion is playing, and the verb says "
    "robotd has not taken its twist. When the frame it quotes said a zero twist, the only one an "
    "emotion leaves, on a robotd that names daemon-v0.18.8 or later in its hello (EMOTIONS_SINCE), "
    "it names an emotion as one cause beside a twist robotd could not parse and another client's, "
    "and says robotd logs 'emotion started' as one begins (main.rs:3505). The API version cannot "
    "say which robotd that is: daemon-v0.18.6 and daemon-v0.18.7 report API 50 too, and play no "
    "emotion.",
)
ROBOT_HEALTH = UpstreamRef(
    "robot.health",
    "VERIFIED",
    src(_PROTO, 5443),
    "request -> {healthy, degraded?, reason?, battery{volts,percent}?, goal_pwm?, motors?, "
    "cpu_temp_c?, cpu_throttle?, control_loop?, bus, imu?}. Roboglot reads healthy, reason and "
    "battery, and for stand_up imu's ready, 'Has the orientation filter converged?' "
    "(lib.rs:5600-5603), without which robotd starts no policy (STAND_UP_WATCH). degraded is 'Only "
    "meaningful when healthy is false' (lib.rs:5445-5455), and from v48 "
    "a servo or the IMU board that goes quiet on a running robot is degraded, naming what went "
    "silent, where it was unhealthy (lib.rs:495-502). From daemon-v0.25.0 a configured skill whose "
    "file would not load is degraded as well, 'configured skills that would not load', where it "
    "took every policy down and robotd answered 'policy unavailable', unhealthy. The robot then "
    "'walks and does everything else it is asked' (robotd/src/main.rs:1242-1246 and :1259-1281; "
    "SKILLS). healthy is false either way, so Roboglot's heartbeat stops a verb on both, as it "
    "did.",
)
ROBOT_MODE = UpstreamRef(
    "robot.mode",
    "VERIFIED",
    src(_PROTO, 1239),
    "request -> {mode, soccer?, autonomous?, laser?, theremin?, flashlight?}, the switches from "
    "v58, v60 and v67, each absent while it is off (lib.rs:4064-4088). Documented, not called: the "
    "state frames Roboglot reads say what the first three do (STATE_AUTONOMOUS, STATE_SOCCER, "
    "STATE_LASER), and this would say only that they are on. No frame says the mode, walk or "
    "roller, and stand_up goes without it: from daemon-v0.25.0 it waits as long as a duck in "
    "roller mode can take to get up, whichever mode the duck is in (STAND_UP_WATCH). It says "
    "nothing of the follower, whose switch is a line of robotd's config (STATE_FOLLOW).",
)
ROBOT_SET_MODE = UpstreamRef(
    "robot.setMode",
    "VERIFIED",
    src(_PROTO, 1249),
    "request {mode: 'walk'|'roller'}. Documented, not sent. From daemon-v0.24.2 a switch to the "
    "other mode first turns laser tracking, soccer and autonomous mode off, 'so that the new mode "
    "does not start by chasing an old dot or ball on the other policy', and leaves the follower on "
    "(robotd/src/main.rs:6803-6811 and :483-495). From daemon-v0.25.0 a duck in roller mode does "
    "not sit when asked (ROBOT_DO), gets up after a fall with the walking gait (STAND_UP_WATCH), "
    "is watched for a pick-up (SAFETY_PICKED_UP) and does not run autonomous mode "
    "(STATE_AUTONOMOUS). No state frame says which mode a duck is in, and Roboglot does not ask "
    "(ROBOT_MODE).",
)
ROBOT_POLICIES = UpstreamRef(
    "robot.policies",
    "VERIFIED",
    src(_PROTO, 1255),
    "request -> PoliciesResult {mode, enabled, slots, skills, homed?, sitting?}: what each "
    "policy slot runs, whether the duck has reached its home pose, and whether it is 'parked in "
    "its seat'. Documented, not called. The policy label on every robot.state frame already "
    "says both: robotd reports 'sit' while the seat latch holds the duck and 'homing' while the "
    "joints ramp home (POLICY_LABELS_DRIVEN, POLICY_LABELS_NOT_DRIVEN), so asking would cost a "
    "request per state read for nothing the label lacks. It is what to switch to if the labels "
    "ever stop saying it.",
)
TOF_STREAM = UpstreamRef(
    "tof.stream",
    "VERIFIED",
    src(_PROTO, 1498),
    "on tofd socket; then tof.frame notifications (8x8)",
)
TOF_FRAME = UpstreamRef("tof.frame", "VERIFIED", src(_PROTO, 1515))
PAD_INPUT = UpstreamRef(
    "pad.input",
    "VERIFIED",
    src(_PROTO, 1482),
    "The raw input stream of the pad padd drives from, which padd answers itself on SOCKET_PADD. "
    "It exists because 'padd polls the last known stick value and keeps sending it at 50 Hz', so "
    "a radio that stops delivering reports still looks like a live driver to robotd, and only "
    "this stream shows the gap (lib.rs:1470-1481). It is a tap and ranks nothing: what the pad "
    "asks for reaches robotd as robot.move and robot.do, the calls any client makes (PAD_DRIVES).",
)
PAD_DRIVES = UpstreamRef(
    "padd drives while a pad is connected",
    "VERIFIED",
    src("pad-map/src/continuous.rs", 22),
    "From the moment a gamepad connects ('pad connected — driving', padd/src/main.rs:513), padd "
    "sends robot.move on every tick its sticks ask for motion, fifty a second (lib.rs:1477-1478), "
    "and re-sends an unchanged stop every HEARTBEAT, 100 ms, while they do not: 'without it "
    "robotd's twist would age past the deadman while a pad sat connected and idle' "
    "(pad-map/src/continuous.rs:7-22, padd/src/main.rs:615-620). What a pad asks for is worked "
    "out in pad-map since daemon-v0.17.0, a crate netpadd runs too, which drives robotd from a "
    "pad over UDP in padd's place when [netpad] enabled says so (padd/src/main.rs:181-184, "
    "pad-map/src/loss.rs:8-11). robotd keeps one twist and ranks no client above another: "
    "robot.move sets it whoever sent it (robotd/src/main.rs:5714-5715), and a continuous intent "
    "is 'last-writer-wins' (lib.rs:1041-1046, robotd/src/intents.rs:7-10). So a pad does not "
    "out-rank Roboglot. While its sticks are still, its stops and Roboglot's re-sent twist land in "
    "turn, ten a second each, and robot.state.move.requested shows whichever came last "
    "(MOVE_ECHO). A stick that asks for motion is sent more often than Roboglot re-sends, so the "
    "pad's twist is the one robotd holds most of the time. The buttons are robot.do requests, "
    "and a pad nobody has configured runs sit_toggle on A, the ground pick on B and the emotions "
    "excited, yes and no on Y and the two bumpers (robotd-params/src/lib.rs:502-506 and :534-539). "
    "On a duck in roller mode A and X run nothing, whatever [pad] says: 'Sit ↔ stand has no "
    "meaning on wheels' (pad-map/src/mapper.rs:141-149). With the pad gone, padd sends nothing, "
    "and after PAD_LOST_SIT, 1 s, it asks robotd to sit a robot that is not sitting already, and "
    "asks again every 100 ms for 5 s more while robotd refuses (pad-map/src/loss.rs:17-28, "
    "padd/src/main.rs:451-495 and :649-656). From daemon-v0.25.0 robotd refuses every one of those "
    "on a duck in roller mode, which does not sit (ROBOT_DO), so that duck stands where the "
    "deadman stopped it (DEADMAN). All of that is a duck whose own brain is off. From "
    "daemon-v0.21.0, while robot.autonomous is on, 'A pad that is merely connected sends nothing': "
    "it drives from a touch until 30 s after the last one, and one that goes while it is not "
    "driving sits nobody down (pad-map/src/engage.rs:1-12; STATE_AUTONOMOUS).",
)

SKILLS = UpstreamRef(
    "ground_pick | kick_left | kick_right | sit_toggle | roulade",
    "VERIFIED",
    src(_PROTO, 3977),
    "`pub type Skill = String`: 'A name, not an enumeration.' These five are still the skills a "
    "stock robot answers to, but a robot's skills are config now, so an unknown one is refused "
    "with the list it does know. From daemon-v0.18.8 robot.do plays an emotion too, a head, "
    "body and beak timeline with a sound, and a release ships thirteen: angry, curious, defiant, "
    "devastated, excited, impatient, laugh, mmh, mock, no, sad, yes and yes_fast "
    "(robotd/emotions/, robotd/src/emotion.rs:1-10, robotd/src/main.rs:6423-6436). Roboglot sends "
    "none of them. SKILL_SOURCE is where a client learns the real list. From daemon-v0.25.0, v79, "
    "a configured skill whose file would not load costs that skill alone: 'Such an entry used to "
    "take every policy down with it; now it costs its own skill' (lib.rs:784-789). robotd leaves "
    "it out of that list and refuses it by name (ROBOT_DO), unless the release ships a skill of "
    "that name, which then runs in its place (robotd/src/main.rs:853-870 and :874-877), and either "
    "way reports itself degraded (ROBOT_HEALTH).",
)
#: The release robot.do first plays an emotion in, daemon-v0.18.8 (SKILLS): robotd/src/emotion.rs
#: is not at daemon-v0.18.7, and daemon-v0.18.6 and daemon-v0.18.7 report API 50 as
#: daemon-v0.18.8 does, so it is the release a robotd names in hello, not its API version, that
#: says whether it can play one (MOVE_ECHO).
EMOTIONS_SINCE = (0, 18, 8)
SKILL_SOURCE = UpstreamRef(
    "robot.subscribe -> SubscribeResult.skills",
    "VERIFIED",
    src(_PROTO, 4779),
    "'The configurable one-shot skills this robot has, in priority order, and the names "
    "robot.do answers to. A list rather than a field per skill, because which skills a robot "
    "has is now config: a client learns them here instead of assuming five. The emotions in "
    "`[emotions] dir` come last.' (lib.rs:4779-4784). robotd lists the release's own emotions "
    "there as well as the ones in that directory (robotd/src/emotion.rs:7-10, "
    "robotd/src/main.rs:7016-7023). From daemon-v0.25.0 a configured skill whose file would not "
    "load is not among them, unless the release ships one of that name, which takes its place "
    "(SKILLS).",
)
SOUND_TAGS = UpstreamRef(
    "alarm | greet | inquire | peck | chirp | coo | wheee",
    "VERIFIED",
    src(_PROTO, 3181),
    "SoundTag enum, snake_case on the wire. These seven are the ones every robotd Roboglot serves "
    "has. From v63 there is an eighth, bwep, 'A tiny cute retch' (lib.rs:3196-3197), which an "
    "older robotd refuses as unknown and Roboglot does not send.",
)
SOUND_TAG_LIST = ("alarm", "greet", "inquire", "peck", "chirp", "coo", "wheee")

ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_BUSY = 1
ERR_PROTOCOL_MISMATCH = 3
ERR_PERMISSION_DENIED = 14

DEADMAN = UpstreamRef(
    "robotd intent deadman",
    "VERIFIED",
    src(_ROBOTD_DOC, 694),
    "'if intents stop arriving, the velocity goes to zero. Stop is not limp'. robotd zeroes a "
    "twist older than [safety] deadman_ms, 'Intent age past which the velocity is zeroed', 500 ms "
    "by default (robotd-params/src/lib.rs:3435-3436 and :3541). Our walk verb re-sends robot.move "
    "at 10 Hz, so robotd's twist never grows that old while a verb walks, and the deadman stops "
    "the legs only once Roboglot's twists stop arriving: a link that drops, a process that dies. A "
    "connected pad's stops reach robotd sooner than that (PAD_DRIVES).",
)
#: What stops a walk, in seconds: the age past which robotd's deadman zeroes a twist by default
#: (DEADMAN), how often padd re-sends its stop while a pad's sticks are still, its HEARTBEAT, and
#: how long after a driving pad goes padd asks robotd to sit the duck, its PAD_LOST_SIT
#: (PAD_DRIVES). The pages that say what stops a Roboglot walk state each of them.
DEADMAN_S = 0.5
PAD_HEARTBEAT_S = 0.1
PAD_LOST_SIT_S = 1.0
NO_TWIST_CLAMP = UpstreamRef(
    "robotd clamps no twist",
    "VERIFIED",
    src("robotd/src/main.rs", 5265),
    "What limits a tick, robot.state's move.limited_by, is the deadman, a joint target past the "
    "actuator's travel, or one that is not finite, and nothing else "
    "(robotd/src/main.rs:5265-5272). While the walking policy drives, the twist robot.move last "
    "asked for reaches its observation as it was asked, smoothed toward each new value, until the "
    "deadman zeroes a stale one (main.rs:4232-4242, duck-control/src/obs.rs:306-310), an emotion "
    "or one of robotd's own drivers puts its own in its place (MOVE_ECHO), or a client holds the "
    "body-pose mode, robot.pose with active true, in which the controller zeroes it "
    "(robotd/src/control.rs:859-861 and :842-844), or from daemon-v0.25.0 a duck in roller mode "
    "is getting up, when the walking gait gets a zero command whatever a client sent "
    "(control.rs:834-840; STAND_UP_WATCH). The controller zeroes its own copy "
    "(control.rs:822), so robot.state's move.requested and move.applied (main.rs:5010-5011) never "
    "show that zero. From daemon-v0.18.6 the smoothing can be held to an acceleration too, "
    "[policy] accel_vx, accel_vy and accel_vyaw, and only the roller's forward and back has one by "
    "default: 'walking never asked for a limit' (main.rs:2270-2283, "
    "robotd-params/src/lib.rs:3410-3417). padd sends a zero twist with every pose in its own "
    "body-pose mode (pad-map/src/mapper.rs:712-713), which move.requested does show, as it shows a "
    "pad's stops (PAD_DRIVES). And the policy 'only follows commands inside the range it was "
    "trained on — asking for more than that is asking, not getting' "
    "(robotd-params/src/lib.rs:345-346). [pad_drive], what a gamepad's full stick asks for, is "
    "'what the *pad* asks for, not a limit on the robot. A robot.move from anywhere else is not "
    "bounded by it' (lib.rs:344-345): 0.4 m/s forward, 0.3 m/s back and sideways and 1.0 rad/s of "
    "turn, which 'still feel right on the robot' on the velstand it went back to (lib.rs:365-377; "
    "VELSTAND). Back was 0.4 m/s too from daemon-v0.16.2 to daemon-v0.18.8, and to daemon-v0.16.1 "
    "it was 0.3 m/s forward and back and 1.5 rad/s of turn. The Microduck's speed caps are "
    "Roboglot's own: its manifest's limits, 0.3 m/s forward, 0.2 m/s sideways and 1.0 rad/s of "
    "turn, the turn the pad asks for, which every verb that walks is clamped to "
    "(roboglot.verbs.core.speed_limits).",
)
STATE_NEEDS_SUBSCRIBE = UpstreamRef(
    "robot.state is not pushed until robot.subscribe",
    "VERIFIED",
    src(_ROBOTD_DOC, 917),
    "'robot.subscribe turns a connection into a stream; the loop publishes into a bounded "
    "broadcast and never waits on a subscriber, so a slow client gets a gap rather than "
    "applying backpressure.' A connection that never subscribes learns nothing about the "
    "robot, which is why the transport subscribes during connect().",
)
FALLEN_IS_A_REPORT = UpstreamRef(
    "safety.fallen gates nothing upstream",
    "VERIFIED",
    src(_ROBOTD_DOC, 699),
    "'The fall verdict is a report, not a rule. It is computed every tick — projected gravity in "
    "the trunk frame, debounced 0.2 s', and it 'gates nothing'. robotd's one answer to a fall is "
    "limp_fall, on by default at the pin as it has been since daemon-v0.16.2 "
    "(robotd-params/src/lib.rs:3544): robotd poses a duck it catches falling and hands it back to "
    "the policy (LIMP_FALL), while the verdict still gates nothing. With it off, as it was by "
    "default from daemon-v0.13.0 to daemon-v0.16.1 (VELSTAND says why), 'a fall changes nothing: "
    "the policy keeps driving and the humans stay in charge' (lib.rs:3451-3452). Refusing to walk "
    "a fallen robot is Roboglot's own decision, so Roboglot must actually be reading the frame to "
    "make it. The verdict is not the opposite of up: it is gravity past fall_gravity_z, -0.5, so a "
    "trunk more than 60 degrees over, held for 0.2 s, and one sample nearer upright than that "
    "clears it (duck-control/src/safety.rs:309-319, robotd-params/src/lib.rs:3539-3540). A duck "
    "its limp-fall sequence left on its front lies at about 58 degrees, 'a hair short of "
    "fall_gravity_z, so not fallen' (robotd-design.md:726-727), with the policy driving it, which "
    "is why stand_up goes by robotd's own measure of up where robotd has one (STAND_UP_WATCH).",
)
LIMP_FALL = UpstreamRef(
    "robotd's limp-fall sequence",
    "VERIFIED",
    src("robotd/src/main.rs", 3910),
    "[safety] limp_fall, 'The only thing the daemon does about a fall' "
    "(robotd-params/src/lib.rs:3448). On by default at the pin (lib.rs:3544), as it has been since "
    "daemon-v0.16.2, and off by default at daemon-v0.16.1 (lib.rs:2048 there). daemon-v0.11.0 and "
    "daemon-v0.12.0 had it on by default too, handing the duck back to the standing network "
    "(lib.rs:1576 at daemon-v0.11.0, :1666 at daemon-v0.12.0), and daemon-v0.13.0 turned it off as "
    "velstand became the default walk (lib.rs:1771 there). On, robotd takes a duck off its policy "
    "once fresh readings from a ready IMU predict a fall while the walking or standing network "
    "drives it, unless the duck is already down, and never during a skill, a ground pick, a sit or "
    "the rise from one (robotd/src/main.rs:3943-3980, robotd/src/control.rs:588-598), so it "
    "catches no fall during Roboglot's kick or grab. It holds the twist at zero until it hands the "
    "duck back (main.rs:4229-4235). It lets the duck land limp, each tick labelled limp_fall with "
    "safety.limp true, until it has landed or limp_fall_max_ms, 1.5 s, has passed, then ramps it "
    "to the standing pose over limp_fall_pose_ms, 0.6 s, labelled limp_pose (main.rs:3982-4049, "
    ":4683-4704 and :5022, lib.rs:3552-3553). Then it hands the duck back to the policy, where "
    "'with nobody driving the standing network is what command magnitude selects — which is the "
    "stand-up. A client that *is* driving gets its walk back' (main.rs:4034-4036). With no "
    "standing network loaded, as on a stock robot, 'the hand-back is to velstand at zero command, "
    "which stands still' (lib.rs:3444-3446), and whether velstand gets the duck up from there is "
    "upstream's word and nobody else's (VELSTAND). From daemon-v0.25.0 a duck in roller mode is "
    "not handed to the roller network, which 'was never trained to get up': the walking gait gets "
    "it up, watched as a stand-up is, or with [policy] roller_getup off robotd parks it at the "
    "home pose straight after the ramp (main.rs:4010-4022 and :4041-4047; STAND_UP_WATCH). It "
    "drops the sequence only when something else takes the robot: the policy disabled, the torque "
    "off or the joints ramping home, the shutdown sit, or the power off (main.rs:3926-3941). "
    "Roboglot sends no walk meanwhile: both labels and safety.limp read as not standing, as "
    "safety.fallen does, and a verb that was walking is held until it ends. With these defaults "
    "the sequence is over within about 2.1 s, and to daemon-v0.20.1 that is the end of robotd's "
    "answer: the policy gets the duck up or it does not. A duck robotd still has in the sequence "
    "when stand_up's wait is over, ten seconds there, is one it caught falling in the wait's last "
    "two seconds or so, and stand_up says so. From daemon-v0.21.0 robotd goes through the second "
    "half again for a stand-up that stalls, and limp_pose says that as well (STAND_UP_WATCH).",
)
#: The labels of the two halves of robotd's limp-fall sequence, the limp and the pose
#: (LIMP_FALL). robotd gives every tick of the sequence one of them, whether or not its fall
#: verdict says the duck is down, and safety.limp is true on the first half's ticks and no others.
#: From daemon-v0.21.0 limp_pose is also the pose between two of its tries at a stand-up
#: (STAND_UP_WATCH).
LIMP_FALL_LABELS = ("limp_fall", "limp_pose")
STAND_UP_WATCH = UpstreamRef(
    "robotd's stalled stand-up: tried again, then parked",
    "VERIFIED",
    src("robotd-params/src/lib.rs", 3556),
    "New in daemon-v0.21.0, with [safety] limp_fall on. 'From the back, the stand-up sometimes "
    "gets half-way and stays there: the policy holds a pose it never gets out of' "
    "(robotd/src/main.rs:245-256). So whenever the policy takes the duck, after a fall robotd "
    "caught or from an enable on the floor, robotd gives it limp_fall_standup_ms, 3 s, to have it "
    "up, and if it is not, ramps the duck back to the standing pose, labelled limp_pose, and hands "
    "it over again, limp_fall_standup_retries times in a row, 3 by default (main.rs:4052-4124 and "
    ":4609-4620, robotd-params/src/lib.rs:3487-3496 and :3555-3556). Up is its own measure and not "
    "the fall verdict (FALLEN_IS_A_REPORT): gravity's z in the trunk frame at limp_fall_tilt_z, "
    "-0.90, or below, about 26 degrees of tilt, for limp_fall_arm_ms, 0.2 s, 'so a robot rocking "
    "through vertical on its way up is not called standing' (main.rs:253-254 and :289-309, "
    "robotd-params/src/lib.rs:3545 and :3549). Out of tries, it parks the duck: the same ramp, "
    "then stiff at the home pose with no policy driving, every tick labelled held, 'until it has "
    "been upright and still for limp_fall_standup_resume_ms (1 s), which is somebody standing it "
    "on its feet and letting go' (main.rs:4125-4174 and :4582-4583, "
    "docs/design/robotd-design.md:739-748). The policy is still enabled then, so robot.enable {on: "
    "true} changes nothing for a parked duck (main.rs:4150-4156): nothing but a hand does, or the "
    "policy switched off and on, which Roboglot does not do. The watch has run on a duck in roller "
    "mode too since daemon-v0.21.0, with the roller network trying to get it up. From "
    "daemon-v0.25.0 a duck in roller mode gets up with the walking gait instead, after a fall or "
    "from an enable while it is fallen, kept in its standing slot and labelled stand, at a zero "
    "command: 'the client's twist, head and body are not passed on, because the walking gait asked "
    "to move on wheels would try to walk' (robotd/src/control.rs:453-458 and :834-840, "
    "main.rs:4177-4181). robotd wants it up for ROLLER_GETUP_UPRIGHT, 1 s, before it hands it back "
    "to the roller network, since 'a switch mid-rise would hand the roller a robot still rising', "
    "where a walking duck is up after limp_fall_arm_ms, and each try is longer by the difference, "
    "0.8 s, 'the timeout stretched by as much' (main.rs:186-189 and :4074-4084). Nothing in the "
    "state names the watch, so stand_up reads what it does: it waits as long as the tries can take "
    "by these defaults, and from daemon-v0.25.0 as long as a roller's can, since no frame says "
    "which mode the duck is in and it does not ask (ROBOT_MODE), calls the duck up by the gravity "
    "in the frames, which on wheels can be 0.8 s before robotd hands it back and passes a twist on "
    "again, and takes a held that stays for robotd having given up where robotd posed the duck "
    "before it, or where it was there at the request and the request changed nothing of it. Any "
    "other held is a duck nothing drives for another reason, which the request or a moment ends: a "
    "policy somebody switched off (main.rs:7044-7071), or one that waits for the orientation "
    "filter, for which every tick after the ramp to the home pose, or after an enable on a duck "
    "already there, is held until 'the policy starts when it is ready' (main.rs:4500-4509 and "
    ":4576-4590), and robot.health says whether it is (ROBOT_HEALTH). No call reports the "
    "settings, so a robotd given more tries, or longer ones, can still be at it when the wait is "
    "over, and the duck is then said to be posed again or to be still down.",
)
#: The release robotd first tries a stand-up again in, and parks the duck it could not get up
#: (STAND_UP_WATCH). Not at daemon-v0.20.1, and no API version says it, since nothing of it is on
#: the wire.
STAND_UP_WATCH_SINCE = (0, 21, 0)
#: The watch in numbers, and the limp-fall sequence a fall goes through before it, at the defaults
#: (robotd-params/src/lib.rs:3545-3557): the longest limp and the ramp to the standing pose
#: (LIMP_FALL), how long the policy has for each try, how many more there are after the first, how
#: long a parked duck has to stand before robotd hands it back, and robotd's measure of up,
#: gravity's z in the trunk frame and for how long.
LIMP_FALL_MAX_S = 1.5
LIMP_FALL_POSE_S = 0.6
STAND_UP_TRY_S = 3.0
STAND_UP_RETRIES = 3
STAND_UP_RESUME_S = 1.0
UPRIGHT_GRAVITY_Z = -0.90
UPRIGHT_FOR_S = 0.2
#: The release robotd first gets a duck in roller mode up in, with the walking gait, and how long it
#: wants that duck up before it hands it back to the roller network, ROLLER_GETUP_UPRIGHT, where a
#: walking duck is up after UPRIGHT_FOR_S: each of a roller's tries is longer by the difference
#: (STAND_UP_WATCH, robotd/src/main.rs:186-189 and :4074-4084). Not at daemon-v0.24.2, and no API
#: version says it. No state frame says which mode a duck is in either, and Roboglot does not ask
#: (ROBOT_MODE).
ROLLER_GETUP_SINCE = (0, 25, 0)
ROLLER_UP_FOR_S = 1.0
SAFETY_PICKED_UP = UpstreamRef(
    "safety.picked_up",
    "VERIFIED",
    src(_PROTO, 6069),
    "'Somebody is holding the robot: the pick-up detector ([pickup]) has paused the policy and "
    "the legs hold the pause pose until it is put back down', and while it is true the policy "
    "label reads held. 'Absent from a robotd that predates the detector, which reads as never "
    "picked up.' Roboglot reads it before safety.fallen, because a duck held at an angle also "
    "reads as fallen, and nothing that moves the duck is sent while it is true. It first shipped "
    "in daemon-v0.15.2, on the API 37 that daemon-v0.15.0 and daemon-v0.15.1 report without it, "
    "so the version cannot say whether a robot has it, and Roboglot publishes whether its frames "
    "carry the key as extras.pickup_detection. robotd writes the key whether or not [pickup] is "
    "enabled, so present means the detector exists, not that it runs. It ran only on a walking "
    "duck before daemon-v0.25.0, and from then on a duck in roller mode too, by [pickup] roller, "
    "on by default and 'a trial: the classifier was trained on the walking policy only and has "
    "never seen wheels' (robotd/src/main.rs:4183-4190, robotd-params/src/lib.rs:1934-1938).",
)
STATE_FRAMES = UpstreamRef(
    "RobotState.frames",
    "VERIFIED",
    src(_PROTO, 5883),
    "{camera, tof, head_imu?}: where the camera and the ToF sensor are in the trunk frame at "
    "this tick's measured head joints, 'from the same head FK robot.look uses'. A pose is "
    "{pos} in metres and {quat} scalar-first [w, x, y, z], and camera is the OpenCV camera "
    "frame, '+x right, +y down, +z along the optical axis' (lib.rs:5926-5937). On the stream "
    "since API 24, which first shipped in daemon-v0.12.0 on API 27. Roboglot turns camera's "
    "optical axis, quat applied to [0, 0, 1], into extras.head_yaw_deg and head_pitch_deg, "
    "where the camera points from the trunk, positive left and up: the convention Roboglot's "
    "verbs read head_yaw_deg in. It records whether a robot reports "
    "frames at all as extras.robotd.state_frames, and reads the head_yaw joint instead on a "
    "robotd that does not (HEAD_YAW_SIGN).",
)
HEAD_YAW_SIGN = UpstreamRef(
    "+head_yaw looks left (+y) on alpha",
    "VERIFIED",
    src("kinematics/src/head.rs", 261),
    "Upstream's own test of its head FK pins the sign of two joints, so that 'an MJCF update' "
    "cannot make 'the robot nod the wrong way' (kinematics/src/head.rs:250-264): this one, and "
    "'+head_pitch looks DOWN (-z) on alpha'. On a frame with no frames.camera, Roboglot takes "
    "the measured head_yaw joint, robot.state.joints at its index in JOINT_NAMES, as "
    "extras.head_yaw_deg, with this sign, which ignores how the pitch joints tilt the plane "
    "the head pans in. It takes no pitch that way: the camera's pitch is neck_pitch and "
    "head_pitch through the FK together, and robotd's home pose holds both at 0.3491 rad "
    "(DEFAULT_POSITION, duck-control/src/model.rs:37-53), so the head_pitch joint alone says "
    "nothing Roboglot could read as up or down.",
)
IDLE_HEAD = UpstreamRef(
    "robotd's idle look-around",
    "VERIFIED",
    src("robotd-params/src/lib.rs", 1230),
    "New in daemon-v0.16.1, the first release with it, on API 41; daemon-v0.16.0, on API 39, has "
    "none, and the commit that brought it to upstream's main was still on API 39. robotd counts "
    "the duck still once the look-around is on in the robot's mode, which by default it is when "
    "walking and is not on the roller (robotd-params/src/lib.rs:1164-1166 and :1271-1273), the "
    "policy has the robot, nothing asks it to move, nobody has commanded the head for IDLE_AFTER "
    "(2 s), and it is not falling, held, singing or running a skill "
    "(robotd/src/main.rs:4254-4267), and once it has counted it still for IDLE_AFTER more "
    "(robotd/src/idle_head.rs:118-125), so no sooner than twice IDLE_AFTER after the last head "
    "command, it takes the head over. 'It looks around the straight head, not wherever the head "
    "was last left': it eases the commanded head back to the middle as it fades in and hands it "
    "back as it fades out, both over FADE (1.5 s), 'so nothing jumps' (idle_head.rs:21-25, "
    "robotd/src/main.rs:4289-4290). Around the middle it glances up to 0.6 rad of yaw and 0.2 rad "
    "of pitch, with small shifts and a slow drift on top, leans the neck up to 0.15 rad, now and "
    "then tilts the head 0.3 rad, and once it has been idle 45 s now and then yawns, the head "
    "tipping back (robotd-params/src/lib.rs:1230-1258). IDLE_AFTER and FADE are [idle] after_s and "
    "fade_s from daemon-v0.17.3, read here at their defaults, and the head is taken over rather "
    "than added to from daemon-v0.17.9. A robot.look or robot.head from anyone resets the wait, "
    "'so a client steering the head is never fought' (robotd/src/intents.rs:300-301), and only for "
    "as long as it keeps steering. So Roboglot holds a gaze: after a robot.look it sends "
    "LookResult.head again as robot.head every GAZE_HOLD_S, half of IDLE_AFTER, or sooner to a "
    "robotd whose own drivers contest the head (CLIENT_HEAD), until a stop, the next look, one of "
    "those drivers or another client steering the head, a link that fails or the end of the "
    "connection. And go_to and search_scan wait FADE after centring the head, since a glance that "
    "was under way when the look arrived takes that long to fade out, and on mediad's /frame they "
    "steer only on a frame taken after the wait (MEDIA_FRAME_ON_REQUEST). No call reports [idle]'s "
    "after_s, fade_s or enabled, so Roboglot takes the defaults read here for every robotd from "
    "IDLE_HEAD_SINCE_API up, in whichever mode. A robot retuned to glance sooner or to fade for "
    "longer is not one Roboglot can see: its gaze hold can then let go, taking a glance for "
    "another client's head, and go_to and search_scan can steer on a frame a glance is still "
    "fading out of. On one with the look-around off, or one that glances no sooner and fades no "
    "longer, Roboglot only waits longer than it needs, so a robot Roboglot drives should keep "
    "after_s at IDLE_AFTER or more and fade_s at FADE or less, or set enabled false.",
)
#: The idle look-around in numbers (IDLE_HEAD): robotd counts the duck still only once nobody
#: has commanded the head for IDLE_AFTER (robotd/src/main.rs:4265), starts the look-around once
#: it has counted it still for IDLE_AFTER more (robotd/src/idle_head.rs:118-125), and fades it
#: in or out over FADE (:127). Both are [idle] settings, after_s and fade_s, and these are their
#: defaults (robotd-params/src/lib.rs:1230-1231). No call reports either, so Roboglot takes these
#: for every robot's, a retuned one's included (IDLE_HEAD says what that costs).
IDLE_AFTER_S = 2.0
IDLE_FADE_S = 1.5
#: The API version the first release with the idle look-around reports, daemon-v0.16.1's. A
#: robotd on an older one is not waited for. A build of upstream's main from between
#: daemon-v0.16.0 and daemon-v0.16.1 can glance on a lower number, but a robot runs a release.
IDLE_HEAD_SINCE_API = 41
VELSTAND = UpstreamRef(
    "velstand.onnx",
    "VERIFIED",
    src("robotd-params/src/lib.rs", 3322),
    "The walk a stock robotd loads at the pin: 'The velstand gait (set v5) walks on a twist and "
    "stands still at zero command, so no standing network is loaded by default', and "
    "alpha_walking.onnx and alpha_stand.onnx 'stay in the set for a board that loads them back by "
    "hand' (robotd-params/src/lib.rs:3317-3320). Its subscribe answer names it in `walk`. "
    "limp_fall's stand-up hands the duck to the standing network, which is why limp_fall was 'Off "
    "by default since the velstand gait became the default walk' from daemon-v0.13.0 to "
    "daemon-v0.16.1 (lib.rs:1971 at daemon-v0.16.1). It is on from daemon-v0.16.2, and with no "
    "standing network loaded 'the hand-back is to velstand at zero command, which stands still' "
    "(lib.rs:3444-3446; LIMP_FALL). Which velstand that is has gone back one. robotd seeds a robot "
    "with the policy set v11 from daemon-v0.25.0 (scripts/seed-policies.sh:51), v10 from "
    "daemon-v0.21.0, v9 from daemon-v0.19.0 and v8 from daemon-v0.16.2 to daemon-v0.18.8, where "
    "daemon-v0.16.1 seeded v7, and it moves a board on an older official set up on update. v9 is "
    "v7 again, since 'v8's velstand turned out worse than v7's on the robot' (upstream's commit "
    "b390136), v10 changes the roller alone (740bb23), and v11 is v10 and one more file, "
    "roller_stand_up.onnx, which a duck in roller mode gets up with (244a29d; STAND_UP_WATCH), "
    "and which v11's manifest.json calls 'a byte-for-byte copy of velstand.onnx from set v10'. "
    "So what v8's manifest said of its own network, that it gets up from a fall reliably and "
    "tracks the yaw it is asked for, is said of none a robot is seeded with now: the velstand "
    "entry of v11's manifest.json is v10's, which is v7's word for word and names neither "
    "(pollen-robotics/microduck-policies on Hugging Face). What upstream says of a stand-up now "
    "is robotd's own: 'from the back the policy sometimes gets half-way and holds a pose it never "
    "gets out of' (docs/design/robotd-design.md:739-740; STAND_UP_WATCH). Nobody has seen either "
    "network under Roboglot.",
)

# ── what robot.state.policy can say ─────────────────────────────────────────────────────
#
# The wire label of whatever drove the tick, which names a network or a state of the robot.
# POLICY_LABELS_DRIVEN and POLICY_LABELS_NOT_DRIVEN are where each label is read, at the pin,
# and every one of them but `rest`, the end of a shutdown, was already there at bc41fb5. The
# tuples below sort them by what Roboglot may do with the duck, and an allowlist is what makes
# that safe: two labels stand the duck up, one seats it, and every other label, a skill's
# name, or one a newer robotd adds, reads as unknown.

POLICY_LABELS_DRIVEN = UpstreamRef(
    "walk, stand, ground_pick, sit, rise, <skill>, <skill>:unwind, skill",
    "VERIFIED",
    src("robotd/src/control.rs", 216),
    "The labels of a tick a network drove. 'Which network drove, as the wire label: walk, "
    "stand, ground_pick, sit, rise, or a configured skill's own name' (control.rs:216-217); a "
    "skill reports its name with ':unwind' while it unwinds, and 'skill' when its definition "
    "cannot be found (control.rs:798-802). Whether the duck is seated is the controller's seat "
    "latch: 'sit' while it holds the seat, 'rise' on the way up, and walk or stand once it is "
    "up (control.rs:823-851). From daemon-v0.25.0 stand is also a duck in roller mode getting up, "
    "which the walking gait does from the standing slot that is kept for it, and the roller "
    "network says walk (control.rs:834-840, robotd/src/main.rs:2564-2587; STAND_UP_WATCH). From "
    "v69 a skill whose entry_pose is seated 'runs in the seat's place and hands the seat back when "
    "it ends' (control.rs:35-38), so its name is on a seated duck for as long as it runs, where "
    "before it every skill started standing, and 'sit' comes back after it. Roboglot reads a "
    "skill's name as unknown either way. The label names a role and not a file: 'Two releases with "
    "different gaits both report walk' (robotd-design.md:926-927). An emotion reports no label of "
    "its own: the policy goes on driving under it (robotd/src/emotion.rs:12-17).",
)
POLICY_LABELS_NOT_DRIVEN = UpstreamRef(
    "held, homing, rest, limp_fall, limp_pose",
    "VERIFIED",
    src("robotd/src/main.rs", 4674),
    "The labels of a tick no network drove, from the match that picks policy_label every tick: "
    "limp_fall and limp_pose for the two halves of the limp-fall sequence, rest for the end of "
    "a shutdown, held while the pick-up detector pauses the policy (SAFETY_PICKED_UP), when "
    "inference fails, or when nothing is driving, and homing while the joints ramp to the home "
    "pose. From daemon-v0.21.0 limp_pose is also the pose between two tries at a stand-up, and a "
    "duck robotd parked after the last of them is one nothing is driving, so it reads held "
    "(robotd/src/main.rs:4582-4583 and :4757; STAND_UP_WATCH).",
)

#: The labels of the two networks that drive a duck on its feet: what Roboglot reads as standing.
STANDING_LABELS = ("walk", "stand")
#: The sit-stand network holding the seat: what Roboglot reads as sitting. Matched exactly.
SITTING_LABELS = ("sit",)
#: Every other label robotd itself names, and what the robot is doing while it says it. A
#: configured skill reports its own name instead (the robot's list is SKILL_SOURCE), then that
#: name with UNWIND_SUFFIX while it unwinds.
NOT_STANDING_LABELS = {
    "rise": "the sit-stand network is getting the duck up off its seat",
    "ground_pick": "the ground pick is scooping at the floor",
    "skill": "a skill whose definition robotd could not find is running",
    "held": "no network is driving the legs: none is enabled, a pick-up paused it, or it failed",
    "homing": "the joints are ramping to the home pose",
    "rest": "the duck is easing into its rest pose to shut down",
    "limp_fall": "the duck is riding a fall down at limp gain",
    "limp_pose": "the duck is ramping to its pose after a fall",
}
UNWIND_SUFFIX = ":unwind"
#: The labels of a tick robotd does not count the duck still on, whatever else holds, so that
#: its idle look-around cannot be waiting out IDLE_AFTER through one (IDLE_HEAD). limp_fall and
#: limp_pose are the two halves of the limp-fall sequence (robotd/src/main.rs:4692 and :4703),
#: which robotd's still excludes (main.rs:4261), and ground_pick, rise and skill are a scripted
#: move under way, which the controller counts as busy (robotd/src/control.rs:594-598) and still
#: excludes too (main.rs:4267), as it does a configured skill reporting its own name, and that
#: name with UNWIND_SUFFIX. held is not one of them: robotd also labels held a tick on which its
#: policy failed while it went on driving (main.rs:4743). A frame whose safety.picked_up or
#: safety.limp is true comes from a tick robotd did not count still on either (main.rs:5022-5025).
NOT_STILL_LABELS = ("limp_fall", "limp_pose", "ground_pick", "rise", "skill")

# ── where a frame comes from ────────────────────────────────────────────────────────────
#
# robotd's socket carries no picture. At the pin mediad hands one out three ways: its WebRTC
# video track, GET /frame on its console port, and media.frame on its local socket. Roboglot's
# `--camera-url` can reach the first two. The track is the picture as the camera took it, which
# on an alpha is a quarter turn off upright, and media.video, on each WebRTC peer's control
# channel, says how far to turn it and what the lens is. What mediad's detectors find rides that
# channel too. From daemon-v0.23.2 each frame on the track says when it was taken, in an RTP
# header extension (ntp-64), and the sender reports are on the robot's clock
# (mediad/src/pipeline.rs:2187-2236 and :2255-2300). Roboglot's WebRTC camera reads neither, so it
# knows no more of a frame's age than it did.

MEDIAD_FRAME_HTTP = UpstreamRef(
    "GET :8080/frame",
    "VERIFIED",
    src("mediad/src/web.rs", 98),
    "mediad's console port answers GET /frame with one upright PNG per request, encoded from the "
    "whole picture on the robot, 'No downscale' (mediad/src/snapshot.rs:95), uncached "
    "(Cache-Control no-store) and at most four at a time. When it cannot hand one out, four being "
    "encoded already, no frame from its capture, or none within the 3 s it waits for one "
    "(snapshot.rs:9), it answers 503 'Camera snapshot unavailable; retry when capture is running.' "
    "(mediad/src/web.rs:103-137). The port is 8080, with no authentication, and from "
    "daemon-v0.19.0 it and the WebRTC signalling beside it listen on the robot's own loopback "
    "alone, 127.0.0.1 (mediad/src/main.rs:28 and :75, mediad/src/web.rs:3-4), where they listened "
    "on every address before. The unit that starts mediad asks for no other "
    "(mediad/systemd/mediad.service:45), so either is reached through an ssh forward, as "
    "Roboglot's pages have always said to. The route is new since bc41fb5, where the port served "
    "the console page alone: it first shipped in daemon-v0.13.0. From daemon-v0.17.3 mediad counts "
    "every PNG it serves as a photo taken, which it adds to the robot's vet book once a minute "
    "(mediad/src/web.rs:120-123, mediad/src/vetbook.rs:1-5 and :20-23), so each frame Roboglot "
    "pulls is one more photo in a book its owner can publish. When --camera-url's path is "
    "MEDIAD_FRAME_PATH, Roboglot pulls it at a rate of its own, lower than any other camera's, "
    "waits through a 503 at connect, takes the lens from the first frame's shape "
    "(ALPHA_UPRIGHT_FOV, BETA_UPRIGHT_FOV), and records whether the route has answered as "
    "extras.robotd.mediad_frame.",
)
#: The path mediad serves its snapshot at (MEDIAD_FRAME_HTTP), which is how Roboglot tells a
#: `--camera-url` that points at it from any other HTTP camera.
MEDIAD_FRAME_PATH = "/frame"
MEDIA_FRAME_ON_REQUEST = UpstreamRef(
    "a frame asked for is taken after it is asked for",
    "VERIFIED",
    src("mediad/src/pipeline.rs", 280),
    "mediad's capture branch copies a frame out only for a reader that has asked for one, and 'A "
    "reader waits for the next frame rather than taking the last one. The demand has to be "
    "answered by a capture that happens *after* it' (mediad/src/pipeline.rs:270-289), stamped "
    "captured_at at 'the moment the buffer existed' (pipeline.rs:1181-1183). GET /frame asks "
    "for its picture that way, through media.frame on SOCKET_MEDIA, once the request has reached "
    "it (mediad/src/web.rs:103-114, mediad/src/snapshot.rs:8-50, mediad/src/frame.rs:9 and "
    ":344), so the PNG it answers with was taken after Roboglot sent the request. The PNG carries "
    "no captured_at, so Roboglot stamps each /frame with the moment its request went out, which "
    "the picture is no older than: how old a frame is, and whether it was taken after a move "
    "go_to or search_scan made had settled, are both counted from then, which errs toward older "
    "and never toward younger. From daemon-v0.25.0 a WebRTC sender that deadlocks no longer "
    "stops the capture this reads from: 'The video branch drops frames too: a deadlocked "
    "webrtcsink once stopped the camera through a blocking video queue', and once it has taken "
    "none of the frames still arriving for ten seconds, mediad exits for systemd to start a fresh "
    "one, so a /frame asked for while that one starts finds no mediad (pipeline.rs:36-42, "
    "mediad/src/wedge.rs:18-27 and :36).",
)
MEDIA_FRAME = UpstreamRef(
    "media.frame",
    "VERIFIED",
    src(_PROTO, 977),
    "On SOCKET_MEDIA: 'One raw camera frame. mediad answers the JSON-RPC header, followed "
    "immediately by the bytes named in that header', the header being {width, height, format, "
    "bytes, captured_at_unix_us, rotate} with format UYVY. 'Deliberately not a Call', so it "
    "never reaches the WebRTC control datachannel. Roboglot does not call it.",
)
MEDIA_VIDEO = UpstreamRef(
    "media.video",
    "VERIFIED",
    src("mediad/src/session.rs", 57),
    "{width, height, rotate, mono_ns, real_ns, intrinsics?}: what the video is, which mediad "
    "answers itself on each WebRTC peer's control datachannel, as a call and as a notification "
    "it pushes when the channel opens (mediad/src/session.rs:35-54 and :160-192). The push can be "
    "lost: 'Pushing it when the channel appears races the browser', so upstream's own console "
    "asks, 'because a question it asks when it is ready cannot arrive too early'. width and "
    "height are the frame as it is sent, which nothing on the robot turns (CAMERA_MOUNT), rotate "
    "is 'Degrees clockwise the camera is mounted from upright', and intrinsics, absent rather "
    "than null 'when the geometry is unknown', are 'For the frame as it is sent': 'A consumer "
    "that rotates the image has to rotate these too — cx and cy swap, and so do fx and fy' "
    "(mediad/src/camera.rs:92-96). The swap is of the axes they lie along: a quarter turn "
    "clockwise sends the principal point, as it sends every pixel, from (cx, cy) to "
    "(height-1-cy, cx), not to (cy, cx). "
    "Roboglot's WebRTC camera asks once, which is the one line it "
    "writes to the channel, and reads the answer or the push, whichever comes. It hands out no "
    "frame until one of them has said rotate, and takes the field of view of an upright frame "
    "from intrinsics.",
)
CAMERA_MOUNT = UpstreamRef(
    "an alpha's camera is mounted a quarter turn off upright, a beta's upright",
    "VERIFIED",
    src("robotd-params/src/board.rs", 100),
    "camera_mount_degrees is 90 on the Zero 3W, the alpha board, whose 'IMX219 sits a quarter turn "
    "off', and 0 on the beta, whose 'GC2093 sits the right way up', and on the beta's main board "
    "with its V1.0 face board, a board new since daemon-v0.16.1, and mediad tells every consumer "
    "that angle as media.video's rotate (robotd-params/src/board.rs:95-105). Nothing on the robot "
    "turns the pixels, 'Nothing converts and nothing rotates' (mediad/src/pipeline.rs:28-34), "
    "since a videoflip cost the encoder its zero-copy path, so the WebRTC track off an alpha is "
    "sideways and the consumer turns it. Upstream's uyvy crate, which mediad turns its PNGs and "
    "its duck detector's input with, turns a frame clockwise by rotate: 'A quarter turn clockwise "
    "sends source (x, y) to upright (h-1-y, x)' (uyvy/src/lib.rs:58-82). Roboglot's WebRTC camera "
    "turns each frame the same way. A mediad started with --flip-in-pipeline turns the pixels in "
    "its pipeline as well and still reports the mount as rotate and the size the camera takes as "
    "media.video's width and height (mediad/src/main.rs:594-644 and :664-665), so a frame that "
    "comes in tall where those describe a wide one is one the pipeline turned, and Roboglot hands "
    "it out as it came rather than turn it onto its side again.",
)
ALPHA_INTRINSICS = UpstreamRef(
    "the alpha family's camera calibration",
    "VERIFIED",
    src("robotd-params/src/lib.rs", 974),
    "CameraIntrinsics::alpha(), 'the head camera module and M12 lens every alpha unit carries — "
    "one part across the family, so one solve is every unit's calibration', solved on a 1280 by "
    "720 frame 'as mediad sends it (unrotated)' (robotd-params/src/lib.rs:963-990), its numbers "
    "ALPHA_SOLVE. mediad sends it as media.video's intrinsics, scaled to the stream and "
    "with source family, unless the robot carries a solve of its own "
    "(mediad/src/camera.rs:224-237). Turned upright, an alpha frame is as wide as the rows it "
    "was sent with, across fy, so its lens is 2*atan(360/fy) on the solve's own frame: 37.4 "
    "degrees. Its principal point is not the frame's centre: turned upright it sits at "
    "720-1-cy, about 115 pixels left of the centre, and Roboglot's detectors take a bearing from "
    "the centre, so every bearing is about 6 degrees left of the one from the optical axis. "
    "They do not correct for it.",
)
#: CameraIntrinsics::alpha() (ALPHA_INTRINSICS): the frame it was solved on, its focal lengths
#: and its principal point, in pixels of that frame as mediad sends it, which is not turned.
ALPHA_SOLVE = {
    "width": 1280,
    "height": 720,
    "fx": 1061.8060025020175,
    "fy": 1062.193713957031,
    "cx": 596.7776848217006,
    "cy": 474.52348043048636,
}
IMX219_FOV = UpstreamRef(
    "an IMX219 sees 62 degrees across its frame's long side",
    "VERIFIED",
    src("mediad/src/sensor.rs", 120),
    "hfov_deg of the IMX219, the alpha robots' head camera behind its M12 lens, the 'Horizontal "
    "field of view across a frame in [Sensor::mode], degrees', that mode being 1920 by 1080 "
    "(mediad/src/sensor.rs:38-41 and :101-122). It is the same at every size mediad streams "
    "at, since each is the sensor's whole field scaled: 'the field of view is what stays fixed "
    "as the ISP scales the frame to whatever [media] quality asks for' (mediad/src/camera.rs:"
    "16-18). The beta's GC2093 had none at daemon-v0.16.1, since 'nobody has measured this lens "
    "yet', and from daemon-v0.18.0 it has a solve of its own, CameraIntrinsics::beta, '~85° "
    "across the 16:9 frame', its numbers BETA_SOLVE (robotd-params/src/lib.rs:945-961), and an "
    "hfov_deg of 85.2 (sensor.rs:131-132 and :152-153), which mediad sends as media.video's "
    "intrinsics. IMX219_FOV_DEG is the IMX219's number, and GC2093_FOV_DEG the GC2093's.",
)
#: The IMX219's field of view across its frame's long side, in degrees (IMX219_FOV).
IMX219_FOV_DEG = 62.0
#: The GC2093's field of view across its 16:9 frame's width, its long side too, in degrees:
#: mediad's hfov_deg, 2*atan(640/fx) on BETA_SOLVE (IMX219_FOV, BETA_UPRIGHT_FOV).
GC2093_FOV_DEG = 85.2
#: CameraIntrinsics::beta() (IMX219_FOV): the frame it was solved on, its focal lengths and its
#: principal point, in pixels of that frame as mediad sends it, which on a beta is upright
#: (robotd-params/src/lib.rs:945-961).
BETA_SOLVE = {
    "width": 1280,
    "height": 720,
    "fx": 695.6216231288809,
    "fy": 696.0209167299262,
    "cx": 627.4740538073111,
    "cy": 363.60566030048255,
}
#: The same solve's distortion, k1, k2, p1, p2 and k3 in OpenCV's order
#: (robotd-params/src/lib.rs:953-959), which Roboglot's detectors do not correct for
#: (BETA_UPRIGHT_FOV).
BETA_DISTORTION = (
    -0.368607360841971,
    0.13550162561831905,
    0.00012682873881955374,
    0.0008719998338708391,
    -0.022368269599378002,
)
FEATURE_STREAM = UpstreamRef(
    "media.detections",
    "VERIFIED",
    src("mediad/src/main.rs", 726),
    "mediad's neural detectors, pushed as a notification {source, width, height, took_ms, "
    "boxes[{x0,y0,x1,y1,score,label}]} (mediad/src/detect.rs:331-358) on each WebRTC peer's "
    "control datachannel and nowhere else: 'Detections go to the peer as notifications, on the "
    "same channel the console already reads robot.state from'. From v71 there are two, a duck's "
    "and a person's (robotd-params/src/lib.rs:111-126), each box says which found it, and each "
    "detector sends under its own name as source, 'so two detectors do not erase each other's'. "
    "While the follower is on, what it acts on comes the same way under the source follow "
    "(detect.rs:360-385, mediad/src/main.rs:778-787). They find ducks and people, not balls. A "
    "detector's own boxes are off by default, and two looks a second when on: '2 Hz is a "
    "thermal number, not a taste' (robotd-params/src/lib.rs:1041-1074, [duck_detector] and "
    "[person_detector]). Roboglot's WebRTC camera keeps the newest one, whichever source sent "
    "it, and steers on none of them.",
)

# ── how a program reaches a duck from somewhere else ────────────────────────────────────

RENDEZVOUS_LANE = UpstreamRef(
    "rendezvous control lane",
    "VERIFIED",
    src("mediad/src/relay.rs", 44),
    "What upstream sends a server-side agent over: JSON-RPC over HTTP/SSE through upstream's "
    "rendezvous service, which mediad's relay bridges to the robot's own sockets. Upstream names "
    "two limits on it. "
    "'No pixels': 'Video over this would be base64 inside JSON at the rate below', so frames "
    "come from WebRTC or media.stream (docs/design/remote-access-design.md:611-612). And 'What "
    "it is not is a teleop lane': 'The rendezvous allows 1200 requests per 60 s per peer', and "
    "'exceeding it earns a `429` on the *whole peer*, which would take the robot's own lease "
    "down with it'. A walk under Roboglot re-sends its twist against robotd's deadman until it "
    "ends, a joystick's rate rather than a behaviour's, so Roboglot does not drive over it, and a "
    "robot elsewhere is reached over ssh with microduck:jsonrpc.",
)

# ── assumptions and things upstream has designed but not shipped ────────────────────────

STAND_UP_RPC = UpstreamRef(
    "stand_up asks robotd's policy to drive (robot.enable), which upstream does not promise "
    "gets a fallen duck up",
    "UNVERIFIED",
    src("robotd-params/src/lib.rs", 3444),
    "No such RPC. robot.enable {on: true} is policy execution, which 'can bring a limp robot up as "
    "a side effect of being asked to drive', and robot.init, the call upstream names for bringing "
    "up a duck that is on its feet, moves every joint and is never sent. On a robot whose policy "
    "is enabled already, as it is when the duck fell while the policy drove it, robot.enable {on: "
    "true} only sets the flag again (robotd/src/main.rs:7044-7053, robotd/src/intents.rs:599-601), "
    "so what stand_up learns comes from reading the duck as it waits, every quarter second. "
    "robotd's own stand-up after a fall is the end of limp_fall, on by default at the pin as it "
    "has been since daemon-v0.16.2 (robotd-params/src/lib.rs:3544): robotd hands a duck it caught "
    "falling back to velstand once it has posed it (LIMP_FALL). On daemon-v0.16.1 it is off, and "
    "'With it off, a fall changes nothing: the policy keeps driving and the humans stay in charge' "
    "(lib.rs:3451-3452). Whether velstand gets a duck off the floor has not been seen under "
    "Roboglot on any release, and nor has anything below. To a robotd before daemon-v0.21.0 "
    "stand_up waits up to ten seconds, calls the duck upright as soon as it reads standing, tells "
    "one robotd still has in its sequence so and to run stand_up again in a moment, and says one "
    "still down may need a hand. From daemon-v0.21.0 robotd keeps at a stand-up and then parks the "
    "duck (STAND_UP_WATCH), so stand_up waits for as long as all of its tries can take by its "
    "defaults, 16.5 s after the request, and from daemon-v0.25.0, whose tries are longer for a "
    "duck in roller mode, 19.7 s, calls the duck upright once every frame of a fifth of a second "
    "has shown it up by robotd's own measure, and ends sooner, saying that a hand is needed, once "
    "every reading of a whole second has been held, which is a duck robotd has parked.",
)
ALPHA_UPRIGHT_FOV = UpstreamRef(
    "a tall /frame is assumed to be an alpha's IMX219, 62 degrees from top to bottom",
    "UNVERIFIED",
    src("mediad/src/sensor.rs", 120),
    "Roboglot's own reading of mediad's GET /frame (MEDIAD_FRAME_HTTP), whose PNG carries no lens. "
    "On a stock robot only an alpha's camera gives a picture taller than wide: its IMX219 is "
    "mounted a quarter turn off upright (CAMERA_MOUNT) and turned upright for the PNG, so the 62 "
    "degrees along its long side (IMX219_FOV) run from the picture's top to its bottom, and "
    "across its width it sees 2*atan(tan(31 degrees) * w/h), 37.3 degrees at 720 by 1280. That "
    "is the module's design, with the principal point at the centre, and not a calibration: the "
    "alpha family's own solve gives a little more (ALPHA_INTRINSICS). It rests on the shape "
    "alone. A beta's camera sits upright and gives a 16:9 picture wider than tall, whose lens is "
    "BETA_UPRIGHT_FOV's, and a Zero 3W fitted with a GC2093 through [media] sensor gives a tall "
    "one, which is taken for an alpha's and is wrong there. And upstream's scripts/duck-sim "
    "renders its twin's camera "
    "rolled like an alpha's, at MuJoCo's 45 "
    "degrees across the frame as sent (mediad/src/main.rs:242-245, mediad/src/camera.rs:239-259), "
    "so a tall /frame from a twin is 45 degrees wide and this is wrong there. The first frame of "
    "a working /frame camera, when taller than wide, sets the manifest's camera_fov_deg from it "
    "and names this assumption beside it, so detections through it say they are uncalibrated "
    "and the log says to pass --fov-deg, which overrides it on roboglot run, and every state lists "
    "it in extras.assumptions while it is in use.",
)
BETA_UPRIGHT_FOV = UpstreamRef(
    "a 16:9 /frame wider than tall is assumed to be a beta's GC2093, measured through its "
    "solve's focal length, 85.2 degrees across",
    "UNVERIFIED",
    src("mediad/src/sensor.rs", 152),
    "Roboglot's own reading of mediad's GET /frame (MEDIAD_FRAME_HTTP), whose PNG carries no lens, "
    "beside ALPHA_UPRIGHT_FOV. On a stock robot only a beta's camera gives a picture wider than "
    "tall. Its GC2093 sits upright (CAMERA_MOUNT), so every frame media.frame hands the route "
    "carries a rotate of 0 (mediad/src/main.rs:246-248 and :474, mediad/src/frame.rs:364-371), "
    "and the PNG is that frame unturned and scaled by nothing (mediad/src/snapshot.rs:84-100, "
    "uyvy/src/lib.rs:182-187). The frame is the size [media] quality names, 1280 by 720 by "
    "default and 16:9 at every size (robotd-params/src/lib.rs:591-593 and :637-645), scaled by "
    "the ISP from the sensor's only mode, 1920 by 1080 (mediad/src/sensor.rs:126, "
    "mediad/src/pipeline.rs:1685-1688). The beta's solve was made on the 1280 by 720 frame as "
    "mediad sends it, which upstream calls a scaled readout of the sensor's only mode, 'so the "
    "same field at any size `mediad` streams' (robotd-params/src/lib.rs:941-942), its numbers "
    "BETA_SOLVE, and mediad's hfov_deg of 85.2 is 2*atan(640/fx) on it (sensor.rs:151-152): the "
    "field the solve's focal length gives across the frame's width, the same at any size. So a "
    "first frame that is 16:9 and wider than tall is taken for a beta's and measured through "
    "85.2 degrees, and a wide frame of any other shape gets no lens. That is the solve's focal "
    "length alone. Its principal point sits about 12 pixels left of the centre of a 1280 by 720 "
    "frame, which alone puts a bearing Roboglot's detectors take from the centre about 1 degree "
    "left of the one from the optical axis at the middle of the picture, and about half that at "
    "its edges. Its distortion (BETA_DISTORTION), which they do not correct for either, draws a "
    "thing in toward the middle the further out it is, so with both a bearing reads short of "
    "the solve's by about 1 to 3 degrees half way from the centre to an edge, 6 to 8 three "
    "quarters of the way and 12 to 14 near the edges, the more on the right, where the two add. "
    "It rests on the shape alone: an alpha whose mediad was started with --rotate 0, or a board "
    "fitted with another camera through [media] sensor, can give a 16:9 picture wider than tall "
    "too, and so does a 16:9 camera of your own served at /frame, which Roboglot reads as "
    "mediad's, and upstream's scripts/duck-sim twin with --rotate 0 or a declared beta board, "
    "whose frame is then not turned and is MuJoCo's 45 degrees from top to bottom, 72.7 across "
    "(mediad/src/main.rs:242-248, mediad/src/camera.rs:239-259), and this is wrong for each of "
    "them. mediad's own test pattern, which a beta board with no camera serves at 256 by 144 "
    "(robotd-params/src/lib.rs:855-857), is 16:9 too and is taken for a beta's. The first frame "
    "of a working /frame camera, when 16:9 and wider than tall, sets the manifest's "
    "camera_fov_deg to GC2093_FOV_DEG and names this assumption beside it, so detections through "
    "it say they are uncalibrated and the log says to pass --fov-deg, which overrides it on "
    "roboglot run, and every state lists it in extras.assumptions while it is in use. Until "
    "upstream's solve was read, a wide frame got no lens at all.",
)


def all_refs() -> list[UpstreamRef]:
    return [v for v in globals().values() if isinstance(v, UpstreamRef)]


def refs_by_status(status: Status) -> list[UpstreamRef]:
    return [r for r in all_refs() if r.status == status]
