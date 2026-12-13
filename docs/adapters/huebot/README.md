# Huebot

A 25 cm biped from Leif Rydenfalk, in Shenzhen ([ce-net.com/huebot](https://ce-net.com/huebot)),
with fifteen servos, an Arduino UNO Q for a brain, and
[behaviour code of its own](#huebots-own-behaviours). It does not run the Microduck runtime, and
its own API is closed, so its maker is writing a shim for the robot, a program that is to answer
the same calls the Microduck's `robotd` answers, the same way. **Roboglot has never run on a
Huebot, and nobody has seen the shim.**

This page is what Roboglot sends and reads, and
[what the shim is asked to answer](#what-huebots-shim-must-answer) for that to work.

* **`huebot:jsonrpc`** speaks robotd's protocol to the shim, and **`huebot:mock`** is the core's
  scripted body. Both come with `roboglot[huebot]`.
* **Huebot does not run the Microduck runtime,** its maker wrote on 2026-10-15.
* **Every backend's row** is in [adapters/status.md](../status.md), and the order to try a real one
  in is [adapters/huebot/hardware-checklist.md](hardware-checklist.md).

```bash
uv pip install 'roboglot[huebot]'      # Roboglot's own adapter package, and no robot library

# offline
roboglot run hello-world --robot huebot:mock --llm fake

# the robot, once its shim answers, through an ssh forward (below)
roboglot doctor --robot huebot:jsonrpc --address tcp://127.0.0.1:9870
```

## Backends

| `--robot` | What it is | Status |
|---|---|---|
| `huebot:mock` | the core's scripted body, with Huebot's manifest and verbs | ✅ every verb runs offline in the test suite |
| `huebot:jsonrpc` | the robot, over the shim its maker is writing for it | 🧪 robotd's method names, VERIFIED at the Microduck's pin, exercised against a fake shim over loopback, **never run against Huebot's shim** |

### What it shares with the Microduck

Huebot is a body of the Microduck's family
([ADR-0075](../../adr/0075-an-adapter-is-a-family-a-body-file-and-a-binding.md)). Its package is
one record, [`body.py`](../../../adapters/huebot/src/roboglot_huebot/body.py), over the verbs and
the transport in `roboglot-microduck`, which `roboglot[huebot]` installs with it.

* **It has** the protocol, the version gate, the check that the robot took each twist, the posture
  allowlist, the hold on a walk once the robot stops standing, the heartbeat and the reliance on
  the robot's own deadman. A fix to any of them is a fix for both robots.
* **It has no `gaze` and no `watch`,** since the shim does not answer `robot.look` yet, and
  [no `grab`](#robotsubscribe-then-robotstate) either.
* **It has not the Microduck's camera,** which comes from a daemon Huebot does not run. So a
  `--camera-url` ending in `/frame` is a snapshot server like any other here.

## What Huebot's shim must answer

This is what Roboglot needs from the shim, call by call, in the shapes robotd uses at
`daemon-v0.24.2`, where Roboglot read them. The maker named six calls, and Roboglot needs four
more.

| Call | What it is | Named by the maker |
|---|---|---|
| [`hello`](#hello) | a request: which version the shim speaks | yes |
| [`robot.subscribe`](#robotsubscribe-then-robotstate) | a request: start the state. Without it the connect fails | no |
| [`robot.state`](#robotsubscribe-then-robotstate) | the shim's own notification, ten times a second | yes |
| [`robot.move`](#robotmove-and-the-deadman) | a notification: the twist to walk at | yes |
| [`robot.stop`](#robotstop-and-robothealth) | a request: stop | yes |
| [`robot.health`](#robotstop-and-robothealth) | a request: the heartbeat | yes |
| [`robot.do`, `robot.sound`, `robot.enable`](#robotdo-robotsound-and-robotenable) | requests: a skill, a sound, drive again | no |
| [`robot.head`](#not-needed-yet) | not sent yet | yes |

A call the shim does not answer fails the verb that sent it, by name.

### How Roboglot reaches it

The protocol has no authentication: whoever can open the socket can drive the robot. So the shim
listens where only the robot itself can reach it, on a unix socket or on a port of the robot's own
loopback, `127.0.0.1`, and never on an address of the local network. Roboglot reaches it through an
ssh forward, which carries the account and the key that ssh already checks:

```bash
ssh -L 9870:/path/to/the/shim.sock <user>@<huebot>     # a unix socket on the robot
ssh -L 9870:127.0.0.1:<port> <user>@<huebot>          # or a port on the robot's own loopback
roboglot doctor --robot huebot:jsonrpc --address tcp://127.0.0.1:9870
```

Roboglot has no default address for the shim. Without `--address` it refuses as the robot is built,
before anything is opened or a run directory written, and says what to do:

```text
✗ error: huebot:jsonrpc needs --address: Roboglot knows no default for Huebot's shim, which is
         wherever its maker put it. Forward the shim's socket over ssh, `ssh -L 9870:<socket>
         <huebot>`, then pass --address tcp://127.0.0.1:9870
```

### The wire

- JSON-RPC 2.0, one object per line (NDJSON), each line ending in a newline. A line may be up to 1
  MiB.
- **A request** carries an integer `id`, and its answer echoes it with a `result`, or with an
  `error` of `{code, message}`. **A notification** carries no `id`, and nothing answers it.
- **What the shim does not know.** A method it does not have is `METHOD_NOT_FOUND`, -32601. A
  params member it does not take is `INVALID_PARAMS`, -32602, with the member named in the message.
- **The order.** Read each connection's lines in order. Apply a `robot.move` as it is read, before
  the next line, answer a request before reading the line after it, and write the `robot.state`
  frames on the same connection. Roboglot's check that a twist was taken counts on that order: an
  answer to anything it sent after a twist says the shim has read the twist.
- **The deadline.** Answer every request within 2 s, the deadline Roboglot gives each one
  (`request_timeout_s`). A call with no answer by then fails, and a `robot.health` that late fails
  the heartbeat, which ends the run.

### `hello`

```json
{"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"api_version": 75}}
{"jsonrpc": "2.0", "id": 1, "result": {"api_version": 75, "daemon_version": "0.1.0", "revision": null}}
```

- **`api_version`** has to be an integer. Answer 75, the version Roboglot read. A shim on any
  version from 23 up is served, with a warning in the log, in `roboglot doctor` and in every state.
  One below 23, or one whose answer names no integer version, is refused.
- **`daemon_version` and `revision`** are the shim's own build and commit, or `null`, and
  `roboglot doctor` prints them.

### `robot.subscribe`, then `robot.state`

**Required.** It is the first `robot.*` call Roboglot makes, and a shim that answers it
`METHOD_NOT_FOUND` fails the connect as not robotd. Until it is answered no state arrives, and
without state nothing walks.

```json
{"jsonrpc": "2.0", "id": 2, "method": "robot.subscribe", "params": {"hz": 10}}
{"jsonrpc": "2.0", "id": 2, "result": {"accepted": true, "skills": ["sit_toggle", "kick_left", "kick_right"]}}
```

`skills` lists every name `robot.do` answers to, and Roboglot offers a verb only for the skills
listed there:

| Verb | Sends | Offered when `skills` lists |
|---|---|---|
| `sit`, `stand` | `robot.do {skill: "sit_toggle"}` | `sit_toggle` |
| `kick` | `robot.do {skill: "kick_left"}` or `"kick_right"` | both `kick_left` and `kick_right` |

- **List `sit_toggle`** if Huebot has it, or Roboglot offers neither `sit` nor `stand`. robotd
  keeps it out of this list, since it is not a configurable skill there.
- **An answer with no `skills`** lists none. Roboglot reads nothing else in the answer, and shows
  the whole of it to the pilot in `extras.subscribed`.
- **`grab` is not offered at all,** whatever the shim lists. It sends `ground_pick`, and it waits
  for Huebot's maker to say what `ground_pick` does on Huebot and how the state reports that the
  robot holds something.

#### The state frame

From then on the shim sends a `robot.state` notification at the rate asked for, 10 a second, on
that connection, until it closes. A frame older than 1 s is not believed, and the robot reads as
`unknown` until the next one arrives. Each frame carries at least this:

```json
{
  "jsonrpc": "2.0",
  "method": "robot.state",
  "params": {
    "policy": "walk",
    "safety": {"fallen": false, "picked_up": false, "limp": false},
    "move": {"requested": [0.1, 0.0, 0.0]},
    "head": [0.0, 0.0, 0.0, 0.0],
    "joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  }
}
```

- **`safety.fallen`,** in every frame. A frame with no `safety` block, or one without `fallen`,
  reads as `unknown`, and nothing walks: `fallen: false` from a frame that does not say is not a
  fact about the robot.
- **`safety.picked_up`,** true while somebody holds the robot, in every frame. Roboglot reads it
  before `fallen`, since a robot held at an angle reads as fallen, and sends nothing that moves the
  robot while it is true. **A shim that leaves it out cannot tell Roboglot that somebody is holding
  Huebot:** walks then go out to a robot in somebody's hands, `stand_up` refuses, and
  `roboglot doctor` warns.
- **`safety.limp`,** true while the gains are dropped so the robot yields. It reads as `unknown`.
- **`policy`,** a string and the robot's posture, [below](#which-policy-to-send).
- **`move.requested`,** `[vx, vy, vyaw]`, how Roboglot sees that a twist was taken,
  [below](#how-the-state-shows-a-twist-was-taken).
- **`head`,** four numbers in radians, `[neck_pitch, head_pitch, head_yaw, head_roll]`: the head as
  it is commanded. This release does not read it, and the gaze a later one adds will.
- **`joints`,** fifteen numbers in radians, as measured, in the Microduck's order: `left_hip_yaw`,
  `left_hip_roll`, `left_hip_pitch`, `left_knee`, `left_ankle`, `neck_pitch`, `head_pitch`,
  `head_yaw`, `head_roll`, `mouth`, `right_hip_yaw`, `right_hip_roll`, `right_hip_pitch`,
  `right_knee`, `right_ankle`. So `head_yaw` is at index 7, and it is positive when the head looks
  left. Roboglot reads that one joint, as `extras.head_yaw_deg`, and steers on none.

robotd's frame carries more than this, and Roboglot passes `odom` and `loop` on to the pilot when
they are there. Nothing else in a frame is read, but for
[the drivers below](#a-robot-that-drives-itself).

#### The three safety flags are JSON booleans

Each has to be `true` or `false`.

- **`null`** in any of them reads exactly as the key being absent, as not reported. A null `fallen`
  stops every walk, a null `picked_up` makes `stand_up` refuse and `roboglot doctor` warn, and a
  null `limp` is not limp.
- **Anything else,** a number, a string, an object or a list, is a flag Roboglot cannot read. The
  robot reads as `unknown`, `posture_reason` and `extras.safety_unread` quote the value, and every
  walk and every `stand_up` is refused until the frames say `true`, `false` or `null` again.

#### Which `policy` to send

| `policy` | When |
|---|---|
| `walk` or `stand` | while the robot is on its feet and takes a twist |
| `sit` | while it is seated |
| anything else | a skill's own name while the skill runs, `held`, `homing`, or anything that drives the legs other than Roboglot's twists ([Huebot's own behaviours](#huebots-own-behaviours)) |

Only `walk`, `stand` and `sit` are read as a posture. Every other label reads as `unknown`, and
nothing walks, a label Roboglot has not read included.

#### How the state shows a twist was taken

`robot.move` is a notification, so `move.requested` is the only place Roboglot can see that a twist
was taken. It has to be exactly as the newest `robot.move` asked for it, unrounded. `robot.stop`
zeroes it, and the deadman does not.

A twist the state has not shown three frames after it went out, 0.3 s at 10 a second, is judged on
the frames that follow the shim's answer to a call Roboglot made after it. Once those do not show
it either, Roboglot holds the walk back and the verb fails.

#### A robot that drives itself

A frame may also say that Huebot is driving itself, the way robotd's does from API v60. All of it
is optional, and a shim that sends none of it is read as before.

- **`"autonomous": true`** for as long as behaviours of its own drive it, and no such key, or
  `false`, while none does.
- **`soccer` with `"autonomous": true` in it, and `laser` or `follow` with `"walk": true` or
  `"head": true`,** are read the same way, since robotd has those three drivers as well.
- **Any other value** in one of them, a word or a number, may be a driver, so Roboglot takes it for
  one and quotes it.

Roboglot then refuses every verb that moves Huebot and says why, that its own behaviours are on and
whom to ask, and ends a walk under way at its next twist.

### `robot.move`, and the deadman

```json
{"jsonrpc": "2.0", "method": "robot.move", "params": {"vx": 0.1, "vy": 0.0, "vyaw": 0.0}}
```

A notification: metres a second forward and to the left, and radians a second of turn, positive to
the left, in the trunk's frame. Roboglot sends one every 100 ms for as long as a verb walks, and
never more than 0.15 m/s forward, 0.1 m/s sideways or 0.75 rad/s of turn.

**The deadman is the shim's.** Once no `robot.move` has arrived for 500 ms, robotd's default, the
robot stops. Roboglot relies on that and nothing else when the link goes: a tunnel pulled out, a
laptop shut, a process killed. When Roboglot holds a walk back it sends nothing in its place, not
even a zero, and a `robot.stop` it cannot deliver leaves the deadman to stop the robot.

Step 3 of the [hardware checklist](hardware-checklist.md) tests it, on a stand, before anything
walks on the floor. The manifest claims it once a Huebot has passed that step. Until then
`huebot:jsonrpc` describes its `safety_authority` as `native: none` with no deadman, and Roboglot
relies on the shim's all the same, since nothing else stops a walk whose link died.

### `robot.stop` and `robot.health`

```json
{"jsonrpc": "2.0", "id": 3, "method": "robot.stop"}
{"jsonrpc": "2.0", "id": 3, "result": {"accepted": true}}
{"jsonrpc": "2.0", "id": 4, "method": "robot.health"}
{"jsonrpc": "2.0", "id": 4, "result": {"healthy": true, "reason": null, "battery": {"percent": 80}}}
```

**`robot.stop`** takes no params.

- It zeroes the velocity at once, and is not a limp.
- It zeroes `move.requested` too, and is answered before the shim writes another state frame, so
  that the frames before the answer are the ones built before the stop.
- Roboglot ends every walk and every run with one, and sends one when the pilot asks or the
  heartbeat fails.

**`robot.health`** takes no params, and Roboglot asks it twice a second as its heartbeat.

- An answer of `healthy: false`, with `reason` as the reason, fails it, and so does no answer
  within 2 s. Either sends a stop and ends the run.
- **`battery`** is optional. When it is there it is an object whose `percent` is a number from 0 to
  100, `{"percent": 80}`, which a task can end a run on, and anything else there reads as no
  battery.
- **As each walk starts** Roboglot also asks it, since its answer says the shim has read the walk's
  first twist.

### `robot.do`, `robot.sound` and `robot.enable`

```json
{"jsonrpc": "2.0", "id": 5, "method": "robot.do", "params": {"skill": "kick_left"}}
{"jsonrpc": "2.0", "id": 5, "result": {"accepted": true}}
{"jsonrpc": "2.0", "id": 6, "method": "robot.sound", "params": {"tag": "greet"}}
{"jsonrpc": "2.0", "id": 6, "result": {"accepted": true}}
{"jsonrpc": "2.0", "id": 7, "method": "robot.enable", "params": {"on": true}}
{"jsonrpc": "2.0", "id": 7, "result": {"accepted": true}}
```

**`robot.do`** runs one of the skills the subscribe answer listed, and is answered when the skill
is accepted or refused, not when it ends. Roboglot sends no `robot.do` for a name that list did not
carry. While a skill runs, `policy` names it, or says anything but `walk`, `stand` and `sit`, since
a robot reading `walk` mid-kick would be sent walks.

**`robot.sound`** plays one of seven tags, `alarm`, `greet`, `inquire`, `peck`, `chirp`, `coo` or
`wheee`. `quack` and `say` map their text to a tag, and the text never goes on the wire.

**`robot.enable`** asks the robot to drive again, and `stand_up` is the one verb that sends it, to
a robot that is down and that nobody holds. On robotd it is policy execution, which can bring a
limp robot up as a side effect of being asked to drive, so Roboglot treats it as motion.

- **After it,** Roboglot reads the state every 0.25 s, sending nothing more. It calls the robot
  upright the first time `policy` reads `walk` or `stand`, with `fallen` false and nobody holding
  it.
- **The wait ends at once** if somebody picks the robot up, nothing reports on it, or a `safety`
  flag stops being one Roboglot can read.
- **After 10 s without any of that,** it says the robot may need a hand. A refusal is a `stand_up`
  that failed.

### A boolean `accepted`

The answers to `robot.do`, `robot.sound` and `robot.enable` each carry a boolean `accepted`,
and a `reason` beside it when it is false. An answer without one is read as a refusal, never as
a yes: a skill the robot refused must not be reported as done. robotd writes `accepted` in its
answers to `robot.stop` and `robot.subscribe` too, and the shim may as well.

### Huebot's own behaviours

Huebot runs behaviour code of its own, the maker wrote on 2026-10-15: needs, an LED face, coming to
your hand. That code can move the robot without Roboglot, and nothing Roboglot reads tells that
motion from its own. So Roboglot assumes the code is off while the shim is driven, an assumption
with a [row of its own below](#unverified-huebots-side-and-what-we-do), and the
[hardware checklist](hardware-checklist.md) switches it off before its step 1.

If any of it can still move the robot, the shim is asked for two things:

- **A `policy` other than `walk` or `stand`** while anything but Roboglot's twists drives the legs,
  the behaviour's own name for example. Roboglot then reads posture as `unknown` and sends nothing
  that moves the robot, as it does while a skill runs. A frame that says `"autonomous": true` does
  as much, whatever the label is, and Roboglot can then tell the pilot what has the robot rather
  than that its posture is unknown.
- **A `robot.stop` that stops whatever is moving the robot,** the behaviour code included, and not
  only the twist Roboglot sent. robotd's own does less: it zeroes the twist its clients share, and
  a driver of its own goes on.

Two questions for the maker, which nothing Roboglot can read answers:

1. How is the behaviour code suspended while the shim is driven, and how can somebody standing
   at the robot see that it is?
2. How does motion the behaviour code makes appear in `robot.state`: under which `policy` label,
   does `move.requested` show it, and does the frame say `"autonomous": true`?

### Not needed yet

Roboglot sends neither of these to Huebot:

- **`robot.look`,** which points the head at a point and answers with the head joints it chose. Its
  maker says it is not on Huebot's side yet. So a look is refused inside Roboglot before anything
  is written, and `gaze` and `watch` are not offered. A later release adds them once the maker says
  `robot.look` answers on Huebot.
- **`robot.head`,** which a held gaze sends again.

Roboglot never sends `robot.init`, which moves every joint to its home pose, or `robot.relax`,
which drops the torque.

### The camera

The shim's socket carries no picture. Roboglot takes one from `--camera-url`: any HTTP address that
answers each request with one still image, a JPEG or a PNG, pulled five times a second.

- **One picture** may be at most 8 MB and has to arrive whole within 3 s of its request, headers
  and all. A frame older than 2 s is not handed out.
- **A stream,** MJPEG or anything else whose type is `multipart/*`, is refused before Roboglot
  reads any of it, naming the type. So is a redirect, naming where it points, since Roboglot
  follows none.
- **Without a frame at connect,** `observe`, `go_to`, `search_scan` and `approach_and` are not
  offered, and the manifest lists no camera.
- **The lens.** Nothing publishes its field of view, so the detector measures through a guess and
  says so, and `--fov-deg` gives it the real one.

How a frame gets off Huebot's IMX219 is the maker's to say, and the same forward reaches it:

```bash
ssh -L 8080:127.0.0.1:<port> <user>@<huebot>
roboglot doctor --robot huebot:jsonrpc --address tcp://127.0.0.1:9870 \
  --camera-url http://127.0.0.1:8080/<path>
```

## Upstream API

The protocol was read on 2026-12-12, in the Microduck's own source, pinned at
[`db5f4b2`](https://github.com/pollen-robotics/microduck/tree/db5f4b2ce7f9e383420119d63979983b07b3eb2b)
(`daemon-v0.24.2`), **API v75**, the pin the [Microduck adapter](../microduck/README.md) reads it
at. Every name Roboglot spells lives in
[`adapters/huebot/src/roboglot_huebot/upstream_api.py`](../../../adapters/huebot/src/roboglot_huebot/upstream_api.py),
which imports the protocol's from the Microduck's by name, so a re-pin of the one moves the other.
Nothing here has been run against Huebot's shim.

Huebot's side is the maker's word: an email to Rok Benko of 2026-10-15, which is not public, and
the maker's page, [ce-net.com/huebot](https://ce-net.com/huebot), read on 2026-10-20.

The maker's public code, [walking-robot-kit](https://github.com/Leif-Rydenfalk/walking-robot-kit),
Apache-2.0 and CC BY-SA 4.0, is the kit's electronics, firmware and control software. Its Rust
daemon serves an HTTP control page on port 8938 with no JSON-RPC, and Roboglot does not speak it.

### VERIFIED (robotd's protocol, read at the pin)

| Thing | Value | Used for |
|---|---|---|
| API version | `75` | `hello`: the version Roboglot read, and the one it sends. A shim on any other version from the floor up is served, with a warning in the log, in `doctor` and in `extras.shim` |
| API floor | `23` | the oldest protocol Roboglot has read end to end. A `hello` answered below it, or with no integer version, is refused at connect |
| `No daemon refuses a call because this number differs` | upstream's rule for two peers on different versions: what refuses instead is the call, `METHOD_NOT_FOUND` naming a method a release does not have, `INVALID_PARAMS` naming a member it does not know | why Roboglot serves a shim on a version it has not read. A verb whose call is refused either way fails naming the call and both versions |
| Framing | `NDJSON: one JSON-RPC 2.0 object per line` | the wire. No one line ends the link: one Roboglot cannot read is skipped, and only the shim closing the socket, or the socket failing, ends it |
| `robotd reads a connection's lines in order` | a notification is applied as it is read, a request is answered before the next line is read, and the frames and the answers go out on the same connection, a line at a time | when the shim can have read a twist: only the frames read after it answered a call Roboglot made after the twist count against it, and none read after it answered a stop |
| `hello` | params `{api_version}` → `{api_version, daemon_version, revision}`, the last two possibly `null` | connect |
| `robot.move` | **notification** `{vx, vy, vyaw}` m/s, rad/s, trunk frame, x forward, y left, +vyaw left | `move`, `go_to`, `search_scan`, re-sent every 100 ms. Never sent while posture is not `standing`, nor while the state says a driver of the robot's own has it, nor once the state has not shown one it was sent. Once the robot stops standing while a verb walks, a driver of its own takes it, or the shim stops showing its twists, `robot.move` is held back for every verb that has walked until each ends, and `extras.move_hold` says why |
| `robot.state.move.requested` | the twist the robot was last asked for, as it was asked, which `robot.stop` zeroes and the deadman does not | [how Roboglot sees that a `robot.move` was taken](#how-the-state-shows-a-twist-was-taken). `extras.move_echo` keeps the last verdict, and `search_scan` counts the turns it says it made by the ones the state showed |
| `robot.stop` | request; zero velocity, *not* limp. robotd refuses none, and ends nothing one of its own drivers is doing | `stop`, every walk's end and every run's. It goes out whatever has the robot, and Huebot's shim is asked for one that stops its behaviours too ([Huebot's own behaviours](#huebots-own-behaviours)) |
| `robot.do` | request `{skill}` → `{accepted, reason?}`, answered on accept or refusal rather than on completion | `kick`, `sit` and `stand`, only for skills the subscribe answer listed |
| `ground_pick \| kick_left \| kick_right \| sit_toggle \| roulade` | the names a stock Microduck answers to. A robot's skills are config, and an unknown one is refused | the names Roboglot's verbs send: `sit_toggle` for `sit` and `stand`, and `kick_left` and `kick_right` for `kick`. Nothing sends `ground_pick` or `roulade` |
| `robot.subscribe -> SubscribeResult.skills` | the skills a robot has, and the names `robot.do` answers to | which of `sit`, `stand` and `kick` a connected Huebot is offered, and which `robot.do` goes out |
| `robot.sound` | request `{tag, hold?}`; tags `alarm \| greet \| inquire \| peck \| chirp \| coo \| wheee`, no TTS | `quack` and `say`, text mapped to a tag |
| `robot.enable` | request `{on, toggle?}` → `{accepted, reason?}`. Policy execution, **not a flag**: it "can bring a limp robot up as a side effect of being asked to drive" | `stand_up` |
| `robot.init` / `robot.relax` | power the joints and ramp to the home pose, moving every joint / torque **off**, and the robot collapses | **never sent by Roboglot** |
| `robot.subscribe` → `robot.state` | request `{hz?}`, then notifications `{t, move{requested,applied,limited_by}, head[4], policy, safety{fallen,limp,gravity,gain?,picked_up}, loop{hz,missed}, joints, targets, laser?, soccer?, follow?, autonomous?, ...}` | state, at 10 Hz |
| `robot.state.autonomous` | true while the robot is switched to driving itself, from API v60, and absent while it is not | every verb that moves Huebot [is refused](#a-robot-that-drives-itself) while a frame says so. `extras.own_driver` says which driver has the robot and what ends it |
| `robot.state.soccer` | what soccer mode is doing, from API v58. Its `autonomous` is true while the robot plays by itself | the same, while its `autonomous` is true |
| `robot.state.laser` | what laser tracking does, from API v52. Its `walk` and `head` say which of the two is following the dot | the same, while either is true |
| `robot.state.follow` | what the follower does, from API v71. Its `walk` and `head` say which of the two is following the duck or the person it sees | the same, while either is true |
| `robot.state is not pushed until robot.subscribe` | a connection that never subscribes learns nothing about the robot | why the transport subscribes inside `connect()` |
| `safety.picked_up` | somebody is holding the robot; absent from a robotd older than its pick-up detector, "which reads as never picked up" | read before `safety.fallen`, and nothing that moves the robot goes out while it is true. Its absence is recorded as `extras.pickup_detection`, and `stand_up` refuses then |
| `walk, stand, ground_pick, sit, rise, <skill>, <skill>:unwind, skill` | the labels of a tick a network drove | `walk` and `stand` read as standing and `sit`, matched exactly, as sitting. Every other label is `unknown`, a skill's own name included, and refuses every verb that walks |
| `held, homing, rest, limp_fall, limp_pose` | the labels of a tick no network drove, `limp_fall` and `limp_pose` robotd's own answer to a fall | `unknown`. `stand_up` says a robot still reporting either at the end of its wait is answering a fall itself |
| `robot.health` | request → `{healthy, degraded?, reason?, battery{volts,percent}?, ...}` | the heartbeat, twice a second, and the battery |
| `robotd intent deadman` | "if intents stop arriving, the velocity goes to zero. Stop is not limp", after 500 ms by default | why `move` re-sends every 100 ms, and what stops the robot when Roboglot's twists stop arriving (`Huebot stops when robot.move notifications stop arriving`, below) |
| `robot.look` | request `{x, y, z, neck_pitch}` → `{head, clamped}` | not sent to Huebot (below) |
| `robot.head` | notification `{neck_pitch, head_pitch, head_yaw, head_roll}`, in joint space | not sent to Huebot |

### UNVERIFIED (Huebot's side), and what we do

| Thing | The maker's word | What Roboglot does |
|---|---|---|
| `Huebot's shim answers the calls Roboglot makes as robotd does` | the maker's email of 2026-10-15: the shim will answer the JSON-RPC Roboglot speaks to robotd, and it names `hello`, `robot.move`, `robot.stop`, `robot.head`, `robot.state` and `robot.health` | speaks robotd's protocol to it, and asks for four calls it does not name, `robot.subscribe`, `robot.do`, `robot.sound` and `robot.enable` ([above](#what-huebots-shim-must-answer)) |
| `robot.look, which Huebot's shim does not answer yet` | the same email: `robot.look` is not on Huebot's side yet, and the head turns with four servos | refuses a look itself, before anything is written, offers no `gaze` and no `watch`, and waits for no glance to fade before `go_to` and `search_scan` steer |
| `robot.state.joints in the Microduck's order, head_yaw at index 7, positive to the left` | the maker's page names fifteen servos and neither their names nor their order | asks the shim for robotd's order, and reads index 7 as `extras.head_yaw_deg`, which nothing steers on |
| `Huebot stops when robot.move notifications stop arriving` | assumed: a shim that answers robotd's calls need not stop as robotd does | relies on it whenever the link goes, and claims it in the manifest only once a Huebot has passed step 3 of the checklist, which tests it on a stand before anything walks on the floor |
| `the skills Huebot's robot.do answers to are the ones its robot.subscribe lists` | Huebot runs behaviour code of its own, and which skills the shim lists is the maker's to say | offers `sit`, `stand` and `kick` only for the skills the shim lists, and refuses any other `robot.do` without writing it. `grab` is offered nowhere until the maker says what `ground_pick` does on Huebot |
| `Huebot's own behaviour code is off while Roboglot drives it through the shim` | the email of 2026-10-15: Huebot runs behaviour code of its own, needs, an LED face, coming to your hand. What it does while the shim is driven is not said | assumes it is off, asks the shim for a `policy` other than `walk` or `stand` while anything else drives the legs and for a `robot.stop` that stops it, and has the checklist switch it off before step 1 ([two questions for the maker](#huebots-own-behaviours)) |
| `stand_up asks Huebot's shim to drive (robot.enable), which nobody has said gets a fallen Huebot up` | Huebot stands and steps, and the walk's balance is still being tuned. Getting up from a fall is not published | sends `robot.enable {on: true}` only to a robot that is down and nobody holds, waits up to 10 s for it to read standing, and every state lists this in `extras.assumptions`, which the pilot is told not to take for the robot's own work |

## What this robot is, as numbers

Its datasheet, which the pilot is shown and told to judge a task against before anything moves
([reference/manifest-spec.md](../../reference/manifest-spec.md)):

| | |
|---|---|
| Height | 0.25 m (official: ce-net.com/huebot, read 2026-10-20) |
| Actuated joints | 15 (official: ce-net.com/huebot, read 2026-10-20; Feetech HD-1910 bus servos on one serial bus) |
| Head | turned by four of those servos, its maker wrote on 2026-10-15, none of which Roboglot drives |
| Not published | mass, endurance, the power source, the terrain it is rated for |

And what it cannot do whatever the task says, in the words the pilot is shown:

- carry or push anything: its maker's page lists no arms
- climb or descend a step

The pilot is also told:

- that the speed caps are Roboglot's own clamp and not a measured maximum
- that its maker said on 2026-10-15 that it stands and steps and that the walk's balance is still
  being tuned
- that its head turns on four servos, none of which Roboglot turns
- that it has a speaker, and that `quack` and `say` send `robot.sound`, which its maker has not
  named among the shim's calls
- that it has a 13 by 8 LED face, which Roboglot does not drive, and an 8 by 8 time-of-flight
  sensor, which is not read.

A figure nobody published is listed as not published, and the pilot is told to answer `uncertain`
and name it, rather than guess, where a task turns on it. A `.glot` file can correct any of it for
the build in front of you ([reference/glot-spec.md](../../reference/glot-spec.md)).

The maker's page also lists an Arduino UNO Q with a Huebot hat board, an IMX219 camera behind an
M12 lens, a VL53L8CX time-of-flight sensor, an electret microphone, and a kit at $449, every order
of which it says ships before Christmas. It lists the battery as coming.
