# Architecture

Roboglot is the communication layer between people and the robots they own, and between those
robots. Each robot joins through an adapter, each gets an LLM for a pilot, and a team of them
works one task together. This page is the map, the ADRs in [`adr/`](../adr/) are the reasons.

## One run in plain words

You give a robot a task, and an LLM, the pilot, works on it one call at a time:

1. **Connect.** The robot's adapter answers with a manifest, which says what the body can do.
   Each thing it can do is a *verb*.
2. **Observe.** Roboglot reads the robot's state and its cameras, and a detector says where
   things are.
3. **Think.** The LLM reads that and picks exactly one verb, or declares that it succeeded or
   failed.
4. **Enforce.** The executor, which does not trust the LLM, checks the call against the rules.
5. **Act.** The verb runs. One such as `go_to` steers on the camera by itself, with no LLM
   call.
6. **Record.** Every step goes into the transcript, and the next turn begins.

```mermaid
sequenceDiagram
    participant L as LLM
    participant A as agent loop
    participant E as executor
    participant V as verb
    participant T as adapter
    participant P as perception
    A->>T: get_state / get_frames
    T-->>P: frame
    P-->>A: detections ("ball at bearing 12° left, ~0.8 m")
    A->>L: observation (text + one image per camera) + tool list
    L-->>A: exactly one tool call (e.g. go_to)
    A->>E: run_verb("go_to", params)
    E->>E: allowlist · verdict · confirm · budget · abort_when · preconditions · dry-run
    E->>V: execute(ctx, params) with timeout
    loop 10 Hz steering
        V->>T: get_frame → detect → send_intent(move)
    end
    V-->>E: VerbResult(ok, summary, data)
    E-->>A: result (→ transcript)
    A->>L: next observation
```

[A turn, concretely](#a-turn-concretely) has the same steps in full. A pilot team is that same
sequence once per robot, all of them at once on wall-clock time. The only thing the members
share is the bus: `tell` puts a TALK message on it, and the addressee reads it in its next
observation ([guides/team.md](../guides/team.md)).

## Three loops

| Loop | Rate | Where | Owner |
|---|---|---|---|
| Reflexes | the body's own (50 Hz on both ducks) | below Roboglot: `robotd` on a Microduck, Huebot's own software behind the shim its maker is writing for it, MOSS's firmware and dimOS stack on a MOSS rover, Roboglot's own bridge daemon on an Open Duck, the position controller on an arm, the driver on a base | the robot's own controllers. On both ducks they are RL policies (ONNX) for balance and gait, and for stand-up on the Microduck alone (a fallen Open Duck Mini needs a human). On the arm it is each servo's own position controller. Roboglot writes none of this control code, and hosts the loop on [two bodies](#the-two-bodies-whose-reflex-loop-roboglot-hosts). |
| Steering | 10 Hz, and a learned policy's own rate on the arm | Roboglot process | perception + composite verbs. `go_to` (alias `walk_to`) closes the approach loop on detections. On the LeRobot arm, a segment of its [learned policy](#a-learned-policy-on-the-arm) is a loop here too, at 1 to 60 Hz. |
| Deliberation | ~0.2–1 Hz | LLM | reads frame summary + state + last result, picks one **verb**, judges success. |

Every design choice defends this separation ([ADR-0003](../adr/0003-three-loops.md)):

* The LLM's only output is one tool call per turn.
* A composite, a verb with a loop or other verbs inside, never calls the LLM.
* Verbs send *intents* and never joint targets.
* The adapter owns time, so the steering loop runs at a mock's own speed on a mock and in real
  time on hardware without changing verb code.

### The two bodies whose reflex loop Roboglot hosts

Neither has a network API to talk to.

* **The Open Duck Mini.** Roboglot supplies only the seven numbers a gamepad would
  ([ADR-0024](../adr/0024-open-duck-mini.md)).
* **The ToddlerBot.** Roboglot owns the fifty hertz loop outright. That robot's `step()` is a
  no-op, and a humanoid frozen mid-stride while an LLM thinks is a humanoid on the floor
  ([ADR-0028](../adr/0028-toddlerbot.md)). Even there Roboglot writes no gait: the walk
  checkpoint is the robot's own.

### A person driving

A person driving with `roboglot drive` is a loop above deliberation, at a person's pace
([ADR-0065](../adr/0065-a-person-drives-one-robot-a-command-at-a-time.md)):

* A line that names a call goes to the executor with no LLM call at all.
* A line a decision LLM can place costs one closed question.
* Only a goal reaches the pilot, which flies it as a whole deliberation loop of its own on the
  body the session holds.

### A learned policy on the arm

A learned policy on the arm is the other way round: its loop is Roboglot's and its inference is
not.

* **The loop.** `pick` and `manipulate` hand the arm to a LeRobot policy for one segment.
  Roboglot paces it on the arm's clock at the policy's own rate, caps it at the verbs' speed
  and judges it tick by tick before each goal is sent.
* **The inference.** The policy itself runs in `roboglot policy serve`, a process the user
  starts, on the laptop or on a rented GPU, because a checkpoint's processors are code and no
  Roboglot command loads one beside the serial bus. The arm's process reaches the server over
  HTTP with a client that needs no torch.
* **The pilot.** The LLM plans, one subtask per `manipulate`, and judges each from a fresh
  look.

See [guides/policies.md](../guides/policies.md) and
[ADR-0048](../adr/0048-policies-are-the-arms-executor.md).

### What runs where

None of this needs to run on the robot's own computer. Roboglot itself, the deciding half,
stays on the laptop in every command but one.

**On some robots, a bridge.** The only Roboglot code that *has to* run on a robot lives in
`bridge/` (see [Modules](#modules)): the Open Duck Mini's pair of daemons, a bridge and a
camera server, a host wrapper for the AlohaMini, a daemon for the ToddlerBot, and a bridge
beside MOSS's own cockpit. None of those carries LLM or perception code of its own.

**On a Jetson, a host daemon.** When a robot's own computer is an NVIDIA Jetson, or one sits on
the bench beside a robot, `--host` reaches it over the network. The LLM server on its GPU is
your own install. Frames from a camera on it, detections computed on its GPU and the board's
own health come from the one other daemon in `bridge/`, `bridge/jetson/`, which moves nothing
and is no robot's side. Nothing on the board becomes the robot's control loop
([guides/jetson.md](../guides/jetson.md),
[ADR-0046](../adr/0046-the-jetson-is-reached-not-run-on.md)).

**The one exception is Robot Passport.** `roboglot onboard` runs on a robot's own computer, an
NVIDIA Jetson first, because a robot's identity belongs to its body
([passport/roboglot.md](../passport/roboglot.md),
[ADR-0073](../adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md)). It keeps
the robot's passport and keys, listens for robots that come close, and runs the robot's brain
when they talk, one run at a time. It drives the robot's body from there when its file names an
adapter.

### The robot side is an adapter

Since 0.4 the robot side is an **adapter** that declares a **manifest**: what body it has,
which intents and sensors, which verbs. The registry, the tool list, the allowlist universe and
the system prompt are all built from that manifest at connect time. A verb that is not in it
does not exist. The Microduck was the first adapter and is still the one the starter tasks mean
([ADR-0017](../adr/0017-robot-adapters-and-manifest.md),
[design/multi-robot.md](../design/multi-robot.md)).

Each of the ten adapters is also a distribution of its own, built from this repository as a uv
workspace member and installed by the extra that names it: `roboglot[microduck]`,
`roboglot[lerobot]`, `roboglot[rosbridge]`, `roboglot[open_duck]`, `roboglot[xlerobot]`,
`roboglot[alohamini]`, `roboglot[toddlerbot]`, `roboglot[huebot]`, `roboglot[moss]`,
`roboglot[rosarm]`, and `roboglot[robots]` for all ten. `uv pip install roboglot` installs the
core and no robot at all.

* **How an adapter is found.** An installed one announces itself through the
  `roboglot.adapters` entry point group. That is the only way an adapter nobody here wrote can
  be found, so a third party can publish one without a pull request to this repository.
* **How the core knows the ten.** It keeps a catalogue of them
  (`roboglot/adapters/catalogue.py`), so `roboglot list-adapters` and `roboglot doctor` print
  the whole table on a machine with none installed, each row marked not installed.

> [!IMPORTANT]
> With nothing installed, every command that needs a body refuses and names what to install.
> With exactly one adapter installed, a command that names no robot uses that adapter's first
> backend, which is its `mock`, because a machine with one robot has no ambiguity to resolve.
> With several installed, a command that names no robot, from a task file whose `robots:`
> names none either, refuses and lists what is installed.

## Four layers

The adapter in that sequence is four layers
([ADR-0075](../adr/0075-an-adapter-is-a-family-a-body-file-and-a-binding.md)). An intent passes
down through them on its way to the robot, and state and frames come back up.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <img src="../assets/architecture-light.svg" alt="Four stacked layers. Body: data, one per robot, the only layer the LLM reads. Behaviour family: arm, biped on a runtime, wheeled base, humanoid, own loop. Binding: import the SDK, speak its wire, or a bridge Roboglot ships. Transport: bytes only. An intent goes down through them, and state and frames come back up." width="880">
  </picture>
</p>

The picture is drawn from the catalogue by `docs/assets/architecture.py`, which puts each robot
in the boxes its row names. `tests/test_docs.py` fails if a committed file is not what the
script draws or a robot is missing from a box.

**The body** is data, one per robot:

* the manifest ([ADR-0017](../adr/0017-robot-adapters-and-manifest.md)),
* the datasheet, with a source for every figure and what the body `cannot` do
  ([ADR-0032](../adr/0032-datasheets-and-the-verdict.md)),
* the verbs it offers and the ones it withholds,
* its limits, its `safety_authority` and its rest pose.

Of the four layers it is the only one the prompt is built from, beside the task file, what the
robot remembers and the team, so it is everything the LLM knows about the robot. A
[described body](../adapters/status.md#described-bodies) is this layer and nothing under it:
one YAML of its maker's figures, which no code drives
([ADR-0077](../adr/0077-a-body-roboglot-only-describes-is-one-yaml-in-the-core.md)).

**A behaviour family** is what bodies of a kind do alike. The catalogue's `family` field names
one for every row, its own kind first. A second follows where a body carries something another
family drives, as a cart carries arms.

Code moves into a family once two bodies need it, and not before, so a family with one body
keeps its code in that body's package. The first to move is the biped on `robotd`'s protocol.
The Microduck and Huebot share one set of verbs and one transport in `roboglot_microduck`, and
each is a `Body` record of what is different.

| Family | What its bodies do alike | Bodies |
|---|---|---|
| Arm | joint goals inside the travel and paced moves, and on a servo arm a rest pose, a fold before it lets go and a hand-off | `lerobot`, and `rosarm`, whose industrial arms hold where they stop, so nothing parks them. It shares no code with the servo arm beyond two helpers in the core. `xlerobot` and `alohamini` carry servo arms, which their own hosts drive, so they share none of this code |
| Biped on a runtime | a twist re-sent while it walks, skills, a posture, a deadman | `microduck`, `open_duck`, `huebot` |
| Wheeled base | a twist, a stop that zeroes it, places and a map where the base reports odometry | `rosbridge`, `xlerobot`, `alohamini`, `moss` |
| Humanoid with its own loop | a loop Roboglot ships, a slew to a safe pose, keyframes, clamps | `toddlerbot` |

**A binding** is how an intent reaches the robot. There are three routes, which the catalogue's
`route` field names and
[adapters/writing-an-adapter.md](../adapters/writing-an-adapter.md#backends-mock-first-then-whichever-route-the-robot-leaves-you)
compares:

* **`sdk`** imports what upstream ships, inside `connect()`.
* **`wire`** speaks a protocol read from upstream's source, with framing of Roboglot's own.
* **`bridge`** runs a daemon Roboglot ships on the robot's own computer, from
  [`bridge/`](../../bridge/).

Whatever a binding reads from upstream is named in its package's `upstream_api.py`, pinned to a
commit ([ADR-0022](../adr/0022-per-adapter-upstream-refs.md)).

**The transport** moves bytes and knows nothing about the body: USB serial, a Unix socket, TCP,
HTTP or a WebSocket. That is the word as these four layers use it. The modules under
`roboglot/transport/` are older than them and hold a binding and its transport together. That
is why the sequence above has the transport send a twist.

What each real backend's address looks like is its `Connect` block in the catalogue, which
[guides/web-ui.md](../guides/web-ui.md) renders.

## Modules

For people who read the code. The larger parts are opened up
[below the table](#inside-the-larger-parts).

| Path | Why it exists |
|---|---|
| `roboglot/cli.py` | The front door: `run · drive · validate · doctor · serve-mcp · ui · policy · list-verbs · list-adapters · list-models · log · map · places · memory · robot · team · onboard · passport · discover · announce` ([flags](#roboglotclipy)). |
| `roboglot/glotfile/` | The `.glot` contract (v0 to v4): strict pydantic frontmatter, parser, generated `schema.json`, `validate.py` (a task against one or more manifests), and `narrow.py`, which rebuilds `manipulate` from a task's `policy:` section wherever the verbs a run offers become final. |
| `roboglot/adapters/` | The robot-shaped part of the core, which contains no robot: the manifest, the adapter protocol and the factory behind `--robot` ([files](#roboglotadapters)). |
| `roboglot/adapters/host_camera.py` | A board's camera [joined to any body](#roboglotadaptershost_camerapy). A stale or failed snapshot costs the picture, never the run. |
| `adapters/` | One distribution per robot, [ten of them](#adapters), each a member of the uv workspace and imported as `roboglot_<name>`. Each declares its own `roboglot.adapters` entry point and depends on the core, never the other way round. Every SDK-touching package owns an `upstream_api.py` and a containment test. |
| `adapters/microduck/` | The duck's own package, `roboglot_microduck`, holding what only a Microduck has. `transports/` holds `jsonrpc` over `robotd`'s unix socket (experimental), the client for `mapd`, the duck's onboard map (UNVERIFIED), and the factory that picks a backend, the core's `mock` or `jsonrpc`. `upstream_api.py` is the only file allowed to spell a Microduck upstream method, `mapd_upstream_api.py` the only one allowed to spell a `mapd` name, and `rl_upstream_api.py` the only one allowed to spell a `microduck_rl` name. `webrtc.py` is the camera peer behind `roboglot[microduck-camera]`. |
| `adapters/lerobot/` | The arm's own package, `roboglot_lerobot`: its driver, mock, verbs and learned policy ([files](#adapterslerobot)). |
| `roboglot/upstream.py` | `UpstreamRef`: one upstream name and whether it is VERIFIED or UNVERIFIED, with its source. Every adapter's `upstream_api.py` is a list of these, so the type belongs to no robot. It lived in the Microduck's own file until the packages split, which made an arm import a duck to cite LeRobot ([adapters/status.md](../adapters/status.md), [ADR-0022](../adr/0022-per-adapter-upstream-refs.md)). |
| `roboglot/verbs/` | The verbs. `core.py`: those any robot can carry and what each requires. `aliases.py`: the one alias table. `registry.py`: built from a manifest at connect time. `learned.py`: the v2 interface. [`watch.py`](#watchpy): the engine of a head reflex. |
| `roboglot/safety.py` | The layer that does not trust the LLM: `Executor`, `Budget`, `Heartbeat`, `KillSwitch`. Preconditions arrive from the adapter; the executor spells none. |
| `roboglot/verdict.py` | Whether this body can do this task at all: the words a pilot says it in, which verbs wait for the answer, and the matcher that says which other body could. Read by the prompt, the executor, the loop and the MCP server, so a refusal is worded the same in each ([ADR-0032](../adr/0032-datasheets-and-the-verdict.md)). |
| `roboglot/transport/` | The backend layer every body is built on: the `RobotTransport` protocol (frames in, state in, intents out, plus a heartbeat, a stop and time) and the `mock`, a scripted transport with grey frames. The mock stayed in the core when the duck's transports left, because it was never the duck's: the Microduck and Huebot run on it as it is, and the Open Duck's mock builds on it. What the other mocks with a camera draw, a floor, a sky and an orange ball in the colours the colour detector is tuned to, comes from `roboglot/perception/palette.py`. |
| `roboglot/perception/` | Pictures into detections: `Detection` + `Detector`, the HSV colour-blob default and the lazy YOLO extra. In `__init__.py`, `--detector` and the rule for when it is absent: the board's detector on a real body whose `--host` daemon can detect, the colour detector on this machine otherwise, a mock included. |
| `roboglot/perception/host.py` | `HostDetector`, named `yolo@host`: the primary frame sent to the board's daemon as one JPEG, and the boxes that come back ([rules](#roboglotperceptionhostpy)). |
| `roboglot/agent/` | The loop, the prompts, the transcript, and one provider per vendor behind `LLMProvider` ([files](#roboglotagent)). |
| `roboglot/agent/providers/pricing.py` | Tokens into dollars: the rate a run is costed at and the arithmetic that turns a `Usage` into a figure, by [these rules](#which-rate-a-run-is-costed-at). Standard library and the catalogue only, because it sits beside the module every `--help` and every press of TAB already imports. |
| `roboglot/agent/decision/` | The optional discrete stepper, `roboglot run --decision-llm` ([files](#roboglotagentdecision), [guides/decision-llms/README.md](../guides/decision-llms/README.md), [ADR-0040](../adr/0040-a-discrete-stepper-in-front-of-the-pilot-llm.md)). |
| `roboglot/log.py` | The run narrating itself: `LogEvent`, the `EventLog` that fans out to the transcript and to any number of views, the transport wrapper that turns every intent into an event, and the renderer both surfaces share ([ADR-0029](../adr/0029-tracing.md)). |
| `roboglot/memory.py` | What a robot keeps between runs: one JSONL file per `adapter:backend`, or per registered robot name, with the notes the pilot saved (`remember`) and an episode per run; rendered into the prompt next time ([guides/memory.md](../guides/memory.md), ADR-0025, ADR-0034). |
| `roboglot/registry.py` | The robots you have named and the teams you made of them: `robots.json` and `teams.json` under `~/.roboglot`, strict reads, atomic writes, and `--robot NAME` resolution ([guides/registry.md](../guides/registry.md), ADR-0034). |
| `roboglot/mcp_server.py` | A robot, or a team (`--robots`, or a stored team with `--team NAME`), as MCP tools: nine `robot_*` tools through one executor per robot. |
| `roboglot/answers.py` | One way to wait for a person's answer, [which a stop can take back](#roboglotanswerspy) ([ADR-0072](../adr/0072-a-drive-sessions-goals-fly-as-a-run-does-and-ask-the-person-driving.md)). |
| `roboglot/front.py` | The front end for a program rather than a person at a terminal: the hidden `--front jsonl` on `run` and `drive`, which is how the page `roboglot ui` drives them ([protocol](#roboglotfrontpy), [ADR-0069](../adr/0069-a-page-drives-roboglots-own-commands-over-json-lines.md)). |
| `roboglot/webui/` | `roboglot ui`, the page in a browser. Nothing in it runs a robot ([files](#roboglotwebui), [guides/web-ui.md](../guides/web-ui.md), [ADR-0070](../adr/0070-the-page-is-reachable-by-its-own-user-alone.md)). |
| `roboglot/drive/` | `roboglot drive`: one robot held in `mcp_server`'s `RobotSession` and driven a line at a time ([files](#roboglotdrive), [guides/drive.md](../guides/drive.md), [ADR-0065](../adr/0065-a-person-drives-one-robot-a-command-at-a-time.md)). |
| `roboglot/host.py` | The laptop half of the Jetson daemon's protocol, standard library and Pillow only, so `doctor` and the CLI import it cheaply ([rules](#roboglothostpy), [guides/jetson.md](../guides/jetson.md)). |
| `bridge/toddlerbot/` | Roboglot's own ToddlerBot daemon: the fifty hertz loop upstream has no daemon for, plus the ten things it does not do at all, listed in the daemon's own docstring and in `bridge/toddlerbot/README.md`. It owns the control loop rather than feeding one, which is true of no other body Roboglot drives. Standard library plus numpy, never imported by Roboglot ([ADR-0028](../adr/0028-toddlerbot.md)). |
| `bridge/alohamini/` | Roboglot's own AlohaMini host: upstream's host loop with the arm torque its own `configure()` disables and never re-enables, plus three fields in every observation so Roboglot can tell this host from a stock one. Never imports Roboglot ([ADR-0027](../adr/0027-alohamini.md)). |
| `bridge/moss/` | Roboglot's bridge for a MOSS rover, beside MOSS's own cockpit, for what the cockpit has no command for: a twist with a deadman, a timed frame, the arm's cycle, the litter mission's stop and the base stack's own navigation. It runs with MOSS's own interpreter and never imports Roboglot ([adapters/moss/README.md](../adapters/moss/README.md)). |
| `bridge/open_duck/` | Two daemons for an Open Duck Mini v2's Raspberry Pi: the bridge, which is upstream's own walk loop with the gamepad it reads replaced by a socket, and the camera server, which serves one JPEG over HTTP. **The first robot side Roboglot shipped**, and one of the four in this table, [none of which has run on its robot](#what-has-run-on-hardware). Standard library plus numpy, never imported by Roboglot ([ADR-0024](../adr/0024-open-duck-mini.md)). |
| `bridge/jetson/` | Roboglot's host daemon for an NVIDIA Jetson, the far end of `--host` and the one daemon here that is not a robot side. It has no control path. Nothing in it has been run on a Jetson by this project ([calls](#bridgejetson), [guides/jetson.md](../guides/jetson.md), [ADR-0046](../adr/0046-the-jetson-is-reached-not-run-on.md)). |
| `roboglot/lan/` | LAN discovery over zeroconf (`_roboglot._tcp.local.`): a pure TXT wire format, `announce`, `discover`; behind `roboglot[lan]` ([guides/lan.md](../guides/lan.md)). |
| `roboglot/passport/` | Robot Passport, the protocol for a robot meeting one it does not know ([files](#roboglotpassport), [passport/](../passport/README.md), [ADR-0057](../adr/0057-a-robot-can-introduce-itself-to-one-it-does-not-know.md), [ADR-0073](../adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md)). It imports nothing else from Roboglot, held to that by `tests/test_passport_isolation.py`, because the protocol is written to leave Roboglot whole. |
| `roboglot/adapters/passport.py` | A manifest turned into a passport's members, which `roboglot onboard` builds a robot's passport through: the manifest's model, body, datasheet figures with their confidence and source, verbs, `cannot` lines and deadman. |
| `roboglot/lan/passports.py` | Robot Passport's DNS-SD half: `_robot-passport._tcp` announced at version 2 through the same plumbing `announce.py` and `discover.py` use, and `PassportBrowser`, which keeps browsing it so a robot heard by radio is found on the network by the beacon id its record carries. |
| `roboglot/onboard/` | `roboglot onboard`, Robot Passport on the robot's own computer ([files](#roboglotonboard), [passport/roboglot.md](../passport/roboglot.md)). |
| `roboglot/boards/` | The computer a robot carries, as `roboglot onboard` sees it: the `Board` protocol, found through the `roboglot.boards` entry point group the way adapters are found through `roboglot.adapters` ([files](#roboglotboards)). |
| `roboglot/radio/` | Bluetooth LE for `roboglot onboard` ([files](#roboglotradio)). |
| `roboglot/passport_courtesy.py` | The courtesy handler: what a robot met may have one of Roboglot's robots do, decided by fixed code and never by the pilot. A `pause` or an `identify`, by the asker's tier, out of one budget every peer shares, run through the executor with the source `peer` from the thread the ask arrived on ([passport/talk.md](../passport/talk.md#what-roboglot-does-with-an-ask)). |
| `roboglot/passport_talk.py` | Talk for the robot `roboglot onboard` runs on: its sessions, the tier of each robot met, every reply sent back the way the hello came, over HTTP or a Bluetooth link, and the `Robots nearby` lines a brain is shown. Those lines show a stranger under a name made from its key and never with its words, and are held to a budget of characters a turn. |
| `roboglot/passport_trust.py` | The tier a reading is placed in: a stranger, known, or the same owner, from the pins in `robot.yaml` and this robot's own owner key, never from what the passport says of itself ([passport/trust.md](../passport/trust.md#the-four-tiers)). |
| `roboglot/team/` | Many robots on one task, as a team of pilots: the in-process `Bus` and the typed messages, `talk.py` (the `tell` tool's end of the bus and the `Your team` prompt section), `pilots.py` (one `AgentLoop` per body on wall clock, no referee, each member declaring for itself) and `transcript.py`, the team's own record beside each member's ([guides/team.md](../guides/team.md), ADR-0034). |
| `roboglot/team/mqtt_bus.py` | The team `Bus` protocol over an MQTT broker, library only; the in-process bus stays the default. |
| `roboglot/doctor.py` | What can run here and what we are assuming about the robot. With `--host`, also what a board reports about itself over the network: the daemon, its camera and detector, the board's L4T, JetPack, memory, swap, GPU and power mode, the local LLM presets probed at the host and where Ollama put each loaded LLM. It never reads this machine's board files. |

Everything in `bridge/` ships in the sdist and never in the wheel.

### What has run on hardware

`bridge/open_duck/` has still never run on a duck, and none of the other three robot sides has
run on the robot it was written for. One body in this table has been on hardware, and it is the
one that needs no daemon: a LeRobot SO-101 arm, first driven on 2026-09-15
([adapters/lerobot/first-run.md](../adapters/lerobot/first-run.md)).

### Inside the larger parts

#### `roboglot/cli.py`

* **Which robot.** `--robot <adapter>:<backend>` or a registered name everywhere, with
  `--address`, `--camera-url` and `--token` for a real robot. `--camera-url` repeats for a body
  that reads several cameras, today only the LeRobot arm.
* **Which board.** On `run`, `serve-mcp`, `doctor`, `robot add` and `robot edit`, `--host` with
  `--host-token` names a board the command uses and does not run on.
* **What reads the frames.** `--detector`, on `run` and `serve-mcp`.
* **The arm's policy server.** `policy serve` is the server and `policy check` a look at one,
  imported from the adapter only when one of them runs (`roboglot_lerobot/policy/server.py`,
  which loads a LeRobot checkpoint through `policy/pipeline.py`).

#### `roboglot/adapters/`

* **`RobotManifest`** (data: what a robot is and can do) and the `RobotAdapter` protocol.
* **`catalogue.py`:** the ten bodies Roboglot publishes, as strings, importing none of them.
  Each has a `Connect` block per real backend, which the page `roboglot ui` shows and a test
  holds to the transport's own constants. It says what `--address` is, the default its
  transport uses, the variable its token is read from, its camera, what runs on the robot and
  what to do first.
* **`policies.py`:** the policy types the arm's policy server serves and the ones it refuses,
  with why, as strings. A test holds them to the types the server reads, so
  `roboglot policy list` and `docs/models/vlas.md` print them with no LeRobot installed.
* **`factory.py`** finds an installed adapter through its entry point, imports it lazily, and
  refuses one that is not installed, naming the extra to type.

#### `roboglot/adapters/host_camera.py`

* **The wrapper.** When the `--host` daemon has a camera, `make_adapter` wraps the built
  adapter and delegates everything it does not add, the way `LoggedTransport` wraps a
  transport.
* **The picture.** The board's frame is the primary only for a body with no camera of its own,
  and an extra view named `host` otherwise, because bearings are calibrated for the body's own
  lens.
* **The manifest.** `with_host_camera` adds `camera`, and the core verbs a camera allows on
  that body, so `run` and `serve-mcp` judge a task file against the body the run will have.

#### `adapters/`

| Package | The body | Backends | How Roboglot reaches it |
|---|---|---|---|
| `microduck/` | a Microduck | `mock`, `jsonrpc` | its row above |
| `lerobot/` | a desktop arm | `mock`, `real` | [its files](#adapterslerobot) ([adapters/lerobot/README.md](../adapters/lerobot/README.md)) |
| `rosbridge/` | any wheeled base | `mock`, `ws` | over rosbridge ([adapters/rosbridge/README.md](../adapters/rosbridge/README.md)) |
| `open_duck/` | an Open Duck Mini v2 | `mock`, `bridge` | through `bridge/open_duck/`, the first robot side Roboglot shipped, because its runtime has no network control API ([adapters/open_duck/README.md](../adapters/open_duck/README.md)) |
| `xlerobot/` | a dual-arm mobile manipulator, the first body with both a base and arms | `mock`, `zmq` | by speaking its ZeroMQ host protocol rather than importing it, because upstream publishes no package to an index ([adapters/xlerobot/README.md](../adapters/xlerobot/README.md)) |
| `alohamini/` | two arms on a lift on a wheeled base | `mock`, `zmq` | also by speaking its ZeroMQ host protocol ([adapters/alohamini/README.md](../adapters/alohamini/README.md)) |
| `toddlerbot/` | a small humanoid | `mock`, `bridge` | through `bridge/toddlerbot/`, the third robot side Roboglot ships, because upstream has no network API at all ([adapters/toddlerbot/README.md](../adapters/toddlerbot/README.md)) |
| `huebot/` | a small biped | `mock`, `jsonrpc` | its own API is closed, so by the Microduck's protocol, to a shim its maker is writing for it. It uses the Microduck's own verbs and transport, with what differs in one record, `roboglot_huebot/body.py` ([adapters/huebot/README.md](../adapters/huebot/README.md)) |
| `moss/` | a small tracked rover that picks up litter | `mock`, `cockpit` | through its own cockpit over HTTP, and through `bridge/moss/` for what the cockpit has no command for: the twist, the timed frames, the arm cycle and the litter mission's stop ([adapters/moss/README.md](../adapters/moss/README.md)) |
| `rosarm/` | an industrial arm on ROS 2: a UR5e, a KUKA LBR iisy or iiwa or a Yaskawa MotoMini | `mock`, `ws` | through its ROS 2 driver, a family over rosbridge's binding. Its `ws` refuses to start until somebody names a date for its first hardware run ([adapters/rosarm/README.md](../adapters/rosarm/README.md)) |

#### `adapters/lerobot/`

* **`real.py`** drives an SO-101 through LeRobot.
* **`mock.py`:** that same backend over an arm in memory (`fake_follower.py`), with a clock
  that moves only when something sleeps on it and a scripted policy.
* **`follower.py`:** the follower's surface both of them drive, in LeRobot's own names.
* **`verbs.py`** holds the arm's verbs and the rest pose's arithmetic.
* **`upstream_api.py`:** the only file allowed to spell a LeRobot name.

In `policy/`, the arm's [learned policy](#a-learned-policy-on-the-arm), nothing but
`pipeline.py` imports torch or LeRobot, and that only in the server's process.

* **`loop.py`:** the loop a segment runs in: its pace, its chunk queue, its guards and its
  speed cap.
* **`runner.py`:** the one interface a policy is asked through.
* **`client.py`:** the server's client, `RemoteRunner`.
* **`fit.py`:** the connect's check that a policy fits this arm.
* **`protocol.py`:** the five calls both ends speak.
* **`server.py`:** `roboglot policy serve` and `check`.
* **`pipeline.py`:** the LeRobot checkpoint it loads, read before it is built.
* **`scripted.py`:** the scripted policies that need no torch.
* **`endpoint.py`:** that same server on a Hugging Face Inference Endpoint, which
  `roboglot policy endpoint` starts and `--policy-url hf:NAME` reaches.
  `policy/endpoint_upstream_api.py` is every name of Hugging Face's it relies on
  ([ADR-0061](../adr/0061-a-hugging-face-endpoint-is-a-rented-gpu-roboglot-starts.md)).
* **`policy/upstream_api.py`:** every LeRobot policy name either end relies on, read at the
  v0.7.0 tag.

#### `watch.py`

`watch` keeps a described thing in view. It asks a decision LLM where it is in each frame, and
turns the head by a law of its own. It is not a core verb: a body gives it to itself with its
own head's numbers, the Microduck alone so far
([ADR-0054](../adr/0054-a-reflex-may-look-through-a-decision-llm.md)).

#### `roboglot/perception/host.py`

* **The boxes** become detections in `detections_from_boxes`, the function the in-process YOLO
  detector uses too, so the same boxes are the same detections on either machine.
* **A failed call** is a frame with no detections and a reason, never a switch to another
  detector mid-run. The loop writes one `note` per outage. `go_to` and `search_scan` stop the
  body on such a frame and fail with the reason (`verbs.core.detector_failed`).
* **Every call** runs in a worker thread, so `go_to` keeps re-sending its twist while the board
  answers, for 0.3 s, and then zeroes it.
* **A late answer** says nothing about the next frame, such as a look left over from a
  cancelled verb, because each frame's outcome comes back with its detections, and only the
  call that waited for the frame takes it as the detector's last known state.
* **A long reply** is read for its 300 most confident boxes at most (`host.MAX_BOXES`), and the
  camera line says how many it left out.

#### `roboglot/agent/`

* **`images.py`:** what `--image` goes through. It opens whatever a person passed, shrinks
  anything over 1568 px on a side or 1.5 MB, re-encodes it to PNG, and hands back a name the
  pilot LLM can refer to. So a provider only ever meets PNG bytes and a caption.
* **`providers/catalogue.py`:** the single source of truth for LLM names: every id `--llm`
  accepts after the colon, its label, its status and whether the vendor documents image input.
  It imports only the standard library, so the CLI can read it without paying for an SDK.
* **`providers/factory.py`** turns one `--llm VENDOR[:LLM]` into a provider. It splits it at
  the first colon, infers the vendor from a bare catalogue id, and refuses an unlisted cloud id
  before it reads a key. It reads no environment itself: `resolve_llm` settles the flag, then
  the robot's stored `llm`, then `ROBOGLOT_LLM`, then `fake`, and hands the factory an answer
  that already knows which of the four named it.
* **`providers/openrouter.py`:** the exception. On OpenRouter the catalogue holds only the ids
  Roboglot carries, and the factory refuses only a spelling Roboglot will not take even where
  OpenRouter lists it. This module checks the rest against OpenRouter's public LLM list when a
  run starts, before the first paid call
  ([ADR-0050](../adr/0050-a-router-is-a-vendor-whose-list-is-read-on-the-day.md)).
* **`providers/openai_headers.py`** holds the rule every pilot built on OpenAI's SDK is built
  with, whatever that SDK finds in the environment. `OPENAI_CUSTOM_HEADERS`, `OPENAI_ORG_ID`
  and `OPENAI_PROJECT_ID` go as the SDK sends them to OpenAI's own API and to the address
  `OPENAI_BASE_URL` gives `--llm openai`. Everywhere else none of the three goes, nor any
  authorization but the vendor's key ([SECURITY.md](../../SECURITY.md)).
* **`providers/vla.py`:** the pilot `--controller vla` flies instead of any of them, a script.
  It answers `uncertain`, tells the arm's policy each instruction with one `manipulate` apiece,
  and declares from what a person said about the arm (`RunConfig.judge`, which the loop asks
  and records as a `judge` prompt). So its run succeeds only on a person's yes.

#### `roboglot/agent/decision/`

Ten modules beside `__init__.py`. None imports `typesafe_sdk`, `openai` or `laya` at module
scope: the loop imports this package on every run and must not pay for a backend that is not in
the run.

* **`catalogue.py`:** every decision LLM Roboglot can name, as data, importing none of them.
  Every row has a page under `docs/guides/decision-llms/`, linked from [the hub's
  table](../guides/decision-llms/README.md#the-ones-roboglot-names).
* **`base.py`:** the one-method `DecisionLLM` protocol every backend answers, the
  `SeeingDecisionLLM` that may also be handed a camera frame, and the three ways one can be
  absent.
* **`factory.py`** resolves the five flags and their six variables and builds one. Its
  `sends_your_key` is the rule for the key of a server of your own, which goes in the word
  `local`'s place and never to TypeSafe's hosted API or one of OpenAI's hosts.
* **`frames.py`:** what a decision LLM that may see is shown, one JPEG of the primary camera a
  turn, and the copy kept of it. Its `may_send_frames` is the one gate every frame passes, true
  of `decisions_api.py`'s client alone, built to see, at OpenAI's own hosts.
* **`systemone.py`:** the HTTP client every System One server speaks to, hosted or your own.
* **`decisions_api.py`:** the client for OpenAI's `POST /v1/decisions`. It translates the
  questions out and the answers back, decides where `OPENAI_API_KEY` may go, and is the one
  client that may be handed a camera frame.
* **`laya.py`:** the one that runs in this process instead.
* **`commands.py`:** `roboglot drive`'s fast lane: one closed question about which of a body's
  calls or presets a person's line means, held to the stepper's floors and its second.
* **`eyes.py`:** what the Microduck's `watch` looks through, built only through that same gate.
  It keeps each frame it hands over and names it in the record.
* **`stepper.py`:** the half that belongs to none of them. It decides which of a body's tools
  are a *choice* rather than a number, from each tool's own JSON schema alone. So `move_joints`
  is refused on every arm, and a body Roboglot has never shipped is classified as the ten are.
  It builds the named text state and the questions, shows the camera beside that state on a run
  with `--decision-frames`, and reads the answer against a confidence floor per verb class.

#### `roboglot/answers.py`

* **`answered`** takes an answerer that replies at once, as a terminal's prompt and every
  standing answer do, or later, from a coroutine, as a drive session's goal asks the person
  driving.
* **A later answer is raced against the run's abort,** so a stop takes the question back. That
  raises `QuestionWithdrawn`, never read as a no, and ends the call or the run on that stop. A
  question taken back for another reason, nobody answering in time, is recorded as unanswered.
* **Every question a run puts goes through it:** the confirm gate's in the executor, and
  `decide`, `judge` and `acknowledge` in the loop. A test reads both files for a site that does
  not. The module holds the four questions' words too.

#### `roboglot/front.py`

The page starts `run` and `drive` each as a child process, with `python -P -m roboglot`.

* **Out.** JSON lines on stdout, `hello` first and `end` last, and every other write sent to
  stderr.
* **In.** The page's ops on stdin, read on Windows only once `PeekNamedPipe` says they are
  there.
* **Questions** are put by id and taken back by raising, never answered no. Whatever started
  the run that way answers as a person at the page, and the child cannot tell the difference
  ([SECURITY.md](../../SECURITY.md)).
* **A stop** sets the run's abort on its own loop, as the kill switch's first press does.
* **The page going away** is a stop nobody pressed.

#### `roboglot/webui/`

A Streamlit app, imported only when the page runs. Nothing else in Roboglot imports Streamlit,
which comes with `roboglot[ui]`.

* **`jobs.py`** starts each goal as `python -P -m roboglot run ... --front jsonl` and each chat
  as `drive`, one job per robot. Its table lives as long as the page's process, so a reload or
  a phone finds the run going and its Stop.
* **`options.py`** reads both commands' options from the Typer app itself and turns the values
  chosen into the command line, so a flag added to `run` appears on the page with no edit here.
* **`catalog.py`:** the pickers' data, from the catalogues the CLI reads.
* **`state.py`:** the one setup every tab and phone shares, saved without a secret, and the
  keys typed in, kept in memory.
* **`probe.py`** checks a connection in a child of its own, so no robot's SDK loads in the
  page.
* **`launch.py`:** what `roboglot ui` starts Streamlit with: loopback unless `--bind`, a token
  always, kept in a home no `.env` chooses, the settings that decide who reaches the page
  pinned on Streamlit's command line, and usage statistics off.
* **`screens/`** are the seven screens.

#### `roboglot/drive/`

* **`lanes.py`:** the brake, the session's own words and the exact lane, pure and synchronous.
* **`presets.py`** derives the walks a word names from the body's own clamps.
* **`session.py`** routes each line, keeps one mover at a time through `Executor.preempt`, and
  flies a goal as an `AgentLoop`. `GoalSettings` are the flags `roboglot run` takes for a goal,
  given once for the session. `GoalAsker` puts a goal's questions to the person driving
  ([ADR-0072](../adr/0072-a-drive-sessions-goals-fly-as-a-run-does-and-ask-the-person-driving.md)).
* **`attached.py`:** the `AttachedBody` a goal flies on, which lends it the body without its
  connect, heartbeat, fold, close or lens.
* **`terminal.py`:** the keyboard, a pipe, and the page (`drive_from_jsonl`). The keyboard goes
  through prompt_toolkit, which nothing else in Roboglot imports, and shows one question at a
  time.
* **`run.py`** connects, records and closes, under a contract of the session's own where no
  `.glot` is given.

#### `roboglot/host.py`

* **What `--host` accepts:** `HOST[:PORT]`, port 9874 unless given.
* **Which board a command uses:** `--host`, then the host a registered robot keeps, then
  `ROBOGLOT_HOST`.
* **`HostClient`,** which every request goes through, has a short timeout, sends the token in
  the `X-Roboglot-Token` header and nowhere else, and makes every failure one `HostError`
  naming the host.
* **Before anything connects,** `run` and `serve-mcp` ask the board's `/hello`, and refuse when
  it does not answer.
* **A snapshot whose header claims too many pixels** for a camera frame
  (`transport.base.MAX_FRAME_PIXELS`, an 8K UHD frame) is refused before it is decoded, as
  every `--camera-url` frame is. The header's bytes are checked before Pillow reads them.

#### `bridge/jetson/`

One file of HTTP on port 9874, loopback by default, with an optional token in the
`X-Roboglot-Token` header:

* **`/hello`** says honestly what started.
* **`/healthz`** says whether it still works.
* **`/board`** ships the board's own files and command output as raw text, for
  `roboglot doctor` to parse.
* **`/snapshot.jpg`:** the Open Duck camera daemon's contract.
* **`POST /detect`** runs YOLO on a JPEG it is sent.

It is Python 3.10, because that is JetPack 6's system python, standard library at import, and
never imported by Roboglot.

#### `roboglot/passport/`

* **`document.py`** applies the specification's reading rules in their order, the owner's
  signature and the passport's dates among them, and builds the view a reader shows.
* **`keys.py`:** Ed25519 as a `did:key`.
* **`jws.py`:** the one signature format, compact JWS over exact bytes.
* **`strict.py`:** JSON with no duplicate members, and a passport nested 32 levels at most.
* **`fetch.py`:** one URL fetched under the fetch rules.
* **`beacon.py`:** the beacon as plain data: the DNS-SD record at version 2 and the 31 bytes of
  the Bluetooth advert.
* **`link.py`:** the frames talk travels in over a Bluetooth link, with nothing of a radio in
  it.
* **`serve.py`:** the HTTP server for one robot's well-known URL and its inbox, on a thread of
  its own.
* **`talk.py`:** talk's messages, every one signed, and the three-step `hello` whose first step
  carries the owner-signed passport and a runtime block. The transport is left to the caller.

#### `roboglot/onboard/`

* **`robot.yaml`:** the one file a robot is set up from, checked by pydantic with every error
  given as its path in the file. Its pins are edited as text so the comments survive.
* **`keys.py`:** the owner key sealed with a passphrase, and the robot's own key.
* **`store.py`:** the robot's directory.
* **`facts.py`:** the 1.0 passport built from the file through a manifest, and what in the file
  the owner has not signed yet.
* **`body.py`:** a body the file describes when Roboglot drives none, with `report_state` and
  `stop` over a mock transport and no catalogue entry.
* **`meeting.py`:** the standing meeting task, built in memory.
* **The service:** one process holding the radio, talk, the runs and a control connection on
  loopback.
* **The wizard** and the systemd unit it installs.
* **`demo/`:** the two mock bodies the demo meets with.

#### `roboglot/boards/`

A plugin may not take the names `jetson`, `sim` or `generic`.

* **`jetson.py`** reads an Orin or a Thor from its device tree and its release file, and
  refuses a Xavier and JetPack 5.
* **`generic.py`:** any other Linux computer by what it calls itself, only when it is named.
* **`sim.py`** stands in for one on a laptop, only when it is named.
* **`linux.py`:** what the boards that read a computer share.
* **`l4t.py`** holds the L4T tables, which `roboglot doctor` reads as well.

#### `roboglot/radio/`

* **The `Radio` protocol,** whose `start` never raises for a computer with no Bluetooth, and
  `open_radio`, which opens BlueZ, the sim air, a fake or none.
* **`proximity.py`:** signal strength turned into near and far.
* **`meet.py`:** who dials whom and when, over the LAN or a Bluetooth link.
* **`rotation.py`:** the beacon id, changed every 15 minutes and never mid-meeting.
* **`links.py` and `transport.py`** are talk carried over a link.
* **`bluez/`:** BlueZ through dbus-fast and bleak, imported only on Linux with
  `roboglot[onboard]`.
* **`sim.py`:** the simulated air robots on one computer share.
* **`fake.py`:** for the tests.

## A turn, concretely

### 0. Connect

Before the first turn the loop calls `connect()` and, when an adapter answers with a manifest,
builds the registry from it (`registry_from_manifest`). A bare transport answers `None` and
gets the Microduck vocabulary.

A body with a rest pose recorded for it is driven there in the same breath, so an LLM
improvises from the same body every time. A run that cannot get there ends before it has spent
a single LLM call. The mirror of that move is in the loop's `finally`, between the last `stop`
and the disconnect, on every outcome below and on Ctrl-C. A dry run does neither, because it
moves nothing ([concepts/safety.md](safety.md)).

### 1. Observe

`transport.get_state()` → `RobotState`; `frames_of(transport)` → every camera's newest picture,
the primary first → `detector.detect()` on the primary → `[Detection]`.

* **Only the primary is detected on,** because a bearing is only meaningful from the lens
  `--fov-deg` measured. A provider with vision is still shown every frame, each labelled with
  its camera's name. Only the LeRobot arm reads more than one camera today.
* **All frames are saved to `runs/<ts>/frames/`:** `0000.png` for a body with one camera, and
  `0000-top.png` beside `0000-side.png` for a body with several. The number says which step,
  and the name which view.
* **A picture handed to the task with `--image`** came from no camera and belongs to no step,
  so it goes to `runs/<ts>/images/`, numbered in the order the flags were given:
  `00-sketch.png`. It is the re-encoded PNG the pilot LLM was actually sent rather than the
  file on disk, so an argument about a run afterwards is held over the picture the pilot saw.
* **On a run with `--decision-frames`,** the JPEG the decision LLM is shown is saved beside the
  step's own picture under the same number, `0000-decision.jpg`.

### 2. Think

The provider gets three things, and must return one tool call:

* **The system prompt:** the contract in prose and the `.glot` body. With memory on, it also
  carries what this robot remembers from earlier runs.
* **The vendor-neutral history,** `Exchange` = observation + decision.
* **The tool list:** the allowed verbs' JSON schemas + `assess_task` / `declare_success` /
  `declare_failure`, plus `tell` in a pilot team, plus `remember` when memory is on.

**How many pictures a request carries.** Only the last two observations keep their images. That
is two pictures per request on a body with one camera and four on a body with two. On the
Claude LLMs that bind their thinking (Opus 5.5, Fable 5.2, Sonnet 5.5, Haiku 5.5 and Fable 5.1)
it is up to nine observations, whose old frames are trimmed every eight exchanges rather than
on every one.

**A task picture** rides on the first observation and only that one, and the trim never takes
it. So the thing the task is about is still in front of the LLM at the last step.

#### With a decision LLM in front

With `--decision-llm` the optional discrete stepper is asked first. In
`--decision-mode shadow`, where its answer changes nothing, it is asked beside the provider's
call instead ([guides/decision-llms/README.md](../guides/decision-llms/README.md)).

* **It is offered** only the calls the executor would run *this* turn: the ones the allowlist
  permits, whose parameters are a closed set, and which are not waiting on a feasibility
  verdict.
* **Where it is confident enough,** the turn ends there and the provider is not called at all.
  Where it is not, or where the right answer is a number or a sentence, the provider is called
  exactly as above.
* **A turn it answered** appends nothing to the history the provider is handed, because the
  provider said none of it. The pilot LLM is told what happened in one line, on the next
  observation it is actually shown.
* **With `--decision-frames`,** the one decision LLM that may see, `openai` at OpenAI's own
  hosts, is also shown the primary camera's picture beside its state, and nothing else is.

### 3. Enforce

Zero tool calls → one re-prompt, then failure. Several → the first.

**A cut-off answer counts as zero,** whatever call it carries. That is one the vendor says the
output limit cut off (`max_tokens`, `MAX_TOKENS`, `length`, or a Responses answer `incomplete`
for `max_output_tokens`), or that Anthropic says filled the context window
(`model_context_window_exceeded`). The call is recorded as it came and never run. The re-prompt
says why, `Your last answer was cut off at the output limit, so no call in it was run.` in
front of its usual words.

Then `Executor.run_verb`: abort flag → allowlist → verdict → params → confirm → budget →
machine-enforced `abort_when` → preconditions → dry-run → execute, racing the timeout against
the abort. `stop` is exempt from the abort gate, so the brake still works after one.

### 4. Act

The verb runs. Composites loop on the camera at 10 Hz. `move` re-sends its velocity every 100
ms to feed the robot's deadman.

### 5. Record

Every step above is a `LogEvent`, and `transcript.jsonl` is the sink that never turns off
([every kind it writes](#transcript-format)). The terminal and the MCP tool results are views
of the same stream (see [Log](#log)).

Beside it go `frames/` as the run goes, `images/` once at the top of it,
[`terminal.txt`](#terminaltxt-the-screen-kept), and `summary.json` at the end. A run that
failed to connect or was stopped while it did writes a summary as well, whose `robot` is null.

**The directory's name** says when, which task, and what you called it:
`runs/20260921-155444-find-and-kick-example-1` is `--run-name "Example 1"`, slugged. The label
goes after the task name and before the collision counter. So the timestamp prefix and the task
name both still resolve in `roboglot log`, and two runs named the same thing in the same second
read as `-example-1` and `-example-1-1`.

A name with no letter or digit in it is refused before anything connects, alongside a `--price`
nobody can parse. A typing mistake should cost you one sentence rather than a robot moving and
a directory to clean up after.

With memory on, the run ends by appending one episode line to the robot's memory file
([guides/memory.md](../guides/memory.md)).

### How a run can end

| Outcome | What it means |
|---|---|
| `success` / `failure` | the LLM's claim, via the meta tools |
| `infeasible` | the pilot judged the task beyond this body before anything moved, and `roboglot run` exits 3 |
| `budget` | a budget ran out |
| `aborted` | the heartbeat, the kill switch or `abort_when` |
| `error` | nobody chose it: a provider that failed, a transport that died mid-observation, a bug |

A run that succeeded but whose record refused a write on the way out says so on stderr, and
`roboglot run` exits 4.

## Transcript format

One JSON object per line, `{"t": seconds, "kind": ..., ...}`. The larger kinds are taken
[field by field](#the-larger-records-field-by-field) below the table.

| Kind | What it records |
|---|---|
| `task_image` | one per picture `--image` brought to the task: where it landed under `images/`, the name the pilot LLM sees it by, and how many bytes of PNG that is. Written before `run_start`, so a reader of the record meets the pictures the task is about before the run that was given them |
| `run_start` | what the run started with: the contract, the system prompt, the tool names, the robot manifest, the command, the version, the rate and [more](#run_start). A run with `--policy-url` adds `policy`: the policy server's `server`, redacted, and for one reached by `hf:NAME` on a Hugging Face Endpoint its https address, with the `endpoint` it was reached by, whether the person took a policy learned on an arm calibrated another way (`accept_other_frame`, from `--accept-other-frame`), whether it asks for each chunk while the arm plays the last (`async_chunks`, false with `--no-async-chunks`), the `policy` it serves, its `rate_hz` and `rate_source`, every repository it `loaded` at its revision, and the `jpeg_quality` frames go to it at, as the connect heard them |
| `observation` | what the pilot LLM was shown this turn, and how long gathering it took, with `detect` on a run whose detector is the board's (`yolo@host`): what this observation's own frame took, in the shape [`verb_end`](#verb_end) gives it |
| `llm_request` | what was sent to the pilot LLM ([fields](#llm_request-and-llm)) |
| `llm` | what the pilot LLM answered, how long it took and what it cost ([fields](#llm_request-and-llm)) |
| `enforce` | zero tool calls (re-prompt) or several (first only), and `reason` where the re-prompt says why: an answer the output limit cut off, or a local LLM's text that was no call |
| `decision` | what the optional discrete stepper was asked and answered, one per turn it was asked, in both of its modes ([fields](#decision)) |
| `decision_frame` | a frame about to be shown to the decision LLM, one per frame a turn is about to hand over, on a run that shows it the camera: the turn's `step` and the frame's `frame` block, the same one that turn's `decision` row carries. Written and flushed before the request that carries the frame is handed over, so the record names the frame even when the process dies while the request is out |
| `decision_shadow` | what the stepper would have chosen beside what the pilot LLM actually chose on the same reading ([fields](#decision_shadow)) |
| `watch_frame` | a frame the Microduck's `watch` hands to the client, one per frame ([fields](#watch_frame-and-watch_tick)) |
| `watch_tick` | one look `watch` took, written whatever ended the look ([fields](#watch_frame-and-watch_tick)) |
| `verb_start` | a verb beginning: name as called, canonical name, params, whether it is nested inside a composite, and `picked_by`, the decision LLM that read a person's words as this call, where drive's fast lane took it unasked. Its source is `agent` · `mcp` · `person` · `cli` · `decision` · `peer`. `person` is a line `roboglot drive` read at the keyboard and `cli` one it read from a pipe or a file, `decision` is a verb the discrete stepper chose and the pilot LLM never saw, and `peer` one the courtesy handler ran for a robot met over Robot Passport |
| `gate` | one per executor rule that fired, with the reason and, where it matters, the robot state that caused it: `abort` · `allowlist` · `unknown` · `peer` · `paused` · `verdict` · `params` · `confirm` · `budget` · `abort_when` · `precondition` · `dry_run` · `cancelled` · `preempted` · `stopped` · `segment` ([more](#gate)) |
| `prompt` | a question a **person** was put at the terminal or at the page, and what they answered: `what` (`confirm` · `decide` · `acknowledge` · `hand_off` · `release` · `judge`), the `question` in the words it was asked in, and the `answer`, with `channel: web` where the page was where they were asked, `channel: onboard` where it was `roboglot onboard goal`, and nothing where the terminal was. Written only where somebody was really there ([more](#prompt)) |
| `intent` | every command sent to the robot: kind, params, whether it was accepted, and the robot's own clock when it has one. `accepted: false` is a stop refused or never sent. A stop that went out and is not known to have arrived is `accepted` with `stop_unconfirmed: true` and the transport's reason, which `roboglot log` draws as a warning of its own, `stop went out but is not known to have reached the body: ...`. One the robot took and goes on driving itself past is `accepted` with `stop_driven_on: true`, drawn `stop went out, and the robot may still be driving itself: ...` |
| `verb_end` | how a verb ended: outcome (`ok` · `fail` · `refused` · `denied` · `budget` · `aborted` · `preempted` · `error`), summary, wall seconds, the seconds on the robot's own clock (`transport_s`, a mock's own on a mock), and how many intents of each kind it sent. With the board's detector (`yolo@host`) it adds [`detect`](#verb_end) |
| `verb` | the loop's own record of the call it made (name, params, ok, summary, data) |
| `assess` | the pilot's feasibility verdict on this task against this body: the word, the reason, the datasheet fields it read, what it estimated about the world and how, and what the task would need. Then the answer to a doubt it raised (`human`) and what gave it (`answered_by`: a person, `--yes`, a team's standing answer, a pipe, or another standing answer), or what the prompt raised where nothing answered (`raised`), and whether the run ends there |
| `talk` | one pilot to another in a team, or to a robot it met over Robot Passport: who said it, to whom (a member name, `all`, or the name a robot nearby is shown under), the words, and whether the message was accepted. Sent through the `tell` tool, so it moves nothing and counts as no step ([guides/team.md](../guides/team.md), [passport/roboglot.md](../passport/roboglot.md)) |
| `nearby` | a robot met during a run on a robot that runs `roboglot onboard`, a meeting or a goal: what happened (`met`, `said`, `left`, `quiet`), the name the pilot knows it by (`robot`), the name it gave itself (`calls_itself`), its tier, and what it said. A stranger's words are included, and go to this record for a person and never to the pilot ([passport/security.md](../passport/security.md#prompt-injection)) |
| `command`, `fast`, `routed`, `started`, `ended`, `brake`, `goal_start`, `goal_end` | what became of each line, only in a `roboglot drive` session's record ([each](#the-records-of-a-drive-session)) |
| `hand_off` | the moments where the arm belongs to a person rather than to the pilot, only on a `--by-hand` run ([stages](#hand_off)) |
| `release` | the two questions put at the end of a run whose last rest move missed while the arm still answered, with a person at the terminal ([stages](#release)) |
| `declare`, `memory`, `note`, `frame`, `run_end` | the pilot LLM's verdict, a saved note, a free-text line, a captured frame (one record per camera, each naming its own, on a body with several), and the summary, which is `summary.json` verbatim ([fields](#run_end-and-summaryjson)) |

### The larger records, field by field

#### `run_start`

Besides the contract, the system prompt, the tool names and the robot manifest, every run
writes:

* **`images`:** the names of the pictures the task came with, empty on a run given none.
* **`extra_body`:** any sent with every request, with its credential-named keys already
  replaced by `***`.
* **`connect_s`:** how long connecting took.
* **`run_name`:** what the run was called, the text as it was typed rather than the slug the
  directory got.
* **`command`:** the command that started it, as a list. The value of `--api-key`, `--token`,
  `--host-token`, `--policy-token` and `--decision-key` is replaced by `***`, and a URL flag's
  password and credential-named query parameters with it (see [SECURITY.md](../../SECURITY.md)).
* **`version`:** the version that ran it.
* **`started_at`:** when `t = 0` was, the [one absolute time](#what-time-a-record-was-written)
  in the whole file.
* **`price`:** the [rate](#which-rate-a-run-is-costed-at) this run is being costed at. For an
  id read off OpenRouter's LLM list its `source` is `openrouter` and its `checked` is the day
  of the run.
* **`detector`:** what read the frames for the whole run (`color_blob`, `yolo` or `yolo@host`),
  or null for a body with no camera.
* **`play`,** as `{on, from}`: whether the pilot was told it may play a part and whose word
  that was (`task file`, `--play` or `--no-play`). A flag never rewrites the contract's own
  `play` beside it. A pilot team's `team_start` carries the same.
* **`effort`,** as `{value, from}`: the reasoning effort every request asked for, and `from`
  one of `--effort`, `ROBOGLOT_EFFORT`, `ROBOGLOT_OPENAI_REASONING_EFFORT` and `default`. It is
  null where no effort is sent and the pilot LLM's own applies.

Some runs add more:

* **A stepper that ran, or a pilot that could call `watch`,** adds `decision_price`, its rate,
  and `decision_llm`, which one answered, as `{name, llm_id, url, frames}`. The url is redacted
  as in `command`, and is there because `jev-1.13.0` alone could not tell a reader whether that
  was TypeSafe's API or a server on the bench. `frames` says whether the run was set to show it
  the camera.
* **`--host`** adds `host`: the board's `address`, the daemon's `daemon_version`, its
  `capabilities`, its detector's model and device under `detect`, and `camera_role`, `primary`
  or `extra view`, when its camera joined the body.
* **A pilot that could call the Microduck's `watch`** adds `watch`:
  * the decision LLM it looks through (`llm`, `llm_id` and `url`),
  * the frame it sends (`max_side_px`, `quality`, `detail`) and where each is kept (`kept_as`),
  * the `lens` it turns the head through, as `{deg, assumed, warning}`, with `assumed` naming
    the assumption where nobody measured it,
  * the `head` it holds the head to,
  * the bounds on a call (`min_period_s`, `max_looks`, `max_duration_s`, `answer_timeout_s`).
* **A pilot that warms its client while the robot connects** adds `pilot_warm`, what had become
  of that by the time the run started. It is `{ok: true, s}`, `{failed, s}` with the
  exception's type, or `{finished: false}` for one still going, which nothing waits for.
* **A run the page drove** adds `front: jsonl`
  ([ADR-0069](../adr/0069-a-page-drives-roboglots-own-commands-over-json-lines.md)). Its
  `command` leaves the page's `--front` out, as the command to type at a terminal for the same
  run.

#### `llm_request` and `llm`

`llm_request` is what went out:

* how many messages, and how many still carry an image (`with_image`),
* how many camera frames that is (`images`), which differs from `with_image` only on a body
  with several cameras,
* how many pictures came with the task rather than from a camera (`task_pictures`), never
  counted inside `images` and the same number every step,
* whether this is the re-prompt,
* `attempt`, on a turn asked again after the API could not answer it, from its second try
  ([ADR-0059](../adr/0059-a-turn-the-api-could-not-answer-is-asked-again.md)).

`llm` is what came back:

* **The answer:** text, `thinking`, tool_calls, stop_reason and latency.
* **Usage,** this turn and the run's total. `input_tokens` is the whole prompt, and
  `cache_read_tokens` and `cache_write_tokens` are the slices of it that were billed at cache
  rates rather than additions to it.
* **The cost** of this call beside what the run has spent so far (`cost_usd` and
  `cost_usd_total`), both null on a run Roboglot has no rate for.
* **`billed: true`,** only on a call costed at what the vendor said it billed (OpenRouter)
  rather than at the rate.
* **`served_by`,** only on a turn a server-side refusal fallback re-ran on another LLM
  (Claude), naming the LLM that answered.
* **`error`,** when the call failed, with `retry_in_s` where Roboglot waits that long and asks
  the same turn again.
* **`attempt`,** on every try of a turn after its first, the one that answered included.

#### `decision`

The fields are the same in both modes, so a `--decision-mode on` row and a
`--decision-mode shadow` row can be read against each other
([guides/decision-llms/README.md](../guides/decision-llms/README.md)). In `on` the stepper is
asked first, so the row comes before the turn's `llm_request`, where the turn has one. In
shadow it is asked beside the pilot LLM's call, so the row comes after the turn's `llm`.

* **The question:** the labels it was offered, how large the state was and which fields were
  trimmed to fit.
* **The answer:** the label it chose, the whole probability distribution, its confidence, the
  floor that applied, the two Noul values and how long it took. The label is null where it
  chose none, because `next_verb` was declined, never answered or answered with no label.
* **The gate that fired:** `taken` · `below_floor` · `shadow_only` · `escalate` · `repeat` ·
  `handover` · `refused` · `unreadable` · `done` · `need_human` · `not_offered` ·
  `state_too_large` · `error` · `interrupted`.

Of those:

* **`shadow_only`:** a `manipulate` that cleared every other gate and is never taken.
* **`refused`:** a question the decision LLM declined rather than answered, named in `refused`.
* **`error`:** a call that failed, [named in `error`](#what-error-says).
* **`interrupted`:** a call cut off by a second Ctrl-C, a team's cancel or, in shadow, the end
  of the pilot LLM's call beside it, with which the run ended. It is named in `error` the same
  way.

**What the question cost** is four fields:

* **`usage`:** the tokens it spent.
* **`usage_estimated`:** true where the server reported no count of its own and Roboglot fell
  back to the state plus the questions at four characters to the token. An estimate a reader
  cannot tell from a measurement is worse than no number at all.
* **`cost_usd`:** at whatever rate that decision LLM was resolved to, which for every server
  you run yourself is the self-hosted `$0`.
* **`idle_s`:** the seconds between the end of the stepper's previous request and the start of
  this one. It tells a turn that had to open a new connection from one that reused an open one.
  It is null on the first request, and on the one after a request that failed, which may have
  taken its connection with it.

Those four are absent on a turn that never handed its questions over, because a machine with no
client installed owes nobody anything: every `not_offered` and `state_too_large` gate, and a
call that failed before it did. A call that failed after carries all four, one to a server that
refused the connection included, because from here that cannot be told from one a server took
and then failed.

**On a run with `--decision-frames`** every row also carries two more:

* **`frame`:** null where no frame went with the turn, and otherwise the one that did, as
  `{camera, media_type, width, height, bytes, detail, sha256, path, kept}`. Its bytes are never
  in it. Its copy is written as `frames/NNNN-decision.jpg` before the request that carried it,
  and `kept` is false where the disk refused that copy.
* **`frame_skipped`:** why, on a turn asked without one.

##### What `error` says

The exception's type, and its HTTP status where it carries one, and never its message, where an
SDK puts the server's reply. Only Roboglot's own words are given:

* `no answer within 1.0 s`, where the stepper's own second ran out and on no other turn.
* What Roboglot says about a reply it could not read (`UnreadableReply`), which names the type
  of what came back and nothing it said.
* For the decision LLM in this process, where work an earlier turn started went on past its
  second, `Busy: the load of the decision LLM's weights was still running` or
  `Busy: a forward pass an earlier turn started was still running`.

#### `decision_shadow`

Written after that step's `llm` record, on `--decision-mode shadow`, and on `on` for a turn
that offered a `manipulate` the stepper may never take. A shadow run changes nothing, so this
is the only mark it leaves.

* **The choice:** `decision_choice`, `decision_confidence` and `decision_gate`.
  `decision_choice` is null where the stepper chose nothing, and the gate says why. A row whose
  gate is `refused` has `refused`, the questions declined.
* **Whether they agree,** on the whole call, since `gripper(open=true)` and
  `gripper(open=false)` are opposite instructions that share a name. `same_verb` records the
  coarser comparison beside it.
* **Whether the stepper cleared its floor:** `would_have_acted`.
* **What each cost** in seconds and in dollars: `llm_latency_s` with `llm_usage` and
  `llm_cost_usd` for the pilot LLM, `decision_latency_s` and `decision_cost_usd` for the
  stepper. That is the ratio the whole mode exists to measure, and the one
  [guides/decision-llms/README.md](../guides/decision-llms/README.md) could previously only
  reach by arithmetic. Either of the two dollar figures can be null, the pilot LLM's where
  nobody publishes a rate for it and the stepper's where the turn never handed its questions
  over.

#### `watch_frame` and `watch_tick`

`watch_frame` is written through to the file before the request that carries the frame is
handed over. So a process killed with that request out has recorded the frame.

* **`call` and `n`:** which of the run's calls it belongs to, and which look of that call.
* **`frame`:** the [block](#decision) a stepper turn's frame has. `path` is the copy kept
  beside the transcript as `sent/watch-NNNN.jpg`. `kept` is false where the disk refused it,
  which then leaves no partial copy behind.

`watch_tick` is what came of the look
([adapters/microduck/README.md](../adapters/microduck/README.md#watch-a-head-that-keeps-something-in-view)):

* **Which look:** `call`, `look` (the run's count) and `n` (the call's), and the `frame` it
  sent where it sent one.
* **Its `gate`:** `seen` · `unsure` · `out_of_view` · `unreadable` · `refused` · `error` ·
  `stale`.
* **`where` and `height`,** as `{gate, choice, confidence, probabilities, at, spread, mass,
  out_of_view}`. The `confidence` is the vendor's own and never gated on.
* **The turn it asked for:** `move` (`d_yaw_deg`, `d_pitch_deg`), where the head was sent
  (`yaw_deg`, `pitch_deg`), whether it `moved`, whether it wanted past the head's reach
  (`edge`) and whether the body answered `clamped`. `head` is the four joints robotd answered
  the look with, where it says.
* **What it took:** `latency_s`, `usage`, `usage_estimated` and `cost_usd`, billed as a stepper
  turn is.
* **`error`:** for a request that failed, its exception's type and its HTTP status and never
  its message. For a stale look, Roboglot's own words for why no frame came and never the
  camera's. For a look in which something raised, its type.
* **`streak`:** the looks in a row counted toward each exit (`lost`, `edge`, `errors`,
  `stale`).
* **`ended`,** on the look that ended the call.

#### `gate`

* **`params` `ignored`** is a `stop` sent with arguments it takes none of, which ran anyway.
* **`verdict` `allowed`** is a call a person or a pipe named in `roboglot drive`, or a decision
  LLM read their words as. It stands for the verdict for it alone
  ([ADR-0066](../adr/0066-a-persons-command-is-the-verdict-for-its-own-call.md)).
* **`preempted`:** a verb a newer command ended
  ([ADR-0067](../adr/0067-a-stop-ends-the-verb-beside-it-and-a-newer-command-ends-the-one-it-finds-moving.md)).
* **`stopped`:** a composite's call that a stop overtook before it could start.

#### `prompt`

`--yes`, a team member and any other standing answer decide without asking, and write no row
here. This is the exchange itself, which nothing used to hold. What the answer *caused* is
recorded by whoever acted on it (`gate.answer`, `assess.human`, the `hand_off` and `release`
stages).

#### `verb_end`

`detect` is how the board's detector did during this verb:

* **`calls`:** how many frames the verb sent the board, of which `failed` got no answer it
  could use.
* **The laptop's wait** for each, from encoding the frame to reading the answer
  (`round_trip_s_mean` and `round_trip_s_max`).
* **The board's own time,** what it says it spent in the model (`board_ms_mean` and
  `board_ms_max`).

All four times are null when every frame failed, and the last two when no answer carried an
`ms`.

A `go_to` carries the frames of its steering loop here, whatever its outcome, which is where a
board that answers too slowly shows. A composite carries only the frames it sent itself, since
the verbs it called have their own. A verb that sent no frame has no `detect`.

#### The records of a drive session

Each line of a `roboglot drive` session leaves a trail of these
([guides/drive.md](../guides/drive.md#the-record)):

* **`command`:** the line as it arrived (`n`, `text`, `by`, `channel`).
* **`fast`:** the fast lane's question where it put one, with the line it was asked about
  (`said`), the `choice`, `confidence`, `probabilities`, `floor`, `class` and `gate` its answer
  came to, and the `latency_ms` it took.
* **`routed`:** the lane that took it (`brake` · `session` · `exact` · `fast` · `pilot` ·
  `refused` · `dropped` · `error`) with its `latency_ms`, and the call it came to with its
  `verb`, `arguments`, `label`, `preset` and the fast lane's `gate`.
* **`started`:** the call's start, with `to_start_ms`.
* **`ended`:** how the line ended (`outcome`, `summary`).
* **`brake`:** every brake (`why`, `channel`, `by`, `brake_ms`).
* **`goal_start` and `goal_end`:** each goal's start and end, with the directory under `goals/`
  its own run is in.

#### `hand_off`

`stage` says which moment it is. `how` is the arm's own word for what happened, `released` ·
`held` · `refused`, so a stage the arm refused is on the record as loudly as one it took.

* **`released`:** torque is off and the arm is yours. It is off at the rest pose, or at the
  edge of the travel nearest it when the pose was recorded past it.
* **`held`:** the pose you left it in was written as the goal and read back, with the `joints`
  it read. For a take-hold refused over joints that read outside their travel, `outside` names
  them, since its `reason` gives each one's reading. It is also written when the stop that
  opens the teardown made the refused take-hold.
* **`skipped`:** the end-of-run wait ended without an Enter, so the gripper was not opened, and
  `reason` says how.
* **`stuck`:** the gripper did not get where it was told, and `reason` says why.
  * Told to open, after somebody pressed Enter at the end. Take what is in it by hand, and the
    arm stays where it is. Where the arm stopped answering, cut its power first.
  * Or the gripper the run opened, told to close over an arm that had folded, stopped short.
    `reason` says where.
* **`kept`:** a press during the opening or the 3 seconds before the fold held the arm where it
  is, and nothing folds it. Or a press stopped the gripper closing.
* **`unloaded`:** somebody took what was in the gripper, and it is all the way open before the
  arm folds.
* **`closed`:** the gripper the run opened closed again once the fold had arrived, with
  `position` its last reading.

The reasons of `skipped`:

* `nobody answered`, for a wait that ran out.
* `no key could be read`, for a terminal with nothing to read.
* `a line was typed`, for one that was not a bare Enter.
* `interrupted while waiting`, for a Ctrl-C, the run's first or a later one.
* `the arm is still in your hands`, with no wait at all, for an arm a refused take-hold left in
  the person's hands, such as one with a joint placed past its travel. Nothing then opens the
  gripper or folds the arm.
* `the arm is still limp at its rest pose`, also with no wait, where the refused take-hold's
  own read found it lying in its fold, never lifted.

#### `release`

Both questions come between that rest move and the close (`roboglot.release`). The first is to
clear the arm's way and fold it once more. Only if that fold misses too, the second is whether
to take torque off where it stands, which drops it.

`stage` says how far it got:

* **`refold`:** Enter at the first question, `reason` `Enter, to fold it once more`.
* **`folded`:** the second fold arrived, with its `how` and `reason`, and the close lets go at
  the pose.
* **`released`:** Enter at the second question, and the arm was asked to let go where it
  stands. It has `how`, the arm's own word, `released` or `refused`, and the `joints` it was
  at. `torque_on` is the joints whose torque still read on afterwards: empty when every one
  read off, null when nothing was read back.
* **`kept`:** torque stays on, and `reason` says why.
* **`interrupted`:** a Ctrl-C landed on the release itself, after Enter, once it had gone out.
  Part of the arm or all of it may be limp, and the close says it is in a hand.

The reasons of `kept`:

* `nobody pressed Enter`, for a wait that ran out.
* `no key could be read` and `interrupted while waiting`, as in `hand_off`.
* `answered no`, for a line with anything typed on it.
* `torque reads off`, for a fold that missed over joints whose own torque read found them off,
  over which neither question is put.
* `interrupted during the fold`, for a Ctrl-C or `q` that stopped the second fold.
* `the arm did not answer the second fold`, for an arm that went silent during it.
* `interrupted before the release was sent`, for a Ctrl-C after Enter that landed on the read
  the release begins with.

It is never written on a dry run, an MCP session or a team member, over an arm whose rest move
failed because it stopped answering or on a call that never came back, or over an arm a refused
`--by-hand` take-hold left in a person's hands
([adapters/lerobot/README.md](../adapters/lerobot/README.md#releasing-it)).

#### `run_end` and `summary.json`

* **The outcome and the counts.**
* **The times:** the [three clocks](#three-clocks), and `started_at` and `ended_at`.
* **The cost:** `cost_usd`, and `price`, what it was costed at.
* **The `command` and the `version`,** which a solo run repeats from `run_start` so the summary
  answers on its own. A team root writes them here first hand, having no `run_start` of its
  own.
* **`log_dropped`:** events a view raised on and never showed.

**A `decision` block** is the stepper's own bill, with which decision LLM answered, in which
mode, at which url and for what. `errors` and `refusals` are how many of its turns failed and
how many had a question declined. `frames` and `frames_sent` say whether it was shown the
camera and how many frames went.

**A `watch` block** is that verb's own, on a run whose pilot could call `watch`. Its bill is
folded into the decision block's `usage` and `cost_usd`.

**A `policy` block** is there only when the run's arm had a policy. It holds what `run_start`
said about the server, and then counts and names alone, never an action:

* the `segments`, their `seconds` on the arm's clock (with `clock: mock` where that is the
  mock's own) and `wall_s` on the wall's,
* `ticks`, `late_ticks`, `chunks`, `starved_ticks` and `clips`,
* the `hz` the ticks were achieved at on the arm's clock,
* `round_trip_ms` (`count`, `mean`, `max`) to a server.

<a id="trace"></a>
## Log

The log is an event stream, and the transcript is one *sink* of it rather than a thing the loop
writes directly ([ADR-0029](../adr/0029-tracing.md)). The same events drive three live views,
all on by default.

### The three live views

**The terminal** (`roboglot run`), on stderr, so `2> run.log` keeps the outcome on screen. It
shows the system prompt once, then per turn the observation, what the LLM thought, the tool it
called, tokens, latency and what the call cost, each gate that fired, each intent, and the
result.

* **A burst of intents** from a steering loop is one line with its parameter ranges, because
  `go_to` recomputes its twist every 100 ms:
  `→  send    move x42 over 4.1 s (vx 0.1..0.2, vy 0, wz -0.055..0.01)`.
* **A burst still going after two seconds** is flushed as it stands and the next line continues
  it, so a long approach narrates itself instead of printing nothing until it ends.

**The MCP tool result,** as a `log` list on every call that reaches an executor, capped at
thirty lines, with the uncapped version on the server's stderr. Over MCP the pilot is the
client, so its reasoning and its token counts are not Roboglot's to show. It shows the verb,
the gates, the intents, the result and the budget.

**A team's terminal,** one view per member with its name and its own colour on every line, and
the team's own events, those of no single member, under `team`. Each robot's own transcript is
its record.

What a run prints reaches the terminal by a thread of its own, in the order it was printed, so
a terminal that holds its writes holds that thread and never the run's loop
([concepts/safety.md](safety.md#heartbeat)).

### What you can turn off

* **The views:** `--no-log` or `ROBOGLOT_LOG=0`. A one-line status stays on stderr either way,
  saying what the run is waiting for, because an LLM deciding and a verb steering a robot are
  most of a run's wall clock and both used to be silence.
* **The system prompt:** `--no-log-prompt` or `ROBOGLOT_LOG_PROMPT=0` drops it alone. It is
  forty to seventy lines and worth reading once.
* **The thinking:** `ROBOGLOT_LOG_THINKING` is how much of the LLM's thinking each turn shows,
  a number of characters, `all`, or `0`. The transcript always has all of it.

**`--no-log` is about what you watch, not about what is kept,** though its name makes the other
reading easy. `transcript.jsonl` gets every event on every run, with `--no-log` or without it,
and is not optional. A run that cannot be argued about afterwards is the thing this project
cannot give up.

### `terminal.txt`, the screen kept

What you watched is kept as `terminal.txt` in the run directory: the screen as plain text with
no colour codes in it, opening with the command that started the run and the version that ran
it.

* **It is the screen and not the record.** What `--no-log` takes off the terminal is missing
  from the file too. The questions you were asked are in it with the answers you typed, which
  went straight to the terminal and no view ever printed.
* **It buffers from the first line** and moves into the directory the moment there is one, so a
  run refused before that leaves nothing behind to clean up.
* **A line dropped** for a terminal that fell behind is missing from the file too, and the line
  that says how many were dropped stands in its place.
* **It takes each line after the terminal has.** So where the end of a run gives up on a
  terminal that holds a write, or a press ends the process first, a line in the file says where
  the terminal stopped. It also names a question never shown, its wait over before the terminal
  took it.

### `roboglot log`: a finished run again

`roboglot log` replays a finished run from its transcript, through the same renderer, on
stdout. A header above says when the run was, what it was called and what it was costed at, and
below is the same counter line the live run printed.

With nothing after it you get the newest run, which is what you want the moment one ends. What
you do type is resolved in order:

1. a transcript file,
2. a directory,
3. an exact name under `--runs-dir`,
4. the newest directory carrying that `--run-name`,
5. a timestamp prefix,
6. and only then the newest whose name merely contains the text.

Why the `--run-name` pass is where it is:

* **Before the substring,** so `roboglot log example-1` finds the run you named. With
  `-example-1` and `-example-19` in a bench session, a substring match hands you whichever is
  newer.
* **Before the timestamp prefix,** because a name can be all digits. A run you called
  `20260921` would otherwise be answered by whichever run's stamp started the same way.
* **Against what follows the stamp, and only where a task name comes first.** So
  `roboglot log find-and-kick` still means the newest run of that task, rather than the one
  that happened to go unnamed.

A folder is replayed as it is found, edited or copied by someone else, and never ends the
replay in a traceback:

* A line that is no record Roboglot writes, JSON that is not an object, nested too deep or not
  UTF-8, is skipped and counted in one line. So is a record the renderer cannot draw.
* A `summary.json` that is not an object is read as absent.
* A field of the wrong type is shown as it is.
* A record that names no task, as one from before the rename does, has its run folder's name
  for its title.
* Every string a replayed record holds reaches the terminal as every other line does, each
  character a terminal could act on written out as its escape.

### The trace, its name until 0.11

All of this was the *trace* until 0.11, and the record outgrew the word. It holds every prompt,
gate and intent, the robot's own movement, the three clocks and what the LLM cost.

<details>
<summary>What became of the old subcommand, flags and variable names</summary>

The old subcommand, the two old flag pairs and the three old variable names had one release of
grace, each printing one yellow line naming its new name, and 0.12 removed them. The flag
`--robot` replaced was retired the same way, over 0.4 and 0.5
([ADR-0017](../adr/0017-robot-adapters-and-manifest.md)).

* **An old flag or subcommand** is refused the way any unknown one is.
* **An old variable name** is a quieter failure, and is answered rather than dropped. A name
  still set in a shell or a `.env` is ignored and named in one yellow line before the header,
  the line `ROBOGLOT_MODEL` gets. A name that simply stopped being read would switch the log
  back on for the one reader who had deliberately turned it off
  ([ADR-0042](../adr/0042-the-log-is-the-whole-screen.md)).
* **A run directory recorded before the rename** replays unchanged, because the reader takes
  `trace_dropped` as well as `log_dropped`.
* **The MCP result key** is the one that changed outright, with no release of grace. An LLM
  learns that name from the tool description on every call, and carrying both would cost it a
  second copy of up to thirty lines every time it used a tool
  ([guides/mcp.md](../guides/mcp.md)).

</details>

### Time and money

#### Three clocks

Three clocks time a run, and all three are in the summary. They answer three different
questions, and no two are interchangeable:

- **`wall_s`** is the run as somebody standing next to the robot experienced it, from the
  moment the record opened to the moment it closed, connecting and teardown included.
- **`elapsed_s`** is only the **budget's** clock, the one a `.glot`'s `budgets.max_minutes` is
  checked against. It starts after `run_start` rather than at the top of the run, and it
  restarts after a `--by-hand` handover. It reads the transport's own time, which on a mock is
  the mock's.
- **`connect_s` and `llm_latency_s`** lift out the two waits worth naming on their own: getting
  to the robot at all, and sitting waiting on the LLM. On the SO-101 run of 2026-09-15 that the
  README describes, 62.1 of 78.8 seconds were the LLM. That ratio is the most useful single
  number a run produces, and used to be added up by hand from the transcript.

> [!WARNING]
> `elapsed_s` and `wall_s` do not measure the same span and neither one bounds the other.
> Divide a cost or a token count by the wrong one and the answer is off by a factor of nine to
> twenty.
>
> A `--goal "walk in a square"` run on `rosbridge:mock` with `--llm fake` records `elapsed_s`
> 14.98, the seconds the mock's own clock counted, against a `wall_s` between 0.86 and 2.0 on
> three runs here. The mock's clock moves only when something sleeps on it. So `elapsed_s` came
> out the same each time, while `wall_s` was whatever the machine took.

Beside the clocks the summary has three more sets of figures:

- **How the LLM's answers spread:** `llm_latency_p50_s`, `llm_latency_p90_s` and
  `llm_latency_max_s`, only on a run whose LLM answered at least once. They go by nearest rank,
  so every figure is a call that happened. Nine quick answers and one that hung add up like ten
  average ones, and these tell the two apart. A call that raised stays in `llm_latency_s` and
  in no percentile, since its seconds are how long a failure took. The `decision` block carries
  the same three for the stepper's answered requests, as `latency_p50_s`, `latency_p90_s` and
  `latency_max_s`.
- **When the robot first moved,** the wait a person standing by the robot feels first
  ([ADR-0064](../adr/0064-a-run-says-where-its-seconds-went-and-waits-for-less.md)).
  `first_motion_s` is when the first verb that moved the body went to the transport, on the
  record's own clock with the connect in it. `first_motion_llm_calls` is how many LLM calls had
  been made by then, the one that chose it included. Both are null where nothing moved. A dry
  run, a read and a refused verb never count, nor does a verb that answered with a refusal of
  its own and sent nothing the body took.
- **Turns asked again,** only on a run that waited to ask one: `llm_retries`, how many tries
  went out again, and `llm_retry_wait_s`, the seconds waited before them, a wait a stop ended
  among them. No LLM was asked anything in those seconds, so they are not in `llm_latency_s`
  ([ADR-0059](../adr/0059-a-turn-the-api-could-not-answer-is-asked-again.md)).

#### What time a record was written

`started_at` is the single wall anchor. It is read in the same breath as the monotonic clock
every record's `t` counts from, so any record's wall time is `started_at + t`, and the two
hundred intents of a steering burst need not each carry an ISO string.

`ended_at` is derived the same way, `started_at` plus `wall_s`, rather than read off the clock
a second time. A laptop that synced its clock mid-run or slept through part of one moves
`datetime.now()` by an amount the monotonic clock never sees. And
`ended_at - started_at == wall_s` is arithmetic every reader of these files will do without
thinking to check it first.

#### Tokens

Tokens are recorded in the buckets a bill is itemised by, normalised across vendors. A number
that means one thing on Anthropic and another on Gemini cannot be added up or multiplied by a
rate.

* **`input_tokens`** is the WHOLE prompt, cached or not, so it stays the figure a reader has
  always seen.
* **`cache_read_tokens` and `cache_write_tokens`** are slices of that number rather than
  additions to it.
* **`output_tokens`** is everything generated, thinking included, because that is what the
  output rate is charged on.
* **`reasoning_tokens`** is the slice of the output the vendor counts apart, recorded and never
  priced a second time.

#### Which rate a run is costed at

Rates are USD per million tokens, read off each vendor's own page on a dated check
(`PRICES_CHECKED`, `2026-09-23` here, and OpenRouter's rows on a day of their own) and carried
on the LLM's own catalogue entry. Three sources, in the order a person expects to be obeyed:

1. `--price in=3,out=15,cache_read=0.3,cache_write=3.75`,
2. `ROBOGLOT_PRICE` with the same syntax,
3. the catalogue, and for an OpenRouter id the catalogue does not carry, the rate OpenRouter's
   own LLM list gave it that day.

**OpenRouter** alone also says what each call was billed. A turn on it is costed at its
`usage.cost` rather than at the rate, and its `llm` record says `billed: true`, unless
`--price` or `ROBOGLOT_PRICE` named a rate, which still wins.

**What is free.** `fake`, the `vla` pilot and the local presets are free by what they are
rather than by any table. An override beats `fake` as well on purpose: pricing a scripted run
is how the whole cost path gets exercised end to end with no key and no bill. `--price` is
there for a paid OpenAI-compatible endpoint behind `--llm local --base-url`.

**The discrete stepper** bills separately at its own rate
([guides/decision-llms/README.md](../guides/decision-llms/README.md)):

* TypeSafe's published one for `jev` with no `--decision-url`,
* OpenAI's for `openai` at OpenAI's own address,
* the self-hosted `$0` for every server you run yourself, either of those two at an address of
  yours included. A machine of your own bills you in electricity rather than in tokens.

`ROBOGLOT_DECISION_PRICE` overrides it in the same syntax. A paid endpoint behind
`--decision-llm local` needs it, and so does one of OpenAI's regional hosts, whose premium
OpenAI publish for no Decisions row.

> [!NOTE]
> A rate Roboglot does not have records `null` and prints `cost unpriced`, never `0`. Three of
> the catalogue's 122 LLMs are unpriced today, all of them Cohere's Command A family, for which
> Cohere publish no per-token rate at all. An LLM that is genuinely free is a rate of zero and
> prints `$0`, which is a different claim from "nobody knows".
>
> Where a rate is missing but the tokens are not, the estimate goes up rather than down. An
> unpublished cache rate is billed at the full input rate, because a bill that is too low is
> the one that gets believed.

In the code such a rate is `None`. A frontier LLM that reads as free is the one failure here
that costs somebody real money.

Whichever rate applied is written into `run_start` and `summary.json` with its source and the
date it was checked. So `roboglot log` costs a run at what it cost on the day, and not at
whatever the catalogue says months later. A rate that turns out to have been wrong is visible
in the runs it priced, rather than silently reapplied to all of them.

### What the terminal adds, and what it may not change

**For an LLM, the bytes are frozen.** It reads the renderer's lines verbatim in the MCP result:
`->`, `<-`, an eight-column label, ASCII throughout, held to it case by case by
`tests/golden/log_lines.json`.

**For a person at a terminal, the same events are drawn differently**
([ADR-0033](../adr/0033-terminal-theme.md)):

* the arrow is a glyph in a gutter and the column says the word it stood for (`send`,
  `result`),
* each step is ruled off with the budget lifted out of the observation,
* the system prompt is an indented block between two rules,
* an outcome is a shape as well as a colour.

Which glyphs are used is decided by the stream being written to, not by the platform. A
redirected stderr on Windows is cp1252 and gets `->`, `+` and `x`, and a terminal that can draw
an arrow gets one. Nothing is ever printed as markup, because an LLM that thinks about
`[/think]` must not raise a formatting error.

The log shows intents as verbs issue them. A keepalive inside an adapter, a daemon's own
deadman resend and an adapter's stop-on-close are that adapter's business and appear only in
its logs.

## Where the seams are

What you can add of your own.

### Providers

1. Add a file under `agent/providers/`.
2. Add a tuple in `agent/providers/catalogue.py`, which is where the vendor's name, its LLM ids
   and its default come from.
3. Add its rows in `factory.py`.

The tables in [docs/models/](../models/README.md) are generated rather than written, by
`scripts/models_docs.py` from the pilots', the decision LLMs' and the policies' catalogues, and
`tests/test_docs.py` fails if a page is not what the script writes. What the entries are and
what counts them: [CONTRIBUTING.md](../../CONTRIBUTING.md).

### Detectors

Implement `detect(image) -> list[Detection]`. A detector that waits on something outside this
process sets `blocking = True`, and the loop and the verbs then run it in a worker thread.
Upstream's future feature stream becomes one more detector that reads a socket, the way
`HostDetector` already reads a board's over HTTP.

### Robots

A package under `adapters/`, with upstream names kept in its own `upstream_api.py`, and four
functions:

* `describe()`, the static manifest,
* `make()`, a `RobotAdapter`,
* `implementations()`, its own verbs,
* `conditions()`, its named preconditions.

It does not have to be one of the ten here: publish `roboglot-<robot>`, declare its
`roboglot.adapters` entry point, and `--robot <name>:<backend>` reaches it with no change to
this repository ([adapters/writing-an-adapter.md](../adapters/writing-an-adapter.md)).

One of the ten also gives its catalogue row a `family` and a `route`, and
`python docs/assets/architecture.py` redraws the picture under [Four layers](#four-layers) with
it in.

### Learned verbs

`register_learned_verb(registry, spec, runner)`; see
[concepts/learned-verbs.md](learned-verbs.md).
