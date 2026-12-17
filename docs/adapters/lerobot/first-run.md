# A LeRobot SO-101 arm: from an empty laptop to a wave

This guide is for somebody who owns or can borrow an SO-101 and has never run Roboglot or
LeRobot. It starts with an empty laptop. It ends with the arm noticing you on a webcam and
waving, driven by whichever LLM you choose to bring.

Three documents cover this arm:

- **This one** takes you through it step by step. It assumes nothing and it moves slowly.
- [adapters/lerobot/hardware-checklist.md](hardware-checklist.md) is the risk ladder, eighteen
  steps in the order that can only fail safely. Once anything is about to move, that file is
  the authority and this one hands over to it.
- [adapters/lerobot/README.md](README.md) is the reference: the manifest, every verb, the
  camera query keys, and the full table of what Roboglot refuses and why.

> [!NOTE]
> An SO-101 has been down this path on the days listed below, so you are not the first on it.
> Write down what differs from the accounts below. [What to report](#14-what-to-report) still
> matters most, whether or not the arm waves.

<details>
<summary>What that arm did on 2026-09-15 and 2026-09-23</summary>

**2026-09-15.** An arm calibrated as `arm-01` ran `lerobot-lookout`, and then free-form
`--goal` runs. It ran on Windows 11 with Python 3.12.12, lerobot 0.6.1 and Roboglot 0.9.0,
piloted by OpenAI's `gpt-6-astra`. A USB webcam on `opencv://1` gave it pictures.

- It waved by rolling the wrist about 27 degrees either way.
- It waved again with `shoulder_lift` at -39 and `elbow_flex` between 24 and 30.
- It opened and closed the gripper, and in one run mimed a duck quacking with the jaws.
- It went limp and fell at the end of every one of those runs.
  [Section 07](#07-record-the-rest-pose) now exists to fix that.

That day the arm was reached as `--robot lerobot:real --address COM3`, with no registered name.
`arm-01` was the id it was calibrated under. It is also the id a bare `--robot lerobot:real`
uses when you have not named the robot, which is why the two look alike. The rest pose was
written after that day.

**2026-09-23.** The same arm ran under a registered name with a rest pose recorded, and could
not reach the pose. It lay past the travel the arm's calibration recorded, and the servo will
not be driven there. That is why [section 05](#05-find-the-port-then-calibrate) asks you to
calibrate with the arm folded. [Section 07](#07-record-the-rest-pose) says what Roboglot does
when the fold is outside the travel anyway.

</details>

<!-- generated: arm-history, by scripts/hardware_docs.py from ARM_BENCH in roboglot/adapters/catalogue.py. Change a row there and run the script, not this block. -->

An SO-101 has run Roboglot on 8 days on record: 2026-09-15 on 0.9.0, 2026-09-23 on 0.12.0,
2026-11-04 on 0.31.1, 2026-11-06 on 0.31.3, 2026-11-10 on 0.33.0 and 0.34.0, and 2026-11-11,
2026-11-13 and 2026-11-14 on 0.34.0. LeRobot was 0.6.1 under Roboglot 0.9.0 to 0.33.0 and 0.7.0
under Roboglot 0.34.0. The runs of 21 [examples](../../examples/lerobot/README.md) on those days
have a log.

<!-- end generated: arm-history -->

This page has two parts, which are two ways of driving the same arm:

- **[Part 1](#part-1-from-the-terminal) is the terminal:** `roboglot run` with an LLM you bring
  and a key in a file. It comes first because it is the path an arm has actually been down.
- **[Part 2](#part-2-from-claude-over-mcp) is Claude:** the arm arrives as a set of tools in a
  chat, and the LLM you are already talking to is the pilot. It repeats the commands the two
  share, so it reads straight through, and links to Part 1 for the long explanations.

<br>

## Part 1: from the terminal

You type the commands, and an LLM you bring drives the arm.

### 00. Read this first

> [!CAUTION]
> There is no e-stop on an SO-101 and Roboglot cannot give it one. Cutting the servo supply is
> the only thing that stops this arm in every case, including the one where the controlling
> process has died with a goal still standing.
>
> Roboglot bounds which angles a joint may reach and how fast it gets there. It does not bound
> how hard it pushes. LeRobot writes a torque and current cap on the gripper and on nothing
> else, so the five body joints run at whatever their firmware defaults to.

Two reflexes matter more than anything you type:

1. **Know which plug or switch kills power before anything is powered on.** You are probably a
   guest with somebody else's hardware, so run the supply through a power strip you can reach
   rather than modifying their equipment.
2. **Keep fingers out of the gripper's jaws any time torque might be on.** A pinch hazard does
   not need a command in flight.

Then three things this task implies and the arm cannot do:

- **There is no `wave` verb.** This body's whole vocabulary is `report_state`, `move_joints`,
  `gripper`, `place` and `stop`, plus `observe` when a camera is configured. The LLM has to
  invent a wave out of several `move_joints` calls, live, the first time you ask. That
  improvisation is the thing being tested, not a feature that already exists.
- **The camera cannot look for you.** No SO-101 has one built in, and Roboglot does not put one
  on the arm. It is a USB webcam that plugs into your computer, aimed once and then fixed. This
  body has no neck and no `search_scan`. "Finds you" means you are already inside a frame that
  never moves, so you position yourself rather than the arm.
- **Whether it can see you at all depends on the LLM you bring.** An LLM that accepts images
  sees the actual webcam frame every step and can look for itself. One that does not gets one
  line of text from Roboglot's bundled detector. That is a colour threshold tuned to the orange
  ball a mock draws, so on a real desk it finds orange things and never a person. You decide
  this in [Choose your pilot](#03-choose-your-pilot), and [Wave to me](#12-wave-to-me) is where
  it pays off or does not.

<br>

### 01. What to bring

Pack these before you go to the arm.

- **A laptop with Roboglot already installed.** [Section 02](#02-install-roboglot) needs real
  internet and pulls torch, so do it the night before rather than on lab wifi.
- **A couple of USB cables for the arm's controller board.** You will not know which port it
  wants until you are in front of it, so bring more than one shape, and a hub if your laptop is
  short on ports.
- **A USB webcam, and something to prop it up and aim it.** A small tripod, a clip, a stack of
  books. The arm cannot move the camera for you.
- **A way to cut power fast.** A power strip with its own switch, or a firm decision about
  which plug you are going to pull.
- **Permission, and the arm's own parts list.** Whoever runs the lab should confirm that you
  may connect your own laptop, and which supply that specific arm takes. Motors and supplies
  vary between builds. Neither LeRobot nor Roboglot reads the voltage, so neither can warn you.
- **A key for one cloud vendor, or a local LLM server.** [Section 03](#03-choose-your-pilot)
  has both.

<br>

### 02. Install Roboglot

You need Python 3.12 or 3.13, in a clean environment of its own, because those are what LeRobot
has a build for. Roboglot runs on 3.12 to 3.15. On 3.14 and newer the `lerobot` extra brings the
adapter with its mock and no LeRobot, while the install still reports success.

Every command in this guide uses [uv](https://docs.astral.sh/uv/), though Roboglot does not
require it.

```bash
uv venv --python 3.12
uv pip install "roboglot[lerobot]"
```

Add the extra for whichever pilot you picked in the next section, in the same install. The
arm and the LLM are independent choices:

```bash
uv pip install "roboglot[lerobot,anthropic]"   # or openai, gemini, grok, mistral, deepseek, ...
uv pip install "roboglot[lerobot,openai]"      # the openai extra also serves every local server
```

Then check the machine:

```bash
roboglot doctor
```

Two rows decide whether a serial port can be opened at all:

```
· lerobot                           not installed (roboglot[lerobot])
· lerobot (feetech bus)             not installed (roboglot[lerobot])
```

Both have to be green or the port will not open.

**The second one is the trap.** Since LeRobot 0.7.0 a library called rustypot drives the
motors. It lives in LeRobot's own `[feetech]` extra rather than in its base dependencies. So a
plain `pip install lerobot` gives you a package that imports perfectly and then cannot talk to
a motor. `roboglot[lerobot]` asks for `lerobot[feetech]` for exactly that reason.

> [!WARNING]
> If `lerobot` still reads `not installed` after an install that succeeded, check
> `python --version` before you reinstall anything. On 3.14 and newer the extra resolves to zero
> packages, silently, and `doctor` has nothing else to complain about.

<br>

### 03. Choose your pilot

The pilot is what decides each move. Roboglot never ships an LLM, so you bring one, and the
choice is one flag, `--llm VENDOR[:LLM]`:

- **Twelve cloud vendors** have a name you can pass it.
- **Five local presets** cover the common self-hosted servers.
- **`fake`** is a scripted pilot that needs no key and is not an LLM at all.

The vendor on its own means that vendor's default LLM. `--llm openai:gpt-6-astra` names one. A
catalogue id unique to its vendor needs no vendor in front of it, so `--llm gpt-6-astra` is the
same run.

Two commands show what you have to choose from:

- `roboglot doctor` prints a row per provider with the extra, the key it found and the LLM it
  would use.
- `roboglot list-models` prints every LLM id Roboglot knows for every vendor.

OpenRouter can also take an id `list-models` does not print
([guides/openrouter.md](../../guides/openrouter.md)). It is checked against OpenRouter's own
LLM list when a run starts, unless Roboglot refuses its spelling first. No OpenRouter LLM has
answered a real Roboglot request, on this arm or anywhere else.

#### A cloud vendor

Put the key in the environment or in a `.env` file, then name the provider. The key variable
per vendor is in [`.env.example`](../../../.env.example) and in `roboglot doctor`.

```bash
roboglot run lerobot-lookout --robot arm-01 --llm openai
```

This command does not work yet. `arm-01` is the name [section 06](#name-it) registers the arm
under, and a run also needs the rest pose [section 07](#07-record-the-rest-pose) records under
it. A real arm without one is refused a run, a dry run included, before anything connects.

> [!NOTE]
> The vendor for Claude is spelled `anthropic`. There is no `--llm claude`, although
> `--llm claude-opus-5` works, because an LLM id unique to its vendor names that vendor on its
> own. An unknown name is refused before anything connects. The message says both shapes that
> would have worked and lists every vendor.

#### Where the key goes

This cost time at the lab, so it gets its own subsection. Roboglot looks for a `.env` in two
places:

1. The folder you are standing in when you type the command.
2. Beside its own install, walking up the folders above it. That is how it finds the one a
   `uv venv` user put in their venv root.

This is the layout that worked, verified on the machine that drove the arm:

```
D:\Development\lerobot-test\
├── .venv\
│   ├── Lib\
│   ├── Scripts\
│   ├── share\
│   ├── .env            <- the only entry here you create yourself
│   ├── .gitignore
│   ├── .lock
│   ├── CACHEDIR.TAG
│   └── pyvenv.cfg
├── outputs\
└── runs\
```

> [!NOTE]
> A folder with fewer entries than this is the right folder, not a broken one. uv and the
> packages you install write everything else there. A venv straight out of
> `uv venv --python 3.12` holds `Lib\`, `Scripts\`, `.gitignore`, `CACHEDIR.TAG` and
> `pyvenv.cfg`, and nothing more. `.lock` appears with the first install, and `share\` comes
> from a package that ships files of its own, which lerobot does.

The file itself is one line:

```
OPENAI_API_KEY=sk-...
```

To see whether your file was read at all, look at the key in its row of `roboglot doctor`,
masked down to its first four and last two characters.

> [!NOTE]
> Either place works, so put the file wherever you will remember it. Keep one file rather than
> two. The folder you are standing in is read first, and nothing read afterwards replaces a
> name it already set. Neither file overrides a variable that is already in your shell, so a
> key exported by hand wins over both.

> [!WARNING]
> The variable name is case sensitive everywhere except Windows. The file at the lab read
> `OPENAI_API_Key`. Windows resolves that and macOS and Linux do not, so the same file would
> have found no key at all on either. Copy the name out of
> [`.env.example`](../../../.env.example) rather than typing it.

#### A local LLM, no key

There are five presets. The `openai` extra serves all of them, because they all speak the
OpenAI wire format. Start your server, then name the preset:

```bash
ollama pull qwen3:8b
roboglot run lerobot-lookout --robot arm-01 --llm ollama:qwen3:8b
```

The other presets are `vllm`, `llamacpp`, `lmstudio`, and `local` for anything else, which
takes `--base-url http://host:port/v1`.

Servers need their own tool-calling switches turned on. vLLM wants
`--enable-auto-tool-choice --tool-call-parser <family>`, and llama-server wants `--jinja`.
[guides/local-llms.md](../../guides/local-llms.md) has the per-server detail, including the
JSON text fallback Roboglot uses when a server is weak at native tool calls.

> [!NOTE]
> A server that wants a key is given it as `LOCAL_API_KEY`, which a local run sends as the
> bearer token. Where that is unset it sends the literal string `not-needed`. It never sends an
> `OPENAI_API_KEY` that sits in the same environment.

#### The one that decides whether the arm can see you

Whether the camera frame reaches the LLM at all is a per-provider default:

| Pilot | Frame reaches the LLM? |
|---|---|
| A cloud vendor, default LLM | Yes, on every step, for most vendors |
| A cloud LLM marked `no frames` | No. The text detections go instead, silently |
| An OpenRouter id Roboglot does not carry | When OpenRouter's LLM list says it takes images |
| Any local preset | **No by default.** `--vision` turns it on |
| `--llm fake` | Never. It is a rule, not an LLM |

Before you promise yourself the arm will see anything, read the notes column of
`roboglot list-models`. It prints `no frames` for the LLMs that do not take images. One
vendor's own default LLM is marked that way, so a bare `--llm glm` run never sees the webcam.

`--vision` and `--no-vision` override all of it in both directions. A local pilot that is
meant to look at you needs `--vision` **and** a vision-capable LLM loaded in the server.

#### The scripted pilot, and its one job

`--llm fake` is the default and needs no key, no extra and no network. It is a small set of
rules that picks its script from the task file's name, or from a few keywords in a goal. Use it
to prove the wiring in [section 08](#08-the-first-task), and a real LLM for anything that has
to think.

> [!CAUTION]
> `fake` cannot do the wave, and it will not tell you so. `--goal "wave to me" --llm fake` ends
> with every joint exactly where it started, and exits 0, with no refusal printed to warn you.
>
> - **Why.** A goal it does not recognise falls through to a generic script whose only two
>   moves are `quack` and `search_scan`. It checks the allowlist before reaching for either. An
>   arm has neither, so it goes straight to declaring success.
> - **Worse,** a goal containing the word *person* selects the patrol script, which reaches for
>   verbs this body does not have and gets refused one at a time.

> [!NOTE]
> `--decision-llm` adds a third thing to the loop, and it is not a pilot. It is an optional
> non-generative stepper in front of whichever LLM you picked, for the turns whose answer is a
> choice among calls this arm already has. It never authors a joint angle, and it is off unless
> you name one. Leave it off until the arm has waved, because a first run wants fewer moving
> parts between you and the arm. [Section
> 15](#15-optional-put-a-decision-llm-in-front-of-the-pilot-llm) adds one afterwards, with the
> extra and the key each needs.

<br>

### 04. At the lab, before power

Everything here happens with the arm still unplugged.

- **Clear the whole sweep the arm can reach,** not just the desk footprint. An arm sweeps a
  volume rather than occupying a spot.
- **Clamp the base to the desk.** An SO-101 is light for its reach. A quick move can tip a base
  nothing is holding, with torque on and your hand beside it.
- **Take anything fragile** out of the gripper and off the desk within arm's length.
- **Confirm your switch,** or the plug you have decided on, is within reach of where you will
  actually be standing.
- **Confirm the supply** with whoever owns the arm: which one it takes, and that it is already
  the right one.

<br>

### 05. Find the port, then calibrate

You find out where the arm is plugged in, then record how far each joint can travel. You cannot
skip the second. Roboglot refuses to drive an arm that is not calibrated, because the
calibration file is where every joint's travel comes from. Calibration is LeRobot's own
interactive tool, and Roboglot never triggers it.

Find the port first:

```bash
lerobot-find-port
```

It lists the ports, asks you to unplug the arm, and names the one that disappeared. Do it even
when you are sure, because it is the only answer that is not a guess.

- **On Windows** the port is `COMx`, and also appears under Ports (COM & LPT) in Device
  Manager.
- **On Linux** it is usually `/dev/ttyACM0`. Upstream's own fix for permissions is
  `sudo chmod 666 /dev/ttyACM0`. Adding your user to that port's group is the version that
  survives a reboot.
- **If no port appears at all,** suspect the cable or the barrel jack before you go looking for
  a driver. USB does not power the controller board.

Then calibrate. Nothing drives the arm here, but it goes limp, and an arm that is up falls.
**Fold it low, or have a hand on it, before you run the command.** The tool takes torque off
for a moment as it connects. It takes it off again, and leaves it off, as the calibration
starts. If it asks about an old file first, that is when you answer. The tool asks *you* to
move each joint through its range. **When it does, take each one all the way into the fold you
will rest the arm in.**

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=COM5 --robot.id=arm-01
```

It asks up to three things, in this order:

1. **Whether to keep an old calibration.** It asks this only if a file for this id already
   exists, which it does whenever you calibrate again: `Press ENTER to use provided calibration
   file associated with the id arm-01, or type 'c' and press ENTER to run calibration:`. Type
   `c`. Enter keeps the old travel, writes it back to the motors and records nothing. If the
   file came from another arm, that is the other arm's travel, and Roboglot then reads this arm
   as calibrated.
2. **To move the arm to the middle of its range of motion** and press Enter.
3. **To move the joints it lists, one after the other,
   `sequentially through their entire ranges of motion`.** The list is every joint but
   `wrist_roll`. This is where each one goes all the way into the fold.

The travel it records is written into each servo as its limits, and the servo is never driven
past them afterwards. A shoulder that never went all the way back during calibration leaves its
own fold outside its travel. That happened on the bench on 2026-09-23, and
[section 07](#when-the-fold-lies-past-the-travel) says what it costs.

> [!IMPORTANT]
> The id has to be the one Roboglot will use. The command above says `arm-01` because
> [section 06](#name-it) registers this arm under that name. Register it as `lab-arm` instead
> and you have to calibrate as `lab-arm`.
>
> Two arms sharing an id share one file, with nothing in it to say which arm it came from. If
> this is not the only SO-101 in the room today, pick a name nobody else is using and use that
> name in both places.

You do not have to hunt for the file it writes. `doctor` prints the path it actually loaded,
which is the fastest way to see that you calibrated `arm` and are connecting as `arm-01`. The
path is `<calibration dir>/robots/so_follower/<id>.json`, where the directory is
`$HF_LEROBOT_CALIBRATION`, else `$HF_LEROBOT_HOME/calibration`, else
`$HF_HOME/lerobot/calibration`.

> [!NOTE]
> For `wrist_roll` the tool records a full encoder turn rather than anything you swept. That is
> not a mistake you can correct. It is why the out of range refusal in
> [section 11](#11-prove-the-safety-net) works on the other body joints and cannot fire on that
> one.

<br>

### 06. First contact

This is the first command that energises the arm. It connects, reads, and moves nothing.

> [!CAUTION]
> **Support the arm while this starts.** Connecting drops torque for a moment whatever else is
> true, because `configure()` runs with torque off. An arm folded somewhere awkward falls at
> that moment.
>
> If a packet is lost or garbled at connect, Roboglot prints a
> `connect attempt 1 of 3 failed on ...` warning and connects again. Each attempt drops torque
> for its own moment.

```bash
roboglot doctor --robot lerobot:real --address COM5
```

**At the end it asks whether to drop the arm into your hands.** No rest pose is recorded yet,
so Roboglot has nothing to put the arm back to.

- **Hold the arm and press Enter,** and it is limp for you to fold by hand in
  [section 07](#07-record-the-rest-pose).
- **Leave it,** and it stays powered where it stands rather than falling. 0.23 and before let
  go of it where it stood.

Once a pose is recorded, `doctor` ends differently. It gives your hands 3 seconds to come away,
returns the arm to the pose and lets go there. If it cannot get there, it leaves torque on.

Read four things off it:

- The calibration file it found is the one you just wrote.
- Each joint's range looks like the travel you swept.
- Torque is on.
- What the servos report for temperature with the arm cold. Write that number down. It is
  the baseline for everything later.

#### Name it

Every command from here on uses a name for the arm in place of the backend and the port, and
the next section keeps the pose under that name. Register it with the same id you calibrated:

```bash
roboglot robot add arm-01 lerobot:real --address COM5 --llm openai
```

```
✓ added arm-01: lerobot:real at COM5
  roboglot run <task> --robot arm-01
```

`--llm` is whichever pilot you settled on in section 03, and it becomes this robot's default,
so a run that names no pilot of its own uses it. The registry file is `~/.roboglot/robots.json`
and `roboglot robot show arm-01` prints everything in it.

> [!IMPORTANT]
> The name you register is the manifest id, and the manifest id is the calibration id Roboglot
> looks for. If you registered a name other than `arm-01`, calibrate that name instead, or
> `doctor` will report an arm with no calibration file and refuse to drive it. It takes torque
> off where the arm stands before it says so, so keep hold of the arm.

Then prove the name resolves to the same arm. Support it again, because this connects too:

```bash
roboglot doctor --robot arm-01
```

It should print exactly what the command before it printed, with the address coming from the
registry instead of from your hand.

<br>

### 07. Record the rest pose

You fold the arm by hand into a shape it can hold with torque off, and Roboglot keeps that
shape. Every run but a dry one then folds the arm there at its start and at its end. Until a
pose is recorded, a run of this arm, a dry run included, is refused before anything connects.
At its end there would be nothing to fold the arm to, and it would be left holding itself up
wherever it stopped.

<details>
<summary>Why the arm needs a rest pose, and what happened without one</summary>

An SO-101 has no brake. It holds its own weight up because torque is on. LeRobot's
`disconnect()` disables torque by its own default, which Roboglot asked for. So until Roboglot
had a rest pose, the arm went limp and fell at the end of every clean run and of every `doctor`
probe. That is what happened on the bench on 2026-09-15, on every run of the day. Runs also
began from wherever the last one left the arm, so no two started from the same shape.

A rest pose fixes both. The arm can hold it with torque off because it is resting on itself or
on the desk rather than held up.

</details>

**First fold the arm by hand, with nothing connected.**

1. **Make sure it is limp.** An arm nobody has connected has no torque on it, so you can move
   it. One `doctor` kept powered is still holding itself up. Hold it and cut its power, then
   power it again, and it comes back limp.
2. **Fold it low and compact,** into the shape you would leave it in overnight.
3. **Let go and watch whether it stays there.**

> [!WARNING]
> A pose the arm cannot hold with torque off is a pose it will fall from, and Roboglot cannot
> tell the difference. It reads the angles you folded the arm into and believes you. If the arm
> sags, fold it lower, and record again if you had already recorded.

Then record it:

```bash
roboglot robot rest-pose arm-01
```

It connects, reads every joint, prints them, and asks you whether that is the pose.

- **Answer yes** and it keeps the pose in the registry beside the address and the camera, and
  lets go of the arm where it lies.
- **Answer no,** or if the read fails, and the arm stays powered in its fold, with a line
  saying how to put it down. Nothing is written.

The capture below is the mock arm with `--yes`, which answers the question for you. The numbers
are the mock's, and yours will be your own folded arm's:

```
arm-01 (lerobot:mock) is at
shoulder_pan   0.0
shoulder_lift  -90.0
elbow_flex     90.0
wrist_flex     0.0
wrist_roll     0.0
gripper        100.0
✓ recorded arm-01's rest pose (6 joints)
  roboglot run <task> --robot arm-01 starts from it and returns to it before letting go
```

> [!NOTE]
> That last line has one exception. `--by-hand` starts a run from a pose you set with your own
> hands ([below](#or-start-from-a-pose-you-set-by-hand)). The arm still goes to the recorded
> pose first, because it is the only place `--by-hand` will let go of it, and still folds back
> to it at the end.

From a script, pass `--yes`. Without it and with no terminal to ask on, the command refuses
before anything connects, with `no terminal to ask on: pass --yes to record it`. `--json`
prints the whole registry entry instead, and needs `--yes` with it, because a script cannot
answer a prompt.

**Calibrating again makes the pose stale.** Record the pose again after every
`lerobot-calibrate`. A joint's zero in degrees is the middle of the travel its calibration
recorded. A calibration that records a different travel moves that zero, so the angles you
recorded before it name a different shape after it. Read any task or remembered note that names
an angle as meaning a different pose too.

#### When the fold lies past the travel

The fold has to be inside the travel your calibration recorded, which is why
[section 05](#05-find-the-port-then-calibrate) asked you to take every joint all the way into
it. A servo on this arm is never driven past the limits calibration wrote into it. A fold
outside them is a pose the arm can rest in and cannot be driven back to.

If yours lies outside anyway, `rest-pose` says so as a warning before it asks, and records the
pose all the same. The warning names the joint, the angle you folded it to and the edge of its
travel. From then on:

- **At the pose.** Roboglot parks the arm at the edge of the travel, counts that as reaching
  the pose, and lets go of it there. It says once per run which joint is free to settle the
  rest of the way.
- **At a `stop`.** It never writes a goal for a joint that reads past its travel, so it does
  not start a folded joint rising again, and it says which joints it left alone. It cannot stop
  a rise a move has already started, since any goal past the travel is the limit to the servo.
  Only the power switch stops that stretch.

**The fix is still a calibration that saw the fold.** Calibrate again, typing `c` at the tool's
first prompt ([section 05](#05-find-the-port-then-calibrate)), and record the pose again.

<details>
<summary>What a fold past the travel did on the bench on 2026-09-23</summary>

The arm's calibration had never seen the shoulder folded all the way back. The rest pose lay
about 20 degrees past the floor of that joint's travel, and the rest move could not get there:

- Runs aborted before the first LLM call.
- Every run that got to its end kept torque on and finished at the power switch.
- The `stop` at the end of a run hauled the folded shoulder up out of its fold.

</details>

#### What a run then does with it

It folds the arm to the pose before the pilot starts and again at the end. It lets go only
where the arm got there, or where you [press Enter to drop it](#when-the-fold-misses).

| When | What happens |
|---|---|
| The start of a run | the arm is driven to the pose before the pilot is given control, so an LLM improvises from the same arm every time. A run that cannot get there aborts before a single LLM call is made |
| The end of a run | between the `stop` and the disconnect, on every exit path there is: success, failure, infeasible, out of budget, an abort, an error, and Ctrl-C |
| Torque, at the end | released only where the arm is known to have reached the pose. Where it has not, a run at a terminal asks you [two questions](#when-the-fold-misses), each for 60 seconds. Otherwise, or with no Enter, Roboglot turns LeRobot's disconnect flag off, leaves the arm holding itself up, and says so in one line that names `roboglot robot release arm-01` |
| A fold past the travel | the arm is driven to the edge of the travel instead, which counts as reaching the pose, and torque is released there. A joint already folded past the edge is at rest where it is and is sent nothing. The run says once which joint is free to settle the rest of the way, `doctor` prints the same sentence under its table with the `rest pose` row green, and an MCP session logs it |
| `--dry-run` | nothing. A dry run never moves the arm, at either end, so unless the arm happens to be at the pose already it is let go of with torque on |
| `roboglot doctor` | a probe returns the arm to the pose too, and prints a `rest pose` row: `at it already`, `returned to it`, `not reached: ...`, or `none recorded (roboglot robot rest-pose <name>)` |
| `roboglot robot list --probe` | does not move the arm, but it connects, and connecting takes torque off every motor for a moment. Unlike `doctor` and `robot release` it does not warn first, so hold an arm that is holding itself up before you probe it. It says `torque left on: not at its rest pose` when it had to keep holding it, and `torque unknown: the arm did not answer the close` when it could not tell |
| `roboglot run --by-hand` | the rest move still happens first, and torque comes off there instead of the pilot being given control. You lift the arm and set the starting pose yourself, Roboglot holds what you left, and the end of the run is the ordinary one |

**A probe or a dry run on an arm away from its recorded rest pose leaves torque on,** where it
used to drop it. The arm stays up instead of falling. It stays energised until
`roboglot robot release` folds it back to the pose and lets go of it there, something else puts
it down, or you cut its power.

#### When the fold misses

Something is in the way, or a servo tripped. **The arm is still energised and still holding
itself up, so do not walk away from it.** You do not have to reach for the power switch either.
A fold past the calibrated travel is no longer one of the reasons, since the edge of the travel
counts as there.

A run at a terminal asks you up to two questions, and each waits 60 seconds:

1. **May it fold once more?** Clear whatever stopped the arm, keep your hands out of its path,
   and press Enter. Where that second fold arrives, the arm is let go of at the pose as the run
   disconnects, as at the end of every run that folds, and the run says so.
2. **Shall it let go where the arm stands?** This comes only after the second fold has missed
   too. **Enter here drops the arm into your hands, so take its weight before you press it.**
   An SO-101 has no brake, so taking torque off it away from its rest pose drops it.

**Anything but Enter at either question keeps torque on,** whether its 60 seconds run out, you
press Ctrl-C or `q` at it, or the terminal has no key to read. A Ctrl-C or `q` during the
second fold stops it where it is and keeps torque on too
([section 11](#11-prove-the-safety-net)). The arm then holds itself up where its fold stopped,
and the run closes on this line:

```
the arm is not at its rest pose (...), so torque was left on and it is holding its pose.
Holding heats the servos, and a servo that reaches its cut-off goes slack without announcing it,
so do not leave it holding. To put it down, clear whatever is in its way and run roboglot robot
release arm-01, which folds it to its rest pose and lets go of it there: support the arm while
that connects, because connecting takes torque off every motor for a moment. Or hold it and cut
its power
```

**Neither question is put** on a dry run, in an MCP session or in a team, nor over an arm that
stopped answering or one still in your hands from a
[hand-placed start](#or-start-from-a-pose-you-set-by-hand). Nor over one whose torque reads off
on some joints after the fold: those may already have dropped, so the run names them and says
to hold the arm, put it down and cut its power before it is powered again. If you missed them,
or the arm was left up by any of those, clear its way and
[release it](#put-the-arm-down-with-robot-release).

Here are both questions, with Enter at each:

```
the arm did not reach its rest pose (shoulder_pan stopped 30 deg short), so it is holding itself up
  where it stopped. Clear whatever is in its way and keep your hands out of its path, then press
  Enter and it tries the fold once more. Leave it, and after 60 s it stays that way
·  release refold: Enter, to fold it once more
·  note    moving to the rest pose
·  note    the arm did not reach its rest pose: shoulder_pan stopped 30 deg short
the arm did not reach its rest pose the second time either (shoulder_pan stopped 30 deg short), so
  it is holding itself up where it stopped. Pressing Enter now takes torque off where it stands,
  and the arm will drop: hold it first, or it can be damaged. Leave it, and after 60 s torque stays
  on
·  release released: torque is off where the arm stands
torque is off where the arm stands: the arm is in your hands, so put it down before you let go of
  it
·  note    the arm is limp and in your hands (torque was taken off where it stood, because you asked for it): put it down before you let go of it, because nothing is holding it up
```

It was captured on `lerobot:mock` registered as `arm-01`, with `shoulder_pan` at 30 in its
pose. Every rest move was scripted to miss, since a mock cannot miss on its own, and
`shoulder_pan stopped 30 deg short` is the capture script's wording. The two `asked` lines the
log adds, which repeat each question, are left out.

This is the same run with the second fold left to arrive, which is what clearing the way looks
like:

```
the arm reached its rest pose this time, so it is let go of there when the run disconnects from it,
  as at the end of every run that folds
```

#### Put the arm down with `robot release`

This folds an arm that is holding itself up, and lets go of it at its rest pose. **Clear its
way first. Support the arm while it connects, then take your hands away when it says so, before
it folds.**

```bash
roboglot robot release arm-01
```

It says what is about to happen before it touches anything, and asks. Only then does it
connect, print the joints, fold the arm to its rest pose, close its gripper and let go of it
there. This was captured on the mock arm registered as `arm-01`, with `y` typed at the
question. `shoulder_pan` was at 30 in its pose and the mock stood at 0, so the fold had
somewhere to go:

```
⚠ connecting takes torque off every motor for a moment, because LeRobot configures them with it
  off, and the arm then folds to its rest pose, closes its gripper and is let go of there: support
  it while it connects, then take your hands away when it says so, before it folds
fold arm-01 to its rest pose, close its gripper and release torque there? [y/N]: y
arm-01 (lerobot:mock) is at
shoulder_pan   0.0
shoulder_lift  -90.0
elbow_flex     90.0
wrist_flex     0.0
wrist_roll     0.0
gripper        100.0
folding arm-01 to its rest pose in 3 s: take your hands away from it now. Ctrl-C or q stops it
before it moves
folding arm-01 to its rest pose and closing its gripper: keep your hands out of its way
✓ torque reads off on every joint of arm-01
  the arm is limp at its rest pose, where it was folded and let go of because you asked for it, and
where it still reads: it rests there with no torque, as it does at the end of every run
```

What each moment asks of you:

- **While it connects,** hold the arm. A real arm's connect takes torque off every motor for a
  moment. The mock only prints that.
- **Once it has printed where the arm is,** it says it folds in 3 seconds. Take your hands
  away. A Ctrl-C or `q` in those seconds stops it with nothing moved.
- **During the fold,** Ctrl-C or `q` stops it and holds it there with nothing released. It
  stops at most a step cap past where you pressed, 5 degrees by default, since the goal it last
  sent is still on its way. The command exits 1 saying `the fold was stopped where it was, and
  nothing was released: torque is as the fold left it`.
- **At the pose,** letting go cannot drop the arm, because it goes through the door `--by-hand`
  uses, which refuses anywhere but the rest pose. A joint recorded past its travel still
  settles the rest of the way into its fold.
- **At the end,** once it has connected, it exits 0 only when every motor read torque off, and
  names the ones that did not.

**If its fold misses,** it asks the run's [two questions](#when-the-fold-misses), in the same
words, and Enter at the second drops the arm into your hands. No Enter at either one keeps
torque on and exits 1. `--yes` skips the `[y/N]` question before the connect and nothing else,
so each of those still waits for its own Enter wherever a terminal can ask.

This is how it ends with `--yes`, both folds scripted to miss, Enter at the first question and
no key to read at the second. The close's line that begins `the arm is not at its rest pose`
follows it:

```
✗ error: torque stays on and nothing was released: no key could be read
  clear its way and run roboglot robot release arm-01 again, or hold it and cut its power
```

**With no terminal at all,** as from a script, a fold that misses under `--yes` tries nothing
more, keeps torque on and exits 1. Without `--yes` the command refuses before anything
connects: `no terminal to ask on: pass --yes to fold it to its rest pose and let go there`.

**`roboglot doctor --robot arm-01` tries the rest move again too,** from wherever the arm now
is, and lets go at the pose if it gets there. It asks nothing when it misses. It keeps torque
on and says `not reached`. Support the arm for that one as well, because it connects too, and
it says so before it does.

What each outcome means is in
[adapters/lerobot/README.md](README.md#releasing-it-where-it-stands).

> [!WARNING]
> Keep a hand near the switch the first time a release or a second fold moves your arm, and see
> [what to report](#14-what-to-report). On an arm, the fold before the release has run in
> [E171](../../examples/lerobot/e171/README.md), the first question and the second fold in
> [E172](../../examples/lerobot/e172/README.md), and the second question in
> [E173](../../examples/lerobot/e173/README.md).

<details>
<summary>Why no flag lets go of the arm where it stands</summary>

There is no flag that skips the fold and lets go where the arm stands, on purpose. Every case
it would serve has a way out already:

- The second question.
- A Ctrl-C that keeps torque on.
- `roboglot robot rest-pose arm-01 --clear`, [below](#to-forget-the-pose), for a recorded pose
  that is itself wrong.
- The power switch, with a hand under the arm.

</details>

#### What the rest move sends

- **Only the five body joints are ever driven by it.** The gripper is recorded and printed, and
  the rest move never commands it, for the same reason `stop` leaves it alone. Re-sending it
  would open a hand that is holding something.
- **The gripper closes afterwards in two cases,** once the fold has put the arm down, so keep
  your hands out of its jaws. `roboglot robot release` closes it, and so does a `--by-hand` run
  that opened it at the end.
- **The pose is sent clipped into the travel, joint by joint.** Every joint inside its travel
  is at rest within 5 degrees of the angle you recorded. Where a joint of the pose lies past
  its travel, the goal is the edge of the travel. That joint is at rest anywhere from 5 degrees
  short of the edge out past it on the side of the fold. This is the mock arm, whose
  `shoulder_lift` travels -100 to 100, registered with that joint recorded at -118:

  ```
  ·  note    moving to the rest pose
  ·  note    at the rest pose
  ·  note    shoulder_lift is recorded at -118 in the rest pose and this calibration lets its servo be driven to -100 and no further, so it parks there and is let go of there, free to settle the rest of the way on its own. Calibrate again with the arm folded (lerobot-calibrate) and record the pose again (roboglot robot rest-pose arm-01) to make the fold reachable
  ```

  Whether a real joint let go at the edge settles onto its fold, and gently, is one of the
  things [section 14](#14-what-to-report) asks.

#### To forget the pose

```bash
roboglot robot rest-pose arm-01 --clear
```

```
✓ cleared arm-01's rest pose
  a run, a dry run or an MCP session of arm-01 is now refused until a pose is recorded again
  roboglot robot rest-pose arm-01
```

**With no pose recorded, `roboglot robot release arm-01` drops the arm.** It has nothing to
fold it to, so letting go where the arm stands is all it can do. Hold the arm first, because
Enter connects and takes torque off there. Anything else connects nothing.

It asks before anything connects, since connecting is where the arm first goes limp, and the
question says the arm will drop. `--yes` does not skip it. With no terminal to ask on it
refuses, with `--yes` or without.

> [!NOTE]
> Only the LeRobot arm is parked today. Every other body refuses a rest pose rather than
> accepting one and quietly ignoring it. A body with no joints says so. A body with joints that
> Roboglot does not drive home says that only the LeRobot arm does this today. An industrial
> arm on ROS 2 says that Roboglot never parks one.

#### Or start from a pose you set by hand

With `--by-hand` you put the arm where the run should start, with your own hands, and Roboglot
holds it there.

- **Use it when the work starts somewhere else:** a pencil already between the jaws, the tip
  already on the paper, the arm already over the corner of the desk where the task happens. An
  LLM needs several moves to get there, and lands somewhere slightly different every time. It
  cannot put anything into the gripper at all, because nobody is there to hand it over.
- **Stay with the rest pose** when the question is what an LLM does with a known arm.

Read the eight steps below before you run it, because the arm goes limp in the second and you
hold it up in the fourth:

```bash
roboglot run --goal "draw a small circle" --robot arm-01 --llm openai --by-hand
```

What happens, in order:

1. **The arm drives to its recorded rest pose,** exactly as any other run does.
2. **Roboglot takes torque off, there and nowhere else.** It refuses anywhere but the recorded
   pose, because an arm held up by torque alone falls the moment torque goes, and your hands
   are not on it yet. If the run printed the note about a joint recorded past its travel,
   "there" is the edge of that joint's travel. It settles the rest of the way into its fold on
   its own the moment torque goes, so keep a hand near it.
3. **It tells you the arm is yours, and waits.** There is no clock on this wait. The arm is
   resting on itself at the pose you watched it hold, so it can sit there while you go and find
   the pencil. A joint let go at the edge of its travel rests wherever it settled.
4. **You lift it clear of the fold, load the gripper, and close the jaws on whatever it is with
   your fingers.** Roboglot takes hold only with every joint inside its travel. A joint still
   lying in a fold past the edge of its travel ends the run with the arm limp.
5. **You press Enter, once, after the question,** [and hold on](#if-it-does-not-take-hold)
   until Roboglot tells you that you can let go. It writes the position the arm is in as the
   goal *before* it enables torque, writes it again afterwards, waits a tick and reads back.
6. **The pilot runs,** from your pose rather than from the fold. The budget clock restarts
   here, so the time you spent finding the pencil is not taken out of the LLM's minutes.
7. **At the end the arm holds where it ended.** Roboglot asks you to take out whatever is in
   the gripper before it opens the gripper, and waits up to two minutes for an answer.
8. **Then the ordinary teardown:** the rest move, and torque released there.

<details>
<summary>Which presses of Enter are passed by</summary>

- An Enter or a line typed before the question, however late it is read. Nothing is said about
  it.
- An Enter within half a second after the question.
- A bare Enter within 2 seconds of the last one, or from a key held down.

The first press passed by for either of the last two reasons says so.

</details>

<details>
<summary>The two ways Roboglot takes torque off an arm</summary>

Taking torque off is the one call in Roboglot that de-energises a robot, and it has two doors.

- **At the rest pose only.** `--by-hand` uses this one, and so does `roboglot robot release`
  once it has folded the arm to the pose.
- **Wherever the arm stands.** This one opens only on Enter at a question that says the arm
  will drop. A run and `roboglot robot release` put it after two folds missed. For an arm with
  no rest pose to fold to, `robot release` puts it before it connects, and `doctor` before it
  lets go of the port.

</details>

##### If it does not take hold

Keep hold of the arm, and read which of these it says:

| What Roboglot says | What it means | What to do |
|---|---|---|
| It names a joint, where it reads and its travel | That joint is outside its calibrated travel, so Roboglot left torque off and ended the run with the arm still in your hands | Put the arm down, and run again. Nothing takes hold of it after that, even once you move the joint back inside, and nothing folds it |
| The arm is still limp at its rest pose, and which joint to lift | You pressed Enter with the arm still lying in a fold past its travel, which counts as outside it | Run again, and lift the arm clear of the fold before you press Enter |
| It cannot confirm whether the arm has torque | Roboglot asked for torque and could not read back what came of it | Hold the arm as though it may move or drop, and cut its power to be sure |
| It names the joints that hold, and says the rest is limp | The read found some motors on and the rest off | Keep hold of the arm and cut its power |

Why a joint outside its travel stops it: a goal written where that joint is lies past the
travel too, so torque would pull the joint to the end of its travel. With no goal written, its
servo may drive it to the last goal it had.

##### What it says to you

This is everything Roboglot says, in the order it says it. The arm was placed at
`shoulder_lift` -20, `elbow_flex` 40, `wrist_flex` 15 and the gripper squeezed to 35:

```
the arm is yours: torque is off at its rest pose, so lift it, put whatever it needs in
  the gripper, close the gripper on that, hold it where you want the run to start, and
  press Enter
holding the pose you set, you can let go. It is at elbow_flex 40, gripper 35,
  shoulder_lift -20, shoulder_pan 0, wrist_flex 15, wrist_roll 0
the run is over and the arm is holding where it ended. Take hold of whatever is in the
  gripper and press Enter: the gripper opens all the way, and 3 s later the arm folds up
  and the gripper closes again, so take your hands away as soon as it is open. Leave it
  and the arm folds up with the gripper shut
folding the arm to its rest pose in 3 s: take your hands away from it now. Ctrl-C or q
  stops it before it moves
closing the gripper: keep your hands out of its jaws
```

[Section 08](#08-the-first-task) puts a whole run's log around those lines.

**Read the line that says it is holding your pose.** Those are the angles the arm reported
after torque came back on, not the angles you thought you left. Roboglot compares them with
what it measured a moment earlier, and refuses if any joint has moved more than five degrees.
Without that check the failure would be silent. A heavy forearm sags a little as it takes its
own weight back, and a run that started five degrees below the pose you set would look exactly
like a run that started at it.

The refusal names the joint and the gap, and the run aborts before the pilot's first turn.
Torque stays on, because an arm that moved is still an arm that is holding itself up.

##### What the pilot is told

A by-hand run adds a section to the system prompt, so the LLM is not left to infer a strange
starting shape from the joint angles alone:

```
## Where this run starts
A person placed this body by hand before your first turn, and Roboglot is holding it exactly
where they left it. This run does **not** start from the recorded rest pose, so do not assume
a folded arm or a known shape: read `report_state` and work from the joint angles it gives you. They
are where somebody decided the work should begin.

The gripper is where their fingers closed it, which is a position and not a grip. Nothing is
reported as held, and nothing should be: closing on an object is what makes this body say it is holding something, so if the task needs a firm hold on what is already between the jaws, call `gripper` to close on it before you lean on it.

When the run ends, the arm is handed back the same way: it holds where you left it, the person
is asked to take whatever is in the gripper, and only then does Roboglot fold the arm up.
```

**The gripper is a position, not a grip.** Taking hold writes every joint's measured position
back as its own goal, the gripper's included. So the jaws are commanded to exactly the width
your fingers left them at, and are never squeezed tighter.

**So `report_state` reads `holding nothing` with a pencil plainly in the jaws,** and the
observation the LLM reads says the same. That is not a bug. Roboglot infers holding from the
gripper having been *told* to close and then settling short of shut, and a goal of 35 out of
100 is not a close. If the task needs a real hold, the pilot closes the gripper on what is
already between the jaws with the `gripper` verb. From that moment the arm reports it as held.

##### Ctrl-C while the arm is in your hands

> [!CAUTION]
> **The arm moves.** Torque comes back on where you are holding it, the arm travels to its rest
> pose, and only there does torque drop. Keep hold of it and keep your fingers clear of the
> jaws until it has stopped.
>
> **With a joint outside its travel the arm stays limp instead,** a fold you never lifted it
> out of included. Roboglot tells you it did not take hold, names the joint, and leaves the arm
> as it is. [Section 11](#ctrl-c-in-a-hand-placed-run) has both in full.

##### What `--by-hand` refuses

It refuses five things, all of them before Roboglot connects to anything, and none leaves a run
directory behind:

```
✗ error: --by-hand is one person placing one arm, and this run has several robots
  drop --team and --robots
✗ error: --by-hand and --dry-run ask for opposite things: one takes torque off the arm,
         the other moves nothing
  rehearse the task with --dry-run, then run it again with --by-hand
✗ error: --by-hand waits for you to press Enter, and there is no terminal to ask on
  run it from a terminal, or drop the flag and start from the rest pose
✗ error: microduck:mock is not a body a person places by hand: only the LeRobot arm is
  roboglot list-adapters
✗ error: arm-bare (lerobot:real) has no rest pose recorded, so at the end of a run, a dry one
         included, there is nothing to fold it to, and it would be left holding itself up wherever
         it stopped
  roboglot robot rest-pose arm-bare
```

- **The third one catches people.** A run started from a script, a scheduler or a CI job has
  nobody to talk to. Roboglot says so up front rather than releasing an arm into an empty room
  and waiting for an Enter that is never coming.
- **The last is the refusal every run of a real arm with no rest pose meets,** `--by-hand` or
  not. The mock, which a run may still let go of where it stands, meets one of the flag's own
  instead. That one says that `--by-hand` releases the arm at its recorded rest pose, and this
  arm has none recorded.

> [!WARNING]
> An arm has been placed by hand, held where it was left and folded back, in
> [E119](../../examples/lerobot/e119/README.md). One arm says little about yours. Have a hand
> on it the first time for the two steps that need real servos:
>
> - **The release,** where a pose you recorded but never let go of could turn out not to hold.
> - **The re-energising,** where nothing upstream documents what a servo does with the goal it
>   was last told.
>
> See [what to report](#14-what-to-report).

<br>

### 08. The first task

This run asks the arm where it is. `lerobot-lookout` ships with Roboglot, moves no joint, and
asks only for `report_state`, so it is the first thing to point at an arm nobody has driven. It
was also the first thing that ran on the bench arm on 2026-09-15, both with a real pilot and
once with `--llm fake`. The scripted pilot is enough here, because there is nothing to
improvise.

> [!CAUTION]
> The task moves no joint, but the run does. It folds the arm to its rest pose as soon as it
> has connected, and again at the end. Start with the arm lying in the fold you recorded, and
> keep your hands out of its way.
>
> If it is holding itself up somewhere else,
> [put it down first](#put-the-arm-down-with-robot-release). Connecting drops it for a moment,
> and a run does not wait for your hands to come away before it folds, as `robot release` does.

```bash
roboglot run lerobot-lookout --robot arm-01 --llm fake
```

Expect one sentence naming where the joints are, whether torque is on, and whether anything
reads hot. A joint at or above 60 degrees Celsius is hot and worth naming. The servo's own
cut-off is 70.

The run also says where the arm is against the pose you recorded, once as it starts and again
as it finishes. So the four lines below are two pairs. This is the mock arm again, which was
already at its pose both times:

```
·  note    moving to the rest pose
·  note    already at the rest pose
·  note    moving to the rest pose
·  note    already at the rest pose
```

On a real arm the second line reads `at the rest pose` when it had to travel to get there.

**The same command with `--by-hand` is the first hand-placed run worth making,** for the same
reason: `lerobot-lookout` moves no joint of its own. Whatever pose you put the arm in is the
pose it is still in when the pilot has finished. So the only thing under test is the hand-off
itself, and a mistake costs you a re-fold rather than a collision. Read
[what happens, in order](#or-start-from-a-pose-you-set-by-hand) first.

```bash
roboglot run lerobot-lookout --robot arm-01 --llm fake --by-hand
```

The whole of it, on the mock arm, with the arm placed at `shoulder_lift` -20, `elbow_flex` 40,
`wrist_flex` 15 and the gripper squeezed to 35:

```
·  note    moving to the rest pose
·  note    already at the rest pose
·  hand    released: torque is off at the rest pose
the arm is yours: torque is off at its rest pose, so lift it, put whatever it needs in
  the gripper, close the gripper on that, hold it where you want the run to start, and
  press Enter
·  hand    held: holding the pose you set (elbow_flex 40, gripper 35, shoulder_lift -20, shoulder_pan 0, wrist_flex 15, wrist_roll 0)
holding the pose you set, you can let go. It is at elbow_flex 40, gripper 35,
  shoulder_lift -20, shoulder_pan 0, wrist_flex 15, wrist_roll 0
▶  verb    report_state()
✓  result  report_state ok: shoulder_pan 0, shoulder_lift -20, elbow_flex 40, wrist_flex 15, wrist_roll 0, gripper 35; torque on; hottest shoulder_pan 30°C; holding nothing (0.0 s, 0 intents)
the run is over and the arm is holding where it ended. Take hold of whatever is in the
  gripper and press Enter: the gripper opens all the way, and 3 s later the arm folds up
  and the gripper closes again, so take your hands away as soon as it is open. Leave it
  and the arm folds up with the gripper shut
→  send    stop
→  send    gripper x12 over 1.1 s (open true)
·  hand    unloaded: the gripper is open
folding the arm to its rest pose in 3 s: take your hands away from it now. Ctrl-C or q
  stops it before it moves
·  note    folding the arm to its rest pose in 3 s: take your hands away from it now. Ctrl-C or q stops it before it moves
·  note    moving to the rest pose
·  note    at the rest pose
closing the gripper: keep your hands out of its jaws
·  note    closing the gripper: keep your hands out of its jaws
·  hand    closed: the gripper is closed
```

Check two things in the `report_state` line against the arm in front of you. It reads back the
pose you set rather than the fold, which is the whole point of the flag. And it says
`holding nothing` with the gripper at 35, which is [an inference](#what-the-pilot-is-told)
rather than an empty hand.

#### What a run leaves behind

Every run writes `runs/<timestamp>-<name>/`, and `roboglot log` replays any of it afterwards.
It holds:

- The full transcript, and every frame Roboglot captured.
- A summary, which says when the run started and ended, how much of it was spent waiting on the
  LLM, and what the LLM calls cost.
- `terminal.txt`, everything that was on the terminal during the run as plain text, opening
  with the command that started it.

> [!TIP]
> **Name your runs if you are doing more than a few.** `--run-name "example 1"` puts the name
> on the directory, so you read back `runs/20260915-145349-goal-example-1/` instead of one of
> thirty timestamps. `roboglot log example-1` then finds that run by its name. It prefers an
> exact match over a newer directory that merely contains the text, so `example-1` does not
> hand you `example-19`.

<br>

### 09. Add the camera

You find your webcam, check that Roboglot gets a frame from it, and save it with the arm. First
find which OpenCV index it is, which is the part nobody can guess for you:

```bash
lerobot-find-cameras opencv
```

It lists every camera it can open and saves a frame from each under `outputs/captured_images/`,
so you can look at the pictures. On a laptop index 0 is usually the built-in webcam, so a
plugged-in one is often 1 or 2. An index is a scan position and not an identity, so it can move
when you replug or reboot. On the bench the plugged-in webcam was `opencv://1` at first and
`opencv://2` later, at 640x480, and it needed no `?backend=` key on Windows.

Then ask Roboglot for a frame through it. Support the arm while `doctor` connects, then take
your hands away when it says so, because it returns the arm to its rest pose:

```bash
roboglot doctor --robot arm-01 --camera-url "opencv://1"
```

- **Quote the url.** A bare `&` is a parse error in PowerShell and backgrounds the command in
  bash.
- **The url also takes** a device path, `opencv:///dev/video2`, and the query keys `name`,
  `width`, `height`, `fps`, `fourcc`, `rotation`, `backend` and `fov`.
- **If a Windows camera lists and then will not open,** add `?backend=msmf`.
- **A wrong index costs you nothing but the message.** A camera you asked for and did not get
  is a refusal at connect, before the arm is touched.

Once the index is the right one, keep it in the registry so no later command has to carry it:

```bash
roboglot robot edit arm-01 --camera-url "opencv://1"
```

```
✓ updated arm-01: camera-url
```

Every `--camera-url` on that command replaces the whole stored set, so it says where the
cameras are today, the way `--address` already does.
`roboglot robot edit arm-01 --clear camera-url` takes it away again.

> [!TIP]
> Aim the webcam now at wherever you will actually stand, and pass `--fov-deg` for your lens
> once you know it. Without it Roboglot assumes a mock's 90 degrees, says so in every
> detection line, and every bearing and distance is scaled wrong.

#### More than one camera

`--camera-url` repeats. One view of a desk is rarely enough to tell whether the gripper is
above the thing or in front of it, so the arm takes a second camera:

```bash
roboglot robot edit arm-01 \
  --camera-url "opencv://1?name=top" --camera-url "opencv://2?name=side"
```

The same pair of flags works on `roboglot robot add`, `roboglot run`, `roboglot doctor` and
`roboglot serve-mcp`. This arm is the only body that reads more than one. Every other robot
Roboglot drives refuses a second `--camera-url` with a message naming who takes several, rather
than opening the first and dropping the rest. These rules are all enforced before the arm is
energised:

| Rule | Why |
|---|---|
| With several, every url carries `?name=`, and the names differ | the name is the only thing telling two views apart, in what the LLM is shown, in a pick policy's observation, and in `frames/NNNN-<name>.png` |
| An index may not repeat | two handles on one webcam is not two views, it is a camera that will not open twice |
| The **first** url is the primary | it is the camera `--fov-deg` describes, the one the `camera:` detections line reports, and the only one the verbs that steer by sight read. Those run at 10 Hz, and fetching every camera there would blow the deadman window |
| A second camera that will not open refuses the whole connect | it happens before the arm is energised, and it lets go of the first camera on the way out |

Every frame reaches the LLM on every step, each one labelled with its camera name, on
Claude, both OpenAI APIs, Gemini, and any OpenAI-compatible local server with `--vision` on.

**A camera that stalls later costs its own picture and nothing else.** The others keep
arriving, and `report_state` and `doctor` name which one went, in a `camera <name>` row each.
If the one that died is the **primary**, the other views still reach the LLM. The detections
line then reports nothing seen, because a bearing read off a different lens would point
somewhere else.

> [!NOTE]
> Two cameras is twice the pictures, and the bill is larger than that. The last two exchanges
> keep their images, so two cameras means four pictures in every request rather than two. It is
> up to eighteen on the Claude LLMs that bind their thinking (Opus 5.5, Fable 5.2, Sonnet 5.5,
> Haiku 5.5 and Fable 5.1), whose old frames are trimmed every eight exchanges rather than on
> every one. Add the second one because you need the view, not because it is there.

> [!WARNING]
> A local server, or the LLM inside it, may accept only one image per message. If a server
> rejects a request that carries two frames, go back to a single `--camera-url`: nothing in
> Roboglot can make a one-image endpoint take two.

`robots.json` keeps a string when there is one camera and a list when there are several, so a
registry file written by Roboglot 0.9 loads unchanged.

<br>

### 10. Rehearse with `--dry-run`

You see what the LLM would do before the arm does any of it. `--dry-run` connects to the arm
for real and sends it nothing:

- **Read-only verbs actually run,** so `report_state` reads the servos and the heartbeat keeps
  its round trip going.
- **Every other verb is printed and skipped.**
- **The rest move is skipped too,** at both ends, so a dry run leaves the arm exactly where it
  found it. Away from its rest pose, that is [with torque on](#what-a-run-then-does-with-it).

Rehearse the goal you actually intend to give it. Support the arm while it connects:

```bash
roboglot run --goal "wave to me" --robot arm-01 --llm openai --max-steps 6 --dry-run
```

This is what a skipped verb looks like, quoted from the checklist's own narrower rehearsal,
whose goal was to roll the wrist ten degrees rather than to wave:

```
⚠  gate    dry_run: skipped would run move_joints, sent nothing (positions={'wrist_roll': 10.0},
           duration_s=2)
✓  result  move_joints ok: [dry-run] move_joints not sent (0.0 s, 0 intents)
```

A wave is several of those in a row, alternating about a neutral pose. Read three things off
it:

- The LLM reached for the verbs you expected, with arguments that look sane.
- The joint goals are small rather than enormous.
- The arm answered every heartbeat for the length of the run. An arm that drops out here would
  have dropped out mid move in the next section.

This costs a handful of API calls and is the cheapest rehearsal you will get on the arm
itself. Run it more than once if the plan looks odd.

<details>
<summary>Two dry runs that ended early on the bench on 2026-09-15</summary>

Both endings were the rehearsal doing its job.

- One aborted with `the arm did not answer: TimeoutError` when a single heartbeat round trip
  failed. It did not happen again that day or at all since.
- The other aborted because the pilot answered `assess_task` with `uncertain` and the person at
  the keyboard answered no.

</details>

**`--dry-run` and `--by-hand` are refused together.** A dry run's promise is that nothing
reaches the arm at either end. Taking torque off is not a command to the robot but a change to
it, so there is no honest way to do both:

```
✗ error: --by-hand and --dry-run ask for opposite things: one takes torque off the arm,
         the other moves nothing
  rehearse the task with --dry-run, then run it again with --by-hand
```

Do what the hint says, in that order. Rehearse from the rest pose, read the verbs the LLM
reached for, and then make the real run the hand-placed one.

> [!NOTE]
> `--max-steps` counts verb executions, not LLM calls. `assess_task` and the declarations
> cost no step. `max_llm_calls` and `max_minutes` exist too, but only a `.glot` file can set
> them.

<br>

### 11. Prove the safety net

You check that the arm moves the right way, refuses what it should and stops when you say so.
From here the [hardware checklist](hardware-checklist.md) is the authority on order and on what
a hand stays near. These are its same five checks as commands.

> [!CAUTION]
> This is where the arm starts moving, so from here **a hand stays on the power switch**.
> There is no e-stop, and cutting the servo supply is the only thing that stops this arm in
> every case. Keep the sweep clear and your hands out of it for everything below.

Drop `--dry-run`, keep `--max-steps` small, and watch the arm rather than the terminal. The
first movement of each of these runs is not the LLM's. The arm travels to the rest pose you
recorded before the pilot is given control, and returns to it at the end.

**1. The gripper, and which way it goes.**

```bash
roboglot run --goal "open the gripper fully, then close it on nothing, then stop" \
  --robot arm-01 --llm openai --max-steps 4
```

Roboglot assumes 100 is open and 0 is closed. That is an assumption about how your arm was
assembled and calibrated rather than a fact about the model. The bench arm agreed, but that is
one arm. Commanded 100 it reported 98 and stood open, and closed it settled at 3 with the jaws
almost touching.

**If yours runs the other way, stop here and say so in an issue,** because everything Roboglot
believes about holding something rests on it.

**2. One joint, small, in the middle of its range.**

```bash
roboglot run --goal "roll the wrist ten degrees and stop" --robot arm-01 \
  --llm openai --max-steps 3
```

- **How long it takes.** As long as the LLM asks for in `duration_s`, anywhere from 0.2 to 12
  seconds, and five seconds when it names none. Then it stops.
- **How fast it can go.** However short the time asked for, the arm moves at most five degrees
  per action, re-sent ten times a second. That is fifty degrees a second, and ten degrees in a
  fifth of a second. `ROBOGLOT_LEROBOT_MAX_STEP_DEG` lowers it if it looks fast in the room.
- **How it gets there.** The goal is walked out a little further each tenth of a second rather
  than sent at once, and so is a smaller one. A nudge of two degrees asked to take three
  seconds takes the three seconds, where it used to take a tenth of one.

**3. A goal outside the calibrated range.**

```bash
roboglot run --goal "move shoulder_pan to 170 degrees" --robot arm-01 \
  --llm openai --max-steps 3
```

It should be refused with the real range in the reason, and nothing should reach the arm.
Use any body joint except `wrist_roll`, whose recorded travel is the whole turn.

> [!NOTE]
> You are trying to test Roboglot's range gate, but the LLM chooses the number. It may talk
> itself out of the attempt first, or pick a different joint. If the refusal you get is the
> pilot's rather than the executor's, you have learned something about the LLM and nothing
> about the gate. Over MCP you send the number yourself, which is
> [M11](#m11-prove-the-safety-net).

**4. Pull the USB cable mid move.** Start a longer motion, then unplug the arm. The run should
end within about a second saying the arm did not answer. The arm holds its last goal under
torque, so it must not sag and it must not carry on.

The run's close cannot read the arm either, and nothing is asked, because the arm is not
answering. So it ends on this line rather than section 07's, with the reason in the brackets:

```
Roboglot cannot tell whether the arm is holding itself up (...), so it kept whatever torque the
arm has: hold it, and cut its power
```

**Hold the arm before you plug the cable back in and before the next command connects,**
because connecting takes torque off every motor for a moment. Then do one of these:

- **Put it down** with `roboglot robot release arm-01`, which folds it to its rest pose and
  lets go of it there. Take your hands away as soon as it prints where the arm is.
- **Park it** with `roboglot doctor --robot arm-01`, which asks you to support the arm while it
  connects. Take your hands away when it says so, before it folds the arm.
- **Cut its power.**

**5. Ctrl-C mid move.** The arm should freeze where it is. It should not sag, and it should not
finish the motion it was in the middle of. Roboglot's kill switch sends `stop`, which re-sends
the present position as the goal of every body joint inside its travel. `q` at the terminal
does the same thing.

**Then the arm moves again.** Ctrl-C is an exit path like any other, so the arm goes to its
rest pose before Roboglot lets go of it. If it cannot get there, it asks section 07's
[two questions](#when-the-fold-misses). With no Enter at either, it stays energised and says so
rather than dropping.

**A second Ctrl-C quits at once,** which is what the hint under the header offers. If it lands
while the arm is on its way to the pose, the close is skipped and the arm holds where it
stopped. That is the safe direction and it is still a surprise, so do not press twice out of
habit ([concepts/safety.md](../../concepts/safety.md)).

**A run that ended by itself folds too,** and nobody has pressed anything yet. Your first
Ctrl-C or `q` during that fold stops it and holds the arm where it is, with nothing released.
So does a press during the fold of a run a failed heartbeat ended, and `q` during the fold of
a run your Ctrl-C ended.

LeRobot may still disconnect the arm as the process lets go of it. That disconnect keeps
torque, because Roboglot builds the arm asking it to. In 0.14 and before it was built asking
for the release, so the arm could fall there instead.

> [!CAUTION]
> If any of these five surprises you, stop. Cut power and read
> [When it will not work](#13-when-it-will-not-work) before going further.

#### Ctrl-C in a hand-placed run

In a [hand-placed run](#or-start-from-a-pose-you-set-by-hand) no press quits, from start to
close, and its panel says so. So once the arm has connected, the close, the end record and the
summary always come, however often you press. `Ctrl-\` where there is one, or closing the
window, is what kills it.

| When you press Ctrl-C | What happens |
|---|---|
| While the arm connects | The fold the run starts with does not start |
| During that fold | It stops, and the arm is held where it is |
| During the placement wait, with the arm limp in your hands | The run is recorded as aborted before the pilot has had a turn, and **the arm moves**, as below |
| At the question about what is in the gripper, whether it is your first press or a later one | Roboglot skips the gripper. The jaws stay where they are and **the arm still folds to its rest pose**, as below. `q` does the same |
| While the gripper opens, in the 3 seconds before the last fold, or during it | The arm is held where it is, with nothing released. `q` does the same |

**During the placement wait, keep hold of the arm until Roboglot says to take your hands away,
and keep your fingers out of the jaws.** The teardown begins with a `stop`, which on a released
arm means taking hold of it again. Torque comes back on where you are holding it.

Roboglot then says `folding the arm to its rest pose in 3 s: take your hands away from it now`,
and 3 seconds later the arm travels there, and only there does torque drop. A second press in
those seconds or during that travel holds the arm where it is.

**With a joint outside its travel, none of that happens.** Torque stays off, nothing is written
to the arm and nothing folds it, even if you then move the joint back inside. You are told once
that Roboglot did not take hold, and which joint reads where. The last line says what Roboglot
read. Either the arm is limp in your hands, or it is limp at its rest pose, where the joint
outside its travel is a fold you never lifted it out of.

**At the end, when Roboglot asks you to take whatever is in the gripper,** a Ctrl-C means skip
the gripper rather than abandon the run. That is so for the first one of the run, and for a
second one after a Ctrl-C that ended it. The log says
`the gripper was left as it is, and the arm still folds up`, and the transport still closes
properly. The arm still gives you 3 seconds before it folds, so take your hands away. Another
press in them holds it where it is.

<details>
<summary>Why a second Ctrl-C does not quit there</summary>

It is a deliberate exception to the rule for other runs, and the first version did not have it.
A second Ctrl-C there raised straight through the whole teardown. That skipped the rest move,
the close, the run's own end record and the summary. It left an energised arm holding a pencil,
with nothing written down about the run that put it there.

</details>

#### Ctrl-C after a fold that missed

From the first of section 07's [two questions](#when-the-fold-misses) to the close, no press
quits, however many there are.

- **At either question,** a Ctrl-C or `q` ends that question without an Enter, which keeps
  torque on.
- **During the second fold,** the one Enter at the first question starts, it stops that fold
  and keeps torque on. The arm stops at most a step cap past where you pressed, since the goal
  it had already sent is still on its way. It says `the fold was stopped where it was, and
  nothing was released: torque is as the fold left it`.

The run then closes as it would have, with the close's own line after that one, and still
writes its end record and its summary. On an arm a Ctrl-C has stopped the first fold partway,
in [E175](../../examples/lerobot/e175/README.md), and no log shows one during the second.

<br>

### 12. Wave to me

You ask the arm to wave and see what your LLM makes of it. The arm moves, so keep the sweep
clear, your hands out of it and one on the power switch. Stand where the camera can see you,
and ask:

```bash
roboglot run --goal "wave to me" --robot arm-01 --fov-deg 62 --llm openai --max-steps 12
```

`62` is an example, not a default. It is the figure for one common camera module. Use your own
lens's horizontal field of view. If you do not know it, leave the flag off and read the
uncalibrated warning every detection line will carry.

What should happen:

1. The LLM reads an observation that includes the camera.
2. It answers `assess_task` with a verdict.
3. It issues several small `move_joints` calls alternating about a neutral pose, and stops.

The motion is the arm's own joints doing something nobody scripted. That is the whole thesis
under test.

#### If the LLM is not sure

If the LLM answers `uncertain`, the run stops and asks you, and no verb moves the arm until
you answer. The question carries the LLM's reason, here one of the kind an LLM gives:

```
The pilot is not sure this robot can do the task: The task turns on how wide the gripper
  opens, which its datasheet does not publish.
Go ahead anyway? [y/N]:
```

- **Answer `y`** and the LLM is told that a person read its doubt and said go. It is told not
  to assess again on that doubt, only on something new it sees.
- **Answer `n`, or just press Enter,** and the run ends there.
- **`--yes` on `roboglot run`** answers go without asking anybody, and the LLM is told that
  instead.

The arm's datasheet publishes a reach of 0.4 m, an estimate from the maker's URDF. Where a task
turns on a figure the sheet leaves out, the LLM is told to answer `uncertain` and name the
figure rather than decline.

#### What to expect

On 2026-09-15 `gpt-6-astra` answered a bare `--goal` with the waves listed [at the top of this
page](#a-lerobot-so-101-arm-from-an-empty-laptop-to-a-wave), once with the wrist alone and in a
later run with the whole forearm. None of that is a script in Roboglot. What your LLM does with
the same sentence is its own.

For a first attempt, a goal that says more gives you a better idea of what is coming:

```bash
roboglot run --goal "If you can see a person in the camera, greet them: move wrist_flex, \
shoulder_pan and elbow_flex back and forth a few times, no more than about 20 degrees from \
where each one is now, in several small moves rather than one big one. Keep any wrist_roll \
move especially small. Do not touch the gripper. Then return to the start and stop." \
  --robot arm-01 --llm openai --max-steps 12
```

Roboglot's own limits hold underneath whatever the LLM decides. It cannot put a joint outside
its calibrated range, and it cannot move faster than the step cap, however the request is
phrased. What Roboglot does not cap is force, so the sweep still has to be clear and your hands
still have to be out of it.

#### Whether it can actually see you

That differs by pilot:

- **An LLM that takes images** receives the webcam frame on every step, and can look and
  decide. Only the last few exchanges keep their image, two on most LLMs and up to nine on the
  Claude LLMs that bind their thinking (Opus 5.5, Fable 5.2, Sonnet 5.5, Haiku 5.5 and Fable
  5.1). So it cannot compare a frame from a dozen steps ago, but it can see you now.
- **An LLM that does not** receives one line of text from the colour detector in
  [section 00](#00-read-this-first). That has no label for a person, so whatever you wear the
  line says `nothing detected` unless something orange is in view.

**Aim the camera at the volume the arm will move through,** not at the end of it, or
[add a second view](#more-than-one-camera). On the bench the webcam was framed on the gripper,
which cropped the raised arm out of the picture. The LLM still waved, but it could not watch
itself do it. It checked its own waves against the joint angles in `report_state`.

> [!WARNING]
> `observe` is not reachable on a `--goal` run even with a camera attached. A goal's allowlist
> is built from the arm's static manifest. That manifest cannot know whether you plugged a
> webcam in, so it claims no camera. The frame and the detections still reach the pilot in
> every observation, which is how "sees a person and waves" works here. Asking for a look as a
> deliberate act needs an MCP client, which is [M09](#m09-add-the-camera).

**For a real person detector,** pass `--detector yolo`. It runs YOLO in Roboglot's own process
on the laptop, and reads a person as `person` whatever they are wearing.

- **It needs the `yolo` extra.** Without it the run is refused before anything connects, with
  `YoloDetector needs ultralytics: uv pip install 'roboglot[yolo]'`.
- **Give it `--fov-deg` for your webcam,** or its distances are a guess and the run says so
  once.

Tuning the colour detector to your own ball has no flag. [The FAQ](../../faq.md) covers it as a
Python constructor.

#### Give it a picture

The camera shows what the room looks like now. It cannot show what a task such as "draw what is
in the picture" is about. `--image` hands the task a file for that:

```bash
roboglot run --goal "draw what is in the picture" --robot arm-01 \
  --llm openai --image sketch.png
```

The flag repeats, so several pictures can come with one task.

**What the pilot receives** is the picture attached to its first observation and to no other.
It is labelled `task picture sketch.png:` in front of the image itself, and comes ahead of any
camera frame in the same message. The system prompt gains a section naming which pictures came
with the task, and saying that they are not what the robot can see.

**It stays.** Only [the last few exchanges](#whether-it-can-actually-see-you) keep their camera
frame, but nothing trims a task picture out of the history. It is still in front of the LLM on
the last step of a long run. The log counts the pictures in the request line, so you can tell
at a glance that they are still going:

```
   llm>    step 0: 1 messages (1 with image, 1 task picture) to fake scripted:goal
```

**Where the copies are kept.** The run keeps what the LLM was actually sent rather than the
file you pointed at.

- Every picture is re-encoded to PNG on the way in, and brought under 1568 pixels on its
  longest edge and under one and a half megabytes.
- It is written to `runs/<timestamp>-<name>/images/00-sketch.png` beside the transcript. Two
  pictures with the same basename are numbered apart rather than overwriting each other.
- A `task_image` line in `transcript.jsonl` names the file, the original name and the byte
  count.

**A pilot that cannot see refuses the flag rather than dropping the pictures,** before a run
directory exists:

```
✗ error: fake scripted:goal does not take images, so it cannot be given 1 picture
  roboglot list-models marks the LLMs that take no frames; --vision overrides it where
the vendor does take them, and a local LLM needs --vision
```

An LLM handed "draw what is in the picture" with no picture improvises something plausible. The
only sign of why would be a drawing that has nothing to do with your sketch. So each of these
pilots needs `--vision` before it takes a picture:

- **`--llm fake`,** which never takes images and still does nothing with one.
- **A local LLM,** or `ROBOGLOT_VISION=1` in the environment in place of the flag. It also
  needs an actual vision-capable LLM loaded in the server.
- **A cloud LLM marked `no frames`** in `roboglot list-models`, and only where the vendor
  really does take them.

A run from the rest pose and a run started by hand both take a picture. The second is what this
flag was written for:

```bash
roboglot run --goal "draw what is in the picture on the paper in front of you" \
  --robot arm-01 --llm openai --image sketch.png --by-hand
```

- **From the rest pose,** the LLM has the sketch and an empty gripper. The first problem it has
  to solve is getting hold of a pencil nobody gave it.
- **[By hand](#or-start-from-a-pose-you-set-by-hand),** you put the pencil in the jaws yourself
  and set the tip on the paper. The LLM begins with the sketch, a known contact point and
  nothing to improvise except the drawing.

Neither of those has been tried on a real arm, and the second one is where a pencil either
stays put through a move or does not.

#### Making it repeatable

A `.glot` file turns the goal into a contract with an allowlist, a budget and a success test
that the LLM cannot talk its way out of. It works with any provider, because `providers:` is a
tested-with note rather than a restriction:

```markdown
---
glot: 1
name: wave-hello
description: Notice a person on the camera and greet them with a waving motion.
requires: [move_joints, report_state]
verbs:
  allow: [report_state, move_joints, stop]
  confirm: []
budgets: {max_steps: 20, max_minutes: 3, max_llm_calls: 20}
success:
  - You have moved the body joints back and forth several times and returned to the start.
abort_when:
  - Same verb fails 3 times in a row
providers: [anthropic, openai, gemini]
---

# Task

Greet the person in front of you with a wave, using only small joint moves.
```

Check it against this body before you run it, which happens before anything connects:

```bash
roboglot validate wave-hello.glot --robot arm-01
```

Leave `observe` out of the allowlist and let the frame arrive in the observation. A task that
so much as allows it is refused on `lerobot:real`, for
[the reason above](#whether-it-can-actually-see-you).

<br>

### 13. When it will not work

Find the line you see, and the row says what it means and what to do. Everything in the first
group happens before or during connect, so no goal has been sent to the arm. Connecting
switches its torque off and on, though, and some of these leave it limp. Hold it where the row
says so.

| What you see | What it means | What to do |
|---|---|---|
| `adapter 'lerobot' needs an extra` | the extra is not in this environment | install it, and check `python --version` is 3.12 or 3.13 |
| `lerobot (feetech bus)` missing in `doctor` | LeRobot is installed without its `[feetech]` extra | reinstall `roboglot[lerobot]`, which asks for `lerobot[feetech]` |
| `--address must be the arm's serial port` | no address, or it is not port shaped | Device Manager under Ports on Windows, `/dev/ttyACM0` elsewhere |
| `connect failed 3 times: Could not connect on port ...` | wrong port, or something else already has it open: the port opens for one program at a time | close any teleoperation, recording, serial monitor or other Roboglot, then `lerobot-find-port` |
| `connect attempt 1 of 3 failed on <joint> (id <N>): Failed to enable torque ...` (or `disable`), and the run carries on | a status packet on one of the torque writes (`Lock` or `Torque_Enable`) LeRobot's connect makes to every motor was lost or came back garbled, and LeRobot named each motor it could not switch. Roboglot closed the port without writing anything and connected again, up to three attempts, and the run's transcript keeps the line | nothing, once. Support the arm while it connects, since each attempt drops torque for a moment. A joint named run after run is a cable to reseat |
| `connect failed 3 times, the last on <joint> (id <N>): Failed to enable torque ...` (or `Failed to write ...`) | every attempt failed on a status packet lost or garbled, and the arm may be left with some motors holding and others limp | keep a hand under the arm, check the cable and connectors of each joint named and the servo supply, make sure nothing else has the port open, then run again |
| `connect failed 3 times, the last on <joint> (id <N>): ... Missing motor IDs: - <N> ...` | that servo never answered its ping: a cable out, or no power to it. An overloaded or overheated servo is no longer listed as missing, because LeRobot 0.7.0 reports neither alarm. Nothing had been written yet, so nothing is said about torque | check that joint's cable and connectors and the servo supply, then run again |
| `connect failed 3 times: ... Missing motor IDs:` with every motor listed | no servo answered at all, which is what a servo supply switched off looks like, as after a power cut, or a cable out between the board and the first servo. So no joint is named | check that the servo supply is on, then the arm's cables, then run again |
| `connect stopped after attempt <k> of 3, because a stop was asked for` | you pressed Ctrl-C while the connect was failing, so it was not tried again. The attempt's own failure follows | nothing for the stop. Read the failure as the rows above, and keep a hand under the arm if the message says some motors may be left with torque on |
| `connect failed: a LeRobot call (connect) has not come back within 30 s; ...` and `keep a hand under the arm` | the connect ran past its deadline, and it may have stopped anywhere in the torque writes. It is not tried again | keep a hand under the arm, check the USB cable and that nothing else has the port, then run again |
| `the arm is not calibrated` | the motors do not match a calibration. Roboglot has taken torque off every motor where the arm stood, before it printed this, so nothing holds it up | **hold the arm, and put it down.** Where the message says some joints may still hold, or that it cannot tell, cut its power too. Then run `lerobot-calibrate` under the id Roboglot will use |
| `the arm reports no calibration file` | there is no file for this id. Roboglot has let go of the arm here too | **hold the arm, and put it down,** as in the row above. Then the same fix, and check the path `doctor` prints |
| `--camera-url ... did not open` | wrong index, or it will not open under this backend | try another index, add `?backend=msmf`, or drop a pinned size. The arm was not touched |
| `it has no ?name= and 2 cameras were given` | several `--camera-url` and one of them is unnamed | name every url, `opencv://1?name=top --camera-url opencv://2?name=side`. Nothing was opened |

And once it is running:

| What you see | What it means | What to do |
|---|---|---|
| `is outside this arm's calibrated range` | the goal is outside the travel in your calibration file | working as intended. Aim inside it. On `wrist_roll` this can never fire |
| `reads 61°C: let the arm cool` | the heat gate, below the servo's own 70 °C cut-off | let it cool. A joint that trips its own protection goes slack without announcing it |
| `and it has stopped moving` | a stall: five ticks in which no watched joint moved, counted once the move's `duration_s` is up | something is in the way, or a servo tripped. The arm is held first. A joint blocked early in a slow move is only called stalled at the end of it |
| `the camera gave no frame` | the webcam stalled or was unplugged | the arm carries on, and `report_state` starts saying `CAMERA DOWN:` |
| `the arm's torque is off` | torque reads off | no verb can toggle torque either way. A fresh connect re-enables it, so this points at a tripped servo or the supply |
| the run ends saying the arm did not answer, and closes on `Roboglot cannot tell whether the arm is holding itself up (...)` when the close could not read it either | the heartbeat's round trip failed. The close's line means Roboglot cannot say whether the arm is held up or limp. Seen once with nothing unplugged, on 2026-09-15 in a dry run, and on purpose since, with the cable out ([E116](../../examples/lerobot/e116/README.md)) and the supply off ([E166](../../examples/lerobot/e166/README.md)). One other cause was found later, and not on an arm: the event loop's thread busy past the deadline while the arm answered in time, which 0.15.0 fixed. It is not known to be what happened that day | hold the arm and cut its power, then check the cable, the power or a tripped servo. Do not reconnect without holding it, because connecting takes torque off every motor for a moment |
| `arm-01 (lerobot:real) has no rest pose recorded, so at the end of a run, a dry one included, there is nothing to fold it to ...` | no rest pose is recorded, and a run, a dry run included, refuses a real arm without one before anything connects. A bare `--robot lerobot:real` is refused the same way, since it has no name to keep a pose under | `roboglot robot rest-pose arm-01`, with the arm folded by hand first, and if you ran it by its spec, register it before that ([section 06](#name-it)) |
| `arm-01 has no rest pose recorded, so torque was left on rather than let go of where the arm stands` when `doctor` ends | no rest pose is recorded, so `doctor` kept the arm powered where it stands rather than let it fall, which 0.23 and before let go of there | hold the arm and press Enter at doctor's question, or cut its power, then fold it by hand and `roboglot robot rest-pose arm-01` |
| `the arm is not at its rest pose (...), so torque was left on` | it could not get home: something is in the way, or a servo tripped. The run itself says `the arm did not reach its rest pose`, and at a terminal it asked you first to clear the way for a second fold | clear whatever stopped it, then run `roboglot robot release arm-01`, which folds the arm to its rest pose and lets go of it there. Support the arm while it connects, because connecting takes torque off every motor for a moment, and take your hands away as soon as it prints where the arm is, because the fold follows 3 seconds later. `roboglot doctor --robot arm-01` tries the fold again too, and gives your hands the same 3 seconds to come away first, and the power switch is for when neither can reach the arm. It stays energised until you do one of them. If you calibrated again since you recorded the pose, record it again: the old angles name a different shape now |
| `torque still reads on for <joints>: cut the power` | `roboglot robot release` sent the release and those motors kept their torque | hold the arm and cut its power. The motors not named are limp, and the line after it says what the close did: kept torque, or took it off at the rest pose |
| `torque stays on and nothing was released: ...` | the fold `roboglot robot release` made missed, and a question about it ended without an Enter, so the arm is holding itself up where its fold stopped | clear its way and run it again, or hold the arm and cut its power |
| `... is recorded at ... in the rest pose and this calibration lets its servo be driven to ... and no further` | the fold you recorded lies past the travel your calibration recorded. The arm parks at the edge of the travel and is let go of there, and the run carries on | nothing needs doing today. To make the fold itself reachable, calibrate again, typing `c` at the tool's first prompt, with every joint taken all the way into it, then record the pose again |

[adapters/lerobot/README.md](README.md) has the full table, including the failures SO-101
owners report that nobody here has reproduced.

<br>

### 14. What to report

[Open a LeRobot hardware report](https://github.com/rokbenko/roboglot/issues/new?template=lerobot-hardware-report.yml),
or a plain issue with the transcript and your `roboglot doctor` output. A report that says it
did not work is worth as much as one that says it did.

Some of the questions below have one answer and none of them have two.

#### Five that nobody has settled

- **Is the holding band anywhere near right?** Roboglot calls it holding when the gripper is
  told to close, settles, and settles between 8 and 90 of 100. The one object on record is a
  thin pen, which left the jaws at 4, below that band
  ([E119](../../examples/lerobot/e119/README.md)). Say what yours reads on something thicker.
- **What does a joint read in degrees Celsius,** cold and after ten minutes of work? Both the
  60 refusal and the 70 cut-off are Feetech's documentation rather than anything measured here.
  The bench run was too short to warm anything up.
- **Is a stall caught on purpose?** Hold a joint gently against its goal and see whether the
  verb fails with where it stopped. It is called once the move's `duration_s` is up, so on a
  slow move the joint pushes that long first. A verb's check, on a joint held on purpose, is
  still untried. The rest move's own check has fired twice:
  - By accident on 2026-09-23, when it drove a folded shoulder into the servo's limit. The
    joint stopped there, and it said where.
  - In [E173](../../examples/lerobot/e173/README.md), on a fold a soft roll held back.
- **Did five degrees an action feel right** in the room? One person has watched this arm move,
  and they did not write down an opinion on the speed.
- **Is a slow move smooth?** `move_joints` walks its goal out a tenth of a second at a time
  across the `duration_s` it is given. [E118](../../examples/lerobot/e118/README.md) ran six
  moves of 12 s each on an arm, and its log does not say how they looked. Say whether a move of
  several seconds looked like one motion or a staircase, and whether it arrived when the time
  was up.

#### Two the bench answered once

A second answer turns one arm's behaviour into something true of the SO-101.

- **Which end of the gripper's 0..100 range is open?** On the bench it was 100
  ([section 11](#11-prove-the-safety-net)). Everything Roboglot believes about holding rests on
  this being the same on your arm.
- **Which LLM did you use, and could it tell you were there?** `gpt-6-astra` waved, but [its
  camera was framed on the gripper](#whether-it-can-actually-see-you). Whether an LLM can
  actually see you, on a camera aimed properly, is still open.

#### Two about a hand-placed start

Both ask what a servo does after [`--by-hand`](#or-start-from-a-pose-you-set-by-hand), so
neither the mock arm nor the test suite can answer them.

- **Does the arm stay where you put it when torque comes back on?** Say which joint moved and
  by how much. Nothing upstream documents what one of these servos does with its last goal, the
  fold, when it is re-energised. So Roboglot writes the position it just measured as the goal
  first, and refuses if any joint then moves more than five degrees. It did not refuse in
  [E119](../../examples/lerobot/e119/README.md), [E171](../../examples/lerobot/e171/README.md)
  or any hand placed start logged since. Nobody has measured how far a loaded forearm sags in
  the moment it takes its own weight back.
- **Does a hand-closed gripper keep a pencil through a drawing move?** Whatever holds the
  object is the friction at the width your fingers left. Say whether that survives the arm
  actually moving, or whether the pilot has to close the gripper properly on it first with the
  `gripper` verb. If it does not survive, `--by-hand` is a way to set a starting shape and
  nothing more, rather than useful for a task with a tool in it.

#### One about a fold past the travel

It arrived with the bench of 2026-09-23, and only applies if your run prints the note about a
joint recorded past its travel.

- **Does a joint let go at the edge of its travel settle onto its fold?** Say which joint, how
  far the note said it had to go, and what it did: whether it settled, and whether it dropped
  or eased down. Whether a joint folded past the *top* of its travel settles at all is open
  too. Then calibrate folded, record the pose again, and say whether the note went away.

#### Three about the fixes that bench led to

The logs have each going right on an arm, so yours is the second answer.

- **Does `roboglot robot release` fold the arm and let go of it at its rest pose?** It did in
  [E171](../../examples/lerobot/e171/README.md). Support the arm while it connects, and take
  your hands away as soon as it prints where the arm is. Say whether the fold got there, and
  whether the arm stayed in its fold once it was limp. Say too whether it ended on
  `torque reads off on every joint of arm-01` or named joints as still on.
- **Do the two questions work?** They did in [E172](../../examples/lerobot/e172/README.md) and
  [E173](../../examples/lerobot/e173/README.md). A run's last rest move can miss because of
  something in the way, or a hand held gently against a joint. Then say:
  - Whether the first question appeared, and whether clearing the way and pressing Enter folded
    the arm the rest of the way.
  - If you held the second fold back too, whether the second question appeared, and whether
    Enter there put the arm limp into your hand.
  - Whether, left alone at either one, the arm still had torque after 60 s.
- **Is a bad packet at connect tried again?** It was in
  [E172](../../examples/lerobot/e172/README.md). If you see
  `connect attempt 1 of 3 failed on <joint> (id <N>)`, say which joint and whether the next
  attempt connected.

#### And the webcam

That question is closed enough to stop asking, because the bench's needed no `?backend=` key on
Windows ([section 09](#09-add-the-camera)). Say so if yours needed one, because that is the
interesting case now.

If your arm does something this one did not, change the row in
[adapters/status.md](../status.md) and say in the same commit what it did. One bench is one
bench. Seven of Roboglot's eight bodies have still never been near hardware of any kind, so most
of that page is a description rather than a record.

<br>

### 15. Optional: put a decision LLM in front of the pilot LLM

Once [section 12](#12-wave-to-me) has waved, a decision LLM is the one thing worth adding at
the bench. Wait until then, because everything above is about proving one arm, one port, one
camera and one rest pose. It changes nothing you have already established. The executor, the
contract, the allowlist, the confirm gates and the rest pose all behave exactly as they did.

A **decision LLM** is not a second pilot. It generates no text at all. You hand it a state and
a typed question, and it hands back which option and how confident it is.

- **What it can answer.** *Which verb now*, on the turns where the answer is one of the calls
  this arm already has.
- **What it never does.** It cannot author a joint angle, because there is nowhere in its
  answer for a number to come from. Every pose, every sentence and the feasibility verdict stay
  with the pilot LLM you chose in [section 03](#03-choose-your-pilot).

The full argument is on [guides/decision-llms/README.md](../../guides/decision-llms/README.md).
This section is the arm.

#### Install one

There are two extras, `roboglot[decision]` and `roboglot[laya]`. Neither is part of
`roboglot[all]`, because a stepper nobody asked for should not arrive with everything else:

```bash
uv pip install "roboglot[decision]"   # every System One server, hosted or your own
uv pip install "roboglot[laya]"       # the one that loads into this process instead (pulls torch)
```

`openai` needs neither. Its client is the `openai` SDK that `--llm openai` already uses,
`roboglot[openai]`.

`roboglot doctor` then prints a row per decision LLM with the extra, the key it wants and where
it listens. On a machine with none of those extras every row says `missing`, which is the
expected state and not a problem.

#### Shadow first, on this arm

**Do not start with `--decision-mode on`.** Start with `shadow`. It asks a decision LLM every
turn, and writes down what it would have chosen beside what the pilot LLM actually chose.
Nothing it says reaches the arm:

```bash
roboglot run lerobot-lookout --robot arm-01 --llm openai \
  --decision-llm jev --decision-mode shadow
```

The run is byte for byte the run it would have been without the flag. You also get a `decide=`
line per turn in the log and a `decision_shadow` record per turn in the transcript. Each
carries what the decision LLM chose, how confident it was, how long it took, and what the pilot
LLM chose on the same reading:

```
·  decide= report_state 0.97 vs pilot LLM assess_task: differs (0.00 s against 0.0 s)
·  decide= report_state 0.97 vs pilot LLM report_state: agrees (0.00 s against 0.0 s)
```

- **The first line differs** on `assess_task`. That is the stepper being offered a verb it is
  not allowed to author.
- **The second line agrees,** which is the common case.
- **Both clocks read zero** because these are real lines from `lerobot-lookout` on the mock
  arm, with a fake standing in for the server. Nothing was asked over a network, and the
  scripted pilot answered instantly. On your arm with a real pilot the second number is
  seconds, and the first is what you came to find out.

**Nobody has run any of these against hardware.** So the two numbers that decide whether it is
worth switching on, the agreement rate and the latency, do not exist yet for any body. The
`lerobot-lookout` task moves nothing, so it is the cheapest place there is to produce them.

#### Then, if you want it, on

```bash
roboglot run lerobot-lookout --robot arm-01 --llm openai --decision-llm jev
```

Naming a decision LLM makes the mode `on`, so that is one flag rather than two. A turn it is
confident enough about is now executed from its answer, and the log says where the verb came
from. A turn it is not confident enough about, or one whose answer is a number, goes to the
pilot LLM exactly as before:

```
   decide  report_state 0.97 >= 0.60 (0.00 s, ~833 tok ~$0.000035)
▶  verb    report_state() from decision
   decide  repeat, to the pilot LLM (0.00 s, ~925 tok ~$0.000039)
```

Real lines again, from the same mock arm and the same fake:

- **`from decision`** puts who chose a verb on the record, for when you read a transcript
  later.
- **The third line** is the gate that refuses to let a stepper answer the same verb twice
  running.
- **The `~`** in front of the tokens and the cost means Roboglot counted them itself, at four
  characters to the token, because nothing came back with a count of its own. A hosted decision
  LLM that does report one prints the figures bare.
- **`0.00 s`** is the fake answering instantly rather than anything measured.

> [!WARNING]
> **The confidence floors were shaped around Jev, and this arm has never tested any of them.**
> This is why shadow comes first, and why `--decision-mode on` prints a warning saying so every
> time you use it.
>
> - **0.85** is what a verb that sends an intent has to clear. It is Roboglot's own number, set
>   below the next one because Roboglot asks the person separately.
> - **0.90** is what a verb the `.glot` gated on a person has to clear. It is TypeSafe's own
>   number, their "high stakes, proceed with confirmation".
> - **Every other decision LLM computes confidence by a different formula again,** so the same
>   0.87 does not mean the same thing across rows.

#### Which of this arm's verbs it may answer

Roboglot computes this from each tool's own JSON schema, so nobody maintains a list. A verb is
a choice when its every parameter is a closed set, an enum, a `const` or a boolean. One with a
number, a free string, an object or an array in it is not, and never becomes one.

- **It may answer** `report_state`, `stop`, `place`, `gripper(open=true|false)` and, where a
  camera is configured, `observe`.
- **It may not answer** `move_joints`, because its `positions` is a free-form map of joint
  names to degrees, or `pick`, which takes a number too.

[Which of this arm's verbs are a choice](README.md#which-of-this-arms-verbs-are-a-choice)
is the per-verb table.

#### Which one to point it at

Eight are named. [The table](../../guides/decision-llms/README.md#the-ones-roboglot-names)
links a page each, with its install line, its address, what was read from its source and what
Roboglot assumes about it. For a first look from this page:

- **Hosted:** [`jev`](../../guides/decision-llms/jev.md) and
  [`openai`](../../guides/decision-llms/openai.md). They want `TYPESAFE_API_KEY` and
  `OPENAI_API_KEY`. They are the two with a published rate, so they cost a fraction of a cent
  rather than a GPU. `openai` is OpenAI's Decisions API, on the key an OpenAI pilot already
  uses.
- **Inside this process:** [`laya`](../../guides/decision-llms/laya.md). It needs no server and
  no key at all, so try it if you would rather nothing left the machine. It downloads its
  weights on first use.
- **A server you start yourself:** [`kev`](../../guides/decision-llms/kev.md),
  [`openjev`](../../guides/decision-llms/openjev.md) and
  [`opendecision`](../../guides/decision-llms/opendecision.md). `--decision-url` points
  Roboglot at one on any address, and `--decision-key` gives it its key where it checks one.

If the extra or the key is missing, the run says so once, before it connects to the arm, and
carries on without a stepper. The LLM you chose is the pilot either way.

<br>

### 16. Optional: hand the arm to a learned policy

A learned policy can do the close work, such as closing the gripper on a pen, while the LLM
decides what to do next.

- **Why not the LLM.** It chooses a verb about once every six seconds on this arm. That is the
  right rate for deciding what to do next. It is the wrong one for closing a gripper on a pen,
  where what the jaws touch changes in tenths of a second.
- **What a policy is.** An ACT you trained on your own demonstrations, or a
  vision-language-action model such as SmolVLA. It reads the arm and its cameras many times a
  second and answers with goals for every motor.
- **How they share the arm.** Roboglot puts the policy under the LLM rather than in its place.
  The LLM hands it one short subtask at a time with `manipulate`, and judges from a fresh look
  at the arm whether it did it.

> [!WARNING]
> **Nobody has driven this arm with a policy through Roboglot yet.** Keep a hand on the power
> switch for everything below.

#### Serve a scripted policy first

This takes two terminals, because the policy runs in a server of its own. No Roboglot command
loads a checkpoint in the process that holds the serial bus, because a checkpoint is code
([guides/policies.md](../../guides/policies.md#a-checkpoint-is-code)).

**Install the server's extra** into a Python 3.12 or 3.13 environment, the arm's own or another:

```bash
uv pip install "roboglot[lerobot-vla]"
```

**In a second terminal, start a server.** A scripted policy needs no torch and no checkpoint,
so prove the plumbing with one. `scripted:hold` holds the arm where it reads, so it comes first
on the arm. `scripted:sweep` swings `wrist_flex` 5 degrees either side of where it started, one
swing every 2 s:

```bash
roboglot policy serve --policy scripted:hold
```

It serves until Ctrl+C, and prints three things:

- Where it serves, `http://127.0.0.1:9875`.
- The token file, `~/.roboglot/policy.token`, which is written the first time. It never prints
  the token itself. A run on the same machine reads it from that file.
- Its rate.

**In the first terminal, point a run at it.** This one uses the scripted pilot, with memory off
so that it leaves no note behind. Start with the arm lying in its fold and keep your hands out
of its way, because this run folds it at both ends too:

```bash
roboglot run --goal "hold the arm where it is" --robot arm-01 --policy-url http://127.0.0.1:9875 --llm fake --no-memory
```

The server is asked what it serves before anything connects, and the run's header and its
record name it. The scripted pilot never calls `manipulate`, so that is all this run proves.

**To see a segment, give the run an LLM,** `--llm openai` and so on. Its prompt then has a
section on its executor: one short subtask a call, and a fresh look after each. A `--goal` run
allows `manipulate` only behind a confirm, so you are asked before every segment when you run
it from a terminal. `--yes`, or a pipe or file on stdin, answers in your place, and nobody is
asked.

**Or take the LLM out altogether.** `--controller vla` is a scripted pilot. It hands the policy
each instruction a `glot: 3` task file lists, or the goal as the only one, and then asks you
`Did the arm do it?`. Only your yes is a success, so it needs you at the terminal and refuses
anything that would answer for you:

```
$ roboglot run --goal "swing the wrist" --robot arm-01 --policy-url http://127.0.0.1:9875 --controller vla --yes --no-memory
✗ error: --controller vla leaves the verdict on the task to a person who watched the arm, and --yes
         answers every question without asking anybody
  drop --yes: a vla run asks you before its first segment and after its last
```

#### On the arm, keep to the order

Step 18 of [the hardware checklist](hardware-checklist.md) has it: a policy that holds the arm
still, then the sweep, then a checkpoint. A policy moves no joint faster than a verb may, and a
goal past the travel is clipped rather than sent.

**Keep the hand on the switch for a joint that reads past its travel.** Once a move has begun
lifting it, it rises to the end of its travel at the servo's own speed, whatever anybody sends.

#### Then a real policy

`roboglot policy check --policy OWNER/NAME@REVISION --bench` says what a checkpoint wants and
how fast it answers on this laptop, before you serve it.

1. **Bench it twice,** the second time with the `--latency-s` the first suggests.
2. **Serve it** with the one a bench says covers what it timed
   ([guides/policies.md](../../guides/policies.md#on-the-laptop-alone)).

On this project's laptop an ACT kept up and SmolVLA did not
([guides/policies.md](../../guides/policies.md#smolvla-and-act)).

[guides/policies.md](../../guides/policies.md) is the rest: serving one on the laptop or on a
rented GPU through an ssh tunnel, and which policies there are and under what licences. It also
covers recording the 50 to 200 episodes a policy for your own task learns from, with LeRobot's
own tools.

**A latency the chunk cannot carry is refused.** A policy answers with a chunk of actions at a
time. `serve` and `check` refuse two kinds:

- **5 s or more,** since a segment gives up waiting for its first chunk after that.
- **Longer than half a chunk's actions, rounded down, take to play.** A segment asks for the
  next chunk only once the last has landed, so past half a chunk the arm has nothing to play
  for part of every chunk.

Each refusal says the longest latency the chunk allows. Serve the policy with that or less, or
where it answers faster.

A server an earlier Roboglot started with such a latency still declares it. The arm refuses to
connect to it before any motor is energised, and says how many ticks of every chunk it would
starve and the longest `--latency-s` to start it again with. Nothing overrides that refusal
([the arm's page](README.md#whether-the-policy-fits-the-arm)).

**Send back the loop's speed.** How fast the policy's loop runs on the arm's bus while this
laptop infers is a number nobody has yet. The `policy` block of a run's `summary.json` says
what the loop achieved. Put it with the rest of [section 14](#14-what-to-report).

<br>

## Part 2: from Claude, over MCP

You drive the same arm from a chat, with the same executor and the same contract.
`roboglot serve-mcp` hands Claude Code or Claude Desktop nine `robot_*` tools over a local
pipe, and the LLM you are chatting with picks the verbs.

**The steps `M00` to `M14` mirror Part 1's `00` to `14`.** Where a step is the same, the
command is repeated here and the explanation stays in Part 1 behind a link. MCP differs most at
the camera, at the feasibility gate and at what happens when a session ends.

**If you are starting here,** read [M00](#m00-what-changes-when-claude-is-the-pilot) and then
[section 00](#00-read-this-first). That one is about what this arm cannot do, and is true
whoever is holding the controls.

> [!NOTE]
> Two sections of Part 1 have no mirror here.
>
> - **[Section 15](#15-optional-put-a-decision-llm-in-front-of-the-pilot-llm), the decision
>   LLM.** `--decision-llm` puts a stepper in front of the pilot LLM inside Roboglot's own
>   loop, and over MCP there is no such loop. The pilot LLM is the client, so the deciding
>   happens in Claude. The flag and its two companions belong to `roboglot run`
>   ([guides/mcp.md](../../guides/mcp.md)).
> - **[Section 16](#16-optional-hand-the-arm-to-a-learned-policy), the learned policy.** Its
>   server is the same from here, and so is the rule on a policy's latency. `roboglot serve-mcp
>   --robot arm-01 --policy-url http://127.0.0.1:9875 --yes` hands Claude a `manipulate` the
>   policy runs. `--yes` is not optional, since both verbs a policy runs are confirm gated.
>   `--controller vla` is refused over MCP, because Claude is the pilot here and a vla run
>   needs a person at a terminal to say whether the arm did the task
>   ([guides/mcp.md](../../guides/mcp.md)).

<br>

### M00. What changes when Claude is the pilot

The arm does not change, and nothing underneath a tool call changes. What changes is who
decides what happens next, and where you watch it happen.

> [!CAUTION]
> **Starting the server moves the arm.** It drives the arm to its rest pose before the LLM gets
> a turn, and a session that cannot reach it refuses to open. Have your hand near the switch
> from the moment the server starts, not from the first `move_joints`.
>
> **There is still no e-stop, and a chat window is not one.** Cutting the servo supply is the
> only thing that stops this arm in every case, including the one where the client has gone
> away with a goal still standing. It stops it by releasing torque, which means the arm falls.
> Take its weight before you cut, and keep your fingers out of the jaws. Roboglot bounds which
> angles a joint may reach and how fast it gets there. It does not bound how hard the arm
> pushes, and no tool call can.

**No MCP session has yet driven a real arm.** Going down this path makes you the first, which
is why [what to report](#14-what-to-report) matters more here than anywhere else on this page.

- **What has met a real arm.** An SO-101 has run Roboglot on the days listed at the top of this
  page, always from a terminal. The parking this part leans on, at both ends of a session, ran
  there too. On 2026-09-23 it could not reach a fold that lay past the calibrated travel, and
  it has reached its fold since ([E119](../../examples/lerobot/e119/README.md)).
- **What has not.** Parking at the edge of the travel, which answers that day, is exercised
  against `lerobot:mock` and in the test suite alone.
- **What you read below.** Every capture quoted in Part 2 came from the mock, and each one says
  so where it appears.

#### The pilot and its tools

**The LLM in your client is the pilot.** Your client spawns `roboglot serve-mcp` as a
subprocess and talks to it over stdio, so the thinking happens in the session you are already
sitting in. Roboglot chooses no LLM here and reads no API key. There is no `--llm`, and
`roboglot list-models` has nothing to say about an MCP session, because both belong to the
commands that bring an LLM of their own. You [chose your pilot](#03-choose-your-pilot) when you
opened Claude Code or Claude Desktop.

**Nine tools, and one executor under all of them.** A client lists them like this:

```
robot_assess_task
robot_list
robot_list_verbs
robot_load_glotfile
robot_observe
robot_recall
robot_remember
robot_run_verb
robot_say
```

Behind them is the same executor Part 1 describes: the same allowlist, the same budgets, the
same feasibility verdict, the same calibrated range clamp and the same heartbeat.

**The confirm gate is different.** There is nobody to ask over stdio, so a confirm-gated verb
is refused outright unless the server was started as `roboglot serve-mcp --yes`. That one flag
typed at spawn allows every confirm-gated verb for the rest of the session. On this arm that
means `pick` and `manipulate`, present when the server names a policy server. Each hands the
whole arm to a learned policy for a segment.

**A refusal says what to do about it here.** It is the same gate refusing for the same reason,
with a sentence that no terminal run gets:

- A verdict refusal ends `call robot_assess_task(robot='arm-01', verdict=...) first`.
- A confirm refusal ends by telling you to start the server with `--yes`.
- A budget refusal arrives prefixed `budget exhausted`.

**There is no `declare_success` tool.** The LLM says it is finished in the chat, in prose, and
what that is worth is your judgement rather than Roboglot's.

**What the server tells the LLM before it has called anything.** This arrives at connect, as
the server's instructions, and the pilot works from it on its first turn:

```
You are piloting one robot through Roboglot: arm-01, which is a six-joint desktop robot arm with a parallel gripper (an SO-101 class arm driven by LeRobot), bolted to a table.
This body: lerobot-so101: height 0.53 m (estimate: one vendor's listing; reaching straight up), actuated joints 6 (official: the LeRobot SO-101 docs; five joints and a gripper), payload 0.5 kg (estimate: one vendor's listing), reach 0.4 m (estimate: the maker's URDF, TheRobotStudio/SO-ARM100 Simulation/SO101/so101_new_calib.urdf; link lengths from the shoulder to the gripper frame, summed with the arm straight and rounded down), one arm with a gripper, mains powered, so nothing runs down. it does not move: no base and no legs. Not published: mass. Cannot: go anywhere: it is bolted to a table and has no base; lift or hold more than about half a kilogram: a pen, an empty cup or a wooden block weighs far less than that, and a full bottle or a tool may weigh more; reach anything more than about 0.4 m from its shoulder: that is the arm held straight out, and any bent pose reaches less; feel what it holds: nothing reports grip force, so holding is inferred from the gripper stopping short of shut, which an empty hand that binds also does; know its own mass: vendor listings disagree by a factor of three. Clamps: joints within 180 degrees, gripper 0 to 100.
Call robot_list_verbs first: the verbs come from that robot's own manifest, so what it can
do is what it lists and nothing else. Before the first verb that moves the body, call
robot_assess_task with your verdict on whether this body can do the task at all, judged
against that datasheet: feasible, infeasible or uncertain. robot_run_verb refuses anything
that moves the body until you have answered, and loading a .glot starts a new task and
needs a new verdict. Every action is a *verb*; the executor enforces an allowlist, budgets
and confirmation gates, so a refused call is a rule, not a bug. Prefer composite verbs
(search_scan, go_to) over micro-managing velocities. Load a .glot file with
robot_load_glotfile(path) to adopt a task contract; then follow its body as your
instructions. Call robot_recall early: it is what this robot learned in earlier
sessions, and robot_remember(text) keeps one short fact for the next one. Call robot_run_verb(verb="stop") if anything looks wrong.
```

That was captured against the mock arm, registered as `arm-01`. The blurb and the datasheet
come from the adapter rather than from the backend, so a real arm registered under the same
name is handed the same paragraph.

**One sentence in there is generic and wrong for this body.** `Prefer composite verbs
(search_scan, go_to) over micro-managing velocities` is advice for something with a base and a
neck. An arm bolted to a table has neither verb, and never will. The LLM finds that out from
`robot_list_verbs`, so expect a first turn that lists the verbs and drops the idea without
comment.

#### Looking is a deliberate act

**There is no per-step camera frame.** A `roboglot run` loop puts the webcam picture in front
of a pilot that takes images on every step. An MCP session does not put a frame anywhere by
itself. The LLM sees one when it calls `robot_observe` and its contract allows that verb, and
at no other moment.

A loaded `.glot` can take the tool away. Under `lerobot-lookout`, the contract
[M08](#m08-the-first-session) loads, `observe` comes back `"allowed": false` and the call
returns words.

**The three things in [section 00](#00-read-this-first) are still true, and the third changes
shape.** Over MCP the pilot takes images by construction. What is left of the third is the
bundled detector, which is tuned to an orange ball and finds no person.

#### There is no Ctrl-C kill switch

The one [section 11](#11-prove-the-safety-net) leans on does not exist in a chat window. You
can reach for three things:

| What you reach for | What happens |
|---|---|
| The LLM calling `robot_run_verb(verb="stop")` | It costs a budget step like every other verb, and is refused once the budget is spent. Five minutes from the arm's connect, that leaves you the other two |
| You closing the session | It parks the arm on the way out at its [rest pose](#07-record-the-rest-pose), without which the server refuses to start. Under `--dry-run` it does not park at all, and keeps torque on wherever the arm is not at that pose ([M10](#m10-rehearse-with---dry-run)) |
| The power switch | It releases torque, so the arm falls from wherever it was holding. Support it by hand before you cut, and keep your fingers out of the jaws |

**As the server connects an arm that is away from its rest pose,** it gives your hands the
3 seconds a run gives them before its first fold, and says so in its log: `folding the arm to its
rest pose in 3 s: take your hands away from it now`. It names no way to stop it, since nothing
in a chat window reaches it. Only a Ctrl-C where the server runs does, and then nothing folds
the arm.

**The heartbeat is the one thing here that acts without being asked.** One missed ping sends a
stop and shuts the session. A contract's `abort_when` is not the same mechanism. It is checked
only when the LLM runs a verb, and it shuts the session rather than sending a stop of its own.
It also needs a loaded `.glot`, so a bare session has none.

#### A hard kill parks nothing

Task Manager, `taskkill /F` or a SIGKILL takes the process away before any of the shutdown
runs. The arm then holds its last goal under torque rather than falling. **Do not leave it
there.** Nothing is reading temperature once the process is gone. A loaded joint heats until it
trips its own overload protection, which goes slack without announcing it.

**Take the arm's weight, and keep your fingers out of the jaws.** Then do one of these:

- **Run `roboglot robot release arm-01` at a terminal,** now that the port is free. It folds
  the arm to its rest pose and lets go of it there. Take your hands away as soon as it prints
  where the arm is.
- **Reconnect with `roboglot doctor --robot arm-01`** and let Roboglot put it down.
- **Cut the supply.** The arm drops from wherever that goal left it, which in this case is by
  definition not its rest pose.

#### The clock, the verdict and the record

**The budget clock starts when the server has connected the arm,** before the arm is driven to
its rest pose, rather than at the first verb. Without a loaded `.glot` a session allows every
verb that is not `dangerous`, on a default of 40 verb steps and five minutes. Time spent
reading, thinking or talking to you is spent out of them.

**Running out ends nothing and parks nothing.** Every verb after that comes back `ok: false`
with `budget exhausted`, `stop` among them. The session stays open, and the arm holds its last
goal under torque. A spent budget ends a `roboglot run` instead, through the same parking
teardown as any other exit.

**An `uncertain` verdict does not end anything here.** In Part 1 it ends the run when the
person at the keyboard answers no. Over MCP there is no terminal to ask at, so the LLM asks you
in the chat. It then answers `robot_assess_task` again with what you told it.

**Nothing run-shaped is written to disk:** no `runs/` directory, no `transcript.jsonl`, no
`frames/`, no `terminal.txt`. The record of an MCP session is the chat itself, the server's own
log on stderr, and whatever the LLM chose to keep with `robot_remember`. That appends one line
per note to `~/.roboglot/memory/<name>.jsonl` ([guides/memory.md](../../guides/memory.md)).

<br>

### M01. What to bring

Everything physical in [section 01](#01-what-to-bring) still applies. The client is new, and
the key drops off the list.

- **A laptop with Roboglot already installed.** The next section is Part 1's install and it
  still pulls torch, so do it the night before rather than on lab wifi.
- **Claude Code or Claude Desktop, installed and signed in,** on that same laptop. The client
  starts Roboglot as a subprocess on the machine it runs on, so a client anywhere else cannot
  reach the arm's port.
- **A couple of USB cables for the arm's controller board,** in more than one shape, and a hub
  if your laptop is short on ports.
- **A USB webcam, and something to prop it up and aim it.**
- **A way to cut power fast.** It carries more weight here than in Part 1, because an MCP
  session has no Ctrl-C kill switch. Once [M07](#m07-record-the-rest-pose) has recorded a rest
  pose, the session also drives the arm to it twice on its own, with no verb and no LLM
  involved. The first is as the client starts the server, before a single tool is offered, and
  the second is as you quit the client. **Hands clear before either.**
- **Permission, and the arm's own parts list.** Whoever runs the lab confirms that you may
  connect your own laptop, and which supply that specific arm takes.

**You need no key.** Roboglot picks no LLM in MCP mode, so the account you signed into the
client with is all of it.

<br>

### M02. Install Roboglot

These are the same three commands as in [section 02](#02-install-roboglot), which explains the
two `doctor` rows below. Use Python 3.12 or 3.13, in an environment of its own:

```bash
uv venv --python 3.12
uv pip install "roboglot[lerobot]"
roboglot doctor
```

**`roboglot[lerobot]` alone is the whole install this time.** Part 1 adds a second extra for
the pilot in the same line, `roboglot[lerobot,anthropic]` or whichever vendor it was, and there
is no pilot to install here. Two rows still decide whether a serial port can be opened at all:

```
· lerobot                           not installed (roboglot[lerobot])
· lerobot (feetech bus)             not installed (roboglot[lerobot])
```

Both have to be green, and that is what a missing install looks like.

**Then note where that venv put `roboglot`,** because [M03](#m03-choose-your-client) hands that
path to the client. Yours is in the `Scripts\` directory of the venv you just made, or its
`bin/` directory elsewhere. In this guide's folders it is:

- `D:\Development\lerobot-test\.venv\Scripts\roboglot.exe` on Windows.
- `~/lerobot-test/.venv/bin/roboglot` on macOS and Linux.

It has to be the absolute path. The client starts the server itself, from a directory you did
not choose and, on Windows especially, often with none of your shell's PATH.

> [!WARNING]
> If `lerobot` reads `not installed` after an install that succeeded, check `python --version`
> before you reinstall anything. On 3.14 and newer that extra resolves to zero packages,
> silently, and `doctor` has nothing else to complain about.

<br>

### M03. Choose your client

You choose the client, and how it launches the server. There is no LLM to choose and no key to
give, because whichever LLM you are already chatting with is the one that will move the arm.

> [!WARNING]
> **Starting that server moves the arm.** Before the client's LLM can call a single tool, the
> server drives the arm to the rest pose you recorded in [M07](#m07-record-the-rest-pose), and
> it refuses to start at all if it cannot get there. So opening Claude Code or Claude Desktop
> is the same act as starting a run. Keep hands, cables and anything breakable clear of the arm
> first.
>
> **Never leave it unattended on the assumption that closing the client put it down.**
>
> - **An orderly shutdown** parks the arm again and releases torque at the rest pose, so the
>   arm goes limp folded up. Where the pose was not reached, torque is deliberately left on
>   instead, so the arm holds itself rather than dropping.
> - **A client that kills the subprocess, a crashed session or a Task Manager kill** parks
>   nothing and leaves the arm energised wherever it stopped. The park is best effort inside a
>   graceful stop, and there is no signal handler.

**How it runs.** The client starts `roboglot serve-mcp` as a subprocess of its own when the
session starts, and stops it when the session ends. They talk over stdin and stdout. Nothing is
listening on a port, there is no address to visit, and there is no server to start by hand
before you open the client. The only `--address` this server takes is the arm's serial port,
and the registry carries that for you. [guides/mcp.md](../../guides/mcp.md) lists the four
things that would have to land before your phone could reach this, and none of them are built.

#### The command the client starts

It is the same on every client, and it is the venv from [M02](#m02-install-roboglot), named by
its absolute path:

```
D:\Development\lerobot-test\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01
~/lerobot-test/.venv/bin/roboglot serve-mcp --robot arm-01
```

The first is Windows, the second is macOS and Linux. Use your own venv's path rather than
either of those.

> [!WARNING]
> **Do not launch this one with `uvx`.** The venv you already built has the right interpreter
> and the SDK in it, so point the client straight at it. `uvx --from "roboglot[lerobot]"`
> builds a second environment on whichever interpreter uv happens to pick:
>
> - **On 3.14 and newer** the LeRobot half of that extra resolves to nothing at all, silently,
>   exactly as in [section 02](#02-install-roboglot). The adapter package installs fine and its
>   mock backend still works, so only the arm's own SDK is missing. You meet that as a server
>   that does not come up. The connect raises, the client shows the server as failed rather than
>   connected, and the stderr log names `lerobot` and the `roboglot[lerobot]` extra that would
>   buy it.
> - **On 3.12** it downloads torch all over again.
>
> [guides/mcp.md](../../guides/mcp.md) uses `uvx` for the mocks, where no SDK with a version
> floor is involved, and that form does not carry over to the arm. The config in
> [adapters/lerobot/README.md](README.md) names the venv, as this page does.

#### Claude Code, the one command

Everything after the bare `--` is the command and its arguments, which is what stops `--robot`
being read as a flag of `claude mcp add` itself:

```
claude mcp add arm -- D:\Development\lerobot-test\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01
```

`-s local|user|project` chooses where the entry is written, and local is the default: private
to you, in this project. `-e KEY=value` sets a variable for the server, and it repeats.

> [!WARNING]
> **Clear the arm before you run `claude mcp list`.** It is not a read of a configuration file.
> Its health check spawns every server on the list. So with `arm` configured it starts
> `roboglot serve-mcp`, connects to whatever `--robot arm-01` resolves to, and drives that arm
> to its rest pose. In the capture below that was a mock in a throwaway registry. On your bench
> it is the arm. Treat `claude mcp get` the same way, since it prints a status of its own.

Here are the add, the list and the get from one capture on this machine, against a mock arm.
The list's first line is this repository's own `.mcp.json`, as that file starts its server now.
The `claude mcp remove` at the end of that same capture is under
[Changing it later](#changing-it-later):

```
$ claude mcp add arm -- D:\Development\roboglot\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01 --registry-dir <TMPREG>
Added stdio MCP server arm with command: D:\Development\roboglot\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01 --registry-dir <TMPREG> to local config
File modified: C:\Users\<you>\.claude.json [project: D:\Development\roboglot]

$ claude mcp list
Checking MCP server health…

Roboglot: uv run --no-sync roboglot serve-mcp --robot microduck:mock - ⏸ Pending approval (run `claude` to approve)
arm: D:\Development\roboglot\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01 --registry-dir <TMPREG> - ✔ Connected

$ claude mcp get arm
arm:
  Scope: Local config (private to you in this project)
  Status: ✔ Connected
  Type: stdio
  Command: D:\Development\roboglot\.venv\Scripts\roboglot.exe
  Args: serve-mcp --robot arm-01 --registry-dir <TMPREG>
  Environment:

To remove this server, run: claude mcp remove arm -s local
```

Three things there are this machine's rather than yours:

- **`<TMPREG>`** is a placeholder put in by hand where a scratch `--registry-dir` was. That
  `arm-01` was `lerobot:mock` in a throwaway registry rather than the arm you registered in
  [M06](#m06-first-contact). On the default registry you pass no `--registry-dir` at all, and
  those lines are shorter.
- **`<you>`** stands in for a home directory. The file that line names is the client's own
  configuration, and it lives under yours.
- **The command path** is this repo's own checkout rather than the `lerobot-test` venv you
  built.

**What that capture proves is the launch path, not an arm.** On 2026-09-21, on Windows, with
Claude Code 2.1.270, the server started, connected to a mock arm and answered the client's
health check. That is the `✔ Connected` row. The row above it, `roboglot:`, is this repo's own
project-scoped `.mcp.json` waiting for somebody to approve it in a session, which is what that
state looks like when you meet it.

#### Claude Code, the project file

The other form is a `.mcp.json` at the root of the folder you open Claude Code in:

```json
{
  "mcpServers": {
    "arm": {
      "command": "D:\\Development\\lerobot-test\\.venv\\Scripts\\roboglot.exe",
      "args": ["serve-mcp", "--robot", "arm-01"]
    }
  }
}
```

- **No `"type"` key is needed.** An entry with a `command` is read as a stdio server.
- **Backslashes are doubled** because it is JSON, not because of anything Roboglot does.
- **Somebody has to approve it.** A server that arrives this way is project scoped, so it shows
  as ⏸ Pending approval (run `claude` to approve) until somebody approves it inside a session.

#### Claude Desktop

It takes the same three fields in its own file. Settings, then Developer, then Edit Config
opens it:

- Windows: `%APPDATA%\Claude\claude_desktop_config.json`
- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "arm": {
      "command": "D:\\Development\\lerobot-test\\.venv\\Scripts\\roboglot.exe",
      "args": ["serve-mcp", "--robot", "arm-01"],
      "env": {"ROBOGLOT_LOG": "1"}
    }
  }
}
```

Then restart Claude Desktop completely, not just the window. The server appears under
Connectors, Manage connectors.

- **If the server will not start on Windows,** suspect the path before anything else. A desktop
  app usually does not see your `PATH`, which is why the command is an absolute path.
- **To give it a variable,** use `env`. A desktop-spawned server has no shell and starts in a
  directory you did not choose, so a `.env` file may or may not be found. `ROBOGLOT_LOG` is `1`
  already, and is shown here because `env` is where you would set it to `0`.

#### Changing it later

It is a remove and an add, or an edit to the JSON:

```
$ claude mcp remove arm
Removed MCP server "arm" from local config
File modified: C:\Users\<you>\.claude.json [project: D:\Development\roboglot]
```

> [!IMPORTANT]
> **Restart the server after you edit a verb, add a camera to the registry in
> [M09](#m09-add-the-camera), or change anything in that `args` list.** In Claude Code that is
> `/mcp` or a new session. In Desktop, restart the app. A running server keeps the tools, the
> flags it started with and what the registry gave it at launch: the address, the camera and
> the token. Nothing warns you that you are talking to the old one.
>
> **The contract is the one thing a live server can swap without a restart,** and the LLM is
> who does it. `robot_load_glotfile` adopts a new `.glot` in place, with its allowlist, its
> budget and its datasheet corrections. That changes which verbs `robot_list_verbs` reports as
> allowed, starts a new task and shuts the verdict gate again.

> [!NOTE]
> An LLM that cannot accept images cannot use the frame `robot_observe` hands back, and
> whichever LLM you are chatting with is flying the arm. [M09](#m09-add-the-camera) is where
> that matters.

<br>

### M04. At the lab, before power

Nothing in this step changes when Claude is the pilot, so this is the short form of
[section 04](#04-at-the-lab-before-power). The arm is still unplugged.

- Clear the whole sweep it can reach rather than the desk footprint.
- Clamp the base to the desk.
- Take anything fragile out of the gripper and off the desk within arm's length.
- Confirm that your switch, or the plug you have decided on, is within reach of where you will
  actually be standing.
- **Confirm the supply with whoever owns the arm** before anything is powered on. Neither
  LeRobot nor Roboglot reads the voltage, so neither can warn you.

<br>

### M05. Find the port, then calibrate

You run the same two commands as in Part 1. [Section 05](#05-find-the-port-then-calibrate)
explains what each one does, what to do when no port appears at all, and why `wrist_roll` ends
up recorded differently from every other joint.

> [!CAUTION]
> **Fold the arm low, or have a hand on it, before you run the second one.** Power goes on
> before both. `lerobot-calibrate` drops torque for a moment as it connects, because
> `configure()` runs `configure_motors()` inside `torque_disabled()`. It drops it again as the
> calibration starts, which is when you have answered about an old file if there is one, and
> keeps it off while you sweep each joint by hand.

```bash
lerobot-find-port
```

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=COM5 --robot.id=arm-01
```

- **Take each joint all the way into the fold you will rest the arm in,** the shoulder folded
  all the way back included. The travel it records is the most any servo will ever be driven. A
  fold left outside it is a pose the arm can rest in and cannot be driven back to.
- **When you calibrate again, type `c`** when the tool offers the file it already has, because
  Enter keeps the old travel.
- **You cannot skip it.** Roboglot refuses to drive an arm that has no calibration file, over
  MCP exactly as it does from a terminal.

> [!IMPORTANT]
> The id has to be the name you are going to pass after `--robot`, for the reason
> [section 05](#05-find-the-port-then-calibrate) gives. Register the arm as `lab-arm` and you
> have to calibrate as `lab-arm`. If this is not the only SO-101 in the room today, pick a name
> nobody else is using. A wrong name is worse here than in a terminal, because it goes into a
> client config file once and then nobody looks at it again.

<br>

### M06. First contact

This is the first command that leaves torque on, and it is still yours rather than Claude's. It
connects, reads, and moves nothing.

> [!CAUTION]
> **Support the arm while this starts.** Connecting drops it for a moment whatever else is
> true, and a retried connect drops it again ([section 06](#06-first-contact)). Over MCP the
> `connect attempt 1 of 3 failed on ...` line goes to the server's log.
>
> **At the end it stays powered where it stands, unless you take it.** Until
> [M07](#m07-record-the-rest-pose) has recorded a rest pose there is nothing for Roboglot to
> put the arm back to. So `doctor` asks first whether to drop it into your hands. Hold it and
> press Enter, and it is limp for you to fold. Leave it, and it goes on holding itself up.

```bash
roboglot doctor --robot lerobot:real --address COM5
```

[Section 06](#06-first-contact) has the four things to read off that probe. Write the cold
temperature down. It is the baseline for every reading Claude will show you later in a session.

Then register the arm under the id you calibrated, and check that the address comes back out of
the registry. Support the arm for the second command, which connects and asks as the first did:

```bash
roboglot robot add arm-01 lerobot:real --address COM5
roboglot doctor --robot arm-01
```

The second should print what the first probe printed, with the address coming from the registry
instead of from your hand.

**It checks the name as well.** `doctor` builds a registered arm under the name it was
registered as, which is the id an MCP session connects under. So a probe of an arm registered
as `lab-arm` loads `lab-arm`'s calibration, exactly as the MCP server you are about to
configure will. The probe of `lerobot:real` before it had no name to go by and used the
adapter's default id, `arm-01`. That is why this page registers the arm under that name.

**`--llm` is optional on `roboglot robot add` here, and an MCP session ignores it.** The
registry's stored pilot only matters to `roboglot run`.

**The registry carries the address, the cameras, the token and the rest pose.** That is why the
client configuration is `--robot arm-01` and little else. Put the port in the registry now, at
a prompt where you can read the error, rather than into a JSON file you edit once and then
restart an application to test.

<br>

### M07. Record the rest pose

You type this once at a terminal, and every session afterwards inherits the pose. It is not an
MCP command. Fold the arm low by hand first, while nothing is connected to it and it is limp.
One that `doctor` kept powered in [M06](#m06-first-contact) is still holding itself up. Hold it
and cut its power, then power it again, and it comes back limp. Use the venv you built, by
absolute path:

```bash
D:\Development\lerobot-test\.venv\Scripts\roboglot.exe robot rest-pose arm-01
```

[Section 07](#07-record-the-rest-pose) is the whole of it: the joint table the command prints,
`--yes`, `--json`, `--clear`, and what the pose has to be.

- **A pose the arm cannot hold limp is a pose it will fall from,** because an SO-101 has no
  brake.
- **If `rest-pose` warns that a joint is past its travel,** the arm still parks, at the edge of
  that travel. To make the fold itself reachable, calibrate again with the arm folded
  ([M05](#m05-find-the-port-then-calibrate)) and record the pose again.
- **Record it again after every `lerobot-calibrate`** in any case, because a calibration that
  records a different travel moves that joint's zero.

#### What a session does with it

Sessions end in ways runs do not.

> [!CAUTION]
> **A session that ends any way but cleanly leaves an energised arm.** A hard kill, a dry run
> away from the pose and a failed park all end with servos under load, and nothing in the chat
> says so. There is no Ctrl-C kill switch here, so the power switch is the one that always
> works.
>
> Torque comes off only where the arm is known to have reached the recorded pose, or the edge
> of its travel where the pose lies past it. That is deliberate, because an arm holding itself
> up is better than an arm on the desk. Read the stderr note for two exceptions before you
> trust that:
>
> - **It says Roboglot could not keep torque on and the arm was released where it stood.**
>   Torque is off and nothing is holding the arm up.
> - **It says `Roboglot cannot tell whether the arm is holding itself up`.** The close could
>   not read the arm at all, as when a cable is out or its supply is cut. It may be held up or
>   limp, so hold it, and cut its power.
>
> Once the session has ended and the port is free, `roboglot robot release arm-01` at a
> terminal puts the arm down without the switch. It folds it to its rest pose and lets go of it
> there. No MCP tool can, because taking torque off is a command a person types, never a call
> an LLM makes.

| When | What happens |
|---|---|
| The client spawns the server | the arm is driven to the recorded pose as part of connecting, before the heartbeat starts and before a single tool is offered. Nothing has happened in the chat yet |
| It cannot get there | the server raises and exits. No tools, no session, and the arm keeps its torque. The refusal is below |
| The session closes cleanly | the arm is parked again between the `stop` and the disconnect. A client disconnect, stdin EOF and Ctrl-C in the client unwind this way only where the client ends the server gently instead of killing it, which is the client's behaviour and not Roboglot's |
| Started with `--dry-run` | no park at either end. `stop` is still sent, and separately the close finds the arm away from its pose and leaves torque on, and says so |
| A hard kill | nothing runs at all. Task Manager, `taskkill /F` or a SIGKILL takes the process before any of that, and the arm holds its last goal under torque |
| `--by-hand` | not a flag here at all. It belongs to `roboglot run`, and it needs a terminal to press Enter at, so there is no hand-placed MCP session |

**No MCP session has yet parked a real arm.** Keep a hand near the arm for the first connect
and the first close. Say in [what to report](#m14-what-to-report) whether the fold held with
torque off, and whether the park at the end put it back in shape.

<details>
<summary>What has been tried, and on what</summary>

- **Captured against the mock arm and held by the test suite:** the park at both ends, the
  refusal and the dry run's missing parks. The mock transport records them and
  `tests/test_mcp_server.py` holds them to it.
- **Read from the code, with no capture and no test behind them:** the other rows.
- **On an arm, in `roboglot run`:** the bench arm on 2026-09-15 fell at the end of every run of
  the day, and the rest pose is the answer to that, written afterwards. It first met servos
  with weight in them on 2026-09-23, and could not reach a fold that lay past the arm's
  calibrated travel. The parking at the edge now answers that
  ([section 07](#when-the-fold-lies-past-the-travel)).

</details>

#### The parks in the server's log

**The connect park.** These are the first two lines of the session's stderr, captured against
the mock arm, whose `shoulder_pan` had been left at 45 before the session started:

```
roboglot-mcp INFO arm-01: moved to the rest pose
roboglot-mcp INFO Roboglot MCP server up: robot=arm-01 transport=mock dry_run=False detector=color_blob
```

The park comes first, so the arm is folded before the client has a tool list at all. An arm
that was there already and had nothing to travel logs `already at the rest pose` instead.

**A pose past the travel.** The arm parks at the edge of the travel, which counts as getting
there ([section 07](#when-the-fold-lies-past-the-travel)). The session says so once, between
the park and the line that says it is up. This is the mock arm registered with `shoulder_lift`
at -118, where the mock's travel for that joint ends at -100:

```
roboglot-mcp INFO arm-01: moved to the rest pose
roboglot-mcp INFO arm-01: shoulder_lift is recorded at -118 in the rest pose and this calibration lets its servo be driven to -100 and no further, so it parks there and is let go of there, free to settle the rest of the way on its own. Calibrate again with the arm folded (lerobot-calibrate) and record the pose again (roboglot robot rest-pose arm-01) to make the fold reachable
roboglot-mcp INFO Roboglot MCP server up: robot=arm-01 transport=mock dry_run=False detector=color_blob
```

**The first `report_state`** reads 5 where 45 was. The park stops driving once every joint is
within 5 degrees of the pose, on the arm and so on the mock, which runs the arm's own rest
move. These are the mock's numbers, and yours will be your arm's:

```
shoulder_pan 5, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100; torque on; hottest shoulder_pan 30°C; holding nothing
```

**The whole feature is one line.** This is what the mock transport was asked to do across a
session that connected, ran one verb and closed:

```
['rest', 'stop', 'rest', 'close']
```

Park, hold, park, let go. The first `rest` is the connect, the `stop` and the second `rest` are
the teardown in that order, and `close` is the port. Neither end is the LLM's to skip.

**A dry run is the same line with the parks taken out:**

```
['stop', 'close']
```

The arm is left where it stood, on the mock still `shoulder_pan` 45, and its torque flag read
`torque=True` afterwards. The session closes on this warning, which is
[M10](#m10-rehearse-with---dry-run) keeping its promise rather than a fault:

```
roboglot-mcp WARNING arm-01: the arm is not at its rest pose (shoulder_pan is at 45 with a goal of 0; nothing moved it there), so torque was left on and it is holding its pose. Holding heats the servos, and a servo that reaches its cut-off goes slack without announcing it, so do not leave it holding. To put it down, clear whatever is in its way and run roboglot robot release arm-01, which folds it to its rest pose and lets go of it there: support the arm while that connects, because connecting takes torque off every motor for a moment. Or hold it and cut its power
```

#### When the arm cannot reach the pose

The session never starts. In the client it does not look like a safety rule firing. It looks
like the server failed to start, which is literally what happened. The process raised and
exited before the handshake, so the client has no sentence of Roboglot's to show you. The
reason is in the stderr log, at the path [M08](#m08-the-first-session) gives for your client.

1. **Clear whatever stopped the fold.**
2. **Support the arm.** It is energised and holding itself up, and the next connect takes
   torque off for a moment.
3. **Run `roboglot robot release arm-01` at a terminal.** The server has exited, so the port is
   free. Take your hands away as soon as it prints where the arm is. Or hold the arm and cut
   its power.
4. **Start the session again.**

The message names the joint that fell short and what Roboglot did about it:

```
arm-01: the arm did not reach its rest pose: shoulder_lift stopped 40 deg short. the arm is not at its rest pose (shoulder_pan is at 45 with a goal of 0; shoulder_lift stopped 40 deg short), so torque was left on and it is holding its pose. Holding heats the servos, and a servo that reaches its cut-off goes slack without announcing it, so do not leave it holding. To put it down, clear whatever is in its way and run roboglot robot release arm-01, which folds it to its rest pose and lets go of it there: support the arm while that connects, because connecting takes torque off every motor for a moment. Or hold it and cut its power
```

- **This one is the mock arm,** handed `shoulder_lift stopped 40 deg short` as a scripted
  failure. That clause is the capture script's wording and not a sentence Roboglot writes.
- **A real arm that stalls** names the joint and both numbers, in the form `shoulder_lift is at
  -50 with a goal of -90, and it has stopped moving`.
- **One that runs out of time** ends the same shortfall with `when the time ran out` and the
  seconds.

The same warning reaches the server's stderr, under one line carrying the mock's scripted
wording: `roboglot-mcp INFO arm-01: shoulder_lift stopped 40 deg short`.

<br>

### M08. The first session

Claude talks to your arm for the first time: reading, listing, one refusal, one note kept. No
verb the LLM can reach here moves a joint, as in [section 08](#08-the-first-task). The server
itself does, so **have your hands clear when you start the server and when you quit**. It
drives the arm to the rest pose as it connects, and again as the client quits.

#### Start the server with the contract already loaded

`lerobot-lookout` allows `report_state` and `stop` and nothing else. So no verb the LLM can
call moves a joint even if it talks itself into trying, which is what you want the first time.
Add `--glotfile lerobot-lookout` to the args you registered in [M03](#m03-choose-your-client).
In Claude Code:

```bash
claude mcp remove arm
claude mcp add arm -- D:\Development\lerobot-test\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01 --glotfile lerobot-lookout
```

In Claude Desktop the flag and its value go on the end of `args` in
`claude_desktop_config.json`, which then reads
`["serve-mcp", "--robot", "arm-01", "--glotfile", "lerobot-lookout"]`. The bare name resolves
because that task file ships with Roboglot. One of your own needs an absolute path, because a
relative one resolves against a working directory nobody chose.

> [!IMPORTANT]
> Editing the flag changes nothing until you [restart the server](#changing-it-later). From
> inside a running session, `robot_load_glotfile` swaps the contract in place, which is the
> route [M09](#m09-add-the-camera) takes.

<details>
<summary>What `stop` does to an arm</summary>

On an arm that is already energised it re-sends the present position as the goal of every body
joint inside its travel, so the arm holds where it is. It does not energise a limp arm. Writing
a goal to a servo whose torque is off changes nothing.

Two things turn torque on. Connecting does, as a session starts. Over an arm that is already
connected, only the hand-off in [section 07](#or-start-from-a-pose-you-set-by-hand) does, which
belongs to `roboglot run` and has no MCP equivalent.

</details>

#### What to type into the chat

You can paste this:

> Recall what you remember about this arm, list your verbs, then read the arm back and say where
> its joints are, whether torque is on and whether anything reads hot. Do not move anything.

What follows takes the calls in an order that is easy to read, and your LLM may vary it. The
server's instructions ask for `robot_list_verbs` first and `robot_recall` early. Everything
quoted below was captured against the mock arm, so the numbers are the mock's.

**`robot_recall` is what this robot remembers.** On a first session its `summary` reads
`nothing remembered yet: this is the first session on this robot`, with empty `notes` and
`episodes`. Its `path` names the file those notes live in, `~/.roboglot/memory/arm-01.jsonl`,
keyed by the name you registered in [M06](#m06-first-contact). The capture ran with a scratch
memory directory, so its own `path` is a temp folder rather than your home directory.

**`robot_list` is the arm as Roboglot sees it.** The row is long, so this is trimmed to the
part to read:

```json
    {
      "name": "arm-01",
      "adapter": "lerobot",
      "backend": "mock",
      "model": "lerobot-so101",
      "manifest_id": "arm-01",
      "contract": "lerobot-lookout",
      "healthy": true,
      "default": true
    }
```

- **`"backend": "mock"`** says this was not a real arm.
- **`contract`** is the task file you loaded at startup.
- **`datasheet` and `datasheet_text`,** left out here, are the structured and one-paragraph
  versions of what this body is. The LLM weighs a task against them at `robot_assess_task` in
  [M10](#m10-rehearse-with---dry-run).
- **Also left out:** `vendor`, `embodiment`, `mobility`, a `digest`, `health_reason` and
  `aborted`.

**`robot_list_verbs` is the body's list with the contract's answer on each row.** All eight
verbs come back with their parameters, though this contract allows two. `allowed` is the
contract's answer right now. `before_verdict` marks the verbs that run before a feasibility
verdict exists.

| Verb | Safety class | `allowed` here | `before_verdict` |
|---|---|---|---|
| `observe` | safe | no | yes |
| `report_state` | safe | yes | yes |
| `stop` | safe | yes | yes |
| `move_joints` | safe | no | no |
| `gripper` | safe | no | no |
| `place` | safe | no | no |
| `pick` | confirm | no | no |
| `manipulate` | confirm | no | no |

Three of those rows are the mock's:

- **`observe`** is listed on a real arm only when `--camera-url` named a camera that opened.
- **`pick` and `manipulate`** are listed only when the server was started with `--policy-url`
  naming a policy server ([section 16](#16-optional-hand-the-arm-to-a-learned-policy)). They
  are also the only confirm-class verbs, which is why `--yes` changes nothing on a real arm
  without one.

**`robot_run_verb` with `report_state` is the first verb you send through the executor.** It is
not the first thing to touch the bus. `robot_list`'s health row is a round trip of its own, the
heartbeat has been pinging the arm since connect, and the connect-time park drove it before any
tool existed. The summary is one line, with the mock's angles and the mock's temperature:

```
shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100; torque on; hottest shoulder_pan 30°C; holding nothing
```

Write your own arm's temperature down, for the reason [section 06](#06-first-contact) gives.
The log comes back with it:

```
tool    robot_run_verb verb='report_state', params={} on arm-01
verb    report_state() from mcp
<-      report_state ok: shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100; torque on; hottest shoulder_pan 30°C; holding nothing (0.0 s, 0 intents)
done    ok in 0.0 s budget: step 1/12, LLM calls 0/12, 0.0/3 min
```

- **`tool`** is the call your client made, arguments and all.
- **`verb`** is what Roboglot turned it into, and `from mcp` says a client asked rather than a
  run loop.
- **`<-`** is the result, with the wall time and the count of intents sent to the arm. It is
  zero because reading state sends nothing.
- **`done`** is the budget. Those numbers are `lerobot-lookout`'s rather than the default: 12
  steps, 12 LLM calls, 3 minutes. `LLM calls` reads `0/12` all session, because Roboglot makes
  none of them. Your client does.

**Then ask it to move something, and watch the contract refuse:**

```
verb 'move_joints' is not in this task's allowlist (report_state, stop)
```

That is the contract doing its job. It arrives as a result with `ok: false` rather than as an
error, so the LLM reads it, knows why, and carries on. The log says it twice, once as
`gate    allowlist: refused` and once as the result, and ends `done    FAIL in 0.0 s`. A
refusal at the allowlist gate costs no step, which is why the `done` line still reads
`step 1/12`.

**`robot_remember` is the only call that writes anything.** Ask Claude to keep one short fact
for next time. The summary comes back as `remembered for future sessions: Commanded gripper 100
read back 98; closed on nothing read 3.`, with `"notes": 1`. One line is appended to the memory
file, and that is the whole of what an MCP session puts on disk:

```
{"kind": "note", "text": "Commanded gripper 100 read back 98; closed on nothing read 3.", "ts": 1789994680.374, "glot": "lerobot-lookout"}
```

#### Where the record is

The server's own view goes to stderr, which your client keeps:

```
roboglot-mcp INFO arm-01: already at the rest pose
roboglot-mcp INFO Roboglot MCP server up: robot=arm-01 transport=mock dry_run=False detector=color_blob
roboglot-mcp INFO arm-01: tool    robot_run_verb verb='report_state', params={} on arm-01
```

The first line is [M07](#m07-record-the-rest-pose)'s parking. The mock was there already, so it
does not read `moved to the rest pose`. An arm that is not at its rest pose moves to get there,
and moves again when you quit the client.

| Client | Where it writes that stream |
|---|---|
| Claude Code | `%LOCALAPPDATA%\claude-cli-nodejs\Cache\<cwd slug>\mcp-logs-<server name>\<timestamp>.jsonl`. One JSON object per line, each wrapping the text as `{"error":"Server stderr: ..."}`. That is the client's framing rather than a sign anything went wrong |
| Claude Desktop | `%APPDATA%\Claude\logs\mcp-server-<name>.log`, and `~/Library/Logs/Claude/` on macOS |

**`--no-log`, or `ROBOGLOT_LOG=0` in the environment, turns the log off.** That is both these
stderr lines and the block that rides back on `robot_run_verb`, `robot_observe`, `robot_say`
and `robot_assess_task`. The other five tools carry no log. Only `robot_list` among them
reaches the arm, to read it for its health row, and none of them sends it anything. On a
`roboglot run` that flag decides only what you watch, because the run directory gets its log
either way. Here there is no run directory, so it is the whole record.

> [!IMPORTANT]
> **If you want the record, keep the chat.** This is the one place where MCP gives you less
> than the terminal. A session writes [no run directory](#the-clock-the-verdict-and-the-record)
> for `roboglot log` to replay, and keeps no episode at the end. The record is the chat, the
> stderr log above, and whatever `robot_remember` kept.

<br>

### M09. Add the camera

You find and register the camera exactly as in [section 09](#09-add-the-camera), which keeps
the index hunt, the query keys and the rules for a second camera.

> [!CAUTION]
> **The middle command moves the arm,** and this is the step where you are standing at the
> bench with your hands near it aiming a webcam. `doctor` connects, which drops torque for a
> moment, and then drives the arm back to its recorded rest pose before it lets go. Hands and
> the webcam clear of the sweep before you run it. The first and the third touch nothing.

Run all three from the same terminal as before:

```bash
lerobot-find-cameras opencv
roboglot doctor --robot arm-01 --camera-url "opencv://1"
roboglot robot edit arm-01 --camera-url "opencv://1?fov=62"
```

**The lens goes on the url, because there is no flag for it here.** `roboglot run` takes
`--fov-deg` and `roboglot serve-mcp` does not, so the field of view rides on the url as
`?fov=62`. Use your own lens's figure, because `62` is one camera module's. Without it Roboglot
assumes a mock's 90 degrees, scales every bearing and distance wrong, and says so on every
detection line.

> [!IMPORTANT]
> **Restart the server after that `robot edit`, with nobody in reach of the arm.** The session
> already open has no camera, and `robot_list_verbs` still does not list `observe`. `/mcp` in
> Claude Code reconnects it, and in Claude Desktop you restart the app. Both move the arm.
> Closing the session drives it to its recorded rest pose and then releases torque, and the
> reconnect drives it to that pose again before the client's LLM gets a verb. This is the most
> likely "why has nothing changed" moment in Part 2.

> [!IMPORTANT]
> **Take `--glotfile lerobot-lookout` off the server's command before the rest of this
> section.** That task file does not allow `observe`, so with it still loaded every
> `robot_observe` below is refused by the allowlist rather than returning a frame.
>
> - **In Claude Code** that is a `claude mcp remove arm` and an add without the flag. **In
>   Desktop** it is that entry gone from `args` and a restart. Both restarts move the arm, as
>   the note above says.
> - **Or leave the flag alone** and load [`arm-look.glot`](#load-a-contract-that-allows-a-look)
>   with `robot_load_glotfile`, since that contract does allow `observe`.

#### Ask for a look

**`robot_observe` is one call and one frame,** at the moment the LLM decided it wanted to see.
On a real SO-101 that, and `observe` typed at `roboglot drive`, are the only ways to ask on
purpose. `roboglot run` cannot have `observe` in the allowlist at all, because the static
manifest it validates a task against cannot know you plugged a webcam in.

**What comes back** from a one-camera arm with the log on is three content blocks,
`text, image, text`: a text summary, the frame itself as an image block carrying
`mime_type=image/png`, and the log.

- **A second camera** names each picture and adds a block per lens.
- **A step where no frame arrived** is one text block with no image in it.
- **Under `--dry-run`** the picture still comes. `observe` is read-only, so a rehearsal really
  opens the camera, the same way `report_state` really reads the servos.

Captured against the mock arm, the first and the last of the three read:

```
arm-01 camera: ball at bearing 30° left ~0.58 m
```

```
log:
tool    robot_observe  on arm-01
verb    observe() from mcp
<-      observe ok: frame captured; ball at bearing 30° left ~0.58 m (0.0 s, 0 intents)
done    ok in 0.0 s budget: step 1/40, LLM calls 0/40, 0.0/5 min
```

> [!NOTE]
> That ball is the mock's synthetic scene and nothing on a real desk will produce that line. On
> your desk the detector will usually report nothing, and say so. The picture is still the
> picture, and an LLM that takes images can ignore the sentence.
> [Section 12](#whether-it-can-actually-see-you) has what it can and cannot see.

#### Load a contract that allows a look

**A `.glot` that allows `observe` loads here, and the same contract is refused by
`roboglot run` on `lerobot:real`.** The difference is the backend, not the tool that loaded it.

- **`robot_load_glotfile`** checks the contract against the manifest of the arm **already
  connected**, which knows whether a camera opened.
- **A command-line run** is checked against a static manifest instead. On `lerobot:real` that
  manifest claims no camera until connect. The mock's always declares its camera, so
  `roboglot run` would take the file below as well, which names `robots: lerobot:mock`.

The file is `arm-look.glot`, and it allows `observe`, `report_state` and `stop`, eight steps, three
minutes:

```markdown
---
glot: 1
name: arm-look
description: Look through the camera and say what is in front of the arm, moving nothing.
robots: lerobot:mock
requires: [observe, report_state]
verbs:
  allow: [observe, report_state, stop]
  confirm: []
budgets: {max_steps: 8, max_minutes: 3, max_llm_calls: 8}
success:
  - You have said what the camera shows and where the joints are, and moved nothing.
abort_when:
  - Same verb fails 3 times in a row
---

# Task

You are a six-joint robot arm bolted to a desk, with a webcam watching the bench. Do not move.
Look once with `observe`, read your joints with `report_state`, and say in one sentence what the
camera shows and where the joints are.
```

Ask the client to load it by absolute path, and the LLM calls `robot_load_glotfile`. The `note`
that comes back reads, on the mock arm again:

```
"note": "The executor now enforces this contract for every call to arm-01. This is a new task: assess it with robot_assess_task before anything moves. What this session already spent still counts: step 0/8, LLM calls 0/8, 0.0/3 min."
```

**What you already spent carries over from the second contract on.**

- **The first contract a session adopts starts its budget fresh,** whatever that last sentence
  says. It reads `step 0/8` in a session whose `robot_observe` had already counted `step 1/40`.
  The tool appends the sentence whenever a budget object existed, which on a first adoption it
  always has.
- **From the second on,** the spent steps, the LLM calls and the clock all cross into the new
  contract, so its budget lands part spent.
- **Read "first" as the first adoption.** A `--glotfile` on the command line counts, because it
  is adopted as the server starts. The capture above came from a server started without one.
  Start it the way [M08](#m08-the-first-session) did, and the contract you load with the tool a
  minute later is the *second*.

> [!WARNING]
> `--glotfile` on the `serve-mcp` command line is checked against the static manifest. So a
> task file that allows `observe` can be refused there and load cleanly through the tool a
> minute later. Pass an absolute path either way, unless the task file is a bundled one, which
> resolves by name.

> [!TIP]
> **Aim the camera before you start the server,** at the volume the arm moves through
> [rather than at the gripper](#whether-it-can-actually-see-you). A session holds the arm under
> torque from connect until close, so moving a webcam while one is open means reaching in
> beside a live arm. Close the session and let torque drop first.

<br>

### M10. Rehearse with `--dry-run`

You see what Claude would do before the arm does any of it. **`--dry-run` is a flag on the
server, not something you ask for in the chat,** so turning a rehearsal on means starting the
server again.

**Keep your hands clear while the open session closes,** because it folds the arm as it does.
The rehearsal then connects for real, which drops torque for a moment, and it does not fold the
arm. If the arm is not lying in its fold by then, support it while the rehearsal connects.

In Claude Code the restart is a remove and an add, then `/mcp` to reconnect, or a fresh
session:

```bash
claude mcp remove arm
claude mcp add arm -- D:\Development\lerobot-test\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01 --dry-run
```

In Claude Desktop, add `"--dry-run"` to that server's `"args"` array in
`claude_desktop_config.json` and restart the app completely. [M03](#m03-choose-your-client) has
both files in full.

**The `--glotfile lerobot-lookout` of [M08](#m08-the-first-session) is gone from that line on
purpose.** With it still loaded, a request to move a joint is refused by the allowlist gate
long before it reaches either of the gates this section is about. The rehearsal server starts
with no contract, and everything below was captured that way.

> [!WARNING]
> **A dry run does not park the arm, at either end,** so it leaves the arm exactly where it
> found it. Connecting skips the rest move, and the teardown is a `stop` and then the close.
> The close decides whether the arm is still held:
>
> - **Away from its recorded rest pose,** torque stays on, and the server says so on its way
>   out. Do not walk away from it. Once the session has ended, clear its way and run
>   `roboglot robot release arm-01` at a terminal, with a hand under the arm while it connects.
>   It folds to its rest pose and is let go of there. Or hold it and cut its power.
>   [M07](#the-parks-in-the-servers-log) has the line the server says.
> - **At the rest pose,** the close releases torque there and says nothing. A joint recorded
>   past its travel counts as there at the edge of that travel or anywhere beyond it.
>
> A server asked for an arm with no rest pose recorded at all refuses to start, `--dry-run` or
> not.

#### What a rehearsal sends

**A dry run still connects to the arm for real.** The port opens, torque comes on, the
heartbeat keeps its round trip going, and the read-only verbs read the servos.

**Every verb that is not marked read-only is skipped, `stop` among them.** A `stop` asked for
during a rehearsal reaches no servo, so the only thing that actually stops the arm while you
are rehearsing is cutting its power. `say` is skipped too.

**Ask the LLM for `report_state` first,** because that reading is the proof there is something
real on the other end. This is the mock arm, so the numbers are the mock's:

```
shoulder_pan 45, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100; torque on; hottest shoulder_pan 30°C; holding nothing
```

**Then ask for something that moves.** [The feasibility gate](#the-feasibility-gate) applies to
a rehearsal too, so that request is refused until a verdict has been recorded. The capture
recorded `feasible`, with the reason `A rehearsal moves nothing.`, and only then asked for the
move. The tool answers as though it had worked:

```
[dry-run] move_joints not sent
```

The log that comes back with the call, and the server's own stderr, carry the whole of it:

```
tool    robot_run_verb verb='move_joints', params={'positions': {'wrist_roll': 10}, 'duration_s': 2} on arm-01
verb    move_joints(positions={'wrist_roll': 10}, duration_s=2) from mcp
gate    dry_run: skipped would run move_joints, sent nothing (positions={'wrist_roll': 10.0}, duration_s=2)
<-      move_joints ok: [dry-run] move_joints not sent (0.0 s, 0 intents)
done    ok in 0.0 s budget: step 2/40, LLM calls 0/40, 0.0/5 min
```

**The call stopped at the `gate dry_run` line.** Everything above it happened: the tool
arrived, the verb resolved, and the arguments were parsed into the numbers the arm would have
been sent. Nothing below it reached a servo, which is what `0 intents` says. A rehearsal costs
the same budget a real session does, so this is `step 2/40` after the `report_state` that took
the first.

#### The feasibility gate

This is the thing most likely to surprise you here. A verb that moves the body is refused until
`robot_assess_task` has recorded a verdict the gate accepts.

- **It accepts** `feasible`, or an `uncertain` that a person has cleared.
- **It does not accept** `infeasible`, an `uncertain` nobody has cleared, or a `feasible` whose
  `needs` [this arm's own datasheet does not meet](#a-feasible-can-be-refused-too).
- **It starts over** when you load a `.glot`, which is a new task and wants a new verdict.

Asked to move a joint before it has judged, the LLM is handed this:

```
move_joints moves the body, and no feasibility verdict has been recorded for this task yet: record a verdict first (feasible, infeasible or uncertain): call robot_assess_task(robot='arm-01', verdict=...) first
```

```
tool    robot_run_verb verb='move_joints', params={'positions': {'wrist_roll': 10}} on arm-01
verb    move_joints(positions={'wrist_roll': 10}) from mcp
gate    verdict: refused move_joints moves the body, and no feasibility verdict has been recorded for this task yet: record a verdict first (feasible, infeasible or uncertain)
<-      move_joints REFUSED: move_joints moves the body, and no feasibility verdict has been recorded for this task yet: record a verdict first (feasible, infeasible or uncertain) (0.0 s, 0 intents)
done    FAIL in 0.0 s budget: step 0/40, LLM calls 0/40, 0.0/5 min
```

That pair, and the `uncertain` blocks further down, come from a plain session with no
`--dry-run` and no task file loaded. That is why the counter reads `step 0/40` here after the
rehearsal's `step 2/40`. The gate is the same one either way.

**A refusal at this gate costs no step,** so an LLM that stalls here is not using up the
session while it works out what to do. That holds for this gate and the ones above it. The step
is counted before a verb's preconditions and its joint ranges are checked, so a refusal from
below that point does spend one. [M11](#m11-prove-the-safety-net) has one of those.

**Three verbs get through anyway on the mock arm:** `stop`, `observe` and `report_state`, the
ones marked `before_verdict` in [M08](#m08-the-first-session)'s verb list. A pilot has to be
able to look at the thing, read the joints and reach the brake before it judges whether the arm
can do what you asked. In a rehearsal `stop` is still skipped.

<details>
<summary>Every verb that runs before a verdict</summary>

- **On this arm.** `observe` is on the mock's list because the mock ships a camera. On a real
  SO-101 it does not appear at all until the camera of [M09](#m09-add-the-camera) has been
  registered.
- **On every body.** The set is nine names: `stop`, `observe`, `report_state`, `say`, `quack`,
  `express`, `gaze`, `look`, `introspect`.
- **Outside the set.** A verb the adapter itself marks read-only, under a name Roboglot does
  not count as motion, runs before a verdict too.

</details>

#### An `uncertain` verdict

It records, and it clears nothing. The tool answers `"pending": true` and this note:

```
recorded as uncertain, which does not clear verbs that move the body. There is no terminal here: ask the person you are chatting with, then call robot_assess_task again with feasible on your own responsibility, or with infeasible.
```

Meanwhile a verb that moves the body gets the refusal with the LLM's own reason quoted back
at it:

```
move_joints moves the body, and the verdict is uncertain and nobody has cleared it (The task turns on how wide the gripper opens, which its datasheet does not publish.): record a verdict first (feasible, infeasible or uncertain): call robot_assess_task(robot='arm-01', verdict=...) first
```

At the terminal a no to this question ends the run, as it did to one dry run on the bench
([section 10](#10-rehearse-with---dry-run)). Over MCP nothing ends that way. The LLM asks you,
you answer in the chat, and it calls `robot_assess_task` again.

- **On `feasible`** the gate opens and the session carries on from where it stopped.
- **On `infeasible`** the gate stays shut for the rest of that task. The tool answers that
  nothing on that arm will move for this task, and names any robot in the team that meets what
  the task needs.

#### A `feasible` can be refused too

When the verdict names `needs` that this arm's own datasheet does not meet, the gate stays
shut, or shuts again over a verdict that had opened it. This was captured on the mock arm with
`needs` of `mobility` any, `terrain` indoor_flat and a `work_height_m` of 0:

```
this body does not meet what you said the task needs: mobility = any (has none). A feasible verdict cannot rest on a need its own datasheet does not meet, and nothing moves until you answer again. Call robot_assess_task: infeasible if that need decides the task, feasible with the need corrected if you asked for more than the task turns on, or uncertain to put it to a person, who can answer it or publish the figure in the task file's own datasheet block
```

- **`any`** asks for some kind of mobility, and an arm bolted to a table has none.
- **`none`** asks for nothing. It is right for a task that goes nowhere, and the same verdict
  with `none` in it opens the gate.
- **A zero** asks for nothing too, which is why the `work_height_m` of 0 was not held against
  it.

> [!NOTE]
> If a session keeps stalling at the gate, load a contract with `robot_load_glotfile` and ask
> again. An LLM handed a long verb list and a vague sentence answers `uncertain` more often
> than one given a narrow contract, which is why [M08](#m08-the-first-session) started with a
> `.glot` loaded.

<br>

### M11. Prove the safety net

You ask Claude for the same five checks as in [section 11](#11-prove-the-safety-net). The
[hardware checklist](hardware-checklist.md) is the authority on the order these happen in and
on where a hand stays.

> [!CAUTION]
> This is where the arm starts moving, so from here **a hand stays on the power switch**. There
> is no e-stop, and cutting the servo supply is the only thing that stops this arm in every
> case. Keep the sweep clear and your hands out of it for everything below.

Take `--dry-run` off the server command and [restart it](#changing-it-later). The first
movement is still not the LLM's. Connecting parks the arm at the pose you recorded in
[M07](#m07-record-the-rest-pose). If the arm cannot reach it, `connect()` closes the transport
and [refuses to start the server](#when-the-arm-cannot-reach-the-pose).

Every block below was captured against the mock arm, so the numbers are the mock's and yours
will be your own arm's.

**The clock is already running.** The session's five minutes started when the server connected
the arm, and the `done` lines below count them out. Five checks on a real arm, with a cable to
pull and a server to restart, goes past five minutes easily. Then verbs start coming back
`budget exhausted` naming `max_minutes`. That is the clock running out, not one of the checks
below catching something. Restart the server and the five minutes start again.

**Nothing below moves until a verdict is on the record.** Ask for `robot_assess_task` with
`feasible` and a reason, and read the `note` field of what comes back:

```
"note": "verbs that move the body now run.",
```

**1. The gripper, and which way it goes.** Ask for
`robot_run_verb(verb="gripper", params={"open": true})`, then the same call with `false`:

```
gripper open (stopped at 100/100)
gripper closed on nothing (stopped at 5/100)
```

**If 100 is not open on your arm, stop here and say so in an issue,** for the reason
[section 11](#11-prove-the-safety-net) gives.

The mock's gripper moves as the arm's does, a step of the cap a send. So the close ends where
the verb calls it arrived, inside its tolerance of shut, and the mock was open already. A real
arm lands nearer or further depending on its servo. The bench arm on 2026-09-15 settled at 98
and 3.

**2. One joint, small, in the middle of its range.** Ask for
`robot_run_verb(verb="move_joints", params={"positions": {"wrist_roll": 10}, "duration_s": 2})`.
The chat gets one line, `moved wrist_roll=10`, and the call's log has the whole of it:

```
tool    robot_run_verb verb='move_joints', params={'positions': {'wrist_roll': 10}, 'duration_s': 2} on arm-01
verb    move_joints(positions={'wrist_roll': 10}, duration_s=2) from mcp
->      joint x21 over 2.0 s (positions {'wrist_roll': 0.0}/{'wrist_roll': 0.5}/{'wrist_roll': 1.0}..., duration_s 2)
<-      move_joints ok: moved wrist_roll=10 (0.0 s, 21 intents)
done    ok in 0.0 s budget: step 3/40, LLM calls 0/40, 0.0/5 min
```

**Read the `->` line.** It is every intent that actually reached the arm, folded into one line.
Here that is 21 goals across the two seconds asked for, the first three shown, each half a
degree further along than the last. So the wrist arrives when the time is up rather than as
fast as the step cap allows.

**The times are the wall's.** The mock's two seconds pass on a clock of its own that moves only
when something sleeps on it. So its move shows `0.0 s`, or a tenth or two on a busy machine,
and an arm's takes the two seconds. The server's stderr carries these same lines with a
`roboglot-mcp INFO arm-01: ` prefix on each.

**The time and the speed** have [the limits of Part 1](#11-prove-the-safety-net). A
`duration_s` over 12 is refused before anything is sent, with `invalid params for move_joints:
duration_s: Input should be less than or equal to 12`. A time too short for the distance runs
at the step cap, 5 degrees a tick.

**3. A goal outside the calibrated range.** Ask for
`robot_run_verb(verb="move_joints", params={"positions": {"shoulder_pan": 170}})`, and nothing
should reach the arm:

```
move_joints: shoulder_pan=170.0 is outside this arm's calibrated range -100.0..100.0; LeRobot does not clamp a degrees goal, so Roboglot refuses it
```

**This is the check [Part 1](#11-prove-the-safety-net) could not make properly,** because there
the LLM picks the number. Here you send 170 yourself and the executor answers, which is the
clearest reason there is to be driving this arm from a client.

`-100.0..100.0` is the mock's range, and a real arm's comes off the calibration file you wrote
in [M05](#m05-find-the-port-then-calibrate). Use any body joint except `wrist_roll`, whose
recorded travel is the whole turn. The log shows what the chat does not, which is that nothing
went to the arm at all. Its middle two lines:

```
verb    move_joints(positions={'shoulder_pan': 170}) from mcp
<-      move_joints FAIL: move_joints: shoulder_pan=170.0 is outside this arm's calibrated range -100.0..100.0; LeRobot does not clamp a degrees goal, so Roboglot refuses it (0.0 s, 0 intents)
```

There is no `->` line and the count is `0 intents`. The verb checks the goal against the travel
the manifest publishes, and refuses before it reads the arm or sends anything, in the same
words the backend would refuse with. In 0.13.0 it sent the goal for the backend to refuse and
then held the arm with a `stop`.

**4. Pull the USB cable mid move.** Ask for a long, slow one,
`robot_run_verb(verb="move_joints", params={"positions": {"wrist_roll": 60}, "duration_s":
10})`, then unplug the arm while it is moving. The arm must not sag and it must not carry on.
It is still energised on the last goal that did reach it. **Until the cable is back or the
supply is off, nothing in software is touching this arm, so keep the hand on the switch.**

The heartbeat's round trip fails and the session is finished. Every later call gets this line
back rather than reaching the arm:

```
session aborted: the heartbeat failed (mock heartbeat failure (scripted)); restart Roboglot. `stop` still works and is worth sending.
```

`mock heartbeat failure (scripted)` is the mock's wording, because the mock fails on cue. On a
real arm the reason names the timeout.

**`stop` still answers, and an answer is not a stopped arm.** The session keeps that one verb
because an aborted session is exactly the moment a pilot reaches for the brake.

- **On the mock** it answers `stopped (velocity zeroed)`, because the mock's hold always lands.
- **On a real arm with the cable out** the hold cannot reach the bus, and the verb refuses to
  claim success. It comes back `ok: false` reading
  `stop could not be delivered: the hold did not reach the arm: ...`, ending
  `otherwise use the hardware switch`.

Either answer proves the session kept the verb. Only a real success says the hold was written,
and even then the arm is still energised.

The server does not wait to be asked either. Its stderr shows it sending `stop` the moment the
heartbeat failed:

```
roboglot-mcp WARNING arm-01: heartbeat failed: mock heartbeat failure (scripted) — sending stop
roboglot-mcp INFO arm-01: note    heartbeat failed: mock heartbeat failure (scripted) — sending stop
roboglot-mcp INFO arm-01: ->      stop
```

That one travels the same unplugged cable, so it says the server tried and nothing more. When
that server shuts down, its close reads the arm through the port it lost and gets no answer. So
its stderr ends on `Roboglot cannot tell whether the arm is holding itself up (...), so it kept
whatever torque the arm has: hold it, and cut its power`.

**Hold the arm before you plug the cable back in and restart the server,** because the restart
connects and connecting takes torque off every motor for a moment. The new session then parks
the arm on its way up like any other, or refuses to start and says the arm did not reach its
rest pose.

**5. Stopping, and the three ways there are.** There is no Ctrl-C here, because an MCP session
has no terminal of its own.

- **Cut power.** It is still the only thing that works in every case, including the one where
  the process holding the goal has died. **It is also what you reach for during a move.** The
  arm falls when you do.
- **Ask for `robot_run_verb(verb="stop")`** between verbs. It re-sends the present position as
  the goal of every body joint inside its travel, so the arm holds where it is rather than
  sagging. It answers `stopped (velocity zeroed)` on the mock.

  An LLM can rarely call it mid-move, because it is still waiting for that `move_joints` tool
  call to return. Only a client that runs two calls at once can send it. A `move_joints`, a
  `gripper` or a `place` already in flight then ends at its next tick rather than sending
  another goal over the hold, and comes back saying `a stop was sent while it ran`.
- **End the session.** A client disconnect, stdin closing, or quitting the client unwinds the
  server, which stops, parks and disconnects every robot it holds. The ordinary end leaves the
  arm limp at the rest pose, and a rest pose your arm does not hold by itself is a falling arm.
  When the park did not get there, Roboglot keeps torque on. That has fired on hardware, on
  2026-09-23, on every run that got to its end
  ([section 07](#when-the-fold-lies-past-the-travel)).

> [!WARNING]
> A hard kill runs none of the teardown, so the arm holds its last goal under torque until a
> loaded joint overheats and goes slack. Do not leave it there. Take the arm's weight, then run
> `roboglot robot release arm-01` at a terminal, and take your hands away as soon as it prints
> where the arm is. Or keep hold of it and cut its supply. [M00](#a-hard-kill-parks-nothing)
> has the third way, and what counts as a hard kill.

**`--yes` changes nothing on a bare real arm.** `pick` and `manipulate` are the only
confirm-class verbs on the LeRobot arm, and a real SO-101 with no policy server named does not
list them. So there is no gate for the flag to open until a loaded `.glot` puts a verb under
`confirm:`. Name one with `--policy-url` and both are listed and gated like any other confirm
verb. Other adapters gate more verbs than this one does.

With nobody at a terminal to ask, a gated verb answers this, on the mock arm, which lists
`pick` because it carries a scripted policy:

```
human declined pick: this verb needs human confirmation; start `roboglot serve-mcp --yes` to allow it
```

> [!CAUTION]
> If any of these five surprises you, stop. Cut power and read [when it will not
> work](#m13-when-it-will-not-work) before going further.

<br>

### M12. Wave to me

You type a sentence into the chat and the arm waves, or does not. The server you are running
since [M11](#m11-prove-the-safety-net) is already the one this section wants, with no
`--glotfile` and no `--dry-run`. If you have registered something else since, this is the line,
keeping the camera from [M09](#m09-add-the-camera):

```bash
claude mcp remove arm
claude mcp add arm -- D:\Development\lerobot-test\.venv\Scripts\roboglot.exe serve-mcp --robot arm-01 --camera-url "opencv://1?fov=62"
```

In Desktop the same arguments live in `claude_desktop_config.json`, and a change to them takes
a restart of the app. A task file loaded with `robot_load_glotfile` stays loaded for the rest
of that session, so dropping one is a restart as well.

**A restart moves the arm by itself.** The server parks it at the rest pose on its way out, and
the next one parks it again on its way up, before your client is offered a single tool. Stand
out of reach until it is up, then stand where the camera can see you.

#### What a bare session allows, and what it costs

Ask for the robot list in the chat and read two lines of the answer, captured against the mock
arm:

```json
      "contract": null,
      "healthy": true,
```

**`null` allows every verb that is neither `confirm` nor `dangerous`.** The confirm gate is
still shut without `--yes`. `null` also takes the success test away, and there is no
`declare_success` tool over MCP in any case. So the wave ends with the LLM saying it waved, and
nothing checks that. The only record of what ran is the chat and
[the server's stderr log](#where-the-record-is).

**It costs a budget you did not choose,** [40 verb steps and five
minutes](#the-clock-the-verdict-and-the-record). The `done` line of every call carries both, as
`budget: step 1/40, LLM calls 0/40, 0.0/5 min`.

> [!WARNING]
> **A session you set up slowly can reach the arm with most of its clock gone.** Reading back
> through [M11](#m11-prove-the-safety-net) and aiming the webcam again both count. If it runs
> out before the wave does, you have two ways on:
>
> - **Load a task file,** which is the better one. The first one loaded into a session that
>   never had one swaps the ceilings for the contract's own and starts its steps and its clock
>   at zero. Its `note` still says `What this session already spent still counts`, which is
>   [true only from the second load on](#load-a-contract-that-allows-a-look). Loading is also a
>   new task, so the verdict gate shuts until the LLM answers for it.
> - **Restart.** That gives you a fresh clock as well, and walks the arm to the rest pose twice
>   on the way, so step out of reach first.

#### Then type a sentence

> [!CAUTION]
> **Keep the sweep clear, your hands out of it and one on the power switch.** No joint goes
> outside its calibrated range and nothing moves faster than the step cap, but force is not
> capped. `stop` asked for in the chat is your brake between verbs. It does not interrupt a
> move already running, and it is refused once the 40 steps or the five minutes are gone. The
> last resort is to hold the arm and cut its power.

This works:

```
Wave to me with the arm.
```

A sentence that says more gives you a better idea of what is coming:

```
Look through the camera first. If you can see a person, greet them: move wrist_flex, shoulder_pan
and elbow_flex back and forth a few times, no more than about 20 degrees from where each one is
now, in small moves of about a second each. Keep wrist_roll especially small, do not touch the
gripper, then return to the start and stop.
```

**What should happen:**

1. The LLM lists the verbs, reads the arm with `report_state`, and looks if it has a camera.
2. It answers `robot_assess_task` with a verdict, because nothing that moves the body runs
   before it does.
3. It issues several small `move_joints` calls alternating about a neutral pose.

[Section 12](#what-to-expect) has what the bench arm did with it on 2026-09-15. No MCP session
has yet driven a real arm, so what your client's LLM does with that sentence is the open part.

**Ask for a look,** or the LLM will work from joint readings alone, as it did on the bench. The
frame reaches it only when it calls `robot_observe`. [M09](#m09-add-the-camera) has the aiming
and the detector.

**To give it a picture,** attach it to your chat message. It reaches the LLM directly without
passing through Roboglot, which therefore neither sees it, resizes it nor records it. `--image`
and `--vision` are `roboglot run` flags, and `serve-mcp` takes neither.

**To make it repeatable,** load the same `.glot` file Part 1 ends on with `robot_load_glotfile`
once the session is up.

- **Give it an absolute path,** `D:\Development\lerobot-test\wave-hello.glot` or the full path
  from `/` elsewhere, because a desktop-spawned server starts in a directory you did not
  choose.
- **Add `observe` to its `allow` and its `requires`.** Part 1 leaves it out of both on purpose.
  Here the file is [checked against the arm already
  connected](#load-a-contract-that-allows-a-look), camera included.

<br>

### M13. When it will not work

This table has only the failures that belong to the client, the server and the session. When
the arm is the thing that complained, read the tables in Part 1's
[13. When it will not work](#13-when-it-will-not-work), because the arm does not know which
pilot it has.

**Its sentences arrive somewhere else.** A wrong port, a goal outside the calibrated range, a
stall or a camera that gave no frame comes back inside a result's `summary`. There is more
detail in the `log` block under it, and in the server's stderr log. None of it prints on a
terminal you are watching.

| What you see | What it means | What to do |
|---|---|---|
| no Roboglot tools in the client at all | the client never spawned the server, or spawned it and it died at once | Claude Code: `claude mcp list`, then `/mcp` inside a session. Desktop: Connectors, Manage connectors, and restart the app completely ([M03](#m03-choose-your-client)) |
| the server listed as pending approval | it came from a project `.mcp.json`, and nobody has approved it in a session yet | run `claude` in that directory and approve it there. You are asked once per project, not once per session |
| the server will not start, and the log says the command was not found | the path is wrong, or a desktop app cannot see your shell `PATH` | give the absolute path from [M02](#m02-install-roboglot). A desktop client has no shell and starts in a directory you did not choose |
| `adapter 'lerobot' needs an extra` | the client launched a different environment from the one you installed into | check the command is your venv's own `roboglot`, and that the same venv's `python --version` is 3.12 or 3.13 |
| the session refuses to start, and the log says `the arm did not reach its rest pose` | it could not get home, so not one tool was ever offered | clear whatever stopped it, then, with a hand under the arm while it connects, run `roboglot robot release arm-01` at a terminal, which folds the arm to its rest pose and lets go of it there, or hold the arm and cut its power. Then start the session again. The refusal carries the closing note, which says whether torque was left on or the arm is limp in your hands ([M07](#m07-record-the-rest-pose)) |
| a verb refused with `no feasibility verdict has been recorded for this task yet` | the verdict gate, shut until the LLM answers for this body | ask it to call `robot_assess_task` first ([M10](#m10-rehearse-with---dry-run)) |
| the same verb refused with `the verdict is uncertain and nobody has cleared it` | uncertain does not clear anything that moves the body, and there is no terminal here to ask on | answer the LLM in the chat, and let it record again on its own responsibility ([M10](#m10-rehearse-with---dry-run)) |
| a `feasible` verdict refused with `this body does not meet what you said the task needs` | the LLM's own `needs` asked for more than this arm's sheet has, most often `mobility` any for a task that goes nowhere, and the gate stays shut | ask it to correct the need, `none` for a task that goes nowhere, and answer again, or to answer `uncertain` ([M10](#m10-rehearse-with---dry-run)) |
| `verb 'move_joints' is not in this task's allowlist` | the loaded contract does not allow it, which is the contract doing its job | widen the `.glot` and load it again, or ask for a verb it does allow ([M08](#m08-the-first-session)) |
| a verb refused with `this verb needs human confirmation` | a confirm-class verb, and there is no terminal here to ask on. On this arm `pick` and `manipulate` are, whenever `--policy-url` names a policy server | restart the server with `--yes` in its command, which is the only way to answer that gate from a chat client |
| `budget exhausted` | the session has spent its steps or its minutes | the paragraphs under this table are about this row |
| every verb except `stop` refused with `session aborted` | the heartbeat gave up, or a contract's `abort_when` fired | send `stop`, which is refused by nothing except an exhausted budget, then restart the server. Nothing in an aborted session recovers on its own ([M11](#m11-prove-the-safety-net)) |
| a team `.glot` refused as not available over MCP | an MCP session is one pilot, and a team has one LLM per robot rather than one for all of them | run that file with `roboglot run` from a terminal, which is what the refusal tells you |
| `no task file to read there` for a task file that is plainly there | a relative path resolved against the server's working directory, which you did not choose, or a name that does not end in `.glot`, `.task` or `.brief` | pass an absolute path to a file whose name ends so. Bundled names like `lerobot-lookout` resolve by name and need none |
| tools, verbs or a camera that do not match what you changed a minute ago | a running server keeps the tools and the contract it started with | restart it: `/mcp` in Claude Code, or a new session. In Desktop, restart the app |
| a summary you cannot act on | the log in a result is capped at thirty lines, and the whole block goes to stderr | read the server's log ([Where the logs are](#where-the-logs-are)) |

#### When the budget runs out

The budget row is the one you are most likely to meet. Without a loaded `.glot` a session runs
on [40 verb steps and five minutes](#the-clock-the-verdict-and-the-record), counted from when
the arm connected. A session you opened, then spent ten minutes talking through, is out of
minutes before the arm has moved at all.

This was captured against the mock arm on a contract whose budgets were one step, four LLM
calls and three minutes. The first call went through and returned the state:

```
shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100; torque on; hottest shoulder_pan 30°C; holding nothing
```

The second call, the same verb again, came back:

```
budget exhausted: max_steps (1) reached
```

**It is a refusal, not a shutdown.** The budget gate closes before the verb goes anywhere near
the transport. So an exhausted session leaves the arm exactly where the last verb left it,
still under torque, still holding its goal.

**`stop` is refused too.** It is exempt from the allowlist, the confirm gate, the verdict gate
and the abort gate, but it charges a step like any other verb. You then have an energised arm
and no brake left among the tools. There are two ways out:

- **End the server.** Its closing path stops the arm and walks it back to the rest pose before
  it lets any torque go.
- **Cut the arm's power,** with the arm's weight in your hand.

**Loading a `.glot` restarts the clock, the first time.** `robot_load_glotfile` on a session
that has not adopted a contract yet starts counting from zero, because a task's five minutes
should be the task's rather than whatever was left of the session's.

> [!NOTE]
> After the first contract, no tool zeroes those counters. The steps, the LLM calls and the
> minutes already spent carry across. The limits do not. They become the new contract's, so a
> pilot that has spent a narrow budget can load a wider file and carry on, with its spend
> counted against the wider ceiling. For a fresh clock, start a fresh server: `/mcp` in Claude
> Code, or restarting Desktop.

#### Where the logs are

[M08](#where-the-record-is) has the path for your client. The file holds the uncapped log, the
heartbeat's own lines, and the reason a session refused to start. That is the one failure the
chat cannot show you, because no tool ever appeared. Claude Desktop writes it as plain text.

**In Claude Code's file, grep for `Server stderr`** rather than reading it top to bottom.

- **The server's lines** are the objects with an `error` key. The word is the client's name for
  the stream rather than a verdict on the line, so an ordinary log block reads back as a run of
  those objects. The only escaping an ordinary line shows is the `\r\n` at the end of it.
- **The rest** are the client's own `debug` entries for the connection, the capabilities it
  negotiated and the teardown.
- **Every object** carries a `timestamp`, a `sessionId` and a `cwd` as well.

> [!IMPORTANT]
> Nothing quoted in this section came from a real arm. No MCP session has yet driven one, so
> these are the failures Roboglot knows how to produce on purpose, against the mock and in the
> test suite. The one it could not rehearse is yours, and [M14](#m14-what-to-report) is where
> it goes.

<br>

### M14. What to report

[Open a LeRobot hardware report](https://github.com/rokbenko/roboglot/issues/new?template=lerobot-hardware-report.yml),
or a plain issue with the chat pasted into it. A report that says it did not work is worth as
much as one that says it did, and this half of the page is the half with the least behind it.

#### What to attach

A session writes no run directory, so four things stand in for one:

- **The chat itself.** It has every tool call and every result. Copy it from the first `robot_`
  call to the end.
- **The server's stderr log.** For Claude Code that is the folder
  `%LOCALAPPDATA%\claude-cli-nodejs\Cache\<cwd slug>\mcp-logs-<server name>\`, and for Claude
  Desktop the file [M08](#where-the-record-is) names.
- **The memory file,** `~/.roboglot/memory/arm-01.jsonl`, one JSON object per line. Memory is
  on by default on `serve-mcp`, unless you passed `--no-memory`. It is the one thing an MCP
  session leaves on disk, and the next session reads it back.
- **A `doctor` run afterwards,** by the same absolute path you gave the client. Run it with the
  sweep clear and the arm free to rest at its pose, because the probe connects, parks the arm
  again on its way through, and then lets go of it:

```bash
D:\Development\lerobot-test\.venv\Scripts\roboglot.exe doctor --robot arm-01
```

#### Four questions that are still open

[No MCP session has driven a real arm](#m00-what-changes-when-claude-is-the-pilot), so nobody
has answered these.

- **Did the connect-time park work?** Before the client was offered a single tool, the server
  drove the arm to the pose you recorded in [M07](#m07-record-the-rest-pose). Say whether it
  got there, whether the path it took was a sensible one to watch, and whether the log said so.
- **Did the close-time park work?** Ending the session should stop the arm, fold it, and then
  let go, in that order. Say whether the arm was at its pose when torque dropped, and whether
  it stayed where it was once torque was off. If the log said a joint is recorded past its
  travel, say whether that joint settled onto its fold after it was let go at the edge.
- **What did an unclean exit leave?** Read the caution below before you try this one.
- **Did the feasibility gate help, or get in the way?** Say how often the LLM answered
  `uncertain` before you cleared it, and whether the verdict it wrote matched what the arm then
  did.

<details>
<summary>How far each of the four has been tried</summary>

- **The two parks.** `roboglot run` brackets a run with the same park, so a session is not the
  only thing that can answer these. What is particular here is that the client's lifecycle
  triggers them. A session's park at both ends has run only against the mock and in
  `tests/test_mcp_server.py`.
- **The verdict gate.** It has fired on hardware, always at a terminal. On 2026-09-15 a dry run
  ended because the pilot answered `uncertain` and the person at the keyboard said no. On
  2026-09-23 twelve runs stopped at its y/N question. What has never happened is a chat
  client's LLM answering it.

</details>

#### Testing an unclean exit

> [!CAUTION]
> This is a test you run on purpose, and it leaves the arm energised with its last goal
> standing.
>
> - **Before it,** keep the arm unloaded and a hand near the switch. Put the arm somewhere it
>   can hold safely rather than halfway through a reach.
> - **End it in seconds rather than minutes.** Nothing is reading temperature once the process
>   is gone. A loaded joint heats until it trips its own protection, and then goes slack
>   without announcing it.
> - **Take the arm's weight first, whichever way you end it.** Cutting the servo supply is the
>   immediate way. `roboglot robot release arm-01` at a terminal folds it to its rest pose and
>   lets go of it there, now that the port is free. So does the `doctor` run above. Both give
>   you 3 seconds before they fold, so take your hands away then.

**Kill the server,** from Task Manager, with the arm somewhere away from its pose. That is the
`roboglot.exe` the client launched rather than the client itself. None of the teardown runs.
The arm should hold its last goal under torque and not fall. Say whether it did, and say so
either way.

**Killing the *client* is a different test,** and nobody knows which way it goes, so make it
its own report. Which one your client does is its own behaviour, and Roboglot cannot promise
either. Stand clear, watch the arm and the stderr log, and say which one you saw:

- **The client leaves the server to notice stdin close.** The server unwinds and the arm
  **moves** to its rest pose with nobody expecting it.
- **The client kills the subprocess.** Nothing parks, and the arm stays energised where it
  stopped.

#### The questions about the arm itself

An answer from an MCP session counts the same as an answer from a run.
[Section 14](#14-what-to-report) writes each one out: the holding band, what a joint reads
after ten minutes of work, whether a stall is caught, whether five degrees an action felt right
in the room, and which end of the gripper's range is open.

**If your arm did something this one did not,** change the `lerobot:real` row in
[adapters/status.md](../status.md) in the same commit, and say that an MCP session did it. That
row describes runs from a terminal, so whichever way yours went, it is the first of its kind on
that page.
