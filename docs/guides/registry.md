# Registered robots and teams

A registered robot is a name for a body plus how to reach it, kept between runs. You give the
address, the token and the camera once, and type its name from then on. A team is a list of
those names. This is not the *verb* registry
([concepts/architecture.md](../concepts/architecture.md)), which is a robot's vocabulary.

## Why

Register a robot once, then run it by its name:

```bash
roboglot robot add scout open_duck:bridge --address tcp://10.0.0.5:9871 --token 8f2c...
roboglot run fetch --robot scout
```

Without a name, reaching a real robot takes a spec, an address, a token and a camera URL, and
one of them is a secret:

```bash
roboglot run fetch --robot open_duck:bridge --address tcp://10.0.0.5:9871 \
  --token 8f2c... --camera-url http://10.0.0.5:9872/snapshot.jpg
```

Every run retyped them, so the token lived in shell history from then on.
`--robots name=<adapter>:<backend>,...` gave a name, and the name died with the process.

`--robot NAME` works wherever a robot is run or inspected: `run`, `validate`, `list-verbs`,
`doctor`, `serve-mcp` and `roboglot memory`. One command takes `--robot` and not a registered
name: `announce`, which advertises a static manifest and so wants an `<adapter>:<backend>` spec.

## The commands

```bash
roboglot robot add NAME <adapter>[:<backend>]   # register one
roboglot robot list [--probe]                   # what is registered, and optionally who answers
roboglot robot show NAME                        # everything about one, including what it remembers
roboglot robot edit NAME [--field X] [--clear F] # change it
roboglot robot rest-pose NAME [--clear]         # read where this arm rests, off the arm
roboglot robot release NAME [--yes]             # fold the arm to its rest pose, let go there
roboglot robot remove NAME [--force]            # forget it
```

`add` takes these flags. `edit` takes the same ones, and `--clear` empties a field.

* **How to reach it:** `--address`, `--map-address`, `--camera-url`, `--token`, `--host` and
  `--host-token`, the same six flags `run` takes. `--camera-url` repeats, for the one body that
  reads more than one camera.
* **Who drives it:** `--llm VENDOR[:LLM]`, the pilot for this robot.
* **Which of LeRobot's arms it is:** `--robot-type`, which is `so100_follower` for an SO-100,
  the SO-101 being the default ([which arms](../adapters/lerobot/README.md#which-arms)).
* **A line only people read:** `--note`.

```
$ roboglot robot add duck-a microduck:mock --note "the cream one"
✓ added duck-a: microduck:mock
  roboglot run <task> --robot duck-a
```

```
$ roboglot robot list
robots (--robot NAME)
┌────────┬────────────────┬───────┬───────────────┐
│ name   │ robot          │ pilot │ note          │
├────────┼────────────────┼───────┼───────────────┤
│ arm    │ lerobot:mock   │ fake  │               │
│ duck-a │ microduck:mock │       │ the cream one │
│ duck-b │ microduck:mock │       │               │
└────────┴────────────────┴───────┴───────────────┘
```

A column nobody has filled is left out, so the table stays readable on a narrow terminal.
`--json` prints one object per line and nothing else, for a script.

```
$ roboglot robot show arm
name         arm
robot        lerobot:mock
body         lerobot-so101 (arm, mobility none) 8 verbs: observe, report_state, stop, move_joints,
             gripper, place, pick, manipulate
address      -
map address  -
robot type   -
camera       -
rest pose    shoulder_pan 0.0
             shoulder_lift -90.0
             elbow_flex 90.0
             wrist_flex 0.0
             wrist_roll 0.0
             gripper 100.0
token        -
host         -
host token   -
pilot        fake
note         -
teams        -
added        2026-09-25T10:13:26Z
updated      2026-09-25T10:13:29Z
memory       0 notes, 0 runs  ~/.roboglot/memory/arm.jsonl
```

* **`body`** is the robot's static manifest, read without connecting to anything.
* **`rest pose`** is the one field here that was measured rather than typed
  ([The rest pose](#the-rest-pose)).
* **`updated`** is later than `added` because recording that pose is an edit.
* **`memory`** prints the file's full path, which this page writes from your home directory as
  `~`.

`--json` is the same record for a script, with each token reduced to whether there is one:

```
$ roboglot robot show arm --json
{"name": "arm", "spec": "lerobot:mock", "adapter": "lerobot", "backend": "mock", "address": null,
"map_address": null, "robot_type": null, "camera_url": null, "rest_pose": {"shoulder_pan": 0.0,
"shoulder_lift": -90.0, "elbow_flex": 90.0, "wrist_flex": 0.0, "wrist_roll": 0.0, "gripper": 100.0},
"token_set": false, "host": null, "host_token_set": false, "llm": "fake", "note": null,
"spec_problem": null, "added": "2026-09-25T10:13:26Z", "updated": "2026-09-25T10:13:29Z", "teams": []}
```

That is one line of output, wrapped here to fit the page.

## Several cameras

The LeRobot arm on the desk can have more than one camera. Give `--camera-url` once for each, on
`add`, on `edit` or on a run:

```
$ roboglot robot add arm-01 lerobot:real --address COM5 \
    --camera-url "opencv://1?name=top" --camera-url "opencv://2?name=side"
✓ added arm-01: lerobot:real at COM5
  roboglot run <task> --robot arm-01
```

```
$ roboglot robot show arm-01     # the camera rows
camera       opencv://1?name=top
             opencv://2?name=side
```

**The first is the primary,** and order is kept. The primary is the camera `--fov-deg`
describes, the one the detections line reports, and the only one the verbs that steer by sight
read. Every frame still reaches a provider that takes images, each labelled with its camera's
name. `frames/NNNN-<name>.png` in the run directory is named by it too.

**Only `lerobot:real` reads several.** Every other body refuses a second one where it is
registered, rather than opening the first and dropping the rest:

```
$ roboglot robot add duck-a microduck:mock --camera-url a --camera-url b
✗ error: microduck:mock takes one camera url; only lerobot:real takes several
```

**The rules the urls keep** are the arm's: a `?name=` on each, unique names and no index used
twice. They are in [adapters/lerobot/README.md](../adapters/lerobot/README.md). The registry
stores what you gave it and the arm refuses at connect.

**What a second camera costs.** The last two exchanges keep their images, so a two-camera run
carries four pictures in every request where a one-camera run carries two. The Claude LLMs that
bind their thinking (Opus 5.5, Fable 5.2, Sonnet 5.5, Haiku 5.5 and Fable 5.1) have old frames
trimmed every eight exchanges rather than on every one. There it is up to eighteen where one
camera is nine.

## A board it uses

A robot's runs can use a board: a machine they reach and do not run on, such as an NVIDIA Jetson
running Roboglot's host daemon. It brings the LLM server, the camera and the detector on it
([guides/jetson.md](jetson.md)). `--host` and `--host-token` keep it under the robot's name:

```
$ roboglot robot add bench lerobot:real --address COM5 --host jetson.local --host-token 3b9a...
✓ added bench: lerobot:real at COM5, host jetson.local
  roboglot run <task> --robot bench
```

A run of `bench` then uses that board with no flag. `robot show` prints the host and only
whether a token is set, and `--json` does the same as `host` and `host_token_set`. `robot list`
gains a `host` column once some robot has one.

```
$ roboglot robot show bench     # the host rows
host         jetson.local
host token   set
```

**Nothing asks the board anything while you register it.** `add` and `edit` check that the host
is a machine with an optional port, and store it. `roboglot doctor --robot bench` is where the
board is asked, through the stored host and token.

**Which one wins.** For the host, `--host`, then the stored one, then `ROBOGLOT_HOST`. For the
token, `--host-token`, then the stored one, then `ROBOGLOT_HOST_TOKEN`. The robot's token rides
only when the robot stores a board, so it is never sent to a board the environment named.
`--host 127.0.0.1` through an ssh tunnel still carries it, because that is the same board
reached another way.

**A host token needs a host,** and clearing the host clears its token:

```
$ roboglot robot edit bench --clear host
✓ updated bench: host, host-token

$ roboglot robot edit bench --host-token 3b9a...
✗ error: bench would have a host token and no host: the token is for one board's daemon, so give
         --host too, or --clear host-token
```

**Older releases on the same machine.** Both fields are left out of `robots.json` while they are
empty, so a file that never named a board is still one Roboglot 0.12 to 0.14 reads. A robot that
does name a board makes the whole file one those releases refuse, since they read it with no
room for a field they do not know. Two installs on one machine share `~/.roboglot` unless
`ROBOGLOT_REGISTRY_DIR` moves one of them.

### A Microduck's own map

A Microduck that runs `mapd`, its own map, beside its robotd keeps where that answers too. No
robotd release carries `mapd` yet.

```
$ roboglot robot add duck microduck:jsonrpc --address tcp://127.0.0.1:9870 --map-address tcp://127.0.0.1:9871
✓ added duck: microduck:jsonrpc at tcp://127.0.0.1:9870
  roboglot run <task> --robot duck
```

A run of `duck` then walks by the map with no flag. `--map-address` on the line beats the stored
one, and `--clear map-address` forgets it. Like the board's two fields, it is left out of
`robots.json` while it is empty. Only `microduck:jsonrpc` takes one: any other body refuses it
by name ([adapters/microduck/README.md](../adapters/microduck/README.md)).

## The rest pose

A rest pose is one pose, kept under an arm's name, that the arm holds with the power off. A run
starts from it, and returns to it before torque is released.

**Why it exists.** A LeRobot arm goes limp the moment it is disconnected, because LeRobot's own
`disconnect()` disables torque by its default. Until 0.24 a clean close with no rest pose
recorded asked for exactly that. On the bench that meant the arm fell at the end of every run,
and every run started from wherever the last one had left it.

**A real arm with none is refused** a run, a dry run and an MCP session before anything
connects. At the end there would be nothing to fold it to, and its close, which keeps such an
arm powered rather than let it fall, would leave it holding itself up wherever it stopped.
`doctor` and `robot list --probe` keep it powered the same way. At a terminal `doctor` asks
first whether to drop it into your hands, which is how to get it limp to fold by hand.

### Recording it

It is **read off the arm, never typed.** Nothing is connected while you set it up, so the arm is
limp. Fold it by hand into a pose it holds with the power off, then record where it ended up:

```
$ roboglot robot rest-pose arm --yes
arm (lerobot:mock) is at
shoulder_pan   0.0
shoulder_lift  -90.0
elbow_flex     90.0
wrist_flex     0.0
wrist_roll     0.0
gripper        100.0
✓ recorded arm's rest pose (6 joints)
  roboglot run <task> --robot arm starts from it and returns to it before letting go
```

Those joints are the mock arm's, and a real SO-101 reports its own.

* **Without `--yes`** the same readings are printed and the command asks before writing them.
  Where there is no terminal to ask on it says so instead of guessing.
* **`--address`** reaches an arm the registry has no address for yet.
* **No flag takes a pose as numbers,** because a pose nobody watched the arm hold is a pose that
  may not hold.

> [!WARNING]
> The first rest pose recorded off a real arm could not be reached. That SO-101 fell at the end
> of every run on 2026-09-15, which is the reason a rest pose exists. It ran again on 2026-09-23
> with a pose recorded, and that pose lay past the travel the arm's calibration recorded, where
> its servos will not be driven
> ([ADR-0045](../adr/0045-a-rest-pose-the-calibration-cannot-reach.md)).
>
> Calibrate with every joint taken all the way into the fold before you record one
> ([adapters/lerobot/first-run.md](../adapters/lerobot/first-run.md#07-record-the-rest-pose)).
> An arm has reached its fold since, in [E119](../examples/lerobot/e119/README.md). Every joint
> value on this page is a mock's.

**Record it again whenever the arm is calibrated again.** A pose is kept exactly as it was read,
and it is only as good as the calibration it was read under. A new calibration moves the zero of
any joint whose travel it records differently, so the angles kept here name a different shape
after one.

### Clearing it

`--clear` forgets it, and `roboglot robot edit NAME --clear rest-pose` is the same thing by the
other door:

```
$ roboglot robot rest-pose arm --clear
✓ cleared arm's rest pose
  a run now leaves the arm where it stands, and torque drops there
```

That is the mock's line. A real arm's says what clearing costs now, and names the way back
(captured with `arm-01` registered as `lerobot:real`):

```
$ roboglot robot rest-pose arm-01 --clear
✓ cleared arm-01's rest pose
  a run, a dry run or an MCP session of arm-01 is now refused until a pose is recorded again
  roboglot robot rest-pose arm-01
```

### What it changes, and for which bodies

Once a pose is recorded:

* **A run** drives the arm to it before the pilot gets control, and back on every exit path.
* **An MCP session** does the same at both ends, and refuses to start if it cannot get there.
* **`roboglot doctor`** returns the arm it probed.
* **`roboglot robot release`** folds the arm to it before letting go
  ([below](#releasing-the-arm)).

[concepts/safety.md](../concepts/safety.md) has all of it. The arm's own side, including what
happens to a pose recorded past the travel the arm's calibration recorded, is
[adapters/lerobot/README.md](../adapters/lerobot/README.md#a-pose-past-the-travel).

Only the LeRobot arm is parked today. A body that cannot hold a pose refuses to keep one rather
than keeping it and ignoring it:

```
$ roboglot robot rest-pose duck --yes
✗ error: duck (microduck:mock) has no joints, so there is no rest pose to record
  a rest pose is for an arm: roboglot list-adapters

$ roboglot robot rest-pose cart --yes
✗ error: cart (xlerobot:mock) has joints, and Roboglot does not drive it to a rest pose yet: only
         the LeRobot arm does today
```

<a id="releasing-the-arm-where-it-stands"></a>

### Releasing the arm

`roboglot robot release` puts down an arm that could not get back to its rest pose, without you
reaching for the power switch. Such an arm keeps its torque at the end of a run, holding itself
up rather than falling, and the line the run ends on says so.

The command folds the arm to its recorded rest pose, closes its gripper and takes torque off
there, because an SO-101 has no brake and an arm let go of where it stands drops. This was
captured on `lerobot:mock` registered as `arm-01`, with `y` typed at the question. Its rest pose
has `shoulder_pan` at 30 while the mock stands at 0, so the fold has somewhere to go:

```
$ roboglot robot release arm-01
⚠ connecting takes torque off every motor for a moment, because LeRobot configures them with it off,
  and the arm then folds to its rest pose, closes its gripper and is let go of there: support it
  while it connects, then take your hands away when it says so, before it folds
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

What you do, in order:

1. **Support the arm while it connects.** Connecting is the first thing that takes a real arm's
   torque off, so the warning comes before it.
2. **Take your hands away when it says it folds in 3 seconds.** The fold is the part that moves,
   and a hand still under the arm is in its path. A Ctrl-C or `q` in those seconds stops it with
   nothing moved.
3. **During the fold, Ctrl-C or `q` stops it,** the first fold or a second, at most a step cap
   past where you pressed (5 degrees by default). It holds the arm there with nothing released,
   and exits 1 on `the fold was stopped where it was, and nothing was released: torque is as the
   fold left it`.

The command uses the registered rest pose and no camera. Once it has connected it exits 1 unless
every motor read torque off afterwards. The mock's connect takes nothing off, so there the
warning is only printed. On a real arm the release has run in
[E171](../examples/lerobot/e171/README.md).

#### The question, `--yes` and no terminal

`--yes` skips the question and nothing else, and answering `n` connects nothing. With no
terminal and no `--yes` it refuses before anything connects:

```
$ roboglot robot release arm-01
✗ error: no terminal to ask on: pass --yes to fold it to its rest pose and let go there
  roboglot robot release arm-01 --yes
```

No terminal means a standard input that is not a console: a pipe, a file, or `NUL`. Windows
calls `NUL` a character device, which a terminal check alone takes for a terminal, so Roboglot
also asks whether it has a console mode. `< NUL` in `cmd` and `< /dev/null` in Git Bash get that
refusal too, before anything connects.

A body that is never handed to a person refuses by name:

```
$ roboglot robot release duck --yes
✗ error: duck (microduck:mock) is not a body Roboglot takes torque off: only the LeRobot arm is
  roboglot list-adapters
```

#### When the fold misses

A fold that stalls against something in its way, or runs out of time, leaves the arm holding
itself up where it stopped. At a terminal the command then asks you two questions, the same two
a run asks there when its rest move missed:

1. **Clear whatever is in the arm's way and press Enter,** and the arm folds once more. If that
   fold arrives, the arm is let go of at the pose, and the command ends as the first capture
   does, exiting 0.
2. **Only if that fold misses too** does the second come, and Enter at it takes torque off where
   the arm stands, into your hands.

This is the same arm with `--yes`, and Enter at both questions. Both folds are scripted to miss,
since a mock cannot miss on its own, and `shoulder_pan stopped 30 deg short` is the capture
script's wording:

```
folding arm-01 to its rest pose in 3 s: take your hands away from it now. Ctrl-C or q stops it
before it moves
folding arm-01 to its rest pose and closing its gripper: keep your hands out of its way
the arm did not reach its rest pose (shoulder_pan stopped 30 deg short), so it is holding itself up
  where it stopped. Clear whatever is in its way and keep your hands out of its path, then press
  Enter and it tries the fold once more. Leave it, and after 60 s it stays that way
the arm did not reach its rest pose the second time either (shoulder_pan stopped 30 deg short), so
  it is holding itself up where it stopped. Pressing Enter now takes torque off where it stands,
  and the arm will drop: hold it first, or it can be damaged. Leave it, and after 60 s torque stays
  on
✓ torque reads off on every joint of arm-01
⚠ the arm is limp and in your hands (torque was taken off where it stood, because you asked for
  it): put it down before you let go of it, because nothing is holding it up
```

**Anything but Enter at either question keeps torque on and exits 1:** a wait that runs out
after 60 seconds, a Ctrl-C, a `q`, or a terminal with nothing to read. The close's line after it
is the one a run ends on over an arm it left holding itself up. The same arm, both folds again
scripted to miss, with Enter at the first question and no key to read at the second:

```
✗ error: torque stays on and nothing was released: no key could be read
  clear its way and run roboglot robot release arm-01 again, or hold it and cut its power
```

**`--yes` answers neither question.** Each still waits for its own Enter wherever a terminal can
ask it. With no terminal, a fold that misses tries nothing more, keeps torque on and exits 1.
The same arm, run with `--yes` and no terminal, its fold scripted to miss:

```
folding arm-01 to its rest pose in 3 s: take your hands away from it now. Ctrl-C or q stops it
before it moves
folding arm-01 to its rest pose and closing its gripper: keep your hands out of its way
✗ error: the arm did not reach its rest pose (shoulder_pan stopped 30 deg short), so torque stays
         on, and with no terminal to ask on nothing more is tried
```

#### An arm with no rest pose

It has nothing to fold to, so letting go of it where it stands is all the command can do, and
connecting is where it first goes limp. Its one question is asked before anything connects, and
says that the arm will drop. Captured on `lerobot:mock` registered as `arm-02` with no rest
pose, at a terminal:

```
$ roboglot robot release arm-02
⚠ connecting takes torque off every motor for a moment, because LeRobot configures them with it off,
  and with no rest pose recorded there is nothing to fold it to: you are asked before anything
  connects
arm-02 has no rest pose recorded, so there is nothing to fold it to. Pressing Enter connects to it
  and takes torque off where it stands, and the arm will drop: hold it first, or it can be damaged.
  Leave it, and after 60 s nothing is connected
```

Enter connects and releases the arm into your hands, and the command ends as the release after
the second question does above. Anything else ends on
`nothing was connected, and the arm is as it was` and exits 0. With no terminal it refuses,
`--yes` or not:

```
$ roboglot robot release arm-02 --yes
✗ error: arm-02 has no rest pose recorded, so there is nothing to fold it to, and taking torque off
         where it stands drops it, which only Enter at a terminal may do
  run it from a terminal, or hold the arm and cut its power
```

What each other ending means, and the same two questions a run puts at its own terminal when its
rest move missed, is
[adapters/lerobot/README.md](../adapters/lerobot/README.md#releasing-it-where-it-stands).

## Probing

`--probe` connects to every registered robot, asks how it is, and closes.

> [!WARNING]
> A probe's connect still takes torque off every motor for a moment, like any connect, and it
> prints no warning first. Hold an arm that is holding itself up before you probe it.

```
$ roboglot robot list --probe
robots (--robot NAME)
┌────────┬────────────────┬───────┬───────────────┬───────────────────┐
│ name   │ robot          │ pilot │ note          │ reachable         │
├────────┼────────────────┼───────┼───────────────┼───────────────────┤
│ arm    │ lerobot:mock   │ fake  │               │ ✓ ok              │
│ duck-a │ microduck:mock │       │ the cream one │ ✓ ok, battery 88% │
│ duck-b │ microduck:mock │       │               │ ✓ ok, battery 88% │
└────────┴────────────────┴───────┴───────────────┴───────────────────┘
```

A robot that did not answer shows the reason and the command exits 1, so a script can branch
on it. `--timeout` is per robot and they are probed at once. Every backend named `mock`
always answers, which is what the rows above are.

**A probe reads and lets go.** It never drives an arm to its rest pose. So an arm that is not at
that pose ends a probe holding itself up rather than sagging, and the same row says so:
`✓ ok, torque left on: not at its rest pose`. `roboglot doctor` is the other way round and parks
the arm it probed ([concepts/safety.md](../concepts/safety.md)).

**Four rarer endings** read differently:

* **`torque unknown: the arm did not answer the close`:** the arm stopped answering before the
  close could read it. An arm whose power was cut at the switch looks the same, so hold it as
  though it may be limp.
* **`torque could NOT be kept: the arm was released where it stood`:** Roboglot could not keep
  the arm powered, so check whether it is still where you left it.
* **`torque unknown: the close's release did not finish`:** the arm is at its rest pose, and its
  release at the close raised or did not come back. Some motors may hold and some not. Hold it,
  and cut its power to be sure.
* **`torque off in part: some joints may still hold`:** the release raised, naming the motors
  LeRobot could not confirm. Every other joint let go, and those may still hold.

**What has met hardware.** A name and a rest pose have. No registered robot has been probed on
hardware, and a stored camera is still mock-only too. The one real robot Roboglot has driven is
the SO-101 arm. It was reached on 2026-09-15 as `--robot lerobot:real --address COM3` on the
command line, before it had a name here at all
([adapters/lerobot/first-run.md](../adapters/lerobot/first-run.md)). On 2026-09-23 the same arm
ran 26 runs registered as `arm-01`, with a rest pose recorded under that name.

## Names

A name is a slug: lowercase letters, digits and hyphens, starting with a letter or digit, 64
characters at most. Three kinds of name are refused, because each already means something
else on a command line:

| Refused | Because |
|---|---|
| any number (`3`, `42`, `007`) | a number reads as a count, not a name |
| any adapter name (`microduck`, `lerobot`, ...) | `--robot microduck` already means `microduck:mock` |
| any `adapter-backend` slug (`microduck-mock`, ...) | that is the memory file an unregistered run of that body already opens |

A new name is refused as well when its memory and places files would be another's, and the
refusal says whose files they are. Those files are named by the name, with each run of hyphens
folded into one and the hyphens at its ends taken off. So `arm--01` and `arm-01-` would open the
files of an `arm-01` already registered, and `microduck-mock-` those of every unregistered
`--robot microduck:mock` run. Two such robots already in a `robots.json` read and run as they
did, sharing their files.

A colon is what tells the two vocabularies apart: `--robot duck-a` is a name, `--robot
microduck:mock` is a spec, and a bare word that is neither says so in one line.

## Where it lives

Robots and teams are two JSON files you can open, in one folder of your home directory.

| | |
|---|---|
| Directory | `--registry-dir`, else `$ROBOGLOT_REGISTRY_DIR`, else `~/.roboglot` |
| Files | `robots.json`, and `teams.json` for [teams](team.md) |
| Format | one JSON object, the name of each robot as its key |

### Tokens are stored in plain text

`robots.json` is not a secret store, and holds a robot's `token` and its board's `host_token`
alike. Roboglot masks both in everything it prints, including `--json`, which says only whether
each is set. `SECURITY.md` says the same.

* **On Linux and macOS** the file is readable by its owner alone (mode 0600) from the moment it
  exists.
* **On a filesystem that will not keep that mode** the file is written all the same, and the
  command says on stderr that it is readable by more than its owner. Such are vfat or exfat with
  its default mask, or some network mounts.
* **On Windows** a file takes the permissions of the folder it sits in.

### A registry that a project's `.env` names is refused

A `ROBOGLOT_REGISTRY_DIR` that came from a project's `.env`, rather than your shell, is refused
before anything in it is read or written. A registered name decides the address your shell's
robot token is sent to and the pose an arm folds to as it connects, and a project cloned from
somebody else brings its `.env` along.

Every command that reads the registry refuses it, `run`, `drive`, `serve-mcp`, `doctor`,
`robot`, `team` and `policy endpoint` among them, and so do the runs the page starts. The
command says, and exits 1:

```
✗ error: ROBOGLOT_REGISTRY_DIR comes from a .env file here, and robots and teams are read only from
         a registry this shell or --registry-dir names, since a project's .env could otherwise
         choose which address a robot's name reaches, with your shell's token, and which pose an
         arm folds to: export it in the shell, or pass --registry-dir
```

Exporting the variable in your shell, or passing `--registry-dir`, chooses that registry on
purpose, and it is read as before.

### What `robots.json` holds

```jsonc
{
  "version": 1,
  "robots": {
    "arm": {
      "spec": "lerobot:mock",
      "address": null,
      "token": null,
      "camera_url": null,
      "rest_pose": {
        "shoulder_pan": 0.0,
        "shoulder_lift": -90.0,
        "elbow_flex": 90.0,
        "wrist_flex": 0.0,
        "wrist_roll": 0.0,
        "gripper": 100.0
      },
      "llm": "fake",
      "note": null,
      "added": "2026-09-25T10:13:26Z",
      "updated": "2026-09-25T10:13:29Z"
    }
  }
}
```

Three of those fields carry more than one shape:

| Field | Shape |
|---|---|
| `camera_url` | `null`, one url as a string, or several as a list in the order given, the first being the primary. One camera is stored as a string, so a `robots.json` written by 0.9 reads back unchanged |
| `rest_pose` | `null`, or degrees per joint as `roboglot robot rest-pose` read them off the arm. `null` on every body Roboglot does not park, which is every body but the LeRobot arm |
| `llm` | `null`, a vendor on its own (`"fake"`, `"anthropic"`), or a vendor and an LLM (`"anthropic:claude-opus-5"`). One key, in the shape `--llm` takes, and stored canonically: a bare catalogue id is written back with its vendor in front |

**A file from 0.11 or earlier** still has two keys in place of `llm`, `provider` and `model`,
because nobody re-saves `robots.json` on upgrade. It reads back folded into the new shape, so
`{"provider": "anthropic", "model": "claude-opus-5"}` is the same robot as
`"llm": "anthropic:claude-opus-5"`. The next write of that robot, a `roboglot robot edit` or
anything else that saves the file, stores the new key.

A file carrying both `llm` and one of the old pair is refused by name. It says two different
things about which pilot this robot uses. Guessing which half was meant is worse than stopping
and letting you delete the line you did not want.

### How it is written and read

**Writing.** Every write goes to a temporary file of its own beside the file and is renamed over
it, so a reader never sees half of it. Nothing is serialised: two commands writing at the same
instant are a race, each leaves a whole file, and the later one is what the file holds. That is
the same bargain [memory](memory.md) makes, for the same reason.

A command killed between its write and its rename leaves its temporary file,
`robots.json.<16 hexadecimal digits>.tmp`, and the first write a minute or more after that
removes it.

**Reading is stricter than memory's.** A note an LLM wrote is worth skipping when it is
malformed, and a robot's address is not. So an unknown field or a broken file names itself and
stops the command rather than being quietly dropped or trimmed to fit. Two camera urls under a
body that reads one are refused when the file is read. A rest pose under a body that does not
park is refused when that robot is built.

### A robot this Roboglot cannot build

Such a robot is kept, from 0.21.0. Its spec may name a backend its adapter has dropped, as
`microduck:websocket` was in 0.19.0, or an adapter not installed here. Refusing it as the file
is read refused every command that reads the file, the `edit` and `remove` that would mend it
among them, so the spec is kept as written.

`roboglot robot list` marks the robot and says why, `--json` carries the reason as
`spec_problem`, and `show`, `edit` and `remove` work on it. Anything that builds it, a run, a
team, `doctor`, `serve-mcp` or `robot list --probe`, refuses it by name with the way out:

```
$ roboglot run hello-world --robot kitchen
✗ error: kitchen is registered as microduck:websocket, which this Roboglot cannot build (unknown
         backend 'websocket' for microduck; choose one of mock, jsonrpc): roboglot robot edit
         kitchen --spec microduck:<backend>, or roboglot robot remove kitchen
```

For an adapter that is missing, it says to install the package that provides it first. `add` and
`edit --spec` still refuse a spec that does not parse, in the adapter's own words.

## What a name changes

**Memory is keyed by it.** An unregistered run keys its notes by `adapter:backend`, so two
Microducks on one desk shared one file. A registered robot keys by its name, so `duck-a` and
`duck-b` keep separate notes ([guides/memory.md](memory.md),
[ADR-0034](../adr/0034-registered-robots-and-pilot-teams.md)).

**The manifest id is it.** `roboglot validate hello-world --robot duck-a` reports the robot as
`duck-a`, which is what `--robots name=spec` has always done for a team.

**The pilot can be it.** `roboglot robot add scout open_duck:bridge --llm anthropic` means
`roboglot run fetch --robot scout` uses Claude without a flag. `--llm` on the line still wins,
and the stored one still beats `ROBOGLOT_LLM`.

**Endpoints come from it.** `--address`, `--token`, `--camera-url`, `--host` and `--host-token`
on the line each override the stored one, field by field, because reaching the same robot
through a tunnel today is not renaming it. `--camera-url` overrides as a set rather than one url
at a time: pass it twice and the two you passed are the cameras for that run, stored ones
included.

**The rest pose does not.** There is no flag for it on `run`, `doctor` or `serve-mcp`. The
others are addresses and their tokens, and an address is a route to the same robot. A rest pose
is a measurement of the arm in front of you, so it changes by being recorded again or cleared
(`roboglot robot rest-pose NAME`), never by a number typed on a command line.

## Teams

With a stored team, several robots are handed one task without you retyping who they are.
`roboglot team` keeps them:

```bash
roboglot team create NAME [--robot A --robot B] [--description "..."]
roboglot team list
roboglot team show NAME
roboglot team edit NAME [--add R] [--remove R] [--description "..."] [--rename NEW]
roboglot team delete NAME
```

```
$ roboglot team create kitchen --robot duck-a --robot arm --description "the two by the sink"
✓ created team kitchen: duck-a, arm (2 robots)
  roboglot run <task> --team kitchen
```

With no `--robot` it prints what you have registered, numbered, and asks:

```
$ roboglot team create pair
robots you have registered
╭───┬────────┬────────────────┬───────────────╮
│ # │ name   │ robot          │ note          │
├───┼────────┼────────────────┼───────────────┤
│ 1 │ arm    │ lerobot:mock   │               │
│ 2 │ duck-a │ microduck:mock │ the cream one │
│ 3 │ duck-b │ microduck:mock │               │
╰───┴────────┴────────────────┴───────────────╯
which robots? (numbers or names, comma separated, empty to cancel): 2, 3
✓ created team pair: duck-a, duck-b (2 robots)
  roboglot run <task> --team pair
```

Numbers and names can be mixed, a bad answer says what was wrong and asks again up to three
times, and an empty answer cancels. Where there is no terminal to ask on, which is any script,
it says so and tells you to pass `--robot` instead.

```
$ roboglot team list
teams (--team NAME)
┌─────────┬──────────────┬────────┬─────────────────────┐
│ name    │ robots       │ status │ description         │
├─────────┼──────────────┼────────┼─────────────────────┤
│ kitchen │ duck-a · arm │ ok     │ the two by the sink │
└─────────┴──────────────┴────────┴─────────────────────┘
```

Order is kept, because it is the order the members are listed and coloured in when the team
runs. A team stores 1 to 8 robots and **runs** with 2 to 8, so a team you are still building is
stored and marked rather than refused. This is `teams.json`:

```jsonc
{
  "version": 1,
  "teams": {
    "kitchen": {
      "members": ["duck-a", "arm"],
      "description": "the two by the sink",
      "created": "2026-09-13T13:19:58Z",
      "updated": "2026-09-13T13:19:58Z"
    }
  }
}
```

### When a member goes missing

The one broken state either file can be in is a team naming a robot nobody registered.
`roboglot robot remove` will not create it: it refuses while a team lists the robot, names the
teams, and `--force` drops it from them instead.

Hand-editing the file can still create it, so every read reports it and running refuses:

```
$ roboglot team list
teams (--team NAME)
┌─────────┬────────────────┬─────────────────────────┬─────────────┐
│ name    │ robots         │ status                  │ description │
├─────────┼────────────────┼─────────────────────────┼─────────────┤
│ kitchen │ ⚠ duck-a · arm │ ⚠ duck-a not registered │             │
└─────────┴────────────────┴─────────────────────────┴─────────────┘
a robot marked as not registered was removed by hand: roboglot robot add it back, or roboglot team
edit NAME --remove it
```

Either repair works. Roboglot will not quietly run the smaller team, because a member you put
there on purpose going missing is not a detail.

## See also

- [guides/team.md](team.md) for what happens when a team runs
- [guides/memory.md](memory.md) for what each robot remembers between runs
- [guides/mcp.md](mcp.md) for `roboglot serve-mcp --robot NAME`
- [concepts/safety.md](../concepts/safety.md) for what a recorded rest pose does at the end of a
  run, and what happens when the arm cannot reach it
- [ADR-0034](../adr/0034-registered-robots-and-pilot-teams.md) for why any of this exists
