# Pilot your robots from Claude (MCP)

`roboglot serve-mcp` exposes a robot, or a team of them, as
[Model Context Protocol](https://modelcontextprotocol.io) tools over stdio. Claude Code or
Claude Desktop becomes the pilot. Roboglot's executor still sits between the LLM and every
robot, one executor per robot, with its allowlist, budgets, confirm gates and heartbeat.

**What you need.** Claude Code or Claude Desktop, `uvx`, and no hardware. The configs below
serve `microduck:mock`, the Microduck's in-memory test double. It shows the tools, the contract
and the gates working, not how a robot behaves. Its camera sends grey frames, so there is no
ball to find, and its pose is scripted.

**The shortest path.** Set up [Claude Code](#claude-code) or [Claude Desktop](#claude-desktop),
then follow [the two-minute script](#the-two-minute-script).

**In MCP mode Roboglot selects no LLM at all.** Whichever LLM you are chatting with in the
client is the one flying the robot, and Roboglot contributes the robot, the verbs and the
executor. `serve-mcp` takes no `--llm`, never consults the LLM catalogue the CLI ships, and
ignores `ROBOGLOT_LLM` even when it is set. All of that, and `roboglot list-models`, belongs to
`roboglot run`.

## Claude Code

Add the server in one of two ways, both verified against the current docs
(`code.claude.com/docs/en/mcp`, 2026-08).

**1. One command.** It has local scope by default, and `--scope project` shares it via
`.mcp.json`:

```bash
claude mcp add roboglot -- uvx --from "roboglot[microduck]" roboglot serve-mcp --robot microduck:mock
```

**2. Project file.** Commit a `.mcp.json` at the repo root:

```json
{
  "mcpServers": {
    "roboglot": {
      "command": "uvx",
      "args": ["--from", "roboglot[microduck]", "roboglot", "serve-mcp", "--robot", "microduck:mock"]
    }
  }
}
```

It has no `"type"` key, because Claude Code reads an entry with `command` as a stdio server.

Then in Claude Code: *"List the duck's verbs, then walk it forward for a second and quack."*

### Which robot `uvx` installs

`--from "roboglot[microduck]"` puts a duck in the environment `uvx` builds. The mock is the
Microduck's own, so `roboglot[microduck]` is the whole install.

The `roboglot` on PyPI is the loop and no robot, so a bare `uvx roboglot` has nothing to serve.
`uvx roboglot serve-mcp --robot microduck:mock` never reaches the tool list: it stops at
`adapter 'microduck' needs an extra`.

For another body, swap the extra for the one you own, `roboglot[lerobot]` or
`roboglot[rosbridge]` or any of the eight, and name that robot after `--robot`.

> **If you are working on Roboglot itself**, this repo ships its own `.mcp.json`. Run `uv sync`
> once first, which installs every package in the repository as an editable workspace member.
> Every robot is then in that environment, which is why the file carries no `--from`.
>
> It says `uv run --no-sync` rather than `uvx` on purpose. It serves the code in your working
> tree instead of the last release, and `--no-sync` keeps the launch from re-syncing the
> environment while the previous server still holds `Scripts/roboglot.exe` open on Windows.
>
> A server that is already running keeps the tools it started with. After changing a verb or
> upgrading Roboglot, restart it (`/mcp` in Claude Code, or a new session) or you will be
> calling the old build.

## Claude Desktop

Open Settings → Developer → *Edit Config* and edit `claude_desktop_config.json`:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "roboglot": {
      "command": "uvx",
      "args": ["--from", "roboglot[microduck]", "roboglot", "serve-mcp", "--robot", "microduck:mock"],
      "env": {"ROBOGLOT_LOG": "1"}
    }
  }
}
```

Restart Claude Desktop completely. The duck appears under *Connectors → Manage connectors*.

> **Windows note.** Desktop apps often do not see your shell `PATH`. If the server does not
> start, replace `"uvx"` with its absolute path (`where uvx` in a terminal, e.g.
> `C:\\Users\\you\\.local\\bin\\uvx.exe`). Server stderr lands in
> `%APPDATA%\Claude\logs\mcp-server-roboglot.log` (macOS: `~/Library/Logs/Claude/`).

**`env` is the reliable way to set anything for this server.** `ROBOGLOT_LOG` is `1` by default,
and shown here because this is where you would set it to `0`. Roboglot reads a `.env` from the
folder it is run in and from beside its own install. A desktop-spawned server has no shell and
starts in whichever directory the client chose, usually not yours. So a `.env` may or may not be
found, and this has not been checked against any particular client.

## The two-minute script

From nothing to Claude following a task file, on the mock:

1. `claude mcp add roboglot -- uvx --from "roboglot[microduck]" roboglot serve-mcp --robot microduck:mock` (≈20 s, first run downloads Roboglot and the duck)
2. Open Claude Code in any folder and ask: **"Use the Roboglot tools. List the verbs, grab a frame, then walk forward for a second and kick. Quack when you're done."**
3. Watch it call `robot_list` → `robot_list_verbs` → `robot_observe` → `robot_assess_task` →
   `robot_run_verb("move")` → `robot_run_verb("kick")` → `robot_say`.
4. Ask: **"Load tasks/patrol-and-quack.glot and follow it."** Now the allowlist and budgets
   apply, and the LLM has the task body as instructions.

## Tools

The client gets ten `robot_*` tools.

`robot` is the name from `--robots name=<adapter>:<backend>`, or a registered robot's name when
the team came from `--team NAME`. Omit it, or pass `null`, to address the default robot. That is
the only robot when there is one, else a stored team's first member, else the first Microduck,
else the first declared.

| Tool | What it does |
|---|---|
| `robot_list` | Every robot this server fronts: name, adapter, backend, vendor, model, embodiment, mobility, manifest id and digest, its `datasheet` as data and as one paragraph of `datasheet_text`, loaded contract, health and which one is the default. Call this first. |
| `robot_list_verbs(robot?)` | That robot's verbs from its own manifest: params, safety class, `canonical` name and `aliases`, whether it is `core`, whether it is `before_verdict` (it looks, speaks or brakes, so it runs before the pilot has judged the task), and whether its current contract allows it. |
| `robot_assess_task(robot?, verdict, reason, limits_consulted?, estimates?, needs?)` | Your verdict on whether that body can do the task, judged against the datasheet in its `robot_list` row: `feasible`, `infeasible` or `uncertain`. Moves nothing and costs no step. See [the verdict](#the-verdict). |
| `robot_run_verb(robot?, verb, params?)` | Run any verb through that robot's executor (`search_scan`, `go_to` or its alias `walk_to`, `kick`, `gaze`, `express`, …). Refusals come back as `ok: false`, and a verb the manifest does not list is a refusal too. The result carries a `log` list of [what happened behind it](#what-the-log-shows). |
| `robot_run_verbs(robot?, steps)` | Run up to 12 verbs in one call, in order, each through the executor as a `robot_run_verb` of its own, ending at the first that does not do what it was asked. See [several verbs in one call](#several-verbs-in-one-call). |
| `robot_observe(robot?)` | The `observe` verb through the executor, which counts against the budget. Returns the camera frame as a PNG image, or as a JPEG where the robot's adapter asks for that, a one-line detection summary, and the log. See [several cameras](#several-cameras). |
| `robot_say(robot?, text)` | The `say` verb, with a `log` like `robot_run_verb`. No robot here has text to speech, so it degrades: one of seven tones on a Microduck and one of the duck's own sounds on an Open Duck. A robot without a `sound` intent refuses with `ok: false`. |
| `robot_load_glotfile(robot?, path)` | Adopt a `.glot` contract on one robot. `path` is a task file, whose name ends in `.glot`, `.task` or `.brief`, or a bundled task's name, as `roboglot run` takes one. The body is returned as instructions. Team tasks are refused. See [loading a task file](#loading-a-task-file). |
| `robot_recall(robot?)` | What that robot remembers from earlier sessions and runs: the notes a pilot saved and how its recent runs ended ([guides/memory.md](memory.md)). On a body that says where it is it adds `places`, every place it knows read against where it stands, and each note saved where it knew says how far that was from them. Costs no step. The server's instructions ask the LLM to call it early. |
| `robot_remember(robot?, text, tags?)` | Keep one short fact for future sessions on that robot. Moves nothing and costs no step. The same sentence twice updates the old note. On a body that says where it is the note keeps where it stood, read off the body. Off with `--no-memory`. |

### The verdict

Until `robot_assess_task` has said whether this body can do the task, `robot_run_verb` refuses
anything that moves it (the `verdict` gate).

* **`feasible`** opens the gate, and nothing else does. One whose `needs` that robot's own
  datasheet does not meet, or does not publish, is refused before it is recorded, and the
  refusal names the need.
* **`infeasible`** names, in `could`, the robots here whose datasheets meet what the task needs,
  so it can be handed over.
* **`uncertain`** stays pending. There is no terminal to ask on, so ask the person you are
  chatting with and answer again.

Answering again replaces the earlier verdict. That is how an `uncertain` is cleared, and why an
`infeasible` does not end the session as it ends a `roboglot run`.

**When a need is refused,** answer `infeasible` if that need decides the task, or `uncertain` if
a person could know the figure. Or correct the need, if you asked more of it than the task turns
on.

**A refusal withdraws the verdict that stood before it.** So does an answer refused for its
shape: a need outside the datasheet's words, or one that is not a number. Nothing that moves the
body runs until you answer again. Where a verdict stood, the second kind of refusal ends `the
verdict recorded before this one is withdrawn, so nothing that moves the body runs until you
assess again`.

**Needs that are not refused.** The exceptions are the four
[concepts/safety.md](../concepts/safety.md#when-a-feasible-verdict-contradicts-itself) lists:

* A zero asks for nothing, and so does a `none`.
* A body that publishes no terrain, or does not move, meets `indoor_flat`.
* A `work_height_m` is not held against a robot's own verdict when its sheet publishes no
  working height band. Such a robot is still left out of `could` for a task that names one.

### Several verbs in one call

`robot_run_verbs` takes `steps`, a list of up to 12, each a `verb` and its `params`:

```json
[
  {"verb": "move", "params": {"vx": 0.15, "duration_s": 1}},
  {"verb": "go_to", "params": {"target": "unicorn"}},
  {"verb": "kick"},
  {"verb": "quack"}
]
```

It is for moves the LLM can plan from what it knows now. Each step is a call of its own to the
executor: it meets every gate, costs a step of the budget and has its own lines in the `log`.

**The chain ends at the first step that does not do what it was asked.** Nothing is retried,
reordered or changed. What comes after is not tried, because it was planned for a body that is
where the plan has it. `steps` in the answer holds the `verb`, `ok` and `summary` of each step
that ran, and the answer's own `summary` says how far the chain came. For the chain above, with no
unicorn in sight, that is the line below, and why `go_to` failed is in its own `summary`:

```
1 of 4 done; 2, go_to, did not do what was asked; 3 to 4 were not tried
```

An LLM that sends the same four as calls of their own, all in one turn, has the kick played too.

* **Every step is read before the first one runs.** A verb the robot lacks, one its contract does
  not allow, or a wrong param refuses the whole chain. The refusal names the step, and nothing
  moves.
* **`observe` can only be the last step, and it is taken wherever the chain ended.** It moves
  nothing, and after a step that failed it shows the LLM what it has to plan from. Its pictures and
  what it says of them come after the report on the steps, as `robot_observe` gives them.
* **`stop` cannot be a step,** since it would wait for the steps before it. Send it with
  `robot_run_verb`. Sent while a chain runs, it ends the chain: no later step moves the body.
* **A step's `data` is not in the answer.** Send a verb whose `data` you need with
  `robot_run_verb`.
* **A chain is one call.** A client that gives up on a call after so many seconds gives up on all
  of it: the step that is running is stopped, and no other starts.

### Several cameras

A robot with several cameras returns one image per camera from `robot_observe`, each preceded by
a `camera <name>:` line. The detection summary is the primary camera's alone, because a bearing
measured through one lens means nothing through another. A camera that gave nothing this step
costs its own picture and nothing else.

### Loading a task file

Load a `.glot` to get the guard rails and the task's own budget. Contracts, budgets and
abort flags are per robot: loading a contract on `duck` changes nothing for `arm`.

**Without one,** every verb that is not `dangerous` is allowed. The session runs on a default
budget of 40 verb steps and five minutes. An arm's `manipulate` runs segments of 10 s each, 120
s of them in all, the defaults a task file's `policy` section would otherwise set
([reference/glot-spec.md](../reference/glot-spec.md#policy-v3)).

**With one,** its `requires` (or, for `glot: 0`, its allowlist) is checked against that robot's
manifest first. Then allowlist and budgets are enforced, for that robot only.

**A file with `play: true`** also returns `play`, Roboglot's paragraphs on playing a part,
worded for a chat. Its `note` says to read them before the verdict
([guides/play.md](play.md#over-mcp)).

**The minutes** count from when the robot connected, on the clock the robot keeps. The `done`
lines and every result's budget read them against `max_minutes`, and the session's verbs are
refused once they pass it.

**What is refused:**

* A path that leads to no task file the server can read, before anything there is read:
  * by its name alone, before the system is asked anything about it: a name that does not end
    in `.glot`, `.task` or `.brief`, in ASCII letters of either case, and is no bundled task's;
    a `..` after a named part, such as `notes/../x.glot` (a leading `..` is fine); and on
    Windows a name with a colon, a device's name such as `NUL` or `NUL.glot`, and a path in
    the device namespace, `\\.\` or `\\?\` followed by anything but a drive letter.
  * once the system has answered: nothing there, a folder or a junction, a link to a file of
    any other name or to nothing, a folder the server's user may not search, and a task file
    it may not read.

  Every one of them gets the same line, whatever is or is not at the path: `no task file to
  read there: a task is read only from a file whose name ends in .glot, .task or .brief, or by
  the name of one bundled with Roboglot, so check the name and the path`.
* A file larger than 65536 bytes, before it is read.
* A frontmatter that is not valid YAML, by the error's kind and its line and nothing of the
  file's text: `frontmatter is not valid YAML: ScannerError at line 2 of the frontmatter, column
  23`.
* One the task format does not fit, by each fault's path in the format's own words and its kind,
  `verbs.allow: value_error`, with `?` for a key of the file's, and no value.
* A team **task file**. A pilot team needs one LLM per robot rather than the one LLM driving
  this session. Run it with `roboglot run` instead ([guides/team.md](team.md)).

### A team from the registry

This is the same thing by another door:

```bash
roboglot serve-mcp --team kitchen
```

Every member comes from the registry with its own address, token and camera, rather than one
value applied to all of them. Each keeps its memory under its registered name
([guides/registry.md](registry.md)). `--team` refuses `--robot`, `--robots`, `--address`,
`--token` and `--camera-url`, because the registry already answers all five.

## What the log shows

Every call that can touch a robot comes back with a `log`: a short list of plain lines saying
what happened behind it. Those are `robot_run_verb`, `robot_run_verbs`, `robot_observe`,
`robot_say` and `robot_assess_task`.

* A call the session refused still says why it was refused, whether or not it ever reached the
  executor.
* `robot_observe` appends the same thing as a final text block headed `log:`, because that tool
  answers with content rather than a dict.
* The five tools that never touch a robot carry none, having nothing to show.

Every log opens with a `tool` line and closes with a `done` line. Those are the call's own
envelope, recorded as `tool_call` and `tool_result`: what the client asked for, and what it
cost in seconds and budget.

```
tool    robot_run_verb verb='move', params={'vx': 0.15, 'duration_s': 1} on microduck
verb    move(vx=0.15, duration_s=1) from mcp
->      move x10 over 0.9 s (vx 0.15, vy 0, wz 0)
->      stop
<-      move ok: walked vx=0.15 vy=0.00 wz=0.00 for 1.0s (0.0 s, 11 intents)
done    ok in 0.0 s budget: step 1/40, LLM calls 0/40, 0.0/5 min
```

**Two clocks.** The seconds on a verb's `<-` line and on its `done` line are the wall clock's. A
burst's `over` and the budget's minutes are counted on the robot's own clock, which on a mock
moves only as its verbs sleep. The burst above spans 0.9 of the mock's seconds, in a call that
took under a tenth of a wall second.

### The gate line

A `gate` line appears whenever a rule fires, and says which one: `gate allowlist: refused verb
'kick' is not in this task's allowlist (quack, walk, stop)`. That is the difference between a
refusal you can act on and an `ok: false` you cannot.

The executor's gates are listed in [concepts/architecture.md](../concepts/architecture.md),
[`verdict`](#the-verdict) among them. Loading a `.glot` starts a new task and shuts that gate
again.

Two more belong to the server itself:

* **`session_aborted`:** that robot's session has already aborted. Either its heartbeat gave up
  or a contract's `abort_when` fired, and every further call except `stop` is refused.
* **`no_sound_intent`:** `robot_say` reached a body with nothing to say it with.

### Where the rest of the log goes

The list is capped at thirty lines per call, so a long approach or a long chain does not fill the
LLM's context. The uncapped version goes to the server's stderr, which is
`%APPDATA%\Claude\logs\mcp-server-roboglot.log` on Windows and `~/Library/Logs/Claude/` on
macOS.

* Each call is one block, written when it ends, so two calls at once do not interleave.
* Anything belonging to no call, such as the heartbeat noticing the link is gone, is written at
  once.

**To turn it all off,** pass `--no-log`, or set `ROBOGLOT_LOG=0` in the server's environment.
The variable suits a desktop config, because it needs no change to the command line. Either
drops the `log` key from the five results that carry one and the blocks from stderr. What is
left is the executor's own two lines per verb, the call and what came back.

Under `roboglot run` the same flag only decides what you watch, because the run directory gets
its log either way. An MCP session writes no run directory, so no other copy is kept.

### What it cannot show

Over MCP the pilot is the client, so the LLM, its reasoning and its token counts live in Claude
Code or Claude Desktop. Roboglot never chose an LLM, never read a key for one, and never counted
a token against one.

There is no cost figure here either, for two reasons. Those tokens are billed to whichever
subscription or key is driving the session, so they are the operator's to account for. And an
MCP session has no run boundary to total anything over: it begins when the client spawns the
server and ends whenever the chat does.

<details>
<summary>The key was called <code>trace</code> until 0.11</summary>

When `trace` went in 0.11, it was the one place the old spelling went outright rather than being
carried beside the new one for a release.

A person who typed an old flag that release got a yellow line naming the new one, and the
command still ran. An LLM gets no such line: it learns the key from the tool description on
every call, which is the only place it could be told. A result carrying both spellings would
hand it up to thirty lines twice on every call, paid for in context each time. The flags have
one spelling again as well, since 0.12.

</details>

## Useful flags

Each line starts the server with one of them:

```
roboglot serve-mcp --glotfile find-and-kick            # start with a contract loaded
roboglot serve-mcp --glotfile find-and-kick --lock-glotfile   # and refuse a file that asks for more
roboglot serve-mcp --dry-run                           # intents are logged, never sent
roboglot serve-mcp --yes                               # allow confirm-gated verbs (no terminal to ask)
roboglot serve-mcp --robot microduck:jsonrpc --address tcp://127.0.0.1:9870   # real robot, experimental
roboglot serve-mcp --robots duck=microduck:mock,arm=lerobot:mock              # a team: robot_* tools, one executor each
roboglot serve-mcp --team kitchen                                            # the same, from a stored team
roboglot serve-mcp --no-log                            # no result carries a log of what happened
```

A line that names no robot serves the one adapter installed, on its `mock`, and is refused where
several are installed.

### A policy server for an arm

`--policy-url` names the policy server a real LeRobot arm, `lerobot:real`, hands its `pick` and
`manipulate` segments to. That server is `roboglot policy serve`
([guides/policies.md](policies.md), [the arm's
page](../adapters/lerobot/README.md#a-policy-in-a-process-of-its-own-roboglot-policy-serve)).

* **The token.** `--policy-token`, or else `ROBOGLOT_POLICY_TOKEN`, or else the token file the
  server wrote.
* **At the start.** The policy server is asked what it serves as `serve-mcp` starts, and one
  that does not answer refuses it. So does a policy the arm's connect finds does not fit it,
  before any torque. `serve-mcp` then says the connect's sentence and exits 1, as `roboglot run`
  does, rather than printing a traceback that leaves the client only a closed connection.
* **`--accept-other-frame`** lets a policy learned on an arm calibrated another way connect,
  with every goal it answers still clipped to this arm's travel, as on `roboglot run` ([the
  arm's page](../adapters/lerobot/README.md#whether-the-policy-fits-the-arm)).
* **`--no-async-chunks`** has the arm wait for every chunk the policy answers with, as there.
* **`--yes` is needed,** since both verbs are confirm gated.
* **Both are refused with `--robots` or `--team`,** since one policy server drives one arm.
* **One segment at a time.** A `pick` or a `manipulate` sent while one runs is refused, so wait
  for it or send `stop` first. A call the client cancels mid-segment is charged the seconds its
  segment ran.
* **`--controller` is refused.** Over MCP the client is the pilot, and
  `roboglot run --controller vla` needs a person at a terminal to say whether the arm did the
  task ([the arm's
  page](../adapters/lerobot/README.md#a-scripted-pilot-that-a-person-judges---controller-vla)).

A task file loaded with `robot_load_glotfile` holds `manipulate` to its own `policy` section:
its listed instructions, its segment and its total. A second file loaded after it is held to its
own. The seconds of segments the session has run still count under each file it loads, those run
before the first file was loaded among them.

### A board on the robot

`serve-mcp` takes `--host`, `--host-token` and `--detector` as `run` does
([guides/jetson.md](jetson.md)). It never runs on the board `--host` names: the client spawns it
on your laptop as always.

* **What it adds.** The board's camera joins the robot, and the board's detector can read its
  frames. `robot_list` and the server's startup log name the detector in use.
* **A board whose daemon does not answer** refuses the server before it starts.
* **With `--robots` or `--team`** either `--host` or `--detector` is refused, because one board
  is one camera and one detector and a team has several bodies.

What has been run: on 2026-11-15
`roboglot serve-mcp --robot microduck:mock --host 127.0.0.1:19874` answered an `initialize`
handshake against Roboglot's daemon serving a board made of files and a fake camera, not a
Jetson. `robot_list` named `color_blob`, the colour detector on this machine: a mock keeps it,
and that daemon was started with `--no-detect`.

## Driving a real LeRobot SO-101 arm from Claude

That one has a page of its own: [Part 2 of the first
run](../adapters/lerobot/first-run.md#part-2-from-claude-over-mcp). An arm wants a calibration,
a rest pose and a Python 3.12 environment in place before a client is pointed at it, and a
session moves the arm at both ends on its own.

## Driving a real Open Duck Mini from Claude

A real Open Duck Mini needs three flags, because its camera is a separate HTTP service on the
robot and its bridge wants a token. Nothing has been run against a real duck:
[adapters/open_duck/README.md](../adapters/open_duck/README.md) and its
[bring-up checklist](../adapters/open_duck/hardware-checklist.md).

Tunnel both ports rather than exposing them (`ssh -L 9871:127.0.0.1:9871 -L 9872:127.0.0.1:9872 your-pi`),
then:

```json
{
  "mcpServers": {
    "duck": {
      "command": "uvx",
      "args": ["--from", "roboglot[open_duck]", "roboglot", "serve-mcp",
               "--robot", "open_duck:bridge",
               "--address", "tcp://127.0.0.1:9871",
               "--camera-url", "http://127.0.0.1:9872/snapshot.jpg"],
      "env": {"ROBOGLOT_DUCK_TOKEN": "the token from /etc/roboglot/duck-bridge.token"}
    }
  }
}
```

The verbs Claude is offered come from what that duck reports at connect, not from the
description, so a duck with no camera or no head has fewer.

### Somebody must watch it walk

Nothing on the duck sees a fall when its runtime reports no fall signal, and it has no
`stand_up`. So `roboglot run` and `roboglot drive` ask whether somebody is watching before it
walks. This server asks nobody and lets Claude walk it as before, and says so instead.

It reads the duck once, when Claude first assesses a task that can make it walk, and stderr then
has:

```
roboglot-mcp WARNING open-duck-01: nothing on this robot detects a fall, and it has no way to get up. Roboglot will not know it is down, no verb will refuse because it is, and this task can make it walk. Keep it on a stand with a hand near the power switch, and watch it. Nobody is asked here whether they are watching it, so somebody must be.
```

The server's instructions are written before the duck connects, so they cannot say it. A
`feasible` or `uncertain` reply to `robot_assess_task`, which every move waits for, carries the
same words in `warning`, ending
`tell the person you are chatting with before anything moves it.`

* A duck whose state cannot be read then is warned of all the same, in words that begin by
  saying the read failed. It is read again at the next assessment.
* A task that cannot make the duck walk says neither.
* A team server says it for each member whose body is like that.

## Safety in an MCP session

There is no terminal in an MCP session to ask a person on. What stops the body when Roboglot
goes quiet is the body's job, not the server's, and it differs per robot. Read
[concepts/safety.md](../concepts/safety.md) before an MCP session drives hardware.

### Verbs that need a person

Confirm-gated verbs are **refused** unless the server was started with `--yes`, and the refusal
text tells the LLM why. A `dangerous` verb is refused even then, since `--yes` is nobody being
asked: it runs only from a terminal, where a person answers it.

### `stop`, and a robot whose link fails

One heartbeat per robot runs for the whole session. If a robot's transport fails, that robot has
already been stopped, and every later call to it is refused with a `session_aborted` gate.
`stop` is never refused, because an aborted session is exactly when a pilot reaches for it. The
other robots in the team carry on.

A `stop` called while another call is still running a verb ends that verb before its next twist,
and so does one called while the verb is still reading the body's state. The verb comes back
failed, saying why, and for a walk or a scan how far it got. `abort_when` does not count it as a
failure. A verb that moves the body does not start at all once a stop has overtaken it, which it
can while it reads the body's state
([ADR-0067](../adr/0067-a-stop-ends-the-verb-beside-it-and-a-newer-command-ends-the-one-it-finds-moving.md)).

**The verbs a `stop` ends.** Each is marked the same way:

* **`move`, `go_to`, `search_scan` and `approach_and`,** as Roboglot ships them.
* **The arm:** `move_joints`, `gripper` and `place`.
* **The XLeRobot, the AlohaMini and the ToddlerBot:** the verbs they bring.
* **The Microduck:** `stand_up`, `kick`, `sit`, `stand` and `grab`.
* **The Open Duck Mini:** `express`.

**What the body does then.** After `kick`, `sit`, `stand`, `grab` and `express`, the answer says
the robot plays out what it was sent, since a stop ends no skill on those robots. On the
XLeRobot and the AlohaMini a stop holds the arm where it stands, where a reading from after the
stop began says where that is. Otherwise the arm goes on to the goal it was sent, and an arm sent
a goal while the stop went on may go on to that one. The answer says which.

### When the session starts

Every robot connects at startup, in the order given. If one cannot, the server stops and
disconnects the ones that did, rather than fronting a team with a hole in it.

**A robot with a recorded rest pose,** which today means a LeRobot arm, is driven to that pose
as part of connecting, before the heartbeat starts. So the arm this session is handed is the arm
the last one put down rather than wherever it was left.

* **An arm that cannot get there** is not a robot this session fronts. The connect fails with
  `the arm did not reach its rest pose`, and by the rule above the server stops.
* **A pose recorded past the travel** the arm's calibration recorded is parked at the edge of
  that travel, which counts as getting there. The server logs once which joint is free to settle
  the rest of the way
  ([adapters/lerobot/README.md](../adapters/lerobot/README.md#a-pose-past-the-travel)).
* **A real arm with no pose recorded** is refused before anything connects, `--dry-run` or not.
  At the end there would be nothing to fold it to, and it would be left holding itself up
  wherever it stopped. Recording one is `roboglot robot rest-pose NAME`
  ([guides/registry.md](registry.md)).
* **A mock with none** ends the way it always did.
* **A session started with `--dry-run`** moves nothing at either end.

### When the session ends

Whether the client closed it or died with a call in flight, the order is:

1. **Every robot is sent its `stop`,** all at once. Each is waited for as long as that robot's
   own `stop` verb is given, and left to go on by itself after that.
2. **Only then is each robot put down in turn.** A pause it granted a robot it met is waited
   out, an arm is folded, and its transport is closed.

The stops go first because nothing runs in a process killed outright. A stdio client ends the
server a fixed grace after it closes the server's stdin, and the MCP Python SDK's own client
waits two seconds. A kill during a pause or a fold finds every robot already sent its stop.

**The fold** is the same move to the rest pose, between the `stop` and the disconnect. That is
the only window where putting the arm down changes whether it falls once torque is released.
Where the arm is not at that pose, torque is left on and it holds itself up instead of dropping.
[concepts/safety.md](../concepts/safety.md) has the line it prints and what to do about it.

**Ctrl-C, when you run the server from a terminal,** means stop while the server closes:

* **A fold under way** stops where it is, and the arm is held there and said to be. A fold that
  does not end when told is told twice, and said to have gone on if it still does. One that goes
  on to its end after the press is said to have done so.
* **No fold starts** on any robot from that press on, and each arm is said to be held where it
  stands.
* **Every robot's transport is still closed** and its line said. The stops run to their end
  through a later Ctrl-C, each for as long as a stop is given. Each close runs for as long as
  the body says its close can take, or 30 s where it says nothing, as `roboglot drive` waits.
* **A close still going after that** is said to be given up as the server ends, with what to do.

A Ctrl-C during an arm's fold at start-up stops it the same way, and every robot that had
connected is closed.

## Why not from my phone yet

Both setups above are *local*, so the Claude mobile app cannot reach them. `roboglot serve-mcp`
speaks the `stdio` transport and nothing else (`mcp.run(transport="stdio")` in
`roboglot/mcp_server.py`). So the client spawns it as a subprocess on the same machine and talks
to it over stdin and stdout. It lives exactly as long as that process does. A Jetson does not
change where the server runs ([a board on the robot](#a-board-on-the-robot)).

That would need a remote connector: a server that runs persistently somewhere reachable over the
network, with its own address and its own authentication. Roboglot is not that today, and no
flag makes it one. Four things would have to land first:

- an HTTP or SSE transport option in `serve()`, instead of `stdio` only,
- a long-lived process rather than one spawned per client session,
- a reachable address for it (a tunnel, or a small always-on host next to the robot),
- authentication and session isolation, which the server does not have because it assumes
  one trusted local pilot.

None of that is built. It is on the roadmap, and it is worth wanting: the robot is the thing
you would most like to poke at from the sofa.
