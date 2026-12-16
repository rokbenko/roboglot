# Adapters: write one in a day

An adapter is how a robot joins Roboglot. It answers one question, "what is this body and what
can it do", as a `RobotManifest`, and it moves the body through intents the robot's own
controllers execute. Everything else is shared: the loop, the executor, the `.glot` contract and
the MCP server. This page is the recipe for a robot Roboglot does not know.

The reasons are in [ADR-0017](../adr/0017-robot-adapters-and-manifest.md),
[ADR-0018](../adr/0018-core-verbs-extensions-aliases.md) and
[ADR-0022](../adr/0022-per-adapter-upstream-refs.md).

> [!NOTE]
> An entry point is the whole of the contract. A robot Roboglot has never heard of can be
> published to PyPI by anyone, and `roboglot list-adapters` finds it the moment it is installed.
> The rest of this page is written for an adapter that lands in this repository, because that is
> the longer version. [Publishing one yourself](#publishing-one-yourself) says which of it you
> can skip.

## The shortest adapter that works

It is a package with three things in it.

**An entry point,** which maps the robot's name to its module in the package's
[`pyproject.toml`](#the-packaging-from-a-real-one). The `roboglot.adapters` group is the only
way the core finds an adapter.

**Four functions in that module,** the same on every adapter package:

```python
# static: no SDK import, no socket
def describe(backend: str, robot_id: str | None = None) -> RobotManifest: ...


# extension verbs and core overrides, keyed by canonical name
def implementations() -> dict[str, Verb]: ...


# named predicates the manifest references
def conditions() -> dict[str, Precondition]: ...


# the backend, imported lazily
def make(
    backend: str,
    *,
    robot_id=None,
    address=None,
    camera_url=None,  # one url, a sequence of them, or None
    token=None,
    rest_pose=None,  # {joint: degrees} read off the body, or None
) -> RobotAdapter: ...
```

**A `mock` backend,** which `make()` builds
([Backends](#backends-mock-first-then-whichever-route-the-robot-leaves-you)). The module lists
it in `BACKENDS`, a tuple of names, because `--robot` refuses a backend that is not there.

Install the package, and the name works everywhere `--robot` does. `roboglot.adapters.factory`
reads the group, checks the module is really importable (an editable install keeps metadata for
a module somebody has since moved) and asks yours for the body.

Copy `adapters/rosbridge/src/roboglot_rosbridge/__init__.py` for the smallest complete example.

### What the four functions owe the core

* **`describe()` must never import an SDK.** `roboglot validate --robot`,
  `roboglot list-verbs --robot`, `roboglot announce` and `doctor` use it.
* **`make()` imports the backend module lazily.**
* **`make()` accepts all five keywords,** even where the body has nothing to do with one,
  because the factory calls every adapter the same way. The Microduck takes `token` and does not
  use it, since `robotd`'s socket has nothing to authenticate to.

Two of the five arrive in a shape your body may not want. Both have a helper in
`roboglot/adapters/base.py` that answers for you:

| Keyword | What arrives | What you do |
|---|---|---|
| `camera_url` | whatever `--camera-url` was given, as a tuple, because the flag repeats | `one_camera_url(camera_url, spec=...)` for a body with one camera: it returns the url or refuses the second with a message naming who takes several. A body that genuinely reads more (today that is `lerobot:real`, and `MULTI_CAMERA_SPECS` is the list) keeps the whole tuple and implements `get_frames()`. It gives each frame the name its url asked for, because that name is what the LLM, a pick policy observation and `frames/NNNN-<name>.png` tell the views apart by |
| `rest_pose` | degrees per joint, from the registry, for a body that parks | drive to it, or `refuse_rest_pose(name, rest_pose)`, which raises when one is present. Never accept it and ignore it: the only way one reaches a body that does not park is a hand-edited `robots.json`, and a file that says something untrue names itself rather than being quietly dropped |

## The shape

An adapter is its own distribution, and one folder holds it:

```
adapters/<name>/
  pyproject.toml    # the distribution: its name, the core as a dependency, the entry point
  README.md         # what this body is, in a screen, and the extra that installs it
  src/roboglot_<name>/
    __init__.py     # the manifest, the adapter class, and the four functions the factory calls
    verbs.py        # extension verbs and named preconditions (only if the robot has any)
    mock.py         # a backend that runs offline and does what the test says
    <real>.py       # the SDK backend, EXPERIMENTAL until run against the target
    upstream_api.py # every SDK name you spell, VERIFIED or UNVERIFIED, with a pinned link
docs/adapters/<name>/README.md
tests/test_<name>_adapter.py
```

The import name is `roboglot_<name>`, with an underscore, and the distribution name is
`roboglot-<name>`, with a hyphen. Nothing is imported as `roboglot.adapters.<name>` any more:
that package holds only what every adapter shares, which is `base.py`, `manifest.py`,
`catalogue.py` and `factory.py`.

### The eight Roboglot ships

`uv pip install roboglot` installs the loop and no robot. Each body is a package of its own,
fetched by its extra (`roboglot[lerobot]`, and `roboglot[robots]` for all eight).

| Robot | Package |
|---|---|
| `microduck` | `roboglot-microduck` |
| `lerobot` | `roboglot-lerobot` |
| `rosbridge` | `roboglot-rosbridge` |
| `open_duck` | `roboglot-open-duck` |
| `xlerobot` | `roboglot-xlerobot` |
| `alohamini` | `roboglot-alohamini` |
| `toddlerbot` | `roboglot-toddlerbot` |
| `rosarm` | `roboglot-rosarm` |

They have no privileges you do not have but their names. The core takes each of the eight only
from its own package, and an entry point under one of them from any other distribution is left
out, which `roboglot list-adapters` and `roboglot doctor` say beside the name.

### The packaging, from a real one

[`adapters/lerobot/pyproject.toml`](../../adapters/lerobot/pyproject.toml) is the shortest
complete example, and every line of it is load-bearing:

```toml
[project]
name = "roboglot-lerobot"
dynamic = ["version", "readme"]
description = "The LeRobot SO-101 arm adapter for Roboglot. Install it as roboglot[lerobot]."
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
requires-python = ">=3.11"
dependencies = ["roboglot>=0.35.0,<0.36"]

[project.optional-dependencies]
sdk = ["lerobot[feetech]>=0.7,<0.7.2; python_version >= '3.12' and python_version < '3.14'"]

[project.entry-points."roboglot.adapters"]
lerobot = "roboglot_lerobot"

[tool.hatch.version]
path = "src/roboglot_lerobot/__init__.py"

[tool.hatch.metadata.hooks.custom]
path = "hatch_build.py"
folder = "adapters/lerobot"

[tool.hatch.build.targets.wheel]
packages = ["src/roboglot_lerobot"]

[tool.hatch.build.targets.sdist]
include = ["src", "README.md", "LICENSE", "NOTICE", "pyproject.toml", "hatch_build.py"]

[tool.uv.sources]
roboglot = { workspace = true }
```

| Line | Why it is that way |
|---|---|
| `license-files = ["LICENSE", "NOTICE"]` | a build reads only the project's own folder, so each adapter here keeps a copy of the root's two files, and an empty `py.typed` beside its `__init__.py`, or neither ships. `tests/test_workspace.py` holds the copies to the root's, byte for byte, and the classifiers and the links the real file also carries to the core's |
| `dependencies = ["roboglot>=0.35.0,<0.36"]` | the core is the dependency, never the other way round. The window is narrow because the manifest model and the intent vocabulary are the interface, and they move with the core, only ever in a minor. So an adapter published from somewhere else allows the whole minor, `roboglot>=X.Y,<X.Y+1`, and takes every patch of it. Roboglot's own eight start the window at the release they ship in instead, `roboglot>=X.Y.Z,<X.Y+1`, so one from a patch never installs beside a core from before it ([RELEASING.md](../../RELEASING.md)) |
| `[project.optional-dependencies] sdk` | the library the real backend imports, and only that backend. A machine without it still gets `lerobot:mock`, still validates a `.glot` against the arm and still prints it in `list-adapters`. `roboglot[lerobot]` in the core pins `roboglot-lerobot[sdk]`, so the extra a reader types buys both halves |
| the environment marker | LeRobot runs on Python 3.12 and 3.13 and pulls torch. The marker is what keeps the lock solvable on 3.11, and on 3.14 and newer, where this package still installs and the mock still runs |
| `[project.entry-points."roboglot.adapters"]` | `lerobot = "roboglot_lerobot"` is the robot's name mapped to the module carrying `describe`, `make`, `implementations` and `conditions` |
| `[tool.hatch.version] path` | the version lives in `src/roboglot_lerobot/__init__.py` as `__version__`, because an adapter's sdist holds only its own source and cannot read the core's. `scripts/set_version.py X.Y.Z` writes all nine at once, the core's among them |
| `[tool.hatch.metadata.hooks.custom]` | **in this repository only.** The `README.md` is the package's PyPI page, which never changes once published, so `hatch_build.py`, a copy of the root's, moves its links to files in this repository from `main` to the release's tag at build time. It reads a relative link from `folder`, where the README sits. `dynamic` leaves `readme` to it, and the sdist takes the copy, since hatchling builds no wheel from an sdist that left it out. `tests/test_pypi_readme.py` holds every copy to the root's, byte for byte, and each built page to the tag. An adapter published from somewhere else writes `readme = "README.md"` and its links in full |
| `[tool.uv.sources] roboglot = { workspace = true }` | **in this repository only.** It points the dependency at the checkout instead of PyPI, which is what makes `uv sync` install the core and all eight editable. An adapter published from somewhere else deletes this block and depends on the released core |

The `README.md` is the package's PyPI page. Keep it to what the body is, the one command that
installs it, what has actually been run against hardware, and a link to the full page under
`docs/adapters/`.

## The manifest decides what exists

A verb that is not in the manifest does not exist: not in the registry, not in the MCP tool
list, not in `.glot` validation, not in the prompt. So the manifest is where honesty lives. Its
rules are enforced by the model itself
([reference/manifest-spec.md](../reference/manifest-spec.md)).

### The verbs

- **Core verbs need what they need.** Declare one the body cannot support and the manifest
  refuses to build.
  - `observe` needs a camera.
  - `move` and `go_to` need the `twist` intent and mobility.
  - `search_scan` needs a camera and either `twist` or `gaze`.
  - `say` needs `sound`.
- **Extension verbs are the robot's own** (`kick`, `express`, `move_joints`). Declare them with
  `verb_spec(verb, core=False)` and supply the implementation from `implementations()`. Reusing
  a name another robot uses (`move_joints` on the LeRobot arm and on the XLeRobot) is how
  `requires: [move_joints]` is satisfied by both.
- **`stop` is universal**: present on every manifest, always allowed, never gated.
- **Aliases are not yours to declare.** `get_frame`, `walk_to` and `walk` live in
  `roboglot/verbs/aliases.py`. A manifest names the canonical verb.
- **Preconditions are names**, with the predicate supplied by the adapter's `conditions()`:
  `{"kick": ["standing"]}` means the executor asks your `standing(state)` before every kick.

### Which verbs run before the verdict

The feasibility gate has to know which extension verbs may run before the pilot has judged the
task.

- **A verb shipped in this repository** is classified in `roboglot/verdict.py`, as one that
  looks, speaks or brakes (`BEFORE_VERDICT`) or as one that moves the body and waits for a
  feasible verdict (`MOVES_THE_BODY`). A test refuses to pass until every shipped verb is in one
  or the other.
- **A verb Roboglot never ships cannot be put in either set,** because that test rejects a name
  no shipped adapter offers. So it waits for the verdict unless its `Verb` carries
  `read_only=True`.

That flag is you saying the verb sends no intent. The gate lets it through for the same reason
it lets `observe` through: a pilot has to be able to `locate` the thing before it can judge
whether this body could reach it.

> [!WARNING]
> `read_only` is taken on trust by the verdict gate. A verb carrying it runs before the pilot
> has judged the task, so the flag on a verb that actually sends an intent lets it move the body
> before any verdict. Nothing can check it for you: put it on a sensor and on nothing else. Under
> `--dry-run` such a verb runs against real hardware too, and what it sends through the transport
> is refused there, whatever the flag says.

A dry run can hold back only what goes through `ctx.transport`, so [everything a verb does to
the body has to](#everything-a-verb-does-to-the-body-goes-through-its-transport).

### The body

- **`safety_authority` says who stops the body when Roboglot goes quiet.**
  `native: none, deadman: false` is a legitimate answer. A wrong `deadman: true` is not.
- **`limits`** are what the core verbs clamp to (`max_vx`, `max_vy`, `max_wz`, `gaze_yaw_deg`).
  Leave one out and the schema bound applies.
- **The `datasheet` is the body as numbers**, so a pilot can refuse a task before anything
  moves: what it weighs, carries and reaches, what it holds with, what it is rated for and what
  it cannot do whatever the task says
  ([reference/manifest-spec.md](../reference/manifest-spec.md#the-datasheet)).
  - Every figure carries a confidence and a source.
  - A figure the maker never published is left out rather than guessed at. The prompt renders an
    absent one as "not published" and tells the pilot to answer `uncertain` where a task turns
    on it.
  - The same sheet describes the body on every backend, which is part of why `digest()` matches
    across them.
- **`digest()`** is the capability fingerprint discovery advertises. It ignores `id` and
  `backend`, so the Microduck described over `mock` and over `jsonrpc` hashes the same.

## The adapter class

A `RobotAdapter` is a `RobotTransport` plus self-description. Wrap your backend and delegate:

| Method | What it does |
|---|---|
| `connect()` | returns the manifest |
| `disconnect()`/`close()` | release the backend |
| `get_state()` | returns a `RobotState` (`posture="unknown"` is fine for a body without postures, `holding` is for grippers) |
| `get_frame()` | returns a PIL image or `None` |
| `send_intent()` | maps an `Intent` to the SDK |
| `health()` | is informational and never raises |
| `heartbeat()` | is the watchdog and raises `HeartbeatError` |

Two more are optional, and a body without them is the common case. A body Roboglot does not park
has neither.

* **`get_frames()`** returns a `CameraFrame` per camera with exactly one marked `primary=True`,
  and only a body that reads several needs it. Callers ask through `frames_of(transport)`, which
  falls back to `get_frame()` wrapped as a single frame, so one camera and four are read the
  same way.
* **`go_to_rest()`** drives the body to the pose it was built with. It answers a `RestResult`
  rather than raising, because every caller is a teardown or the first moment of a run, and a
  teardown that raised would cost the body its disconnect.

### The intents

Intents are the whole vocabulary between verbs and backends: `move` (a twist), `look` (a gaze
point), `sound`, `do` (a named skill, `antennas:wiggle`, `policy:pick:cup`), `joint`, `gripper`,
`enable`, `pose`, `stop`. A backend answers each with an `Ack`. A refusal is data
(`accepted=False, reason=...`), never an exception.

## Backends: mock first, then whichever route the robot leaves you

A backend takes a verb's intents: a mock offline, or the code that reaches the robot.

**Write `mock` before anything else.** It runs offline, records intents, serves a synthetic
frame if the body has a camera, and lets every verb, every executor gate and the detector run in
the test suite.

**A fake must never be kinder than the robot.** If the real backend cannot report a position,
the mock reports `None` too, even though it knows where it is. If a real stop cannot hold the
arms, the mock's cannot either. A mock that is easier than the body is a task that passes here
and fails there, and it is the only kind of bug this repository cannot catch for you.

### The real backend

Its shape depends entirely on what the robot gives you. Three of the eight adapters import an SDK,
one of them through another's. The others could not.

| Route | When | Who does it | What it costs |
|---|---|---|---|
| **Import the SDK** | upstream ships an installable package with a client | `lerobot:real`, `rosbridge:ws`, and `rosarm:ws` through rosbridge's builder | an optional extra, a lazy import inside `connect()`, a lock around a synchronous SDK |
| **Speak its wire** | upstream ships a host process but publishes no package to an index, or installing it would drag in torch and a Python floor | `xlerobot:zmq`, `alohamini:zmq` | reading the wire from source rather than the docs, and owning the framing yourself |
| **Ship the robot side** | upstream has no network API of any kind | `open_duck:bridge`, `toddlerbot:bridge` | a daemon in `bridge/`, a protocol you define at both ends, and everything below |

One backend takes two routes at once. **`alohamini:zmq`** speaks the wire of upstream's host and
ships a robot side for its arms. Upstream's own host leaves them limp, so the arm verbs need
Roboglot's host from `bridge/alohamini/`.

Whichever route:

* **Import upstream inside `connect()`** and raise
  `AdapterNotInstalled(name, "roboglot[extra]")` on `ImportError`, so a machine without the
  extra still validates, lists and mocks the robot. It prints as
  `adapter 'lerobot' needs an extra: uv pip install 'roboglot[lerobot]'`, which is the whole of
  what a reader has to do about it.
* **Serialise access** under one lock in a worker thread with a deadline, unless you have read
  that it is thread-safe.
* **Take injectable clients** (`client=`, `robot=`, `ros=`) so the tests drive the mapping with
  fakes.
* **Put the library in your own `sdk` extra.** An adapter whose robot side you ship needs no
  extra at all: `open_duck` and `toddlerbot` declare none.

### If you speak a wire

You own the framing, so you own the failure modes that come with it.

- **Nothing on a wire is timestamped unless you make it so.** Stamp on arrival, expose the age
  in `extras`, and turn "no observation lately" into a `HeartbeatError`, or a cached reading
  will be served as a fresh one and a stopped robot will look like a moving one.
- **A socket may drop your older message.** ZeroMQ's `CONFLATE` keeps only the newest, so two
  intents in one tick become one. Roboglot's answer on both ZeroMQ bodies is a single writer
  that re-sends the whole desired action, rather than a mirror of the robot's state.
- **A partial payload can mean something else entirely.** The AlohaMini's older host indexes three
  velocity keys with no `.get()`, so omitting one discards the whole action, arms included, and its
  newer one discards it for a key too many.
  Route every verb through one payload builder rather than composing dicts at each call site.
- **Refusal is data.** Whatever the socket raises when the host dies, the pilot should get an
  `Ack(accepted=False)` naming the address, not an exception through the executor's catch-all.

### If you ship the robot side

The Open Duck Mini v2's runtime reads a local gamepad and nothing else. So the adapter needed a
companion daemon that runs on the robot, in `bridge/<name>/` at the repository root rather than
inside the adapter package. Three rules for yours:

- **It must never import `roboglot`,** because Roboglot's dependencies do not belong on a 512 MB
  board.
- **It ships in the core's sdist and in no wheel at all,** because a Raspberry Pi copies the one
  file it needs rather than installing anything.
- **It should be testable with no hardware,** which in practice means a `--fake` mode and a pure
  core the tests can drive directly.

What they actually cost, beyond writing it:

- **A handshake that reports what is really there**, and a `connect()` that narrows the manifest
  from the answer. A capability the daemon reports is a verb Roboglot will offer, so it must
  report what loaded rather than what a flag claimed.
- **A protocol version, and a refusal on mismatch.** The daemon on the robot is one somebody
  installed months ago.
- **Whatever the robot's own runtime does not do.** The Open Duck's daemon feeds a loop that
  already exists. The ToddlerBot's owns the loop, because upstream's `step()` is a no-op, and
  that difference is most of the size difference between the two.
- **A keepalive, if silence means something.** Where the robot's deadman fires on silence,
  something has to say the client is still there while a long verb runs, because the executor
  sends one command and then waits.

## The rules that keep a body safe

These four hold whichever route you took.

### Everything a verb does to the body goes through its transport

That is `ctx.transport`, the transport the verb is handed, and a verb moves the body only
through `ctx.transport.send_intent`. There a dry run holds a verb back, whatever it is called or
flagged:

- **It lets through** the transport's reads, and plain data.
- **It refuses** `send_intent`, `stop` and every other method, the body's own motion methods
  among them. It refuses every other value too, your backend behind the public `transport`
  attribute every shipped adapter has among them.
- **A refused verb fails** with `[dry-run] <verb> tried to send <what>, and a dry run sends
  nothing to the body`.

A verb that reaches its body any other way, an SDK handle, a socket, or the adapter held from
before the call, sends on a dry run as well, and nothing in Roboglot can hold it back. Nor can
it hold back a verb that digs into the private fields of the transport it is handed, which no
wrapper can close. The dry run is a promise about what a verb asks its transport for, not a
sandbox.

**The reads** are `DRY_RUN_READS` in `roboglot/safety.py`: `get_state`, `get_frame`,
`get_frames`, `introspect`, `now` and `sleep`. Each is a read of the body's state, its cameras,
a bridge's own description or the transport's clock. They are what the read-only verbs Roboglot
ships call, on every body.

**A read-only verb that needs a read of its own** has two ways. Until one of the two, a dry run
refuses the call, and the verb fails there.

- **Put what it reads where those already reach,** in `RobotState.extras` for `get_state` or a
  frame for `get_frames`, and it runs on a dry run as it does on any other.
- **Add the method's name to `DRY_RUN_READS`** in Roboglot itself, with a test that it sends
  nothing to the body, which is what `introspect` is there for.

**Plain data** is a number, a string, a boolean, bytes, None, an enum member, and a tuple, a
list, a set, a dict or a dataclass whose contents are all plain. A list, a set, a dict or a
dataclass that is not frozen is handed over as a copy. The class of an enum member or a
dataclass counts with it: one that holds anything but functions and plain data has its values
refused too, such as a `ClassVar` or an `enum.nonmember` that is your backend or a method bound
to it.

### What a verb may still send once it has been ended

The executor can end a verb: the abort, the verb's own `timeout_s`, a caller that cancelled it,
a pause granted to a robot met, or a newer command. After that:

- **An intent it sends, other than `stop`,** raises the cancel again and never reaches the
  backend. So does a call to another verb other than `stop`.
- **A stop of its own** is refused as well, once a stop for it is known to have landed.
- **A verb that drives the body through some other method of its transport** is not held back
  that way. The executor sends its stop at once, cancels the verb a second time if it has not
  ended 0.3 s after the first, and leaves it behind 0.3 s later.

### Never send the body's go-limp call

`disable_motors`, `disable_torque`, `relax`, an XLeRobot `disconnect()`: stop means stop, not
collapse. This applies to teardown as much as to `stop`, and upstream's own `disconnect()` is
usually where the trap is. Four of these robots disable torque inside it (three by default, the
ToddlerBot always), so `close()` has to stop and hold rather than delegate.

There are two exceptions.

**A body that has been put somewhere it can be let go of.** A LeRobot arm with a recorded rest
pose is driven there first, or to the edge of its calibrated travel where the pose lies past it.
Only then is upstream's own torque-off allowed to happen. An arm that did not reach the pose has
that flag turned off and is left with whatever torque it has, with one line saying so
([concepts/safety.md](../concepts/safety.md)).

That is the shape any other body would have to take to earn a `go_to_rest()`: a pose the body
holds with the power off, checked before anything is released, and a refusal to release when it
is not there.

**A person holding the arm who asks.** None of these is a verb, an MCP tool or a method on the
`RobotAdapter` protocol, so no pilot can reach them
([adapters/lerobot/README.md](lerobot/README.md#the-torque-rule)).

- `roboglot run --by-hand` releases a LeRobot arm at its rest pose so the person can set the
  start.
- `roboglot robot release` folds the arm to that pose and lets go of it there.
- Only an Enter at a question that says the arm will drop, put after two folds missed, releases
  it where it stands. A run whose last rest move missed puts the same two questions.

### A backend that parks the body, or one on its way out

A real body that has to be put down before it is let go of declares that in its adapter's
module. `REST_POSE_BACKENDS` lists the backends that a run, a dry run, an MCP session and a team
refuse while no rest pose is recorded for the robot.
`roboglot.adapters.factory.needs_rest_pose(spec)` reads it before anything is built, so the
refusal names the robot and the command that records a pose, and nothing has connected.

- **The LeRobot arm's `real` is the one listed,** because an SO-101 has no brake. With no pose
  there is nothing to fold the arm to at the end, and its close keeps such an arm powered rather
  than let it fall where it stands, which would leave it holding itself up wherever it stopped.
- **Its mock is not,** having no arm to drop.
- **`doctor` and `rest-pose` never ask,** since one is a probe a person supports the arm through
  and the other is how a pose comes to be recorded at all
  ([ADR-0058](../adr/0058-letting-go-of-the-arm-means-putting-it-down-first.md)).
- **A backend listed there has to support `roboglot robot rest-pose` as well**
  (`supports_rest_pose`), or every run of it is refused with a way back that refuses too.
- **A module that declares none** needs none.

**A core beside an older adapter.** A declaration an adapter does not make reads as none. So a
core beside one of its own adapters from an older release would read `lerobot:real` as needing
no pose, and run it. pip allows that mix: upgrading Roboglot alone leaves the adapter where it
was and only warns.

Roboglot's own adapters are released with the core and carry its version (`__version__`). One
from another major or minor is refused wherever a body is described or built, with the command
that reinstalls the two together (`factory._same_release`). A third party's adapter is never
asked.

#### A backend on its way out

It declares itself in the same module, as a mapping rather than a list. `DEPRECATED_BACKENDS`
maps its name to one line saying what to use instead and the release it goes in. An adapter
retiring its backend `old` for `new` declares it like this:

```python
DEPRECATED_BACKENDS = {
    "old": "<name>:old is deprecated and is removed in X.Y.0: use --robot <name>:new",
}
```

`roboglot.adapters.factory.deprecated_backend(spec)` reads it. A declaration in any other shape,
or a line that is not a string, raises a TypeError naming the module rather than being read as
nothing.

`roboglot run`, `roboglot doctor`, `roboglot serve-mcp` and `roboglot robot list --probe` print
that line once on stderr just before they connect through the backend, and never for a robot
they do not connect. That is the warning at run time RELEASING.md asks of a removal announced a
minor ahead.

## `upstream_api.py`: never guess a name

Every SDK name you spell lives in one file as an `UpstreamRef(name, status, source, note)` with
a permalink to a pinned commit and line. `VERIFIED` means you read it there. `UNVERIFIED` means
it is your assumption, and the note says what Roboglot does about it.

Read [adapters/reading-robots.md](reading-robots.md) before the first adapter you write against
an upstream you did not choose. It collects the traps that recur across bodies, and what each
one cost.

* **`tests/test_upstream_api.py` takes one row per adapter:** the module, the files allowed to
  touch its UNVERIFIED identifiers (its own `upstream_api.py` and the backend), and the source
  prefixes every link must start with.
* **`docs/adapters/<name>/README.md` must list every ref's name** (a test checks) and carry the
  pin and the word "never" until someone has run it for real.

### What keeps a pin true

A pin is a promise to re-read, and the nightly `upstream-drift` job is what keeps it. It fetches
every file a ref cites, at the pin and at what the pin tracks. It reports each cited line that
no longer reads as it was read, with one issue per upstream that needs somebody
(`scripts/upstream_drift.py`, `.github/workflows/upstream-drift.yml`).

What makes a module readable by it:

* **Anchor every ref on the line that names what it cites.** A blank line or a closing bracket
  is a bad anchor, which it reports as a broken ref. A line that reads like others in its file
  is a weak one, which it cannot follow once it leaves its line.
* **Say which branch the pin sits on,** in a `BRANCH` constant when that is not the repository's
  default (`BRANCHES`, keyed `owner/repo`, for a second repository), and the release you pinned
  in `TAG`, `RELEASE` or `VERSION`. A release-pinned module is then compared with the newest
  release of its kind and a branch-pinned one with its branch.
* **Say who installs the second repository,** when your robot's own installs it at a commit.
  Name the page that does in `INSTALLED_BY`, keyed `owner/repo`. The second is then compared at
  the commit that page names, which is what a robot runs.
* **Say which PyPI release you read,** as a `PYPI_VERSION_READ` beside a `PACKAGE` ref. A newer
  one on PyPI is reported as drift.
* **List the module in your adapter's `UPSTREAMS`,** which is the walk both `roboglot doctor`
  and the job make.

**What the job cannot do is read.** A line that is the only one of its kind and never said what
your ref claims compares as the same every night. The job lists a VERIFIED ref whose line holds
no word of its name or its note as a stray anchor. That catches a ref cited a line or a function
away from what it read, and passes any line that shares a word with it.

## What else the module may declare

The four functions are what the factory needs. Everything here is optional.

### Two more the module may declare, both for `doctor`

A body with no upstream to cite and nothing local to probe contributes no rows.

**`UPSTREAMS`** is what this adapter reads from somebody else's project: a tuple of `(name, its
upstream_api module, the doc that explains it, what it has or has not been run against)`. Doctor
walks every installed adapter, collects the rows, and prints each upstream's pin, the date it
was read, how many refs are VERIFIED and how many are not, and the never-run label verbatim.

It lives in the adapter rather than in a table in the core because the list belongs to whoever
wrote the adapter ([ADR-0022](../adr/0022-per-adapter-upstream-refs.md)), and the core cannot
carry a row for a package it has never heard of. The import is deferred inside a function so
that naming the upstream costs nothing until doctor asks. The arm's, whole:

```python
def _upstream_rows() -> tuple[tuple[str, object, str, str], ...]:
    from roboglot_lerobot import upstream_api

    return (
        ("lerobot", upstream_api, "docs/adapters/lerobot/README.md", "an arm (the real backend)"),
    )


UPSTREAMS = _upstream_rows()
```

**`doctor_rows()`** answers a question about this machine rather than about the robot: whether
the socket is where it should be, whether the host process is answering, whether upstream
shipped the piece a backend needs. Return one
`roboglot.doctor.TransportRow(name, status, note, found)` per backend worth probing here. Doctor
prints them in its transports section, with `found` deciding whether the note reads as a finding
or as an absence. Import the type inside the function: an adapter must not pull in a diagnostics
command to be describable.

> [!CAUTION]
> Doctor reads both of these inside a `contextlib.suppress(Exception)`, because a
> diagnostics command that crashes on somebody's adapter is worse than one that is quiet
> about it. A row that raises therefore costs you its own line and nothing says so. If your
> upstream pin or your probe is missing from `roboglot doctor`, that silence is the bug.

### One more, for the page

**`CONNECT`** is what connecting each of your real backends takes, which the page `roboglot ui`
shows beside its address field when somebody picks your robot. It maps a backend to a
`roboglot.adapters.catalogue.Connect`, or to a dict of its fields. A mock needs nothing and has
no entry.

| Field | What it says |
|---|---|
| `address` | what `--address` is for this backend, and the shapes it takes |
| `default` | the address your transport uses when none is given, or `None` where one must be |
| `example` | a real one, as your docs give it |
| `token_env` | the variable your token is read from when `--token` is not given, or `None` |
| `camera` | what a camera URL is for this body, or where its frames come from instead |
| `on_robot` | what has to be running on the robot for a connect to succeed |
| `first` | what to do once, before the first connect |
| `docs` | your adapter's page |
| `caution` | what a connect does to the body that somebody near it has to know first, which the page shows above its check |

```python
from roboglot.adapters.catalogue import Connect

CONNECT = {
    "net": Connect(
        address="the robot's daemon, `tcp://HOST:PORT`",
        default="tcp://mybot.local:9900",
        example="tcp://127.0.0.1:9900",
        token_env="MYBOT_TOKEN",
        on_robot="mybotd, started from its systemd unit.",
        docs="https://example.com/mybot#Roboglot",
    ),
}
```

* **The page draws the fields as Markdown,** so put addresses and commands in backticks.
* **Keep `default` and `token_env` your transport's own.** The page tells a person what Roboglot
  uses when they leave the address empty, and the eight's are held to their transports' constants
  by `tests/test_adapters_connect.py`.
* **A block that cannot be read is left out and your adapter kept,** as doctor treats its rows:
  it is help, not a contract.

### Four more, for the catalogue

A row Roboglot publishes carries a tier for every backend, a family and a route, in
`roboglot/adapters/catalogue.py`
([ADR-0076](../adr/0076-every-backend-has-a-tier-and-bound-code-names-its-owner.md),
[ADR-0075](../adr/0075-an-adapter-is-a-family-a-body-file-and-a-binding.md)). Your module may
declare the same three, and `roboglot list-adapters` then prints your tiers as it prints the
eight's and `--json` carries them. A module that declares none keeps its `STATUS` line. The
fourth, `ROBOT_TYPES`, is for an adapter that builds several kinds of robot.

| Attribute | What it is |
|---|---|
| `TIERS` | one entry per backend, each a `roboglot.adapters.catalogue.Tier` or a dict of its fields. `name` is `rehearsed` for a mock, `bound` for code that reaches a robot it has never met, `verified` once it has. `owner` and `date` are who answers for a bound backend's first hardware run and the day named for it, or who ran a verified one and the first day it ran. `note` is what the tier rests on. Tiers for some backends and not others are read as none |
| `FAMILY` | `arm`, `biped`, `wheeled` or `humanoid`: the kind of body, which is its manifest's `embodiment`. A base that carries arms adds `arm` as a second entry |
| `ROBOT_TYPES` | the kinds of robot your one adapter builds through one SDK, the default first, which `roboglot robot add --robot-type` chooses among, as LeRobot's robot types are on the arm. Your `describe` and `make` then take a `robot_type` keyword, passed only when a registered robot names one, and a robot that names one for an adapter without it is refused |
| `ROUTE` | `sdk`, `wire` or `bridge`: how an intent reaches the robot, the three routes under [Backends](#backends-mock-first-then-whichever-route-the-robot-leaves-you) |

## Status is a promise

The README's status table and [adapters/status.md](status.md) get 🤖 only for what was exercised
against its real target by us. A new adapter arrives 🧪 for its SDK backend and stays 🧪 until a
human runs it on hardware and the transcript says so. Nothing in this repository claims a robot
moved unless one did.

One backend has been through that, and it is the only body here any of this has been tested
against. `lerobot:real` drove an SO-101 on 2026-09-15: the lookout duck, free-form waves, the
gripper and a USB webcam ([adapters/lerobot/first-run.md](lerobot/first-run.md)). The same arm
ran again on 2026-09-23 under a registered name with a rest pose recorded, and every day on
record since is in [adapters/status.md](status.md).

Every other adapter is still 🧪 on the backend that reaches its robot, which is the state this
page is mostly written for.

## Three layers, four tiers, one rule

An adapter is three things in one package, and only the first is one per robot
([ADR-0075](../adr/0075-an-adapter-is-a-family-a-body-file-and-a-binding.md)). So before writing
a package, ask which of the three the robot really adds.

* **The body** is data: the manifest, the datasheet with a source per figure, the verbs offered
  and the verbs withheld with the reason, the limits, the safety authority, the rest pose.
* **The family** is the code every body of a kind needs, shared by the bodies that declare it.
  It is extracted only once two bodies share it.
* **The binding** is one of the three routes above and nothing else.

A robot of a kind a package already drives, or one that speaks a protocol a package already
speaks, is a body record in that package plus a thin distribution of its own. The distribution
keeps its name, its extra and its entry point, and depends on the family's package in the same
version window.

### A new body in a family

A robot that answers `robotd`'s JSON-RPC is a body of the Microduck's family, in a package of its
own over `roboglot_microduck`. No such package ships now. One takes four files:

| File | What it holds |
|---|---|
| `body.py` | a `roboglot_microduck.body.Body`: the maker's figures, the verbs it has, the limits, what it is called in Roboglot's sentences, what it has no default for, each behind a source |
| `__init__.py` | `__version__`, `BACKENDS`, the adapter as a subclass naming its `body`, and the same four functions as any package, each a line or two over `manifest_for`, `verbs_for`, `conditions_for` and `make_transport` |
| `verbs.py` | the family's verbs under this body's name, for whoever imports them |
| `upstream_api.py` | its own UNVERIFIED refs, sourced to whoever said them, and the protocol's refs imported by name, never `*`, so a re-pin of the family moves both |

* **Its `pyproject.toml`** depends on `roboglot` and on the family's package in the same window,
  with a workspace source for each, and keeps its own entry point, which is why nothing a user
  types changes.
* **The row for your refs in `tests/test_upstream_api.py`** names your `body.py` as allowed to
  spell them, and the family's package may not. `tests/test_microduck_body.py` holds that, and
  the digest of every description the Microduck can give.

### A new family over a binding

The industrial arms are the other shape. Nobody had driven the four arms `rosarm` describes, so
its verbs, its transport, its body records and its fake are its own, in `adapters/rosarm/`. What
it shares is the wire, a binding another package already has.

* **The builder.** Its transport builds roslibpy through `roboglot_rosbridge.ws.build_roslibpy`,
  the one builder the wheeled base uses too.
* **The refs.** Its `upstream_api.py` imports the protocol's refs from
  `roboglot_rosbridge.upstream_api` by name, so a re-pin of rosbridge moves the arms with it.
  The refs the arms need and the base does not, the action operations among them, are read and
  pinned in the binding's file all the same, because the protocol is the binding's.
* **The packaging.** Its `pyproject.toml` depends on `roboglot-rosbridge` in the core's window,
  and its `sdk` extra is the binding's own, `roboglot-rosbridge[sdk]`, so roslibpy is named in
  one place.
* **The tests.** `tests/test_upstream_api.py` holds every protocol ref the arms rely on to be
  the binding's own object, and `tests/test_workspace.py` holds the two windows together.

### The four tiers

Every backend carries a **tier**
([ADR-0076](../adr/0076-every-backend-has-a-tier-and-bound-code-names-its-owner.md)). The marks
in the status tables are the tiers' marks.

* **Described:** a body Roboglot lists and reasons about from one YAML and drives no part of.
* **Rehearsed:** a mock.
* **Bound:** a backend that reaches a real robot and has never met one.
* **Verified:** run on hardware by a named person on a date.

### The one rule

Since 2026-11-05, bound code enters this repository only with a named owner and a date for its
first hardware run, kept in the catalogue row and held by a test. The six bound backends that
were here before the rule are grandfathered, and their rows say so.

* **A robot nobody here can run** enters as a described body, one YAML under
  `roboglot/adapters/bodies/`
  ([ADR-0077](../adr/0077-a-body-roboglot-only-describes-is-one-yaml-in-the-core.md), and
  [CONTRIBUTING.md](../../CONTRIBUTING.md#add-a-described-body) is the recipe). Or it is
  published out of tree as the last section says, where it needs nothing from this repository.
* **Bound code with no owner** may also enter as `described`, refused by its `make()` in the
  rule's words until somebody names a date. That is how `rosarm:ws` is here
  ([ADR-0078](../adr/0078-an-industrial-arm-is-moved-one-confirmed-goal-at-a-time.md)).

## The checklist

Steps 1 to 5 are the adapter. Everything after them is what Roboglot owes a robot it publishes,
and a package published from anywhere else needs none of it.

1. `adapters/<name>/pyproject.toml` with the `roboglot.adapters` entry point, the core as a
   dependency, an `sdk` extra if a backend imports a library, and a `README.md` beside it.
2. `adapters/<name>/src/roboglot_<name>/__init__.py` with `__version__`, the manifest (its
   datasheet included), the adapter class and the four functions, and each verb of its own
   classified in `roboglot/verdict.py`. `make()` [accepts a rest pose or refuses
   it](#what-the-four-functions-owe-the-core) with `refuse_rest_pose()`, and calls
   `one_camera_url()` unless the body genuinely reads several cameras.
3. `mock.py`, and a test that runs every verb through an `Executor` on it.
4. `upstream_api.py` with pinned links and `UPSTREAMS` naming it, and a row in
   `tests/test_upstream_api.py`.
5. The SDK backend, lazily imported, injectable, with a test on fakes and a test that the
   missing extra names itself.

Then, for one Roboglot publishes:

6. **The catalogue:** a row in `OFFICIAL` in `roboglot/adapters/catalogue.py`. The catalogue is
   strings and imports nothing, which is what lets the table print the whole eight on a machine
   with none of them installed, each marked "not installed".
   - **Append, never insert.** The tables that print these rows are order sensitive and a test
     pins them.
   - **The row holds** the name, the backends in order, a `Tier` for each backend, from which
     the line `list-adapters` prints is rendered, a one-line summary, the family and the route,
     the extra and the SDK to probe for.
   - **The first backend** is what `--robot <name>` means with no backend after it, and the
     default for a command with no `--robot` only where this is the one adapter installed.
   - **A backend that reaches a robot** is `bound`, and its tier names who answers for its first
     hardware run and the date. `tests/test_described.py` refuses a bound row without both, and
     a `described` one whose `make()` does not refuse it in the rule's words for every robot
     type.
   - **In `_CONNECT` beside it,** a `Connect` block for each real backend, which a row in
     `tests/test_adapters_connect.py` holds to the transport's constants.
   - **The picture.** `python docs/assets/architecture.py` then redraws it on the README and on
     [concepts/architecture.md](../concepts/architecture.md#four-layers) with your robot in the
     boxes its family and route name. A robot that speaks a wire no adapter has spoken needs
     that wire's label in the script's `WIRES` first, which the script says.
7. **The extra:** `roboglot[<name>]` in the core's `pyproject.toml` pointing at
   `roboglot-<name>` (with `[sdk]` if there is one, `roboglot-<name>[sdk]`), the package listed
   in the `dev` group and in `[tool.uv.sources]` as a workspace member, and `uv lock`. The
   module gets a row in `doctor.py`'s `EXTRAS` if it has an SDK worth probing, so that
   `roboglot doctor` says whether it is here.
8. **The documents:**
   - `docs/adapters/<name>/README.md` (every ref name, the pin, "never"), a row in the README
     status table, in `docs/adapters/status.md` and in `docs/README.md`, a CHANGELOG entry, a
     `docs/concepts/architecture.md` mention.
   - The tables of extras and packages, and of what connecting the robot takes, which are
     written from the catalogue: add the robot's name to `ROBOTS` in `scripts/docs_blocks.py`
     and run `scripts/adapters_docs.py` and `scripts/connect_docs.py`.
   - For a backend that reaches hardware, a `<name>-lookout` task that moves nothing and a
     `docs/adapters/<name>/hardware-checklist.md`: the first thing an owner will point at the
     robot, and the order to do it in.
9. **The gate:** `uv lock --check && uv run ruff check . && uv run ruff format --check . &&
   uv run mypy && uv run pytest && uv run roboglot validate tasks/*.glot`.

### Publishing one yourself

Steps 6 to 9 are this repository's housekeeping and none of them is yours. Build a package named
whatever you like, depend on `roboglot`, declare the entry point, and publish it. On any machine
where it is installed:

| What happens | Why |
|---|---|
| `roboglot list-adapters` shows your robot, after the eight and alphabetically among any others | `adapter_names()` reads the entry point group and appends what it does not publish |
| `--robot <yours>:<backend>` builds the body | the factory imports your module and calls its `make()` |
| `roboglot list-verbs`, `roboglot validate`, the MCP tool list and the prompt all know your verbs | they come from your manifest, the same as everyone's |
| `roboglot doctor` prints your upstream pins and your probes | from your `UPSTREAMS` and `doctor_rows()` |
| the page `roboglot ui` says how to connect your robot | from your `CONNECT` |
| your adapter is the default when it is the only one installed | a machine with one robot has no ambiguity to resolve |

Your row in `list-adapters` reads module-level `BACKENDS`, and `STATUS`, `SUMMARY`, `EXTRA` and
`SDK` if you set them. Without a `STATUS` the status cell says "installed here, not published by
Roboglot".

What you do not get is a catalogue entry, so Roboglot cannot name your robot on a machine where
your package is absent. That is the one thing being in this repository buys.
