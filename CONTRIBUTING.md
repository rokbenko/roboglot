# Contributing to Roboglot

Thanks for working on the communication layer between people and robots, and between robots.
Two kinds of contribution matter most, and both are small: **new `.glot` files** (the
community funnel) and **new verbs** (the vocabulary).

For a first pull request, read on to [Versions and releases](#versions-and-releases), then the
part for your change: [a `.glot`](#submit-a-glot), [a verb](#add-a-verb),
[a provider](#add-a-provider), [a described body](#add-a-described-body) or
[an adapter](#add-an-adapter).

## Dev setup

```bash
git clone https://github.com/rokbenko/roboglot && cd roboglot
uv sync                        # the core and all eight robots, editable, no robot SDKs, on Python 3.12
uv tool install pre-commit     # the hooks' runner, in an environment of its own, not in the lock
pre-commit install
```

A bare `uv sync` is the whole setup. It builds `.venv` on the Python `.python-version` names.

- **A real provider:** add `--extra anthropic`, `--extra openai` or `--extra gemini`.
- **The `dev` dependency group** is installed by default. It is never published, so no user is
  offered `roboglot[dev]`.
- **`pre-commit` is not in that group.** It brings `virtualenv`, and the lock cannot take a
  `virtualenv` with its security fixes while LeRobot caps `packaging`.
- **A hook installed by the older `uv run pre-commit install`** stops every commit with
  `No module named pre_commit`. Run `pre-commit install` again.

### What to run before a push

Before a push, run what CI's `lint`, `types` and `test` jobs run, in that order:

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -n auto -m "not serial"
uv run pytest -m serial
uv run roboglot validate tasks/*.glot
```

CI runs them on Python 3.12, 3.13, 3.14 and 3.15 on Linux, and on 3.12 and 3.15 on macOS and
Windows. One Python on your own machine is enough before a push.

- **`uv lock --check`** runs before anything else in CI. Nine packages share one lock file,
  and `uv sync` re-locks in silence when a `pyproject.toml` has drifted, which is how an
  unlocked extra once reached a release. Change a dependency anywhere, run `uv lock`, and
  commit `uv.lock` with the change that caused it.
- **The two pytest lines** are the whole suite, about ten minutes on every core, with no
  network and no keys. The second runs the tests that hold a margin on a wall clock, on their
  own, after the rest.

### mypy on the other Python

`uv run mypy` checks with whatever interpreter your venv has, and CI's `types` job runs it on
3.12 and 3.15, for Linux, macOS and Windows each. So a clean local run is one part of that
gate. `[tool.mypy]` pins no `python_version` on purpose: each job checks with its own
interpreter, and the lock holds an older numpy on 3.12 and 3.13, where LeRobot holds it back,
than from 3.14 on, so the stubs mypy reads differ too.

The part that differs most is 3.15's:

1. `UV_PROJECT_ENVIRONMENT=.venv315 uv sync --python 3.15` keeps a 3.15 environment beside
   `.venv`.
2. `UV_PROJECT_ENVIRONMENT=.venv315 UV_PYTHON=3.15 uv run mypy` checks in it.

Name 3.15 on every `uv run` there, with `UV_PYTHON` or `--python 3.15`. One that does not
reads `.python-version` and rebuilds that environment on 3.12. The same two variables run any
other gate on 3.15, and with another number in both places, on any other Python.

### One repository, nine packages

This repository is a uv workspace: `roboglot` is one distribution and each robot under
`adapters/` is another (`roboglot-microduck`, `roboglot-lerobot`, `roboglot-rosbridge`,
`roboglot-open-duck`, `roboglot-xlerobot`, `roboglot-alohamini`, `roboglot-toddlerbot`,
`roboglot-rosarm`).

The dev group installs the core and all eight of them editable, so an edit anywhere is live in
the next test run with nothing to reinstall. None of the robot SDKs come with them, and none
is needed: the suite drives every adapter against a mock or a fake.

> [!IMPORTANT]
> What a user gets is not what you have. `uv pip install roboglot` installs no robot at all,
> and every command that needs a body refuses with the list of extras. You have all eight, so
> you will never see by accident a message that only fires when one is missing.
>
> CI's `packaging` job is the one that checks it. It builds all nine packages, installs the
> core wheel alone, and asserts that `roboglot doctor --json` reports eight adapters and none of
> them installed.

## Working agreements

- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `chore:`, `test:`).
- **Tests must never touch the network.**
- **Windows, macOS and Linux** are all first-class.
- **Consequential decisions** get a short ADR in `docs/adr/` (copy the shape of an existing
  one).
- **Every module** opens with a docstring saying *why it exists*.
- **Keep the default install light.** Robots, provider SDKs and YOLO are all optional extras,
  and `uv pip install roboglot` brings none of them.
- **Never commit an upstream asset.** No logos, meshes, CAD, MJCF, ONNX policies or videos,
  from Pollen Robotics or anyone else, in a commit, a test fixture or a docs asset. Roboglot's
  whole licence position is that it redistributes none of them, and a public history does not
  forget. `.gitignore` catches `.onnx`, `.pt`, `.stl` and `.safetensors`, but do not rely on
  it.
- **Tone:** plain, confident, honest about status.

## Versions and releases

You never bump a version. What a pull request does is add its entry to the changelog.

### Your changelog entry

It goes in [CHANGELOG.md](CHANGELOG.md) under `## [Unreleased]`, beneath the heading that says
what it changes, because those headings decide what the next release is:

- `Added`, `Changed`, `Deprecated` or `Removed` for anything new, different or gone on the
  public surface. Any one of those makes the next release a minor. On the surface are a
  command, a flag or a default, a verb, a field of a task file, a field a run's record gains
  other than for a fix, an MCP tool, the adapter interface, a protocol, an extra, and a
  refusal of something that worked.
- `Fixed` for shipped behaviour brought back to what the docs or Roboglot's own output said it
  would do, and `Security` for a vulnerability closed. Those alone make it a patch. `Fixed`
  also takes:
  - a field a fix adds to a run's record or to what `--json` prints, when a reader that does
    not know the field still works
  - a refusal of what never did what Roboglot said it would
  - a safety fix that refuses or asks about what could move a body in a way the docs never
    promised. Its entry says what is refused now and what to do instead
  - catalogue data that changes no default
  - a dependency or packaging fix nobody has to act on.
- `Documentation` for the README, the pages under `docs/`, the examples and the images, which
  never raise it.

A test or a CI job goes in the entry of the change it checks. One that stands on its own, such
as a nightly, goes under `Documentation`, and so does a refresh of `uv.lock`, which changes no
requirement a user installs against.

If you are not sure where yours goes, say so in the pull request and it will be filed for you.

### What a release does to the numbers

`scripts/set_version.py` runs once per release, on the release branch. So a pull request that
edits a `__version__` or a window is asking for a release nobody has decided on yet.

- **Versions move together.** The core and each adapter carry their own `__version__`, because
  an adapter's sdist holds only its own source and cannot read the core's. Each adapter pins a
  window on the core (`roboglot>=0.36.0,<0.37`).
- **`uv run python scripts/set_version.py X.Y.Z`** rewrites all nine, and the windows that
  tie them together in `pyproject.toml`, each starting at the release itself. A patch raises
  every floor to itself, so an adapter from a patch never installs beside a core from before
  it. A minor moves the whole window.
- **It cannot reach prose.** At every release the copies of that window quoted in this file
  and in the docs are still edited by hand.
- **A release** then builds nine wheels and nine sdists with `uv build --all-packages`.
  The core goes to PyPI first, because every adapter depends on it.

[RELEASING.md](RELEASING.md) has the whole rule for a patch, a minor or a major, what the
surface is, and the order a release is cut in.

## Where things live

The core holds nothing that is one robot's, and each robot is a package of its own.

| Path | What is there |
|---|---|
| `roboglot/` | the core: the loop, the executor, the verb registry, the `.glot` contract, the MCP server and the mock transport (`roboglot/transport/mock.py`) |
| `roboglot/adapters/` | what every adapter shares: `base.py` (the `RobotAdapter` protocol and its helpers), `manifest.py`, `catalogue.py` (the eight Roboglot publishes, as strings), `policies.py` (the policy types the arm's policy server serves and the ones it refuses, as strings), `factory.py` (`--robot` to a body) |
| `adapters/<name>/` | one robot, one distribution: `pyproject.toml`, `README.md`, and the code in `src/roboglot_<name>/` |
| `bridge/<name>/` | the daemons that run across the network from Roboglot and never import it: on the robot itself (`open_duck`, `alohamini`, `toddlerbot`), and on an NVIDIA Jetson that `--host` names (`jetson`) |
| `roboglot/onboard/`, `roboglot/boards/`, `roboglot/radio/` | Robot Passport on a robot's own computer, the one part of Roboglot that runs there: `roboglot onboard`, its robot file, keys, service and wizard, the boards it runs on (a Jetson, and `sim` for a laptop and the tests), and Bluetooth LE with the simulated air two robots on one computer share. The protocol itself is `roboglot/passport/`, which imports nothing else from Roboglot |
| `roboglot/host.py` | the laptop half of the Jetson daemon's protocol: what `--host` accepts, which board a run uses, and the one client every request to it goes through. The board's camera joins a body in `roboglot/adapters/host_camera.py`, and its detector is `roboglot/perception/host.py` |
| `tasks/`, `docs/`, `tests/`, `scripts/` | the starter task files, the documentation, the whole suite, and `set_version.py` beside the `*_docs.py` scripts |

- **Generated blocks.** The `*_docs.py` scripts render from the code every table and paragraph
  a page holds between two `generated` markers, the README's among them. Each marker names its
  script and what to change. `--check` says what a script would write, and a test runs them
  all. `docs_blocks.py` is the module they share.
- **Imports.** A robot's code is imported as `roboglot_<name>`, never as
  `roboglot.adapters.<name>`.
- **The mock transport is in the core on purpose,** since it was never the duck's. The
  Microduck's mock is `MockTransport` itself, and the Open Duck's and every described body
  subclass it.
- **So are the colours a mock paints with.** Six of the eight mocks paint their frame from
  `roboglot/perception/palette.py`.
- **So is `UpstreamRef`,** in `roboglot/upstream.py`. Every adapter cites an upstream, and
  none of them should import a duck to do it.

### Touching an adapter's `upstream_api.py`?

Every ref there is a permalink to a commit and a line. The nightly `upstream-drift` job
(`scripts/upstream_drift.py`) fetches each file a ref cites on GitHub, at its pin and at the
branch or tag the pin tracks. It says which cited lines no longer read as they were read, in
the run's summary and in one issue per upstream labelled `upstream-drift`.

**Anchor a ref on the line that names the thing.**

- **A bad anchor** is a blank line or a closing bracket. It fails the job as a broken ref.
- **A weak anchor** is a line that reads like others in its file. The job lists it, because it
  cannot follow it once it leaves its line.

**Name what the pin tracks,** in one of the module's constants:

| Constant | What it names |
|---|---|
| `BRANCH` | the branch the pin sits on, as the Open Duck's and `microduck_rl`'s do. A module must name it when it is not the default |
| `BRANCHES` | the same for a second repository, by `owner/repo` |
| `TAG`, `RELEASE` or `VERSION` | the release the module is pinned at |
| `HUB_VERSION` | the release of `huggingface_hub` the module is pinned at |
| `RELEASES` | the release a second repository was read at, by `owner/repo` |
| `INSTALLED_BY` | the page that names the commit, where the module's own repository installs the second at one. The job compares the second at the commit the page names |

**List the module in its adapter's `UPSTREAMS`,** which is what `roboglot doctor` lists. The
job never reads one that is not there, which `tests/test_upstream_drift.py` holds against the
suite's own list.

**Check one upstream by hand** with
`uv run --no-sync python scripts/upstream_drift.py --only lerobot`, which reaches the network.
Exit 1 is drift or a broken ref. Exit 2 is that something did not answer as it should or an
adapter could not be read. `--offline DIR` reads fixtures from a directory instead and reaches
nothing, and the tests run the script on fixtures too.

**Read the line you cite, at the pin.** The job compares a line with itself over time, so a
line that never said what its ref claims reads the same every night. It lists a VERIFIED ref
whose line holds no word of its name or its note as a stray anchor, which catches a ref cited
a line or a function away from what it read. But any line that shares a word with the ref
passes.

### Touching anything under `bridge/`?

That is the code that runs on a robot, or on the board `--host` names, and there are four lots
of it now (`open_duck/`, `alohamini/`, `toddlerbot/`, `jetson/`). It plays by
different rules:

- It must never import `roboglot`, whose dependencies do not belong on a 512 MB Raspberry Pi.
- It ships in the sdist and never in the wheel.
- It stays testable with no hardware, through a fake mode of its own and a pure core the tests
  drive directly.

The ToddlerBot daemon carries the most of its own safety machinery, because it owns that
robot's control loop rather than feeding one.

### Touching `bridge/jetson/`?

That is the daemon at the far end of `--host`, and the one under `bridge/` that is not a robot
side. It serves a Jetson's camera, a YOLO detector on its GPU and the board's health, read off
its own files and command output, and it has no control path at all. Every Roboglot command
but `roboglot onboard` stays off the board.

**Nothing here has been run on a Jetson by this project.** What you change is checked against
the contract and a board made of files, which `tests/jetson_fixtures.py` writes, and never
against the board it is named after
([ADR-0046](docs/adr/0046-the-jetson-is-reached-not-run-on.md)).

- **It is written to Python 3.10,** JetPack's own, which it runs under. It imports only the
  standard library until a camera or a detector needs more, and it never imports Roboglot.
- **`tests/test_jetson_hostd.py` holds all of that** in the ordinary suite with nothing extra
  installed. It drives the real server in process, parses the source with Python 3.10's
  grammar and scans it for names newer than 3.10. It fails if the daemon ever grows a way to
  move anything.
- **The protocol lives on both sides,** the daemon here and the client in `roboglot/host.py`,
  so a change to one is a change to the other. `tests/test_jetson_host_contract.py` runs the
  real daemon against the real client and the real `roboglot doctor`, which is what catches
  the two drifting apart. The rest of the suite talks to `tests/fake_jetson_hostd.py`.
- **The JetPack table** in [docs/guides/jetson.md](docs/guides/jetson.md) is held by
  `tests/test_docs.py` against `JETPACK_FOR_L4T` in `roboglot/boards/l4t.py`, so editing one
  of those two and not the other fails locally.

### Touching `roboglot/onboard/`, `roboglot/boards/` or `roboglot/radio/`?

That is Robot Passport on a robot's own computer. **Nothing in these folders has run on a
Jetson or over a real radio.** So a change is checked against the sim board and the fakes, and
a page or a help string that claims more than that of a board or a radio is a bug
([ADR-0073](docs/adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md)).

- **You need no board and no Bluetooth adapter to test.** The suite runs all of it on the
  `sim` board: a laptop standing in for the robot's computer, a simulated air between
  processes on one machine for the radio, and fakes for BlueZ.
- **The BlueZ half** imports dbus-fast and bleak only on Linux with `roboglot[onboard]`. The
  radio's tests run with both installed in CI's `onboard` job, on a private bus
  `dbus-run-session` starts. Sync `--extra onboard` on Linux to run them yourself.
- **`generic`** is any other Linux computer, only when it is named, and written from the
  kernel's documentation.
- **A board that finds itself,** other than a Jetson, comes in as a plugin through the
  `roboglot.boards` entry point group, the way an adapter comes in through
  `roboglot.adapters`. It may not take the names `jetson`, `sim` or `generic`.
- **Identity strings** come from kernel.org or a vendor's documents, cited where they are
  used. Anything that cannot tell a robot from a laptop is only ever named.

### Touching `roboglot/lan/` or `roboglot/team/mqtt_bus.py`?

Neither imports its library at module level and neither is in the default install, so the
tests run them on fakes: a fake zeroconf registrar and a synchronous fake MQTT broker, no
sockets. Keep it that way, and see [docs/guides/lan.md](docs/guides/lan.md).

## Submit a `.glot`

A `.glot` is a task file.

1. Copy a starter from [`tasks/`](tasks/) and edit the frontmatter + body.
   Spec: [docs/reference/glot-spec.md](docs/reference/glot-spec.md).
2. Run `uv run roboglot validate tasks/your-task.glot`. It must pass.
3. Run it at least once: `uv run roboglot run tasks/your-task.glot --llm fake`. The scripted
   pilot only knows the starters, so for a new task use a real provider if you have a key, or
   add a strategy to `roboglot/agent/providers/fake.py`.
4. Open a PR. In the description say what it does, which providers you tried, and what failed.
   Tasks that mostly fail are still welcome if the file says so: that is data.

**The checklist:**

- `glot: 0`, or the number that brings what you use:
  - `glot: 1` for `requires`, `robots` or a `team:` block
  - `glot: 2` if you correct the robot's `datasheet`
  - `glot: 3` for `policy`
  - `glot: 4` if the task gives the pilot a part to play with `play: true`
- slug name
- `allow` lists only verbs the robot provides (`roboglot list-verbs --robot ...`)
- `confirm` ⊆ `allow`
- at least one `success` line
- `abort_when` uses the two enforced phrasings if you want them enforced
- body starts with `# Task`
- `roboglot validate your.glot --robot <adapter>:<backend>` passes for the robot you mean.

**Ask for a note.** Every solo starter except `hello-world` and the bring-up lookouts ends its
numbered strategy with a `remember`, and carries a short *Memory* section saying what is worth
keeping for next time. A team's members are whole pilots, so a team's task may ask them for
one too.

- **Put the call in the strategy** rather than only in a Memory section. A 14B local LLM read
  a prompt-level hint and never wrote to memory, and followed the same instruction on its
  first run once it was step 5.
- **It needs nothing in your `allow` list.** `remember` is offered automatically when memory
  is on.
- **Skip it for a smoke test,** the way `hello-world` does
  ([docs/guides/memory.md](docs/guides/memory.md)).

## Add a verb

A verb is one thing a robot can do, and the pilot calls it by name.

1. **Decide the kind.**
   - **Core** (`roboglot/verbs/core.py`) is the same on every robot whose manifest meets a
     requirement (a camera, a `twist` intent, a `sound` intent). Add its `Requirement` to
     `REQUIREMENTS`.
   - **Extension** is one robot's own behaviour, in that adapter's `verbs.py` (Microduck:
     `adapters/microduck/src/roboglot_microduck/verbs.py`). It needs a VERIFIED upstream
     method in that package's `upstream_api.py`.
   - **Learned** is v2, see [docs/concepts/learned-verbs.md](docs/concepts/learned-verbs.md).
   - **Probably not a verb at all,** if it never touches the body. `remember` sits next to
     `declare_success` as a *meta tool* precisely so that the rule "the vocabulary comes from
     the manifest" keeps meaning something ([ADR-0025](docs/adr/0025-memory-between-runs.md)).
2. **Write it:** a pydantic params model (`extra="forbid"`, ranges on every number) and an
   `async def my_verb(ctx: VerbContext, p: MyParams) -> VerbResult`. Never call an LLM from a
   verb. Use:
   - `ctx.transport.send_intent(...)`, `ctx.transport.sleep(...)` and `ctx.detector`
   - `ctx.manifest`, to pick a strategy per body
   - `ctx.on_frames(frames, caption)` for what the verb saw, which a run keeps in its
     `frames/`.
3. **Make it exist, then classify it.**
   - **The template:** a `Verb(...)` in `CORE` or in the adapter's verb table, with a one-line
     LLM-facing description, a `timeout_s`, a `safety_class` (`safe` · `confirm` ·
     `dangerous`) and a `done_condition`.
   - **The manifest:** then a `VerbSpec` entry in the adapter's. That is what makes the verb
     exist: a verb not in the manifest is not in the registry, the MCP tool list, `.glot`
     validation or the prompt. Preconditions are named in the manifest and supplied by the
     adapter's `conditions()`.
   - **The verdict:** in `roboglot/verdict.py`, `BEFORE_VERDICT` if it looks, speaks or
     brakes, `MOVES_THE_BODY` otherwise. `tests/test_verdict.py` fails until you have chosen.
     The gate reads that first set and one flag beside it, the verb's own `read_only`. So a
     shipped verb in neither set waits for a verdict like anything that moves the body, which
     is wrong for a verb the pilot needs in order to reach one.
   - **A verb you flag `read_only`** has to be in `BEFORE_VERDICT` as well. The flag is for a
     body Roboglot does not ship, and a second test there says so.
4. **Add a test on `MockTransport`,** for the intents the verb sends and for what it does with
   the frames and states you script. No test here can tell you whether a claim the verb makes
   about the body is true: only the robot can.
5. **If it needs an upstream method we have not verified,** add that to the adapter's
   `upstream_api.py` as `UNVERIFIED` with a note, and a row in that adapter's page,
   `docs/adapters/<name>/README.md`. Never invent one.
6. **Mention it** in `docs/concepts/architecture.md`, the README verb table (a test checks
   every registry name is backticked there) and `CHANGELOG.md`, under `Added` in
   `[Unreleased]`.
7. **The log needs nothing extra.** Every intent your verb sends is already an event, and
   `ctx.log(...)` is already a `note`. If you emit a new event *kind*:
   - Add a row for it to the table in `docs/concepts/architecture.md`. A test reads the kinds
     out of the code and fails when the docs do not name one.
   - Decide whether it draws a line in `render_events` (`roboglot/log.py`), which three kinds
     deliberately do not. A kind nothing draws is in `transcript.jsonl` and on no screen, so
     it is in no `terminal.txt` either.

**Renaming a verb is not a rename.** Add the new name and keep the old one in
`roboglot/verbs/aliases.py`, the only file that may spell an alias.

## Add a provider

A provider is what Roboglot reaches a pilot LLM through. It is one file under
`roboglot/agent/providers/` and six entries that have to agree:

1. **Its tuple in `CATALOGUE`** in `providers/catalogue.py`. The name, the LLM ids and the
   default all come from it, and it is what puts a cloud vendor in `CLOUD_NAMES`.
2. **A row in `KEY_ENV`** in `providers/factory.py`.
3. **A row in `EXTRA_FOR`** there.
4. **A row in `SDK_FOR`** there.
5. **Either a row in `OPENAI_COMPATIBLE`** or a branch in `make_provider`.
6. **A `roboglot[<name>]` extra** in `pyproject.toml`.

`tests/test_catalogue.py` counts them now, under the heading
`one file and the entries that have to agree`. It walks `PROVIDER_NAMES` and fails on the
missing row, and it opens `pyproject.toml` to check the extra exists and installs the SDK that
provider imports. Before it existed a missing row was a `KeyError` out of `roboglot doctor`,
which is the command people run when something is already wrong.

Then the models pages, which render every row. Run
`uv run --no-sync python scripts/models_docs.py` and commit what it rewrites under
`docs/models/` and in the README, or the drift test in `tests/test_docs.py` fails. A vendor
the script has no name for in `MAKERS`, `COMPANIES` and `PILOTS` is refused there rather than
printed unnamed.

**A router is the one shape the six entries do not cover on their own.** OpenRouter's ids name
other vendors' LLMs and its list changes by the week, so its tuple is a selection, marked by
`OPEN_ENDED` in `catalogue.py`. An id it does not carry is checked for its shape in the
factory and against the vendor's own public list in the provider, rather than refused
([ADR-0050](docs/adr/0050-a-router-is-a-vendor-whose-list-is-read-on-the-day.md)). A vendor
that is a lab, which is every other one, gets no such mark.

### What the log needs from a provider

Four things, none of them optional:

1. **Fill `ProviderTurn.thinking`** with the LLM's own reasoning when the API returns it, and
   `Usage.reasoning_tokens` with what it charged for. The log shows the first and the
   transcript keeps all of it. A provider that drops them makes the run unarguable.
2. **Degrade with exactly one retry.** If the API refuses a request because it does not
   support thinking, turn thinking off, remember that, and retry once. Match the specific
   complaint, not the word: a 400 about a *replayed* thinking block is a different bug and
   retrying it loops.
3. **Wrap every SDK exception in `ProviderError`.** The loop treats one as a turn it can
   report and the run ends cleanly. Anything else is a traceback in somebody's terminal.
4. **Never let response parsing raise outside that wrapper.** An empty `choices`, a usage
   field that is a string, a tool call with no name: all of it is `ProviderError`, and the
   test for it belongs in `tests/test_providers.py`.

### A stepper is not a provider

It must not be added as one. `roboglot/agent/decision/` holds the optional LLMs that answer
typed questions about a state and generate no text at all
([docs/guides/decision-llms/README.md](docs/guides/decision-llms/README.md)). If you are
adding something that answers a question rather than writing an answer, none of the six
entries above apply to it.

None of these LLMs can pilot a robot, so:

- They are deliberately absent from `CATALOGUE`, from `PROVIDER_NAMES` and from `--llm`.
- They have their own section in `roboglot doctor` rather than rows in the providers table.
- The extras that exist only for them, `roboglot[decision]` and `roboglot[laya]`, are not part
  of `roboglot[all]`.

Two words are in both lists, `local` and `openai`, and the flag says which is meant.
`--llm openai` is OpenAI's chat LLMs and `--decision-llm openai` their Decisions API, whose
row reuses the pilot's own `roboglot[openai]` rather than adding an extra.

### A decision LLM is usually a row

Most of them share a wire format, `POST /v1/systemone`, rather than a vendor. One that speaks
it needs no new file under `roboglot/`, no new client and no new flag: `systemone.py` already
talks to it, `--decision-url` already moves it off the port its row expects, and
`--decision-key` already carries the key a server of your own may check. It needs four things,
and a test reads the first three:

1. **The row itself,** one `DecisionSpec` in `PRESETS` in
   `roboglot/agent/decision/catalogue.py`, in the position `roboglot doctor` should print it.
   It holds the name, summary, install line, default url, default LLM id, key variable if it
   wants one, and price if anybody publishes one. The key variable is a vendor's, for a hosted
   API: a server people run themselves leaves it out, and `--decision-key` gives it its key.
2. **`docs/guides/decision-llms/<name>.md`**, copied in shape from an existing page under
   `docs/guides/decision-llms/` ([`local.md`](docs/guides/decision-llms/local.md) is the
   smallest):
   - a `## The row` table quoting every field verbatim
   - a `## VERIFIED` section naming what you read and on what date
   - a `## UNVERIFIED, and what Roboglot does about each` table
   - the line **Nothing here has ever answered a real robot.** until somebody has.

   `tests/test_docs.py` reads the address, the LLM id, the key variable, the install line and
   the extra back off that page and compares them with the row, because a page nobody checks
   is a page that describes an older release.
3. **Its row in the hub's table,** in
   [docs/guides/decision-llms/README.md](docs/guides/decision-llms/README.md), in
   `PRESET_NAMES` order, with the **Page** column linking the page and the install line quoted
   verbatim.
4. **A line in `CHANGELOG.md`** under `Added` in `## [Unreleased]`. No test reads this one:
   the changelog is excluded from the living-document checks on purpose, because it records
   what was true at a release rather than what is true now.

Then run `scripts/models_docs.py` once, to render the row onto
[docs/models/decision-llms.md](docs/models/decision-llms.md).

**It does not need a benchmark.** Nobody has run any of these against a robot, so a page that
says what it read and what it is assuming is worth more than one that quotes a number nobody
here can reproduce.

**A new row is sent text and nothing else.** Whether a row may be shown the robot's camera is
its `sees` field, true on `openai` alone, which a test pins. A plugin's row is built with it
false whatever the plugin says about itself. Every frame passes one gate,
`frames.may_send_frames`, which allows Roboglot's own client for OpenAI's Decisions API, at
OpenAI's own hosts, and nothing else (ADR-0053). Letting another row see is a decision of its
own, not a field to flip in passing.

**Three shapes are not just a row:**

- **One with a Python API of its own** rather than a server is a plugin. It announces itself
  under the `roboglot.decision_llms` entry point group and carries its own
  `make(spec, *, url, llm_id)`, the way a third party's robot adapter announces itself.
- **A server that speaks another wire format** is a backend of its own beside `systemone.py`,
  as `decisions_api.py` is for OpenAI's `POST /v1/decisions`. It takes a constant in
  `catalogue.py`, a client that translates both ways, a branch in `make_decision_llm`, and the
  catalogue tests that pin which backends exist.
- **A change to what the stepper *asks*** is `stepper.py` and belongs to none of them.

## Add a described body

A robot nobody here can run still has a place: as a described body, one YAML under
`roboglot/adapters/bodies/` that holds what its maker publishes and nothing else
([ADR-0077](docs/adr/0077-a-body-roboglot-only-describes-is-one-yaml-in-the-core.md)).
Roboglot lists it, registers it, shows a pilot its datasheet and plans with it in a team, and
drives no part of it. Four steps:

1. **The file,** `roboglot/adapters/bodies/<maker>-<model>.yaml`: `vendor`, `model`,
   `embodiment`, `mobility`, a one-line `blurb` and a `datasheet` in the manifest's own shape.
   - **Every figure** carries its `value`, a `confidence` (`official` for the maker's own
     page, `estimate` for a reseller or a reading off a picture) and a `source` that names the
     page and ends with the day you read it, `read 2026-11-05`.
   - **What the maker does not publish** is left out, never guessed. The prompt then says "not
     published", and a task that turns on it is answered `uncertain`.
   - **The maker's prohibitions** go in `not_rated` and `cannot`.
   - **What a pilot should know before planning** goes in `notes`: how the body stops, and
     what it does when its link drops.
   - **The loader refuses `limits`, `intents`, `verbs`, `sensors` and `safety_authority` by
     name,** because a body nobody drives cannot claim them. The sensors a manifest lists are
     the ones Roboglot reads, so what the robot carries is a note too.
2. **The name,** added to `DESCRIBED_BODIES` in `roboglot/adapters/catalogue.py`,
   alphabetically. A test holds that list equal to the files.
3. **The table:** `uv run --no-sync python scripts/bodies_docs.py` rewrites the described
   bodies table in [docs/adapters/status.md](docs/adapters/status.md#described-bodies) from
   the files. The number on the README's badge is yours to change by hand, and a test holds it
   to the list.
4. **A line in `CHANGELOG.md`** under `Added` in `## [Unreleased]`.

**Check each figure against the page it cites before you commit.** The source is the only
thing standing behind the number, and no test can read a maker's page.

A described body becomes a driven one the day somebody who owns it names a date for its first
run. Until then the file is the whole of it.

## Add an adapter

An adapter is what lets Roboglot drive a robot, and each joins as its own distribution, built
from `adapters/<name>/` and imported as `roboglot_<name>`. It declares a `RobotManifest`,
moves the body through intents its own controllers execute, and announces itself to the core
through the `roboglot.adapters` entry point group. That group is the whole of the contract, so
an adapter for a robot nobody here owns can be published to PyPI without a pull request
against this repository.

The recipe, the rules the manifest enforces and the checklist are in
[docs/adapters/writing-an-adapter.md](docs/adapters/writing-an-adapter.md). The honesty rules
are [ADR-0022](docs/adr/0022-per-adapter-upstream-refs.md). In short:

- Write `mock` first.
- Put every SDK name in the package's `upstream_api.py`, with a pinned link and a row in
  `tests/test_upstream_api.py`.
- Import the SDK inside `connect()`, behind that package's `[sdk]` extra.
- Never send the SDK's "go limp" call.
- Write `docs/adapters/<name>/README.md`, listing every ref.
- Arrive 🧪 in the status tables until someone runs it against the real thing.

**Only the body is one per robot,** a rule since 2026-11-05. An adapter is a family, a body
and a binding ([ADR-0075](docs/adr/0075-an-adapter-is-a-family-a-body-file-and-a-binding.md)).
A robot of a kind a package already drives, or one that speaks a protocol a package already
speaks, is a body record in that package and a thin distribution of its own, not a copy.

**A robot you cannot run can still join** as [a described body](#add-a-described-body), which
is the cheapest row in the catalogue and the honest one.

### Tiers and the owner rule

Every backend carries one tier, as data in its row of `roboglot/adapters/catalogue.py`, and
`roboglot list-adapters` and [the status page](docs/adapters/status.md) print it:

- **verified** 🤖: the real robot has moved under Roboglot, and the row names who ran it and the
  first day it did.
- **bound** 🧪: code that reaches a real robot and has never met one. The row names who answers
  for its first hardware run, and a date.
- **rehearsed** ✅: runs whole tasks with no robot, against a scripted mock.
- **described** 📄: a body Roboglot lists and reasons about and drives no part of.

**The owner rule, since 2026-11-05:** bound code enters this repository only with a named
owner and a date for its first hardware run. Everything else enters as a described body or
lives out of tree
([ADR-0076](docs/adr/0076-every-backend-has-a-tier-and-bound-code-names-its-owner.md)).

- **The eight bound backends already here that day are grandfathered.** Their rows say
  `grandfathered 0.33.0` where an owner would be and the day the rule was adopted where a date
  would, since nobody has promised a run for any of them. A new backend gets no such clause.
- **Bound code may also enter with no owner, as `described`,** if its `make()` refuses it in
  the rule's words until somebody names a date. That is how `rosarm:ws` entered
  ([ADR-0078](docs/adr/0078-an-industrial-arm-is-moved-one-confirmed-goal-at-a-time.md)).

`test_every_backend_has_a_tier_and_bound_code_names_its_owner` in `tests/test_described.py` holds
every row to all of this.

## How your PR gets handled

This is the way, written down because 0.6 was the first release built on other people's pull
requests, and the way those two were handled is the way the next one will be.

**Your commits stay yours.** A PR is merged with `git merge` into a scratch integration
branch, never squashed, rebased or retyped, so your authorship survives verbatim and your
commits appear on `main` under your name. Not one line of your diff is edited in place.

**Corrections land separately.** Anything that needs fixing on top goes in its own follow-up
commit with its own message, so `git log` keeps the credit and the correction distinguishable
forever. You can read exactly what was changed after you and why, and disagree with it.

**You get told everything that was found, not a verdict.** The review comment lists every
defect with the reasoning, including the ones that were nobody's fault. If something is
declined, the comment says why.

**You get credited** in the CHANGELOG entry, in the release note, and in the row of faces in
the README, which is generated from the contributor list and orders people by lines added.

### For whoever is doing the merging

1. **Run the gate on the merged result, not on their branch.** A PR from a fork gets no CI
   here until a maintainer approves the run, so a green checklist in the description is
   usually not evidence about anything. Check how far behind `main` the branch is too. One of
   0.6's contributions was 67 commits behind, from before robot adapters existed, so its
   ticked boxes had been measured against a repository two releases old.
2. **Check the claims, not only the code.** Both 0.6 contributions were well made and both
   asserted something false in prose. One said the README listed a gap among its limitations
   when it never had, and that sentence was about to ship in a permanent ADR. This project's
   credibility is that it does not say things that are not so, and a PR is where that leaks
   in.
3. **Fix it on top, in named commits.** One commit per theme reads better than one per defect
   and much better than one big one.
4. **Anything no test could see becomes a test.** That is the rule the whole repository runs
   on: a stale count in a docstring, a promise the code does not keep, a key two files have to
   agree on. If the review found it by reading, the next one should find it by failing.
5. **Expect the review to surface older breakage.** Auditing 0.6's two contributions turned up
   six claims that had gone stale on `main` before either arrived. Fix those in the same
   release and say so in the CHANGELOG rather than leaving them for later.
6. **Reply properly and say thank you.** Somebody spent their evening on this.

### How the reply is written

It goes out under a person's name, to a person, so it has to read like a person wrote it.
This section is written to its own rules, as the worked example.

**No dashes.** No em dash, no en dash, no hyphen standing in for a comma or a colon or an
aside, and no hyphen bullets. A hyphen belongs only inside something that genuinely has one:
`google-genai`, `gemini-3.8-flash`, `--decision-llm`, a branch name, an identifier. Everything
else is a real sentence, or a colon, or a full stop.

Prose here, in the changelog, the ADRs and the example pages, leans on em dashes heavily and a
reply must not, so the weight goes onto the colon and onto the short flat sentence after a
long one instead. This is the fastest way for a reply to look machine written, and it is the
last thing to check before posting.

**None of the assistant tells.** Not "Great work!", not "Let's dive in", not "Overall," or
"In summary," or "It's worth noting that". No three tidy parallel bullets where two uneven
sentences would do. No closing line that restates the paragraph above it. Hedging like "it
seems" or "it appears" means the checking did not happen, so go and check, then write the
answer.

**When something is declined, say what it lost to.** Usually it is timing and not judgement:
`main` moved, or the same problem got solved another way while the PR sat open. If they were
right when they wrote it, say that in as many words. Nobody should have to work out from
silence whether they were wrong.

**Thank them for the specific thing.** Not for "the contribution". For the evening, for the
provider nobody else was running, for the bug that could only be found by pointing a robot at
it and reading what came back.

**Length.** Something a person reads in one go. If it has grown headings to hold itself
together, it is too long.

## Reporting bugs and proposing verbs

Use the issue templates, and attach:

- **`terminal.txt`,** from the run directory, is what turns a vague bug into a fixable one. It
  is the whole session as plain text, and it opens with the command that started the run and
  the version that ran it, so it usually answers what happened on its own.
- **`roboglot doctor`** output says what your machine has.
- **`transcript.jsonl`** is worth sending beside the first when the question is about one
  record rather than the session. The screen summarises an event, and that file keeps every
  field of it.

> [!WARNING]
> Read the first line of `terminal.txt` before you paste it. Three things are replaced with
> `***` there:
>
> - the values of `--api-key`, `--token`, `--host-token`, `--policy-token` and `--decision-key`
> - a password or a credential-named query parameter in `--base-url`, `--address`,
>   `--map-address`, `--camera-url`, `--decision-url` and `--policy-url`
> - a credential-named key in `--extra-body`.
>
> Nothing else on that screen is redacted. A secret you gave any other name, or passed as the
> value of any other flag, is in the file as you typed it ([SECURITY.md](SECURITY.md)).
