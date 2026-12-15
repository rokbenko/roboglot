# FAQ

Roboglot brings your own words to every robot. An LLM, the pilot, reads your task and picks
one of the robot's *verbs* at a time, such as `kick` or `go_to`. Each answer here starts with
the short version.

## Running without a robot

### Can I run it without a robot?

Yes, on a mock, an in-memory test double. This needs no robot and no key:
`roboglot run hello-world --robot microduck:mock --llm fake`.

Every adapter, the package that brings one kind of robot, has `mock` as its first backend:
`--robot microduck:mock`, `--robot lerobot:mock` and the rest that `roboglot list-adapters`
lists. A mock shows the contract, the gates and the CLI working, and not how a robot behaves:

* **Its clock** moves only when something sleeps on it.
* **Its camera** shows what is drawn. `microduck:mock` sends grey frames and a scripted pose,
  `lerobot:mock` draws a table, and `open_duck:mock`, `rosbridge:mock`, `xlerobot:mock` and
  others draw an orange ball.

So `find-and-kick` on `microduck:mock` aborts. There is no ball in a grey frame, so
`search_scan` fails three times in a row and the task's own `abort_when` ends the run.

### How close is `lerobot:mock` to the arm?

It is the arm's real backend, the code that drives an SO-101 on a desk, over an arm in memory
with a scripted policy. What it cannot tell you is how the arm moves.

* **What runs as it does on the arm.** The connect, the travel read off a calibration and the
  refusals past it, the rest move, the hold, the release and the close.
* **What differs.** With no rest pose recorded, the mock's close lets go of the arm. The real
  arm's keeps torque and says so.
* **Why it cannot tell you how the arm moves.** There are no dynamics under it, and a goal
  within the step cap is where the joint reads next.

`lerobot-lookout` succeeds on it with `--llm fake`.

## LLMs and providers

### Is the pilot always an LLM?

By default, yes, and nothing changes unless you ask it to. A run's pilot is the provider you
named, and every verb, every joint angle and every sentence comes from it.

`--decision-llm` is the one exception, and it is off unless you name one. It puts an optional
non-generative stepper, a decision LLM, in front of the pilot LLM.

* **It answers** the turns whose answer is a choice among calls the body already has: a read,
  the brake, a gripper, a gaze.
* **It needs** its own extra and, for a hosted one, its own key.
* **It cannot** author a number or a sentence, end a run or record a feasibility verdict. It
  is also not a provider, and `--llm` does not take one.

### Is a decision LLM a second pilot LLM?

No, and that is the whole reason it is allowed near a robot.

* **A pilot LLM generates tokens.** Asking it for a verb means asking it to write one, and it
  could just as easily write a joint angle.
* **A decision LLM generates nothing.** It scores the options you hand it against a state and
  returns which one, with a probability for each. There is no text in the answer, so there is
  nowhere for an invented verb or an improvised angle to come from.

TypeSafe, whose Jev was the first of them and gave the wire format its name, put it as *"LLMs
produce words for people. Jev produces typed decisions"*. The same holds for OpenAI's
Decisions API, the open servers you run yourself, the checkpoint that loads into this process,
and anything else you point `--decision-url` at, with `--decision-key` for one that checks a key.

[guides/decision-llms/README.md](guides/decision-llms/README.md) says what they do, what they
deliberately cannot, and roughly what they save.

### Does `uvx roboglot run … --llm anthropic` work with no extras?

No, and it now takes two of them rather than one. The default install is light on purpose: a
bare `uvx roboglot` has no vendor SDK and no robot either. Name the brain and the body
together:

* `uvx --from "roboglot[anthropic,microduck]" roboglot run hello-world --llm anthropic`, or
* `uv pip install "roboglot[anthropic,microduck]"`.

Whichever half is missing, Roboglot prints the command that fixes it. The provider one names
`roboglot[anthropic]`, and the robot one names `roboglot[microduck]` and the nine other
adapters. `--llm fake` still needs no key and no extra for itself, but it does need a body to
drive.

### Which LLMs can I pick?

Whatever the catalogue lists for the vendor you named. The catalogue is one hand-written table
of 122 ids across twelve cloud vendors. `roboglot list-models` prints it, and `--llm mistral`
(or any other name) narrows it to one vendor.

Every row carries a status, which is `current`, `legacy`, `preview`, `specialised` or `open`.
A notes column marks three things:

* **`default`** is the first row for that vendor. So `--llm openai` is the same as naming that
  vendor's first id after the colon.
* **`Responses API`** marks the OpenAI LLMs that refuse function tools on Chat Completions.
* **`no frames`** marks an LLM whose vendor does not document image input. It gets the
  detections as text instead of the camera frame, unless `--vision` says otherwise.

**Local presets** are deliberately outside all of this. `ollama`, `vllm`, `llamacpp`,
`lmstudio` and `local` take any id the server serves, or the first LLM it lists when you name
none.

**OpenRouter** sits between the two. Its rows are a selection rather than all it takes, so
`--llm openrouter:AUTHOR/LLM` can also name an id Roboglot does not carry. Unless Roboglot
refuses its spelling first, that id is [checked](#why-is-my-llm-rejected) when the run starts.
An id with a suffix (`google/gemma-4-31b-it:free`) needs `openrouter:` in front of it, because
`--llm` splits at the first colon.

No OpenRouter LLM has answered a real Roboglot request: everything after its LLM list has only
met a stand-in. See [guides/openrouter.md](guides/openrouter.md).

Anthropic has two extras of its own: `ROBOGLOT_EFFORT` (default `medium`), and
`ROBOGLOT_ANTHROPIC_FALLBACKS=0` to disable server-side refusal fallbacks.

### Why is my LLM rejected?

Because that vendor's catalogue does not list the id. Roboglot checks before it reads a key or
opens a connection, so nothing was sent anywhere:

```
$ roboglot run hello-world --llm openai:gpt-5 --robot microduck:mock
✗ error: openai: unknown LLM 'gpt-5' from --llm. Valid ids: gpt-6.1-sol (default), gpt-6.1-terra,
         gpt-6-astra, gpt-6-luna, gpt-6-sol, gpt-5.6-sol, gpt-5.6-terra, gpt-5.6-luna, gpt-5.5,
         gpt-5.4, gpt-5.4-mini, gpt-5.2, gpt-5.5-pro, gpt-5.4-pro, gpt-5.2-pro, chat-latest. See
         `roboglot list-models --llm openai`.

$ roboglot run hello-world --llm openai:grok-4.6 --robot microduck:mock
✗ error: openai: unknown LLM 'grok-4.6' from --llm ('grok-4.6' is a grok LLM: --llm grok:grok-4.6).
         Valid ids: gpt-6.1-sol (default), gpt-6.1-terra, gpt-6-astra, gpt-6-luna, gpt-6-sol,
         gpt-5.6-sol, gpt-5.6-terra, gpt-5.6-luna, gpt-5.5, gpt-5.4, gpt-5.4-mini, gpt-5.2,
         gpt-5.5-pro, gpt-5.4-pro, gpt-5.2-pro, chat-latest. See `roboglot list-models --llm
         openai`.
```

* **An id that belongs to somebody else** is named as such rather than just refused, which is
  the mistake worth catching early. Ids are unique across the catalogue, which is also why
  `--llm gpt-6-astra` can work out its own vendor.
* **`ROBOGLOT_LLM`** goes through the same check and gets the same refusal, with
  `ROBOGLOT_LLM` in place of `--llm` in the message. So a stale line in your `.env` cannot
  quietly start a run either.
* **A local preset** is never refused this way. Its LLM half is free text.

OpenRouter is checked in two steps. An id Roboglot will not take even where OpenRouter lists
it is refused on its spelling, offline and before a key is read:

```
$ roboglot run hello-world --llm openrouter:~anthropic/claude-opus-latest --robot microduck:mock
✗ error: openrouter: '~anthropic/claude-opus-latest' from --llm is refused: a `~` alias always
         resolves to the newest LLM of its family, so the LLM that answers could change under a run
         that names it. Roboglot lists openai/gpt-6-sol, openai/gpt-6-luna,
         anthropic/claude-sonnet-5.5, anthropic/claude-opus-5.5, anthropic/claude-fable-5.2,
         google/gemini-4-hydrogen, x-ai/grok-4.7. See `roboglot list-models --llm openrouter`.
```

An id that passes, and that Roboglot does not carry, is then looked up in OpenRouter's public
LLM list when the run starts. That sends one request to `openrouter.ai`, with no key. The run
is refused if the list does not carry the id, carries it without tool calling, or says it has
expired.

### The id is in the catalogue, but the vendor refuses my key.

Check which endpoint your key belongs to. Roboglot calls each cloud vendor at one fixed base
URL, and two of them have more than one to choose from:

* **Qwen** goes to DashScope's *international* endpoint (`dashscope-intl.aliyuncs.com`). A key
  issued on Alibaba's China console will not authenticate.
* **Cohere** goes to its OpenAI compatibility path rather than its native one.

`--base-url` moves any vendor that speaks OpenAI's API. That is every one of them except
Anthropic and Gemini, where the flag is accepted and ignored. `--extra-body` adds a field that
vendor wants and Roboglot never sends, on the same terms.

### Why did my OpenAI run move to a different API mid-flight?

Because some OpenAI LLMs refuse function tools on `/v1/chat/completions`, and every verb is a
function tool. They refuse at every reasoning effort, and name `/v1/responses` in the 400.
Roboglot reads that answer, moves the run to the Responses API and stays there.

* **An LLM the catalogue knows about** is marked `Responses API` by `roboglot list-models`. A
  run on one opens there, without spending a call to find out. Reading the 400 is what still
  covers an LLM the catalogue has not been told about.
* **`ROBOGLOT_OPENAI_API=responses`** starts there in every case.
* **`ROBOGLOT_OPENAI_REASONING_EFFORT`** sets the effort on either API.

### Are local LLMs supported (llama.cpp, vLLM, Ollama, LM Studio)?

Yes, with no API key. They all speak OpenAI's Chat Completions API, so `--llm ollama`, `vllm`,
`llamacpp`, `lmstudio`, or `local --base-url http://host:port/v1` works.

* **Tool calling** must be enabled on the server (`llama-server --jinja`,
  `vllm serve --enable-auto-tool-choice --tool-call-parser …`). A small LLM that writes its
  tool call as plain JSON is still understood.
* **Vision** is off unless you pass `--vision`.
* **A field the server wants in the body** goes in with `--extra-body`. That is how Qwen3 is
  told not to think on vLLM.

Details: [guides/local-llms.md](guides/local-llms.md).

## Seeing what happened

### How does the LLM "see"?

* **As text.** Every provider gets a line like `ball at bearing 12° left, ~0.80 m` from the
  detector.
* **As pictures.** Providers with vision get the duck-cam PNG for the last two turns. The
  Claude LLMs that bind their thinking (Opus 5.5, Fable 5.2, Sonnet 5.5, Haiku 5.5 and Fable
  5.1) get up to the last nine.

Composite verbs steer on detections at 10 Hz and never wait for the LLM.

### How do I see what the LLM was told, what it thought, and what it sent the robot?

You already do: the log is on by default. `roboglot run` narrates the whole run to stderr as
it happens, and every MCP tool call that reaches a robot comes back with a `log` list of the
same lines.

You get the system prompt once. Then each turn shows:

* the observation, and the LLM's reasoning where the provider returns any,
* the tool it chose, the tokens, the latency and what that call cost,
* every executor gate that fired,
* every intent that went to the robot, with a steering loop's burst collapsed into one line
  with its parameter ranges,
* the result.

`--no-log` or `ROBOGLOT_LOG=0` decides what you *watch* and nothing else. The narration stops,
and `runs/<ts>/transcript.jsonl` still has all of it, uncapped. Details and the event list:
[concepts/architecture.md](concepts/architecture.md#log), [ADR-0029](adr/0029-tracing.md).

<details>
<summary>It was the trace until 0.11: what became of the old names</summary>

* **The old subcommand, the old flags and the old variable names** had one release of grace,
  and 0.12 removed them. A script that still types one is refused and told so.
* **A `.env` that still sets one** is ignored and told so. That matters, because a name that
  quietly stopped being read would switch the log back on for whoever had turned it off.
* **The MCP result key** is the one that changed outright. An LLM learns the name from the
  tool description on every call, and carrying both would cost every call a second copy of the
  same thirty lines.

</details>

### Can I read a run after it finished?

Yes. `roboglot log` replays the newest run under `runs/` as the same lines it printed while it
ran. For an older one it takes a directory name, a timestamp prefix, the name you gave the
run, a task name or a transcript file.

* `--from-step N` starts part way in.
* `--no-prompt` drops the system prompt.
* `--thinking all` shows every character the LLM thought.
* `--frames` adds a line per camera frame.

It prints to stdout, so you can pipe it to a pager or a file.

**A solo replay** opens with a header saying when the run started, what it was named and what
the LLM was priced at. So a transcript still says a month later what it cost and why.

**A team replay** shows every member, each line prefixed with the robot that wrote it. Its
counters come from the team's own summary, and not from whichever member happened to finish
last. It has no header, because there is no one LLM and no one clock to put in it. Its name
and its rate are in `summary.json`.

**A run recorded before 0.11** replays unchanged. The only thing the rename from trace to log
touched on disk is one counter, `trace_dropped`, and the reader still takes that spelling
beside `log_dropped`.

### Where is what was actually on my screen?

In the run directory, as `terminal.txt`: everything the run printed, as plain text with no
colour codes in it. It opens with the command that started it and the version that ran it.

`roboglot log` replays the record and this is the screen, which is not the same thing. It has
the header panel, the warnings, the questions you were asked and the answers you typed, in the
order you saw them. It holds what you watched, so a run started with `--no-log` leaves a short
one. A team keeps a single file at the run root, because a team is still one terminal.

**Check it for secrets before you paste it into an issue** ([SECURITY.md](../SECURITY.md)). In
the command it opens with, the value of `--api-key` and `--token` is replaced by `***`, and
`--base-url`, `--address` and `--camera-url` keep their host and lose a password in the URL.
That is redaction by name, so a secret typed as the value of some other flag is in the file in
full.

### How do I find one run again a week later?

Name it when you start it. `--run-name "Example 1"` puts the name in the directory after the
task, `runs/20260921-155628-find-and-kick-example-1/`. Afterwards `roboglot log example-1`
finds it by that label.

**The label.** The name is lowercased, every run of anything that is not an ASCII letter or
digit becomes one hyphen, and the result is capped at 64 characters. Accents are folded rather
than dropped, so `Café 1` and `Cafe 1` both land on `cafe-1`.

**What you typed** is kept as `run_name` in `summary.json` and shown in the replay header, so
the label never loses what you wrote.

**A name with nothing ASCII in it at all,** which includes one written entirely in another
script, is refused before anything connects and before any directory exists:

```
$ roboglot run find-and-kick --run-name "!!!"
✗ error: --run-name '!!!' has no ASCII letters or digits in it, so there is nothing to name the
         directory after
```

**The label is looked up** ahead of both the timestamp prefix and the loose substring. So a
bench holding both `-example-1` and `-example-19` hands you the run you named rather than
whichever is newer. A run you called `2` is reachable by `2`, and is not answered by the first
run of 2026 that comes to hand.

### Why is the thinking line empty for my LLM?

Because that LLM did not return any. Only some do, and each in its own way:

* **Claude** returns a summary. Roboglot asks for one, since the default is to send the blocks
  back empty.
* **An OpenAI-compatible server** may fill `reasoning_content` or `reasoning`.
* **Gemini** returns thought parts when asked.
* **A local server that separates nothing** gets its `<think>` block split out of the answer.
* **OpenAI's own Chat Completions** returns a reasoning token count and no text, so that is
  what the log shows.

The scripted pilot has no reasoning either, but it does report which rule it followed, on the
same line: what it saw, how the last verb ended, and the verb that fell out. The line is
marked `[scripted]`, so it can never be mistaken for an LLM's own words. So a run with no API
key still shows you the shape of the log.

## Real robots

### Does the robot need a powerful onboard computer?

Not to be driven. Roboglot's own process, which calls the LLM and runs the detector, never has
to run on the robot itself. You run `roboglot run` on a laptop or a server, a network hop
away, and it talks to the robot from there. Nothing LLM-shaped *has to* run on the robot's own
board, so nothing here needs an NPU or a bigger board to keep up.

* **Open Duck Mini.** Its official target is a Raspberry Pi Zero 2 W. The Pi only ever runs
  its existing 50 Hz walk policy plus two small daemons, a bridge and a camera server. Neither
  does any perception or inference of its own. They do just enough to swap the gamepad for a
  socket and to serve a JPEG ([`bridge/open_duck/`](../bridge/open_duck/README.md)).
* **Microduck.** Its onboard computer works the same way, through `robotd`.
* **A robot with an NVIDIA Jetson,** as a ToddlerBot has. Roboglot still stays on the laptop
  and uses the board from there. `--host` reaches the LLM server on its GPU, a camera on it,
  YOLO detections computed on that GPU, and the board's health in `roboglot doctor`, all
  through one small daemon Roboglot ships for the board
  ([guides/jetson.md](guides/jetson.md)).

Robot Passport is the one exception. A robot that introduces itself to robots it meets runs
`roboglot onboard` on its own computer, an NVIDIA Jetson first, because its identity belongs
to its body. Nobody has run that on a Jetson yet ([passport/README.md](passport/README.md)).

### Does Roboglot use TOF or another depth sensor for obstacle avoidance?

Partly. It reads no depth sensor itself, but a map built from depth is read where the robot
keeps one.

* **`go_to` steers on the colour camera.** An HSV threshold (or optionally YOLO) gives a
  bearing and an apparent-size distance to one named target.
* **`go_to_place` plans round what the robot's map has seen to be solid**
  ([concepts/places.md](concepts/places.md)).
* **The Microduck's own `mapd`** builds its map from `tofd`'s depth frames, and is read where
  it answers beside robotd. Releases carry it from `daemon-v0.21.0`, and Roboglot's client,
  read on a branch before that, is UNVERIFIED
  ([adapters/microduck/README.md](adapters/microduck/README.md)).
* **The Open Duck Mini's official build** has no depth sensor at all.
* **The manifest schema** has a generic `tof` sensor slot for future adapters
  ([reference/manifest-spec.md](reference/manifest-spec.md)).

### How do I tune the detector for a real orange ball?

Photograph the ball under your light, sample its hue, and give the detector that hue ±8.
`ColorBlobDetector` takes `targets=(Target("ball", HSVRange(h_lo, h_hi, s_lo, v_lo),
size_m=radius, round=True), …)` in OpenCV HSV (H 0–180).

* **Set the field of view.** Pass `--fov-deg 62` to `roboglot run` for the IMX219.
* **Distance comes from apparent size.** Measure the pixel radius at 1 m once, and adjust
  `size_m` until it reads 1.00.
* **Or use YOLO.** Install `roboglot[yolo]` and pass `--detector yolo`, which runs YOLO in
  Roboglot's own process. A Jetson reached with `--host` runs the same YOLO on the board's GPU
  instead, and that one is `--detector host`.

### Does it remember anything between runs?

Since 0.6, a little, per robot. Each `adapter:backend` has a JSONL file under
`~/.roboglot/memory/`, and it holds two kinds of line:

* **Notes** the pilot chose to keep with the `remember` tool.
* **One line per earlier run,** which Roboglot writes itself: the outcome, the reason and the
  last few verb results.

The newest twenty notes and five episodes go into the next run's system prompt. It is
deliberately not a memory *system*: no embeddings, no search, newest wins, and nothing shared
between bodies. The executor never reads it, so a note can never widen an allowlist or lift a
budget.

The scripted pilot has no `remember` in its script, so `--llm fake` accumulates run outcomes
and never a note. See [guides/memory.md](guides/memory.md) and
[ADR-0025](adr/0025-memory-between-runs.md).

### Who decides the run succeeded?

The LLM, via `declare_success(reason)`, which is the honest state of the art. Nothing in
Roboglot checks that claim against the world. You check it in the frames and the transcript
the run saved.

A `--controller vla` run is the one exception: it succeeds only on a person's yes
([concepts/safety.md](concepts/safety.md#a-pilot-that-cannot-judge---controller-vla)).

### What if the robot cannot do what I asked?

It says so before it moves. Every robot carries a datasheet of what it weighs, can carry and
can reach. The pilot has to judge the task against it (`assess_task`) before any verb that
moves the body will run.

* **The task clearly exceeds a limit.** The run ends as `infeasible` rather than `failure`.
  Nothing moved, `roboglot run` exits 3, and the reason names which other shipped body could
  do it. It is remembered like any other run, so the next run on that robot is told what was
  already found not to fit it.
* **The pilot cannot judge from where it is.** It answers `uncertain`, and you are asked.
* **The number is wrong for the build in front of you,** say a printed gripper that holds more
  than the vendor's. A `glot: 2` task file can correct it with a `datasheet:` block. The
  prompt labels those figures as coming from the task file rather than from the maker.

See [reference/glot-spec.md](reference/glot-spec.md), [guides/memory.md](guides/memory.md) and
[concepts/safety.md](concepts/safety.md).

### Why can't the duck say words?

Upstream has seven duck sounds and no TTS. `quack(text)` maps your text to the closest tone
(`greet`, `inquire`, `alarm`, `wheee`, …) and logs the text.

### What does it cost?

As many LLM turns as the pilot takes, each a few thousand input tokens (mostly the system
prompt and one image) and a short tool call. Roboglot works the dollars out itself.

The catalogue carries a price per LLM in USD per million tokens, read off that vendor's own
pricing page and dated with the day it was read. 119 of the 122 ids have one. You see the cost
in:

* **Every `llm` record in `transcript.jsonl`** carries `cost_usd` for that call and
  `cost_usd_total` for the run so far.
* **`summary.json`** carries the run's `cost_usd` beside its `usage`, and the exact rate it
  was charged at.
* **The counters under the verdict,** which print the total. This is `hello-world` on
  `microduck:mock` with `--llm fake --price in=3,out=15`:

```
steps 3 · LLM calls 5 · tokens 5660+80 · time 0.4 s (LLM 0.0 s) · LLM calls p50 0.0 s, p90 0.0 s, max 0.0 s · first motion at 0.4 s, after 3 LLM calls · cost $0.0182
```

* **Cached input** is billed at the cache rate wherever a vendor reports the cached slice. A
  cache rate the vendor does not publish is charged at the full input rate, because a figure
  you act on should overstate rather than understate.
* **An LLM with no published rate** records `cost_usd: null` and prints `cost unpriced`
  instead of a zero, since a number that could not be computed must never read as one that
  came out to nothing. The run says so once on stderr, with the flag that fixes it. That is
  three ids today, Cohere's Command A family, for which Cohere publish no per-token rate at
  all.
* **A turn on OpenRouter** is costed at what OpenRouter says it billed, its `usage.cost`. That
  already knows which endpoint served the call and at what tier, and the call's `llm` record
  says `billed: true`. The fee OpenRouter charges when you buy credits is outside every run.
* **The `fake` pilot and every local preset** are priced at zero rather than left unpriced, so
  a `--llm fake` run with no `--price` honestly reads `cost $0`.

**Your own rate** goes in with `--price in=3,out=15[,cache_read=0.3,cache_write=3.75]` for one
run, or `ROBOGLOT_PRICE` for a shell full of them. Use it for a negotiated rate, a paid
endpoint behind a local preset, or an id the catalogue has never heard of.

### Windows?

Fully supported for the mocks, MCP and development. The real-robot `unix://` socket is
POSIX-only. Forward it with `ssh -L 9870:/run/robotd.sock <robot>` and use
`--address tcp://127.0.0.1:9870`.

### Can I run it on my Microduck today?

`--robot microduck:jsonrpc` is there for it, and has never touched hardware. Start with
`--dry-run`, read [adapters/microduck/README.md](adapters/microduck/README.md), and tell us
what happened.

It speaks `duck-ipc-proto` as Roboglot read it at daemon-v0.24.2, API v75, and serves a robot
on any version from API v23 up, with a warning when it is not v75.

## Driving it from somewhere else

### Can I drive it from the Claude mobile app?

Not yet: roadmap, not shipped. `roboglot serve-mcp` speaks `stdio` only, so Claude Code and
Claude Desktop spawn it as a local subprocess on the same machine and talk to it over pipes.

The mobile app reaches tools as remote connectors instead: servers that run persistently at a
network address with their own auth. Before a phone could talk to it, Roboglot would need an
HTTP or SSE transport, a long-lived process, a reachable address and authentication. The
details are in [guides/mcp.md](guides/mcp.md#why-not-from-my-phone-yet).

### Is control text-only?

From you, yes: a `--goal` string, a `.glot` file, or a chat message over MCP. There is no
voice or GUI input.

The loop is not text-only end to end, though. Cloud providers also read the camera frame as an
image each turn. Whatever the LLM decides is always one of a fixed set of verbs (`walk_to`,
`kick`, `quack`, …), and never a freeform command sent to the motors.

### Do I need to be near the robot to control it?

No, proximity is not the constraint. What matters is latency. The deadman expects `robot.move`
roughly every 100 ms, so a slow or flaky link stops the robot outright, however close you are
standing.

`robotd`'s socket only accepts connections from the robot's own computer, so control always
goes through a network hop (see [`Windows?`](#windows) above). That hop works the same across
the room or across the world.

## Security and privacy

### Is Roboglot production-ready?

No. It is a research prototype built around one trusted local operator, not a hardened
multi-user product.

* **There is almost no authentication anywhere.** `.glot` files with a `team:` block are
  refused over MCP for exactly that reason: the session is one LLM, and a team needs one LLM
  per robot rather than one for all of them.
* **Nothing arbitrates** two sessions driving the same robot at once.
* **Every real-hardware transport but one is experimental** and unverified end to end. The one
  that has run, `lerobot:real`, has run on an SO-101 on the days
  [adapters/status.md](adapters/status.md) lists.

The CLI and MCP server are both thin callers of the same executor and verb registry. So a real
client like a phone app would mean adding a network-reachable server and auth on top, not
rewriting the core.

### Can I control who's allowed to pilot my robot?

Barely, and only where Roboglot ships the robot side. Roboglot adds no login or accounts, so
access is mostly whatever your OS and network enforce.

* **`robotd`'s socket** can't be reached off the robot's own computer unless something bridges
  it. So the real gate there is SSH's authentication (and your Wi-Fi's), not Roboglot's.
* **`roboglot announce`/`discover`** do broadcast a robot's identity, unauthenticated, to
  anyone on the LAN ([guides/lan.md](guides/lan.md)). That is identity only, not a way to
  drive it.

The three exceptions are daemons Roboglot itself ships, for the Open Duck Mini, the ToddlerBot
and MOSS. Each binds loopback. If a token is configured, it checks one with
`hmac.compare_digest` before accepting a handshake, or any request on MOSS. The token goes in
with `--token`, or with a variable:

* `ROBOGLOT_DUCK_TOKEN` for the duck,
* `ROBOGLOT_TODDLERBOT_TOKEN` for the ToddlerBot,
* `ROBOGLOT_MOSS_TOKEN` for the rover. MOSS's own cockpit asks for none.

**The duck's camera server has no authentication at all, so tunnel it.**

**The daemon Roboglot ships for a Jetson cannot move a robot at all,** but it serves a camera
and a GPU. So it binds loopback too, and with a token set (`--token`, `--token-file` or
`ROBOGLOT_HOST_TOKEN`) it checks it on every request the same way.

**A gamepad does not out-rank remote commands on either duck**
([concepts/safety.md](concepts/safety.md)):

* On a Microduck, robotd walks on the newest twist from any client, the pad's or Roboglot's,
  and ranks none above another.
* On an Open Duck, Roboglot's daemon *replaces* the gamepad the walk loop reads. That makes
  the power switch the only thing that always wins there.

### What stops the LLM itself from doing something dangerous?

The executor, not the LLM's judgment. Every verb call is checked against the loaded `.glot`'s
allowlist, budgets and confirm gates before anything is sent. Machine-enforced `abort_when`
rules and preconditions (not fallen, not sitting) run right after. A refusal is enforced code,
not a request the LLM can talk its way around.

That is still only the software layer, and what the body adds under it varies. The Microduck's
`robotd` has fall detection, joint clamps and a deadman. An Open Duck Mini v2 declares `none`,
and the watching human is its fall detector. See [concepts/safety.md](concepts/safety.md).

### Does my data ever leave my machine?

Only if you choose a cloud provider. The `fake` pilot and any local LLM (`ollama`, `vllm`,
`llamacpp`, `lmstudio`) never send it anywhere and need no API key. A local LLM is still
served over its own local HTTP endpoint, though, so it is not literally air-gapped.

**The twelve cloud providers** are Claude, OpenAI, Gemini, Grok, Mistral, DeepSeek, Cohere,
Qwen, Kimi, GLM, Meta and OpenRouter. All of them send the prompt to that vendor's API over
the network, under its own terms. The camera frame goes with it wherever the LLM takes an
image. An LLM marked `no frames` gets the text detections instead.

**Read Meta's labels.** Two of its Muse Spark LLMs are a *contributor tier*, discounted in
exchange for Meta training on your prompts. `roboglot list-models` says so on those rows.

**OpenRouter does not run the LLM itself.** It is a router, so a run on it sends the prompt
and the frame to OpenRouter and on to whichever provider it picks for that LLM, under both
their terms.

* **What it keeps.** Its FAQ said on 2026-10-06 that it logs no prompt or completion unless
  you opt in, and does not route to a provider that logs, or whose policy it could not
  confirm, unless you switch on the model training toggle in your OpenRouter privacy settings.
* **How to narrow it.** `--extra-body` narrows the providers further per run, with
  `{"provider": {"data_collection": "deny"}}` or `{"provider": {"zdr": true}}` for zero data
  retention.
* **What Roboglot adds.** Every request carries
  `HTTP-Referer: https://github.com/rokbenko/roboglot` and `X-OpenRouter-Title: roboglot`.
  They credit Roboglot's traffic on OpenRouter's public app rankings and say nothing about
  you.

**One thing stays behind on your machine,** since 0.6: `~/.roboglot/memory/<robot>.jsonl`, a
plain text file of sentences about where things are. It is part of the prompt on the next run,
and so part of what a cloud provider sees. `roboglot memory show` prints it,
`roboglot memory clear` deletes it, and `--no-memory` never writes it.

See [guides/memory.md](guides/memory.md) and [guides/local-llms.md](guides/local-llms.md).

## What it can and cannot drive

### What does `uv pip install roboglot` give me?

The loop, and no robot at all. The core carries the CLI, the executor, the verb registry and
the MCP server. Every adapter is its own distribution built from the same repository, and you
choose the bodies:

```bash
uv pip install "roboglot[microduck]"    # the duck: the mock and the real one
uv pip install "roboglot[lerobot]"      # an SO-101 arm, with LeRobot on Python 3.12 or 3.13
uv pip install "roboglot[robots]"       # all ten, each with the SDK its real backend needs
```

The ten names are `microduck`, `lerobot`, `rosbridge`, `open_duck`, `xlerobot`, `alohamini`,
`toddlerbot`, `huebot`, `moss` and `rosarm`. `roboglot list-adapters` prints the whole table
whether or not you have any of them, marking each row `installed` or `not installed`.

When a command names no robot, what happens depends on how many you have installed:

* **None.** A command that needs a body refuses and names what to install.
* **One.** It uses that adapter's first backend, its `mock`. So the real robot is always one
  you name, with `--robot` or a registered name.
* **Several.** It refuses and lists what is installed, unless it runs a task file whose
  `robots:` names one.

### Which Python do I need?

Any from 3.11 to 3.15. A real SO-101 arm, and the learned policies that drive it, need 3.12 or
3.13.

| Python | What you get | What you do not, and why |
|---|---|---|
| 3.11 | the core, every adapter and its mock, every robot's real backend but the arm's, every LLM, YOLO | the real arm (`roboglot[lerobot]`) and its learned policies (`roboglot[lerobot-vla]`): LeRobot asks for 3.12. Both installs succeed and bring the adapter with its mock alone |
| 3.12 | everything, and it is the Python the arm was first driven on | |
| 3.13 | everything 3.12 does: LeRobot names 3.13 as its own | CI loads LeRobot on 3.12 alone |
| 3.14 | what 3.11 does | the real arm and its learned policies: LeRobot holds numpy below 2.3, which has no build for 3.14. The installs succeed as on 3.11 |
| 3.15 | what 3.14 does | the same two, and `roboglot[rosbridge]`, `roboglot[rosarm]` and `roboglot[robots]` need a package with no ready-made build for 3.15 yet, autobahn, so the install has to build it from its source |

* **`roboglot doctor` says it too.** Where LeRobot has no build for your Python, its `lerobot`
  rows name the Pythons that have one.
* **CI runs the whole test suite** on all five on Linux, and on 3.11 and 3.15 on macOS and
  Windows, with no robot and no provider's SDK installed.
* **If you wrote a System One decision server,** the requests to it go compressed from 3.14 on
  ([guides/decision-llms/local.md](guides/decision-llms/local.md#what-the-wire-format-requires)).

### Can two different robots share a task?

Yes, with a pilot team. Register them, group them, run it:

```bash
roboglot robot add duck microduck:mock
roboglot robot add arm lerobot:mock
roboglot team create pair --robot duck --robot arm
roboglot run team-hello --team pair --llm fake
```

Each body gets its own LLM pilot, each pilot's prompt carries the other's datasheet, and they
divide the task by talking. Each member keeps its own memory, and what one needs another to
know during the run it says with `tell`. `roboglot run team-hello --llm fake` does the same
thing with no registry at all.

The honest part: this has run on `mock` bodies and on no hardware. Each member's mock is a
test double of its own that shares nothing with the others. Nothing checks a claimed success.
`tell` has been exercised by the scripted pilot and by no real LLM
([guides/team.md](guides/team.md#the-pilot-team)).

### Can Roboglot drive something that is not a duck?

Since 0.4, yes: a robot is an adapter that returns a manifest, and the verbs come from the
manifest. The rule never bends: a verb that is not in the manifest does not exist on that
robot.

`roboglot list-adapters` shows the ten that ship:

* a Microduck, an Open Duck Mini v2 and a Huebot biped,
* a LeRobot arm, and an industrial arm on ROS 2, which so far only rehearses,
* an XLeRobot dual-arm cart, and an AlohaMini with two arms on a lift,
* a ToddlerBot humanoid,
* a MOSS rover that picks up litter,
* any base over rosbridge.

`roboglot list-verbs --robot microduck:mock` shows what one of them can do.
`roboglot validate your.glot --robot lerobot:mock` tells you, field by field, whether your
task fits that body.

Those ten are each their own package, and an adapter somebody else publishes is found exactly
the same way, through the `roboglot.adapters` entry point group, with no pull request to this
repository. Writing one: [adapters/writing-an-adapter.md](adapters/writing-an-adapter.md).

### Is a Jetson one of the ten?

No, and it is not an eleventh. A Jetson is a computer, not a body
([ADR-0044](adr/0044-a-jetson-is-a-host-not-a-body.md)). It has no manifest and no verbs,
`roboglot list-adapters` will never show it, there is no `--robot jetson:...`, and there is no
adapter to install for it.

Every Roboglot command but one stays off it as well. From the laptop, Roboglot names the board
with `--host` and uses what is on it, as [Does the robot need a powerful onboard
computer?](#does-the-robot-need-a-powerful-onboard-computer) describes
([guides/jetson.md](guides/jetson.md),
[ADR-0046](adr/0046-the-jetson-is-reached-not-run-on.md)).

The one command that does run on a Jetson is `roboglot onboard`, Robot Passport's service, on
a robot that carries the board. It can drive the robot from there, and it calls the Jetson a
board, never a robot
([ADR-0073](adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md)).

### Why do an SO-101 and a Microduck carry no Robot Passport?

Because an arm is fixed in place and will rarely meet another robot, and a toy-sized robot has
no computer on board that can run Roboglot. Roboglot drives an arm and a duck exactly as it
did before.

Since 0.29.0 a passport lives on the robot it describes, served by `roboglot onboard` from the
robot's own computer. So the robots that carry one are bigger mobile ones, humanoids and
robots on four legs. Many of them carry an NVIDIA Jetson that can run Roboglot, and others
another Linux computer that can ([passport/compatibility.md](passport/compatibility.md)).

### Why does `validate` say "requires kick, but arm-01 (lerobot-so101) does not provide it"?

Because it is true. A `.glot` lists what it needs (`requires`, or for a `glot: 0` file its
whole allowlist) and an arm has no legs. Either pick a body that has the verb, or write a task
for the body you have.

## The name

### Why "Roboglot"?

A polyglot speaks many languages. Roboglot speaks for robots in two directions: your own words
to every robot, and each robot's manifest and passport to every other robot. The command you
type is `roboglot`, and everywhere else the name is Roboglot
([ADR-0080](adr/0080-roboglot-is-the-communication-layer-between-people-and-robots.md)).

### Why do task files end in `.glot`?

A task file is written in the common tongue Roboglot gives a person and a robot. `.task` and
`.brief` are read the same way, for a file that would rather say what it is in plain English.
A file whose name ends in anything else is never read as a task, so a path given by mistake, or
by an MCP client, cannot show Roboglot another file.
