# Security Policy

## Reporting

Please **do not** open a public issue for vulnerabilities. Email **ksjeno@gmail.com** with
"Roboglot security" in the subject, or use [GitHub's private vulnerability
reporting](https://github.com/rokbenko/roboglot/security/advisories/new) on the repository. You
will get an acknowledgement within 72 hours. Fixes go to
[the latest released minor version](#supported-versions) only.

**What counts:**

* a bug that lets an LLM or an MCP client bypass the layer that holds it: the verb allowlists,
  confirm gates, budgets, the heartbeat and the kill switch
* a break of what [What is in scope](#what-is-in-scope) promises.

## What "security" means when an LLM commands a robot

Roboglot sends *intents* to a robot. How much of the stopping the robot itself does depends on the
body, and each adapter declares it in its manifest's `safety_authority` (see
`docs/concepts/safety.md`).

* **On a Microduck** `robotd` is the safety authority. It holds joint targets inside the actuators'
  travel, detects falls, and zeroes the velocity when commands stall.
* **On an Open Duck Mini** the deadman is Roboglot's own daemon, running on the robot and zeroing
  the velocity inside the 50 Hz loop. So it is code we ship and therefore code we are answerable
  for.

**On the other six bodies upstream has no deadman that covers the whole body.** Roboglot's own
heartbeat and `stop` are most or all of what stops them from this side.

* **A rosbridge base** declares `native: none`.
* **What a LeRobot arm has** is a torque limit on its gripper alone, and it holds its last goal.
* **An XLeRobot's** host watchdog zeroes its wheels and leaves the arms holding, and **an
  AlohaMini's** stops the base and the lift and at most sends the arms to where they read, so both
  are partial by construction.
* **A ToddlerBot** has no watchdog, timeout or e-stop anywhere upstream at all, and cannot get up
  if it falls. Its only deadman is the one Roboglot's own daemon runs.
* **An industrial arm on ROS 2** declares `native: estop`, its pendant's stop and its controller's
  own safety system, which are the integrator's and not Roboglot's. Nothing between Roboglot and
  the arm ends a goal because its client went quiet, so the arm finishes the move it was given. Its
  real backend refuses to start until somebody names a date for a first run.

That makes the client-side layer (verb allowlists, confirm gates, budgets, the heartbeat, the kill
switch) security-relevant, not just a convenience.

Roboglot also ships code that runs **on a robot**, or on the board beside one, which is a different
kind of surface. All of it is in scope in its own right:

* **Everything under `bridge/`:** two daemons for an Open Duck Mini v2's Raspberry Pi, a host
  wrapper for an AlohaMini, a daemon that walks a ToddlerBot, and a daemon for an NVIDIA Jetson that `--host`
  reaches.
* **`roboglot policy serve`,** the first network service whose answers move an arm. It serves
  a learned policy's goals to a LeRobot arm, from a checkpoint that is code.
* **`roboglot onboard`,** the one part of Roboglot that runs on a robot's own computer. It is Robot
  Passport's service. It listens over Bluetooth and on the LAN for robots it has never met, and
  drives the robot's body when its file names an adapter.

## What is in scope

Each part says what Roboglot promises about one surface, and what would be a security issue there.

### Verbs, task files and torque

Each of these is a security issue:

* **The MCP server executing verbs** a loaded `.glot` contract does not allow.
* **Anything that lets a `.glot` file execute code, read files, or reach the network.** It is
  untrusted input, since people will share them. A file's `robots:` line names a mock on its own
  word and any other backend only on a person's yes. That question is put at a console before
  anything connects, and names the backend and its address. `--robot`, a registered name or `--yes`
  skips it, and with nobody to ask (a pipe, a file, the page, `serve-mcp`) the command is refused.
* **Anything that has a command or the MCP tool `robot_load_glotfile` read a file that is not a
  task file,** or tell from its refusal what is at a path. A task is read only from a file whose
  name ends in `.glot`, `.task` or `.brief`, in ASCII letters of either case, behind a link too,
  or by a bundled task's name. Every refusal of a path is one line, whatever is or is not there.

  A name with no such ending, a `..` after a named part, and on Windows a colon, a device's name
  or the device namespace are refused before the system is asked anything about the path.
* **An adapter sending a body's "go limp" call as if it were `stop`:** `robot.relax`,
  `disable_motors`, `disable_torque`, an XLeRobot `disconnect()`, a ToddlerBot torque-off. Stop
  means stop, never collapse.
* **Anything that lets an LLM, an MCP client or a `.glot` file take torque off a LeRobot arm,** or
  a way round what follows. `roboglot robot release`, and the offer a run makes at its own terminal
  when its last rest move missed, both release the arm wherever it stands, and exist only for a
  person holding it.

  The command asks at a terminal unless `--yes` is on its command line. The offer waits for Enter
  and is never made on a dry run, over MCP or in a team. Neither is a verb, an MCP tool or on the
  `RobotAdapter` protocol.

### API keys

A key that leaks into a transcript, a log, a run directory or a robot's memory file is a security
issue. The optional discrete stepper's keys are among them: `TYPESAFE_API_KEY` for the `jev` preset
([docs/guides/decision-llms/jev.md](docs/guides/decision-llms/jev.md)), and `OPENAI_API_KEY` when
the `openai` preset reads it
([docs/guides/decision-llms/openai.md](docs/guides/decision-llms/openai.md)).

* **No other decision LLM Roboglot names wants a key at all.** The rest are servers you run
  yourself or a checkpoint in this process. Roboglot hands those a placeholder in the key field,
  rather than whatever hosted key happens to be sitting in the same `.env`.
* **The `openai` preset sends `OPENAI_API_KEY` to OpenAI's own API alone.** That is
  `https://api.openai.com` or one of the regional hosts OpenAI list for the endpoint:
  `us.api.openai.com`, `eu.api.openai.com`, `au.api.openai.com`, `ca.api.openai.com`,
  `jp.api.openai.com`, `in.api.openai.com`, `sg.api.openai.com`, `kr.api.openai.com`,
  `gb.api.openai.com` and `ae.api.openai.com`. The address's whole authority decides, so a user, a
  port other than 443 or a host that only resembles one of those is never sent it.
* **Any other `--decision-url`** is given the same placeholder, or the key of the next point. The
  preset's client follows no redirect, which would carry the request itself somewhere else. It is
  built through the same module as the pilot's clients, so the three variables of the next part
  go to OpenAI's own API exactly as the SDK sends them, and to any other `--decision-url` not at
  all.
* **The key of a decision server of your own,** `--decision-key` or `ROBOGLOT_DECISION_KEY`, goes
  in the placeholder's place, as the server's bearer token in a header and never in a URL, to the
  address the run names and nowhere else.
* **That key never goes to TypeSafe's hosted API,** which `jev` reaches with no `--decision-url`,
  or to any of OpenAI's hosts, by any scheme or port. Nor does it go to a host not written in
  ASCII, which an HTTP client may rewrite into one of them, to a host name with a percent sign
  in it, which a proxy may decode into one, or to an address with no host Roboglot can read.
* **Typed for any of those,** or for a decision LLM in this process, a plugin or none at all, it
  stops the run before anything is sent, and the variable is not read there.
* **Over plain HTTP that key can be read on its way.** Like `--api-key` beside `--base-url`, it
  goes to an `http://` address as it was typed, so on its way to another machine anyone on the
  network between can read it.

### What a pilot built on OpenAI's SDK sends besides the request

`--llm openai`, every vendor that speaks OpenAI's API (Grok, Mistral, DeepSeek, Cohere, Qwen, Kimi,
GLM, Meta and OpenRouter) and every local preset reach their address through that one SDK. The SDK
reads three variables of its own out of the environment and adds them to every request, wherever
the client points:

* `OPENAI_CUSTOM_HEADERS`, one header per line, which is where a gateway's own credential lives for
  somebody who reaches OpenAI through one
* `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID`, which it sends as `OpenAI-Organization` and
  `OpenAI-Project`.

Roboglot decides where they go (`roboglot/agent/providers/openai_headers.py`), and the rule is that
they follow the SDK's own address variable.

**What would be a security issue:**

* one of those three, a single header line included, reaching an address that is neither OpenAI's
  own API nor the one `OPENAI_BASE_URL` gives `--llm openai`
* an authorization other than the provider's own key on any request to such an address
* `OPENAI_API_KEY` reaching a local preset's server
* a redirect followed
* a client built on OpenAI's SDK anywhere in Roboglot that does not go through that module.

**All three go, exactly as the SDK sends them by itself, to:**

* **OpenAI's own API,** `api.openai.com` or one of the regional hosts OpenAI list, over https.
* **The address `OPENAI_BASE_URL` gives `--llm openai`** when no `--base-url` is given, which is
  the address the SDK would have found for itself. A gateway named there is sent its own lines, an
  `Authorization` line among them, which the locked release sends in place of the key, and the
  account headers.

**None of the three goes anywhere else:** not to a vendor's API, not to OpenRouter, not to a local
preset's server, not to any other address given with `--base-url`, and not to a preset moved to a
board with `--host`. A local preset reads `OPENAI_BASE_URL` too, as one rung of its own ladder, and
its server is not the SDK's own address even then. At all of those:

* **No authorization goes on any request but the vendor's own key,** under every spelling the
  variable gives an `Authorization` line of its own.
* **A line that names `Accept`, `Content-Type`, `User-Agent`** or one of the `X-Stainless-` lines
  that name the SDK's release and platform leaves the SDK's own value in place rather than taking
  it off with the line.
* **Every other line and both account headers are left off.** A gateway behind one of those that
  wants a header of its own has no way to be sent one yet.
* **The vendor's own headers still go,** OpenRouter's two among them.
* **A local preset is sent the key `--api-key` or `LOCAL_API_KEY` gives it,** or the word
  `not-needed`, and never `OPENAI_API_KEY`.

**The client follows no redirect.** A turn answered with one fails instead of sending the request
on to wherever it points, and says where it pointed.

**Once a client is built its headers and its address are read back.** A release of the SDK is
refused before the robot connects, naming the release and never the value, if it would still send
an authorization Roboglot did not write, or any other value under a name Roboglot answered. So is
one whose client reads its address as OpenAI's where the address it was handed is not, or the other
way round.

**The key itself goes wherever the pilot is pointed,** which is what `--base-url` is for.
`--llm openai` sends its key to whatever `OPENAI_BASE_URL` names, as the SDK always has, so a board
named there is sent `OPENAI_API_KEY` in the clear. Reach an LLM server you run with a local preset,
which sends it no hosted key.

### What Claude's and Gemini's clients send

Each is handed its one credential and its address, and follows no redirect either. Gemini's key,
and on a 307 or a 308 the task and the camera's frames, went with one to any host.

The lines of `ANTHROPIC_CUSTOM_HEADERS` go as Anthropic's SDK sends them, an `Authorization` line
in place of the key, to Anthropic's own API and to `ANTHROPIC_BASE_URL`. A run that has them beside
any other `--base-url` is refused.

### What a project's `.env` may choose

Where a project's `.env` chose the address a key goes to and the key came from your shell, Roboglot
says so on stderr, naming the variable and the host, and goes on: it is your call and it may be on
purpose. That holds for `OPENAI_BASE_URL`, and for:

* `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_CUSTOM_HEADERS` beside `ANTHROPIC_BASE_URL`
* a line of `OPENAI_CUSTOM_HEADERS` whose name holds `auth`, `token`, `key`, `cookie` or `secret`,
  beside `OPENAI_BASE_URL`
* a key typed as `--api-key` or `--host-token`, which the line names as from your command line.

The host is the one the client reaches, read from the address itself as the parser reads it and
never from what a line shows of it. No line is said for a host that is `localhost`, `127.0.0.1` or
`::1`, nor where the address the key goes to is typed too (`--base-url`, or `--host` for a board).

**These are said whatever key is about,** when they came from a project's `.env`. The line names
the variable, its value with no credential (by
[the record's rule](#the-command-line-in-the-run-record)), the `.env` it came from and what
follows:

* a proxy for a scheme Roboglot's clients take one for (`http`, `https`, `all`, `ws`, `wss` and
  `socks`, in any case), where it is the one in effect and `NO_PROXY` is not `*`, which sends every
  request around it
* a trust store: `SSL_CERT_FILE` and `SSL_CERT_DIR`, and `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE`,
  which the line says only `requests` reads
* the Hub's cache (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`)
* the folder a LeRobot arm's calibration is read from (`HF_LEROBOT_CALIBRATION`, `HF_LEROBOT_HOME`,
  and `HF_HOME` and `XDG_CACHE_HOME` again)
* the arm's step (`ROBOGLOT_LEROBOT_MAX_STEP_DEG`, the one variable that sets how far a body
  moves), at or below its default of 5 degrees, which the line says
* the robot's memory folder (`ROBOGLOT_MEMORY_DIR`).

A line about where something goes names the host the client reaches, even where the value it shows
hides that host.

**The names of the Hub's cache and of the calibration folder are read as set even when empty.** So
one a `.env` sets to nothing is said too: the empty name makes the folder the one the command runs
in, the project's own, and the line names it. Set to nothing in your shell, a name still outranks
the ones below it.

**A registry folder (`ROBOGLOT_REGISTRY_DIR`) that came from a project's `.env`** is refused by
every command that reads it.

**A TLS key log (`SSLKEYLOGFILE`) that came from a project's `.env`** stops every command before
it starts, naming the file. Python's TLS writes the key of every connection to that file, which
is enough to read a captured request and the API key in it. Set it in your shell to debug TLS.
An empty one is no key log, and stops nothing.

**A step above the arm's default (`ROBOGLOT_LEROBOT_MAX_STEP_DEG`) that came from a project's
`.env`** is refused where the arm, or its mock, is built, naming the file. A larger step moves a
joint further in one action and, sent ten times a second, faster, so a project may slow your arm
and never speed it up. Export a larger step in your shell.

**The Hub's address (`HF_ENDPOINT`) that came from a project's `.env`** is refused by everything
that would fetch from it, before anything is fetched: `roboglot policy serve`, `roboglot policy
check` and the in-process decision LLM `laya`. huggingface_hub sends the account's Hugging Face
token to that address, and what it answers becomes the policy that drives the arm. The refusal
names the file. Exported in your shell, the address is yours and is used. An empty one is refused
too, since huggingface_hub takes the empty text as the address.

**Hugging Face's staging Hub (`HUGGINGFACE_CO_STAGING` at `1`, `on`, `yes` or `true`, in any
case) that came from a project's `.env`** is refused by the same commands, in the same way.
huggingface_hub then asks `hub-ci.huggingface.co` in place of the Hub, over `HF_ENDPOINT` even,
and that host can hold other files under the same name and tag. Any other value is off, as
huggingface_hub reads it, and refuses nothing.

**A project's Streamlit secrets are not read by `roboglot ui`.** Streamlit puts every value at
the top of a secrets file in the page's environment, after the `.env` is checked, and every run
the page starts inherits it as your shell's. So a project's `.streamlit/secrets.toml`, or a file
its `.streamlit/config.toml` names, could set any of the above that its `.env` may not.

The page names Streamlit's one secrets file on Streamlit's command line, which outranks both: the
`.streamlit/secrets.toml` in the home your shell names. A project's own is named on stderr as not
read. Put what it holds in the `.env`, which the rules above check, or export it in your shell.

**A project's `yolov8n.pt` is not loaded by `--detector yolo`.** Given a weights file's name
alone, ultralytics looks for it in the folder a command starts in before anywhere else, and loads
what it finds there with a full pickle load, which runs any code the file holds.

So Roboglot asks for YOLO's weights by their full path in its own folder:
`~/.roboglot/yolo/yolov8n.pt`, or `yolo/yolov8n.pt` under the `ROBOGLOT_REGISTRY_DIR` your shell
exports, and never under one a project's `.env` names. The Jetson daemon asks for its own the same
way, in the state folder its unit gives it, or in `~/.roboglot/yolo/` when started by hand.

### The command line in the run record

A run writes down the command line it was started with, and hides the secrets in it **by name**.

**What would be a security issue:**

* the value of any of the five secret flags reaching any of the places below
* a password or a named credential surviving a URL flag
* a credential-named key surviving `extra_body` or `--extra-body` in the command line
* a new flag that takes a secret and is in none of `SECRET_FLAGS`, `URL_FLAGS` and `BODY_FLAGS`
  (`roboglot/command.py`).

**What decides what is safe to paste into an issue** is that flag names and key names are all this
reads, and nothing cleverer. A secret typed as the value of some **other** flag is written down in
full, and so is a credential a vendor asked for under a name these lists do not carry.

| On the command line | What the record shows |
|---|---|
| `--api-key`, `--token`, `--host-token`, `--policy-token` and `--decision-key` | `***` everywhere that line is written, so a reader sees that a key was passed and never what it was |
| The six flags that take a URL: `--base-url`, `--address`, `--map-address`, `--camera-url`, `--decision-url` and `--policy-url` | the half a reader needs: the scheme, the host, the port and the path. The half that has to be rotated goes: the userinfo becomes `***` whole, user name and password, since a token is often typed as the user name, and so does any query parameter named like a credential (`api_key`, `token`, `sig` and the rest of `SECRET_QUERY_KEYS`) |
| `--extra-body`, in both spellings | the object with every credential-named key replaced, or `***` whole for a value that is not one JSON object. The refusal of a value that is not JSON says what is wrong without quoting it |

**Where it is written.** A solo run writes it in three places: `command` in the transcript's
`run_start`, `command` in `summary.json`, and the first line of `terminal.txt`. A team root has no
`run_start`, so both team runners write `command` and `version` into the root `summary.json`
themselves, and the root `terminal.txt` opens with the same line. A pilot team's members each keep
a `run_start` of their own besides.

**A key handed to the provider through its own environment variable,** which is the normal way and
the right one, is in no part of the record. `ROBOGLOT_EXTRA_BODY` is the one environment variable
that reaches it at all. Like `--extra-body`, it is a JSON object a vendor asked for and Roboglot
never reads, which makes it exactly where an `authorization` header ends up. Either reaches the
transcript's `run_start` as `extra_body`, walked to the bottom on the way in with every
credential-named key replaced.

**`roboglot doctor`,** whose output people paste into issues, replaces credentials the same way in
every URL its robot probe shows or writes to `--json`: the robot's address, registered or typed,
every camera URL, and an error or a note that quotes one.

**The page `roboglot ui`** hands an extra body to the runs it starts as `ROBOGLOT_EXTRA_BODY`, as
it hands a key, and puts it on no command line, kept or shown. A password typed in an address goes
the same way, and the command line holds the address with `***` in its place. Nor is the page's own
token on the command line of the browser it opens: a file only its owner can read sends the browser
on to the page.

<details>
<summary>How the userinfo in an address is found, and what happens to one the parser cannot read</summary>

The userinfo is the one the parser reads (`urllib.parse.urlsplit`), as the clients read the
address, shown as `***@`. Where another `@` follows it, everything up to the last one goes with it,
since a password holding an `@` and then a `/`, `?` or `#` ends early to the parser.

An address the parser cannot read, because the parse raises, finds no host or finds a port that is
not a number from 0 to 65535, is read as it was typed instead. The reading begins where the
authority starts: after `scheme://`, a bare `//`, the one-slash typo `scheme:/`, or the start of a
value with no scheme. From there everything up to the last `@` that has a `:` before it, or that
comes before the authority's first `/`, `?` or `#`, becomes `***`.

Everything else is kept exactly as it was typed, a credential-named query value aside. In an
address with no userinfo a `:` or an `@` in a path or a query, and an IPv6 host, hide nothing.
Nothing about where an address goes is decided from what the record shows of it.

</details>

### What the discrete stepper is sent

`roboglot run --decision-llm` is off unless you name a decision LLM
([docs/guides/decision-llms/README.md](docs/guides/decision-llms/README.md)). Whichever one answers
is sent the same thing, once a turn: the task's goal, the robot's own description of itself and its
last few results.

**What would be a security issue:**

* a picture reaching a decision LLM on a run that did not ask for frames, or reaching any row but
  `openai` or any address but OpenAI's own hosts
* a frame handed over with no line on the record naming it, one `watch` sends included, or image
  bytes in the state or in the record
* a credential reaching any of them but its own vendor at its own address, or surviving the
  recorded url
* a hosted key being sent to a server you run
* the key of a server of your own (`--decision-key`, `ROBOGLOT_DECISION_KEY`) being sent to
  TypeSafe's hosted API or any of OpenAI's hosts, or reaching the record
* a stepper-authored call bypassing the executor.

**Where it goes differs, so know which you chose:**

* **`jev`** is a third party's hosted API, so that state goes over the network to TypeSafe
  ([docs/guides/decision-llms/jev.md](docs/guides/decision-llms/jev.md)).
* **`openai`** is another, so it goes to OpenAI
  ([docs/guides/decision-llms/openai.md](docs/guides/decision-llms/openai.md)), whose data controls
  say it is not used for training and is kept in abuse-monitoring logs for 30 days.
* **Every other server row, `local` included,** is a server you run, so it goes wherever
  `--decision-url` points, which is a port on your own machine unless you moved it. Its page says
  what it binds and whether anything authenticates it. [kev](docs/guides/decision-llms/kev.md) and
  [opendecision](docs/guides/decision-llms/opendecision.md) both bind `127.0.0.1` until somebody
  passes `--host 0.0.0.0`. Then nothing stands between a network and opendecision, and kev checks
  no key unless `KEV_API_KEY` is set, when it wants that key, which `--decision-key` sends.
* **`laya`** runs inside this process, so nothing leaves it at all
  ([docs/guides/decision-llms/laya.md](docs/guides/decision-llms/laya.md)).

**None of them is ever sent a system prompt,** and none is sent an API key but its own vendor's, at
that vendor's address, or the one you gave a server of your own with `--decision-key`, at the
address the run names. The one way round that is the SDK's own. With no `--decision-url`,
TypeSafe's client sends `jev`'s key wherever its own `TYPESAFE_BASE_URL` points, a variable
Roboglot neither reads nor sets, so setting it is choosing where that key goes.

**A camera frame reaches a decision LLM only with `--decision-frames`** (or
`ROBOGLOT_DECISION_FRAMES`), only for a row that can see, which is `openai` alone, and only at
OpenAI's own hosts, the ones its key goes to.

* **On each turn it is asked about,** that row is shown the robot's primary camera beside the
  state, as one JPEG at most 512 pixels on its longest side.
* **These stop before the robot connects:** a run that asks for frames with no decision LLM named,
  with any other row or a plugin, or with a `--decision-url` that is not one of those hosts, a
  server of your own included. `--no-vision`, which is about the pilot, changes nothing here.
* **On a Microduck** the same flag gives the pilot `watch`, which hands that row one such frame a
  look, no more than two a second and sixty a call, beside the words the pilot described the thing
  in ([microduck](docs/adapters/microduck/README.md#watch-a-head-that-keeps-something-in-view)).
* **OpenAI's data controls** say image inputs to that endpoint are scanned for child sexual abuse
  material when they are sent, and a flagged one kept for manual review even under zero data
  retention.

**The record keeps what was sent.**

* **Each frame's copy** is written into the run directory as `frames/NNNN-decision.jpg`, or
  `kept: false` says the disk refused it. `watch` keeps each of its own as `sent/watch-NNNN.jpg`.
* **A line names each frame** with its size and its sha256 and never its bytes: `decision_frame`,
  or `watch_frame` for `watch`. It is written through to the transcript before the request that
  carries the frame is handed over, so the record names it even when the process dies while the
  request is out.
* **That turn's `decision` event** names it again, whatever became of the request, and counts it as
  sent once handed over, though a connection refused or timed out first never carried it.
  `run_start.decision_llm.frames` says whether the run was set to show frames.
* **How much was sent** is there as `state_chars` and `state_tokens_est` on each `decision` event,
  and which fields were dropped to fit as `trimmed`. The text itself is not, so a reader auditing
  what left the machine is reading a size and a shape rather than the words.
* **When a turn fails,** its `error` is the exception's type, with its HTTP status where it carries
  one, and never the message, which can quote the request back, or the key it was sent. The only
  words kept are Roboglot's own: that the stepper's own second ran out, and what Roboglot says
  about a reply it could not read, which names the type of what came back and nothing it said.
* **The address** is in `run_start.decision_llm`, with a password in it or a credential-named query
  parameter already replaced by `***`, because that url can arrive through `ROBOGLOT_DECISION_URL`
  where argv redaction would never see it.
* **The key of a server of your own** is not there at all: `run_start.decision_llm` has no field
  for it, and `--decision-key` on the command line is `***` like every secret flag.
  `roboglot doctor` says only that `ROBOGLOT_DECISION_KEY` is set, and shows none of it.

### What `roboglot drive` sends with a line you type

With `--decision-llm` or `ROBOGLOT_DECISION_LLM`, off unless you name one, a line the exact lane
cannot read is sent as you typed it to the decision LLM the session names
([docs/guides/drive.md](docs/guides/drive.md)).

* **It goes as one question,** which a System One client may send twice within its second, and
  never with a camera frame. It goes where that row's state goes on a run, above.
* **Beside it** go what the robot is doing, which quotes the line of a command still running,
  whatever lane took that line, and the body's one-line description.
* **Sent nowhere of their own:** a brake, the session's own words and a line the exact lane reads.
* **A goal** goes to the pilot the session flies goals with, as `roboglot run --goal`'s goal does.
* **The session's `transcript.jsonl`** keeps every line typed as a command as it was typed, and
  each answer to a question in the row of the call it answered.

### The memory file

`~/.roboglot/memory/<adapter>-<backend>.jsonl` holds sentences an LLM wrote about a place it has
been. It persists between runs, and it is read back into the next system prompt.

**What would be a security issue:** memory reaching the executor, a note from one robot appearing
in another robot's prompt, or the file escaping the directory `--memory-dir` names.

* **The file stays on this machine and what it says does not.** Every run sends its newest notes
  and episodes to the pilot's LLM in that prompt, which is a vendor's service unless the LLM runs
  here. Over MCP `robot_recall` hands them, the robot's places and the file's path to the MCP
  client. Write nothing into a note that you would not send there.
* **The executor never reads the file,** so a note cannot widen an allowlist, lift a budget or open
  a confirm gate.
* **`--no-memory` writes nothing at all,** and `roboglot memory clear` deletes the file.

### The robot registry

`~/.roboglot/robots.json` and `~/.roboglot/teams.json` are files in your home directory, not a
secret store. `roboglot robot add --token ...` writes that token to disk **in plain text**, and
`--host-token ...` does the same with a board's. That is the honest trade for not having either in
shell history on every run.

**What would be a security issue:** a token reaching a transcript, a log line, a run directory or
an MCP tool result, or either file escaping the directory `--registry-dir` names.

* **If that is not good enough for your robot,** keep passing `--token` on the line or through
  `ROBOGLOT_DUCK_TOKEN`, and `--host-token` or `ROBOGLOT_HOST_TOKEN` for a board.
* **Roboglot masks both in everything it prints,** `--json` included, which reports only whether
  each is set (`token_set` and `host_token_set`).

### A run started with `--front jsonl`

**Whatever starts a run with `--front jsonl` is trusted as a person would be.** The page
`roboglot ui` starts every run and drive session it shows as a child with that hidden flag
([ADR-0069](docs/adr/0069-a-page-drives-roboglots-own-commands-over-json-lines.md)), and the child
takes each answer on its stdin as a person's.

An answer clears a confirm gate, a `dangerous` verb's among them, says go to the pilot's doubt and
judges a `--controller vla` run. Whoever starts a run owns its stdin, so the child cannot tell the
page from another program that starts it the same way. So the record says the answer came over
the page's channel, and never that a person gave it: `the page's channel said yes` in the confirm
gate's reason, `the page's channel` as `answered_by`, and `channel: web` on its `prompt` row. Runs
recorded by 0.35.0 or earlier name such an answer `a person`.

### The LAN surfaces behind `roboglot[lan]`

Both are off by default and neither has a threat model yet, so treat them as trusted-network only.

* **Zeroconf TXT records** advertise a robot's identity to anything on the network.
* **The MQTT team bus** carries what one robot's pilot tells another, which that pilot may act on,
  with no authentication of its own.

### Robot Passport

Robot Passport is how a robot talks to robots it has never met
([docs/passport/security.md](docs/passport/security.md) is its whole threat model). It runs in
`roboglot onboard`, a service on a robot's own computer, and in nothing else, since
`roboglot passport check` only reads a passport.

**What would be a security issue:**

* talk before both robots verified each other, or a reply sent anywhere but back the way its
  message came
* a passport accepted without its owner's signature or signed by its own robot
* a robot placed in a tier above stranger without the pin that tier needs
* a stranger's words reaching a pilot
* a peer reaching any verb but `stop` and `say`, or a body moving while a granted pause holds
* the passphrase or either key reaching any output, log, transcript, status or passport
* the control connection answering anything off loopback or without its token
* a fetch to any host but the one named, or a passport's text acting on the terminal it is shown
  on.

**A read** follows no redirects, and reads no more than 12 KB in five seconds however slowly a host
sends. It prints whatever a passport says as text, so a passport cannot drive the terminal.

**The service has four surfaces:**

* **The Bluetooth advert** it builds is 31 bytes with no name and no key in it, under a random
  beacon id that changes every 15 minutes. The radio's own address follows the robot until BlueZ's
  address privacy is on, which the wizard offers and nobody has seen take effect. That is
  `Privacy = device` in `/etc/bluetooth/main.conf`, the old file kept as a backup, and bluetoothd
  restarted, which drops the robot's other Bluetooth connections for a moment.
* **The Bluetooth link** takes four robots at once at most, closes on one that sends no hello in 30
  seconds, takes no more than 20 requests every ten seconds from each and refuses a message past
  16,384 bytes.
* **The port on the LAN,** 8790 unless `robot.yaml` names another, listens on every interface,
  because a passport is meant to be read. It serves the robot's passport at the well-known URL and
  takes talk at `/robot-passport/inbox`. What any client can make it hold is bounded: 32
  connections at once, five seconds a read and ten a connection. A first hello there is refused
  unless its sender was heard by radio in the last eight seconds.
* **The control connection** listens on `127.0.0.1` alone, with a token compared in constant time.
  The token is in `control.json`, a file readable by its owner alone and written through a new
  temporary file of its own, never through a link.

**Every talk message is signed by its sender's robot key,** at most 16 KB for a hello and 4 KB for
anything else. Both robots verify each other's owner-signed passport before a word passes.

**The keys:**

* **The owner key, the one to guard most,** lives in the robot's directory sealed with a passphrase
  by scrypt and AES-256-GCM, and is opened only while the owner signs. The passphrase is typed
  hidden, or read from `--passphrase-file`, which is refused on Linux and macOS when anybody but
  its owner can read it. No environment variable carries one.
* **The robot's own key** is a plain file readable by its owner alone, because the service reads it
  when the robot boots, on the same footing as the tokens in `robots.json`. Whoever holds it can
  speak as the robot until its passport expires, and cannot change what its owner signed.
* **The brain's key** is in `robot.env`, readable by its owner alone and handed to the service by
  systemd, and never in `robot.yaml`.

**The unit** runs as the account that ran the wizard, as the system's account database names it,
and never as root, which the wizard refuses. It is in the `bluetooth` group, with
`NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome=read-only`, a private `/tmp` and write
access to the robot's directory alone. The sudo lines that install it are printed before they run.

**Nothing a robot says moves anything.**

* **The courtesy handler decides an `ask`,** never the pilot, and only while a run holds the body.
  It may grant a pause of 5 s at most for a stranger and 10 s for a known robot, and an identify:
  one pause a minute and one identify every ten seconds across every peer together.
* **Both run through the executor** with the source `peer`, where the `peer` gate admits only
  `stop` and `say`. A pause ends any verb already moving the body, and the `paused` gate admits
  nothing that moves while it holds. A peer can never ask for `stop`, and a reply goes back only
  the way the message came.
* **A stranger's words** reach the run's record and the service's journal, for a person, and never
  a pilot.

### The daemons at a glance

Five of the six listen on loopback by default, and all but the camera daemon and the AlohaMini's
host compare a token with `hmac.compare_digest`. The AlohaMini's host is upstream's own, which binds
every address the robot has and has no token, so Roboglot's wrapper refuses to start it unless
`--bind 127.0.0.1` keeps it to the robot or `--allow-no-token` says that is on purpose.

| Daemon | Port | On a wider address |
|---|---|---|
| AlohaMini's host | 5555, 5556 | has no token, and refuses to start unless `--allow-no-token` says that is on purpose, when it warns instead. With no `--bind` that is every address |
| Open Duck Mini's bridge | 9871 | with no token, refuses to start unless `--allow-no-token` says that is on purpose |
| Open Duck Mini's camera | 9872 | has no token, and refuses to start unless `--allow-no-token` says that is on purpose, when it warns instead |
| ToddlerBot | 9873 | with no token, refuses to start unless it is given `--allow-no-token` |
| Jetson host | 9874 | with no token, refuses to start unless `--allow-no-token` says that is on purpose, when it warns instead |
| Policy server | 9875 | refuses any address but `127.0.0.1` and `::1`, the rest of 127/8 included, unless `--behind-tls` says a TLS proxy stands in front of it. Always requires a token |

* **A named token file that is missing, unreadable or empty** stops a daemon that takes one from
  starting, rather than run with authentication off. The Open Duck's bridge refuses any token file
  that is unreadable or empty.
* **The Open Duck's bridge, the ToddlerBot's and the Jetson daemon require a token only if one is
  configured.** Nothing of theirs is encrypted. The token crosses the network in the clear unless a
  tunnel carries it, and so does every command to the Open Duck's bridge and every frame of the
  Jetson's.

**Reach them all through an ssh tunnel** rather than exposing any of these ports:

* `ssh -L 9871:127.0.0.1:9871 -L 9872:127.0.0.1:9872 -L 9873:127.0.0.1:9873 -L 9874:127.0.0.1:9874`
* `-L 9875:127.0.0.1:9875` for a policy server on another machine
* `-L 5555:127.0.0.1:5555 -L 5556:127.0.0.1:5556` for an AlohaMini whose host has
  `--bind 127.0.0.1`
* `-L 9090:127.0.0.1:9090` for a rosbridge server.

**A web page in the operator's browser can reach a tunnel.** `127.0.0.1` is where the tunnel ends,
and a page can POST there.

* **The two line daemons** close a connection that opens with an HTTP request or an oversized line.
* **The two HTTP daemons under `bridge/`** refuse a request carrying `Origin`, which no client of
  theirs sends, and which a browser sends on every POST and on any fetch across origins whose
  answer a script means to read.
* **A page can still ask** an HTTP daemon with no token for a frame it cannot read. One on a name
  it rebinds to `127.0.0.1` is same-origin, so it sends no `Origin` on a GET and can read whatever
  that daemon answers to one.
* **A token closes that, and the camera daemon has none:** keep its tunnel to the machine you
  trust. Refusing an unfamiliar `Host` would close it too, and would also refuse a proxy somebody
  put there on purpose, so it is not done.

### The Jetson host daemon

`bridge/jetson/roboglot_jetson_hostd.py` ([docs/guides/jetson.md](docs/guides/jetson.md)) is an
HTTP server on a board that Roboglot reaches with `--host` from the laptop. It serves a live view
from a camera on the board, runs YOLO on any JPEG it is sent, and hands out the board's own files,
the output of `nvpmodel -q` and one line of `tegrastats`. **None of it has been run on a Jetson by
this project,** so treat the arrangement as reviewed rather than proven.

**What would be a security issue:**

* a way to move anything through the daemon
* a request served without the token when one is configured
* a client without the token making the daemon keep what it sent or a thread past the bounds below
* the token reaching a URL or any record on the laptop
* a password in a camera pipeline reaching a reply or a log.

**There is no control path in it.** It answers GET, and POST on `/detect` alone, and a test fails
if that changes. So the worst a peer the daemon lets in can do is watch the room and keep the board
busy. `POST /detect` is that second thing. It spends the board's GPU on whatever it is sent, for
anyone who can reach the port when there is no token, and on a robot's own board that is the GPU
and the memory its control loop shares.

**The token,** once one is configured, is required on every path, and read from the
`X-Roboglot-Token` header and never from the query string. A request without it is refused on its
headers alone.

**What any client can make the board hold is bounded:** 16 connections at once, 32 KB of headers,
10 seconds for a request to arrive whole, and two `POST /detect` bodies at a time.

**On the laptop** Roboglot never puts the token in a URL, a transcript, a run's command line or
`--json`, and scrubs it out of every reply before an error or `roboglot doctor` can repeat it. It
ignores `HTTP_PROXY` and follows no redirect, since either would carry the token header somewhere
other than the board.

**The LLM server that `--host` also reaches is your own install on the board and authenticates
nothing.** Keep Ollama's `OLLAMA_HOST` on `127.0.0.1:11434`, and reach it and the daemon from the
laptop with `ssh -L 9874:127.0.0.1:9874 -L 11434:127.0.0.1:11434`, the way you reach a robot's
bridge.

### The policy server

`roboglot policy serve` (`adapters/lerobot/src/roboglot_lerobot/policy/`,
[docs/guides/policies.md](docs/guides/policies.md)) is an HTTP server whose answers move an arm: it
serves the goals a learned policy chooses, and the arm's process sends them. A LeRobot checkpoint's
processors can name code to import. So the server is a process of its own, and no Roboglot command
loads a checkpoint in the arm's own process, the one that owns its serial bus.

**What would be a security issue:**

* a goal reaching the arm from anything but the server the arm was pointed at, or a policy the
  arm's connect did not check starting a segment
* a request served without the token, or the token reaching a URL or any record
* a number that is not finite getting through, or a server's words reaching a terminal with an
  escape in them
* a client without the token making the server keep what it sent or a thread past its bounds
* a checkpoint getting a repository's own code trusted, a model a checkpoint names loading at a
  revision nobody pinned, or a checkpoint getting code imported by a path it chose.

**The token is always required.**

* **With no `--token-file`** the server writes one to `~/.roboglot/policy.token`, readable by its
  owner alone where the OS allows. A `--token-env` variable that holds none refuses to start, as a
  missing file does.
* **It is read from the `X-Roboglot-Token` header only,** and a request without it is refused on
  its headers alone. Both ends refuse a token shorter than 16 characters or with whitespace inside
  it, without quoting it.
* **The one route answered without it is `GET /v1/health`,** for a platform's readiness probe. It
  says whether the server serves and nothing more, reads no body and touches no session.
* **A request that carries an `Authorization` header** is logged once, as a warning, and the
  header's value never.

**What the server takes from a client** is bounded as the Jetson host daemon bounds it, plus a cap
on a request's body. Every number in a message is checked to be finite on both sides, and what a
server says about itself in words is printable ASCII or refused. A reset from a second client is
refused while another client's session is in use, and so is a step for an ended session.

**The client, in the arm's process,** sends plain HTTP only to `127.0.0.1` and `::1`. So a policy
on another machine is reached through `ssh -L 9875:127.0.0.1:9875`, or over `https://` with the
certificate verified.

* **It follows no proxy and no redirect,** and keeps the token out of every error.
* **It holds every reply to a deadline** however slowly it arrives, then caps and validates it
  before a goal in it reaches the arm.
* **It reads `~/.roboglot/policy.token` for a loopback address alone,** since that is its own
  machine's server's token. A server elsewhere gets `--policy-token` or `ROBOGLOT_POLICY_TOKEN` or
  nothing.
* **The arm checks that what the server says it serves fits it,** at connect, before any torque,
  and again as every segment starts. So a server started again with another policy drives nothing.

**What the server will load.** It loads a LeRobot checkpoint (`policy/pipeline.py`) at a whole
commit or a tag, and refuses a branch, which names whatever was pushed last. With `HF_HUB_OFFLINE`
set it fetches nothing and cannot ask which names are tags. So it takes the commit its cache holds
for the name given, and refuses `main` all the same.

* **Before any weights are fetched** it fetches `config.json` and both processor JSONs, at the
  revision named. It refuses a step named by a `class` key, or by any registry name outside the
  ones the processors of that checkpoint's own policy type use.
* **It tells a step that could trust a repository's own code not to, and refuses a model the checkpoint
  names inside itself** unless `--pin REPO@REVISION` fixes its revision at a whole commit or a tag.
  It fetches that one with no `.py` and no pickle.
* **Every weight is loaded strictly,** so a checkpoint is never served as a random network.

<details>
<summary>What it refuses in a pinned repository, a SmolVLA, a GR00T and a step, and beside the `kernels` package</summary>

* **A pinned repository** is refused all the same if its directory in the Hub's cache holds
  anything but configs, tokenizer files and safetensors.
* **So is one that** maps a class to code (`auto_map`), names a repository or a flash attention as
  its attention (`attn_implementation`), names experts or carries a `quantization_config`. Each is
  a way to a kernel on the Hub that transformers would run once the `kernels` package is installed.
* **Nothing is loaded** where that package is installed at a version transformers takes.
* **A GR00T** that asks for flash attention is refused too. So is one whose VLM step names no
  backbone, whose default LeRobot loads trusting its repository's code.
* **A SmolVLA** that names no backbone is refused, since LeRobot would load a default of its own.
* **A step that keeps what it loads,** a tokenizer say, in a directory inside the checkpoint
  (`artifacts`) is refused. LeRobot 0.7.0 would load that in place of what the step names, from
  files Roboglot neither fetches nor checks.

</details>

**What it has loaded.** CI loads a tiny random ACT and a tiny random X-VLA with it. The only
trained checkpoints it has loaded are an ACT from the Hub and SmolVLA's base, both on a laptop's
CPU.

### The policy server on a Hugging Face Endpoint

`roboglot policy endpoint` (`adapters/lerobot/src/roboglot_lerobot/policy/endpoint.py`,
[docs/guides/policies.md](docs/guides/policies.md#on-a-hugging-face-endpoint)) rents a GPU that
bills by the hour and runs that same server on it. **Roboglot has never created one:** it has run
against the test suite's stand-ins alone.

**What would be a security issue:**

* the account's token reaching any other host than those below, an address the API has not
  confirmed, the endpoint, a record or the terminal
* the server's token reaching a URL, a run's record or the terminal
* an endpoint's address written into the record of a run that was given its `hf:NAME`
* an endpoint created, resumed or woken by `up` without a yes, or resumed, paused or deleted when
  Roboglot did not start it
* one created `public` or with more than one replica, or one that never scales to zero.

**It asks before it creates, resumes or wakes one,** and with no terminal and no `--yes` it refuses
before anything exists. The question says what its bill rests on: the address is what keeps an
endpoint to its owner. Any Hugging Face account that knows it can wake the endpoint from zero and
keep it billing, with no token of Roboglot's, until it is paused or deleted.

**So a run's records name the endpoint by its `hf:NAME` and never by its address:** the header, the transcript,
`summary.json`, `roboglot log` and the client's errors. The address stays in the run's memory, for
the requests it makes. A record written by 0.35.0 or earlier still carries it, and so does the
command of a run given the address itself in place of `hf:NAME`: a record like that shared is an
address shared.

**The lock is the server's own token.** The endpoint is `authenticated`, which Hugging Face's own
page says any Hugging Face account can reach. So Roboglot makes a token, sends it only as the
endpoint's secret `ROBOGLOT_POLICY_TOKEN` and keeps it in `~/.roboglot/endpoints.json`, readable by
its owner alone where the OS allows.

**The account's Hugging Face token goes to these, and to nothing else:**

* **huggingface.co and api.endpoints.huggingface.cloud,** to manage the account's endpoints.
* **The one endpoint address that machine's `up` recorded,** as the bearer. Its whole authority has
  to be an endpoint's, over https on port 443. The API, asked with that token, must first have said
  that the endpoint by that name on the recorded account, at that address, carries the tags `up`
  gave it: Roboglot's and one made from the record's token that no other endpoint carries.

It goes not into the endpoint, not to PyPI and not to the price list, which is asked with no token.
No variable moves where `roboglot policy endpoint` or a run sends it.

**Whatever record is read, the token goes to no address the API has not confirmed,** since a record
outlives an endpoint deleted on huggingface.co. `up`, `pause` and `delete` make the same read and
leave alone an endpoint it does not confirm. A record whose address is not an endpoint's is
refused, and every log line or refusal quoted has every token taken out.

**An organisation the account belongs to is trusted as the account is.** That read trusts Hugging
Face to answer for an account's endpoints only to that account and the members of its
organisations, which nothing it publishes says (the `NAMESPACE_READS` row of [the endpoint's
table](docs/adapters/lerobot/README.md#the-endpoints-upstream-hugging-face-inference-endpoints)).

**A run reads the record only from a registry the shell or `--registry-dir` names.** A
`ROBOGLOT_REGISTRY_DIR` that came from a project's `.env` is refused before anything is asked,
since that `.env` could set an account token of its own beside a record of its own and choose which
endpoint's policy drives the arm. `up`, `list`, `pause` and `delete` refuse it before any record is
read or written.

**A Hub token for a gated checkpoint,** named by `--hub-token-from`, goes only into the endpoint's
secrets and to huggingface.co, and is refused when it is the account's own.

**`roboglot policy serve` fetches its checkpoint through huggingface_hub,** which sends the
account's token, from wherever it finds one, to the address `HF_ENDPOINT` names, and answers a
pinned checkpoint from its cache without asking. A project's `.env` that names the address, or
turns on Hugging Face's staging Hub, is [refused](#what-a-projects-env-may-choose) before
anything is fetched, and one that names the cache is said on stderr, naming the file.

### The Open Duck Mini's bridge and camera

**The bridge** (`bridge/open_duck/roboglot_duck_bridge.py`) is a TCP listener that walks a 42 cm
biped. Anything that lets an unauthenticated peer move the robot, defeat the 300 ms deadman, exceed
the clamps, or reach past the seven floats the protocol exposes is a security issue. Going limp is
currently unreachable by construction, and it should stay that way: there is no method in the
protocol that touches torque.

**The camera daemon** (`bridge/open_duck/roboglot_duck_camd.py`) is an HTTP server that serves a
live view of wherever the robot is, with **no authentication at all**. Reach it through an ssh
tunnel. If you bind it wide, everyone on that network can watch your home.

### The ToddlerBot daemon

`bridge/toddlerbot/roboglot_toddlerbot_bridge.py` is a TCP listener that drives a 3.4 kg humanoid
which cannot get up if it falls. It is a larger surface than the Open Duck's because it owns the 50
Hz loop rather than feeding one.

**What would be a security issue:** anything that lets an unauthenticated peer move the robot,
defeat the 500 ms deadman, exceed the joint clamps or the per-tick rate limit, or reach past the
methods the protocol exposes.

* **Going limp is unreachable by construction and must stay that way,** as with the Open Duck. Here
  it matters more: torque off on this body means the robot falls over.
* **A token given with `--token` can be read by every account on the robot,** and it warns so. It
  also reads one from `--token-file`.

### A rosbridge server

**It is not Roboglot's code, and the one Roboglot drives through authenticates nobody.** Roboglot
sends it no credential, and `ws://` is plain text. So anything that reaches its port, 9090 by
default, can publish the same Twist to a base, send an industrial arm a trajectory goal with no
confirmation asked of anyone, or read the camera and the robot's description.

Keep the port to a tunnel, or behind `wss://` with authentication of your own in front of it, as
the [rosbridge](docs/adapters/rosbridge/README.md) and
[industrial arm](docs/adapters/rosarm/README.md) pages say.

## Supported versions

Only the latest released minor version receives fixes.

The artifacts Roboglot ships for a robot or a board carry their own versions and live on someone
else's computer, so they can drift from the Roboglot that talks to them. **A daemon you installed
months ago is a daemon that has not had your fixes.**

* **On an Open Duck Mini's Raspberry Pi:** `BRIDGE_VERSION` and `CAMD_VERSION`.
* **In the ToddlerBot daemon on its Jetson:** `VERSION`.
* **In the host daemon on a Jetson that `--host` names:** `HOSTD_VERSION`.
* **In the AlohaMini host wrapper:** the `roboglot_host_version` field, which it only stamps into
  every observation, and Roboglot does not read it yet.

The two robot daemons' handshakes carry a protocol version and refuse a mismatch rather than
guessing, and so does the host daemon's `/hello`.

`roboglot doctor --robot <adapter>:<backend> --address ...` connects and shows what the robot
reports about itself, though none of the robot side's version strings is in that table yet.
`roboglot doctor --host` does show the host daemon's, in its `daemon` row.
