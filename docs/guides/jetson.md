# Roboglot and an NVIDIA Jetson

A Jetson is a robot's computer with a GPU, small enough to ride on one. Every Roboglot command
but one stays on your laptop, and `--host` names the board. The board then lends the Roboglot
there an LLM, a camera, a detector and its own health. The one command that does not stay is
`roboglot onboard`, which a robot that carries a Jetson runs on it, to introduce itself to
robots it meets.

Nothing on this page has been run on a Jetson by this project. It is written from NVIDIA's own
documentation, and Roboglot's side of it was exercised against fakes on a laptop.
[Status](#status) says exactly what that does and does not prove, and what to send back if you
run it on yours.

**The shortest path,** for a board on JetPack 6.2 or later in the 6.x line:

1. Put [an LLM server](#the-llm-server) and [Roboglot's host daemon](#roboglots-host-daemon) on
   the board.
2. Open [an ssh tunnel](#from-the-laptop) from the laptop.
3. Run [doctor, then a task](#run-it-from-your-laptop), each with `--host 127.0.0.1`.

> [!NOTE]
> A Jetson is not a robot. It never appears in `roboglot list-adapters` and there is no
> `--robot jetson:...`. An adapter is a body with a manifest and intents. A Jetson is a
> computer: `--host` names it beside the body `--robot` names, and `roboglot onboard` calls it
> a board, the computer a robot carries.
> [ADR-0044](../adr/0044-a-jetson-is-a-host-not-a-body.md) decided the first half and
> [ADR-0046](../adr/0046-the-jetson-is-reached-not-run-on.md) the second.
> [ADR-0073](../adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md) put the
> one command that runs on the board there.

## Reached, not run on

`--host` makes an arrangement of two machines.

* **The laptop runs Roboglot:** the loop, the executor, the gates and the record.
* **The board runs what needs the board:** the LLM server on its GPU (Ollama, or `llama-server`
  or vLLM), Roboglot's host daemon, and, when the board is a robot's own computer, that robot's
  daemon.

Roboglot reaches the LLM server, which is your own install, through the local presets that
already exist ([guides/local-llms.md](local-llms.md)). It reaches the host daemon over plain
HTTP on port 9874. That is one small daemon Roboglot ships for the board,
[`bridge/jetson/`](../../bridge/jetson/README.md), the way it ships a camera daemon for the
Open Duck Mini's Pi. It serves the board's health, its camera's frames and detections computed
on its GPU.

### Naming the board

`--host HOST[:PORT]` names the board on `roboglot run`, `serve-mcp`, `doctor`, `robot add` and
`robot edit`, and `--host-token` goes with it. The port is the daemon's, 9874 unless you
changed it. `--robot` still names the body, so the flag is the same whatever the body is.

A robot keeps a board the way it keeps an address:

```bash
roboglot robot add duck open_duck:bridge --address tcp://127.0.0.1:9871 --host 127.0.0.1
```

```
✓ added duck: open_duck:bridge at tcp://127.0.0.1:9871, host 127.0.0.1
  roboglot run <task> --robot duck
```

`roboglot robot edit duck --clear host` forgets the board and its token together.

* **Without the flag,** a command uses the host a registered robot keeps, then `ROBOGLOT_HOST`.
* **The token** is found in the same order: `--host-token`, then the robot's, then
  `ROBOGLOT_HOST_TOKEN`. A robot's token is only used when that robot keeps a board.
* **A token with no board.** A `--host-token` typed where nothing names a board refuses a run
  or a server, as `robot add` refuses one without `--host`, and fails `doctor`'s host section.
  A `ROBOGLOT_HOST_TOKEN` with no board to go to is left unread.
* **A token the daemon refuses.** The refusal says how to change the one that was sent. For a
  token the robot keeps, that is `roboglot robot edit NAME --host-token`, because the robot's
  token outranks `ROBOGLOT_HOST_TOKEN` and setting the variable changes nothing.
* **A team is refused with `--host`,** and with a host stored with one of its members, because
  a host is one camera and one detector. `ROBOGLOT_HOST` does not stop a team. It is the board
  you usually use rather than a claim about these bodies, and for a team it moves only a local
  preset's LLM server.

A run asks the daemon's `/hello` before anything connects to the body, and refuses when it does
not answer:

```
✗ error: --host 127.0.0.1:1 did not answer: 127.0.0.1:1 did not answer /hello within 2s: is
         the board up, and is roboglot-jetson-hostd running on it?
  roboglot doctor --host 127.0.0.1:1 shows what the board says; drop --host to run without it
```

### Know these about the board first

**The CPU and the GPU share one pool of memory.** There is no separate VRAM figure to look up.
On an 8 GB Orin Nano the LLM weights, the KV cache, the operating system, your desktop if you
left one running, and the host daemon's detector all spend the same 8 GB. So the
[LLM size table](#which-llm-fits-which-board) matters more here than on a desktop with a
discrete card.

**`nvidia-smi` is not the tool.** It is the front end for NVML, and NVIDIA's CUDA for Tegra
application note puts NVML under unsupported features: it is supported on Thor and later only.
Use `tegrastats`, whose `GR3D_FREQ` field is the GPU, or `jtop` from `jetson-stats` for the
same numbers with a screen around them. The host daemon reads one `tegrastats` line for
`roboglot doctor --host`.

**Two of Roboglot's ten bodies can carry a Jetson.** There the host daemon, and perhaps an LLM
server, share a board with a robot's control loop ([below](#beside-a-robots-own-daemon)).

* **A ToddlerBot** has one on its back, and `bridge/toddlerbot/` is the daemon that runs there
  ([adapters/toddlerbot/README.md](../adapters/toddlerbot/README.md)).
* **One of MOSS's builds** puts a Jetson Orin Nano Super in the rover, where MOSS's own stack
  runs and Roboglot's bridge beside it ([adapters/moss/README.md](../adapters/moss/README.md)).

The Microduck's onboard computer is a Radxa Zero 3W on an alpha and Seeed's RK3566 board on a
beta, and the Open Duck Mini's is a Raspberry Pi Zero 2 W, and none of them is a Jetson. For
those, a Jetson is a second machine on the bench, lending its LLM and its detector to a robot
that has neither.

## Which JetPack

Be on JetPack 6.2 or later in the 6.x line. That is where the wheels, the containers and the
Ollama bundles all exist today.

| L4T | JetPack | Ubuntu | Python | Modules |
|---|---|---|---|---|
| `r39.2.1` | 7.2.1 | 24.04 | 3.12 | Thor and Orin |
| `r39.2.0` | 7.2 | 24.04 | 3.12 | Thor and Orin |
| `r38.4.0` | 7.1 | 24.04 | 3.12 | Thor |
| `r38.2.1` | 7.0 | 24.04 | 3.12 | Thor |
| `r38.2.0` | 7.0 | 24.04 | 3.12 | Thor |
| `r36.5.2` | 6.2.3 | 22.04 | 3.10 | Orin |
| `r36.5.0` | 6.2.2 | 22.04 | 3.10 | Orin |
| `r36.4.4` | 6.2.1 | 22.04 | 3.10 | Orin |
| `r36.4.3` | 6.2 | 22.04 | 3.10 | Orin |
| `r36.4.0` | 6.1 | 22.04 | 3.10 | Orin |
| `r36.3.0` | 6.0 | 22.04 | 3.10 | Orin |

* **JetPack 5** (L4T 35.x, Ubuntu 20.04, Python 3.8) is older than the Python the daemon is
  written for, so this page stops at 6.
* **JetPack 7** brought the Orin family onto Ubuntu 24.04 and Python 3.12, and its wheel
  ecosystem is younger. Treat it as forward looking and keep 6.2 as the one this page is
  written for.

<details>
<summary>Where the table comes from, and what keeps it true</summary>

The L4T column is off NVIDIA's JetPack archive and the Ubuntu column off each release's own
download page, both read on 2026-09-22. **NVIDIA publishes no Python version at all**: that
column is Ubuntu's own default `python3` for the release beside it. All of it is version
sensitive by nature, so check it against the board in front of you.

`roboglot doctor --host` names your board's JetPack out of this same table in
`roboglot/boards/l4t.py`, and `tests/test_docs.py` holds the two copies to each other so the
page and the command cannot drift apart. The releases are spelled in three parts here, which is
the form the parser normalises to, so JetPack 6.1 appears as `36.4.0` where NVIDIA's own table
writes `36.4`.

</details>

### What the board needs installed

For `--host`, Roboglot's own Python floor does not reach the board, because the Roboglot
package is not installed there. The board runs only the host daemon, one file under JetPack's
own `python3`. It is written for Python 3.10 with nothing but the standard library at import,
and each thing it serves asks for a little more:

- **Health** needs nothing installed. The daemon reads five files and runs `nvpmodel -q` and
  `tegrastats`, which JetPack ships.
- **The camera** needs OpenCV, and a CSI camera needs JetPack's own, which is built with
  GStreamer. A pip `opencv-python` is built without it, and pip installs one along with
  ultralytics.
- **Detections** need ultralytics, and a torch built for the board's GPU. With the torch pip
  installs by default they run on the CPU, and `/hello` says which.

`roboglot onboard` is the exception, because it is Roboglot itself. It needs Python 3.11 or
newer, so on JetPack 6 it runs on one uv fetches, with `--python 3.12`
([Robot Passport on the board](#robot-passport-on-the-board)).

## Find out what you have

Run these on the board:

```bash
cat /etc/nv_tegra_release        # R36 (release), REVISION: 4.3 is L4T r36.4.3
apt-cache show nvidia-jetpack    # the JetPack number itself, which that file never names
cat /proc/device-tree/model      # the board: NVIDIA Jetson Orin Nano Developer Kit
free -h                          # one pool, shared with the GPU
df -h /                          # LLMs are gigabytes each: this wants to be NVMe
sudo tegrastats                  # live: RAM, GR3D_FREQ (the GPU), temperatures, power rails
```

Once the host daemon is up, `roboglot doctor --host` answers most of it from the laptop in one
screen, and that screen is the output to paste into an issue.

## Set up the board

Two things go on the board: an LLM server, which is your own install, and Roboglot's host
daemon. Neither needs the other, so a board can run one without the other.

### The LLM server

Ollama is the shortest path, and its installer knows about Jetsons:

```bash
# Ollama, which reads /etc/nv_tegra_release and fetches the JetPack build for your L4T
curl -fsSL https://ollama.com/install.sh -o ollama-install.sh
less ollama-install.sh && sh ollama-install.sh

ollama pull qwen3:4b             # 8 GB board. On 16 GB or more, qwen3:8b
```

Read the installer before you run it, the same stance `bridge/open_duck/install.sh` takes about
itself, and for the same reason: this one writes a systemd unit and a user on a machine with a
robot attached to it.

**Leave it on loopback.** Ollama listens on `127.0.0.1:11434` unless it is told otherwise, and
it authenticates nothing. Reach it through [the ssh tunnel](#from-the-laptop), which is what
this page recommends.

**On a network you trust,** Ollama's own documentation has you set `OLLAMA_HOST` to
`0.0.0.0:11434` in its service's environment (`sudo systemctl edit ollama`, then restart it).
`--host jetson.local` then reaches it with no tunnel, and so does everybody else on that
network.

**What key goes to it.** Every turn a local preset asks carries no authorization but the local
key: `--api-key`, then `LOCAL_API_KEY`, then the word `not-needed`. It is never
`OPENAI_API_KEY`, so a hosted key on the laptop stays there. Without the tunnel the local key
crosses the network in the clear, so give the board a key of its own, if it wants one at all
([guides/local-llms.md](local-llms.md#knobs)).

**What else goes to it.** Nothing the `openai` package reads out of the environment for itself.
`OPENAI_CUSTOM_HEADERS`, `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` go to OpenAI's own API, or to
the address `OPENAI_BASE_URL` gives `--llm openai`. They never go to a board a local preset
reaches, even one it found through `OPENAI_BASE_URL`. `--llm openai` is not a local preset:
pointed at the board by `OPENAI_BASE_URL`, it sends the board everything the package sends by
itself, those three included ([SECURITY.md](../../SECURITY.md)).

### Roboglot's host daemon

The daemon is one file, `bridge/jetson/roboglot_jetson_hostd.py`, run by systemd under the
board's own `/usr/bin/python3`. It is not in Roboglot's wheel, so clone the repository on the
board or copy the file and its unit across. A board running an earlier release's daemon replaces
it as [guides/upgrading.md](upgrading.md#the-jetson-host-daemon) says.

[bridge/jetson/README.md](../../bridge/jetson/README.md#install) has the install written out,
with the reason for each step. It installs the file, writes a random token readable by the
service's group, and enables the unit. The unit starts the daemon on `127.0.0.1:9874` with the
CSI camera and that token.

* **A USB camera** is `--camera 0` in its place, and a board whose robot daemon owns the
  cameras is `--camera none` ([the camera notes](../../bridge/jetson/README.md#the-camera)).
* **Detections** need ultralytics installed for that same `python3`. A daemon without it serves
  everything else and says why in `/hello`.

> [!WARNING]
> Installing ultralytics also installs pip's `opencv-python`, which that `python3` then loads
> ahead of JetPack's, and the CSI camera stops opening until it is removed. [Detection on the
> GPU](../../bridge/jetson/README.md#detection-on-the-gpu) has the order to install in and the
> lines that remove it.

### From the laptop

Read the token once, then tunnel both ports:

```bash
export ROBOGLOT_HOST_TOKEN="$(ssh <board> cat /etc/roboglot/jetson-hostd.token)"
ssh -L 9874:127.0.0.1:9874 -L 11434:127.0.0.1:11434 <board>
```

The `export` put the token where `run`, `serve-mcp` and `doctor` look for it. While the tunnel
is up, `127.0.0.1` on the laptop is the board for both ports:

* **The daemon:** `--host 127.0.0.1` reaches it on its default 9874.
* **The LLM:** `--llm ollama --host 127.0.0.1` moves the preset's `http://localhost:11434/v1`
  to `http://127.0.0.1:11434/v1`, which the tunnel carries to the board's Ollama.

The port in `--host` is always the daemon's and a preset keeps its own, so there is no second
port to type.

**Binding the daemon wide instead** (`--bind 0.0.0.0`, with the token kept) lets
`--host jetson.local` reach it with no tunnel. That is for a network you trust. The daemon is
plain HTTP, so the token and every frame cross that network in the clear, and anybody who can
reach `POST /detect` can keep the board's GPU busy ([SECURITY.md](../../SECURITY.md)). With no
token it refuses to start there at all, unless `--allow-no-token` says that is on purpose.

#### Where the LLM server is

This has an order of its own, because a URL can name it as well as a host, and a host only ever
moves a preset. The local provider takes the first rung that is set, and probes none of them:

1. `--base-url`: a URL given for this run is used exactly as given.
2. `--host`, or the host a registered robot was stored with: the preset's address moved to that
   machine, port and path kept.
3. `ROBOGLOT_BASE_URL`, used exactly as given.
4. `OPENAI_BASE_URL`, used exactly as given.
5. `ROBOGLOT_HOST`: the preset's address moved to that machine.
6. The preset's own address, on localhost.

So `ROBOGLOT_HOST=127.0.0.1` in `.env` saves typing the flag, unless `ROBOGLOT_BASE_URL` or
`OPENAI_BASE_URL` is set as well. The preset then stays at that URL while the host daemon is
still reached on the board. `--host` outranks both, on purpose: a board typed for this run, or
registered with this robot, is a decision about this run. A `.env` line naming the board you
usually use must not beat one naming an LLM server's exact address
([guides/local-llms.md](local-llms.md) has the same ladder).

## Which LLM fits which board

Single user decode on these boards is bound by memory bandwidth, so the practical question is
what fits beside everything else rather than what is fastest.

| Board | Memory | A sensible default |
|---|---|---|
| Orin Nano 8 GB | 8 GB shared | `qwen3:4b`, 2.5 GB on disk |
| Orin NX 16 GB | 16 GB shared | `qwen3:8b`, 5.2 GB on disk |
| AGX Orin 32 GB or 64 GB | 32 GB or 64 GB shared | 8B comfortably, and room to go further |

* **The sizes** are downloads, as Ollama's own library page printed them on 2026-09-22, and not
  the runtime figure. Add the KV cache and the runner, and leave headroom for the operating
  system and for the host daemon's detector.
* **No speed is quoted here on purpose.** Nobody has timed Roboglot's loop on any Jetson, and a
  tokens-per-second number copied from a benchmark of a different prompt on a different
  quantisation would be a guess.
* **The LLM has to support tool calling,** because that is how Roboglot offers the robot's
  verbs. If yours does not, Roboglot falls back to asking for JSON in the text and retries
  once, which works and is worse ([guides/local-llms.md](local-llms.md)).
* **Qwen3 thinks by default,** which costs tokens on every turn. `--extra-body` turns that off
  ([how](local-llms.md)).

## Run it from your laptop

Start with doctor, which asks the board what it is before anything else does:

```bash
roboglot doctor --host 127.0.0.1
```

```
Jetson at 127.0.0.1:9874 (the board the daemon runs on) ───────────────────────────────────
✓ daemon      roboglot-jetson-hostd 0.1.0, protocol 1, on orin-nano
✓ camera      640x480 at 5 fps from csi, field of view 62.2 degrees
✓ detector    yolov8n.pt on cuda
✓ health      ok
· board       NVIDIA Jetson Orin Nano Developer Kit
· L4T         36.4.3 (JetPack 6.2)
· memory      7.3 GiB, 4.9 GiB available, shared with the GPU
⚠ swap        1.0 GiB, all zram: it compresses RAM rather than adding any (docs/guides/jetson.md)
· GPU device  /dev/nvgpu/igpu0
· power mode  15W (nvpmodel -q)
· GPU busy    0% (GR3D_FREQ in tegrastats)
· tegrastats  09-24-2026 10:15:32 RAM 2467/7471MB (lfb 2x4MB) SWAP 0/994MB (cached 0MB) CPU
              [2%@729,1%@729,0%@729,0%@729,1%@729,0%@729] EMC_FREQ 0%@2133 GR3D_FREQ
              0%@[305] NVDEC off NVJPG off NVJPG1 off VIC off OFA off APE 200 cpu@47.5C
              soc2@46.8C soc0@46.4C gpu@46.2C tj@47.5C soc1@46.6C VDD_IN 4462mW/4462mW
              VDD_CPU_GPU_CV 480mW/480mW VDD_SOC 1400mW/1400mW
```

That block came from a fake board, not a Jetson. Doctor printed it on Windows against
`tests/fake_jetson_hostd.py` listening on port 9874, a fake of the daemon's protocol. Its
answers describe an Orin Nano with a camera and a CUDA detector, and its board files and
`tegrastats` line are the ones in `tests/jetson_fixtures.py`.
[What `roboglot doctor` shows](#what-roboglot-doctor-shows) goes through it row by row.

### The mock, with the LLM on the board

This needs no robot, and it is the honest first test of the arrangement. If the run gets past
its first LLM call, the LLM on the board is answering the Roboglot on your laptop.

```bash
roboglot run hello-world --robot microduck:mock --llm ollama:qwen3:4b --host 127.0.0.1
```

> [!IMPORTANT]
> This run wants `roboglot[openai,microduck]`. The `openai` extra is the client every local
> preset speaks through, and `microduck` is a robot, because `uv pip install roboglot` installs
> the core and no body at all. `--llm ollama` means `http://localhost:11434/v1` on its own, and
> `--host` moves it to the board with its port kept, so there is no address to pass.

The header says what the run will use. That command printed this one against the same fake
board, with its memory row left out because that row names a path on the machine that printed
it:

```
┌─ 💬 hello-world ────────────────────────────────────────────────────────────────────────┐
│ provider  ollama (qwen3:4b)                                                             │
│ robot     microduck:mock                                                                │
│ detector  color_blob on this machine                                                    │
│ host      127.0.0.1:9874  daemon 0.1.0  camera as an extra view, detect, tegra          │
└─ Ctrl-C stops the robot. Ctrl-C twice quits at once. ───────────────────────────────────┘
```

No LLM server was listening there, so that run stopped at its first LLM call with
`ollama: APIConnectionError: Connection error.` The header still holds. The detector is the
colour one on the laptop, because the body is a mock. The board's camera joined as an extra
view named `host`, and the run directory keeps its frames beside the mock's, as
`frames/0000-host.png` and on.

### A real body

The Open Duck Mini makes a good first one, because it brings a camera and the board brings the
LLM and a detector. With the duck's own tunnel up, as its
[hardware checklist](../adapters/open_duck/hardware-checklist.md) describes, and the board's
beside it:

```bash
roboglot run open-duck-lookout --robot open_duck:bridge --address tcp://127.0.0.1:9871 \
  --host 127.0.0.1 --llm ollama:qwen3:4b
```

```
┌─ 💬 open-duck-lookout ──────────────────────────────────────────────────────────────────┐
│ provider  ollama (qwen3:4b)                                                             │
│ robot     open_duck:bridge                                                              │
│ detector  yolo@host  127.0.0.1:9874  yolov8n.pt on cuda                                 │
│ host      127.0.0.1:9874  daemon 0.1.0  camera as an extra view, detect, tegra          │
└─ Ctrl-C stops the robot. Ctrl-C twice quits at once. ───────────────────────────────────┘
```

That came from the same fake board with no duck at the address, so the run stopped at connect,
and the memory row is left out again.

* **The detector** is now the board's YOLO, chosen with no flag, because the body is real and
  the daemon said it can detect. It reads the duck's own frames, which stay the primary view
  because the bearings are calibrated for the duck's lens. The board's camera is an extra view.
* **The field of view.** Before the header, the run warned that none was given for a bridge
  camera, so the host detector uses 62 degrees and distances will be out by tens of percent.
  `--fov-deg` is how you say what the lens really is.

### Which detector a run uses

With `--host` and no `--detector`, a real body uses the board's detector, `yolo@host`, whenever
the daemon says it can detect. A mock, the `mock` backend every adapter has, never does by
itself, because YOLO does not see a painted ball and the colour detector is tuned for what a
mock draws.

* **`--detector color`** keeps the colour detector on the laptop.
* **`--detector host`** asks for the board's even on a mock, and is refused before anything
  connects when the daemon cannot detect.
* **`--detector yolo`** is YOLO on the laptop and needs `roboglot[yolo]`.

**Whichever it is, the run keeps it.** A board that stops answering mid-run gives each frame no
detections and a reason, never the colour detector in its place. The two do not label the same
things on a real camera, and a quiet switch would change what `go_to` steers at with nothing in
the record saying so.

### When the board cannot read a frame

A frame the board could not read is not taken for a target out of view.

* **`go_to` and `search_scan`** stop the body on the first one and fail with what the board
  said, as in `go_to: yolo@host failed, so the body stopped:` and then the board's reason. So
  the pilot hears that the detector failed rather than that the ball is gone.
* **`approach_and`** fails with `go_to` and never runs its second verb.
* **`observe`** reports nothing seen with the reason beside it, and the log gets a `note` when
  the detector starts failing and another when it answers again.
* **A board that answers slowly stops the body too.** While `go_to` waits for a frame it
  re-sends its last twist for 0.3 s and then sends a zero one. So a body with no deadman of its
  own, such as a rosbridge base, does not drive on in the meantime.

**In the record,** the run header and the log's `run_start` event both name the detector. Each
`observation` and `verb_end` record that sent the board a frame has a `detect` block: how many
frames went, how long the laptop waited for each, and the time the board says it
spent in the model ([concepts/architecture.md](../concepts/architecture.md#transcript-format)).

### What the laptop takes from the board

It is bounded, because the daemon is reached over plain HTTP and anything answering on its port
is read as the board.

* **A snapshot** whose header claims more than 33,177,600 pixels is refused before it is
  decoded, and the board camera's error names the size it claimed. That is an 8K UHD frame, the
  largest a robot's camera sends. Every `--camera-url` frame is held to the same bound.
  Decoding a frame at the bound raised the laptop's peak memory by 254 MiB, measured on Windows
  with Pillow 13.0.0.
* **A `/detect` reply** is read for its 300 most confident boxes at most, the most a YOLO
  prediction returns by default. The camera line then ends with a clause such as
  `3 less confident boxes left out`. A reply within the bound reads as it always did.

### The other commands

* **`roboglot serve-mcp`** takes `--host`, `--host-token` and `--detector` the same way, so a
  chat client drives the body with the board's camera and detector ([guides/mcp.md](mcp.md)).
* **A body described without a camera of its own,** such as a ToddlerBot on its bridge, gains a
  board's camera, and `observe` with it, before a run judges the task file.
* **`roboglot validate` and `roboglot list-verbs`** ask no board anything, so they judge that
  body without the board's camera, and say so when a board is named for the robot:

```
⚠ validate does not ask the host 127.0.0.1 from robot tb (robots.json), so the board's camera
  is not counted: a run adds it to tb (toddlerbot:bridge), with the verbs a camera unlocks,
  when the board has one; roboglot doctor --host 127.0.0.1 shows whether it does
```

If all you want from the board is its LLM, none of this is needed:
`--base-url http://jetson.local:11434/v1` asks nothing of the daemon.

## A decision LLM on the board

0.12.0 put an optional discrete stepper in front of the pilot, and several of the decision LLMs
it can name run on a machine of your own
([guides/decision-llms/README.md](decision-llms/README.md)). On a board where one pool of
memory serves everything, that is another tenant, so it belongs in the same budget as
[the table above](#which-llm-fits-which-board).

`--host` does not move a decision LLM. `--decision-url` does, and it already reaches a server
anywhere. A server there that checks a key is given it with `--decision-key` or
`ROBOGLOT_DECISION_KEY`, as its bearer token, and over plain `http://` that key crosses the
network as readable as the state beside it.

**`opendecision`** is the one that wants neither a GPU nor a key. It is an encoder of about
400M parameters rather than a generator, small beside the LLM doing the piloting. It does want
Python 3.13 or newer and torch, which a board's own image may not carry. On the board:

```bash
pip install OpenDecision     # not run here: wants Python 3.13 or newer
opendecision serve           # not run here: listens on 127.0.0.1:8000 unless --host says otherwise
```

Add `-L 8000:127.0.0.1:8000` to the tunnel and `--decision-llm opendecision` finds it where it
already looks, `http://127.0.0.1:8000`. Bound wide on a network you trust, it is
`--decision-llm opendecision --decision-url http://jetson.local:8000`.

**`laya`** runs inside Roboglot's own process, and that process is on the laptop, so it has
nothing to do with the board.

Neither has been run on a Jetson. The gap is wider than this page: nobody has run the stepper
against a real decision LLM on any machine, which [PLAN.md](../../PLAN.md) records as an open
item of its own.

## Prepare the board

None of this is required by the host daemon. All of it matters once an LLM is resident.

**Put the LLMs on NVMe.** A microSD card has neither the space nor the read speed, and an
LLM is loaded from disk every time the server restarts.

**Swap, on the NVMe, instead of zram.** JetPack enables zram by default, which compresses RAM
rather than adding any, so it cannot hold what memory could not. `roboglot doctor --host` warns
when the only swap the board has is zram.

```bash
sudo systemctl disable nvzramconfig
sudo fallocate -l 16G /ssd/16GB.swap
sudo chmod 600 /ssd/16GB.swap
sudo mkswap /ssd/16GB.swap && sudo swapon /ssd/16GB.swap
echo '/ssd/16GB.swap none swap sw 0 0' | sudo tee -a /etc/fstab
```

**Give it the power budget.** Pick a mode by the name `nvpmodel -q` prints, not by an id. Mode
ids are a property of the flash configuration rather than of the board, so a number copied out
of a blog post can quietly do the opposite of what you meant:

```bash
sudo nvpmodel -q                 # what the modes are on THIS board, and which one is active
sudo nvpmodel -m <id>            # persists across reboots
sudo jetson_clocks               # pins clocks to that mode's maximum; does NOT persist
```

* **`MAXN_SUPER` may not be there.** It exists only on an Orin Nano or NX flashed with the
  super configuration. An Orin Nano that was upgraded to JetPack 6.2 rather than reflashed has
  no such mode, and `nvpmodel -m 0` there selects 15 W rather than the maximum.
* **The highest mode is not automatically the best** for a server answering all day. It lifts
  the power cap and not the thermal limit, so a board with modest cooling can end up slower
  than one a step below it. Measure yours with `tegrastats` running beside a real workload.
* **`jetson_clocks` after a reboot.** NVIDIA's r36.4 developer guide documents `nvpmodel` but
  says nothing about whether `jetson_clocks` survives a reboot. The workaround its own forum
  recommends is a boot time unit, so assume it does not.

**Drop the desktop if the board is headless.** `sudo systemctl set-default multi-user.target`
gives the LLM back whatever the graphical session was holding, and
`graphical.target` puts it back.

## Beside a robot's own daemon

This is where the board does the most. A ToddlerBot carries a Jetson, Roboglot stays on the
laptop here too, and the board holds up to three processes:

* **The daemon that moves the robot,** `bridge/toddlerbot/`. It is Roboglot's own, owns the
  fifty hertz control loop that upstream has none for, and listens on port 9873.
* **An LLM server,** if you put one there.
* **The host daemon, started with `--camera none`,** because the ToddlerBot's daemon owns the
  robot's cameras and two processes cannot own one camera. Roboglot takes the frames from the
  robot's daemon, sends them back to the board's YOLO to be detected, and reads the board's
  health from the host daemon.

Every boundary stays where it was. The robot's daemon still owns the body, Roboglot still owns
the deciding and the gating, and the LLM still only ever picks one verb.

> [!CAUTION]
> An LLM server or a detector saturating the CPU and the memory bus is exactly the load that
> can starve a fifty hertz control loop, and on a humanoid a starved control loop is a fall.
> The robot daemon's deadman is what protects the robot there, and it is doing that job for
> real rather than as a formality. Nobody has measured this contention on any board. Put the
> robot on a stand the first time, watch `tegrastats` while an LLM answers, and consider
> pinning the LLM server off the cores the loop runs on.

That is why the host daemon's systemd unit runs it at `Nice=10`, under `MemoryMax=2G` and with
`OOMScoreAdjust=500`: it is the process the board should lose first. Losing it costs Roboglot a
camera, detections and the board's health. Losing the control loop mid-step costs the robot.

The ToddlerBot's daemon binds loopback too, so its port joins the tunnel, and doctor shows the
board and the body in one screen:

```bash
ssh -L 9873:127.0.0.1:9873 -L 9874:127.0.0.1:9874 -L 11434:127.0.0.1:11434 <board>
roboglot doctor --robot toddlerbot:bridge --address tcp://127.0.0.1:9873 --host 127.0.0.1
```

Against a fake board started without a camera, the host section of that doctor printed these
two rows, and the body's section an error, since no ToddlerBot was there:

```
· camera      none: started with --camera none
✓ detector    yolov8n.pt on cuda
```

## Robot Passport on the board

`roboglot onboard` is the one part of Roboglot that runs on a Jetson, and it runs there because
a robot's identity belongs to its body. It is for a robot that carries the board, a humanoid or
a robot on four legs. A board on the bench beside a robot is what `--host` is for, and
everything else on this page still runs on the laptop.

It keeps the robot's [Robot Passport](../passport/README.md), listens over Bluetooth LE for
robots that come close, checks their passports, and lets the robot's brain talk to them over
the LAN or a Bluetooth link. It drives the robot from there when the robot's file names an
adapter ([ADR-0073](../adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md)).

> [!WARNING]
> `roboglot onboard` has run on the `sim` board, a laptop standing in for a robot's computer, and
> its Bluetooth half against fakes. Recognising a real board, uv's Python on JetPack, BlueZ
> advertising and accepting a link at once, address privacy and the unit across a reboot are
> untested on a Jetson.

A board running an earlier release's onboard service replaces it as
[guides/upgrading.md](upgrading.md#a-robot-with-a-passport) says. Three commands, on the board:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install "roboglot[onboard]"
roboglot onboard
```

What the board needs for them:

- **An Orin on JetPack 6 or 7.2, L4T 36 or 39, or a Thor on JetPack 7, L4T 38 or 39.**
  `roboglot onboard` reads the board from its device tree and `/etc/nv_tegra_release`, and
  refuses a Xavier and JetPack 5 with the reason.
- **Python 3.11 or newer.** JetPack 6 ships 3.10, so there the second command is
  `uv tool install --python 3.12 "roboglot[onboard]"`, and uv fetches a Python of its own for the
  tool. JetPack's own `python3` is left to the host daemon.
- **A Bluetooth adapter BlueZ can drive,** advertising and accepting a link at once.
  `roboglot onboard preflight` says what the adapter, `bluetoothd` and your permissions allow
  before the wizard installs the service.
- **systemd.** The wizard installs `roboglot-onboard.service`, a system unit that runs the
  service as your user in the `bluetooth` group, at `Nice=10`, under `MemoryMax=1G` and with
  `OOMScoreAdjust=300`. It prints the sudo lines before it runs them, and refuses to run as
  root.

**On any other computer** it refuses and names `--board sim`, which stands in for a robot's
computer on a laptop and says so in the passport it signs. On Linux it also names
`--board generic`, which is any other robot's computer by what it calls itself.

### What the wizard does

It asks what only the owner knows, writes `robot.yaml` and `robot.env` under
`~/.roboglot/onboard/`, makes the robot's key and the owner's, sealed with a passphrase, and
signs the passport. [passport/quickstart.md](../passport/quickstart.md) has the steps, and
[passport/roboglot.md](../passport/roboglot.md) the file, the service and every command.

It also offers to switch on BlueZ's address privacy, `Privacy = device` in
`/etc/bluetooth/main.conf` with the old file kept as a backup, which is meant to keep the
radio's own address from following the robot. Switching it on restarts bluetoothd, which drops
every Bluetooth connection the robot has for a moment, a remote or an e-stop among them, so the
wizard asks first.

### What it costs the board

On a robot whose board already holds a control daemon, the service is one process more beside
the three [above](#beside-a-robots-own-daemon). It is a Bluetooth scanner, during a meeting or
a goal a pilot's requests, and when the robot's file names an adapter, the run that drives the
body. Nobody has measured what that costs a robot's control loop, and the unit's limits are a
precaution, not a measurement.

## What `roboglot doctor` shows

With a host named, by `--host`, by the robot `--robot` names or by `ROBOGLOT_HOST`, doctor
grows a section above the usual ones. The block under
[Run it from your laptop](#run-it-from-your-laptop) is that section against the fake board.

* **Its title** is what the daemon said: `Jetson at HOST` when the daemon or the board's own
  files say the board is a Tegra, and `host at HOST` otherwise. So a daemon on a laptop for a
  test is not called a Jetson.
* **The first four rows are the daemon:** its version and protocol, the camera with its size,
  rate, source and field of view, the detector with the device it really runs on, and
  `/healthz`.
* **The rest is the board,** sent by the daemon as raw file text and command output and parsed
  by doctor on the laptop. It is the board's name, the L4T release and the JetPack it belongs
  to, memory shared with the GPU, swap, the GPU device node, the power mode from `nvpmodel -q`,
  and the GPU's load from one `tegrastats` line, with the line itself below it.

**Warnings are not fatal.** Nothing the board reports can change the exit code:

* The board's only swap is zram, as in that block.
* A board has no swap at all, so an LLM which does not fit in memory cannot load.
* A detector is on `cpu`, so the board's torch sees no CUDA.

A missing camera or detector is only a note, because `--camera none` and `--no-detect` are
choices.

**What does fail the report** is a daemon that does not answer, the way a bad `--address` does:

```
host at 127.0.0.1:1 ───────────────────────────────────────────────────────────────────────
✗ error: 127.0.0.1:1 did not answer /hello within 2s: is the board up, and is roboglot-jetson-hostd running on it?
  tried GET http://127.0.0.1:1/hello
```

**The servers table,** below the usual sections, probes the four presets at the host rather
than on the laptop, and asks an Ollama that answers where it put each loaded LLM
(`GET /api/ps`). This is that part beside the same fake board, with a stub standing in for
Ollama on 11434 that reported one LLM and none of it in GPU memory:

```
LLM servers, the presets on 127.0.0.1 (GET /v1/models, 1.5 s timeout) ─────────────────────
┌──────────┬───────────────────────────────────┬─────────────┐
│ preset   │ base url                          │ status      │
├──────────┼───────────────────────────────────┼─────────────┤
│ local    │ set ROBOGLOT_BASE_URL or --base-url │           │
│ ollama   │ http://127.0.0.1:11434/v1         │ up qwen3:4b │
│ vllm     │ http://127.0.0.1:8000/v1          │ not running │
│ llamacpp │ http://127.0.0.1:8080/v1          │ not running │
│ lmstudio │ http://127.0.0.1:1234/v1          │ not running │
└──────────┴───────────────────────────────────┴─────────────┘
  where ollama put its LLMs (GET /api/ps)
⚠ qwen3:4b  on the CPU: the generic arm64 build of Ollama has no Tegra CUDA, and the
            official installer picks the JetPack build (docs/guides/jetson.md)
```

An LLM all on the GPU reads `all on the GPU` with its size, and a split one says what share
of it is there.

**`--json`** carries all of it under a `host` key: the daemon's `hello` and `healthz`, the
presets probed at the host under `servers`, and the board in a nested `jetson` block. The
top-level `jetson` key of 0.13 is gone. With no host named anywhere there is no board section
at all, because doctor never reads the files of the machine it runs on.

## Pitfalls

**Ollama answers off the CPU.** `ollama ps` names the processor for a loaded LLM, and
`roboglot doctor --host` asks Ollama the same question and warns when an LLM sits on a Tegra's
CPU. The generic arm64 build has no Tegra CUDA in it. The JetPack build does, and the official
installer picks it by reading `/etc/nv_tegra_release`. If you installed from a tarball by hand,
that is the thing to redo.

**`no kernel image is available for execution on the device`** means a CUDA binary built for a
different GPU architecture. Orin is `sm_87`. Whatever produced that binary needs rebuilding or
replacing with the Jetson artifact.

**llama.cpp fails to allocate with memory apparently free.** It is the unified pool.
`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` in the server's environment lets an oversized KV cache
spill instead of failing. Build with CUDA on and the architecture set to Orin's. Then point
Roboglot at it with `--llm llamacpp` and the same `--host`, which asks port 8080 on the board,
and add `-L 8080:127.0.0.1:8080` to the tunnel.

**vLLM is not the easy option here.** It is worth it on a big board serving several clients at
once, and on an 8 GB Orin Nano a source build is more likely to exhaust memory than to finish.
For one pilot driving one robot, Ollama or llama.cpp is the right default.

**Rootless Docker and the integrated GPU do not get along.** If the LLM server is in a
container, run that container under the ordinary root daemon until you have proved otherwise on
your own board.

## Status

**Nothing on this page has been run on a Jetson by this project.** What has been done:

- **The host daemon** has run in-process in Roboglot's test suite, against a board built from
  files, a fake ultralytics and torch (with CUDA and without), a stubbed OpenCV capture and a
  Python one-liner standing in for `tegrastats`. Its source is parsed with Python 3.10's
  grammar and checked for names 3.10 lacks, and it has never run under 3.10 itself.
- **The client, doctor's host section, the host detector and the host camera** have run against
  the fake daemon in `tests/fake_jetson_hostd.py`. A contract test runs the real daemon against
  the real client and doctor, which is what would catch the two sides of the protocol drifting
  apart.
- **Every block of Roboglot output on this page** was printed on Windows. Where a board
  answered, it was that fake daemon, and the Ollama in the servers table was a stub.
- **`roboglot onboard`** has run on the `sim` board alone: the wizard, the service and two
  simulated robots meeting on one laptop, over a simulated air, with the radio's code against
  fakes. Its BlueZ half has never met bluetoothd.
- **The JetPack table and the LLM download sizes** were read from NVIDIA's and Ollama's own
  pages on 2026-09-22. Everything version sensitive here goes stale on somebody else's release
  schedule, so check it against the board rather than trusting the date.

What that leaves unproven is everything about the board:

* the CSI pipeline, a USB camera and CUDA detection,
* how long a frame takes to go from the laptop to the board's YOLO and back inside `go_to`'s
  loop,
* Ollama on the Orin GPU, and `nvpmodel`,
* what doctor reads off a real board's files and a real `tegrastats` line,
* whether an LLM server or a detector can share a robot's Jetson without its control loop
  suffering,
* for `roboglot onboard`, all of it: what the warning [above](#robot-passport-on-the-board)
  lists, and the signal strength at which two robots meet.

If you run it, please open a Discussion or an issue with:

- `roboglot doctor --host <board> --json` from the laptop, which carries the whole `host` block
- what the daemon's `/hello` says, fetched through the tunnel with
  `curl -s -H "X-Roboglot-Token: $ROBOGLOT_HOST_TOKEN" http://127.0.0.1:9874/hello`
- what its `/board` says, fetched the same way from `http://127.0.0.1:9874/board`: the
  board's own files, `nvpmodel -q` and a `tegrastats` line as raw text, most of which
  doctor's `--json` carries only as the values it parsed out of them
- one `tegrastats` line captured on the board while the LLM was answering
- `runs/<timestamp>-<name>/terminal.txt` and `transcript.jsonl` from a real run, whose
  `detect` blocks are the round trip inside `go_to`'s loop, split into the board's share
  and the rest
- which board, which JetPack, and which camera
- for `roboglot onboard`, `roboglot onboard status --json`, `journalctl -u roboglot-onboard` from a
  meeting, the signal strength another robot was heard at 1, 3 and 10 m, and a `tegrastats` line
  captured while the two talked

A transcript is the most useful thing of all.
