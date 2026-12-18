# Policies: a learned policy as the arm's executor

A learned policy can move the SO-101 arm, one short segment at a time. The pilot plans a subtask
and calls `manipulate` or `pick`, and the policy executes it. This page is for somebody who has
an arm and a checkpoint, or wants one. It says how to serve a policy beside the arm or on a
rented GPU, which ones Roboglot serves and under what licences, and where the data they learn
from comes from.

> [!WARNING]
> **Nothing on this page has driven the arm.** The test suite runs every segment against a fake
> arm. Keep a hand on the arm's power switch the first time a policy drives it, and send back
> what happened
> ([adapters/lerobot/first-run.md](../adapters/lerobot/first-run.md#14-what-to-report)).
>
> * **A trained ACT from the Hub has answered.** It is `natsuki0000/act-so101-bluecap` at commit
>   `82f75fe40a311026b4f7cacdea7bf14cadc44ccd`. `roboglot policy serve` served it on a laptop's
>   CPU to Roboglot's own client, on 2026-09-28 under `roboglot serve-mcp`, and on 2026-09-29
>   under OpenAI's `gpt-6-sol` in a `roboglot run --goal`.
> * **SmolVLA** loaded on the same laptop and never answered a step in time on its CPU
>   ([below](#smolvla-and-act)).
> * **pi05, pi0, GR00T N1.7 and a trained X-VLA** have not run.
> * **FLUX 3 Action** is not served at all.

In a segment:

* **The policy** reads the arm and its cameras many times a second, and answers with a goal for
  every motor. It runs in a server of its own, `roboglot policy serve`, which you start and a
  run reaches with `--policy-url`.
* **Roboglot** paces those goals on the arm's clock, and holds each one to the arm's rules
  before it is sent.

What the verbs do and what refuses them is on [the arm's
page](../adapters/lerobot/README.md#manipulate-and-the-loop-a-policy-runs-in). Why it is shaped
this way is [ADR-0048](../adr/0048-policies-are-the-arms-executor.md).

## Two processes, two terminals

A checkpoint is code ([below](#a-checkpoint-is-code)), so no Roboglot command loads one in the
process that owns the arm's serial bus. So there are two:

| | The arm's process | The policy server |
|---|---|---|
| Command | `roboglot run`, `roboglot drive` or `roboglot serve-mcp`, with `--policy-url` | `roboglot policy serve --policy OWNER/NAME@REVISION` |
| Install | `roboglot[lerobot]` | `roboglot[lerobot-vla]`: LeRobot, torch and transformers |
| Python | 3.12 or 3.13 | 3.12 or 3.13 |
| Owns | the serial bus, the pacing, the step cap, every guard and every stop | the checkpoint, its processors and the inference |
| Reaches the other | an HTTP client with no torch in it | nothing: it answers on port 9875 |

1. **Before anything connects,** the arm's process asks the server what it serves.
2. **Before any motor is energised,** it checks that the policy fits this arm.
3. **As each segment runs,** it asks for a chunk of goals, and never sends a goal it has not
   checked.

A server that stops answering starves the segment, which ends with the arm held.

## On the laptop alone

Everything runs on one machine, the laptop the arm is plugged into, with the policy on its CPU.
Only the arm reaches a server: `lerobot:mock` runs a scripted policy of its own and refuses
`--policy-url`.

### 1. Install the server's extra

It needs Python 3.12 or 3.13, and the arm's own environment can hold it too:

```bash
uv pip install "roboglot[lerobot-vla]"
```

**Where the download goes.** A checkpoint, and any model it names inside itself, is fetched into
the Hugging Face Hub's cache, `~/.cache/huggingface/hub` unless you say otherwise.

* **To keep it on another disk,** set `HF_HUB_CACHE`, which moves that cache and nothing else.
* **Not `HF_HOME`.** LeRobot looks for an arm's calibration under `$HF_HOME/lerobot/calibration`
  unless `HF_LEROBOT_CALIBRATION` or `HF_LEROBOT_HOME` says otherwise. So an `HF_HOME` set where
  the arm's process runs moves where its calibration is looked for as well ([the calibration
  id](../adapters/lerobot/README.md#the-name-you-give-the-arm-is-its-calibration-id)).

### 2. Check the checkpoint, and bench it twice

Do both before you serve it. `roboglot policy check --policy` serves the checkpoint for the
length of the check. `--bench` times one warm step, then streams synthetic observations through
the real client at the policy's rate, paced and queued as a segment is:

```bash
roboglot policy check --policy OWNER/NAME@REVISION --bench
```

It prints:

* the features the policy wants, its rate and where that came from, and its chunks
* the percentiles of the state it learned from
* every repository it loaded, at the revision it loaded it at
* the rate it achieved, the ticks it had nothing to send, the ones it skipped, and the round
  trip
* the `--latency-s` to serve it with, read at the 95th percentile of every step it timed, from
  the request going out to its chunk back

#### The first bench

This one is of an ACT trained on an SO-101 and published on the Hub, on this project's laptop,
an Intel Core i5-10210U with no GPU, on 2026-10-25. Its training config names its dataset at no
revision, so it takes `--fps`. The rows about the policy itself are cut:

```
$ roboglot policy check --policy natsuki0000/act-so101-bluecap@82f75fe40a311026b4f7cacdea7bf14cadc44ccd --fps 30 --bench
achieved    28.3 Hz of 30: 283 of the 300 ticks in 10.0 s sent an action
starved     0 ticks with nothing to send
skipped     17 ticks: the policy declares no --latency-s, so a chunk asked for with nothing left to
            play, its first among them, was waited for in the tick that asked for it, as a segment
            waits for one, and the ticks that passed meanwhile sent nothing: the arm would have
            held still through them
round trip  median 453.4 ms, p99 515.8 ms, max 515.8 ms over 6 requests
inference   median 428.9 ms on the server
latency     515.8 ms or less for 95% of the 7 steps timed, from the request to its chunk back:
            serve with --latency-s 0.52, so the arm asks for each chunk in time, and bench again
            with it
```

The last line's advice is in Roboglot's words of today. The bench printed an older wording of
it.

* **A skipped tick** sends nothing while the arm holds still. A first bench is served with no
  `--latency-s`, and a segment waits for such a policy's first chunk in the tick that asked for
  it, as it waits for any chunk asked for with nothing left to play. Every tick that passes
  meanwhile is skipped. Here those are the 17 ticks the first chunk took to come back.
* **A starved tick** is one with a chunk on its way and nothing left to play. Skipped ticks are
  not counted as starved.
* **Every later chunk here** was asked for with half the last one still queued, and landed while
  the arm played that half.

#### The second bench

**Bench it again**, served with the latency the first bench suggests and with the `--fps` it
needed:

```bash
roboglot policy check --policy natsuki0000/act-so101-bluecap@82f75fe40a311026b4f7cacdea7bf14cadc44ccd --fps 30 --bench --latency-s 0.52
```

A good second bench:

* skips no tick
* starves only while its first chunk is on its way, which a segment gives five seconds for
* achieves close to the policy's rate
* says the `--latency-s` it was served with covers what it timed

A step's time moves from bench to bench on a laptop's CPU, and a bench over a few seconds times
only a few steps. So the one here suggested more: its second bench timed a step at 930.4 ms and
said to serve with 0.94. Served with that, and given `--seconds 30` for more steps to read the
percentile from, it looked like this:

```
$ roboglot policy check --policy natsuki0000/act-so101-bluecap@82f75fe40a311026b4f7cacdea7bf14cadc44ccd --fps 30 --latency-s 0.94 --bench --seconds 30
achieved    29.4 Hz of 30: 883 of the 900 ticks in 30.0 s sent an action
starved     17 ticks with nothing to send, waiting for a chunk to come back, every one before the
            first came back, which a segment gives time for
round trip  median 418.8 ms, p99 1052.2 ms, max 1052.2 ms over 22 requests
inference   median 403.6 ms on the server
latency     676.3 ms or less for 95% of the 23 steps timed, from the request to its chunk back: the
            --latency-s 0.94 it is served with covers that
```

**A CPU that cannot keep up** shows here, before an arm is involved, as starved ticks after the
first chunk, on either bench.

* **Threads.** Torch gets one thread fewer than it would take, which leaves a core for the arm's
  process. `--threads` says otherwise.
* **Too slow to drive an arm.** A policy is given no `--latency-s` at all when its steps take
  longer than a segment waits for its first chunk, or longer than half its chunk's actions,
  rounded down, take to play, because `serve` would refuse any that covered them. The bench says
  it answers too slowly to drive an arm from that machine, and to serve it on a GPU.

#### What the check may ask you for

Before it loads anything, the server reads the checkpoint's own files and refuses what it has
not been told. Here is `lerobot/smolvla_base` at a commit, checked in LeRobot 0.6.1's
environment.

**A revision for each model it names.** This one names a backbone inside itself, which would
load at whatever revision the Hub has that day:

```
✗ error: lerobot/smolvla_base@d9f33c94a60fb382c90dea2164c96845bd955e28 names
         HuggingFaceTB/SmolVLM2-500M-Video-Instruct as its vlm_model_name, which would load at
         whatever revision the Hub has that day: pass --pin
         HuggingFaceTB/SmolVLM2-500M-Video-Instruct@REVISION, a commit or a tag you have read, and
         the server fetches it at that revision and at no other
```

**The rate,** which no LeRobot checkpoint carries. It asks for that next, given `--pin
HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467`:

```
✗ error: lerobot/smolvla_base@d9f33c94a60fb382c90dea2164c96845bd955e28 has no train_config.json to
         say what data it learned from, and no checkpoint carries a rate: give --fps, the fps of
         the dataset it learned from
```

A checkpoint you fine-tuned with LeRobot's own training has a `train_config.json` naming the
dataset it learned from. The server reads that dataset's fps itself when the revision it names
is a whole commit or a tag. Anything else, a branch or no revision at all, gets the same
refusal, and `--fps` is the rate you recorded the dataset at.

`smolvla_base` is a base to fine-tune from, not a policy for your task
([SmolVLA and ACT](#smolvla-and-act)).

### 3. Serve it in a second terminal

Give it the `--latency-s` the last bench said covers it, and the `--fps` its checks were given.
Without that `--fps`, `serve` refuses as the check did:

```bash
roboglot policy serve --policy natsuki0000/act-so101-bluecap@82f75fe40a311026b4f7cacdea7bf14cadc44ccd --fps 30 --latency-s 0.94
```

It serves until Ctrl+C, and prints where it serves, `http://127.0.0.1:9875`, the token file it
wrote or read, and the rate and where that came from.

* **The token.** The first time, it writes one to `~/.roboglot/policy.token`, readable by you
  alone where the OS allows. Every client on the same machine reads it from there.
* **`--latency-s`** decides how early a segment asks for the next chunk: once what is left of
  the last is down to half of it or to twice the ticks that latency comes to, whichever is more.

### 4. Point a run at it

In the first terminal. **The run folds the arm to its rest pose once it has connected,** after a
count of 3 seconds for your hands where the arm is away from its pose, and again at its end. So
start with the arm lying in its fold and your hands out of its way, one of them on its power
switch the first time:

```bash
roboglot run task.glot --robot arm-01 --policy-url http://127.0.0.1:9875 --llm openai
```

Write `127.0.0.1` and not `localhost`: the client refuses `localhost`, whose lookup costs about
two seconds a call on some machines.

#### If the server is not there

You get one sentence, before anything connects. On Linux and macOS a closed port refuses at
once:

```
✗ error: nothing is listening at http://127.0.0.1:9875: start roboglot policy serve, or point
         --policy-url at the port it printed
  roboglot policy check --policy-url http://127.0.0.1:9875 asks it what it serves
```

Windows retries a refused connection for about two seconds, a little longer than the client
waits for one. So there the same missing server reads as one that did not answer:

```
✗ error: http://127.0.0.1:9875 did not take a connection within 2 s: is roboglot policy serve running
         there, and the tunnel up?
  roboglot policy check --policy-url http://127.0.0.1:9875 asks it what it serves
```

#### Every joint starts inside its travel

A joint that reads further outside its calibrated travel than the slack a reading is forgiven
refuses the segment before the policy is asked for anything. The refusal names the joint, and
ends `Move shoulder_lift inside its travel first`. A joint out there is left out of every goal a
policy sends, so the policy could never move it.

* **The lab's arm rests that way.** On 2026-09-23 its rest pose had `shoulder_lift` folded about
  20 degrees past the floor of its calibrated travel
  ([ADR-0045](../adr/0045-a-rest-pose-the-calibration-cannot-reach.md)), so a `manipulate` from
  that fold is refused.
* **A pilot that can call `move_joints`,** an LLM under `--controller llm` or an MCP client, can
  move the joint inside first. The joint rises to the edge of its travel at the servo's own
  speed, and only the power switch stops that, so keep a hand on it.
* **`--controller vla`** only ever calls `manipulate`, so it cannot move the joint in. Its run
  ends in failure, in the verb's own words.
* **The lasting fix** is to calibrate the arm again folded, so the fold lies inside its travel.
  That is the bench item in [PLAN.md](../../PLAN.md) that reads the calibrated value at each of
  the arm's stops.

#### What lets a run use the policy, and who is asked

* **A task file** allows `manipulate`. A `glot: 3` file can also list the subtasks the policy
  may be told, how long each segment runs and how long they run in all
  ([reference/glot-spec.md](../reference/glot-spec.md#policy-v3)).
* **A `--goal` run** given `--policy-url` allows `manipulate` too, and asks you before each
  segment when it runs at a terminal. `--yes`, or a pipe or file on stdin, answers in your
  place, and nobody is asked.
* **`--controller vla`** involves no LLM at all. A scripted pilot hands the policy each listed
  instruction in turn, and then asks you whether the arm did it ([the arm's
  page](../adapters/lerobot/README.md#a-scripted-pilot-that-a-person-judges---controller-vla)).
* **A goal in `roboglot drive`** given `--policy-url` does as a `--goal` run does, asking you at
  its keyboard. Under `--controller vla` each line you type is its one
  instruction ([guides/drive.md](drive.md#a-vla-pilot-a-line-at-a-time)).

#### Wait for every chunk, if you want to compare

A run asks for each chunk while the arm still plays the last. Given `--no-async-chunks` beside
`--policy-url`, it plays each chunk out instead, holds the arm still while the next is on its
way, and plays that from its first action, as LeRobot's own loop plays chunks. That is slower by
a round trip a chunk, and is there to compare against or to fall back on. The run's record says
which it was (`async_chunks`), and `roboglot policy check --bench --no-async-chunks` paces a
bench the same way.

#### What only the arm can tell you

`check --bench` measures the server and the wire. How fast the policy loop runs on the real bus,
while the same laptop's CPU is inferring, is in the `policy` block of `summary.json` after a run
on the arm: its ticks, the late ones, the ones with nothing to send, the ticks a second and the
round trip.

## On a rented GPU

Pi0.5, Pi0, X-VLA, GR00T N1.7 and SmolVLA want a GPU. The server runs there, bound to that
machine's own loopback, and the laptop reaches it through an ssh tunnel. The arm's process stays
on the laptop, with the arm.

**1. On the GPU machine**, a Linux box with an NVIDIA GPU and Python 3.12 or 3.13:

```bash
uv pip install "roboglot[lerobot-vla]"
roboglot policy serve --policy OWNER/NAME@REVISION --jpeg-quality 90
```

* **`--fps`.** A checkpoint that took it on the laptop takes it here too.
* **`--jpeg-quality`.** A tunnel looks like loopback to both ends, so without this the server
  takes raw frames, which cost far more bytes over a network than JPEG does.
* **The address.** The server refuses to bind any but `127.0.0.1` or `::1` unless `--behind-tls`
  says a TLS proxy stands in front of it. Then the laptop gives the proxy's `https://` address,
  and the client checks its certificate.
* **The port** is 9875 unless `--port` says otherwise, the one after the Jetson daemon's 9874.
  [SECURITY.md](../../SECURITY.md) lists it with the rest.

**2. On the laptop**, the tunnel, in a terminal of its own:

```bash
ssh -L 9875:127.0.0.1:9875 you@gpu-host
```

**3. The token.** The server wrote its token on the GPU machine, and the laptop's client looks
in its own `~/.roboglot/policy.token`, which is not that one. Hand it the server's through the
one variable there is for it:

```bash
export ROBOGLOT_POLICY_TOKEN="$(ssh you@gpu-host cat .roboglot/policy.token)"
```

`--policy-token` does the same on one command. A server you give as `https://` on another
machine gets its token one of those two ways or the run is refused: the client reads the
laptop's own file for `127.0.0.1` and `::1` alone. Either way the token goes in a header and
never in a URL, and a run's record keeps `***` in its place.

**4. Check the server through the tunnel**, which measures the round trip a segment will see.
Then run as on the laptop, with the arm lying in its fold when you start and a hand on its power
switch:

```bash
roboglot policy check --policy-url http://127.0.0.1:9875 --bench
roboglot run task.glot --robot arm-01 --policy-url http://127.0.0.1:9875 --llm openai
```

A tunnel that drops mid-segment ends the segment with the arm held, and `manipulate` fails,
saying why.

Hugging Face rents a GPU by the hour as well, with no machine of yours to set up and no tunnel,
and Roboglot starts the server on it for you ([below](#on-a-hugging-face-endpoint)).

## On a Hugging Face Endpoint

> [!WARNING]
> **Roboglot has never created a Hugging Face Endpoint: everything here ran against the test
> suite's stand-ins on 127.0.0.1 with a scripted policy behind them.** The stand-ins answer as
> Hugging Face's own pages say the API and its proxy do. What those pages leave out is in [the
> endpoint's
> table](../adapters/lerobot/README.md#the-endpoints-upstream-hugging-face-inference-endpoints),
> each row UNVERIFIED until a first real endpoint settles it. No bench through one has been
> timed.

One command, `roboglot policy endpoint up`, rents a GPU from Hugging Face by the hour instead of
a machine of your own. It is an
[Inference Endpoint](https://huggingface.co/docs/inference-endpoints), it runs the same
`roboglot policy serve` behind Hugging Face's TLS, and it bills your account by the minute. An
endpoint an earlier release started is deleted with that release, as
[guides/upgrading.md](upgrading.md#before-you-upgrade) says: this one leaves it as it is.

* **The arm's process** stays on the laptop and reaches it with `--policy-url hf:NAME`. The arm
  checks it before any torque, as it checks any server.
* **What it installs.** Each time the endpoint starts, its container installs this release of
  Roboglot from PyPI with `uvx`, so a build from a checkout cannot start one. Nothing uploaded
  after an hour past the release is installed, so a start a month later resolves the same torch
  as the first.

### What it needs

* **A Hugging Face account with a way to pay,** since an Inference Endpoint bills it.
* **A token of that account** that may create, pause and delete its endpoints, which the API's
  own document marks as writes. Make it on huggingface.co, fine-grained where you can, since
  what the token may do goes wherever it does.
* **`roboglot[lerobot]` on the laptop** and nothing more. The container installs the server's
  extra itself.

Roboglot finds the token where huggingface_hub does: in `HF_TOKEN`, then
`HUGGING_FACE_HUB_TOKEN`, then the file `hf auth login` writes. No variable moves where
`roboglot policy endpoint` sends it.

`roboglot policy serve` fetches its checkpoint through huggingface_hub, which sends the token
wherever `HF_ENDPOINT` points, and answers a pinned checkpoint from its cache (`HF_HUB_CACHE`,
`HUGGINGFACE_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`) without asking. An `HF_ENDPOINT` that came
from a project's `.env`, or a `HUGGINGFACE_CO_STAGING` it turns on, which sends every request to
Hugging Face's staging Hub, is refused before anything is fetched, by `policy serve` and `policy
check` alike, naming the file: export it in your shell to use another Hub. Each of the cache's
names that came from one is said on stderr, and the serve goes on.

### What it costs

An endpoint bills by the minute while it is initializing or running, and nothing while it is
paused or scaled to zero. `up` reads Hugging Face's price list, `GET /v2/provider`, with no
token before it asks you. This is what the list said of AWS on 2026-10-25:

| GPU | `--instance` | Memory | Where (`--region`) | An hour |
|---|---|---|---|---|
| NVIDIA T4 | `nvidia-t4` | 16 GB | `us-east-1`, `eu-west-1` | $0.50 |
| NVIDIA L4, the default | `nvidia-l4` | 24 GB | `us-east-1` | $0.80 |
| NVIDIA A10G | `nvidia-a10g` | 24 GB | `us-east-1`, `eu-west-1` | $1.00 |

In Europe there was no L4 that day, so give `--region eu-west-1 --instance nvidia-a10g`.

### Start it

Give `up` the flags the checkpoint needs, as `roboglot policy serve` would take them. It asks
before anything bills:

```bash
roboglot policy endpoint up arm-smolvla --policy lerobot/smolvla_base@d9f33c94a60fb382c90dea2164c96845bd955e28 --pin HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467 --fps 30
```

First it checks what it can:

* that this Roboglot is a release on PyPI
* that the instance is a GPU Hugging Face offers in that region, its price that day, and that
  the account has quota left for one
* that the checkpoint and every `--pin` exist at their revisions, each a whole commit or a tag,
  since the endpoint fetches them again each time it wakes, and are not gated or private
* that the checkpoint's `config.json` is one the server serves
* every flag, as `roboglot policy serve` checks it

A scripted policy is refused, since it needs no GPU.

Then it asks, and with no terminal to ask at it needs `--yes`. Here it is against the test
suite's stand-ins, run with `python tests/fake_hugging_face.py`, with the `y` a person types:

```
$ roboglot policy endpoint up arm-smolvla --policy lerobot/smolvla_base@d9f33c94a60fb382c90dea2164c96845bd955e28 --pin HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467 --fps 30
This starts a Hugging Face Inference Endpoint on rok's account: arm-smolvla, serving lerobot/smolvla_base@d9f33c94a60fb382c90dea2164c96845bd955e28 on nvidia-l4 x1 in aws us-east-1. It bills $0.80 an hour while it runs (Hugging Face's price, read just now), scales to zero after 15 minutes with no request, and bills nothing then or while paused. Its address is what keeps it to you: any Hugging Face account that knows the address can wake it and keep it billing. A run's records name it hf:arm-smolvla, never the address. Start it? [y/N]: y
created  arm-smolvla on rok's account, nvidia-l4 x1 in aws us-east-1, $0.80 an hour while it runs
state    pending at 0 s
state    initializing at 1 s
state    running at 2 s
url      http://127.0.0.1:51814
token    kept in ~/.roboglot/endpoints.json, for hf:arm-smolvla
serving  scripted:sweep (roboglot-policy 1, Roboglot 0.28.0), gpu yes
  Run with --policy-url hf:arm-smolvla. roboglot policy endpoint pause arm-smolvla stops the bill.
```

Three of those rows would read otherwise on a real endpoint:

* **`url`** is `https://<id>.endpoints.huggingface.cloud`.
* **Its states** take minutes rather than seconds, since the container installs torch and the
  checkpoint is fetched as it starts.
* **`serving`** names the checkpoint, where the stand-in container serves `scripted:sweep` in
  its place.

While it starts:

* **The wait.** `up` waits 30 minutes unless `--wait-minutes` says otherwise, and returns at
  once with `--no-wait`.
* **A failure stops the bill.** `up` pauses an endpoint that fails, that does not serve in time,
  whose server says it has no GPU, or that meets any other error while `up` waits. Then it
  quotes the last lines of its log, every token taken out of them. If the pause itself fails, it
  says that the endpoint may still bill, and how to pause it.
* **Ctrl-C does not.** Once `up` has asked Hugging Face to create, resume or wake an endpoint,
  Ctrl-C leaves it as it is, and names the command that stops its bill.

### Check it and run on it

As on any server, with the arm lying in its fold when you start and a hand on its power switch,
but with no tunnel and no token to hand over:

```bash
roboglot policy check --policy-url hf:arm-smolvla --bench
roboglot run task.glot --robot arm-01 --policy-url hf:arm-smolvla --llm openai
```

* **Where your token goes.** Each command reads the endpoint from Hugging Face's API first, one
  request with your token. It sends that token to the endpoint only when the API says the
  endpoint by that name carries the tags `up` gave it, at the address `up` recorded. A record
  left behind by an endpoint deleted on huggingface.co is refused unless the API confirms it,
  and your token goes nowhere else.
* **A project's `.env` cannot choose which endpoint drives your arm.** The record is read only
  from a registry your shell or `--registry-dir` names. A `ROBOGLOT_REGISTRY_DIR` that came from
  a `.env` is refused, saying so.

### Pause it when you are done

That stops the bill until `up` resumes it, asking again first:

```bash
roboglot policy endpoint pause arm-smolvla
```

A run that reaches a paused endpoint, or one still starting, is told so before the arm connects.
Against the stand-ins:

```
✗ error: hf:arm-smolvla is not serving (HTTP 503 from Hugging Face, not from Roboglot's server): it
         is starting, paused or scaled to zero. roboglot policy endpoint up arm-smolvla wakes it
         and waits until it answers
```

* **If you forget.** An endpoint that has no request for `--idle-minutes`, 15 unless told and
  from 15 to 720, scales to zero and bills nothing. Roboglot starts no endpoint that never
  scales to zero.
* **Waking one.** The next request wakes it, which takes minutes, so start it with `up` before a
  run rather than waking it with one. `up` asks before it wakes one, as before it resumes a
  paused one.
* **`roboglot policy endpoint list`** says what this machine started and how each is now, and
  `delete` removes one from Hugging Face and forgets it here.
* **Only an endpoint with your tag is touched.** `up`, `pause` and `delete` each read the
  endpoint first, and leave alone one by that name that does not carry the tag `up` gave yours.
  One made on huggingface.co after yours was deleted there would not, nor one made by another
  machine's `up`. `delete NAME --forget` forgets such a record and asks Hugging Face nothing.

### Keep its address to yourself

The address is what keeps an endpoint to its owner: Hugging Face lets in any account that knows
it. The server's own token keeps every account from the policy. But a request with no such token
still wakes the endpoint from zero, or keeps it from getting there, and it bills on.

`up` prints the address, and so does `roboglot policy endpoint list --json`. A run on an endpoint
names it by its `hf:NAME` and never by its address: the run's header, its transcript, the
`policy` block of its `summary.json` and `roboglot log` say `hf:arm-smolvla`.

Two kinds of record still carry the address: one written by Roboglot 0.35.0 or earlier, and one of a run given the
address itself in place of `hf:NAME`, whose command keeps what was typed. Before you share one of
those, take the address out or delete the endpoint. A paused one bills nothing until `up`
resumes it, at the address it had.

### Where each token goes

The endpoint is `authenticated`, which Hugging Face's configuration page says any Hugging Face
account can reach. So the lock on a policy whose answers move an arm is the server's own token,
which no account holds:

| Token | Where it comes from | Where it goes | Where it never goes |
|---|---|---|---|
| Your Hugging Face token | `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or `hf auth login`'s file | huggingface.co and api.endpoints.huggingface.cloud, to manage the endpoint, and as the bearer to the one endpoint address `up` recorded, once the API has said it still is that endpoint's | the endpoint's secrets, PyPI, the price list, any other address |
| The server's token | made by `up`, 64 hex digits | the endpoint's secrets as `ROBOGLOT_POLICY_TOKEN`, and `~/.roboglot/endpoints.json` | a URL, a run's record, the terminal |
| A Hub token for a gated checkpoint | the variable `--hub-token-from` names | the endpoint's secrets as `HF_TOKEN`, and huggingface.co, to read the checkpoint's config | refused when it is your account's own token |

### Gated and private checkpoints

The endpoint fetches its checkpoint with a token of its own or none. So `up` refuses a
checkpoint or a `--pin` that is gated or private, pi05's PaliGemma tokenizer among them, unless
`--hub-token-from VAR` names a variable holding a read token granted it. Make that a
fine-grained read token for those repositories alone, since it goes into the endpoint. Your
account's own token is refused there.

Why Roboglot starts a server for you here, where
[ADR-0048](../adr/0048-policies-are-the-arms-executor.md) has you start it, is
[ADR-0061](../adr/0061-a-hugging-face-endpoint-is-a-rented-gpu-roboglot-starts.md). What a first
real endpoint would settle, an ACT on a T4 for a few cents, is an open item in
[PLAN.md](../../PLAN.md).

## A program of your own

A Python program you write for a task can drive the arm too, as a policy: the server serves it,
and a run hands it a `manipulate` segment, as it would a checkpoint. It needs `roboglot[caap]`,
and runs in a sandboxed child of the server's process, never in the arm's
([SECURITY.md](../../SECURITY.md#programs-for-the-arm)). That sandbox starts programs on Windows
alone for now, and the server refuses at its start on Linux and macOS, in the sandbox's words.

> [!NOTE]
> No program has run on an arm through Roboglot yet, and no cell has been measured on one. On
> Windows the suite runs a program from its check to the server's line on how it ended, over a
> fake arm, through the real server, client and loop.

In the second terminal:

```bash
roboglot policy serve --policy program:programs --robot arm-01
```

* **`program:PATH`** is one `.py` file, or a folder of them, 8 at most. A program's name is its
  file's, `pick_up` for `pick_up.py`: a letter or `_` first, then letters, digits and `_`.
* **`--robot`** names the registered arm it is served for, whose cell the server reads
  ([guides/caap](caap/README.md#an-arms-cell)), with `--registry-dir` where the arm is in
  another registry. Only `program:` takes either. The server cannot see which arm connects, so
  point only that arm's runs at it.
* **On loopback alone.** The programs, the cell and their passes are on this laptop, beside the
  arm, so `program:` refuses `--behind-tls` and any `--bind` but 127.0.0.1 and ::1.
* **A check first.** Each program must have passed `roboglot caap check` on that cell, from the
  arm's rest pose as the registry records it, by the roboglot-caap installed, over the
  roboglot-lerobot and LeRobot installed
  ([guides/caap](caap/README.md#checking-a-program-before-the-arm)). The check plays each program
  from the cell's home, and from the rest pose too where the registry records one, since a run
  starts it there. The refusal names every file without a pass, the rest pose and the code a pass
  is held to, and the command that gives one.
* **Nothing changed since the start.** The server reads the cell, the rest pose and
  roboglot-caap's source again at every segment, and refuses the segment once any has changed
  since its start: after you measure the cell again, record another rest pose or update
  roboglot-caap, check the programs again and start the server again.
* **The arm's code, at the start alone.** The server reads roboglot-lerobot and LeRobot's version
  once, at its start, and the arm's run loads its own as it starts, from its own install, which
  the server cannot see. Run both from one install, and after you update either, check the
  programs again and start the server and the arm's run again. A program checked where LeRobot is
  not installed passes for no server where it is.
* **Read once, named by hash.** Each file is read at the start and served from memory, so an edit
  after it is not what runs. The start prints the cell's file and sha256, the rest pose, the
  roboglot-caap, roboglot-lerobot and LeRobot every pass is held to, and a line for each program
  with its sha256, the cell it passed on and the segment its pass was checked against.

In the first terminal, a task file whose `policy.instructions` name the programs
([reference/glot-spec.md](../reference/glot-spec.md#policy-v3)) runs them a segment each:

```bash
roboglot run pick_up.glot --robot arm-01 --controller vla --policy-url http://127.0.0.1:9875 --no-async-chunks
```

* **The instruction names the program.** `manipulate(instruction=pick_up)` runs `pick_up.py`. An
  instruction that names none is refused before the arm moves, with the names there are.
* **`--no-async-chunks` is needed.** A program plays one chunk out before it asks for the next,
  and ends with a reason naming the flag when it is asked sooner.
* **A segment lasts the task file's `policy.segment_s`**, 10 s unless it says, 60 at most. A
  program runs with the arm's time of the segment its pass was checked against, and a shorter
  segment ends it. That time counts from the program's first request, three ticks (0.3 s) into
  the segment, and the check's segment from its own start, so on a longer segment a program may
  run up to 0.3 s past the end its check held it to.
* **Only the server says whether it finished.** `manipulate` is ok on its time either way, so as
  each program's episode ends the server prints a line: finished, or how it was ended.
* **A program starts where its segment finds the arm,** and a run folds the arm to its rest pose
  first, where the check played it from too. A program that needs the arm at home goes there
  first.
* **The world is the cell's, as in the check.** With no camera, `look()` finds the cell's
  detection spot when the arm is at its look pose, `cube_in_bowl()` answers from the grip
  history, and whether the jaws hold something is the arm's own rule on the gripper.
* **A run turned away because another client's session is live:** stop the server with Ctrl-C
  and start it again, or wait up to 105 s. A run that was killed leaves its session in use for
  a program's longest chunk and the first chunk's grace after the server last answered it.

What the server loaded, which the run's record keeps, is a line for each program: its file and
the first 16 hex digits of its sha256, and the arm whose cell it passed on with the first 16 of
the cell's. The line has no room for the segment, the rest pose or the code every pass is held
to, which the start prints. A server started again on edited files, or on a cell measured again,
starts no segment until the arm connects again.

`roboglot policy check --policy program:...` refuses, since its zeros and noise measure nothing
of a program, and so does `roboglot policy endpoint up`, since the programs, the cell and the
passes are on your machine.

## The policies

Roboglot's server serves six LeRobot policy types: ACT, SmolVLA, pi05, pi0, X-VLA and GR00T
N1.7. `roboglot policy list` prints them and the ones refused, on a machine with no LeRobot.

* **Each type** is allowed the processor steps read for it at LeRobot 0.7.0 and no other type's.
  An X-VLA is served in its `auto` action mode alone ([below](#x-vla)), and a GR00T only when
  its every action group is joints ([below](#gr00t-n17)).
* **Any other type** is refused before a byte of its weights is fetched, and pi0-FAST in a
  sentence of its own ([below](#pi0-and-why-not-pi0-fast)). MolmoAct2 is not served yet
  ([below](#molmoact2)).
* **Not run yet.** Roboglot has not loaded, benched or served a Pi0, a trained X-VLA or a GR00T
  N1.7, on this project's laptop or on a GPU.

### SmolVLA and ACT

**ACT is the laptop's policy.** It learns from your own demonstrations and nothing else, so it
knows your arm, your cameras and your task and no other. It answers in chunks. An ACT trained
with temporal ensembling is asked every tick instead, and the server refuses one without a GPU,
because it has to answer inside a tick.

The ACT [benched above](#the-first-bench) answered Roboglot's own client in about two thirds of
a second a step on 2026-09-28, on the same laptop, and in about half a second on 2026-10-25.
That proves the plumbing, and nothing about whether it would do its task on an arm.

**SmolVLA wants a GPU,** so serve it on a rented one ([above](#on-a-rented-gpu)). It is a small
vision-language-action model, about 450M parameters by its authors' count.
`lerobot/smolvla_base` is the base you fine-tune on your own episodes.

* **It is told the subtask in words,** which is what `manipulate` passes it.
* **It needs `--pin`,** [as above](#what-the-check-may-ask-you-for), since its backbone is a
  model it names inside itself.
* **An image it learned from** that no camera gives is padded, which the run's record says.

Also on 2026-09-28, on that laptop's CPU, `lerobot/smolvla_base` at commit
`d9f33c94a60fb382c90dea2164c96845bd955e28`, its backbone pinned, took 169 to 188 s for each
chunk, timed in a script outside the server. 474 of its 500 parameter tensors are bfloat16,
which that CPU has no native arithmetic for. Cast to float32 in the same script it still took
about 18 s a chunk, past the 10 s the client waits for a step, so it never returned a chunk
through the client.

Those are one run's numbers on one machine, kept as a record, and nothing in Roboglot is set
from them.

### Pi0.5

`pi05` is a GPU policy, and its licence is unclear: see [the table](#licences).

* **The token it needs.** Its tokenizer, `google/paligemma-3b-pt-224`, is gated. Accept its
  licence on the Hub, then run `hf auth login` on the machine that serves it, with a Hugging
  Face token that has been granted it.
* **What is fetched.** The server's extra brings LeRobot's `[pi]` with it. The server fetches
  the tokenizer's files alone, 21.9 MB, and none of PaliGemma's 11.69 GB of weights, both read
  off the Hub on 2026-10-25.
* **Relative actions.** A pi05 that learned them is served a whole chunk at a time, made
  absolute against the state it was predicted from. LeRobot 0.7.0's own loop does that now,
  where 0.6.1's made each action absolute against its own tick's state (`VLA_PIPELINE` in [the
  policies' table](../adapters/lerobot/README.md#the-policies-upstream-lerobot-071)).

### Pi0, and why not Pi0-FAST

`pi0` is Physical Intelligence's flow-matching VLA from before pi05, in LeRobot's port. To the
server it is a pi05 with one step changed: its processors end the task with a newline for
PaliGemma's tokenizer, where pi05's write the arm's state into the prompt.

* **It needs what pi05 does:** the same Hugging Face token granted `google/paligemma-3b-pt-224`,
  the same `--pin` for it, and the same GPU.
* **Its chunks** are 50 actions, all of them played, by LeRobot's defaults.
* **Relative actions** are made absolute a whole chunk at a time, as a pi05's are.
* **A camera it is not given** is padded.
* **Its weights.** Its own loader hands back a random network when they do not load, as pi05's
  does, so the server loads them itself, strictly (`PI0_FROM_PRETRAINED` in [the policies'
  table](../adapters/lerobot/README.md#the-policies-upstream-lerobot-071)).

**Pi0 has not run anywhere.** Its checks were written against two SO-101 fine-tunes on the Hub
on 2026-10-25:

* `Harrysunshine/so101-pi0-real-9task` at commit `e2bfbfaec63723db4ede582e07ff27e2cf1eb436`
* `haydendoo/so101_pickup_pi0_medium_new_v1` at `d03778fefc1a0605b94233770b11d19671090aaa`

Each names six motors in the bus's order, a top and a wrist camera, chunks of 50 and PaliGemma's
tokenizer. Each names the dataset it learned from at no revision, so each takes `--fps`. Each
one's `model.safetensors` was 8.89 GB that day, and the tokenizer files the server fetches
beside it 21.9 MB.

**Pi0-FAST is refused.** `pi0_fast` turns its answer into actions with the FAST tokenizer. Its
policy loads that tokenizer where no override reaches, trusting its code, hard-wired until
LeRobot 0.7.1 and with the policy config's consent since (`PI0_FAST_REMOTE_CODE`), so serving
one would run the Python its tokenizer's repository brings with it, or fail without that
consent. The server refuses the type on its `config.json`, before anything else of the
checkpoint is fetched.

Here is an SO-101 fine-tune on the Hub, checked in LeRobot 0.6.1's environment on 2026-10-25,
with its 2,120-byte `config.json` the one file fetched, and the refusal in the words Roboglot
prints now:

```
✗ error: kominetti/pi0fast-so101-pickup-place-v2@2d74f0b0cb9cc7b2cc96330293c4b6c4daa7d349 is a
         'pi0_fast' policy, which turns its answer into actions with the FAST tokenizer's own
         Python code from the Hub, and Roboglot runs no code a repository brings with it: serve a
         pi0 or pi05 instead (upstream_api.PI0_FAST_REMOTE_CODE)
```

What would change that is LeRobot loading the FAST tokenizer without its repository's code,
which [PLAN.md](../../PLAN.md) carries.

### X-VLA

`xvla` is X-VLA, Jinliang Zheng and his co-authors' soft-prompted VLA, in LeRobot's port.

* **What to pin.** Its Florence-2 is built from its own `config.json` and never fetched, so the
  one model it names is BART's tokenizer, `facebook/bart-large`, which is not gated. Pin it with
  `--pin facebook/bart-large@REVISION`. The server fetches its tokenizer files, 2.7 MB on
  2026-10-25, since BART publishes no safetensors at all.
* **Its answer has to be joints.** `action_mode` in its config sets what the answer means, and
  Roboglot serves `auto` alone: the dataset's own action, which for an SO-101's data is the
  arm's own joint positions.
* **Its domain step** hands the model the domain its data came from, which has to be one of the
  model's own.
* **Its chunks** are 32 actions by LeRobot's default and 30 in the SO-101 fine-tunes.
* **A camera it is not given** is padded, and its own loader is strict.

Refused before a pin or a weight (`XVLA_ACTION_MODES` and `XVLA_LIBERO_ROTATION` in [the
policies' table](../adapters/lerobot/README.md#the-policies-upstream-lerobot-071)):

* `ee6d`, the default mode, and `agibot_ee6d`, which are an end effector's pose
* `joint`, `franka_joint7` and `so101_bimanual`, which are other robots' joints
* LIBERO's post-processor step, `xvla_rotation_6d_to_axis_angle`, which turns an end-effector
  rotation into axis-angle and the gripper into -1 or 1

**No trained X-VLA has run anywhere.**

* **CI's `policy` job** serves a tiny random one, offline, through the real server and client: a
  Florence-2 a layer or two deep, built from its config, and a tokenizer of a few words pinned
  at a commit in a Hub cache of its own. That proves the plumbing, and nothing about what a
  trained one does.
* **Its checks** were written against `mertkirgil/xvla-so101-renkli-kalem` at commit
  `7498e90c61112a03ba7640199a8a363e6c34f276`, in `auto` mode with six motors and a front camera.
  Its `model.safetensors` was 1.76 GB on 2026-10-25.

Two kinds of SO-101 X-VLA on the Hub do not reach an arm:

* Several keep the eight-number state of `lerobot/xvla-base`, which they were fine-tuned from,
  `fabono/xvla_so101_black_quad` at `78a2bb71d3dd95287652a392b45c9e496ce4ef7a` among them. The
  server serves one of those, and the arm's connect refuses it, since its state is not as long
  as an SO-101 has motors.
* Others name their tokenizer by a path on the machine that trained them, which the server
  refuses, since it loads nothing by a path a checkpoint wrote.

Here is the base itself, in `ee6d`, checked in LeRobot 0.6.1's environment on 2026-10-25, which
fetched its `config.json` and its two processor files and none of its 3.52 GB of weights:

```
✗ error: lerobot/xvla-base@cdb7964e4fe842935d671bfab5a5ebe00a96648c is an X-VLA whose action_mode
         is 'ee6d', which is not this arm's joints, and Roboglot serves an X-VLA in 'auto' mode
         (upstream_api.XVLA_ACTION_MODES)
```

### GR00T N1.7

`groot` is NVIDIA's GR00T N1.7, in LeRobot's port, built on the Cosmos-Reason2-2B backbone.

**What to pin.** A checkpoint names two models inside itself, and both are pinned with `--pin`:

* **The base it was fine-tuned from,** `nvidia/GR00T-N1.7-3B`, its `base_model_path`. The policy
  is built from it, so the server fetches it with its weights.
* **The backbone's tokenizer and processors,** `nvidia/Cosmos-Reason2-2B`, fetched as its
  tokenizer files alone. Cosmos is gated: accept NVIDIA's licence on the Hub, and serve with a
  token that has been granted it.

**What the server checks before it builds one:**

* A config that names no base is refused, since LeRobot would fill in its own at no revision.
* The base's own `config.json` is read before any weight. LeRobot builds the backbone from a
  config it carries only while the base names Cosmos-Reason2-2B as its backbone, and fetches any
  other at no revision, which LeRobot 0.7.0 loads trusting its repository's code.
* The rest of the base is fetched at the commit that read found, so a tag that moves in between
  cannot hand the build a `config.json` nobody read.
* A checkpoint whose own `config.json` says `use_flash_attention: true` is refused: serve a copy
  that says false. With true, LeRobot builds the backbone with flash attention whenever
  flash_attn imports, which transformers swaps for a kernel from the Hub when flash_attn cannot
  run.
* LeRobot loads Cosmos's tokenizer with `trust_remote_code=True`, hard-wired, and the pin leaves
  it nothing of the repository's own to trust: no `.py` is fetched, and a directory whose
  configs map a class to code is refused (`GROOT_BASE_MODEL` and `GROOT_VLM_PROCESSOR` in [the
  policies' table](../adapters/lerobot/README.md#the-policies-upstream-lerobot-071)).

**Joints, and nothing else.** A GR00T decodes its answer group by group, each unnormalised by
its own statistics. The SO-101 fine-tunes on the Hub come in two kinds, and both are served:

* **Relative.** One learned its arm joints relative to the state, with the gripper absolute, and
  decodes by statistics its processors keep grouped. Its chunk is made absolute a whole chunk at
  a time, against the state it was predicted from, which is how LeRobot itself decodes one.
* **Absolute.** The other learned absolute actions and decodes by its dataset's statistics.

Refused are:

* a group decoded as an end effector's pose (EEF)
* LIBERO's gripper, which the decode turns into -1 or 1
* a decode with no statistics, whose actions would reach the arm still normalised to -1..1
* any GR00T N1.5 checkpoint, which LeRobot 0.7.0 does not serve

**Its chunks** are 40 actions by LeRobot's default, and 16, 32 or 40 in the SO-101 fine-tunes
read on the Hub on 2026-10-25.

**Every camera.** A GR00T pads no camera it is not given: it would see fewer views than it
learned on. So the arm needs a camera for every image it looks at, and a checkpoint whose
processors look for a camera its config has no image for is refused.

**Its frame.** The percentiles of the state it learned from are kept where LeRobot's normaliser
keeps none, in its processors' grouped statistics. The server reads them from there, group by
group, and the arm's frame check is made on them as on any other policy's
(`GROOT_PERCENTILE_STATS`).

**GR00T N1.7 has not run anywhere.** Its checks were written against two SO-101 fine-tunes on
the Hub, read on 2026-10-25:

* `jammyyang/groot17_so101_pick_place` at commit `36d374074e5604ed1348cccf10ab64cd1996b393`,
  relative with the gripper absolute
* `haydendoo/so101_pickup_groot_medium_new_v1` at `41eaaf5180c610f07bb8d5cd141b9b05d55af58c`,
  absolute

Their `model.safetensors` were 9.34 GB and 12.58 GB that day, and the base's weights 6.91 GB
beside them, with Cosmos's tokenizer files 11.5 MB. So serving one fetches about 16 to 20 GB.
Its backbone's processors are built the first time it is asked for a chunk, so a session's first
chunk takes longer than the rest, which the 5 s a segment gives its first chunk may not cover.

NVIDIA's own LIBERO checkpoint, checked in LeRobot 0.6.1's environment on 2026-10-25, fetched
its `config.json` and its two processor files, 7,212 bytes, and nothing else:

```
✗ error: nvidia/gr00t17-lerobot-libero_10-640@5ee08ab09fac5c5ef2388a14c882ea825ac861db decodes its
         gripper with LIBERO's transform, to -1 or 1, and an SO-101's gripper takes 0..100: serve a
         GR00T fine-tuned on this arm's own data (upstream_api.GROOT_DECODE)
```

An N1.5 fine-tune is refused on its pre-processor's pack step, with 3,333 bytes fetched:

```
✗ error: step 2 of
         zhoumiaosen/groot-n1p5-lora-libero10-gray@5c3bb1d8d272cbb5ba5429ebeb75ff3e24da813c's
         policy_preprocessor.json is 'groot_pack_inputs_v3', which only GR00T N1.5's processors
         name, and LeRobot 0.7.0 serves GR00T N1.7 alone: serve a GR00T fine-tuned on N1.7
         (upstream_api.GROOT_N1_5_REMOVED)
```

### MolmoAct2

Ai2's MolmoAct2 is not served yet. Its base model maps its classes to code of its own
(`auto_map`), which the server refuses in every model it loads, and serving it would take the
first exemption from that rule. That was deferred rather than written
([ADR-0060](../adr/0060-hugging-face-serves-many-vlas.md)).

### FLUX 3 Action

Black Forest Labs' action model has an official SO-101 checkpoint,
`black-forest-labs/flux-3-action-so101`. **Roboglot does not serve it, and has not run it
anywhere.** Roboglot's server refuses its policy type.

What would change that is a spike on a rented Linux GPU that has not happened, which PLAN.md
carries as an open item. It would have to show:

* that `roboglot policy check --bench` holds the checkpoint's rate through the tunnel
* that its actions stay anchored when Roboglot clips a goal
* that the official checkpoint drives an arm end to end

What running it takes, from Black Forest Labs'
[SO-101 guide](https://docs.bfl.ai/flux_3/flux3_action_so101) and
[inference page](https://docs.bfl.ai/flux_3/flux3_action_inference), and from [LeRobot's FLUX 3
page](https://huggingface.co/docs/lerobot/main/en/flux3):

- **LeRobot 0.7.0 or later**, the first release with FLUX 3, and a NATTEN wheel built for that
  machine's torch and CUDA, from `whl.natten.org`. NATTEN had no wheel for the torch 2.15
  LeRobot 0.7.0 installs. So its FLUX 3 page installs torch 2.13 first, then, from a checkout,
  `pip install -e ".[training,flux3,peft,diffusion]"`, and the NATTEN wheel for that torch.
- **Linux, Python 3.12 and an NVIDIA GPU.** The inference page says BF16 inference has been
  reported at about 32 GB of GPU memory, and that the peak depends on the checkpoint, the input
  resolution, the encoders and compilation.
- **A task LoRA on your own episodes.** The path its makers document for a new SO-101 task
  adapts the SO-101 checkpoint with a LoRA trained on your demonstrations. Those are recorded at
  30 Hz, six commanded actions and six state values with the gripper last, from a scene camera
  and a wrist camera. Their example was trained on about 200 teleoperated demonstrations.
- **Its actions are deltas**, all but the gripper's, integrated against the last command every
  tick. Its percentiles are its training arm's calibration, which its makers say are not
  universal SO-101 values. Roboglot's check at connect would compare them with your arm's
  travel.

[Its card](https://huggingface.co/black-forest-labs/flux-3-action-so101) says what Roboglot's step
cap and guards are for: "Nothing in the model bounds joint velocity, force or workspace; the
application must enforce those limits and keep a hardware stop within reach."

## Licences

A policy's weights are your download, under their own licence, and Roboglot ships none of them.
LeRobot, which the server runs them in, is Apache-2.0. This table is what each one's own page
said on 2026-09-28, and for the Pi0, X-VLA and GR00T N1.7 rows on 2026-10-25. It is not legal
advice:

| Policy | Weights | What to know |
|---|---|---|
| ACT | yours: you trained it on your own data | nothing beyond your data's terms |
| SmolVLA ([`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)) | Apache-2.0, on its card | its backbone, [`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct), is Apache-2.0 on its card too |
| Pi0.5 ([`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base)) | the Hub card says `gemma`, and no licence file is shipped | [LeRobot's pi05 page](https://huggingface.co/docs/lerobot/pi05#license) says the model follows the Apache 2.0 licence of OpenPI, so the two disagree. Its tokenizer, [`google/paligemma-3b-pt-224`](https://huggingface.co/google/paligemma-3b-pt-224), is gated behind a licence you accept on the Hub |
| Pi0 ([`lerobot/pi0_base`](https://huggingface.co/lerobot/pi0_base)) | the Hub card says `gemma`, and no licence file is shipped | [LeRobot's pi0 page](https://huggingface.co/docs/lerobot/pi0#license) says the model follows the Apache 2.0 licence of OpenPI, so the two disagree, as pi05's do. Its tokenizer is pi05's, gated the same way |
| X-VLA ([`lerobot/xvla-base`](https://huggingface.co/lerobot/xvla-base)) | Apache-2.0, on its card | its tokenizer, [`facebook/bart-large`](https://huggingface.co/facebook/bart-large), is Apache-2.0 on its card, and not gated |
| GR00T N1.7 ([`nvidia/GR00T-N1.7-3B`](https://huggingface.co/nvidia/GR00T-N1.7-3B)) | the [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), in its card's own words, though the repository carries no licence tag | its backbone's tokenizer, [`nvidia/Cosmos-Reason2-2B`](https://huggingface.co/nvidia/Cosmos-Reason2-2B), is under the same licence and gated behind it: you accept it on the Hub. [LeRobot's GR00T page](https://huggingface.co/docs/lerobot/groot#license) says N1.7 is released under it too |
| FLUX 3 Action ([`black-forest-labs/flux-3-action-so101`](https://huggingface.co/black-forest-labs/flux-3-action-so101)) | the [FLUX Kommunity License v1.0](https://huggingface.co/black-forest-labs/flux-3-action-so101/blob/main/LICENSE.md): non-commercial use, non-commercial Robotics Uses included | It calls any physical AI application a Robotics Use, control signals for any physical device included, and grants Robotics Uses for non-commercial purposes (Section 2.a). A Qualifying User, whose gross annualised revenue with its affiliates is under US$5,000,000, may also use the model's Outputs commercially, on the conditions of Section 2.e: content filtering or a review of Output, and saying Output was made with AI where the law requires it. The licence does not say that this reaches a Robotics Use, and anything it does not expressly authorise needs a licence from Black Forest Labs ([bfl.ai/licensing](https://bfl.ai/licensing)), so ask them before any commercial use on an arm. No output may be used to improve another model that does what a FLUX model does |

## Recording episodes, and training

Roboglot does not record, train or fine-tune, and it does not wrap LeRobot's tools that do. Record
with `lerobot-record`, a leader arm and the follower Roboglot drives, and train with
`lerobot-train`, as [LeRobot's own documentation](https://huggingface.co/docs/lerobot) describes.

**Plan for 50 to 200 episodes.** How many depends on the policy and the task. SmolVLA's
documentation recommends about 50 as a starting point, and Black Forest Labs' SO-101 example
used about 200.

Four things make a recording one Roboglot can serve on this arm:

- **Record on the calibration Roboglot drives with.** Use the same calibration id you give
  Roboglot, `arm-01` in the first-run guide. The arm's connect refuses a policy whose learned
  state lies outside this arm's calibrated travel, because a policy learned on an arm calibrated
  another way asks for goals that pin this one at its limits. Calibrate the arm again and a
  policy learned on the old calibration may no longer fit it.
- **Name the cameras as the run will.** Each camera the arm has is the image of its own name,
  `observation.images.front` from the camera called `front`, unless `--cameras front=KEY` maps
  it. Record at the size the camera gives the run, or the connect refuses a frame of another
  size and says to give the camera that size with `--camera-url`'s `width=` and `height=`.
- **Serve it from the Hub.** `--policy` takes a Hub repository at a revision, so push the
  checkpoint LeRobot's training wrote to a repository of your own. Serve it at the commit that
  push made, or at a tag. A branch, `main` above all, is refused: it names whatever was pushed
  last, so the policy could change under you between two runs.
- **Keep the dataset's rate.** The server reads the rate from the dataset the checkpoint names,
  at a commit or a tag, or you give it `--fps`.

**A checkpoint from somebody else's arm** is the case for `--accept-other-frame`, beside
`--policy-url`.

* It lets a policy that learned on another calibration connect, when you know the two arms'
  frames match. Every goal the policy answers is still clipped to this arm's travel, so the flag
  changes what drives the arm and never where the arm may go. The run's record says it was
  given.
* On the lab arm's calibration, 55 of the 68 servable SO-100 and SO-101 ACT checkpoints on the
  Hub were refused, every one on `shoulder_lift`. Its recorded travel on the lab arm does not
  reach its own fold, while theirs did.

## A checkpoint is code

Loading a LeRobot checkpoint imports whatever class its processor files name, a tokenizer step
can be asked to trust a repository's own code, and SmolVLA loads its backbone by name. That is
why the server is a process of its own, and why it reads before it builds:

- `config.json` and both processor files are fetched first, at the revision named. A step named
  by a `class` key, or by any name outside the ones the checkpoint's own type uses, is refused
  before any weights are fetched. Each type is allowed the steps every policy is built from and
  the ones its own processors add, read at LeRobot 0.7.0, and no other type's, so an ACT that
  names a pi05's tokenizer is refused.
- A step that could trust a repository's code is told not to.
- A model the checkpoint names inside itself is refused unless `--pin` fixes it at a whole
  commit or a tag, and is fetched with no `.py` and no pickle. A tokenizer, which is what a
  processor step names, comes without its weights, and a backbone the checkpoint's config names
  comes with them.
- That model's directory in the Hub's cache is refused if it holds any other kind of file, or a
  config that maps a class to code, with a sentence saying to point `HF_HUB_CACHE` at a fresh
  cache. Two more things refuse it:
  - A PEFT adapter. With peft installed, which LeRobot's own `[peft]` and `[groot]` extras
    bring, transformers would load the adapter onto the model.
  - Configs that name a repository or a flash attention as their attention, name experts or
    carry a `quantization_config`. Each is a way to a kernel that transformers fetches from the
    Hub and runs.
- Nothing is loaded at all on a machine where the `kernels` package, which transformers fetches
  and runs those kernels through, is installed at a version transformers takes. Nothing Roboglot
  serves needs it, so the refusal says to uninstall it.
- Every weight is loaded strictly, or the server refuses to start.
- Every repository loaded, and the revision it was loaded at, is in `/v1/policy` and in the
  run's record.

**None of that makes a checkpoint safe to serve because somebody sent it to you.** Serve a
checkpoint at a revision you have read, from a Hub cache you control, on a machine that holds
nothing you would mind it reading. [SECURITY.md](../../SECURITY.md) lists what would be a
security issue in the server itself.

## What a segment says

A segment's result says why it ended, how long it ran, the chunks, the goals clipped to the
travel and the ticks a second, and never that the subtask was done. Whether it was is the
pilot's to judge, from a fresh look at the arm, and with `--controller vla` it is yours.

This is the `summary` `robot_run_verb` returned for the mock arm's own scripted policy, over MCP
(`roboglot serve-mcp --robot lerobot:mock --yes --no-memory --no-log`):

```
manipulate 'swing the wrist' ran 10 s and ended because its 10 s ran out (100 chunks, 0 goals clipped to the travel, 10 ticks a second). Nothing on the arm says whether it did the task: look at it before the next step
```

The seconds and the ticks a second there are on the mock's clock, which moves only when
something sleeps on it. So they say the loop paced the ticks it was asked for, and nothing about
an arm.
