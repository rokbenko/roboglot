# PLAN.md — Roboglot

What is still open, for anybody looking for something to build or to try on a robot. Everything
that has shipped is in [CHANGELOG.md](CHANGELOG.md), the [ADRs](docs/adr/) and the git history,
which record it better than a task list can.

Legend: ✅ done · 🔨 in progress · ⬜ todo · ⏸ blocked (with reason)

Where to look, by what you have:

- **Time to write code:** [something to build](#something-to-build), for Robot Passport, the
  page `roboglot ui` and the images.
- **A key, or an LLM server of your own:**
  [something to run with one](#something-to-run-with-a-key-or-a-server).
- **A robot:** [nine bodies Roboglot has never met](#nine-robots-roboglot-has-never-touched),
  [the SO-101](#the-so-101), and [something to run on one](#something-to-run-on-a-robot).
- **A Hugging Face account, a board or a phone:**
  [four bring-ups](#an-endpoint-a-board-and-a-phone).

## Only a human can

Each of these needs hardware or an account.

### Nine robots Roboglot has never touched

Nine bring-ups still need hardware Roboglot has never touched, one per body that has not met
any: all of the ten but [the SO-101](#the-so-101). Each ends the same way: flip that backend's
row in [`docs/adapters/status.md`](docs/adapters/status.md), and not before.

**The industrial arm's starts earlier,** with an owner and a date for `rosarm:ws`, which only
Rok can name, and a CI job against a real controller in a container, which can come first. The
job that runs now, `rosarm contract`, meets a real rosbridge and a stand-in for the driver.

The other eight:

- ⏸ **An Open Duck Mini v2**, the most reachable of the nine because you can build it. Run
  `open_duck:bridge` against a duck you built, work through
  [docs/adapters/open_duck/hardware-checklist.md](docs/adapters/open_duck/hardware-checklist.md), and
  confirm the deadman by pulling Wi-Fi mid-walk. Then the five numbers at the end of that checklist:
  - boot time against the watchdog budget
  - camd's peak memory against its cap
  - the observed loop-rate floor
  - the camera's field of view against a tape measure
  - the accelerometer upright versus on its side. This is what would give this robot fall
    detection, and Roboglot deliberately does not guess it, because a wrong fall detector fails
    as a confident "not fallen".
- ⏸ **A Microduck.** Run `--robot microduck:jsonrpc` against a real `robotd` and work through
  [docs/adapters/microduck/hardware-checklist.md](docs/adapters/microduck/hardware-checklist.md).
  Re-read `robotd` at the release the duck arrives on before its first walk. Pre-orders opened
  2026-08-27, earliest arrivals estimated around Christmas 2026 and later orders four to six
  months out.
  - **The path is built and audited:** read at daemon-v0.24.2 on API v75, a `robotd` on any
    version from API v23 up served with a warning when it is not v75. The handshake used to
    refuse every release from daemon-v0.12.0 on. Posture fails closed on every label but `walk`,
    `stand` and `sit`, and state is actually subscribed to. Frames come from `mediad`'s
    `GET /frame` or its WebRTC track, since `robotd`'s socket carries none.
  - **What upstream changed.** Between that read, on 2026-12-12, and the first one at a release,
    at daemon-v0.16.1, nothing Roboglot sends or reads changed shape, and what `robotd` does by
    itself grew. From daemon-v0.16.2 it goes limp by default when it predicts a fall. From
    daemon-v0.19.0 it can walk the duck to a laser dot, from daemon-v0.21.0 play soccer with it
    or let it go about by itself, and from daemon-v0.23.2 follow a duck or a person, none of
    which a `stop` ends.
  - **What Roboglot lets through then.** In autonomous mode every verb that moves such a duck is
    refused. Past a laser dot, a ball or the follower, `move`, `sit`, `stand` and `stand_up` go
    through, and a verb that looks first or goes by what it saw is refused. Whether a real
    duck's frames say so is a thing to see.
  - **0.20.0's `watch`** has never turned a real duck's head. There it needs `mediad`'s
    `/frame`, since Roboglot reads no capture time off the WebRTC track. The numbers its head is
    held to are starting values to measure on the duck.
  - **`stand_up`** waits up to ten seconds for the duck to stand, and 16.5 seconds where
    `robotd` tries again by itself, from daemon-v0.21.0. How long the policy takes to get a real
    duck up is the number to measure against it.
  - **0.27.0's `roboglot drive`** has never driven a real duck. Bring back the milliseconds from
    a typed line to `robotd` taking its twist, an empty Enter stopping a walk, and how far the
    preset walks and the 45 degree turn really carry it.
  - **Places.** 0.28.0 reads the duck's contact odometry as where it is, so `mark_place` and
    `go_to_place` are offered on it. Bring back how close `go_to_place` brings the duck back to
    a place marked by odometry.
  - **`mapd`,** in `robotd`'s releases from daemon-v0.21.0, is reached by 0.28.0 at
    `--map-address` (UNVERIFIED, since it was read on a branch). The checklist says how to read
    it off the robot and whether a head turn alone is a keyframe.
- ⏸ **A ToddlerBot** on its safety stand, running `bridge/toddlerbot/roboglot_toddlerbot_bridge.py`
  through [docs/adapters/toddlerbot/hardware-checklist.md](docs/adapters/toddlerbot/hardware-checklist.md).
  What most needs a real robot: whether the safe-pose slew is safe from a crawl, what tilt really
  means fallen, whether the neck axes are what the motor names imply, and whether a calibrated
  zero survives a restart.
- ⏸ **An XLeRobot.** Start the host (it is commented out of upstream's own package `__init__`
  and exits after an hour) and point `xlerobot-lookout` at it. What most needs a real cart: the
  camera colour order, whether `+x` is really forward, and whether the head motors are what
  upstream's agent library implies.
- ⏸ **An AlohaMini.** Start `bridge/alohamini/roboglot_alohamini_host.py` rather than upstream's
  host and point `alohamini-lookout` at it. What most needs a real robot: whether `+x` is
  physically forward, the camera colour order, how fast the lift travels in mm/s, and whether
  the wrapper really does leave the arms holding.
- ⏸ **A Huebot**, a kit every order of which its maker's page says ships before Christmas. Its
  own API is closed, and Roboglot speaks the Microduck's protocol to a shim its maker is writing
  for it, which nobody has seen. Once the shim answers `hello`, run `huebot:jsonrpc` through
  [docs/adapters/huebot/hardware-checklist.md](docs/adapters/huebot/hardware-checklist.md),
  whose first steps test the deadman and `robot.stop` with the feet off the ground.
  - **What most needs a real robot:** whether the shim answers what [its
    page](docs/adapters/huebot/README.md#what-huebots-shim-must-answer) asks, the joint order
    and the sign of the head yaw, which skills it lists, and how Roboglot gets a camera frame,
    which is the maker's to say.
  - **`gaze` and `watch`** wait for `robot.look` on Huebot's side.
- ⏸ **A MOSS rover**, which anyone can print and build from its bill of materials today, and
  whose kits its maker says are coming soon. Run `moss:cockpit` through
  [docs/adapters/moss/hardware-checklist.md](docs/adapters/moss/hardware-checklist.md), which
  starts on blocks as the maker asks. What most needs a real rover: how far one pulse of a turn
  on the spot turns it, whether the stamp on a nose frame is on the rover's clock, whether the
  litter mission's own stop ends it when Roboglot's bridge sends it, and whether the arm holds
  after a cancel.
- ⏸ **Any rosbridge base.** `rosbridge:ws` against a bridge. It is the one hardware backend
  with neither a lookout task nor a checklist. A team needs no distributed clock to span two
  machines, and has simply never been tried on two.

### The SO-101

The tenth bring-up happened: an SO-101 arm running `lerobot:real`, first on 2026-09-15, which
flipped its row in the status page.

<!-- generated: arm-history, by scripts/hardware_docs.py from ARM_BENCH in roboglot/adapters/catalogue.py. Change a row there and run the script, not this block. -->

An SO-101 has run Roboglot on 8 days on record: 2026-09-15 on 0.9.0, 2026-09-23 on 0.12.0,
2026-11-04 on 0.31.1, 2026-11-06 on 0.31.3, 2026-11-10 on 0.33.0 and 0.34.0, and 2026-11-11,
2026-11-13 and 2026-11-14 on 0.34.0. LeRobot was 0.6.1 under Roboglot 0.9.0 to 0.33.0 and 0.7.0
under Roboglot 0.34.0. The runs of 21 [examples](docs/examples/lerobot/README.md) on those days
have a log.

<!-- end generated: arm-history -->

- ✅ **An SO-101 arm**, on 2026-09-15: calibrated with upstream's own tool, then
  `lerobot-lookout` and twelve free-form goals, on a USB webcam at `opencv://2`, piloted by
  `gpt-6-astra`. What that afternoon left open, each a bring-up of its own:
  - **The rest pose,** written after that day. It first met the arm on 2026-09-23 and could not
    reach a fold that lay past the calibrated travel
    ([ADR-0045](docs/adr/0045-a-rest-pose-the-calibration-cannot-reach.md)).
  - **`pick`,** because no policy was loaded. The learned-policy item below carries it now.
  - **The registry path,** because the arm was reached by `--address` and never by a registered
    name. On 2026-09-23 it was, when its rest pose was recorded.
  - **The hardware checklist's *What to report*,** six things still chosen against Feetech's
    documentation rather than measured ([ADR-0036](docs/adr/0036-what-the-arm-does-not-say.md)).
- ⬜ **The SO-101 again, for what 0.14.0 to 0.35.0 changed and no log shows.** An arm of Rok's
  own arrived on 2026-10-30, and `e166` to `e181` and `e208` to `e219` in
  [docs/examples/lerobot](docs/examples/lerobot/README.md) put these bench steps on the run
  sheet.
  [docs/adapters/lerobot/hardware-checklist.md](docs/adapters/lerobot/hardware-checklist.md) is
  the order to take the arm through, with a hand on the switch.

  **The logs there have shown a good part of it on an arm since:**
  - the `--by-hand` start and the gripper opened at its end (`e119`)
  - the paced `move_joints` (`e114`, `e118`)
  - `roboglot robot release` and the fold it makes before it lets go (`e117`, `e171`)
  - the two questions after a fold that missed (`e172`, `e173`)
  - a `q` with no Enter behind it and a Ctrl-C during the fold (`e175`)
  - a connect tried again after a lost packet (`e172`)
  - a press during a connect (`e210`, `e211`)
  - a word typed at the question that opens the gripper (`e214`)
  - a run that loses the arm ending on one line and not in a traceback (`e166`)
  - an SO-101 built from its robot type (`e117`, on 0.33.0)
  - LeRobot 0.7.0's bus, under `e166` and every log from 2026-11-10 13:10 UTC on.

  **What no log shows:**
  - **The rest pose** clipped into the travel, and the `--by-hand` refusal over a joint past its
    travel.
  - **0.15.0's follower,** built to keep torque on a disconnect Roboglot did not ask for. Its
    bench step, a second Ctrl-C during the fold back to the rest pose, is under that release's
    *Known limitations* in [CHANGELOG.md](CHANGELOG.md), where 0.14.0's seven are under its own.

  **The six other changes 0.15.0 made in `lerobot:real`** have bench steps too, in the
  checklist:
  - a connect Roboglot refuses letting go of the arm (step 6)
  - the deadline a call spends only while the bus is busy (steps 9 and 13)
  - a connect that fails once the arm is energised keeping its torque (step 13)
  - the close reading its flag back and saying a stalled shortfall once (step 14)
  - the heartbeat's reads kept out of the trace a grasp is judged by (step 17).

  **The rest is owed by release:**
  - **0.16.0 and 0.16.1:** the policy segment, which the learned-policy item below takes to the
    arm, and the travel row of `roboglot doctor`.
  - **0.19.0:** a played task file, whose bench steps, with what to report from each, are under
    its *Known limitations*.
  - **0.24.0** ([ADR-0058](docs/adr/0058-letting-go-of-the-arm-means-putting-it-down-first.md)):
    a real arm with no rest pose kept powered at its close, `doctor` counting the hands away
    before its fold, and whichever of its nine bench steps `e171` to `e181` have no log of.
  - **0.25.0:** a segment that asks a policy server for its next chunk while the arm still plays
    the last, and `--no-async-chunks`, which the learned-policy item would settle.
  - **0.30.2 and 0.30.3:** a press again and again through the end of a `--by-hand` run, one
    during the fold it starts with, and whichever of `e208` to `e219` have no log.
  - **0.31.3:** a gripper that an arm gone silent did not open, which says to cut its power
    first.
  - **0.33.0:** an arm whose bus names other joints than the six, refused before anything is
    energised.
  - **0.34.0:** a gripper left open that the release or the end of a `--by-hand` run then
    closes.
  - **0.35.0:** LeRobot 0.7.1's bus, a move that goes on when its time runs out with every joint
    closing on its goal, one that ends on the tick a servo loses its torque or runs hot, a
    `pick` pressed against the desk ending on a stall, a fold, gripper or release stopped while
    it may still move, the 3 seconds a Ctrl-C gives the hands in a `--by-hand` wait, and an
    Enter typed before its question.
- ⬜ **A learned policy on the real SO-101.** Nobody has handed the arm to a policy through
  Roboglot. `manipulate`, `pick` through a policy server and `--controller vla` have run against
  stand-ins for the arm, and nowhere else
  ([ADR-0048](docs/adr/0048-policies-are-the-arms-executor.md)).
  - **What has been served.** Besides the tiny random ACT and X-VLA CI builds, one trained ACT
    from the Hub, on the laptop's CPU on 2026-09-28. SmolVLA took minutes a chunk on that CPU
    and wants the rented GPU. pi05, pi0, GR00T N1.7 and a trained X-VLA have not run, on a GPU
    or anywhere else ([docs/guides/policies.md](docs/guides/policies.md#smolvla-and-act)).
  - **The order** is step 18 of
    [docs/adapters/lerobot/hardware-checklist.md](docs/adapters/lerobot/hardware-checklist.md):
    a run with `scripted:hold`, then `scripted:sweep`, then a checkpoint checked with
    `roboglot policy check --bench`, with a hand on the switch.
  - **Then the number nothing else can give:** how fast the policy loop runs on the real bus
    with a server inferring on the same laptop, where torch's threads and the bus's worker share
    one CPU. It is the `hz`, `late_ticks`, `starved_ticks` and `round_trip_ms` of the `policy`
    block in that run's `summary.json`, with `extras.timing` beside it. Until somebody sends it
    back the rate a policy is served at is a claim about its training data and not about this
    arm.
  - **What 0.25.0's change is worth on the arm:** the checkpoint served with no `--latency-s`,
    run once as it is and once with `--no-async-chunks`. Since 0.25.0 that block's
    `async_chunks` says which way the run played its chunks.

### An endpoint, a board and a phone

Four bring-ups that are not about one robot.

- ⬜ **A first real Hugging Face Endpoint.** `roboglot policy endpoint` and
  `--policy-url hf:NAME` have run against the test suite's stand-ins on 127.0.0.1 alone, and no
  endpoint has been created or paid for
  ([ADR-0061](docs/adr/0061-a-hugging-face-endpoint-is-a-rented-gpu-roboglot-starts.md)). The
  first one should be an ACT, which needs neither a gated tokenizer nor much of a GPU, on an
  `nvidia-t4` at $0.50 an hour, with `--idle-minutes 15`, and paused as soon as it has answered,
  which costs a few cents.

  It settles what Hugging Face's pages leave out, the UNVERIFIED rows of [the endpoint's
  table](docs/adapters/lerobot/README.md#the-endpoints-upstream-hugging-face-inference-endpoints):
  - whether the proxy passes `Authorization` on to the container, which the server's own log
    says once if it does
  - whether an endpoint pulls uv's image from ghcr.io, or needs the same image from Docker Hub
  - whether the proxy answers 503 or 502 while a replica starts, and what it answers once the
    endpoint is paused
  - whether the endpoint keeps its address through that pause and the resume after it, which
    `up` and a run hold it to
  - whether torch finds the GPU.

  Then `roboglot policy check --policy-url hf:NAME --bench`, from the laptop, for the first
  round trip through an endpoint anybody has timed, and the cold start a wake from zero takes. A
  second account of yours then settles whether the API keeps one account's endpoints from
  another's token, which the refusal of a planted record rests on.
- ⬜ **Robot Passport on two Jetsons with Bluetooth.** 0.29.0's `roboglot onboard` has run on the
  `sim` board alone, two simulated robots on one laptop, and nothing of it on a Jetson, over a
  real Bluetooth radio or between two machines
  ([docs/passport/roadmap.md](docs/passport/roadmap.md)). Each part flips its row in the
  roadmap's status table, and not before.
  - **On two boards,** each an Orin or a Thor with an adapter BlueZ can drive: the three
    commands on each, the wizard's `robot.yaml`, the passphrase, the unit, and a reboot that
    brings the service back.
  - **Then carry one toward the other** and write down the signal strength at which they meet,
    once on one Wi-Fi and once with it off, so the handshake goes over the LAN once and over the
    Bluetooth link once.
  - **On the way:** a stranger's words kept from the pilot, a pin with `roboglot onboard pin`
    and free talk after it, an edit to `robot.yaml` served as last signed until
    `roboglot onboard sign`, the beacon id rotating, and whether BlueZ's address privacy took
    effect.
  - **Bring back** both services' journals, the transcripts, `roboglot onboard status --json`
    from each, a `tegrastats` line while they talk, and the signal strength at 1, 3 and 10 m.
- ⬜ **`--board generic` on a computer that is not a Jetson.** It is written from the kernel's
  documentation and has run on nothing.
  - **On a Qualcomm, Rockchip or x86 computer a robot carries:** the three commands with
    `--board generic`, the unit, and a reboot that brings the service back.
  - **Bring back** what the computer calls itself, `/proc/device-tree/model`, `compatible` and
    `chassis-type`, or `/sys/class/dmi/id/` without its serials, and `/etc/os-release`,
    `bluetoothctl --version` and `roboglot onboard preflight --json`.
  - **On an NVIDIA IGX,** also whether `/etc/nv_tegra_release` is there. With it an IGX reads as
    a Jetson today, and without it, it is refused as a Thor.

  A board that has run may then find itself, one at a time, through the `roboglot.boards` plugin
  interface.
- ⬜ **The page `roboglot ui` on a phone.** Its phone path has been seen only in a headless
  browser at a phone's width, against the page on loopback. The phone steps in
  [docs/guides/web-ui.md](docs/guides/web-ui.md) were written from the code, and change with
  what this run finds.
  - **On one Wi-Fi network:** `roboglot ui --bind 0.0.0.0`, the firewall's question on Windows,
    the printed QR code scanned, a goal and a chat line, the floating Stop, the screen locked
    mid-run and the run found again after, a home-screen shortcut that still works after the
    page restarts, and a wrong token that shows nothing but the refusal.
  - **Then the same through Tailscale,** bound to its address.
  - **Closing the terminal window that started the page** is untried too. Killing its process,
    as `roboglot.exe` and as `python`, left a run waiting on a question to stop and close its
    record, and a window closed by hand is the case left.

## Open here

What is left to build in this repository, or to run and measure with it.

### Something to build

- ⬜ **Robot Passport after 0.29.0:**
  - a pilot that asks a robot it met for a courtesy, or shares what it saw
  - maker signatures beside the owner's
  - revocation, so a stolen robot's key stops speaking before its passport expires
  - guests, which need a decision record of their own first
  - talk that is encrypted as well as signed
  - the signal strength at one metre measured on real adapters, so `rssi_at_1m` and the 2 m a
    robot meets at stop being starting values.

  Phase 7 is dropped
  ([ADR-0073](docs/adr/0073-a-robot-carries-its-own-passport-and-its-owner-signs-it.md)), and
  its note, [docs/design/robot-passport-phase-7.md](docs/design/robot-passport-phase-7.md), is
  kept as the record of what was planned.
- ⬜ **What the page `roboglot ui` does not do yet.** A chat flies its goals with what a goal
  takes since `roboglot drive` took run's flags for them (ADR-0072), all but a picture, which
  drive does not take. The JSON front end stays a hidden flag until a second program needs it.
  Left out on purpose until somebody needs them:
  - `--by-hand` and the end-of-run questions about an arm, which wait for somebody at the arm
  - teams
  - a picture with a chat line
  - a lock on a robot across processes, so a run started from a terminal beside the page is not
    seen
  - HTTPS on a LAN, which Streamlit can serve through its own settings
  - an app to install on a phone.
- ⬜ **No asset shows a team of pilots.** The kind of team the README now leads with is two
  different bodies talking, and nothing in [docs/assets](docs/assets/README.md) shows one.

### Something to run, with a key or a server

- ⬜ **Nobody has run the discrete stepper against a real decision LLM.** Not TypeSafe's hosted
  API, not OpenAI's Decisions API, not a `kev`, `openjev` or `opendecision` server, not `laya`
  in this process, and not on hardware in any of those shapes. `--decision-llm` ships off unless
  you name one and is exercised against stubs and fakes.
  - **So there is no agreement rate and no calibration curve,** and the only latency figure
    anywhere is TypeSafe's own, on TypeSafe's own task, for Jev alone.
  - **The floors** every one of the seven names is gated on were shaped around Jev, two of them
    TypeSafe's published numbers and two Roboglot's own. The other six inherit all four
    unmeasured, which is a guess wearing a number's clothes until somebody checks it.
  - **How this line stops being true.** `--decision-mode shadow` is built to produce all three
    without changing a run, on `lerobot:mock` or on a real arm. Until somebody runs it, the
    speed and cost figures in [the decision-LLM
    hub](docs/guides/decision-llms/README.md#how-much-faster-and-how-much-cheaper) are
    arithmetic rather than a result.
  - **No frame has gone to OpenAI.** 0.20.0's `--decision-frames` and `watch` have run against
    stand-ins alone, so what a frame costs on `gpt-6-luna` and how much slower it makes a turn
    are unmeasured too.
  - **A typed line.** 0.27.0's `roboglot drive` asks the same decision LLM which call one means,
    held to the stepper's floors, and only stand-ins have answered it. Once somebody drives with
    one, those floors are measured by a session's `fast` records, with each person's yes or no
    to a `did you mean` in the `routed` row after. A pipe's lines, which nobody is asked about,
    are written declined too, and only their `command` row tells them apart.
- ⬜ **The stepper only shadows `manipulate`.** A `glot: 3` task file's instructions make it a
  choice, and the stepper is offered it and never takes it, in `--decision-mode on` as in
  shadow, because under `--yes` nobody is asked at its confirm gate
  ([ADR-0048](docs/adr/0048-policies-are-the-arms-executor.md)). Every turn that offered one
  writes a `decision_shadow` record beside the pilot LLM's choice. No real decision LLM has run
  beside a policy, so no record holds an agreement rate yet. Promoting it needs one measured from
  real runs, and a decision of its own, not a floor.
- ⬜ **No `cost_usd` Roboglot reports has been checked against an invoice.** What would close
  this is one run on a metered account, reconciled against that account's own billing page, on
  any vendor. Until then `--price` is the answer to a disagreement and the catalogue is a table
  rather than a bill.
  - **Every rate** in `roboglot/agent/providers/catalogue.py` was read off a vendor's pricing
    page by hand, every one of them again on 2026-11-14. A rate read by hand is wrong from the
    day the vendor edits the page until somebody reads it again.
  - **A Claude run's requests** are marked for Anthropic's cache since 0.27.0, so its `cost_usd`
    rests on the cache's read and write rates as well.
  - **On OpenRouter** a turn is costed at the `usage.cost` it reports instead, which nobody has
    yet set beside what OpenRouter's activity page charged for the same run.
- ⬜ **No OpenRouter LLM has answered a real Roboglot request.** `--llm openrouter` was written
  from OpenRouter's documentation and run against a stand-in on 127.0.0.1 through the real
  `openai` SDK. Only its LLM list check has met OpenRouter itself, with no key. What would close
  this, on a key with credits ([docs/guides/openrouter.md](docs/guides/openrouter.md)):
  - a bare `--llm openrouter`, because the default row's function tools through Chat Completions
    are the assumption that rests on the most
  - a Claude row past eight exchanges with frames
  - a Gemini row
  - an id Roboglot does not carry, `:free` and not
  - a bring-your-own-key turn
  - each run's `cost_usd` beside the charge OpenRouter's activity page shows.
- ⬜ **One local LLM has refused tasks on feasibility grounds, one frontier pilot has refused one
  on a real arm, and nobody has watched an `uncertain` over MCP.**
  - **The local LLM.** Qwen3-32B-AWQ on vLLM, driving `microduck:sim2d`, answered this gate 54
    times before the check in #24 and 54 times after. Before: 14 `infeasible`, 26 `uncertain`,
    14 `feasible`, with a noise floor around 2 per six run cell
    ([@Vallhalen](https://github.com/Vallhalen), #24, written up in
    [docs/guides/local-llms.md](docs/guides/local-llms.md#honest-notes)).
  - **What it did.** It refuses a categorical `cannot` reliably, it hedged on one, and the
    figure nobody published was the hole the check now covers. On the eight tasks the check
    never fired on, the verdicts moved by 1 to 2 either way, which is that floor rather than a
    result. That is one LLM, one quantisation, one simulated body and three repeats a cell.
  - **The frontier pilots.** On the SO-101 on 2026-09-23, with `gpt-6-sol` and `gpt-6-astra`
    piloting, twelve runs stopped at the y/N question an `uncertain` asks. One pilot a person
    had just said go to assessed the same doubt again as `infeasible` and ended its run. The
    gate and the prompt changed after that afternoon ([CHANGELOG.md](CHANGELOG.md)), and nobody
    has yet watched a frontier pilot answer the new ones on an arm.

  Still open:
  - whether a frontier LLM uses `uncertain` when it should or reaches for `infeasible` too
    readily, which the `live_llm` tests measure and which needs a key
  - a pilot that never names the figure its plan hinges on, which the check reads nothing about
    and cannot catch
  - `uncertain` over MCP, where the verdict stays pending and the LLM is told to ask the person
    it is chatting with, which no real session has been watched doing.
- ⬜ **Whether the words of `assess_task` fixed #25.** `--goal "Find the ball and kick it."`
  stopped at this gate 5 times in 6 on that same LLM where the shipped `find-and-kick` file
  passed 6 of 6, and the allowlist width is the measured cause. The description it read has
  been corrected rather than the allowlist narrowed, and nobody here runs that LLM, so the
  six cells want running again on a build that carries the change (#25).
- 🔨 **A transcript from a live local server Roboglot has not seen yet** (Ollama, llama.cpp).
  Still none on the dev machine, and that has not changed.
  - **Covered:** LM Studio by #7 and vLLM by #23, which also closed the other half of this item.
    Its two Qwen3-32B-AWQ runs are a chain: the note the first one saved is in the second one's
    `system_prompt` verbatim, and the memory counters move by exactly one note and one episode,
    so nothing ran between them.
  - **Still open:** Ollama, llama.cpp, a run on this machine, and any task harder than the
    starter task.
- ✅ **Exercise `remember` against a cloud LLM.** `gpt-6-astra` called it in seven of its
  twelve runs on the arm on 2026-09-15, for five distinct notes, and the last run of that
  afternoon read all five back out of its own prompt. Still open for the scripted pilot, which has
  no script for it, so `--llm fake` writes episodes and never a note.
- ⏸ **No pilot team has been driven by a real LLM, or by a real robot.** `team-hello` runs
  on `mock` bodies with the scripted rule, which cannot reason about a datasheet, so
  what a frontier LLM does with the `Your team` section and `tell` is unknown. Needs a key,
  and then two robots.

### Something to run on a robot

- ⬜ **Nobody has run the host daemon on a Jetson.** Every Roboglot command but
  `roboglot onboard` stays off the board, and reaches one from the laptop with `--host`, through
  `bridge/jetson/roboglot_jetson_hostd.py` ([docs/guides/jetson.md](docs/guides/jetson.md)).
  `roboglot onboard`, the one part of Roboglot that does run on a robot's own Jetson, is the
  item on two Jetsons with Bluetooth under Only a human can.
  - **Exercised in-process against fakes:** the daemon, the client, `roboglot doctor --host`,
    the board's camera and its detector. The fakes are a board made of files, a fake ultralytics
    and torch, and a fake of the protocol on loopback. That proves Roboglot reads the protocol
    as written, and says nothing about a board.
  - **Unmeasured is everything that makes a Jetson one:** whether the CSI camera opens through
    its GStreamer pipeline, whether ultralytics on JetPack detects on CUDA, and what the doctor
    section reads off a real board's files. So is how long a snapshot and a detection take over
    a robot's Wi-Fi inside `go_to`'s steering loop, which re-sends its last twist for 0.3 s
    while it waits and no longer.
  - **The one that matters near a robot:** whether an LLM server and the detector on a robot's
    own board leave its fifty hertz control loop alone, which on a humanoid is a fall if they do
    not. A ToddlerBot carries a Jetson, and so does a MOSS rover built on its Jetson option, so
    that is where it gets answered.
  - **What to send back** from a board is listed at the end of
    [docs/guides/jetson.md](docs/guides/jetson.md#status).
- ⏸ **Nobody has asked a real bridge what its robot is.** `rosbridge:ws` reads the topic list
  and the URDF at connect, from the parameter and from the latched topic, and every name is
  VERIFIED at a pin. All of it is exercised with fake services and fake topics. What a real
  bridge does, whether `rosapi` is running, whether the description is where its defaults
  expect, and what a real robot's inertials add up to, is unknown until somebody points it at
  one.
- ⬜ **A VLA pilot in a drive session, on the arm.** `roboglot drive --controller vla` has flown its
  lines on the LeRobot mock's scripted policy alone. Owed: a session on the arm with
  `roboglot policy serve --policy scripted:sweep`, three lines with a brake mid-segment, from the
  keyboard and from the page, then the same with a trained checkpoint.
- ⬜ **LeRobot 0.7.0 and 0.7.1 on the arm.** An arm has run 0.7.0 since 2026-11-10 (`e166`
  first), and it shipped in 0.34.0. 0.7.1, which 0.35.0 allows and locks, has run on no arm.
  - **Owed:** the steps CHANGELOG.md's Known limitations lists that no log shows, with a release
    over silent motors timed against `TORQUE_CALL_S`, and the same on 0.7.1.
  - **`roboglot-lerobot`'s extras** take LeRobot 0.7.0 or 0.7.1 and nothing past it, below
    0.7.2, with rustypot below 1.14, the motor bus 0.7.0 puts under one `SerialMotorsBus`
    (its #4672).
  - **What is done.** Both `upstream_api.py` files were read at the `v0.7.0` tag, and at
    `v0.7.1` again for 0.35.0, `doctor` has a rustypot row and `real.py` names the joints in
    0.7.0's words. Dependabot's ignore moved with the ceiling, `override-dependencies` is gone
    and the core's Pillow floor is 13, so `roboglot[lerobot]` is off Pillow 12.3.0.
  - **The lock** moved past the last five Dependabot alerts in 0.34.0, to torch 2.15.0,
    setuptools 84.2.1 and transformers 5.22.2, on Rok's word.

### Policies Roboglot does not serve

- ⏸ **FLUX 3 Action has not run anywhere, and Roboglot does not serve it.** Until it has, its
  page says what running it takes and that nobody has
  ([docs/guides/policies.md](docs/guides/policies.md#flux-3-action)).
  - **It needs** a rented Linux machine with an NVIDIA GPU, about 32 GB of it in BF16 by Black
    Forest Labs' own report, and LeRobot 0.7.0 or later, the first release with it. It also
    needs a NATTEN built for that machine's torch and CUDA, which had no wheel for the torch
    2.15 LeRobot 0.7.0 installs.
  - **The spike** is to serve the official `flux-3-action-so101` there behind `ssh -L`. It has
    to show two things before Roboglot claims the policy: that `roboglot policy check --bench`
    holds the checkpoint's rate through the tunnel, and that its delta actions stay anchored
    when Roboglot clips a goal.
  - **Whatever it shows,** passed or not, gets written down, and only a pass gives it refs of
    its own and a place in the server's list of policy types.
- ⏸ **Pi0-FAST is refused, and stays refused while LeRobot loads its tokenizer's own code.** Its
  policy loads the FAST action tokenizer with `trust_remote_code=True`, hard-wired in its
  constructor at LeRobot 0.7.0. So serving one would run the Python its tokenizer's repository
  brings with it, and the server refuses the type on its `config.json`
  ([docs/guides/policies.md](docs/guides/policies.md#pi0-and-why-not-pi0-fast)). What would
  change that is a LeRobot release that loads the tokenizer with code transformers already has,
  read at its pin like every other type before it is served.
- ⏸ **MolmoAct2 is deferred.** Its base model maps its classes to code of its own
  (`auto_map`), which the policy server refuses in every model it loads, so serving it would take
  the first exemption from that rule
  ([ADR-0060](docs/adr/0060-hugging-face-serves-many-vlas.md)). What would change that is
  fine-tunes that need no code of their own and no frame transforms, or a decision to read its
  code and exempt it, either read at LeRobot's pin like every other type before it is served.

## Open elsewhere

Things no commit in this repository can finish.

- ✅ **The GitHub About text and Topics say what Roboglot is**
  ([ADR-0080](docs/adr/0080-roboglot-is-the-communication-layer-between-people-and-robots.md)), set
  by hand because there is no commit that can set them. Topics are at the cap of 20, so the next one
  has to replace one.
- ⏸ **The landing page.** It is built from a separate, private repository, and on 2026-12-03 it was
  still online under the project's earlier name and address, its title about one robot duck, while
  `roboglot.org` did not resolve. Since 0.35.0 the website field of this repository's About names
  the core's PyPI page instead. The site, its address and the card a social network shows for it are
  Rok's to change.

## Release checklist

Moved to [RELEASING.md](RELEASING.md), beside the rules for which release is which.
