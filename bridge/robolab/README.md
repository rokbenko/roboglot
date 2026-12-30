# RoboLab's side of the wire

[RoboLab](https://github.com/NVlabs/RoboLab) is NVIDIA's benchmark for a robot arm in simulation.
What Roboglot needs on the machine that runs it is in this folder.

> [!WARNING]
> Nothing here has met an NVIDIA card, its driver, NVIDIA's image or an episode yet, and each block
> says so until somebody has run it there. What has met a real Ubuntu, 22.04 and 24.04 on GitHub's
> machines on 25 December 2026, is `check`, `claude`, `roboglot`, `version`, `docker` up to where a
> card is needed, and `python` with a small image in the place of RoboLab's.
>
> On 29 December 2026 `setup_box.sh` went through its whole order on a machine of the kind that one
> rents: Ubuntu 22.04 from the image that Vast.ai boots its virtual machines from, on GitHub's
> machines. The card, RoboLab's code and NVIDIA's image had stand-ins there. `token` and `key` ran
> on 28 December in the Ubuntu 24.04 of a Windows PC, with made-up ones.

## Why it exists

RoboLab runs inside Isaac Sim 5.0, on the Python 3.11 that comes with it, and Roboglot needs 3.12.
So they are two processes, and a small wire joins them:

* **`setup_box.sh`** takes a rented Ubuntu machine from its first login to a RoboLab episode.
* **`roboglot_robolab_client.py`** and **`run.py`** are the client that RoboLab's evaluation drives
  and the runner that plays the episodes. They run in RoboLab's container.

The other end of the wire is in `robolab/src/roboglot_robolab/farend`. It runs in the container as
well and listens on `127.0.0.1`. The container shares the machine's network, so that is the
machine's own loopback. Roboglot connects to it from outside the container, and nothing listens
where the internet can reach.

## What a machine needs

| | Least | What we rent |
|---|---|---|
| Card | an NVIDIA RTX card with ray tracing cores, 48 GB or more | one RTX PRO 6000, 96 GB |
| Driver | 535.129.03 | 580, already in the image |
| RAM and processors | 32 GB | 218 GB, 24 processors |
| Disk | 120 GB free | 500 GB |
| System | Ubuntu 22.04 or 24.04 on x86_64, a real or virtual machine | Ubuntu 24.04 |

**Rent an image that has NVIDIA's driver in it.** At Nebius that is "Ubuntu 24.04 LTS for NVIDIA
GPUs (CUDA 13)", and not the one marked "latest". The script does not install a driver.

* **An H100 or an A100 is the wrong card**, however much memory it has. Isaac Sim draws with ray
  tracing cores, and those have none. NVIDIA does not support them, and `check` refuses them.
* **A container host such as RunPod is the wrong machine.** RoboLab runs in Docker, and Docker does
  not run in somebody else's container.

## Setting it up

Copy the script to the machine and look the machine over. `check` installs nothing.

```bash
# not run yet on a machine with a card
scp bridge/robolab/setup_box.sh robolab@<address>:
ssh robolab@<address>
bash setup_box.sh check
```

**NVIDIA's licence comes first, and it is a person's to accept.** Building RoboLab's image says yes
to [NVIDIA's licence for Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html),
and NVIDIA's page says that downloading the software does too. So the script stops before the first
download until the owner of the machine has read it and passes the flag. Nobody passes it for them.

```bash
# not run yet on a machine with a card
bash setup_box.sh all --commit <all 40 digits> --movements <how many> --accept-isaac-licence
```

That sets up the driver's graphics libraries, Docker and NVIDIA's container toolkit, RoboLab at its
pinned commit with its assets and its image, Roboglot at the commit you name, and Claude Code. Then
it plays RoboLab's own smallest episode, which has no pilot and takes five steps.

* **After a failure, run the same line again.** What is done is skipped.
* **Run it inside `tmux`**, because it dies with your connection otherwise. `tmux new -A -s setup`
  opens the same window again after you sign in anew.
* **One step at a time** works as well: `check`, `driver`, `docker`, `robolab`, `roboglot`, `claude`
  and `smoke` are subcommands of their own, and `help` lists them.
* **`bash setup_box.sh roboglot --commit HASH --movements N`** brings the machine to another
  commit. It has to be on GitHub by then.
* **Ubuntu's upgrades by night go off**, because a new driver or a new Docker ends every episode
  that is running. `sudo systemctl enable --now apt-daily-upgrade.timer` switches them on again.

**Which Roboglot flies** is named by its whole commit and by the number of its movements, never by a
branch, because a branch moves. The machine keeps both and says them again, before a flight as well:

```bash
# not run yet on a machine with a card
bash setup_box.sh version            # which commit, how many movements, where it is published
bash setup_box.sh version --scored   # and refuses a commit that is neither on main nor at a tag
```

* **It refuses** another commit than the one that was named, another number of movements, and files
  that somebody has changed on the machine.
* **It names the movements that the LLM does not get.** The package has them, and the task contract
  leaves them out.
* **Why a tag or main for the scored run:** whoever reads the result finds that commit by its link,
  and a branch can be moved or deleted under it.

The owner of the Claude subscription then saves its token, in a terminal of their own. It comes from
`claude setup-token` on their own computer. It is not shown, not logged and in no command line, and
only their user on the machine can read the file.

```bash
# not run yet on a machine with a card
ssh -t robolab@<address> bash setup_box.sh token
```

This asks Claude for one word on that subscription, to see that the sign-in works:

```bash
# not run yet on a machine with a card
(set -a; . ~/.config/robolab-run/claude.env; ~/.local/bin/claude -p "Answer with one word: ready")
```

### A key of Nebius, to fly with an open LLM

An open LLM can fly in Claude's place, hosted by Nebius Token Factory: Nemotron 3.5 Super VL, by
NVIDIA, or Kimi K3.1 Pro, by Moonshot AI, or
[any other one there that sees pictures](../../docs/guides/robolab/README.md#an-open-llm-as-the-pilot).
The first practice flights of these two were made on 29 December 2026, none of them in RoboLab, and
all before them had Claude as their pilot.

That takes a key and no Claude subscription. The owner of the account makes one on the page for API
keys of [Nebius's console](https://tokenfactory.nebius.com) and saves it as the token is saved. One
of the two is enough, and `check` and `version` say which is there:

```bash
# not run yet on a machine with a card
ssh -t robolab@<address> bash setup_box.sh key
```

This tries the key with one session that calls nothing:

```bash
# not run yet on a machine with a card
(set -a; . ~/.config/robolab-run/nebius.env; ~/robolab-run/roboglot/.venv/bin/roboglot-robolab \
  probe --billing nebius --llm moonshotai/Kimi-K3.1-Pro --effort high)
```

* **`roboglot-robolab run` takes the same three flags.** Claude Code is on the machine all the same
  and has no part in the flight.
* **It is paid by the token, and no subscription's limit stops it.** What a million of them cost is
  in [the guide](../../docs/guides/robolab/README.md#an-open-llm-as-the-pilot), with all else that is
  different, such as Nebius's own limits by the minute.

## Where things are

| On the machine | In the container | What it is |
|---|---|---|
| `~/robolab-run/output` | the same path, and RoboLab's own `/workspace/robolab/output` | what a run reads and writes: results, logs, videos |
| `~/robolab-run/roboglot` | `/workspace/roboglot` | this repository, read only |
| `~/robolab-run/cache` | five folders of Isaac Sim's | compiled shaders, so that a second start is quick |
| `~/robolab-run/RoboLab` | in the image, at `/workspace/robolab` | RoboLab's code and assets |
| `~/robolab-run/logs` | | what `setup_box.sh` said, run by run |

* **`bash setup_box.sh python FILE`** runs a Python file in the container, given by its path in
  there. It ends with the file, with Ctrl-C, or with the program that started it.
* **The benchmark's runner starts RoboLab that way.** `roboglot-robolab run` runs outside the
  container, with
  `--engine "bash $HOME/setup_box.sh python /workspace/roboglot/bridge/robolab/run.py"`.
  Its folder has to lie under `~/robolab-run/output`, the one place that a container writes to and
  that has the same path on both sides.
* **RoboLab's files belong to root**, because its container runs as root. What `python` starts
  leaves its files open to every user of the machine, since the runner has to shorten one whose
  last row a dead engine left half written. To move or delete the others as yourself:
  `sudo chown -R "$USER" ~/robolab-run/output`.
* **Claude Code's updates are off**, so that every episode has the same version. A session that is
  given a config folder of its own does not read that setting: whatever starts it sets
  `DISABLE_UPDATES=1`. It also leaves out `ANTHROPIC_API_KEY`, which `claude -p` would take before
  the token.

## Gate 0: what to measure first

How many episodes can run at once decides how long the benchmark takes, and nobody knows it for this
card before it is measured. `measure N` starts N simulator processes one after another, each with a
task of its own, and lets them all step at the same time with the arm held still:

```bash
# not run yet on a machine with a card
for n in 1 2 4 6 8; do bash setup_box.sh measure "$n"; done
```

It says how much of the card's memory is in use after each start and while all of them step, the
RAM of each, the steps per second of each and of all together, whether Kit's rate limiter was on,
and what each camera drew. Both cameras draw colour and depth, as the pilot needs them, and every
picture is copied off the card.

Three more runs show what depth costs, what Kit's rate limiter costs, and what a third camera
would cost:

```bash
# not run yet on a machine with a card
bash setup_box.sh measure 1 --colour-only
bash setup_box.sh measure 1 --stock-rate-limit
bash setup_box.sh measure 1 --views wrist,left,right
```

* **A wrist camera that drew only `rgb`** in the first runs means that depth did not reach it, and
  the numbers are too good. A rate limiter that says `True` there means that they are too low.
* **The third camera** is the right over-shoulder one, from RoboLab's own preset for the three. As
  RoboLab's source reads, every camera is drawn at every step, whether the pilot looks through it
  or not. So its whole cost shows here, but for the wider video. Measure it once more with as many
  processes as the run will have.
* **A real episode costs more than this.** It writes video as well, and it waits for the LLM.
* **RoboLab takes 15 steps for each second of an episode.** 60 steps per second in all are four
  seconds of episode for each second of the clock.
* **Stop adding processes** when the steps per second of all together no longer grow, or when less
  than a tenth of the card's memory is left.

> [!IMPORTANT]
> Keep these figures out of public pages for now. NVIDIA's software licence says that a customer may
> not disclose "the results of benchmarking, competitive analysis, regression or performance data
> relating to the Software" to others without NVIDIA's written permission.

The other half of Gate 0 is whether the arm, the cameras and depth are what the adapter takes them
to be. A program with no LLM in it moves the arm through one practice episode and measures. It is
the first thing to do on a new machine, before an LLM flies there. With one of the names
`run.py --list-tasks` prints as TASK, this starts RoboLab as the runner does, measures, and ends it:

```bash
# not run yet on a machine with a card
~/robolab-run/roboglot/.venv/bin/python -m roboglot_robolab.gate0 \
  --engine "bash $HOME/setup_box.sh python /workspace/roboglot/bridge/robolab/run.py" \
  --task TASK --out ~/robolab-run/output/gate0-1
```

* **Its last line is one word:** `GOOD`, or `LOOK` under the lines that made it say so.
* **It needs a folder of its own each time,** and a task with the shortest time limit, 60 seconds,
  is over soonest. The program needs some 50 of them.
* **It says what the hours hang on:** how long a start, a look, a control step and the way out take.
* **The lines `sideways, in the ring` are about RoboLab's own arm.** Where its joint 2 is near 0 it
  has next to no hold to the side, as RoboLab's makers say in
  [issue 60](https://github.com/NVlabs/RoboLab/issues/60), and `sideways.py` makes up for that.
  `LOOK` by one of these lines means that the arm is another one than the package was made for.

To measure a simulator that runs already, or RoboLab's other action space, do the same by hand. In
one terminal RoboLab serves one practice episode:

```bash
# not run yet on a machine with a card
bash setup_box.sh python /workspace/roboglot/bridge/robolab/run.py --port 8795 --task TASK \
  --num-runs 1 --init-pose-noise 0.1 --action-space joint \
  --output-dir ~/robolab-run/output/gate0-joint
```

Once that says it is listening, the program measures in another:

```bash
# not run yet on a machine with a card
cd ~/robolab-run/roboglot
~/.local/bin/uv run --no-sync python -m roboglot_robolab.gate0 --address 127.0.0.1:8795 \
  --out ~/robolab-run/gate0/joint
```

The arm is flown in joint positions, which is RoboLab's own default for it, so this measurement
decides. The same two with `--action-space abs_ik` on the first, and folders of their own, only
compare, and can wait. There nothing can make up for a weak arm, so those lines have no word.

A submission has to say what it ran on. These four lines say it:

```bash
# not run yet on a machine with a card
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
docker image inspect --format '{{.Id}}' robolab:364f1b88
docker run --rm --entrypoint /workspace/isaaclab/_isaac_sim/python.sh robolab:364f1b88 -m pip freeze
git -C ~/robolab-run/roboglot rev-parse HEAD
```

## The runner

`run.py` is RoboLab's own evaluation with Roboglot in the policy's place. It starts Isaac Sim,
registers the tasks as RoboLab's own runners do, opens the far end of the wire, and hands over to
RoboLab, which makes the environments, plays the episodes, judges them and writes every record. The
simulation stands still while the pilot thinks. How it differs from a default run of RoboLab is
listed in full at the top of the file, because all of that is told to the benchmark's organizers.

**A person starts it by hand only for Gate 0**, above. Otherwise `roboglot-robolab run` starts it,
one engine per task, and ends it.

* **It says when a pilot may connect**, which is when the first task's scene stands. `--port 0`,
  the default, takes a free port. The file that `--ready-file` names appears then, whole, with
  `{"port": P, "pid": N}` in it.
* **It goes on where it stopped.** A run that has its row in `episode_results.jsonl`, in the folder
  of `--output-dir`, is skipped, so an engine that died is started again with the same words. It
  ends with 0 once every run has a row, and with 1 on any error.
* **It commands the arm in one of two ways.** `--action-space joint`, the default, gives RoboLab
  joint positions, which is what RoboLab does by default too. `abs_ik` gives it absolute poses,
  through RoboLab's own registration for them, and RoboLab solves them for the joints.
* **It gives the pilot two views or three.** `--views wrist,left`, the default, is RoboLab's own:
  the left over-shoulder camera and the wrist's. `wrist,left,right` adds the right over-shoulder
  one.
* **It serves practice layouts or the scored ones.** `--init-pose-noise X [YAW_DEG]` moves the
  objects by up to so much, and is for practice, which flies 0.1. Without it they stand where the
  benchmark scores them. No LLM sees those layouts before the one scored run, which is declared
  before it starts and flies each task ten times
  ([the rules](../../docs/guides/robolab/protocol.md)). So until then nobody leaves the flag out.
* **It lists the 120 tasks**, one name a line, in the order of RoboLab's own list. That starts
  nothing, and any Python from 3.11 on can do it:

  ```bash
  cd ~/robolab-run/roboglot
  .venv/bin/python bridge/robolab/run.py --list-tasks --robolab ~/robolab-run/RoboLab
  ```

* **It says what it would do.** `--dry-run-config` prints the run as JSON, RoboLab's commit
  included, and starts nothing either. That takes RoboLab's own Python, so it goes through
  `setup_box.sh python`.

## Rules this folder lives by

* **Nothing here imports Roboglot.** Its dependencies do not belong in RoboLab's Python.
* **No task, object or scene of the benchmark is named here**, in code, comments or prose. A listed
  policy may hold nothing written for one of them, and a name in a comment is where that starts.
* **It ships in the sdist and never in the wheel**, like the other folders of `bridge/`.
