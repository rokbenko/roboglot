# What CaaP 0.1 measured

> [!IMPORTANT]
> **Every figure on this page was measured with CaaP 0.1, in its own harness, on 2 December 2026,
> not through Roboglot.** None has been measured through Roboglot yet. They came from CaaP's own
> simulator, built on MuJoCo, and from CaaP's own backend for the SO-101 arm, and neither came to
> Roboglot.

CaaP, Code as a Policy, had an LLM write one Python program for a task, try it in a simulator and
write it again until it passed. The program it ended with then ran with no LLM call. Version 0.1
did that for one task: pick up a 3 cm cube and put it in a 12 cm bowl
([the task's settings](../../../caap/src/roboglot_caap/so101/config/task_pick_place.yaml)).

Its records came into Roboglot byte for byte, in [`caap/results/`](../../../caap/results/). Every
figure below is read from them, and each names the file it comes from. What of CaaP has come over
is in [the guide](README.md), and what is paused is in [the roadmap](roadmap.md).

## On 50 placements no loop had seen

Measured with CaaP 0.1 in its own simulator on 2 December 2026. Each loop tried the versions its
LLM wrote on placements 0 to 9 of the cube. The program it ended with then ran on placements 100
to 149, which no loop had seen
([CaaP's account](../../../caap/results/simulation/README.md#held-out-placements)).

| Program | On placements 0 to 9 | On placements 100 to 149 | Seconds per success there, the median | Records |
|---|---|---|---|---|
| The baseline, [`seed_policy.py`](../../../caap/policies/seed_policy.py), written outside the loop in which the LLMs wrote theirs | 10 of 10 | 49 of 50 | 14.1 | [0 to 9](../../../caap/results/simulation/held-out/seed_policy-placements-0-9.jsonl), [100 to 149](../../../caap/results/simulation/held-out/seed_policy.jsonl) |
| The program Nemotron 3.5 Super VL's loop ended with, at its default reasoning | 9 of 10 | 45 of 50 | 18.2 | [the loop](../../../caap/results/simulation/nemotron-default-reasoning/20261202-115149-pick_place_bowl/REPORT.md), [100 to 149](../../../caap/results/simulation/held-out/nemotron-default-reasoning.jsonl) |
| The program the same LLM's loop ended with, its reasoning off | 9 of 10 | 41 of 50 | 13.2 | [the loop](../../../caap/results/simulation/nemotron-reasoning-off/20261202-120222-pick_place_bowl/REPORT.md), [100 to 149](../../../caap/results/simulation/held-out/nemotron-reasoning-off.jsonl) |
| The program Claude Sonnet 5.5's loop ended with | 10 of 10 | 45 of 50 | 12.1 | [the loop](../../../caap/results/simulation/claude-sonnet-5.5/20261202-114250-pick_place_bowl/REPORT.md), [100 to 149](../../../caap/results/simulation/held-out/claude-sonnet-5.5.jsonl) |
| The example program in the prompt each loop's LLM was given | 7 of 10 | 38 of 50 | 12.7 | [0 to 9](../../../caap/results/simulation/held-out/prompt-example-placements-0-9.jsonl), [100 to 149](../../../caap/results/simulation/held-out/prompt-example.jsonl), [the file](../../../caap/results/simulation/held-out/prompt-example.py) |

No program called an LLM in any of these episodes.

## The same LLM, used two ways

Measured with CaaP 0.1 in its own simulator on 2 December 2026, on placements 0 to 9, ten episodes
each way. As a live agent the LLM steered the arm a few lines of code at a time, with a fresh
camera picture each turn, for at most 10 turns. As an author it wrote the program its loop ended
with, and the program then ran alone.

| LLM | What steered the arm | Successes | Seconds per success, the median | LLM calls per episode | Records |
|---|---|---|---|---|---|
| Nemotron 3.5 Super VL, default reasoning | the LLM, live | 6 of 10 | 75.4 | 6.9 | [episodes](../../../caap/results/simulation/nemotron-default-reasoning/20261202-120919-agent/episodes.jsonl) |
| | the program its loop ended with | 9 of 10 | 17.6 | 0 | [the loop](../../../caap/results/simulation/nemotron-default-reasoning/20261202-115149-pick_place_bowl/REPORT.md) |
| Nemotron 3.5 Super VL, reasoning off | the LLM, live | 0 of 10 | none | 10 | [episodes](../../../caap/results/simulation/nemotron-reasoning-off/20261202-120648-agent/episodes.jsonl) |
| | the program its loop ended with | 9 of 10 | 13.2 | 0 | [the loop](../../../caap/results/simulation/nemotron-reasoning-off/20261202-120222-pick_place_bowl/REPORT.md) |
| Claude Sonnet 5.5 | the LLM, live | 10 of 10 | 21.1 | 3.7 | [episodes](../../../caap/results/simulation/claude-sonnet-5.5/20261202-122339-agent/episodes.jsonl) |
| | the program its loop ended with | 10 of 10 | 12.3 | 0 | [the loop](../../../caap/results/simulation/claude-sonnet-5.5/20261202-114250-pick_place_bowl/REPORT.md) |

- **A live agent's seconds count its waits for the LLM.** A program's are the arm's motion alone,
  since it calls nothing.
- **A program's ten episodes are the run its loop made of the version it kept.** Each version ran
  once. The loop's record keeps their count and their median, not each episode, since CaaP left
  its event logs out of the records.

## On the arm

Measured with CaaP 0.1 on 2 December 2026, on an SO-101 driven by CaaP's own code for the arm. A
paper ball and a cut-down coffee cup stood in for the cube and the bowl. The ball lay on one taught
spot, so the camera was not used to find it. No LLM was called. Success is the verdict of the
person at the arm, since CaaP's automatic check of the bowl had not been calibrated
([CaaP's account](../../../caap/results/arm/README.md)).

| Program | Speed scale | Successes, every trial counted | Seconds of each success | Records |
|---|---|---|---|---|
| The program Nemotron 3.5 Super VL's loop ended with, its reasoning off, byte for byte as it ran in simulation | 0.65 | 3 of 6 | 15.2, 15.3 and 15.1 | [14:14](../../../caap/results/arm/20261202-141417-real-pick_place_bowl/episodes.jsonl), [14:18](../../../caap/results/arm/20261202-141831-real-pick_place_bowl/episodes.jsonl), [14:22](../../../caap/results/arm/20261202-142226-real-pick_place_bowl/episodes.jsonl) |
| The baseline, from its second run [with its descent and its close made slower](../../../caap/results/arm/calibration/seed_policy_arm.py) for the real table and gripper | 0.3 | 1 of 6 | 25.3 | [every run of the day](../../../caap/results/arm/summary.json) |

- **The speed scale** is the share of 120 degrees a second that CaaP's planner let a joint move
  at ([the arm's settings](../../../caap/results/arm/calibration/so101.yaml)): 78 for Nemotron's
  program and 36 for the baseline.
- **The first two trials of Nemotron's program failed after it had picked the ball up,** and
  CaaP's own README puts that down, most likely, to CaaP's code for the arm. The jaws squash a
  paper ball flatter than a cube, it says, and that code took them to hold nothing, so the program
  let go. The jaw limit was lowered and the ball pressed firmer, with the program unchanged, and
  it then succeeded on 3 of 4.
- **The baseline went first and paid for the setup.** Its six runs include a dry run on an empty
  table, on purpose, and the runs in which a person set the height of the hand. Two of those were
  stopped by the operator, and left no episode in the records.
- **It is one object on one spot, in a handful of trials.** No live agent ran on the arm, so every
  comparison with one is from simulation.

![A phone film of the SO-101 arm on a dark table by a window, with a running clock in the corner that says 1x real time. The arm reaches down, picks a crumpled paper ball off the table, carries it over a cut-down coffee cup and drops it in.](../../assets/caap-arm.gif)

**The film.** CaaP's README describes it as a phone video of the arm running the file Nemotron
wrote, one take, at real speed with a running clock in the picture, and with no LLM call. The one
program of Nemotron's that ran on the arm is the one its loop ended with, its reasoning off, and
nothing in CaaP's repository says which of that program's three successes the film shows.

The film entered CaaP's repository at 14:32 on 2 December 2026, and the version here at 14:43. The
file is CaaP's own `docs/assets/arm.gif` at its commit `733c0ba`, byte for byte
([where it came from](../../assets/README.md)).

## When a program gave up: CaaP's supervisor

Measured with CaaP 0.1 in its own simulator on 2 December 2026, on placements 100 to 149 again. The
program Nemotron 3.5 Super VL's loop ended with, its reasoning off, ran with the same LLM at its
default reasoning behind it as a supervisor. The supervisor took over where the program gave up, a
few lines of code at a time, for at most 8 turns and 180 s
([CaaP's account](../../../caap/results/simulation/README.md#takeovers-by-the-supervisor)).

- **The program alone succeeded on 41 of 50,** and failed on the same placements as in the first
  table.
- **The supervisor took over 9 times and finished 8 of them,** so 49 of 50 episodes ended with the
  cube in the bowl. A takeover never counted as a success of the program.
- **Each takeover began with the program returning failed,** eight times because the gripper had
  closed on nothing and once because a lift was refused. The one the supervisor did not finish ran
  out of its time.

Every episode is in [`supervisor/episodes.jsonl`](../../../caap/results/simulation/supervisor/episodes.jsonl),
and every takeover, turn by turn, in
[`takeovers.md`](../../../caap/results/simulation/supervisor/takeovers.md).

## With no example of this task in the prompt

Measured with CaaP 0.1 in its own simulator on 2 December 2026. Each loop above showed its LLM an
example program for this very task, which alone succeeds on 38 of 50. Five more loops ran with an
example for another task in its place: hover over the bowl, touch nothing, go home
([the change to the prompt](../../../caap/results/simulation/other-task-example/prompt.patch)).
They ran only the loop's first phase, so their programs were not made faster.

| Loop | Versions written | On placements 0 to 9 | On placements 100 to 149 | Records |
|---|---|---|---|---|
| Claude Sonnet 5.5 | 2 | 10 of 10 | 49 of 50 | [the loop](../../../caap/results/simulation/other-task-example/claude/REPORT.md), [100 to 149](../../../caap/results/simulation/held-out/other-task-example-claude.jsonl) |
| Nemotron 3.5 Super VL, reasoning off, the first | 12 | 0 of 10, with every version | | [the loop](../../../caap/results/simulation/other-task-example/nemotron-off-1/REPORT.md) |
| Nemotron 3.5 Super VL, reasoning off, the second | 5 | 9 of 10 | 41 of 50 | [the loop](../../../caap/results/simulation/other-task-example/nemotron-off-2/REPORT.md), [100 to 149](../../../caap/results/simulation/held-out/other-task-example-nemotron-off-2.jsonl) |
| Nemotron 3.5 Super VL, reasoning off, the third | 5 | 9 of 10 | 41 of 50 | [the loop](../../../caap/results/simulation/other-task-example/nemotron-off-3/REPORT.md), [100 to 149](../../../caap/results/simulation/held-out/other-task-example-nemotron-off-3.jsonl) |
| Nemotron 3.5 Super VL, default reasoning | 12 | 0 of 10, with every version | | [the loop](../../../caap/results/simulation/other-task-example/nemotron-default/REPORT.md) |

## How to read these figures

- **One loop per program.** An LLM writes something different every time, so a second loop would
  give other programs and other numbers.
- **Simulation, except on the arm,** where the trials are few, with one object on one spot.
- **Ten placements are few.** A program that passed 9 of 10 can pass about 80 per cent of new
  placements: the one Nemotron's loop ended with, its reasoning off, passed 9 of 10 and then 41 of
  50.
- **Nemotron's loop at its default reasoning ended with a version from the loop's fallback,** which
  keeps the code of one of the LLM's own earlier versions and lets it change only the numbers in
  its `PARAMS`.
  [`policy_v10.py`](../../../caap/results/simulation/nemotron-default-reasoning/20261202-115149-pick_place_bowl/policy_v10.py)
  is
  [`policy_v3.py`](../../../caap/results/simulation/nemotron-default-reasoning/20261202-115149-pick_place_bowl/policy_v3.py)
  with `lift_z` and `t_approach` changed.
- **One record says less than the others.** For the seconds of the successes of Nemotron's program
  on the arm, the totals in `summary.json` list only 15.1, where its list of runs and the episodes
  give 15.2, 15.3 and 15.1. CaaP's script that wrote the totals counted a run's seconds only when
  every trial of that run had succeeded.
