# CaaP roadmap and status

The state of CaaP in Roboglot, and the work that is paused, in one place so that it can be picked
up again. This page takes the place of the roadmap in CaaP's own repository. That repository was
archived on 18 December 2026, at the tag `caap-0.1` on its commit `733c0ba`, where its code still
runs.

> [!WARNING]
> Figures for other systems on this page were read from their public pages and papers before
> 17 December 2026, Robocurve's on 10 December and Midcentury's on 14 December, some of them
> through summaries, and RoboLab's leaderboard again on 22 December. They are targets to check,
> not results of ours. Check each against its source before quoting it anywhere.

## Status

On 17 December 2026, at the owner's word, the work was cut to one goal: a person writes a Python
program for a task, and Roboglot runs it on the SO-101 arm. That goal comes over a part at a time,
and the table says how far each part has got. Everything from "Three systems" to "Engineering that
waits" is paused, and none of the work it plans is built, but for one item of the ladder's:
RoboLab's arm is a Roboglot robot, in [a package of its own](../robolab/README.md) that is no part
of CaaP.

| Part | Built in Roboglot | Tested without an arm | Run on the arm |
|---|---|---|---|
| The package `roboglot-caap`, installed with `roboglot[caap]` | yes | yes: built and checked with the workspace's other packages | does not apply |
| The arm's chain as a table of numbers, and the planner over it | yes: `so101/chain.py` and `so101/kinematics.py` | yes: the chain held to MuJoCo's answers and the planner to CaaP's own, both read from committed files | no |
| The sandbox a program runs in | yes, from CaaP 0.1 | on Windows, with CaaP's red-team suite. On Linux and macOS the host refuses to start a program, and a test shows it | does not apply |
| The skills a program calls, and the runner that plays a program as a policy | yes: the skills from CaaP 0.1, reworked for Roboglot's loop, and `runner/program.py` | yes, over the dry run's simulated arm: through the sandbox on Windows, and with a stand-in for it on every system | no |
| The dry run of a program | yes: `so101/dryrun/`, the arm's real backend over a simulated follower, with CaaP's placements, draws, attach rule and judge, and no physics engine | yes: CaaP's seed program ends as CaaP recorded on placements 100, 104, 126 and 139, on Windows, where the sandbox runs it, and the world's detections match those captured from CaaP's simulator | does not apply |
| A program served by `roboglot policy serve --policy program:PATH` | yes: `served.py`, for one arm. Each program is read once and named by its sha256, served only after a pass of `roboglot caap check` on that arm's cell, with the cell's senses, and run by the instruction that names it | yes: on Windows, through the real server, client and loop to the suite's fake arm, from the program's check to the server's line on how it ended. Its refusals on every system | no |
| The cell: an arm's poses, spots, travel and speeds | yes: `cell/`, with `roboglot caap cell new` and `show`. The skills take every value from it, and none from CaaP's simulator | yes: on test cells, each value refused where it is left out or wrong, and the chain's places and the fit of the offsets checked | no: no cell has been measured on the arm |
| A program checked on the cell before the arm, with `roboglot caap check` | yes: `check.py`, over the dry run's world built from the cell, and the record of passes that serving a program reads | yes: on test cells, through the sandbox on Windows. CaaP's seed program passes on one whose arm and jaws go as fast as the step cap allows | does not apply |
| A person's way from an empty cell to a run on the arm | yes: [the guide's walk-through](README.md#a-program-on-the-arm-step-by-step), with its two programs in `caap/examples/`, one of them CaaP's seed program as it ran on the arm | yes: on Windows, the guide's commands as it gives them from `roboglot caap cell new` on, on a test cell in place of one measured at the arm, with the dry run's simulated arm in the arm's place and the server in a process of its own. Each output the guide quotes is held to what its command printed | no |
| The loop in which an LLM writes, tests and revises a program | no | no | no |
| The comparison with CaaP's simulator | no | no | does not apply |
| A camera finding the object | no | no | no |
| The three systems in one run | no | no | no |

Each branch of the merge updates its row when it lands, so the table says what the version you
read holds. "Run on the arm" means through Roboglot, and it stays "no" until a program has run
there and its record is in the repository. CaaP 0.1's own runs on the arm, before the merge, are
in [results.md](results.md#on-the-arm).

## What CaaP is

An LLM writes one Python program for a task, tests it and revises it. The program it ends with
runs on the arm with no LLM call. A program reaches the arm only through skills, such as `look`,
`move_to` and `close_gripper`.

CaaP 0.1 did this for one task, a cube into a bowl, in its own repository. Its records are in
[`caap/results/`](../../../caap/results/), and [results.md](results.md) reads them. All of them
were measured with CaaP 0.1 in its own harness on 2 December 2026:

- **In simulation, on 50 placements no loop had seen:** CaaP's seed program, the baseline, written
  outside the loop in which the LLMs wrote theirs, succeeded on 49. The programs three loops ended
  with succeeded on 45 (Nemotron 3.5 Super VL, default reasoning), 41 (the same LLM, reasoning
  off) and 45 (Claude Sonnet 5.5).
- **The same LLM, used both ways, ten simulated episodes each:** Nemotron 3.5 Super VL at its
  default reasoning took 75.4 s per success as a live agent and 17.6 s as the program it wrote.
- **On the physical arm:** 3 of 6 trials for the program Nemotron's loop ended with, its reasoning
  off, with a paper ball on one taught spot. The camera was not used to find it.

None of these figures has been measured through Roboglot yet.

## Three systems

The plan is one run that can use three kinds of control, the cheapest first. They are the three
systems of [Roboglot's README](../../../README.md#the-three-systems), where System 0 is a program,
System 1 a learned policy and System 2 the pilot LLM.

| | System 0: program | System 1: policy | System 2: pilot |
|---|---|---|---|
| What it is | a frozen Python file that passed its tests on the arm's backend over a simulated follower, written by an LLM in this plan and by a person today | a learned policy, such as ACT, SmolVLA, pi0.5 or GR00T | an LLM that picks one tool call per turn |
| LLM calls per task | 0 | none, but one inference per chunk of motion, on a GPU | about ten in the run in Roboglot's README |
| Good at | the tasks it was built for: fast and repeatable | contact and motion it was trained on | new tasks, planning, judging |
| In Roboglot today | present for a program a person writes, served to the arm after its check, never run on a real arm. No loop writes one | present, never run on a real arm | present, run on a real SO-101 |

- **The cheapest system that claims the task goes first,** and a system hands up only on evidence: a
  program that returns failed, a check that fails, or a person's verdict.
- **A hand-over never counts as a success of the system below.**
- **The second time is free.** After the pilot solves a task, that run becomes a program.
- **Stops are final.** Nobody continues after an abort, the kill switch or a guard.

## The ladder

"CaaP 0.2" to "CaaP 1" name results, not releases of Roboglot. The plan gave each about four
weeks. The dates are gone with the pause, and the gates stay.

| Result | Benchmark gate | What it needs in Roboglot |
|---|---|---|
| CaaP 0.2 | CaP-Gym robosuite with a program alone: above 44.6%, target 80%. A frozen program as a policy in Inspect Robots, run on our SO-101. On the arm, the cube found by the camera on ten spots that were never taught | the write loop, the comparison with CaaP's simulator, a verb for a program, gate 1 |
| CaaP 0.4 | RoboDojo-RC Tier 1 above the best learned policy on its board, at $0 per attempt, if Robocurve gives access. Otherwise RoboLab-120 above 42.9% with open LLMs at run time | the three systems in one run, wire version 2, task files at `glot: 5`, the skills as the pilot's tools, gate 2, benchmark robots as Roboglot robots, as [RoboLab's arm](../robolab/README.md) is now, hunt and repair |
| CaaP 0.6 | RoboLab-120 above 61.0%. A skill library built by a closed LLM against one built by an open LLM | System 1 joins, real failures replayed over the simulated follower, a learned correction of the arm's error, skills that follow a moving object |
| CaaP 0.8 | a LoRA adapter for Nemotron, trained on the programs' own successes and repairs, beats stock Nemotron | on the SO-101: the three systems against a learned policy alone and a pilot alone, six tasks, ten trials each |
| CaaP 1 | RoboLab-120 at 80% or more over 3,000 episodes, LIBERO-PRO at 90%, robosuite at 95% | every row reproduces with one command |

A gate has two parts where a benchmark allows it: the score, and the lower end of its 95% interval
above the figure it is compared with.

## The benchmarks

### RoboDojo-RC Tier 1, the main target

Robocurve runs six tabletop tasks, 20 attempts each, on real two-arm I2RT YAM robots, and
publishes every run with its log and video. Read on 10 December 2026:

| Who steers | Best on the board | Score | Cost per attempt | Minutes per attempt |
|---|---|---|---|---|
| A coding agent, calling its LLM during the attempt | Codex with GPT-6.2 Astra | 97.3% | $9.46 | 5.6 |
| A learned policy | Waddle-1 | 81.4% | $2.46 | 7.4 |
| An LLM, one move per call | GPT-6.2 Astra | 65.7% | $10.51 | 2.7 |
| A frozen program, no LLM | nobody yet | | $0 | |

- **Why this one.** It is the one board where LLM vendors and the makers of learned policies stand
  side by side on a real robot, with dollars and minutes per attempt. Nobody there has run code
  that was written once and then runs with no LLM.
- **The gate:** above the best learned policy's score over the 120 attempts, at $0 per attempt.
  The stretch is the coding agents' mean, 92.0%.
- **What stands in the way.** There is no public way to submit. The robot has two YAM arms and
  three cameras, so the skills need its kinematics and two-arm moves. A program needs practice
  attempts before it is frozen, and a row for it must say so. Inspect Robots drives real robots
  on Linux only.
- **What needs no permission:** a frozen program as a policy in Inspect Robots, their open
  harness, as a plugin that would live in `bridge/inspect/`. Then the cube program runs on our
  SO-101 with a log in the form of every run on their board.

### Benchmarks we can run ourselves

| Benchmark | Best system that writes programs | Learned policies | Our gate |
|---|---|---|---|
| CaP-Gym robosuite, 7 tasks, 700 episodes | AMP1 100%, HarnessPAI 96.3%, RoboAuto 90.6%, ASPIRE 81%, CaAP 65.7%, CaP-Agent0 44.6%. Programs written by people: 82.6% | not reported | CaaP 0.2: above 44.6%, target 80%. CaaP 1: 95% |
| CaP-Gym LIBERO-PRO, 60 tasks, 3,000 episodes | ASPIRE 99%, HarnessPAI 96.5%, AMP1 95.2%, RoboAuto 89.1%, CaAP 73.1% | pi0.5: 13 to 35%, depending on the paper | CaaP 1: 90% |
| RoboLab-120 | AMP1 86.0% on the leaderboard. The best open LLM in AMP1's harness: 64.9% | CamUVA-Cosmos3-Nano 66.8%, TG-WGI-RSI 61.0%, FLUX 3 Action 42.9%, pi0.5 28.0% | CaaP 0.4: above 42.9%. CaaP 0.6: above 61.0%. CaaP 1: 80% |

Each paper used its own protocol, so these columns do not compare one to one.

- **CaP-Gym** needs a Linux machine with a 24 GB GPU and CaP-X at a pinned commit, whose programs
  written by people must reproduce on all seven tasks first.
- **RoboLab-120** runs in Isaac Sim, and recommends an NVIDIA RTX card with 48 GB or more. Its
  arm takes 15 actions a second, as joint targets, which is the shape of Roboglot's policy wire,
  or as absolute poses of the gripper. This is read in its source, at `364f1b88`.
- **An LLM can fly RoboLab's arm from Roboglot,** one tool call at a time, through
  [`roboglot-robolab`](../robolab/README.md). Nothing of it has run on RoboLab's simulator, so it
  has no score there, and it is not CaaP: a program or a learned policy on that arm is still to
  build.
- **RoboLab's board has moved since these gates were set.** On 22 December 2026 its first place
  was silos-0's, at 89.2%: an LLM that calls tools and writes no program. The gates stay as they
  were set.

### RoboDeploy-0, later

Midcentury published it on 14 December 2026: five jobs its deployment partners want automated, on
the same two YAM arms as Robocurve's station. As read that day, the best system finishes 48%, no
learned policy finishes a task, and nobody has tried a frozen program.

- **Why it suits a program.** Three of the five tasks are measuring and timing: jars on a moving
  belt, bolts by length, cups on a turntable. And it measures what thinking costs: its LLM agents
  finish the belt task less often when the world does not wait for them.
- **Why it is not first.** It has no way in yet. Two tasks move, and a program is blind between
  two looks today. Two tasks are contact work.
- **The gate, when it opens:** above 48% on the robot. Not before CaaP 0.6.

### Others, as side results

- **DataCenterBench Tier 1** (Robocurve): ten single steps from data-centre manuals, on the same
  station. A second target after RoboDojo-RC Tier 1.
- **Six Easy Tasks** (Robocurve): too dexterous for a program today. A first score above zero
  would take all three systems.
- **The original RoboDojo,** in simulation: a place to compare programs with learned policies
  without anyone's permission.

## How the numbers stay honest

- **Placements used for practice never overlap those reported.** CaP-Gym uses ASPIRE's splits.
  RoboLab practises only on randomised layouts and reports on the official scenes.
- **No ground truth for any system.** The benchmark's verdict goes to the evaluation's runner only.
- **The three systems in one run are one episode,** with success, seconds, dollars, LLM calls and
  each system's share.
- **Zero LLM calls means that no LLM is called.** A small detector may run on the machine, and
  every table says so.
- **Every row names** who wrote the program, the LLM in each role, the Roboglot version, the
  number of episodes, the Wilson 95% interval, and what left the machine.
- **Rows are reported apart:** a program alone, a pilot alone, the three systems together, and a
  learned policy alone as a reference.
- **Two tracks, never mixed in one row.** In one, a closed LLM writes the programs and the skill
  library, and open LLMs run them. In the other, everything is open. Weights are trained on a
  closed LLM's output only after a legal check of its provider's terms.
- **Every published row is one command,** and every episode behind it is public.

## How a program keeps improving

A frozen program is software, so it can improve the way software does. The plan after the first
benchmark gate is a loop of five steps:

1. **Sweep.** Ask the planner about the whole area the task declares, before any episode. The
   planner answers without moving anything.
2. **Hunt.** Over the simulated follower, search for the scenes where the program fails, and save
   each as a test.
3. **Repair.** The LLM gets the failing scenes and writes a patch. The patch must pass every test
   ever saved for the task, then a new hunt, then placements nothing has seen.
4. **Envelope.** The program's card records what its tests covered. At run time, a scene outside
   it is handed up before anything moves.
5. **Replay.** Every real failure is rebuilt over the simulated follower. If it fails the same way
   there, the scene is a permanent test. If not, the simulated world is wrong and is corrected.

Rules the loop keeps: nothing on a robot changes by itself, a fix counts only on placements it
never saw, a repair must beat a file written anew, and a patch may not name a test.

Learning has three small places in it: an optimiser for a program's numbers, a learned correction
of the arm's and the camera's error, and the programs' episodes as training data for a learned
policy. Reinforcement learning waits for contact tasks that code cannot do.

## Engineering that waits

| Part | What it is | Where it stands |
|---|---|---|
| The write loop | an LLM writes a program, the arm's backend over a simulated follower tries it, the LLM revises it, the last one is frozen. `roboglot caap write` and `roboglot caap report` | not ported. CaaP at `733c0ba`: `orchestrator.py`, `prompts.py`, `run_session.py`, `gate.py`, `params.py`, `loop_types.py`, `report.py` |
| The comparison with CaaP's simulator | the arm's real backend over a simulated follower, with MuJoCo for a released cube's fall. CaaP 0.1's four frozen programs on 50 held-out placements each, with at most 2 of 50 verdicts differing per program | designed in [ADR-0082](../../adr/0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md), not built. CaaP's simulator reproduces all 200 of its records, so they are a stable reference |
| Caps on Linux and macOS | the sandbox's limits on memory and CPU time, proven on CI. Whether macOS can hold a memory cap is unchecked | [ADR-0084](../../adr/0084-code-an-llm-wrote-runs-only-in-a-sandboxed-child.md). Until then a program runs on Windows only |
| The camera finds the object | CaaP's cube detector, and the calibration of the wrist camera. It has never found an object on the physical arm | not ported. CaaP at `733c0ba`: `perception.py` |
| A verb for a program | a program runs as one `manipulate` segment, for as long as its task file's `policy.segment_s` allows: 60 s at most, and 10 s where no task file says. `manipulate` is ok when a segment stalls or runs out of time, so the segment's ending cannot say how a program ended, and only the runner's own record can. `perform` is taken | [ADR-0081](../../adr/0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md) |
| Gate 1 | the same program, by hash, on the same arm on the same day, through CaaP's own path and through Roboglot | needs the verb first |
| The three systems in one run | wire version 2, task files at `glot: 5`, the skills as the pilot's tools, a second policy server per run, records per system | not designed in detail |
| Gate 2 | Roboglot's pilot, given the skills as tools, finishes failed episodes as often as [CaaP's supervisor did](results.md#when-a-program-gave-up-caaps-supervisor) | needs a simulated follower whose world outlives a segment |
| Self-contact | CaaP's planner never checks the arm against itself. Near the base, the wrist camera's mount can meet the shoulder | [ADR-0082](../../adr/0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md). The planner keeps every waypoint inside the cell's box, whose template says that x is safe from 0.19 m. Nothing checks the arm against itself yet |
| Speed | through Roboglot the arm reaches about 30 degrees a second. CaaP's planner allowed 60 by default, and 36 and 78 in its runs on the arm. A faster rule for programs is a safety change with a record of its own | measure first |
| A server names its arm's cell, and the arm's client refuses a server that names another arm's, when a second arm is registered | a program server is started for one arm, and each line of what it loaded names the arm whose cell its program passed on. The server cannot see which arm connects, and the arm's client checks none of it, so another arm's run pointed at the server is not refused | not built. It costs a safety change in the arm's package with a record of its own, and one `loaded` entry |

## CaaP 0.1's own roadmap

CaaP's README ended with six items, at its commit `733c0ba`. Each is here in its words, with where
it stands on this page.

| CaaP 0.1's roadmap | Where it stands here |
|---|---|
| "The whole comparison on the physical arm, the live agent too, with the camera finding the object." | The program's side is gate 1 and "The camera finds the object", in [Engineering that waits](#engineering-that-waits). The live agent on the arm is new |
| "A stricter gate with more placements, and held-out placements in every report." | New, and close to the first point of [How the numbers stay honest](#how-the-numbers-stay-honest) |
| "The supervisor's diagnosis as feedback for the next version of the policy, so the same rescue is never needed twice." | New, and close to Repair in [How a program keeps improving](#how-a-program-keeps-improving) and to "the second time is free" in [Three systems](#three-systems) |
| "A vision-language-action model as the supervisor." | New. [CaaP's supervisor](results.md#when-a-program-gave-up-caaps-supervisor) took over where a program gave up, and System 1 in [Three systems](#three-systems) is not that role |
| "A second and a third task, to find out how much of the loop really carries over." | New |
| "RoboLab-120 with a held-out protocol, once its public leaderboard accepts submissions again." | In [the ladder](#the-ladder) and [How the numbers stay honest](#how-the-numbers-stay-honest) already. The leaderboard's page linked a form for submissions on 22 December 2026 |

## Picking it up again

1. Read this page, then
   [ADR-0081](../../adr/0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md)
   to [ADR-0084](../../adr/0084-code-an-llm-wrote-runs-only-in-a-sandboxed-child.md), then
   [the guide](README.md).
2. CaaP's repository holds the code that did not cross, at the tag `caap-0.1` on its commit
   `733c0ba`, and it still runs from there. The repository was archived on 18 December 2026,
   before the first run of a program on the arm through Roboglot. Its one commit after the tag
   puts a notice at the top of its README that points here.
3. Build the comparison with CaaP's simulator first. The write loop needs it, and so does every
   later step.
4. Then the write loop, the verb for a program, and gate 1 on the arm.
5. Then the ladder, from CaaP 0.2.

## Sources

- AMP1: https://apple-aiml-research.github.io/ml-amp/ , https://arxiv.org/abs/2611.09892
- RoboLab: https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html?family=all ,
  read again on 22 December 2026, and https://github.com/NVLabs/RoboLab , read at `364f1b88`
- CaP-X and CaP-Gym: https://arxiv.org/abs/2603.22435 , https://github.com/capgym/cap-x
- Systems that write programs: ASPIRE https://arxiv.org/abs/2607.00272 , HarnessPAI
  https://arxiv.org/abs/2609.29166 , RoboAuto https://arxiv.org/abs/2610.36533 , CaAP
  https://arxiv.org/abs/2611.40563
- Robocurve, read on 10 December 2026: https://robocurve.org ,
  https://github.com/robocurve/inspect-robots , https://github.com/robocurve/robodojo-rc ,
  https://robocurve.org/datacenterbench/ , https://robocurve.org/blog/six-easy-tasks/
- Midcentury, read on 14 December 2026: https://www.midcentury.xyz/blog/robodeploy-0
- FLUX 3 Action: https://bfl.ai/blog/flux-3-action . RoboDojo: https://arxiv.org/abs/2607.04434
- How programs improve: a survey https://arxiv.org/abs/2608.01851 , a review of self-improvement
  https://arxiv.org/abs/2610.29677 , ReSkill https://arxiv.org/abs/2611.10510 , F4R
  https://arxiv.org/abs/2609.35575 , Code-as-Monitor https://arxiv.org/abs/2412.04455
