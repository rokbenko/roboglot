# ADR-0081: CaaP joins Roboglot as a tenth package, and a program reaches the arm as a policy

**Status:** accepted, amended · **Date:** 2026-12-17 · Follows [ADR-0037](0037-adapters-are-their-own-packages.md) (a package of its own in the one workspace) and [ADR-0048](0048-policies-are-the-arms-executor.md) (what drives the arm for a segment is served to it from a process that is not the arm's) · Not yet implemented: stage 1 of the merge brings the package, stage 2 the policy server's `program:` kind, and stage 3 the loop that writes programs and the README's section · The test bench is [ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md), the arm's chain [ADR-0083](0083-the-arms-chain-is-a-table-of-numbers-and-its-description-stays-out.md) and code an LLM wrote [ADR-0084](0084-code-an-llm-wrote-runs-only-in-a-sandboxed-child.md)

**Amended 2026-12-17, later the same day:** Rok cut the merge to one goal: a person writes a
Python program for a task, and Roboglot runs it on the SO-101. Built now: the package, the
sandbox, the runner and the skills, a dry run of a program over a simulated arm
([ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md)), programs on
the policy server, the arm's cell, a guide and a short README section. The policy kind is
`program:PATH`, one file or a folder of them, where the instruction names a folder's file, and the
server serves a file only after the same file, by its hash, passed a dry run for that arm's cell.
Paused with the benchmarks, and kept below as the design they return to: stage 3's loop in which an
LLM writes programs and its commands, CaaP's camera detector (`perception.py`), a verb of a
program's own, wire version 2, task files at `glot: 5` and the README's full section. Until a
detector returns, `look()` and `detect_cube()` answer from a named spot in the arm's cell. A
roadmap file beside the guide will say what each paused part needs, and a results page beside it
carries CaaP 0.1's figures and the GIF of the arm now, not from stage 3, under the GIF's own
exemption below. The README's short section shows no figure and links to both pages.

## Context

CaaP, Code as a Policy, is a project of its own, at version 0.1.0 and its commit `733c0ba`. An LLM
writes a program for a task, the program runs in CaaP's simulator, the LLM is shown what failed and
writes it again, and the program it ends with runs on the arm with no LLM call. A program reaches
the arm only through skills: 18 of them in CaaP 0.1, among them `look`, `detect_cube`, `move_to`
and `close_gripper` (`caap/skills.py` there).

Its records are of 2 December 2026 (`results/` there). In its simulator, on 50 placements of the
cube that no loop had seen, CaaP's seed program, written outside the loop, succeeded on 49. The
programs three loops ended with succeeded on 45 with Nemotron 3.5 Super VL at its default
reasoning, on 41 with that LLM's reasoning off and on 45 with Claude Sonnet 5.5. The same folder
holds every run of `caap real run` on the SO-101 that day, the failed ones too.

Roboglot drives the same arm through LeRobot. Its policy server, `roboglot policy serve`, serves a
checkpoint named `REPO@REVISION` or a scripted policy named `scripted:NAME`, and refuses anything
else. The arm's process plays what it serves for one segment of `pick` or `manipulate` at a time,
under the arm's step cap ([ADR-0048](0048-policies-are-the-arms-executor.md)).

CaaP's own plan proposed joining Roboglot, a research report checked that plan against this tree,
and on 2026-12-17 Rok approved that report as the plan and decided how. This record holds those
decisions on the package, on how a program reaches the arm, on the history, the speed, CaaP's
results and the README.
[ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md) holds the test
bench, [ADR-0083](0083-the-arms-chain-is-a-table-of-numbers-and-its-description-stays-out.md) the
arm's chain and [ADR-0084](0084-code-an-llm-wrote-runs-only-in-a-sandboxed-child.md) code an LLM
wrote. None of it is built yet.

## Decision

**A tenth package, beside the adapters and not one of them.** CaaP joins the workspace as
`roboglot-caap`, imported as `roboglot_caap`, in `caap/` at the root, with its code in
`caap/src/roboglot_caap/`. It has three subpackages:

- `runner/`: the sandbox, the process that hosts a program, the pack, and the program runner
- `so101/`: the arm's skills, its kinematics, perception and the test bench
- `write/`: the loop that writes a program, tests it and revises it.

It declares no entry point in `roboglot.adapters` and sits in no catalogue, so it is not an
adapter. `adapters/<name>/` stays one robot's distribution, as CONTRIBUTING.md says, and
`tests/test_workspace.py` holds that by asking every package there for its entry point. Roboglot
ships nine distributions ([ADR-0037](0037-adapters-are-their-own-packages.md)'s note of
2026-12-15), and this is the tenth.

**Who imports whom.** `roboglot_caap` imports the core and the arm's package, `roboglot_lerobot`.
The core imports it only inside its own `caap` command group, lazily, and nowhere else: the plan
Rok approved puts `roboglot caap write` and `roboglot caap report` in the core's command line as a
group that imports the package only when one of them runs, the way the core's command line imports
the arm's policy server only when a `roboglot policy` command runs. The arm's policy server will
import it by its fixed name only when it is asked to serve a program.

The seams `roboglot_caap` uses on the arm's side, the real backend's constructor, the fake
follower and the mock's clock, are internal modules, which any release may change (RELEASING.md).
Whether `roboglot-caap` pins the arm's package to one version or those seams become public is not
decided here.

**Nothing Roboglot already has is built twice.** CaaP's own real backend, its safety checks, its
live agent and its supervisor, its LLM client, its screens, its command line and its records stay
behind, and Roboglot's stand in their place: the arm's real backend, the executor and the policy
loop's guards, the pilot, the providers, the log, the command line and the run's records. A
program reaches the arm through Roboglot's real backend and its policy loop, and the loop that
writes programs asks its LLM through Roboglot's providers. What crosses is what Roboglot has
nothing for: the sandbox and its host, the kinematics, the skills, the placements, attach rule and
judge of CaaP's simulator, perception, the loop that writes programs and the report it writes.

**A program is served as a policy.** From stage 2, `roboglot policy serve --policy program:PACK`
serves one, beside `REPO@REVISION` and `scripted:NAME`. One object runs it, the program runner. As
the plan Rok approved draws it, the runner is a `PolicyRunner` that hosts the skills and the
sandboxed child of the server that the program runs in
([ADR-0084](0084-code-an-llm-wrote-runs-only-in-a-sandboxed-child.md)). Neither the runner nor the
program ever runs in the arm's own process, the one that owns its serial bus, which ADR-0048 keeps
every checkpoint out of.

**Wire version 1 stays, and a program runs under `manipulate` first.** A reply on version 1 can
say that a policy has nothing more to do, by carrying no chunk, and a runner that raises ends the
segment `error` with its reason. `manipulate` is ok on three endings, `time`, `chunks` and
`stall`, and never says that the task was done (`RAN` in the arm's `verbs.py`). So a program that
stopped halfway can end a segment that is ok, and the runner keeps its own record of how each
episode ended. That record, not the segment's ending, says whether a program did its task.

**What comes later.** A verb of a program's own, wire version 2, task files at `glot: 5` and the
cascade come later. The verb is a third name the core knows beside `pick` and `manipulate`, so it
changes ADR-0048, and it is not `perform`, which ToddlerBot's adapter registers. Version 2 would
break every server and endpoint in use, since each message refuses a field it does not name and a
client refuses any other version. The cascade, in CaaP's plan, gives a task to a program, a learned
policy and the pilot in turn, the cheapest first.

**History: a plain copy.** CaaP's files enter as a plain copy, in a commit that names CaaP's
commit `733c0ba`, and not as an import of CaaP's history. `main` keeps its one root, `git blame`
on a copied line stops at that commit, and the history before it stays in CaaP's own repository.

**Speed: a program declares its rate.** A program declares the rate it is sent at, and 10 sends
a second is the default, because it is the only rate with a figure measured on this arm: in
[E114](../examples/lerobot/e114/README.md) the pan ran at 30 degrees a second at 9.2 sends a
second, 3.3 of the 5 degrees a send allowed. How fast each joint moves at 10 sends a second is to
be measured in an arm session of Rok's.

**The arm's cap does not change.** It is counted from each reading, and in a policy's segment it
is 5 degrees a send at 10 sends a second and 1 at 50, a ceiling of 50 degrees a second at any rate
(`MAX_STEP_DEG` in the arm's `real.py`, `speed_cap` in its policy loop).

**CaaP's results are supporting evidence, never the headline.** Roboglot is the communication
layer [ADR-0080](0080-roboglot-is-the-communication-layer-between-people-and-robots.md) names. It
is never pitched as a benchmark: the page on why the Robot Passport exists lists a benchmark among
what the passport is not ([why.md](../passport/why.md#what-it-is-not)), and Rok's rule, as the plan
approved on 17 December records it, keeps benchmarks to supporting evidence at most. From
stage 3, CaaP's results appear in Roboglot's README as supporting evidence, in a section of their
own. The GIF of the arm in CaaP's README, 7.6 MB (7,571,211 bytes), keeps its size: stage 3 adds
it under a second exemption from the 2,048 KB cap, written down with its own reason and its own
number, as the README's hero has its own.

**CaaP's `results/` lands as it is.** Its 146 files, 1,770,722 bytes at `733c0ba`, land at
`caap/results/` byte for byte, as the evidence behind CaaP's numbers: measured with CaaP 0.1, in
its own harness, on 2 December 2026. No wheel and no sdist carries them.

**The words.** Each keeps one meaning:

- **Pilot:** the LLM in the loop, as ADR-0080 has it. A pilot calls verbs.
- **Verb:** what a pilot calls, with Roboglot's rules around it: the task file's allow-list, the
  confirm gate and the budget. `manipulate` is one.
- **Skill:** a function a program calls, such as `look`, `move_to` or `close_gripper`. A program
  calls skills and no verb.
- **Program:** a frozen file of code whose only way to the arm is the skills. The write loop
  produces one, and CaaP's seed program is one written outside the loop. It travels in a pack,
  named by its hash.
- **Policy:** what a policy server serves and the arm plays for a segment. It is a role, not a kind
  of file: a learned checkpoint or a scripted policy today, and a program from stage 2. Said alone,
  it keeps Roboglot's meaning, a learned one.

One thing has two roles. A program that runs alone is the policy for its task, which is what Code
as a Policy says. Once a program has a verb of its own, the same program called by a pilot is one
of that pilot's verbs, as [ADR-0003](0003-three-loops.md) says of learned verbs: things the LLM
calls, not things it is. So the pilot calls verbs, a program calls skills, and nobody calls a
policy: a policy is served.

## What was not chosen

- **A package under `adapters/`.** The workspace's test would make it declare a robot's entry
  point, and it is no robot.
- **A folder in the core.** The bench needs MuJoCo, and the package holds the sandbox that runs
  code an LLM wrote. In a package of its own, a person who wants neither gets neither.
- **An import of CaaP's history.** Filtered to the files that cross, it would bring a second root
  to `main`, land the files outside this layout unless they were renamed, and collide on
  `tests/conftest.py`.
- **A program's own verb, or wire version 2, before anything else.** Version 2 breaks every server
  and endpoint in use, and `manipulate` can carry a program, with the runner's record beside it.
- **CaaP's 50 sends a second as the default.** At that rate the arm's cap is 1 degree a send, and
  nothing has measured whether a loaded joint of this arm holds a goal that leads it by so little.
- **A higher cap for programs.** `ROBOGLOT_LEROBOT_MAX_STEP_DEG` from the shell loosens every
  verb's cap as well, and a rule of its own for policies would be a safety change in the arm's
  package, with a record of its own.

## Consequences

- Until stage 2 the policy server refuses `program:` as it refuses any other name it does not
  know: it takes `REPO@REVISION` or `scripted:NAME`.
- Every place that counts nine packages, or takes `adapters/*` for the whole workspace, changes in
  stage 1.
- CaaP's numbers stay what they were measured with, CaaP 0.1 in its own harness. What the bench
  measures is its own, and is held to them first
  ([ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md)).
- `manipulate` says ok for a program that stalled or ran out of time. Until a program has a verb of
  its own, the runner's record is where to read how its episode ended.
- The decisions here are Rok's, made on 2026-12-17 or in the plan approved that day, and are
  Rok's to change.
