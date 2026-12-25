# ADR-0085: A benchmark's simulated arm joins outside the catalogue, and Claude Code flies it over MCP

**Status:** accepted · **Date:** 2026-12-21 · Follows [ADR-0037](0037-adapters-are-their-own-packages.md) (an adapter is a package of its own, found by its entry point), [ADR-0009](0009-mcp-sdk-v2-core-dependency.md) (the MCP server is in the core) and [ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md) (a package beside the adapters that is none of Roboglot's robots) · Answers the removal of 2026-11-15, whose notes stand in [ADR-0047](0047-the-arms-simulator-runs-the-real-backend.md) and [ADR-0076](0076-every-backend-has-a-tier-and-bound-code-names-its-owner.md) · Nothing in it has run on RoboLab's simulator · Documented in [docs/guides/robolab/README.md](../guides/robolab/README.md)

## Context

[RoboLab-120](https://github.com/NVLabs/RoboLab) is NVIDIA's benchmark of 120 tasks that a
simulated DROID Franka, a seven-joint arm with a two-finger gripper, does at a table. It runs in
Isaac Sim, the simulator judges each episode, and a public leaderboard lists the results. Everything
this record says of RoboLab was read in its source at `364f1b88`, version 0.3.3, and none of it was
run.

In Roboglot an LLM is the pilot: it calls a robot's verbs one at a time, and the executor stands
between the two. `roboglot serve-mcp` hands the same verbs to Claude Code, which is then the pilot
([guides/mcp.md](../guides/mcp.md)). On 2026-12-21 Rok asked to try that on RoboLab-120: a big LLM
that drives thin tools one step at a time.

Roboglot has had no simulator since 2026-11-15. Pull request #148 took out all it had, "Removed
outright, with no minor of warning", and says why nowhere, as
[ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md) found. What stands
is the rule it left, in its own words: "A robot is real hardware or a test double now, and every
adapter's first backend is its mock." The changelog lists what went under 0.35.0,
`tests/test_removed.py` holds each name refused, and `tests/test_docs.py` keeps the spellings off
every page and out of every string. A package whose robot is a simulated arm has to answer that
record.

## Decision

**An eleventh package, whose robot is none of Roboglot's.** `roboglot-robolab` joins the workspace
in `robolab/` at the root, its code in `robolab/src/roboglot_robolab/`. It declares `robolab` in the
entry point group every adapter is found by. So where it is installed `roboglot list-adapters` shows
it after the robots Roboglot publishes, and `--robot robolab:mock` and `--robot robolab:sim` name
it. That is how a third party's adapter is found, and Roboglot treats it as one. It has no row in
the catalogue, `roboglot[robots]` leaves it out, and no count of Roboglot's adapters takes it in,
the README's badge among them. It installs as `roboglot[robolab]`.

No module of the core names it. The core gained one thing on its account, open to any adapter: with
`picture_format` it can ask that the MCP server sends its pictures as JPEG. Claude Code sends all of
a session's pictures again with each answer, and leaves the oldest out once they are too much for
one request.

**Claude Code is the pilot, over Roboglot's MCP server.** One headless session flies one
episode, with one MCP server, `roboglot serve-mcp --robot robolab:sim`, and no tool but that
server's. So the allow-list, the budgets, the brake and the record of every call stand between the
LLM and this arm as they do on a real one, and nothing new was written for them. Where the pilot
ends its turn while the episode still runs, its session is over. For practice, `--send-on` has the
runner tell the same session that the episode runs on, in one message that is the same for every
task.

**The arm is sent joint angles.** RoboLab takes them, which is its own default for this arm, or it
takes poses of the hand, for which Isaac Lab's solver finds the joints. The code calls the two
`joint` and `abs_ik`. `joint` is the default in the runner, in the bridge and in the mock's world.
Roboglot's own inverse kinematics, `farend/kinematics.py`, stands between the pose the LLM asks for
and the joints.

The reason is that one solver then does both: it says before anything moves whether the arm can
follow a line, and it flies that line. In `abs_ik` Isaac Lab's solver folds the arm its own way. A
tool has to work out beforehand what that solver will do, from its source, or the arm can stand in
the middle of a line so that the rest of it is out of reach.

Each joint is sent the angle of its line plus 0.17 s of its speed, which is what the drives' damping
makes it trail by when a control step ends. The line itself is what is checked.

On 22 December 2026 the same 40 moves to a leaning hand, drawn by a seed, were asked for both ways.
They were asked of a stand-in for the simulator that moves the arm as Isaac Lab's source says it
does. Where a refusal said that the hand turned by 180 degrees would get there, that was asked for
next. The default was chosen on the first two rows. Later that day the tools learned to work the
other solver out, which the last two are from:

| | The tools of | Reached | Refused before anything moved | Cut in the middle | Stopped short |
|---|---|---|---|---|---|
| `joint` | `5b4dc8dc` | 35 | 5 | 0 | 0 |
| `abs_ik` | `5b4dc8dc` | 24 | 5 | 9 | 2 |
| `joint` | `6ee5d867` | 35 | 5 | 0 | 0 |
| `abs_ik` | `6ee5d867` | 32 | 8 | 0 | 0 |

The stand-in is not RoboLab and is not in this repository. It is written from the same source as
what the tools work out, so that nothing is cut in the last row says little about the simulator. In
`joint` nothing of the kind has to hold there. `abs_ik` stays as a choice, `--action-space abs_ik`,
and Gate 0 can measure both.

**The tools are thin.** Each of the nine does one thing the pilot asked for, or refuses it and says
why. A move that is refused is answered with one that would go, and it is left to the pilot to ask
for that. None tries again, aims elsewhere or adds a waypoint, and none knows of a task, an object
or a scene. Four things happen that nobody asked for:

- Where a move was blocked or cut short, the arm's command is set back to where the arm stands, so
  that it does not go on pressing. Nothing is sent for that and no time passes.
- In `joint` a move runs slower than asked where one of the arm's joints would have to turn faster
  than it can.
- A path of several moves ends at the first waypoint the arm does not reach, and at one where what
  the hand held is gone. The answer says which, and that nothing after it was tried.
- A move back to the pose the arm started in is never refused. Where no straight line leads there,
  every joint turns back to where it began, and the answer says that the way was a curve.

**What the pilot is not sent.** What the simulator knows and a camera does not show stays out of its
reach, because it never crosses the wire: the ground truth and the task's name. No verdict, score or
progress is sent. RoboLab ends an episode the moment its success check passes, so whether it is over
or still running is visible to the pilot, as it is to every policy on RoboLab.

**The far end lives in the package and runs in the simulator's own Python.** Isaac Sim 5.0 is Python
3.11 and Roboglot starts at 3.12, so one process cannot hold both. `farend/` is the half that runs
on the simulator's side: the standard library and numpy, from Python 3.11 on, with nothing of
Roboglot in it. `bridge/robolab/` loads it by path into RoboLab's process, where it listens on the
loopback, and Roboglot's half connects to it. CI's `farend` job runs its tests on Python 3.11 with
numpy alone.

**Simulated time passes only while a move plays.** The simulator stands still while the LLM thinks,
as RoboLab's own loop stands still while it waits for a policy's answer. The time a pilot is given
is counted in the simulator's seconds.

**The mock is the same chain with another world behind it.** `robolab:mock` starts the same far end
as a child process over a small tabletop of the package's own, whose cameras give colour and depth.
That world is kinematic: it has no physics engine. It is there to test the connection, the tools
and the runner on any computer, and how a pilot does on it says nothing about RoboLab-120.

### Why this is no return of the simulators

- **Roboglot ships no simulator and depends on none.** RoboLab, Isaac Sim, Isaac Lab and torch are
  no requirement and no extra of any package here. `tests/test_workspace.py` holds this package's to
  that. A person installs RoboLab apart, from NVIDIA, in an environment of its own.
- **No command of `roboglot` starts one.** `robolab:sim` connects to an address where RoboLab is
  already running. What starts RoboLab's process is the benchmark's runner, `roboglot-robolab`, from
  the install a person made.
- **No robot Roboglot publishes gains a simulated backend.** Each is real hardware or its mock, as
  the removal left it. The arm here is the benchmark's own, and exists only while RoboLab runs.
- **Nothing that was removed comes back.** Every backend, command, flag, extra and variable of the
  removal stays refused in the same words. The guard on their spellings reads this package's source
  and its pages too, and has no exception for them.
- **The judge is not ours.** The simulators that went were Roboglot's own stand-ins for its robots.
  This one belongs to the people who keep the benchmark, at a commit anybody can check out, and it
  is what they measure by.

## What was not chosen

- **A row in the catalogue, and a place in `roboglot[robots]`.** The catalogue is what Roboglot
  publishes for robots people have, and every count and page follows it. A row would have put a
  benchmark on the badge, and in the install of everybody who asks for all the robots.
- **A simulated backend on an arm Roboglot has.** That is what the removal took out.
- **Roboglot's own pilot loop,** `roboglot run`. It drives the same tools, and it flew the SO-101.
  It would have been a second harness to prove and to freeze for one entry. Claude Code over MCP
  asked for no change to the loop, and of the server for the format of its pictures alone.
- **A pip dependency on RoboLab.** On its default stack RoboLab needs Python 3.11, where Roboglot
  does not install, so no environment could hold both. It would also have made Isaac Sim something
  Roboglot installs.
- **An LLM called from inside RoboLab's process,** which is how RoboLab's own LLM policies work.
  Python 3.11 cannot import Roboglot, so the executor would not have stood between the LLM and the
  arm, and the tools, the budgets and the record would have been written a second time.

## What is not proven until the simulator is reached

The first run on RoboLab's simulator is called Gate 0 in the code, and every number that waits for
it is a named constant that says where it came from. Until then none of this is known:

- that the far end runs inside Isaac Sim's process at all, and what it costs there
- how close the arm comes to a pose it is asked for, in each of the two action spaces, and so
  whether `joint` is the better one there too
- whether the speeds, tolerances and settling times fit, all of which were taken from reading
- whether a point `locate` gives from a camera's depth is where the simulator has it
- how long an episode takes and how much of a card one process holds
- any score.

## Consequences

- Every place that counts ten packages counts eleven, and a release builds 22 files. Whether
  `roboglot-robolab` goes to PyPI, where it would be a new project, is not decided here
  ([RELEASING.md](../../RELEASING.md)).
- What a checkout has installed is no longer what Roboglot publishes. A test that says it is names
  the one exception, `UNPUBLISHED` in `tests/adapter_layout.py`, with its reason.
- Where the package is installed, Roboglot says of this arm what it says of any adapter: `roboglot
  doctor` counts it, and a verdict that nobody here can do a task may name it among the robots whose
  datasheet could.
- A result, if there is one, is supporting evidence and never the headline, as
  [ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md) has it
  of CaaP's.
- When RoboLab moves past `364f1b88`, what was read there is read again.
- The decisions here are Rok's, made in the plan he approved on 2026-12-21, but for one. That plan
  left the action space to what Gate 0 measures, and `joint` was made the default before it, on the
  numbers above. All of them are Rok's to change.
