# RoboLab-120 in Roboglot

[RoboLab-120](https://github.com/NVLabs/RoboLab) is NVIDIA's benchmark of 120 tasks that a simulated
arm does at a table, in Isaac Sim. `roboglot-robolab` makes that arm a Roboglot robot, `robolab`, so
that Claude Code can fly it: one tool call at a time, through Roboglot's MCP server, with no program
and no learned policy in between. The package also holds the runner that flies the benchmark's
episodes.

> [!NOTE]
> Nothing here has run on RoboLab's simulator, and there is no score. What this page says of RoboLab
> was read in its source at `364f1b88`, version 0.3.3, and every speed and tolerance in the package
> waits for a first run there.

## What it is, and what it is not

- **A benchmark's robot, and none of the robots Roboglot publishes.** It is found by its entry
  point, as a third party's adapter is, wherever the package is installed, and `roboglot[robots]`
  leaves it out.
- **No simulator.** RoboLab is installed apart, in a Python of its own, and no command of
  `roboglot` starts it. Why this brings back none of the simulators Roboglot removed is in
  [ADR-0085](../../adr/0085-a-benchmarks-simulated-arm-joins-outside-the-catalogue.md).
- **Not CaaP.** [CaaP in Roboglot](../caap/README.md) runs a program somebody wrote, with no LLM in
  the loop. Here the LLM is the whole loop.

## The chain

One episode is one session of Claude Code, which has Roboglot's MCP tools and no others:

```text
Claude Code                          one session an episode
  | MCP over stdio                   Roboglot's nine robot_* tools
roboglot serve-mcp                   the executor: allow-list, budgets, brake, record
  | roboglot_robolab.transport       Python 3.12 or newer
  | TCP on the loopback
farend/server.py                     inside the simulator's process, Python 3.11
  |
RoboLab                              15 control steps a second, while a move plays
```

- **Time passes only while a move plays.** The simulator stands still while the LLM thinks, and the
  seconds a pilot has left are the simulator's.
- **What crosses the wire** is the instruction, the pictures with their depth, the arm's own reading
  and the time left. When an episode ends the pilot is told that, and not how.
- **Three things never cross it:** the simulator's ground truth, the task's name and RoboLab's
  verdict.
- **The wire has no password,** so both of its ends keep to one computer: the far end listens on the
  loopback and nowhere else, and Roboglot connects to nothing but that.

## What the pilot can do

The arm has nine verbs, which the pilot calls through the MCP server's `robot_run_verb`, and
`observe` through `robot_observe`, which brings the pictures:

| Verb | What it does | Moves the arm |
|---|---|---|
| `observe` | a picture from every camera, and the simulated seconds left | no |
| `locate` | turns pixels of a camera into points in the robot's frame, from that camera's depth | no |
| `zoom` | sets a close-up that the next `observe` adds as one more picture | no |
| `report_state` | where the gripper's tip is and how it is turned, and what the gripper reads | no |
| `move_tool` | one straight move of the tip to a pose the pilot chose | yes |
| `move_tool_path` | up to six such poses in turn, opening or closing the gripper on arrival | yes |
| `gripper` | opens or closes it, and reads it once it has settled | yes |
| `wait` | lets the scene settle for a time the pilot gives | no, but time passes |
| `stop` | ends the move under way, and the arm stands still | no |

Each does one thing the pilot asked for, or refuses it and says why. None tries again, corrects an
aim or picks a grasp, and nothing in the prompt, the verbs or the task file was written for one of
RoboLab's tasks.

## What runs where

| Part | Where | What it needs |
|---|---|---|
| RoboLab, with `bridge/robolab/` and `farend/` in its process | an environment of RoboLab's own: Python 3.11, Isaac Sim 5.0 and Isaac Lab 2.2.0 | Linux and an NVIDIA RTX card. RoboLab recommends 48 GB of its memory or more |
| `roboglot serve-mcp` and the runner | Roboglot's environment, on the same computer | Python 3.12 or newer and `roboglot[robolab]` |
| The pilot | Claude Code, on the same computer | signed in |
| `robolab:mock` | Roboglot's environment alone, on Linux, macOS or Windows | no card and no simulator |

## Try it with no simulator

`robolab:mock` is the same verbs, the same wire and the same far end, over a small tabletop of the
package's own that it starts as a child process. It shows the connection and the verbs working. It
has no physics engine, so how a pilot does on it says nothing about RoboLab-120.

`uv sync` in a checkout installs the package beside the others. What is installed, and the arm's
verbs:

```bash
uv run --no-sync roboglot list-adapters
uv run --no-sync roboglot list-verbs --robot robolab:mock
```

To fly it from Claude Code, add the server and ask for something the pictures can answer:

```bash
claude mcp add robolab -- uv run --no-sync roboglot serve-mcp --robot robolab:mock
```

*"Look at the table, tell me what is on it, then move the gripper above the nearest thing."*

[Pilot your robots from Claude](../mcp.md) has the rest of the server: its nine tools, the verdict
it waits for before anything moves, and what a session leaves behind.

## Fly RoboLab itself

`robolab:sim` connects to a RoboLab that is running already, with the far end in its process and an
episode under way. `--address` names the far end's port, and `127.0.0.1:8795` is taken where none is
given. For a RoboLab on another computer, open a tunnel first and leave it open:

```bash
ssh -L 8795:127.0.0.1:8795 THAT-MACHINE
```

Then, in another terminal, the server for Claude Code:

```bash
roboglot serve-mcp --robot robolab:sim --address 127.0.0.1:8795
```

**The benchmark itself is the runner's,** `roboglot-robolab`, the package's own command, on the
computer RoboLab is on:

| Command | What it does |
|---|---|
| `roboglot-robolab run` | starts RoboLab's process and flies its episodes, each as a session of Claude Code of its own, and keeps the record of every one. Started again after a stop it goes on, and flies no episode twice |
| `roboglot-robolab status` | says how far a run has got |
| `roboglot-robolab timing` | measures how long the LLM took and how long the arm waited, as the leaderboard's form asks |
| `roboglot-robolab pack` | checks that a run is whole, and puts together what the form asks for |

RoboLab judges each episode, in its own process. The runner reads the verdict from RoboLab's record
of the episode, once it is over, and the pilot never sees it.

## What is built, and what has not been run

| Part | State |
|---|---|
| The wire, the far end and the arm's nine verbs | built, and tested against the package's own tabletop |
| The runner, `roboglot-robolab` | built, and tested against the same tabletop |
| The far end on the simulator's Python | its tests run on Python 3.11 with numpy alone, in CI |
| RoboLab's side, `bridge/robolab/` | written against RoboLab's source, never run inside RoboLab |
| The program that measures on the simulator what was taken from reading, `python -m roboglot_robolab.gate0` | built, and never run on the simulator |
| How close the arm comes to a pose, in either of RoboLab's two action spaces | not measured |
| Whether a point `locate` gives is where the simulator has it | not measured |
| Speeds, tolerances and settling times | taken from reading, not measured |
| An episode of RoboLab-120, or a score | none |
