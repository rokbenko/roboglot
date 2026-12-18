# CaaP in Roboglot

[CaaP](https://github.com/rokbenko/caap) had an LLM write one Python program for a task on an
SO-101 arm, and the program then ran on the arm with no LLM in the loop. In Roboglot it becomes
`roboglot-caap`, a package of its own beside the core and the adapters: Python programs that drive
the arm through Roboglot's real backend, with CaaP's skills, planner and sandbox, and a dry run
before the arm. It is coming over from CaaP a part at a time.

## What has come over

The package, and the install that brings it: `roboglot[caap]` installs `roboglot-caap`, and
`uv sync` in a checkout installs it for the suite.

CaaP's first files, from its commit `733c0ba`, in two parts:

- **`roboglot_caap.runner`, the sandbox.** `sandbox` reads a program before anything runs it and
  turns away whatever its allow-list does not name. `policy_host` runs the program in a child
  process of its own, answers the calls it makes and kills it at its deadline. The child starts
  from the installed package, not from a checkout, and from any folder.
  - It runs programs on Windows only for now: there the child caps its own memory and CPU time
    before it reads a line of the program, and ends if it cannot. On Linux and macOS, where those
    caps are not written yet, `policy_host` refuses every program before a child starts.
- **`roboglot_caap.so101`, the arm as a program sees it.** `skills` holds the 19 calls a program
  may make, `types` what they take and give back, `backend_base` the one interface to a robot, and
  `config/` the arm's settings and the task's, CaaP's defaults. `kinematics` works the arm's motion
  out as CaaP's did, on `chain` where CaaP called MuJoCo: the arm's kinematic chain as numbers
  read off MuJoCo Menagerie's description of the arm. It needs neither MuJoCo nor that
  description, which Roboglot does not keep. Asked what CaaP's tests and its seed program ask, it
  gives CaaP's answers, its refusals to the letter.

In place of CaaP's simulator, `roboglot_caap.so101.dryrun` is the dry run: a program played
through Roboglot's real backend for the arm, over a simulated arm and table on a clock that steps
them, with CaaP's placements, attach rule and judge and no MuJoCo. A cube the jaws let go of falls
straight down by a rule.

No program has run on the arm through Roboglot yet. `roboglot caap cell` keeps an arm's cell, and
`roboglot caap check` plays a program on the cell before the arm, both below, and the policy
server serves the programs that passed to the arm
([guides/policies.md](../policies.md#a-program-of-your-own)).
[A program on the arm, step by step](#a-program-on-the-arm-step-by-step) takes one program
through all three.

CaaP 0.1's evidence came from the same commit, byte for byte.
[`caap/results/`](../../../caap/results/) holds what CaaP measured on 2 December 2026, in its
simulator and on the arm, with the programs the LLMs wrote, and `caap/policies/seed_policy.py` is
the baseline, written outside the loop in which the LLMs wrote theirs. Neither is in a wheel or an
sdist, and nothing here edits them: a fix would change what was measured.

[What CaaP 0.1 measured](results.md) reads those records figure by figure, and
[the roadmap](roadmap.md) says how far each part has got here and what is paused.

## A program on the arm, step by step

This takes one program from an empty cell to the arm: measure the arm's cell, write the program
and its task file, check it on the cell, serve it, and start it by name.

Each output below is real, from `tests/test_caap_guide.py`, which runs the commands as they are
written from `roboglot caap cell new` on, with the dry run's simulated arm in the arm's place. Its
cell, [`tests/golden/caap_guide_cell.yaml`](../../../tests/golden/caap_guide_cell.yaml), stands in
for the one you measure: the arm's chain placed its spots on the table, and no arm measured it. In
the outputs the home folder reads `C:\Users\<you>`, and the server's port is 9875, its default.
Their lines are as a terminal wide enough not to fold them prints them, and the run's as one 100
columns wide.

> [!NOTE]
> No program has run on an arm through Roboglot yet, and no cell has been measured on one.

### 01. What it needs

- **Windows, for now.** The sandbox starts programs on Windows only, and on Linux and macOS the
  check and the server refuse every program in the sandbox's words.
- **`roboglot[caap]` beside the arm's own extra,** in the environment that drives the arm, on the
  Python 3.12 or 3.13 the arm needs:

  ```bash
  uv venv --python 3.12
  uv pip install "roboglot[lerobot,caap]"
  ```

- **The arm calibrated, registered by name as `lerobot:real` and given its rest pose,** as
  sections 05 to 07 of [the arm's first run](../../adapters/lerobot/first-run.md) do it. Here it is
  `arm-01`.

### 02. The arm's cell

Every pose, place and speed a program uses on the arm comes from its cell
([An arm's cell](#an-arms-cell)). `new` writes the template:

```
$ roboglot caap cell new --robot arm-01
✓ wrote the template of arm-01's cell
file  C:\Users\<you>\.roboglot\caap\cells\arm-01.yaml
next  fill it in at the arm, then roboglot caap cell show --robot arm-01
```

Fill it in at the arm, in `roboglot drive --robot arm-01`, where `move_joints(...)` moves the arm
and `report_state()` prints its joints. The template says above each value how to read it:

- **Two poses:** `home`, where `go_home()` takes the arm and the check first plays a program
  from, and `look`, where `look()` looks from. Move the arm to each and copy its six joints.
- **A spot for each place a program goes to,** here the cube's and the bowl's. Lower the jaws until
  their tip touches the table there and copy the five arm joints. The cube's spot also takes the
  cube's side, by a ruler.
- **The bowl,** its width inside its walls along x and along y, and how high the walls stand.
- **The yaw period** of the object the jaws take: how far round from the yaw a program asks for
  the jaws may end, where the wrist turns less. The template gives 180, and the table below says
  which fits your object.
- **The speeds:** how fast the slowest arm joint and the gripper move at 10 sends a second,
  measured on the arm, 50 a second at most.
- **The chain:** for each joint the sign of its turn, and an offset, 0 to take the chain as it is
  or what three marks or more fit.
- **The travel,** the `joint_range_deg` row that `roboglot doctor --robot arm-01` prints, which
  connects to the arm, and **the box** every waypoint of a plan stays inside, from x = 0.19 m. The
  way to a plan's first waypoint and a move to a pose are not held to it ([An arm's
  cell](#an-arms-cell)).

| The object the jaws take | `yaw_period_deg` | Where the jaws may end |
|---|---|---|
| Square or round seen from above, as a cube or a ball | 90 | At the yaw asked for, or a quarter, a half or three quarters of a turn from it |
| Any other: jaws turned half a turn close on the same two faces | 180, and what a cell that leaves it out gets | At the yaw asked for, or half a turn from it |
| One where the side the jaws or a camera come from matters | 360, for none | At the yaw asked for |

The test cell gives 90 for its cube, as CaaP's cube task did.

`show` checks the cell and places each pose and spot by the chain, so a spot that is not where you
measured it shows here:

```
$ roboglot caap cell show --robot arm-01
cell        arm-01
file        C:\Users\<you>\.roboglot\caap\cells\arm-01.yaml
sha256      a7160c99ca3a46e23fd13eccca4a263faa809ca420e679c150492a1bf8553d1e
yaw period  90 degrees
the jaws' tip by the chain
┌──────┬───────┬────────┬───────┬──────┬──────────────────────────────────────┐
│ name │   x m │    y m │   z m │  yaw │ what                                 │
├──────┼───────┼────────┼───────┼──────┼──────────────────────────────────────┤
│ home │ 0.176 │ -0.012 │ 0.184 │ -171 │ pose                                 │
│ look │ 0.166 │  0.032 │ 0.192 │ -162 │ pose                                 │
│ cube │ 0.250 │  0.050 │ 0.000 │    0 │ spot, detect, 30 mm cube             │
│ bowl │ 0.220 │ -0.080 │ 0.000 │    0 │ spot, bowl 120 x 120 mm, walls 40 mm │
└──────┴───────┴────────┴───────┴──────┴──────────────────────────────────────┘
marks' fit: no marks: 3 or more, each measured with a ruler and read with the tip on it, fit the chain's offsets
✓ arm-01's cell is whole
```

`show` also warns where the arm's rest pose in the registry puts a body joint outside the cell's
travel, or 5 degrees or less inside an end, since an arm at rest may read that far from its pose.
It is a warning and no problem, and the cell stays whole. The test arm's rest pose is more than 5
degrees inside every end, so `show` says nothing of it here.

- **Why it warns:** a run starts a program at the rest pose, and Roboglot leaves a joint that
  reads outside its travel out of every goal a program sends. The program cannot move it: the
  first move that needs it stalls, or the run refuses to start the program at all where the
  joint reads more than 2 degrees outside.
- **What to do:** the warning names each such joint, its angle and its travel, and the two ways
  out. Calibrate the arm again with the fold inside the travel, or record a rest pose more than 5
  degrees inside it.

### 03. The program

A program is one Python file with a `run(s)` function. `s` is the skills, and what `run` returns
says how the program ended: `"done"`, or why not. This is
[`caap/examples/pick_and_place.py`](../../../caap/examples/pick_and_place.py), in a folder of
programs, `programs/`:

```python
"""Pick the cube up from its spot and put it in the bowl, with time to spare on every move."""

PARAMS = {"over_m": 0.08, "grasp_m": 0.015, "first_s": 8.0, "far_s": 6.0, "near_s": 3.0}


def run(s):
    p = PARAMS
    s.look()
    x, y, z = s.spot("cube")
    if not s.move_to(x, y, z + p["over_m"], 0.0, p["first_s"]):
        return "failed: no way over the cube"
    if not s.move_to(x, y, z + p["grasp_m"], 0.0, p["near_s"]):
        return "failed: no way down to the cube"
    s.close_gripper()
    if not s.is_holding():
        return "failed: the jaws hold nothing"
    if not s.move_to(x, y, z + p["over_m"], 0.0, p["near_s"]):
        return "failed: no way up with the cube"
    bx, by, bz = s.spot("bowl")
    if not s.move_to(bx, by, bz + p["over_m"], 0.0, p["far_s"]):
        return "failed: no way over the bowl"
    s.open_gripper()
    s.go_home()
    return "done"
```

- **`look()`** takes the arm to the cell's look pose, from wherever it is.
- **`spot(name)`** is one of the cell's spots: its x and y, and z, the table's height there, which
  a height above the table is added to.
- **`move_to(x, y, z, yaw, seconds)`** plans one move of the centre of the jaws' pocket, a few
  millimetres from their tip, to x, y and z, the jaws turned to the yaw, in the seconds given, and
  makes it. It returns False, and the arm stays where it is, when the planner refuses the move.
- **`close_gripper()`** closes the jaws until they stop, and **`is_holding()`** says whether
  something stopped them. **`open_gripper()`** opens them, and **`go_home()`** takes the arm to the
  cell's home pose.

**A planned move takes the time it is given, or it does not happen.** `plan()` and `move_to()`
never stretch a move: one that the cell's speeds cannot make in its time is refused as
`too_fast`. A move to one of the cell's poses, by `look()` or `go_home()`, does stretch its time to
the speeds. So this program starts with `look()`, and gives its first planned move the most time:
from the look pose the wrist may have a quarter turn to make with the template's yaw period, over
5 s at the test cell's 30 degrees a second.

A program can also answer the refusal with more time, as `ball_in_cup.py`'s `move()` does: it
plans again at 1.5 and then at 2.2 times the time, and gives up after that.

```python
def move(s, x, y, z, yaw, t, grip):
    """One timed waypoint: plan it, repair a too_fast refusal by giving it more time, run it."""
    plan = s.plan([(x, y, z, yaw, t, grip)])
    for factor in (1.5, 2.2):
        if plan.ok or plan.reason != "too_fast":
            break
        plan = s.plan([(x, y, z, yaw, t * factor, grip)])
    if not plan.ok:
        s.log(f"giving up: {plan}")
        return False
    return s.execute(plan)
```

`plan()` checks waypoints without moving, each the x, y and z of the jaws' pocket, the yaw, the
seconds to it and the grip, and `execute()` makes a plan that passed.

### 04. The task file

A run hands a program the arm for one `manipulate` segment, and the task file says which program
and for how long. This is `pick_and_place.glot`, beside the `programs/` folder:

```markdown
---
glot: 3
name: pick-and-place
description: Put the cube in the bowl with the program pick_and_place.py
verbs:
  allow: [manipulate, report_state, stop]
  confirm: [manipulate]
requires: [manipulate]
policy:
  instructions: [pick_and_place]
  segment_s: 50
success:
  - The cube is in the bowl.
---
# Task
Put the cube in the bowl. The program pick_and_place.py does it in one segment.
```

- **`policy.instructions` names the program** by its file: `pick_and_place` runs
  `pick_and_place.py`.
- **`policy.segment_s` is its time on the arm,** 10 s unless the file says, 60 at most. Give it
  the arm's time the check below prints from the arm's rest pose, where a run starts the program,
  and time to spare.
- **Check the program with the task file you run it with.** The server never sees the task file,
  and gives each program the time of the segment it was checked against: the `policy.segment_s`
  of the task file `--task` named, or 10 s without one. A run whose segment is shorter cuts the
  program off, and one whose segment is longer gives it no more time.
- **`confirm: [manipulate]`** has the run ask you before the segment starts.

### 05. The check

`roboglot caap check` plays the program on the cell as it is to run on the arm, a dry run over a
simulated arm and table built from the cell
([Checking a program before the arm](#checking-a-program-before-the-arm)):

```
$ roboglot caap check programs/pick_and_place.py --robot arm-01 --task pick_and_place.glot
program      programs\pick_and_place.py
sha256       0fe9fe761d7b87a615c6c7c8fba5ebdf15dc83bfca90b8c4c26e68c0e9ee6f10
cell         arm-01
cell sha256  a7160c99ca3a46e23fd13eccca4a263faa809ca420e679c150492a1bf8553d1e
rest pose    shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100
segment      50 s, policy.segment_s of pick_and_place.glot
moves
┌──────┬───────────────┬───────┬────────┬───────┬──────┬─────────┬────────┐
│  t s │ skill         │   x m │    y m │   z m │  yaw │ gripper │ took s │
├──────┼───────────────┼───────┼────────┼───────┼──────┼─────────┼────────┤
│  0.0 │ look          │ 0.162 │  0.035 │ 0.195 │ -162 │     100 │    1.8 │
│  2.0 │ execute       │ 0.250 │  0.050 │ 0.080 │ -180 │     100 │    8.1 │
│ 10.1 │ execute       │ 0.250 │  0.050 │ 0.015 │  180 │     100 │    3.1 │
│ 13.2 │ close_gripper │ 0.250 │  0.050 │ 0.015 │  180 │       0 │    5.5 │
│ 18.7 │ execute       │ 0.250 │  0.050 │ 0.080 │ -180 │       0 │    3.4 │
│ 22.1 │ execute       │ 0.220 │ -0.080 │ 0.080 │  180 │       0 │    6.4 │
│ 28.5 │ open_gripper  │ 0.220 │ -0.080 │ 0.080 │  180 │     100 │    3.8 │
│ 32.3 │ go_home       │ 0.172 │ -0.007 │ 0.186 │ -171 │     100 │    3.0 │
└──────┴───────────────┴───────┴────────┴───────┴──────┴─────────┴────────┘
refusals: none
  [t=0.00s] move stretched from 1.00 s to 1.23 s (speed limit)
  [t=2.00s] look: cube at (0.250, 0.050) yaw 0.0
  [t=18.70s] close_gripper: opening 19.0
  [t=32.30s] move stretched from 1.00 s to 2.75 s (speed limit)
✓ pick_and_place.py passed from the cell's home: 35.7 s of the arm's time, of the 50 s segment
✓ pick_and_place.py passed from arm-01's rest pose: 40.1 s of the arm's time, of the 50 s segment
  the pass is recorded for this program, this cell and this rest pose, at 2026-12-18T13:15:32Z
✓ 1 program passed on arm-01's cell
```

- **A pass** is a program that returns `"done"` inside its segment, with no error, from two
  plays, each a dry run of its own: from the cell's home, and from the arm's rest pose as the
  registry records it, where a run starts the program. The moves and the log are the play from
  home's. The play from the rest pose prints its verdict, and its own moves, refusals and log
  where it does not pass, as in the check below.
- **The moves** say where each skill took the centre of the jaws' pocket, which `move_to()` moves
  and not the tip `cell show` places, and how long it took. The jaws end at yaw 180 where the
  program asked for 0: the cell gives the cube's yaw period, 90, and the planner took the yaw that
  turns the wrist least.
- **The log** is the program's and the skills' own lines: `look()` and `go_home()` stretched their
  moves to the cell's speeds, and the jaws closed on the cube at an opening of 19.
- **The pass is recorded** for this text of the program, this cell, this rest pose, this
  roboglot-caap and the roboglot-lerobot and LeRobot installed beside it, so check it again after
  you edit it, measure the cell again, record another rest pose or update any of the three.

With 360, for an object whose side matters, the jaws must end at the yaw the program asks for,
and from where `look()` leaves the wrist it cannot turn there in the 8 s of the program's first
planned move. The check refuses that move from either pose, and the program ends without a pass.
Here is the test cell given 360:

```
$ roboglot caap check programs/pick_and_place.py --robot arm-01 --task pick_and_place.glot
program      programs\pick_and_place.py
sha256       0fe9fe761d7b87a615c6c7c8fba5ebdf15dc83bfca90b8c4c26e68c0e9ee6f10
cell         arm-01
cell sha256  e9a67523a320677ebd499b7881761ee005c91f38b727a32d5a47a3fbb24a9ad4
rest pose    shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100
segment      50 s, policy.segment_s of pick_and_place.glot
moves
┌─────┬───────┬───────┬───────┬───────┬──────┬─────────┬────────┐
│ t s │ skill │   x m │   y m │   z m │  yaw │ gripper │ took s │
├─────┼───────┼───────┼───────┼───────┼──────┼─────────┼────────┤
│ 0.0 │ look  │ 0.162 │ 0.035 │ 0.195 │ -162 │     100 │    1.8 │
└─────┴───────┴───────┴───────┴───────┴──────┴─────────┴────────┘
refusals: too_fast@0
  [t=0.00s] move stretched from 1.00 s to 1.23 s (speed limit)
  [t=2.00s] look: cube at (0.250, 0.050) yaw 0.0
  [t=2.00s] plan refused: refused too_fast at step 0 (wrist_roll): wrist_roll would move at 35 deg/s (limit 30 = vmax 30 x speed scale 1.00); give the segment more time: step 0 needs >= 9.31 s
⚠ pick_and_place.py did not pass from the cell's home: failed: no way over the cube
  2.4 s of the arm's time, of the 50 s segment; the program returned 'failed: no way over the cube', not 'done'
moves from arm-01's rest pose
┌─────┬───────┬───────┬───────┬───────┬──────┬─────────┬────────┐
│ t s │ skill │   x m │   y m │   z m │  yaw │ gripper │ took s │
├─────┼───────┼───────┼───────┼───────┼──────┼─────────┼────────┤
│ 0.0 │ look  │ 0.162 │ 0.035 │ 0.195 │ -162 │     100 │    6.2 │
└─────┴───────┴───────┴───────┴───────┴──────┴─────────┴────────┘
refusals: too_fast@0
  [t=0.00s] move stretched from 1.00 s to 5.66 s (speed limit)
  [t=6.40s] look: cube at (0.250, 0.050) yaw 0.0
  [t=6.40s] plan refused: refused too_fast at step 0 (wrist_roll): wrist_roll would move at 35 deg/s (limit 30 = vmax 30 x speed scale 1.00); give the segment more time: step 0 needs >= 9.31 s
⚠ pick_and_place.py did not pass from arm-01's rest pose: failed: no way over the cube
  6.8 s of the arm's time, of the 50 s segment; the program returned 'failed: no way over the cube', not 'done'
✗ error: 1 of 1 program did not pass on arm-01's cell
  each one's log above says why; a pass is recorded only for one that passed every play
```

The refusal names the joint and the time the move needs. Give the move that time and check again:
the program then takes longer, and its segment needs the time to spare over the check's time that
[04](#04-the-task-file) asks for. Or measure a look pose whose jaws are turned nearer the yaw the
program asks for.

### 06. The server

In a second terminal, in the same folder, the policy server serves the programs in `programs/`
to the arm. Here is that terminal once the next step's run has ended:

```
$ roboglot policy serve --policy program:programs --robot arm-01
serving           program:programs at http://127.0.0.1:9875
token             C:\Users\<you>\.roboglot\policy.token (written now)
rate              10 Hz, from the program runner's rate
cell              arm-01's, C:\Users\<you>\.roboglot\caap\cells\arm-01.yaml, sha256:a7160c99ca3a46e23fd13eccca4a263faa809ca420e679c150492a1bf8553d1e
rest pose         shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100
roboglot-caap     0.37.0+src.328d3dbbbaed
roboglot-lerobot  0.37.0+src.679d0977e8d6
lerobot           not installed
program           pick_and_place.py sha256:0fe9fe761d7b87a615c6c7c8fba5ebdf15dc83bfca90b8c4c26e68c0e9ee6f10, passed roboglot caap check on arm-01's cell against a segment of 50 s
  roboglot policy check --policy-url http://127.0.0.1:9875 asks it what it serves. A program is played a chunk at a time: give the arm --no-async-chunks. Ctrl+C stops it.
  pick_and_place.py finished (done) after 39.7 s of the arm's time: the program returned done
```

- **It serves only programs that passed the check** on this cell as it is now, from the arm's rest
  pose as the registry records it, by the roboglot-caap installed, over the roboglot-lerobot and
  LeRobot installed beside it. Their rows give the rest pose, each package's version, and the
  first two a digest of their code. LeRobot's says `not installed` here, where the test runs
  without it, and its version beside the arm. Otherwise the server refuses at its start, naming
  each file without a pass, what a pass is held to and the command that checks it.
- **It reads each program once,** at its start, and names it by its sha256. A program edited after
  that is not what runs: check it again, and start the server again.
- **It reads the cell, the rest pose and roboglot-caap's code again at every segment,** and once
  any is not as it was at its start, it refuses the segment and says why: check the programs
  again, and start the server again.
- **It reads roboglot-lerobot and LeRobot at its start alone,** and the run loads its own as it
  starts, from the environment it runs in, which the server cannot see. Run both from one
  environment, and after you update either package, check the programs again and start the
  server and the run again.
- **Each program has the time of the segment it was checked against,** which its line says.
- **The last line is how the program ended,** said as its segment ends, since `manipulate` is ok
  on its time either way. The program took longer than in the check's play from the cell's home,
  and a little less than in its play from the arm's rest pose, where the run started it too: the
  check counts the segment from its start to its end, and the server from the program's first
  request to its last.
- **After a run that crashed or was killed,** the server turns the next run away until the dead
  run's session runs out, and says how long that can be. Stopping the server with Ctrl+C and
  starting it again is quicker, and the refusal says that first.

Ctrl+C stops it. The rest is in [A program of your own](../policies.md#a-program-of-your-own).

### 07. The run

In the first terminal, in the same folder, the run hands the arm to the program its task file
names. Its header is cut, since it holds the test's own folder and port, and so are the counts in
its last panel, which are the test's clock. After each question is the `y` a person types:

```
$ roboglot run pick_and_place.glot --robot arm-01 --controller vla --policy-url http://127.0.0.1:9875 --no-async-chunks
The pilot is not sure this robot can do the task: it is a scripted pilot handing the arm's learned
  policy one subtask at a time, and neither of them can judge whether this body can do the task, so
  the person watching it decides
Go ahead anyway? [y/N]: y
run manipulate(instruction='pick_and_place')? [y/N]: y
The arm's learned policy has run every subtask this task lists, 1 segment: 'pick_and_place'. The
  task is done when: The cube is in the bowl. Nothing on the arm can tell whether the task is done:
  look at it.
Did the arm do it? [y/N]: y
┌─ ✓ SUCCESS ─────────────────────────────────────────────────────────────────────────────────────┐
│ a person watched the arm and said it did the task, after its learned policy was told            │
│   'pick_and_place'                                                                              │
│ run dir  runs\20261218-015455-pick-and-place                                                    │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Start with the arm in its fold,** your hands out of its way and one of them on its power
  switch the first time. The run folds the arm to its rest pose once it has connected, and the
  program starts from there, as the check's second play did.
- **Ctrl-C or q stops the arm,** in this terminal, which has to be the one in front for the keys to
  reach it. The header cut above ends with them:
  `Ctrl-C or q stops the robot. Ctrl-C twice quits at once.`
- **`--controller vla` has no LLM.** A scripted pilot hands the server each instruction the task
  file lists, and the server runs the program it names
  ([`--controller vla`](../../adapters/lerobot/README.md#a-scripted-pilot-that-a-person-judges---controller-vla)).
  Its words call the program the arm's learned policy, since they are the same whatever the
  server serves.
- **The three questions are yours.** Whether to go ahead, since neither the pilot nor the program
  can judge whether the arm can do the task; the task file's confirm of `manipulate`; and, once
  the segment has ended, whether the arm did it. Only that last yes makes the run a success.
- **`--no-async-chunks` is needed,** since a program plays one chunk out before it asks for the
  next.

### A program that answers a refusal: ball_in_cup.py

[`caap/examples/ball_in_cup.py`](../../../caap/examples/ball_in_cup.py) is CaaP's seed program as
it ran on the arm on 2 December 2026, byte for byte
([`seed_policy_arm.py`](../../../caap/results/arm/calibration/seed_policy_arm.py)). It answers a
`too_fast` with its `move()` above, looks and grasps again after a miss, twice at most, and ends
with `cube_in_bowl()`:

```python
    s.mark("home")
    in_bowl = s.cube_in_bowl()
    s.go_home(p["home_s"])
    if in_bowl:
        return "done"
    return "failed: the cube is not in the bowl"
```

On the arm no camera looks at the bowl, so `cube_in_bowl()` says only that the jaws let go over
the bowl after they held something. Whether the ball is in the cup is for the person at the arm
to judge, and the run's last question asks them.

Its times are the ones CaaP gave it for its arm, whose planner allowed it 36 degrees a second,
and the test cell allows 30. So three of its moves are refused at first, the first of them twice,
and its own `move()` gives each more time until the planner takes it. Its task file,
`ball_in_cup.glot`, is the one above with its own name and instruction:

```markdown
---
glot: 3
name: ball-in-cup
description: Put the ball in the cup with the program ball_in_cup.py
verbs:
  allow: [manipulate, report_state, stop]
  confirm: [manipulate]
requires: [manipulate]
policy:
  instructions: [ball_in_cup]
  segment_s: 50
success:
  - The ball is in the cup.
---
# Task
Put the ball in the cup. The program ball_in_cup.py does it in one segment.
```

Put it in `programs/` beside `pick_and_place.py`, and check it:

```
$ roboglot caap check programs/ball_in_cup.py --robot arm-01 --task ball_in_cup.glot
program      programs\ball_in_cup.py
sha256       6ec4868889566668382dfcf49f8ca360402c20fd447bbcd8f444713ab3afec11
cell         arm-01
cell sha256  a7160c99ca3a46e23fd13eccca4a263faa809ca420e679c150492a1bf8553d1e
rest pose    shoulder_pan 0, shoulder_lift -90, elbow_flex 90, wrist_flex 0, wrist_roll 0, gripper 100
segment      50 s, policy.segment_s of ball_in_cup.glot
moves
┌──────┬───────────────┬───────┬────────┬───────┬──────┬─────────┬────────┐
│  t s │ skill         │   x m │    y m │   z m │  yaw │ gripper │ took s │
├──────┼───────────────┼───────┼────────┼───────┼──────┼─────────┼────────┤
│  0.0 │ look          │ 0.162 │  0.035 │ 0.195 │ -162 │     100 │    1.8 │
│  2.0 │ execute       │ 0.250 │  0.050 │ 0.070 │ -180 │     100 │    4.5 │
│  6.5 │ execute       │ 0.250 │  0.050 │ 0.016 │  180 │     100 │    1.6 │
│  8.1 │ close_gripper │ 0.250 │  0.050 │ 0.016 │  180 │       0 │    5.7 │
│ 13.8 │ execute       │ 0.250 │  0.050 │ 0.080 │ -180 │       0 │    2.5 │
│ 16.3 │ execute       │ 0.220 │ -0.080 │ 0.080 │  180 │       0 │    3.9 │
│ 20.2 │ execute       │ 0.220 │ -0.080 │ 0.070 │  180 │       0 │    1.2 │
│ 21.4 │ open_gripper  │ 0.220 │ -0.080 │ 0.070 │  180 │     100 │    3.8 │
│ 25.2 │ execute       │ 0.220 │ -0.080 │ 0.100 │ -180 │     100 │    1.0 │
│ 26.2 │ go_home       │ 0.172 │ -0.007 │ 0.186 │ -171 │     100 │    2.9 │
└──────┴───────────────┴───────┴────────┴───────┴──────┴─────────┴────────┘
refusals: too_fast@0, too_fast@0, too_fast@0, too_fast@0
  [t=2.00s] look: cube at (0.250, 0.050) yaw 0.0
  [t=2.00s] plan refused: refused too_fast at step 0 (shoulder_lift): shoulder_lift would move at 64 deg/s (limit 30 = vmax 30 x speed scale 1.00); give the segment more time: step 0 needs >= 4.26 s
  [t=2.00s] plan refused: refused too_fast at step 0 (shoulder_lift): shoulder_lift would move at 44 deg/s (limit 30 = vmax 30 x speed scale 1.00); give the segment more time: step 0 needs >= 4.41 s
  [t=13.80s] close_gripper: opening 19.0
  [t=13.80s] plan refused: refused too_fast at step 0 (wrist_flex): wrist_flex would move at 39 deg/s (limit 30 = vmax 30 x speed scale 1.00); give the segment more time: step 0 needs >= 1.82 s
  [t=16.30s] carrying the cube 0.133 m to the bowl
  [t=16.30s] plan refused: refused too_fast at step 0 (wrist_roll): wrist_roll would move at 33 deg/s (limit 30 = vmax 30 x speed scale 1.00); give the segment more time: step 0 needs >= 2.56 s
  [t=26.20s] cube_in_bowl: inferred from the grip history (held, then let go over the bowl); no camera checks the bowl
  [t=26.20s] cube_in_bowl: True
  [t=26.20s] move stretched from 1.50 s to 2.61 s (speed limit)
✓ ball_in_cup.py passed from the cell's home: 29.5 s of the arm's time, of the 50 s segment
✓ ball_in_cup.py passed from arm-01's rest pose: 33.9 s of the arm's time, of the 50 s segment
  the pass is recorded for this program, this cell and this rest pose, at 2026-12-18T13:18:53Z
✓ 1 program passed on arm-01's cell
```

The server reads its programs at its start, so stop it with Ctrl+C and start it again with the
same command. Then run the ball's task file:

```bash
roboglot run ball_in_cup.glot --robot arm-01 --controller vla --policy-url http://127.0.0.1:9875 --no-async-chunks
```

As its segment ends, the server says
`ball_in_cup.py finished (done) after 33.5 s of the arm's time: the program returned done`.

Its record on the arm is 1 of 5 runs, three of them while a person set the height of the hand, and 1
of 2 at the final height, in CaaP's own code on 2 December 2026 ([CaaP's
account](../../../caap/results/arm/README.md)). The baseline's 1 of 6 in [On the
arm](results.md#on-the-arm) also counts the dry run before them, of the seed before its descent and
its close were made slower.

## An arm's cell

Every pose, place and limit a program will use on the arm is to come from the arm's cell, and
never from CaaP's simulator: one YAML file per registered SO-101, kept under the registry as
`caap/cells/NAME.yaml`, beside `robots.json`. It is filled in at the arm, in `roboglot drive`,
from a template that says above each value how to read it there:

```bash
roboglot caap cell new --robot arm-01
roboglot caap cell show --robot arm-01
```

`new` writes the template, and never over a cell. `show` names every value missing or wrong by
its field, places each pose, spot and mark by the arm's chain, fits the joints' offsets from three
marks or more measured with a ruler, and prints the cell's sha256. The fit suggests, and only a
person writes the cell. These two commands and the check below read it, and so does the policy
server at its start, to serve programs on the arm
([guides/policies.md](../policies.md#a-program-of-your-own)).

The template also says two things that are a person's to decide:

- **Where the box's x starts.** In CaaP's arm model the arm touched itself at some wrist angles
  for tool points up to x = 0.18 m, and nowhere from 0.19 to 0.30, so the template gives 0.19 as
  x's safe low end. A box that starts lower is a judgement made at the arm, and no check makes it.
- **`yaw_period_deg`,** how far round from the yaw a program asks for the jaws may end, where the
  wrist turns less: 180 for any object, as jaws turned half a turn close on the same two faces,
  and so 180 where the cell leaves it out; 90 for one square or round seen from above; 360, a
  full turn, where the side the jaws close from matters. `show` prints the period a cell gets,
  and says when it is the default.

The planner checks every waypoint against the box and goes straight from one to the next, so a
plan stays inside the box from its first waypoint to its last, give or take the 5 mm its solution
may miss the line by. The way to the first waypoint, and a move to a pose, which goes joint by
joint, are not held to the box.

## Checking a program before the arm

```bash
roboglot caap check my_program.py --robot arm-01
roboglot caap check programs/ --robot arm-01 --task pick.task --json
```

A check plays the program as it is to run on the arm, twice, each play one `manipulate` segment
of its own: in the sandbox, through the program runner and Roboglot's real backend for the arm at
its default step cap, over a simulated arm and table built from the cell. The segment is the
`policy.segment_s` of the task file `--task` names, or Roboglot's default.

The first play starts the arm at the cell's home pose, and the second at the arm's rest pose as
the registry records it, where a run starts the program. An arm with no rest pose recorded is
played from home alone, and the check says so: a run on it is refused until it has one.

The rest pose is played as recorded, never moved into the travel: a joint it puts outside its
travel is left out of every goal the program sends, as on the arm, so the program cannot move it,
that play fails where the program needs it to, and a note names the joint. The gripper starts as
the pose records it, or closed where it records none. A pose that leaves out a body joint, which
only a hand edit can, stops the check before anything plays, since a run leaves that joint
wherever it lies.

The arm moves no faster than the cell's speeds and stops at its travel. A cube of the size each
spot gives stands on every spot but the bowl's, and the bowl stands on its spot. There is no
camera and no judge: the program passes when every play returns "done" inside the segment, with
no error.

It prints the program's sha256, the cell's and the rest pose, then the play from home: every move
the skills made and every plan the planner refused, the program's log, what the world saw that no
record says, such as a cube let go over the bowl's wall, and the verdict with the arm's time
against the segment. Then the play from the rest pose: its notes, and its verdict and its time,
with its moves, refusals and log too where it does not pass.

A folder is each of its `.py` files in turn, `--json` prints one line for each, with its plays,
and the check exits 1 unless every one passes. A file that is not UTF-8 text stops the check
before any program plays.

On a cell, the skills read every pose, place and limit from it, and fill in none from CaaP's
cube task: a pose or a value the cell leaves out is an error, never CaaP's. `look()` and
`detect_cube()` find the cell's detection spot, as CaaP's real backend found its taught spot,
`bowl_pose()` is the bowl's spot, `spot(name)` is any spot by name, with the table's height there,
and `cube_in_bowl()` answers from the grip history, held and then let go over the bowl, since no
camera checks the bowl.

A pass is recorded in the registry's `caap/passes.jsonl`, with the program's sha256, the cell's,
the rest pose it played from, or none, the segment it passed in, the roboglot-caap that played
it, its version and a digest of its own Python source, and the code under the arm:
roboglot-lerobot's version and a digest of its source, and LeRobot's version, or none where it is
not installed. Each is read before the program plays. A program that fails either play, raises
or runs out of its segment leaves no line.

A pass holds for all of these together, LeRobot's absence included. So a program is checked
again, and the server that serves it started again, after an update of any of the three
packages, after the cell is measured again, after another rest pose is recorded, and after any
change to its text.

Programs run on Windows only for now, so on Linux and macOS the check refuses every program with
the sandbox's reason. The check stands every cube and the bowl on the table at z = 0, where the
cell's spots give the table's own height, and its notes name each spot whose table stands more
than 10 mm off.

## What it is not

- **No robot adapter.** It declares no `roboglot.adapters` entry point, so
  `roboglot list-adapters` never shows it and no `--robot` names it, and `roboglot[robots]` leaves
  it out.
- **Nothing the core needs.** The core imports it only inside the commands of `roboglot caap`, and
  the arm's package only to serve programs, with `roboglot policy serve --policy program:PATH`. An
  install without it is the Roboglot it was, but for those commands and `program:`, which then say
  to install it.
- **No simulator.** No package of Roboglot's depends on MuJoCo, and the arm's own package has no
  simulator extra. Only the three checks run by hand want MuJoCo: `scripts/caap_chain_check.py`
  holds `chain` to MuJoCo's own answers, on a MuJoCo installed by hand,
  `scripts/caap_kinematics_check.py` holds `kinematics` to CaaP's own, on CaaP's interpreter, and
  `scripts/caap_dry_run_detections.py` records, on CaaP's interpreter too, the detections of
  CaaP's simulator that the dry run is held to.
