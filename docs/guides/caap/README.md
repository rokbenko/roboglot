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

CaaP 0.1's evidence came from the same commit, byte for byte.
[`caap/results/`](../../../caap/results/) holds what CaaP measured on 2 December 2026, in its
simulator and on the arm, with the programs the LLMs wrote, and `caap/policies/seed_policy.py` is
the baseline, written outside the loop in which the LLMs wrote theirs. Neither is in a wheel or an
sdist, and nothing here edits them: a fix would change what was measured.

[What CaaP 0.1 measured](results.md) reads those records figure by figure, and
[the roadmap](roadmap.md) says how far each part has got here and what is paused.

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

A check plays the program as it is to run on the arm, for one `manipulate` segment: in the
sandbox, through the program runner and Roboglot's real backend for the arm at its default step
cap, over a simulated arm and table built from the cell. The segment is the `policy.segment_s` of
the task file `--task` names, or Roboglot's default.

The arm starts at the cell's home pose, moves no faster than the cell's speeds and stops at its
travel. A cube of the size each spot gives stands on every spot but the bowl's, and the bowl
stands on its spot. There is no camera and no judge: the program passes when it returns "done"
inside its segment, with no error.

It prints the program's sha256 and the cell's, every move the skills made and every plan the
planner refused, the program's log, what the world saw that no record says, such as a cube let go
over the bowl's wall, and the verdict with the arm's time against the segment. A folder is each
of its `.py` files in turn, `--json` prints one line for each, and the check exits 1 unless every
one passes. A file that is not UTF-8 text stops the check before any program plays.

On a cell, the skills read every pose, place and limit from it, and fill in none from CaaP's
cube task: a pose or a value the cell leaves out is an error, never CaaP's. `look()` and
`detect_cube()` find the cell's detection spot, as CaaP's real backend found its taught spot,
`bowl_pose()` is the bowl's spot, `spot(name)` is any spot by name, with the table's height there,
and `cube_in_bowl()` answers from the grip history, held and then let go over the bowl, since no
camera checks the bowl.

A pass is recorded in the registry's `caap/passes.jsonl`, with the program's sha256, the cell's,
the segment it passed in and the roboglot-caap that played it: its version and a digest of its
own Python source, taken before the program plays. A program that fails, raises or runs out of
its segment leaves no line.

A pass holds for all of these together: the program, the cell, the roboglot-caap, and the
roboglot-lerobot and LeRobot installed with it, LeRobot's absence included. So a program is
checked again, and the server that serves it started again, after an update of any of the three
packages, after the cell is measured again, and after any change to its text.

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
