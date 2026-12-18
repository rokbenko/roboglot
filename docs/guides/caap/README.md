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
- **`roboglot_caap.so101`, the arm as a program sees it.** `skills` holds the 18 calls a program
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

Nothing in Roboglot runs a program on the arm yet. The one command so far is `roboglot caap cell`,
below.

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
person writes the cell. The policy server reads it too, at its start, to serve programs on the
arm ([guides/policies.md](../policies.md#a-program-of-your-own)).

## What it is not

- **No robot adapter.** It declares no `roboglot.adapters` entry point, so
  `roboglot list-adapters` never shows it and no `--robot` names it, and `roboglot[robots]` leaves
  it out.
- **Nothing the core needs.** The core imports it only inside the commands of `roboglot caap`, and
  an install without it is the Roboglot it was, but for those commands, which then say to install
  it.
- **No simulator.** No package of Roboglot's depends on MuJoCo, and the arm's own package has no
  simulator extra. Only the three checks run by hand want MuJoCo: `scripts/caap_chain_check.py`
  holds `chain` to MuJoCo's own answers, on a MuJoCo installed by hand,
  `scripts/caap_kinematics_check.py` holds `kinematics` to CaaP's own, on CaaP's interpreter, and
  `scripts/caap_dry_run_detections.py` records, on CaaP's interpreter too, the detections of
  CaaP's simulator that the dry run is held to.
