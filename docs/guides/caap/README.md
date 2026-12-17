# CaaP in Roboglot

[CaaP](https://github.com/rokbenko/caap) had an LLM write one Python program for a task on an
SO-101 arm. A test bench tried the program, and the file that passed then ran on the arm with no
LLM in the loop. It is coming into Roboglot as `roboglot-caap`, a package of its own beside the
core and the adapters, a part at a time.

## What has come over

The package, and the install that brings it: `roboglot[caap]` installs `roboglot-caap` with its
test bench, MuJoCo, and `uv sync` in a checkout installs both for the suite.

CaaP's first files, from its commit `733c0ba`, in two parts:

- **`roboglot_caap.runner`, the sandbox.** `sandbox` reads a program before anything runs it and
  turns away whatever its allow-list does not name. `policy_host` runs the program in a child
  process of its own, answers the calls it makes and kills it at its deadline. The child starts
  from the installed package, not from a checkout, and from any folder.
- **`roboglot_caap.so101`, the arm as a program sees it.** `skills` holds the 18 calls a program
  may make, `types` what they take and give back, `backend_base` the one interface to a robot, and
  `config/` the arm's settings and the task's, CaaP's defaults. `kinematics` works the arm's motion
  out as CaaP's did, on `chain` where CaaP called MuJoCo: the arm's kinematic chain as numbers
  read off MuJoCo Menagerie's description of the arm. It needs neither MuJoCo nor that
  description, which Roboglot does not keep. Asked what CaaP's tests and its seed program ask, it
  gives CaaP's answers, its refusals to the letter.

Nothing in Roboglot runs any of it yet, and it adds no command.

CaaP 0.1's evidence came from the same commit, byte for byte.
[`caap/results/`](../../../caap/results/) holds what CaaP measured on 2 December 2026, in its test
bench and on the arm, with the programs the LLMs wrote, and `caap/policies/seed_policy.py` is the
baseline, written outside the loop in which the LLMs wrote theirs. Neither is in a wheel or an
sdist, and nothing here edits them: a fix would change what was measured.

## What it is not

- **No robot adapter.** It declares no `roboglot.adapters` entry point, so
  `roboglot list-adapters` never shows it and no `--robot` names it, and `roboglot[robots]` leaves
  it out.
- **Nothing the core needs.** The core never imports it, and an install without it is the
  Roboglot it was.
- **The bench is no backend.** MuJoCo is an extra of `roboglot-caap` alone, for trying a program
  before an arm runs it. It never becomes a `--robot` backend, and the arm's own package has no
  simulator extra.
